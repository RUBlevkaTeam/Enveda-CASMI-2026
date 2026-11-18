"""Обучение MSNet по фолдам (данные FPNet: scripts/build_fpnet_data.py, декои: scripts/build_fpnet_decoys.py).

Пример = структура: из её спектров берётся 1…S случайных (в скрытом тесте ~3–4 спектра на молекулу).
Лосс: BCE по битам Morgan (как FPNet) + λ·InfoNCE би-энкодера — правильная структура против ≤31 изомера той же
формулы (decoy_*) и против остальных структур батча. Аугментации FPNet (выпадение пиков, шум интенсивности, сдвиг
калибровки) + шумовые пики: спектры timsTOF теста плотнее библиотечных. EMA весов; контроль и выбор чекпоинта —
по EMA-модели на своём фолде: MRR правильной среди изомеров по эмбеддингу (iso_mrr_emb), правдоподобию битов
(iso_mrr_ll) и косинусу (iso_mrr_cos) — при S спектрах и при одном (сравнимо с FPNet: iso_mrr_ll 0.723–0.735).

Энкодер кандидата --cand mlp|gnn|both (casmi.msnet): для gnn/both нужны графы целей и декоев --graph-data
(датасет casmi-graph-data, casmi.graph_data): граф цели t — номер t, декоя j (строка decoy_fps) — T + j, далее —
молекулы, нужные только жёстким декоям. Жёсткие декои (hard_idx: ≤31 ближайший по Танимото изомер той же формулы —
как кандидаты движков, на которых случайные декои завышают MRR) — негативы обучения при --decoys hard|both и
всегда — второй контроль hard_iso_* (те же молекулы и спектры), если датасет графов подключён.

Kaggle (2×T4): кернел из scripts/prepare_kaggle_msnet.py, по процессу `python -m casmi.msnet_train` на GPU.
Локально (проверка кода): python -m casmi.msnet_train --data <папка> --limit 20000 --folds 0 --epochs 1 --device cpu
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi import fpnet, tracking
from casmi.fpnet_train import Shared, load_data, load_decoys, log
from casmi.molgraph import GraphStore
from casmi.msnet import MSNet, save_model

GRAPH_ARRAYS = ["atom_off", "atoms", "bond_off", "bonds", "bfeat"]
TIMSTOF = 0   # index of "timsTOF" in casmi-fpnet-data info.json "instruments"


class GradReverse(torch.autograd.Function):
    """DANN (EXPERIMENTS §91): identity forward, gradient times -lam backward."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def load_graphs(d: Path) -> dict[str, np.ndarray]:
    """Датасет casmi-graph-data: графы (graph_*) + жёсткие декои (hard_idx в номерах графов, extra_fps), если есть."""
    g = {k: np.load(d / f"graph_{k}.npy") for k in GRAPH_ARRAYS}
    if (d / "hard_idx.npy").exists():
        g["hard_idx"], g["extra_fps"] = np.load(d / "hard_idx.npy"), np.load(d / "extra_fps.npy")
    return g


def make_shared(targets: np.ndarray, decoys, graphs: dict | None, train_decoys: str, device) -> Shared:
    """Без графов — как раньше (декои — номера строк decoy_fps). С графами — всё в номерах графов: биты кандидата g —
    строка g таблицы [targets | decoy_fps | extra_fps], наборы декоев shared.dec_sets: rand (случайные изомеры,
    build_fpnet_decoys) и hard (ближайшие по Танимото, casmi.graph_data hard). shared.dec_idx — активный набор
    (обучение: train_decoys = rand | hard | both, both — оба набора без повторов)."""
    if graphs is None:
        assert train_decoys == "rand", "жёсткие декои — из датасета графов (--graph-data)"
        shared = Shared(targets, decoys, device)
        shared.graphs, shared.dec_sets = None, {}
        return shared
    T = len(targets)
    assert decoys is not None, "с графами нужны декои"
    didx, dfp = decoys
    extra = graphs.get("extra_fps", np.zeros((0, dfp.shape[1]), np.uint8))
    n = T + len(dfp) + len(extra)
    assert len(graphs["atom_off"]) - 1 == n, ("графы не соответствуют целям/декоям", len(graphs["atom_off"]) - 1, n)
    sets = {"rand": np.where(didx >= 0, didx.astype(np.int64) + T, -1)}
    if "hard_idx" in graphs:
        sets["hard"] = graphs["hard_idx"].astype(np.int64)
    if train_decoys == "both":
        assert "hard" in sets, "в датасете графов нет жёстких декоев"
        h = sets["hard"].copy()
        h[(h[:, :, None] == sets["rand"][:, None, :]).any(2)] = -1                # уже есть среди случайных
        sets["both"] = np.concatenate([sets["rand"], h], 1)
    assert train_decoys in sets, (train_decoys, list(sets))
    shared = Shared(targets, (sets[train_decoys], np.concatenate([targets, dfp, extra])), device)
    shared.dec_sets = {k: torch.as_tensor(v, device=device) for k, v in sets.items() if k != "both"}
    shared.dec_sets["train"] = shared.dec_idx
    shared.graphs = GraphStore(graphs, device)
    return shared


def cand_embed(model: MSNet, shared: Shared, tg: torch.Tensor, amp: bool = False):
    """Правильная структура и изомеры одним проходом энкодера кандидата (только существующие декои).
    → (биты целей [B, 2048], эмб. целей [B, e], эмб. декоев [B, D, e] | None, биты декоев [B, D, 2048] | None,
    маска декоев [B, D] | None)."""
    B = len(tg)
    bits_t = shared.unpack(shared.targets[tg]).float()
    dec = shared.decoys(tg)
    db, valid = dec if dec is not None else (None, None)
    bits = gr = None
    if model.uses_bits:
        bits = bits_t if dec is None else torch.cat([bits_t, db[valid].float()])
    if model.uses_graph:
        assert shared.graphs is not None, "cand gnn/both: нужен --graph-data"
        ids = tg if dec is None else torch.cat([tg, shared.dec_idx[tg][valid]])     # номера графов (make_shared)
        gr = shared.graphs.batch(ids)
    # GNN — под autocast (fp16 на T4); MLP по битам — как раньше, в fp32
    with torch.autocast(device_type=tg.device.type, dtype=torch.float16, enabled=amp and model.uses_graph):
        e = model.embed_candidates(bits, gr)
    c_dec = None
    if dec is not None:
        c_dec = e.new_zeros(B, valid.shape[1], e.shape[1])
        c_dec[valid] = e[B:]
    return bits_t, e[:B], c_dec, db, valid


class MolData:
    """Спектры на GPU (как fpnet_train.GpuData) + группировка строк по структуре-цели."""

    def __init__(self, meta, MZ, IT, CE, shared: Shared, rows: np.ndarray, device):
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
        self.device, self.shared = device, shared
        self.mz, self.it = t(MZ[rows], torch.float32), t(IT[rows], torch.float16)
        self.pmz = t(meta["pmz"].to_numpy()[rows], torch.float32)
        self.adduct = t(meta["adduct"].to_numpy()[rows], torch.long)
        self.instr = t(meta["instr"].to_numpy()[rows], torch.long)
        self.pol = t(meta["pol"].to_numpy()[rows], torch.long)
        self.ce = t(CE[rows], torch.float32)
        self.n_peaks = (IT[rows] > 0).sum(1)
        tgt = meta["target"].to_numpy()[rows]
        order = np.argsort(tgt, kind="stable")
        starts = np.flatnonzero(np.r_[True, tgt[order][1:] != tgt[order][:-1]])
        self.targets = tgt[order][starts]                      # структура i ↔ строки order[starts[i]:ends[i]]
        self.groups = np.split(order, starts[1:])
        self.env = meta["env"].to_numpy()[rows][order][starts] == 1
        self.n = len(self.targets)

    def sample(self, mols: np.ndarray, S: int, rng, fixed: int | None = None) -> list[np.ndarray]:
        """Для каждой структуры — строки её спектров: fixed штук (контроль) или случайно 1…S."""
        out = []
        for m in mols:
            g = self.groups[m]
            k = min(len(g), fixed if fixed else int(rng.integers(1, S + 1)))
            out.append(g if k == len(g) else rng.choice(g, k, replace=False))
        return out

    def batch(self, mols: np.ndarray, rows: list[np.ndarray], augment: bool, noise_peaks: int = 0):
        S = max(len(r) for r in rows)
        smask = torch.zeros(len(mols), S, dtype=torch.bool)
        for i, r in enumerate(rows):
            smask[i, :len(r)] = True
        flat = np.concatenate(rows)
        L = max(int(self.n_peaks[flat].max()), 1)
        bt = torch.as_tensor(flat, device=self.device)
        mz, it, pmz = self.mz[bt, :L], self.it[bt, :L].float(), self.pmz[bt]
        if augment:
            dev, N = mz.device, len(flat)
            cal = 1 + 3e-6 * torch.randn(N, 1, device=dev)
            mz, pmz = mz * cal, pmz * cal[:, 0]
            drop = torch.rand(N, L, device=dev) < 0.1
            drop[:, :3] = False
            it = torch.where(drop, torch.zeros_like(it), it * torch.exp(0.15 * torch.randn(N, L, device=dev)))
            if noise_peaks:          # шумовые пики в свободные места: m/z ~ U(50, прекурсор), интенсивность ≤ 5%
                extra = min(noise_peaks, fpnet.K_PEAKS - L)
                if extra > 0:
                    nm = 50 + torch.rand(N, extra, device=dev) * (pmz.unsqueeze(1) - 50).clamp(min=1)
                    ni = 0.05 * torch.rand(N, extra, device=dev) ** 2
                    keep = torch.rand(N, extra, device=dev) < 0.5
                    mz = torch.cat([mz, nm], 1)
                    it = torch.cat([it, torch.where(keep, ni, torch.zeros_like(ni))], 1)
        x = (mz, it, pmz, self.adduct[bt], self.instr[bt], self.pol[bt], self.ce[bt], smask.to(self.device))
        tg = torch.as_tensor(self.targets[mols], device=self.device)
        return x, tg


def infonce(model: MSNet, z: torch.Tensor, tg: torch.Tensor, shared: Shared, in_batch: bool,
            amp: bool = False) -> tuple[torch.Tensor, ...]:
    """InfoNCE: правильная структура (место 0) против изомеров и (опц.) чужих структур батча. → (loss, rank-скоры)."""
    _, c_true, c_dec, _, valid = cand_embed(model, shared, tg, amp)          # [B, e], [B, D, e]
    s_true = (z * c_true).sum(-1, keepdim=True)
    parts, masks = [s_true], [torch.zeros_like(s_true, dtype=torch.bool)]
    if c_dec is not None:
        parts.append(torch.einsum("bde,be->bd", c_dec, z)); masks.append(~valid)
    if in_batch and len(tg) > 1:
        parts.append(z @ c_true.T)                                          # [B, B]
        masks.append(tg.unsqueeze(0) == tg.unsqueeze(1))
    # маска — после умножения на обучаемый масштаб: иначе его градиент 0·(−inf) = NaN
    logits = (model.scale() * torch.cat(parts, 1)).masked_fill(torch.cat(masks, 1), float("-inf"))
    loss = F.cross_entropy(logits, torch.zeros(len(tg), dtype=torch.long, device=z.device))
    return loss, logits


@torch.no_grad()
def evaluate(model: MSNet, data: MolData, mols: np.ndarray, rows: list[np.ndarray], bs: int, amp: bool) -> dict:
    model.eval()
    acc = {k: 0.0 for k in ("bce", "iso_mrr_emb", "iso_top1_emb", "iso_mrr_shuf", "iso_top1_shuf", "iso_mrr_ll",
                            "iso_top1_ll", "iso_mrr_cos", "iso_top1_cos", "iso_mrr_rand")}
    n, n_iso = 0, 0
    for i in range(0, len(mols), bs):
        x, tg = data.batch(mols[i:i + bs], rows[i:i + bs], augment=False)
        with torch.autocast(device_type=data.device.type, dtype=torch.float16, enabled=amp):
            lg, z = model(*x)
        lg = lg.float()
        y, c_y, c_d, db, valid = cand_embed(model, data.shared, tg, amp)
        acc["bce"] += F.binary_cross_entropy_with_logits(lg, y, reduction="sum").item() / y.shape[1]
        n += len(tg)
        if c_d is None:
            continue
        has = valid.any(1)
        if not has.any():
            continue
        dbf = db.float()
        p = torch.sigmoid(lg)
        pn = p / p.norm(dim=1, keepdim=True).clamp(min=1e-9)
        zs = z.roll(1, 0)          # контроль приора: спектры чужой молекулы — MRR должен упасть к случайному
        scores = {
            "emb": ((z * c_y).sum(-1), torch.einsum("bde,be->bd", c_d, z)),
            "shuf": ((zs * c_y).sum(-1), torch.einsum("bde,be->bd", c_d, zs)),
            "ll": ((lg * y).sum(-1), torch.einsum("bdk,bk->bd", dbf, lg)),
            "cos": ((pn * y).sum(-1) / y.norm(dim=1).clamp(min=1e-9),
                    torch.einsum("bdk,bk->bd", dbf, pn) / dbf.norm(dim=-1).clamp(min=1e-9)),
        }
        for name, (t_, d_) in scores.items():
            d_ = d_.masked_fill(~valid, float("-inf"))
            r = 1 + (d_[has] >= t_[has, None]).sum(1).float()
            acc[f"iso_mrr_{name}"] += (1 / r).sum().item()
            acc[f"iso_top1_{name}"] += (r == 1).sum().item()
        nc = 1 + valid[has].sum(1).double()                     # случайный порядок: MRR = H(n)/n
        acc["iso_mrr_rand"] += sum(sum(1 / j for j in range(1, int(c) + 1)) / c for c in nc.tolist())
        n_iso += int(has.sum())
    model.train()
    out = {"bce": acc.pop("bce") / max(n, 1)}
    out.update({k: v / max(n_iso, 1) for k, v in acc.items()})
    return out


def train_fold(k: int, meta, MZ, IT, CE, targets, args, device, decoys, graphs=None) -> dict:
    fold = meta["fold"].to_numpy()
    rng = np.random.default_rng(args.seed + k)
    shared = make_shared(targets, decoys, graphs, args.decoys, device)
    tr_rows, va_rows = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    if args.adducts:            # специалист по аддукту: и обучение, и контроль — только строки с этими аддуктами
        keep = np.isin(meta["adduct"].to_numpy(), args.adducts)
        tr_rows, va_rows = tr_rows[keep[tr_rows]], va_rows[keep[va_rows]]
    dtr = MolData(meta, MZ, IT, CE, shared, tr_rows, device)
    dva = MolData(meta, MZ, IT, CE, shared, va_rows, device)
    erng = np.random.default_rng(1000 + k)                          # фиксированный контроль: те же молекулы и спектры
    va_all = np.sort(erng.choice(dva.n, min(args.val, dva.n), replace=False))
    va_np = va_all[~dva.env[va_all]]                                # публичные структуры (NP-подобные), не enveda-180
    evsets = {"": (va_all, dva.sample(va_all, args.spectra, erng, fixed=args.spectra)),
              "pub_": (va_np, dva.sample(va_np, args.spectra, erng, fixed=args.spectra)),
              "s1_": (va_all, dva.sample(va_all, 1, erng, fixed=1))}
    if args.adducts:
        va_env = va_all[dva.env[va_all]]                            # структуры enveda-180 (timsTOF)
        evsets["env_"] = (va_env, dva.sample(va_env, args.spectra, erng, fixed=args.spectra))
    torch.manual_seed(args.seed + k)
    cfg = {**(json.loads(args.cfg) if args.cfg else {}), "max_spectra": args.spectra}
    if args.cand:
        cfg["cand"] = args.cand
    if args.spec == "dreams":   # DreaMS backbone (casmi.dreams_port) instead of the FPNet trunk
        from casmi import dreams_port
        _, da = dreams_port.load_ssl_ckpt(args.dreams_ckpt)
        keep = (int, float, str, bool, type(None))
        cfg.update(spec="dreams", dreams_ckpt=args.dreams_ckpt, dreams_peaks=args.dreams_peaks, dreams_ckpt_grad=args.grad_ckpt,
                   dreams_args={k: v for k, v in vars(da).items() if isinstance(v, keep)})
    if args.init:               # дообучение: сеть и её конфигурация — из контрольной точки
        from casmi.msnet import load_model
        model = load_model(Path(args.init), device).train()
        log(f"fold {k}: старт с {args.init}, cfg {model.cfg.get('spec', 'fpnet')} / {model.cfg.get('cand')}")
    else:
        model = MSNet(cfg).to(device)
    assert not model.uses_graph or graphs is not None, "cand gnn/both: нужен --graph-data"
    if not args.init:
        used = np.unique(dtr.targets)
        freq = np.unpackbits(targets[used], axis=1, bitorder="little").mean(0).clip(1e-4, 1 - 1e-4)
        with torch.no_grad():
            model.fp_head[-1].bias.copy_(torch.as_tensor(np.log(freq / (1 - freq)), dtype=torch.float32))
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    disc = None
    if args.dann > 0:   # instrument discriminator on the molecule embedding through gradient reversal (timsTOF or not)
        emb = int(model.cfg.get("emb", 256))
        disc = torch.nn.Sequential(torch.nn.Linear(emb, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2)).to(device)
    bb = [p for n_, p in model.named_parameters() if n_.startswith("spec.bb.")]
    rest = [p for n_, p in model.named_parameters() if not n_.startswith("spec.bb.")] + (list(disc.parameters()) if disc is not None else [])
    groups = [{"params": rest, "mult": 1.0}] + ([{"params": bb, "mult": args.lr_backbone / args.lr}] if bb else [])
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = math.ceil(dtr.n / args.batch)
    total = args.epochs * steps_per_epoch
    warm = min(1000, total // 20 + 1)
    log(f"fold {k}: train {dtr.n} структур ({len(fold) - (fold == k).sum()} спектров), контроль {len(va_all)} "
        f"(публичных {len(va_np)}), params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
        f"{steps_per_epoch} шагов/эпоху, план {total}")
    t0, step, best, hist, epoch = time.time(), 0, -float("inf"), [], 0
    run = tracking.init(args.wandb, f"{args.wandb_name or Path(args.out).name}_f{k}",
                        {**vars(args), "fold": k, "model_cfg": model.cfg, "train_structures": dtr.n,
                         "params_M": sum(p.numel() for p in model.parameters()) / 1e6},
                        group=args.wandb_name or Path(args.out).name, tags=["msnet", f"fold{k}"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = args.hours * 3600

    def run_eval() -> dict:
        ev = {}
        for pre, (m_, r_) in evsets.items():
            if "rand" in shared.dec_sets:       # iso_* — всегда против случайных изомеров (сравнимо с MLP v1)
                shared.dec_idx = shared.dec_sets["rand"]
            ev.update({pre + a: v for a, v in evaluate(ema, dva, m_, r_, args.batch, amp).items()})
            if "hard" in shared.dec_sets:       # те же молекулы и спектры против жёстких декоев: hard_iso_*
                shared.dec_idx = shared.dec_sets["hard"]
                ev.update({pre + "hard_" + a: v for a, v in evaluate(ema, dva, m_, r_, args.batch, amp).items()
                           if a.startswith("iso_")})
                shared.dec_idx = shared.dec_sets["train"]
        return ev

    if args.init:               # точка отсчёта: стартовая сеть на том же контроле
        ev0 = run_eval()
        ev0.update(epoch=0, step=0, minutes=0.0)
        hist.append(ev0)
        log(f"fold {k} epoch 0 (старт): " + ", ".join(f"{a} {v:.4f}" if isinstance(v, float) else f"{a} {v}" for a, v in ev0.items()))
        best = ev0.get(args.select, 0.0)
        save_model(ema, out / f"msnet_f{k}.pt", {"fold": k, "epoch": 0, "step": 0, **ev0})
    while step < total:
        perm = rng.permutation(dtr.n)
        for i in range(0, dtr.n, args.batch):
            if step >= total:
                break
            mols = perm[i:i + args.batch]
            lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr * g.get("mult", 1.0)
            x, tg = dtr.batch(mols, dtr.sample(mols, args.spectra, rng), augment=True, noise_peaks=args.noise_peaks)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                lg, z = model(*x)
            y = shared.unpack(shared.targets[tg]).float()
            bce = F.binary_cross_entropy_with_logits(lg.float(), y)
            loss = bce
            if args.contrast > 0:
                nce, _ = infonce(model, z, tg, shared, in_batch=args.in_batch, amp=amp)
                loss = loss + args.contrast / 64 * nce   # BCE — среднее по битам (~0.05), CE ~1–3: λ=1 → CE/64
            if disc is not None:
                tt = torch.zeros(x[7].shape, dtype=torch.bool, device=x[7].device)
                tt[x[7]] = x[4] == TIMSTOF                  # spectra are flat in the order of the mask rows
                ydom = tt.any(1).long()
                lam = args.dann * min(1.0, step / max(1, warm))
                dlog = disc(GradReverse.apply(z.float(), lam))
                dloss = F.cross_entropy(dlog, ydom)
                loss = loss + args.contrast / 64 * dloss
                if step % args.log_every == 0:
                    log(f"fold {k} step {step} dann lam {lam:.3f} dloss {dloss.item():.4f} acc {(dlog.argmax(1) == ydom).float().mean().item():.3f} "
                        f"timsTOF share {ydom.float().mean().item():.3f}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                dcy = min(args.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            step += 1
            if step == 200:
                per = (time.time() - t0) / step
                fit = int(budget * 0.9 / per)
                log(f"fold {k}: {per * 1000:.0f} мс/шаг; план {total} шагов ≈ {total * per / 3600:.2f} ч"
                    + (f" → бюджет {args.hours} ч: {fit} шагов" if fit < total else ""))
                total = min(total, fit)
            if step % args.log_every == 0:
                log(f"fold {k} step {step}/{total} loss {loss.item():.5f} bce {bce.item():.5f} lr {lr:.2e}")
                run.log({"train/loss": loss.item(), "train/bce": bce.item(), "train/lr": lr,
                         "train/logit_scale": float(model.scale())}, step=step)
        epoch += 1
        ev = run_eval()
        ev.update(epoch=epoch, step=step, minutes=(time.time() - t0) / 60)
        hist.append(ev)
        log(f"fold {k} epoch {epoch}: " + ", ".join(f"{a} {v:.4f}" if isinstance(v, float) else f"{a} {v}"
                                                    for a, v in ev.items()))
        run.log({f"val/{a}": v for a, v in ev.items()}, step=step)
        crit = ev.get(args.select, 0.0)
        if crit > best:
            best = crit
            save_model(ema, out / f"msnet_f{k}.pt", {"fold": k, "epoch": epoch, "step": step, **ev})
        (out / f"history_f{k}.json").write_text(json.dumps(hist, indent=1))
    save_model(ema, out / f"msnet_f{k}_last.pt", {"fold": k, "epoch": epoch, "step": step, **hist[-1]})
    run.summary({"best_" + args.select: best, "best_epoch": max(hist, key=lambda e: e.get(args.select, 0))["epoch"]})
    run.finish()
    return {"best_" + args.select: best, **hist[-1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts/msnet/models")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128, help="структур в батче (спектров — до batch·spectra)")
    ap.add_argument("--spectra", type=int, default=4, help="до S спектров на структуру")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val", type=int, default=8000, help="структур в контроле фолда")
    ap.add_argument("--hours", type=float, default=4.0, help="бюджет на фолд")
    ap.add_argument("--limit", type=int, default=None, help="строк (спектров) — для проверки кода")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default=None, help="JSON с параметрами сети (d, layers, set_layers, emb, …)")
    ap.add_argument("--contrast", type=float, default=1.0, help="вес InfoNCE би-энкодера (0 — только BCE)")
    ap.add_argument("--in-batch", type=int, default=1, help="негативы из батча в InfoNCE (1/0)")
    ap.add_argument("--noise-peaks", type=int, default=0, help="до N шумовых пиков на спектр (аугментация)")
    ap.add_argument("--cand", default=None, choices=["mlp", "gnn", "both"], help="энкодер кандидата (иначе из --cfg)")
    ap.add_argument("--graph-data", default=None, help="папка casmi-graph-data (графы целей и декоев) для gnn/both; "
                    "с ней же — контроль против жёстких декоев (hard_iso_*) при любом --cand")
    ap.add_argument("--decoys", default="rand", choices=["rand", "hard", "both"],
                    help="негативы InfoNCE: случайные изомеры, ближайшие по Танимото (нужен --graph-data) или оба")
    ap.add_argument("--select", default="iso_mrr_emb", help="метрика выбора чекпоинта (больше — лучше)")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--dann", type=float, default=0.0, help="DANN: weight of the reversed gradient of an instrument discriminator (0 = off)")
    ap.add_argument("--spec", default="fpnet", choices=["fpnet", "dreams"], help="spectrum encoder: FPNet trunk or DreaMS backbone")
    ap.add_argument("--dreams-ckpt", default=None, help="DreaMS ssl_model.ckpt (with --spec dreams)")
    ap.add_argument("--dreams-peaks", type=int, default=60, help="top-n peaks fed to DreaMS")
    ap.add_argument("--lr-backbone", type=float, default=3e-5, help="learning rate of the DreaMS backbone")
    ap.add_argument("--grad-ckpt", type=int, default=0, help="gradient checkpointing in the DreaMS encoder (1/0)")
    ap.add_argument("--init", default=None, help="контрольная точка MSNet для дообучения (сеть и cfg берутся из неё)")
    ap.add_argument("--adducts", type=int, nargs="+", default=None, help="номера аддуктов (info.json) — учить и проверять только на них")
    ap.add_argument("--wandb", default=None, help="проект W&B (casmi.tracking; на Kaggle — offline в WANDB_DIR)")
    ap.add_argument("--wandb-name", default=None, help="имя группы прогонов (по умолчанию — имя папки --out)")
    args = ap.parse_args()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev)
    t0 = time.time()
    meta, MZ, IT, CE, targets = load_data(Path(args.data), args.limit, args.seed)
    decoys = load_decoys(Path(args.data))
    graphs = load_graphs(Path(args.graph_data)) if args.graph_data else None
    log(f"данные: {len(meta)} спектров, {targets.shape[0]} структур, декои {'есть' if decoys else 'нет'}, "
        f"графы {'нет' if graphs is None else len(graphs['atom_off']) - 1}, "
        f"{time.time() - t0:.0f}s; device {device}; аргументы {vars(args)}")
    res = {k: train_fold(k, meta, MZ, IT, CE, targets, args, device, decoys, graphs) for k in args.folds}
    log("итог:", json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
