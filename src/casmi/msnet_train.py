"""Обучение MSNet по фолдам (данные FPNet: scripts/build_fpnet_data.py, декои: scripts/build_fpnet_decoys.py).

Пример = структура: из её спектров берётся 1…S случайных (в скрытом тесте ~3–4 спектра на молекулу).
Лосс: BCE по битам Morgan (как FPNet) + λ·InfoNCE би-энкодера — правильная структура против ≤31 изомера той же
формулы (decoy_*) и против остальных структур батча. Аугментации FPNet (выпадение пиков, шум интенсивности, сдвиг
калибровки) + шумовые пики: спектры timsTOF теста плотнее библиотечных. EMA весов; контроль и выбор чекпоинта —
по EMA-модели на своём фолде: MRR правильной среди изомеров по эмбеддингу (iso_mrr_emb), правдоподобию битов
(iso_mrr_ll) и косинусу (iso_mrr_cos) — при S спектрах и при одном (сравнимо с FPNet: iso_mrr_ll 0.723–0.735).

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

from casmi import fpnet
from casmi.fpnet_train import Shared, load_data, load_decoys, log
from casmi.msnet import MSNet, save_model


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


def infonce(model: MSNet, z: torch.Tensor, tg: torch.Tensor, shared: Shared, in_batch: bool) -> tuple[torch.Tensor, ...]:
    """InfoNCE: правильная структура (место 0) против изомеров и (опц.) чужих структур батча. → (loss, rank-скоры)."""
    bits = shared.unpack(shared.targets[tg]).float()                       # [B, 2048]
    c_true = model.embed_candidates(bits)                                   # [B, e]
    s_true = (z * c_true).sum(-1, keepdim=True)
    parts, masks = [s_true], [torch.zeros_like(s_true, dtype=torch.bool)]
    dec = shared.decoys(tg)
    if dec is not None:
        db, valid = dec
        c_dec = model.embed_candidates(db.float())                          # [B, D, e]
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
        y = data.shared.unpack(data.shared.targets[tg]).float()
        acc["bce"] += F.binary_cross_entropy_with_logits(lg, y, reduction="sum").item() / y.shape[1]
        n += len(tg)
        dec = data.shared.decoys(tg)
        if dec is None:
            continue
        db, valid = dec
        has = valid.any(1)
        if not has.any():
            continue
        dbf = db.float()
        p = torch.sigmoid(lg)
        pn = p / p.norm(dim=1, keepdim=True).clamp(min=1e-9)
        c_y, c_d = model.embed_candidates(y), model.embed_candidates(dbf)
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


def train_fold(k: int, meta, MZ, IT, CE, targets, args, device, decoys) -> dict:
    fold = meta["fold"].to_numpy()
    rng = np.random.default_rng(args.seed + k)
    shared = Shared(targets, decoys, device)
    dtr = MolData(meta, MZ, IT, CE, shared, np.flatnonzero(fold != k), device)
    dva = MolData(meta, MZ, IT, CE, shared, np.flatnonzero(fold == k), device)
    erng = np.random.default_rng(1000 + k)                          # фиксированный контроль: те же молекулы и спектры
    va_all = np.sort(erng.choice(dva.n, min(args.val, dva.n), replace=False))
    va_np = va_all[~dva.env[va_all]]                                # публичные структуры (NP-подобные), не enveda-180
    evsets = {"": (va_all, dva.sample(va_all, args.spectra, erng, fixed=args.spectra)),
              "pub_": (va_np, dva.sample(va_np, args.spectra, erng, fixed=args.spectra)),
              "s1_": (va_all, dva.sample(va_all, 1, erng, fixed=1))}
    torch.manual_seed(args.seed + k)
    cfg = {**(json.loads(args.cfg) if args.cfg else {}), "max_spectra": args.spectra}
    model = MSNet(cfg).to(device)
    used = np.unique(dtr.targets)
    freq = np.unpackbits(targets[used], axis=1, bitorder="little").mean(0).clip(1e-4, 1 - 1e-4)
    with torch.no_grad():
        model.fp_head[-1].bias.copy_(torch.as_tensor(np.log(freq / (1 - freq)), dtype=torch.float32))
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = math.ceil(dtr.n / args.batch)
    total = args.epochs * steps_per_epoch
    warm = min(1000, total // 20 + 1)
    log(f"fold {k}: train {dtr.n} структур ({len(fold) - (fold == k).sum()} спектров), контроль {len(va_all)} "
        f"(публичных {len(va_np)}), params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
        f"{steps_per_epoch} шагов/эпоху, план {total}")
    t0, step, best, hist, epoch = time.time(), 0, -float("inf"), [], 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = args.hours * 3600
    while step < total:
        perm = rng.permutation(dtr.n)
        for i in range(0, dtr.n, args.batch):
            if step >= total:
                break
            mols = perm[i:i + args.batch]
            lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, tg = dtr.batch(mols, dtr.sample(mols, args.spectra, rng), augment=True, noise_peaks=args.noise_peaks)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                lg, z = model(*x)
            y = shared.unpack(shared.targets[tg]).float()
            bce = F.binary_cross_entropy_with_logits(lg.float(), y)
            loss = bce
            if args.contrast > 0:
                nce, _ = infonce(model, z, tg, shared, in_batch=args.in_batch)
                loss = loss + args.contrast / 64 * nce   # BCE — среднее по битам (~0.05), CE ~1–3: λ=1 → CE/64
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
        epoch += 1
        ev = {}
        for pre, (m_, r_) in evsets.items():
            ev.update({pre + a: v for a, v in evaluate(ema, dva, m_, r_, args.batch, amp).items()})
        ev.update(epoch=epoch, step=step, minutes=(time.time() - t0) / 60)
        hist.append(ev)
        log(f"fold {k} epoch {epoch}: " + ", ".join(f"{a} {v:.4f}" if isinstance(v, float) else f"{a} {v}"
                                                    for a, v in ev.items()))
        crit = ev.get(args.select, 0.0)
        if crit > best:
            best = crit
            save_model(ema, out / f"msnet_f{k}.pt", {"fold": k, "epoch": epoch, "step": step, **ev})
        (out / f"history_f{k}.json").write_text(json.dumps(hist, indent=1))
    save_model(ema, out / f"msnet_f{k}_last.pt", {"fold": k, "epoch": epoch, "step": step, **hist[-1]})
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
    ap.add_argument("--select", default="iso_mrr_emb", help="метрика выбора чекпоинта (больше — лучше)")
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev)
    t0 = time.time()
    meta, MZ, IT, CE, targets = load_data(Path(args.data), args.limit, args.seed)
    decoys = load_decoys(Path(args.data))
    log(f"данные: {len(meta)} спектров, {targets.shape[0]} структур, декои {'есть' if decoys else 'нет'}, "
        f"{time.time() - t0:.0f}s; device {device}; аргументы {vars(args)}")
    res = {k: train_fold(k, meta, MZ, IT, CE, targets, args, device, decoys) for k in args.folds}
    log("итог:", json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
