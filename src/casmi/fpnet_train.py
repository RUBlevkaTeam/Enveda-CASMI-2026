"""Обучение FPNet по фолдам: модель k — на строках фолдов ≠ k, контроль — на фолде k (OOF).

Данные (scripts/build_fpnet_data.py) целиком лежат на GPU: пики паддируются до 128, батчи собираются
из строк похожей длины (обрезка по максимуму пиков в батче), цели распаковываются из битов на лету.
Аугментации: выпадение 10% пиков (кроме топ-3), шум интенсивности, сдвиг калибровки m/z ±3 ppm.
Бюджет времени на фолд (--hours): число шагов подбирается по замеру скорости, косинусный спад — под него.
Контраст (--contrast λ, нужны decoy_*.npy из scripts/build_fpnet_decoys.py): к BCE добавляется кросс-энтропия
«правильная структура против ≤31 изомера той же формулы» по скору z·bits (= правдоподобие битов с точностью
до общей константы); вес λ/2048 — в единицах суммарного по битам BCE. Контроль: MRR среди изомеров (iso_*).

Локально (проверка кода): python scripts/train_fpnet.py --data artifacts/fpnet/data_dev --limit 20000 --folds 0 --epochs 1
Kaggle (2×T4): кернел из scripts/prepare_kaggle_fpnet.py запускает `python -m casmi.fpnet_train` по процессу на GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from casmi import fpnet
from casmi.fpnet_model import FPNet, save_model


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_decoys(d: Path):
    if not (d / "decoy_idx.npy").exists():
        return None
    return np.load(d / "decoy_idx.npy"), np.load(d / "decoy_fps.npy")


def load_data(d: Path, limit: int | None, seed: int):
    meta = pd.read_parquet(d / "meta.parquet")
    offsets = np.load(d / "offsets.npy")
    mz, it = np.load(d / "mz.npy", mmap_mode="r"), np.load(d / "it.npy", mmap_mode="r")
    ce, targets = np.load(d / "ce.npy"), np.load(d / "targets.npy")
    keep = np.flatnonzero(meta["ok"].to_numpy())
    if limit:
        keep = np.sort(np.random.default_rng(seed).choice(keep, min(limit, len(keep)), replace=False))
    lens = np.minimum(meta["n_peaks"].to_numpy()[keep], fpnet.K_PEAKS)
    n, K = len(keep), fpnet.K_PEAKS
    MZ, IT = np.zeros((n, K), np.float32), np.zeros((n, K), np.float16)
    row = np.repeat(np.arange(n), lens)
    col = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    src = np.repeat(offsets[keep], lens) + col
    MZ[row, col], IT[row, col] = mz[src], it[src]
    m = meta.iloc[keep].reset_index(drop=True)
    return m, MZ, IT, ce[keep], targets


class Shared:
    """Цели и декои на GPU — одна копия на все выборки фолда."""

    def __init__(self, targets, decoys, device):
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
        self.targets = t(targets, torch.uint8)
        self.dec_idx = t(decoys[0], torch.long) if decoys is not None else None
        self.dec_fps = t(decoys[1], torch.uint8) if decoys is not None else None
        self.shifts = torch.arange(8, device=device, dtype=torch.uint8)

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        return ((packed.unsqueeze(-1) >> self.shifts) & 1).reshape(*packed.shape[:-1], -1)

    def decoys(self, tgt: torch.Tensor):
        """→ (биты [B, D, 2048] float16, маска [B, D]) или None."""
        if self.dec_idx is None:
            return None
        di = self.dec_idx[tgt]
        valid = di >= 0
        return self.unpack(self.dec_fps[di.clamp(min=0)]).half(), valid


class GpuData:
    def __init__(self, meta, MZ, IT, CE, shared: Shared, idx, device):
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
        self.mz, self.it = t(MZ[idx], torch.float32), t(IT[idx], torch.float16)
        self.pmz = t(meta["pmz"].to_numpy()[idx], torch.float32)
        self.adduct = t(meta["adduct"].to_numpy()[idx], torch.long)
        self.instr = t(meta["instr"].to_numpy()[idx], torch.long)
        self.pol = t(meta["pol"].to_numpy()[idx], torch.long)
        self.ce = t(CE[idx], torch.float32)
        self.tgt = t(meta["target"].to_numpy()[idx], torch.long)
        self.shared = shared
        self.n_peaks = (IT[idx] > 0).sum(1)
        self.n = len(idx)

    def batch(self, b: np.ndarray, augment: bool, gen: torch.Generator | None = None):
        L = max(int(self.n_peaks[b].max()), 1)
        bt = torch.as_tensor(b, device=self.mz.device)
        mz, it, pmz = self.mz[bt, :L], self.it[bt, :L].float(), self.pmz[bt]
        if augment:
            dev = mz.device
            B = len(b)
            cal = 1 + 3e-6 * torch.randn(B, 1, device=dev)
            mz, pmz = mz * cal, pmz * cal[:, 0]
            drop = (torch.rand(B, L, device=dev) < 0.1)
            drop[:, :3] = False
            it = torch.where(drop, torch.zeros_like(it), it * torch.exp(0.15 * torch.randn(B, L, device=dev)))
        bits = self.shared.unpack(self.shared.targets[self.tgt[bt]]).float()
        return (mz, it, pmz, self.adduct[bt], self.instr[bt], self.pol[bt], self.ce[bt]), bits

    def decoys(self, b: np.ndarray):
        return self.shared.decoys(self.tgt[torch.as_tensor(b, device=self.mz.device)])


def isomer_scores(lg: torch.Tensor, bits: torch.Tensor, dec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Скоры «правильная против изомеров»: z·bits (правдоподобие) → (true [B], decoys [B, D] с −inf, есть декои [B])."""
    db, valid = dec
    s_true = (lg * bits).sum(-1)
    s_dec = torch.einsum("bdk,bk->bd", db.float(), lg).masked_fill(~valid, float("-inf"))
    return s_true, s_dec, valid.any(1)


def contrastive_loss(lg, bits, dec) -> torch.Tensor:
    s_true, s_dec, has = isomer_scores(lg, bits, dec)
    if not has.any():
        return lg.new_zeros(())
    logits = torch.cat([s_true[has, None], s_dec[has]], 1)
    return F.cross_entropy(logits, torch.zeros(int(has.sum()), dtype=torch.long, device=lg.device))


def length_batches(n_peaks: np.ndarray, bs: int, rng) -> list[np.ndarray]:
    order = np.argsort(n_peaks + rng.random(len(n_peaks)) * 12, kind="stable")
    out = [order[i:i + bs] for i in range(0, len(order), bs)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def evaluate(model, data: GpuData, bs: int, amp: bool) -> dict:
    model.eval()
    tot, tani, cos, n = 0.0, 0.0, 0.0, 0
    iso = {"iso_mrr_ll": 0.0, "iso_top1_ll": 0.0, "iso_mrr_cos": 0.0, "iso_top1_cos": 0.0}
    n_iso = 0
    order = np.argsort(data.n_peaks, kind="stable")
    for i in range(0, data.n, bs):
        b = order[i:i + bs]
        x, y = data.batch(b, augment=False)
        with torch.autocast(device_type=x[0].device.type, dtype=torch.float16, enabled=amp):
            lg = model(*x)
        lg = lg.float()
        tot += F.binary_cross_entropy_with_logits(lg, y, reduction="sum").item() / y.shape[1]
        p = torch.sigmoid(lg)
        hard = (p > 0.5).float()
        inter = (hard * y).sum(1)
        tani += (inter / (hard.sum(1) + y.sum(1) - inter).clamp(min=1)).sum().item()
        cos += ((p * y).sum(1) / (p.norm(dim=1) * y.norm(dim=1)).clamp(min=1e-9)).sum().item()
        n += len(b)
        dec = data.decoys(b)
        if dec is not None:   # ранг правильной среди изомеров: по правдоподобию и по косинусу (как fp_ll / fp_cos)
            s_true, s_dec, has = isomer_scores(lg, y, dec)
            db, valid = dec
            pn = p / p.norm(dim=1, keepdim=True).clamp(min=1e-9)
            c_true = (pn * y).sum(-1) / y.norm(dim=1).clamp(min=1e-9)
            c_dec = (torch.einsum("bdk,bk->bd", db.float(), pn) / db.float().norm(dim=-1).clamp(min=1e-9)
                     ).masked_fill(~valid, float("-inf"))
            for name, t_, d_ in (("ll", s_true, s_dec), ("cos", c_true, c_dec)):
                r = 1 + (d_[has] >= t_[has, None]).sum(1).float()
                iso[f"iso_mrr_{name}"] += (1 / r).sum().item()
                iso[f"iso_top1_{name}"] += (r == 1).sum().item()
            n_iso += int(has.sum())
    model.train()
    out = {"bce": tot / n, "tani05": tani / n, "cos": cos / n}
    if n_iso:
        out.update({k: v / n_iso for k, v in iso.items()})
    return out


def train_fold(k: int, meta, MZ, IT, CE, targets, args, device, decoys=None) -> dict:
    fold = meta["fold"].to_numpy()
    rng = np.random.default_rng(args.seed + k)
    tr = np.flatnonzero(fold != k)
    va = np.flatnonzero(fold == k)
    va = np.sort(rng.choice(va, min(args.val, len(va)), replace=False))
    shared = Shared(targets, decoys, device)
    dtr = GpuData(meta, MZ, IT, CE, shared, tr, device)
    dva = GpuData(meta, MZ, IT, CE, shared, va, device)
    va_env = meta["env"].to_numpy()[va] == 1
    dva_env = GpuData(meta, MZ, IT, CE, shared, va[va_env], device) if va_env.any() else None
    torch.manual_seed(args.seed + k)
    model = FPNet(json.loads(args.cfg) if args.cfg else None).to(device)
    # смещение выхода = лог-шансы частоты битов: старт с априорного распределения
    used = np.unique(meta["target"].to_numpy()[tr])
    freq = np.unpackbits(targets[used], axis=1, bitorder="little").mean(0).clip(1e-4, 1 - 1e-4)
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.as_tensor(np.log(freq / (1 - freq)), dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = math.ceil(dtr.n / args.batch)
    total = args.epochs * steps_per_epoch
    warm = min(1000, total // 20 + 1)
    log(f"fold {k}: train {dtr.n}, val {dva.n}, params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, "
        f"{steps_per_epoch} шагов/эпоху, план {total}")
    t0, step, best, hist = time.time(), 0, float("inf"), []
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = args.hours * 3600
    epoch = 0
    while step < total:
        for b in length_batches(dtr.n_peaks, args.batch, rng):
            if step >= total:
                break
            lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = dtr.batch(b, augment=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                lg = model(*x)
            loss = F.binary_cross_entropy_with_logits(lg.float(), y)
            if args.contrast > 0 and decoys is not None:
                loss = loss + args.contrast / fpnet.N_BITS * contrastive_loss(lg.float(), y, dtr.decoys(b))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step == 300:  # замер скорости → число шагов под бюджет времени
                per = (time.time() - t0) / step
                fit = int(budget * 0.93 / per)
                if fit < total:
                    log(f"fold {k}: {per * 1000:.0f} мс/шаг, бюджет {args.hours} ч → {fit} шагов вместо {total}")
                    total = fit
                else:
                    log(f"fold {k}: {per * 1000:.0f} мс/шаг, план {total} шагов ≈ {total * per / 3600:.2f} ч")
            if step % args.log_every == 0:
                log(f"fold {k} step {step}/{total} loss {loss.item():.5f} lr {lr:.2e}")
        epoch += 1
        ev = evaluate(model, dva, args.batch * 2, amp)
        if dva_env is not None:
            ev.update({f"env_{a}": v for a, v in evaluate(model, dva_env, args.batch * 2, amp).items()})
        ev.update(epoch=epoch, step=step, minutes=(time.time() - t0) / 60)
        hist.append(ev)
        log(f"fold {k} epoch {epoch}: " + ", ".join(f"{a} {v:.4f}" if isinstance(v, float) else f"{a} {v}"
                                                    for a, v in ev.items()))
        crit = ev["bce"] if args.select == "bce" else -ev.get(args.select, 0.0)
        if crit < best:
            best = crit
            save_model(model, out / f"fpnet_f{k}.pt", {"fold": k, "epoch": epoch, "step": step, **ev})
    save_model(model, out / f"fpnet_f{k}_last.pt", {"fold": k, "epoch": epoch, "step": step, **hist[-1]})
    (out / f"history_f{k}.json").write_text(json.dumps(hist, indent=1))
    return hist[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts/fpnet/models")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--val", type=int, default=30000)
    ap.add_argument("--hours", type=float, default=4.5, help="бюджет на фолд")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default=None, help="JSON с параметрами сети (d, layers, …)")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--contrast", type=float, default=0.0, help="вес контраста против изомеров (0 — только BCE)")
    ap.add_argument("--select", default="bce", choices=["bce", "iso_mrr_ll", "iso_mrr_cos"],
                    help="метрика выбора чекпоинта на своём фолде")
    args = ap.parse_args()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(dev)
    t0 = time.time()
    meta, MZ, IT, CE, targets = load_data(Path(args.data), args.limit, args.seed)
    decoys = load_decoys(Path(args.data))
    log(f"данные: {len(meta)} строк, {targets.shape[0]} структур, {time.time() - t0:.0f}s; device {device}")
    res = {k: train_fold(k, meta, MZ, IT, CE, targets, args, device, decoys) for k in args.folds}
    log("итог:", json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
