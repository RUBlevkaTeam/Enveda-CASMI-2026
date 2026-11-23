"""Поиск по всем изомерам формулы лидера: место верной структуры у независимых моделей, возврат при бюджете 500 (EXPERIMENTS §191).

  /mnt/raid/ashot/gen/venv/bin/python scripts/full_iso_eval.py [--device cuda:0]

Данные — scripts/full_iso_build.py. Модели: FPNet (f·z), MSNet-DANN (msnet_pc/f0_mlp_pc_dann), DreaMS-DANN (msnet_dreams/f0_dreams_dann), простая
фрагментация (без обучения). Все обучены только на train, структур псевдотестов в train нет. Ответ никуда не добавлен: молекула без
верной структуры среди изомеров формулы лидера считается непойманной при любом отборе.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import fpnet, msnet  # noqa: E402
from casmi.msnet_infer import molecule_embedding  # noqa: E402

D = Path("/mnt/raid/ashot/gen/full_iso")
G = Path("/mnt/raid/ashot/gen")
MOD = {"msnet": G / "msnet_pc/f0_mlp_pc_dann/msnet_f0.pt", "dreams": G / "msnet_dreams/f0_dreams_dann/msnet_f0.pt"}
TESTS = ["artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"]


def z(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.nan_to_num((v - np.nanmean(v)) / s) if s > 0 else np.zeros(len(v))


def place(s, i):
    """Место (худшее при равенстве, чтобы совпадения не помогали)."""
    s = np.nan_to_num(s, nan=-1e18)
    return int((s >= s[i]).sum())


def interleave(orders, n):
    out, seen = [], set()
    for k in range(max(len(o) for o in orders)):
        for o in orders:
            if k < len(o) and o[k] not in seen:
                seen.add(o[k])
                out.append(o[k])
                if len(out) >= n:
                    return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    models = {k: msnet.load_model(p, a.device) for k, p in MOD.items()}
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    by = {m: g for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    tasks = json.load(open(D / "tasks.json"))
    rows = []
    for t in tasks:
        f = D / f"{t['m']}.npz"
        if not f.exists():
            rows.append(dict(m=t["m"], set=t["set"], ok=t["ok"], n=0, has=False))
            continue
        d = np.load(f)
        hit = np.flatnonzero(d["mk"] == t["key"])
        bits = torch.as_tensor(np.unpackbits(d["bits"], axis=1)[:, :fpnet.N_BITS].astype(np.float32), device=a.device)
        S = {"fpnet": d["fz"], "frag": d["frag"]}
        enc = fpnet.encode_rows(by[t["m"]])
        with torch.no_grad():
            for k, mod in models.items():
                c = torch.cat([mod.embed_candidates(bits[i:i + 4096], None) for i in range(0, len(bits), 4096)])
                S[k] = (c @ molecule_embedding(mod, enc, a.device)).float().cpu().numpy()
        np.savez_compressed(D / f"{t['m']}.sc.npz", **S)
        r = dict(m=t["m"], set=t["set"], ok=t["ok"], n=len(d["mk"]), has=len(hit) > 0)
        if len(hit):
            avail = {k: v for k, v in S.items() if np.isfinite(v).any()}
            Z = {k: z(v) for k, v in avail.items()}
            Z["сумма 4"] = sum(Z.values())
            Z["fp+ms+dr"] = sum(z(S[k]) for k in ("fpnet", "msnet", "dreams") if k in avail)
            Z["ms+dr"] = z(S["msnet"]) + z(S["dreams"])
            for k, v in Z.items():
                r[k] = min(place(v, int(i)) for i in hit)
            o = {k: np.argsort(-np.nan_to_num(v, nan=-1e18), kind="stable") for k, v in Z.items()}
            hs = set(int(i) for i in hit)
            for nm, ks in (("fp|ms", ("fpnet", "msnet")), ("fp|dr", ("fpnet", "dreams")), ("fp|frag", ("fpnet", "frag")), ("fp|ms|dr", ("fpnet", "msnet", "dreams")),
                           ("fp|ms|dr|frag", ("fpnet", "msnet", "dreams", "frag"))):
                ks = [k for k in ks if k in o]
                sel = interleave([o[k] for k in ks], 500)
                r["U:" + nm] = bool(hs & set(int(x) for x in sel))
                # внутри объединения — порядок по «сумме 4»
                sc = Z["сумма 4"][sel]
                fin = [sel[i] for i in np.argsort(-sc, kind="stable")]
                r["R:" + nm] = next((i + 1 for i, x in enumerate(fin) if int(x) in hs), 0)
            sel = list(o["fpnet"][:500]) if "fpnet" in o else []
            fin = [sel[i] for i in np.argsort(-Z["сумма 4"][sel], kind="stable")] if len(sel) else []
            r["R:fp"] = next((i + 1 for i, x in enumerate(fin) if int(x) in hs), 0)
        rows.append(r)
    r = pd.DataFrame(rows)
    r.to_parquet(D / "eval.parquet")
    r["has"] = r.has.astype(bool)
    for s, x in list(r.groupby("set")) + [("ВСЕ", r)]:
        y = x[x.has]
        print(f"\n===== {s}: молекул без ответа {len(x)}, формула лидера верна {int(x.ok.sum())}, верная структура среди изомеров {len(y)}, изомеров (медиана) {int(x.n.median())}")
        for k in ("fpnet", "msnet", "dreams", "frag", "ms+dr", "fp+ms+dr", "сумма 4"):
            v = y[k]
            print(f"   {k:9s} по всем изомерам: медиана места {v.median():.0f} | 1-е {int((v <= 1).sum())}, ≤3 {int((v <= 3).sum())}, ≤25 {int((v <= 25).sum())}, ≤300 {int((v <= 300).sum())}, ≤500 {int((v <= 500).sum())} | ΣRR@25 {(1 / v.where(v <= 25)).sum():.2f}")
        base = y.fpnet <= 500
        print("   бюджет 500: FPNet", int(base.sum()), "| " + " | ".join(f"{k[2:]} {int(y[k].sum())} (+{int((y[k] & ~base).sum())}/−{int((~y[k].astype(bool) & base).sum())})" for k in y.columns if k.startswith("U:")))
        far = y.fpnet > 300
        print(f"   место FPNet > 300: {int(far.sum())}; из них ≤ 500 у msnet {int((y.msnet[far] <= 500).sum())}, dreams {int((y.dreams[far] <= 500).sum())}, frag {int((y.frag[far] <= 500).sum())}; ≤ 25: msnet {int((y.msnet[far] <= 25).sum())}, dreams {int((y.dreams[far] <= 25).sum())}, frag {int((y.frag[far] <= 25).sum())}, сумма 4 {int((y['сумма 4'][far] <= 25).sum())}; 1-е: сумма 4 {int((y['сумма 4'][far] <= 1).sum())}")
        print("   финал внутри отбора 500 (порядок по сумме четырёх): " + " | ".join(
            f"{k[2:]}: 1-х {int((y[k] == 1).sum())}, ≤3 {int(y[k].between(1, 3).sum())}, ≤25 {int(y[k].between(1, 25).sum())}" for k in y.columns if k.startswith("R:")))


if __name__ == "__main__":
    main()
