"""Декои для контрастного обучения FPNet: для каждой структуры-цели до D изомеров той же формулы из пула
фингерпринтов (train ∪ COCONUT ∪ PubChem-lit, morgan2048_taut.npy) → artifacts/fpnet/data/
decoy_idx.npy (int32 [n_target, D], −1 — нет) и decoy_fps.npy (uint8 [n_decoy, 256], биты как у targets.npy).

Исключаются структуры валидационных сплитов и изомеры с тем же фингерпринтом, что у цели (их не различить).
Запуск: python scripts/build_fpnet_decoys.py --d 31   (~1 мин)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from casmi import config, validation
from casmi.adducts import canonical_formula


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=31)
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    art = config.artifacts_dir()
    out = art / "fpnet" / args.data
    keys = pd.read_parquet(art / "fp" / "keys.parquet", columns=["metric_key"])["metric_key"].to_numpy()
    st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "molecular_formula"])
    co = pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key", "formula"])
    lit = pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["metric_key", "formula"])
    f = pd.concat([co.rename(columns={"formula": "f"}), st.rename(columns={"molecular_formula": "f"}),
                   lit.rename(columns={"formula": "f"})]).drop_duplicates("metric_key").set_index("metric_key")["f"]
    raw = f.reindex(keys)
    canon = {x: canonical_formula(x) for x in raw.dropna().unique()}
    code, _ = pd.factorize(raw.map(canon).to_numpy(), sort=False)          # −1 — нет формулы
    holdout = set()
    for p in sorted((art / "splits").glob("*.answers.json")):
        holdout |= validation.Split.load(art / "splits", p.name.removesuffix(".answers.json")).holdout_keys
    ok = (code >= 0) & ~pd.Series(keys).isin(holdout).to_numpy()
    fps = np.load(art / "fp" / "morgan2048_taut.npy", mmap_mode="r")

    order = np.argsort(np.where(ok, code, -1), kind="stable")
    order = order[ok[order]]
    grp_code = code[order]
    starts = np.flatnonzero(np.r_[True, grp_code[1:] != grp_code[:-1]])
    bounds = dict(zip(grp_code[starts], zip(starts, np.r_[starts[1:], len(order)])))

    row_of = pd.Series(np.arange(len(keys)), index=keys)
    tkeys = pd.read_parquet(out / "target_keys.parquet")["metric_key"].to_numpy()
    trow = row_of.reindex(tkeys).to_numpy()
    rng = np.random.default_rng(args.seed)
    dec = np.full((len(tkeys), args.d), -1, np.int64)
    for i, r in enumerate(trow):
        b = bounds.get(code[r])
        if b is None:
            continue
        cand = order[b[0]:b[1]]
        cand = cand[cand != r]
        if len(cand) > 4 * args.d:
            cand = rng.choice(cand, 4 * args.d, replace=False)
        same = (np.asarray(fps[np.sort(cand)]) == np.asarray(fps[r])).all(1)
        cand = np.sort(cand)[~same]
        if len(cand) > args.d:
            cand = rng.choice(cand, args.d, replace=False)
        dec[i, :len(cand)] = cand
    used, inv = np.unique(dec[dec >= 0], return_inverse=True)
    idx = np.full(dec.shape, -1, np.int32)
    idx[dec >= 0] = inv
    np.save(out / "decoy_idx.npy", idx)
    np.save(out / "decoy_fps.npy", np.ascontiguousarray(fps[used]).view(np.uint8))
    n = (idx >= 0).sum(1)
    info = json.loads((out / "info.json").read_text())
    info["decoys"] = {"d": args.d, "unique": int(len(used)), "median": float(np.median(n)), "zero": int((n == 0).sum())}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"декои: {len(tkeys)} целей, медиана {np.median(n):.0f} на цель, без декоев {(n == 0).sum()}, "
          f"уникальных {len(used)} ({len(used) * 256 / 1e6:.0f} МБ); {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
