"""Фингерпринты Morgan (r=2, 2048 бит) для всех структур пула → artifacts/fp/{morgan2048.npy, keys.parquet}.

Структуры: train (по ключу метрики, представитель — первый SMILES) ∪ внешние пулы (COCONUT).
Хранение: uint64 [N, 32] (упакованные биты) — Tanimoto через popcount.
Запуск: python scripts/build_fingerprints.py --jobs 11   (~750k структур, ~1–2 мин)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from casmi import config

N_BITS = 2048


def _fp_chunk(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    out = np.zeros((len(smiles), N_BITS // 64), np.uint64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        bits = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
        out[i] = np.packbits(bits, bitorder="little").view(np.uint64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--external", nargs="*", default=["coconut"])
    ap.add_argument("--pubchem-lit", action="store_true")
    args = ap.parse_args()
    art = config.artifacts_dir()
    t0 = time.time()
    st = pd.read_parquet(art / "structures.parquet", columns=["normalized_smiles", "metric_key", "exact_mass"])
    # внешние пулы ПЕРВЫМИ: для структур train∩COCONUT берётся SMILES из COCONUT — именно так новая молекула
    # скрытого теста попадает в пул (у 8–9% таких структур SMILES train и COCONUT дают разные Morgan, T ~0.6)
    parts = []
    for name in args.external:
        e = pd.read_parquet(art / "external" / f"{name}.parquet", columns=["metric_key", "smiles", "mass"])
        parts.append(e)
    parts.append(pd.DataFrame({"metric_key": st["metric_key"], "smiles": st["normalized_smiles"], "mass": st["exact_mass"]}))
    if args.pubchem_lit:  # литературный слой PubChem: ключ «PC:<InChIKey14>»
        parts.append(pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["metric_key", "smiles", "mass"]))
    keys = pd.concat(parts, ignore_index=True).drop_duplicates("metric_key").reset_index(drop=True)
    smiles = keys["smiles"].tolist()
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        fps = np.concatenate(pool.map(_fp_chunk, chunks))
    out = art / "fp"
    out.mkdir(exist_ok=True)
    np.save(out / "morgan2048.npy", fps)
    keys[["metric_key", "mass"]].to_parquet(out / "keys.parquet")
    empty = int((fps == 0).all(axis=1).sum())
    print(f"{len(keys)} структур, пустых фингерпринтов {empty}, {fps.nbytes / 1e6:.0f} МБ, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
