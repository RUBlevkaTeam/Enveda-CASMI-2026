"""Фингерпринты Morgan (r=2, 2048 бит) для всех структур пула → artifacts/fp/{morgan2048.npy, keys.parquet}.

Структуры: train (по ключу метрики, представитель — первый SMILES) ∪ внешние пулы (COCONUT).
Хранение: uint64 [N, 32] (упакованные биты) — Tanimoto через popcount.
Запуск: python scripts/build_fingerprints.py --jobs 11   (~750k структур, ~1–2 мин)
--taut: тот же порядок ключей, но биты — от каноничного таутомера (TautomerEnumerator, как в ключе метрики)
→ morgan2048_taut.npy. Нужен модели «спектр → фингерпринт»: SMILES train уже канонизированы организаторами,
а COCONUT/PubChem записаны «как нарисованы» (у 16% общих структур фингерпринты различаются, T ~0.93).
~15 мс/молекула → 3M структур ~1.2 ч на 11 ядрах.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from functools import partial

import numpy as np
import pandas as pd

from casmi import config

N_BITS = 2048


def _fp_chunk(smiles: list[str], taut: bool = False) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    te = rdMolStandardize.TautomerEnumerator() if taut else None
    out = np.zeros((len(smiles), N_BITS // 64), np.uint64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        if te is not None:
            try:
                m = te.Canonicalize(m)
            except Exception:  # noqa: BLE001 — редкие сбои канонизации: остаётся исходная молекула
                pass
        bits = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
        out[i] = np.packbits(bits, bitorder="little").view(np.uint64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--external", nargs="*", default=["coconut"])
    ap.add_argument("--pubchem-lit", action="store_true")
    ap.add_argument("--taut", action="store_true", help="каноничный таутомер → morgan2048_taut.npy")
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
    out = art / "fp"
    out.mkdir(exist_ok=True)
    if args.taut:  # порядок строк обязан совпасть с уже построенным morgan2048.npy
        old = pd.read_parquet(out / "keys.parquet", columns=["metric_key"])["metric_key"].to_numpy()
        assert np.array_equal(old, keys["metric_key"].to_numpy()), "keys.parquet не совпадает: пересоберите без --taut"
        chunks = [smiles[i:i + 1000] for i in range(0, len(smiles), 1000)]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        fps = np.concatenate(pool.map(partial(_fp_chunk, taut=args.taut), chunks, chunksize=1))
    if args.taut:
        np.save(out / "morgan2048_taut.npy", fps)
    else:
        np.save(out / "morgan2048.npy", fps)
        keys[["metric_key", "mass"]].to_parquet(out / "keys.parquet")
    empty = int((fps == 0).all(axis=1).sum())
    print(f"{len(keys)} структур, пустых фингерпринтов {empty}, {fps.nbytes / 1e6:.0f} МБ, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
