"""Полная таблица структур train на Kaggle из урезанной (casmi-static: normalized_smiles, metric_key, inchikey14).

Ключи метрики берутся готовые (ими обучены модели и посчитаны фингерпринты/сплиты), формула — из train.parquet,
точная масса — по формуле (как scripts/build_structures.py). Канонизация таутомеров не нужна (~1.5 ч на 4 CPU).
"""
from __future__ import annotations

import os
import time

import pandas as pd
import pyarrow.parquet as pq

from casmi import config, io
from casmi.adducts import formula_mass


def main() -> None:
    t0 = time.time()
    art = config.artifacts_dir()
    path = art / "structures.parquet"
    st = pd.read_parquet(path)
    if "exact_mass" in st.columns:
        print("structures.parquet уже полный"); return
    tr = pq.read_table(config.find_data_dir() / "train.parquet",
                       columns=[io.C_SMILES, io.C_FORMULA]).to_pandas().drop_duplicates(io.C_SMILES)
    st = st.merge(tr, on=io.C_SMILES, how="left")
    masses = {f: formula_mass(f) for f in st[io.C_FORMULA].dropna().unique()}
    st["exact_mass"] = st[io.C_FORMULA].map(masses)
    print(f"{len(st)} структур, без формулы {st[io.C_FORMULA].isna().sum()}, без массы {st['exact_mass'].isna().sum()}, "
          f"{time.time() - t0:.0f}s")
    if path.is_symlink():
        os.remove(path)                       # ссылка на урезанную версию → настоящий файл (уйдёт в выход этапа)
    st.to_parquet(path)


if __name__ == "__main__":
    main()
