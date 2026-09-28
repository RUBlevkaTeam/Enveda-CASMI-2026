"""Таблица структур train: SMILES → ключ метрики, точная масса по формуле (artifacts/structures.parquet).

Ключ метрики (RDKit 2026.3.3, таутомер → InChIKey14) — единственный ключ для сплитов и
проверки утечек: колонка inchikey14 в данных расходится с ним у ~1.6% структур.
Запуск: python scripts/build_structures.py --jobs 10   (~30 CPU-мин)
"""
from __future__ import annotations

import argparse
import time

import pyarrow.parquet as pq

from casmi import chem, config, io
from casmi.adducts import formula_mass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    df = pq.read_table(config.find_data_dir() / "train.parquet",
                       columns=[io.C_SMILES, io.C_IK14, io.C_FORMULA]).to_pandas()
    st = df.drop_duplicates(io.C_SMILES).reset_index(drop=True)
    print(f"{len(st)} уникальных SMILES, {st[io.C_IK14].nunique()} inchikey14")
    st["metric_key"] = chem.metric_keys(st[io.C_SMILES].tolist(), n_jobs=args.jobs)
    masses = {f: formula_mass(f) for f in st[io.C_FORMULA].dropna().unique()}
    st["exact_mass"] = st[io.C_FORMULA].map(masses)
    print(f"ключ не посчитан: {st.metric_key.isna().sum()}, "
          f"расходится с inchikey14: {(st.metric_key != st[io.C_IK14]).mean():.4f}, "
          f"уникальных ключей метрики: {st.metric_key.nunique()}, {time.time() - t0:.0f}s")
    st.to_parquet(config.artifacts_dir() / "structures.parquet")


if __name__ == "__main__":
    main()
