"""Внешний пул кандидатов → artifacts/external/<source>.parquet.

Источник coconut: официальная выгрузка COCONUT (CC0), data/external/coconut/coconut_csv_lite-09-2026.csv
(https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip).
Фильтры: один фрагмент, только элементы из casmi.adducts.MONOISOTOPIC. Стереоизомеры схлопываются
(один представитель на InChIKey14), затем дедуп по ключу метрики.
Колонки: ext_id, smiles, inchikey14, metric_key, formula, mass (+ np_likeness).
Запуск: python scripts/build_external.py --jobs 11   (~480k канонизаций, ~10 мин)
"""
from __future__ import annotations

import argparse
import re
import time

import pandas as pd

from casmi import chem, config
from casmi.adducts import MONOISOTOPIC, formula_mass

COCONUT_CSV = "external/coconut/coconut_csv_lite-09-2026.csv"


def load_coconut() -> pd.DataFrame:
    c = pd.read_csv(config.find_data_dir() / COCONUT_CSV,
                    usecols=["identifier", "canonical_smiles", "standard_inchi_key", "molecular_formula", "np_likeness"])
    n0 = len(c)
    c = c[~c.canonical_smiles.str.contains(".", regex=False)]
    known = set(MONOISOTOPIC)
    ok = c.molecular_formula.map(lambda f: set(re.findall(r"[A-Z][a-z]?", f)) <= known)
    c = c[ok]
    c = c.assign(ik14=c.standard_inchi_key.str[:14]).drop_duplicates("ik14")
    print(f"COCONUT: {n0} записей → {len(c)} (один фрагмент, органические элементы, по одному на InChIKey14)")
    return pd.DataFrame({"ext_id": c.identifier.to_numpy(), "smiles": c.canonical_smiles.to_numpy(),
                         "inchikey14": c.standard_inchi_key.str[:14].to_numpy(),
                         "formula": c.molecular_formula.to_numpy(), "np_likeness": c.np_likeness.to_numpy()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="coconut", choices=["coconut"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    df = load_coconut()
    df["mass"] = df["formula"].map(formula_mass)
    df["metric_key"] = chem.metric_keys(df["smiles"].tolist(), n_jobs=args.jobs)
    bad = df.metric_key.isna().sum()
    df = df.dropna(subset=["metric_key"]).drop_duplicates("metric_key").reset_index(drop=True)
    print(f"ключ не посчитан: {bad}; после дедупа по ключу метрики: {len(df)}; {time.time() - t0:.0f}s")
    out = config.artifacts_dir() / "external"
    out.mkdir(exist_ok=True)
    df.to_parquet(out / f"{args.source}.parquet")


if __name__ == "__main__":
    main()
