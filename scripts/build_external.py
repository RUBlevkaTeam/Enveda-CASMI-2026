"""Внешний пул кандидатов → artifacts/external/<source>.parquet.

Источник coconut: официальная выгрузка COCONUT (CC0), data/external/coconut/coconut_csv_lite-09-2026.csv
(https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv_lite-09-2026.zip).
Фильтры: один фрагмент, только элементы из casmi.adducts.MONOISOTOPIC. Стереоизомеры схлопываются
(один представитель на InChIKey14), затем дедуп по ключу метрики.
Колонки: ext_id, smiles, inchikey14, metric_key, formula, mass (+ np_likeness).
Запуск: python scripts/build_external.py --jobs 11   (~480k канонизаций, ~10 мин)
--priors: только NP-приоры COCONUT по ключу метрики → artifacts/external/coconut_priors.parquet (casmi.priors), ~20 с.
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


BIO_META = "external/chebi/bio_meta.pkl"   # kaggle datasets download prvsiyan/chebi-lipidmaps-casmi26 -f bio_meta.pkl


def load_bio() -> pd.DataFrame:
    """ChEBI + LIPID MAPS (публичный датасет prvsiyan/chebi-lipidmaps-casmi26, CC BY-NC-SA 4.0: для финала
    пересобрать из первоисточников ChEBI / LMSD): {keys: InChIKey14, smiles}. Формула — RDKit."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    m = pd.read_pickle(config.find_data_dir() / BIO_META)
    d = pd.DataFrame({"inchikey14": m["keys"].astype(str), "smiles": m["smiles"].astype(str)})
    n0 = len(d)
    d = d[~d.smiles.str.contains(".", regex=False)]
    mols = [Chem.MolFromSmiles(x) for x in d.smiles]
    d = d.assign(formula=[CalcMolFormula(x) if x is not None else None for x in mols]).dropna(subset=["formula"])
    known = set(MONOISOTOPIC)
    d = d[d.formula.map(lambda f: re.fullmatch(r"([A-Z][a-z]?\d*)+", f) is not None
                        and set(re.findall(r"[A-Z][a-z]?", f)) <= known)].drop_duplicates("inchikey14")
    print(f"ChEBI + LIPID MAPS: {n0} → {len(d)} (один фрагмент, без заряда, органические элементы)")
    return pd.DataFrame({"ext_id": d.inchikey14.to_numpy(), "smiles": d.smiles.to_numpy(),
                         "inchikey14": d.inchikey14.to_numpy(), "formula": d.formula.to_numpy()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="coconut", choices=["coconut", "bio"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--priors", action="store_true", help="только таблица NP-приоров (нужен готовый coconut.parquet)")
    args = ap.parse_args()
    t0 = time.time()
    if args.priors:
        from casmi.priors import coconut_prior_table
        out = config.artifacts_dir() / "external"
        co = pd.read_parquet(out / "coconut.parquet", columns=["inchikey14", "metric_key"])
        raw = pd.read_csv(config.find_data_dir() / COCONUT_CSV, low_memory=False,
                          usecols=["standard_inchi_key", "name", "annotation_level", "np_classifier_pathway",
                                   "np_classifier_is_glycoside"])
        t = coconut_prior_table(raw, co.drop_duplicates("inchikey14").set_index("inchikey14")["metric_key"])
        t.to_parquet(out / "coconut_priors.parquet")
        print(f"приоры: {len(t)} структур; co_trivial {t.co_trivial.mean():.3f}, co_named {t.co_named.mean():.3f}, "
              f"co_annot {t.co_annot.mean():.2f}; {time.time() - t0:.0f}s")
        return
    df = load_coconut() if args.source == "coconut" else load_bio()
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
