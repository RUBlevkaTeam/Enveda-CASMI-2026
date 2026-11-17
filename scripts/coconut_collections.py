"""Коллекции COCONUT (каталоги-источники) против наборов Enveda (EXPERIMENTS §123): откуда родом природные стандарты.

  .venv/bin/python scripts/coconut_collections.py

Источник: официальная выгрузка COCONUT 2026-11 (CC0), колонка collections. Ключ — первый блок стандартного InChIKey.
Считаем для каждой коллекции долю структур набора, входящих в неё, и обогащение относительно доли коллекции во всём COCONUT.
"""
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
CSV = "/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv"
OUT = Path("/mnt/raid/ashot/gen/ext/coconut/key14_collections.parquet")


def load():
    if OUT.exists():
        return pd.read_parquet(OUT)
    parts = []
    for ch in pd.read_csv(CSV, usecols=["standard_inchi_key", "canonical_smiles", "collections"], chunksize=200000, dtype=str):
        ch = ch.dropna(subset=["standard_inchi_key"])
        ch["key14"] = ch.standard_inchi_key.str[:14]
        parts.append(ch[["key14", "canonical_smiles", "collections"]])
    c = pd.concat(parts, ignore_index=True)
    c["collections"] = c.collections.fillna("")
    g = c.groupby("key14").agg(smiles=("canonical_smiles", "first"), collections=("collections", lambda x: "|".join(sorted({y.strip() for v in x for y in v.split("|") if y.strip()}))))
    g = g.reset_index()
    g.to_parquet(OUT, index=False)
    return g


def main():
    g = load()
    ex = g.assign(col=g.collections.str.split("|")).explode("col")
    ex = ex[ex.col != ""]
    size = ex.groupby("col").key14.nunique().sort_values(ascending=False)
    print("COCONUT: структур (key14)", len(g), "коллекций", len(size))
    print("AnalytiCon:", {k: int(v) for k, v in size.items() if "nalyti" in k})
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14", "ingest_lib"]).to_pandas().drop_duplicates()
    sets = {"enveda-np-examples": set(t.inchikey14[t.ingest_lib == "enveda-np-examples"]), "enveda-180": set(t.inchikey14[t.ingest_lib == "enveda-180"]),
            "train без enveda": set(t.inchikey14[~t.ingest_lib.str.startswith("enveda")])}
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    sets["R1h (casmi22, природные)"] = set(a.ik14[a.molecule_id.astype(str).str.startswith("h_")])
    by = ex.groupby("col").key14.agg(set)
    allk = set(g.key14)
    for name, S in sets.items():
        inc = S & allk
        print(f"\n== {name}: структур {len(S)}, в COCONUT {len(inc)} ({len(inc) / max(1, len(S)):.0%})")
        rows = []
        for col, K in by.items():
            h = len(S & K)
            if h >= 5:
                rows.append((col, h, h / len(S), len(K) / len(g), (h / max(1, len(inc))) / (len(K) / len(g)), h / len(K)))
        r = pd.DataFrame(rows, columns=["коллекция", "структур набора", "доля набора", "доля COCONUT", "обогащение", "доля коллекции в наборе"]).sort_values("обогащение", ascending=False)
        print(r.head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
