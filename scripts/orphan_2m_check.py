"""Гипотеза «[2M+...] в train — след скрытого теста» (EXPERIMENTS §227).

Если бы хост собирал скрытый тест так же, как видимый, но оставил в train мультимерные спектры
([2M+Na]+ и т.п.) его структур, в train нашлись бы структуры, у которых есть только мультимерные
спектры («сироты»). Скрипт считает сирот, их массы и проверяет, как устроен видимый тест: остались ли
у его структур мономерные спектры в train.

  .venv/bin/python scripts/orphan_2m_check.py            # ~10 с, ~1.5 ГБ RAM
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/train.parquet"
TEST = ROOT / "data/test.parquet"
STRUCT = ROOT / "artifacts/structures.parquet"
OUT = ROOT / "artifacts/orphan_2m.csv"


def main():
    cols = ["ingest_lib", "normalized_smiles", "adduct", "precursor_mz"]
    df = pq.read_table(TRAIN, columns=cols).to_pandas()
    st = pd.read_parquet(STRUCT, columns=["normalized_smiles", "metric_key", "exact_mass"])
    df = df.merge(st, on="normalized_smiles", how="left")
    if df.metric_key.isna().any():
        sys.exit(f"metric_key missing for {int(df.metric_key.isna().sum())} rows: rebuild structures.parquet")
    df["multi"] = df.adduct.fillna("").str.match(r"^\[[2-9]M")
    print("rows", len(df), "| multimer spectra", int(df.multi.sum()))
    print(" ", df.loc[df.multi, "adduct"].value_counts().head(5).to_dict())

    g = df.groupby("metric_key").agg(n=("multi", "size"), n_multi=("multi", "sum"),
                                     libs=("ingest_lib", lambda s: ",".join(sorted(set(s)))),
                                     mass=("exact_mass", "first"))
    g["n_mono"] = g.n - g.n_multi
    orph = g[(g.n_multi > 0) & (g.n_mono == 0)]
    print("structures", len(g), "| with multimer spectra", int((g.n_multi > 0).sum()),
          "| multimer-only (orphans)", len(orph))
    print("  orphan libs", orph.libs.value_counts().head(5).to_dict())
    print("  orphan exact mass p10/p50/p90", orph.mass.quantile([.1, .5, .9]).round(1).tolist(),
          "| >470 Da", int((orph.mass > 470).sum()), "| >700 Da", int((orph.mass > 700).sum()))

    e = df[df.ingest_lib == "enveda-180"].copy()
    ge = e.groupby("metric_key").agg(n=("multi", "size"), n_multi=("multi", "sum"), mass=("exact_mass", "first"))
    ge["n_mono"] = ge.n - ge.n_multi
    print("enveda-180 structures", len(ge), "| share with multimer", round(float((ge.n_multi > 0).mean()), 3),
          "| exact mass p10/p50/p90", ge.mass.quantile([.1, .5, .9]).round(1).tolist())

    # Видимый тест: спектр -> строки enveda-180 с тем же аддуктом и precursor_mz (до 1e-4)
    e["pmz"] = (e.precursor_mz * 1e4).round().astype(np.int64)
    t = pd.read_parquet(TEST, columns=["molecule_id", "adduct", "precursor_mz"])
    t["pmz"] = (t.precursor_mz * 1e4).round().astype(np.int64)
    m = t.merge(e[["adduct", "pmz", "metric_key"]].drop_duplicates(), on=["adduct", "pmz"], how="left")
    keys = m.groupby("molecule_id").metric_key.agg(lambda s: set(s.dropna()))
    uniq = {next(iter(k)) for k in keys if len(k) == 1}
    gv = ge.loc[ge.index.isin(uniq)]
    print("visible test molecules", len(keys), "| mapped to one structure", len(uniq),
          "| of them: with multimer in train", int((gv.n_multi > 0).sum()),
          "| orphans", int(((gv.n_multi > 0) & (gv.n_mono == 0)).sum()),
          "| monomer spectra left, median", float(gv.n_mono.median()))
    orph.reset_index().to_csv(OUT, index=False)
    print("orphans ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
