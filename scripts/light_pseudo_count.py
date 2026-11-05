"""How many structures of the new libraries are not in train and weigh <= 500 Da? (TASKS «лёгкий псевдотест», EXPERIMENTS §65)

Key = first block of InChIKey (train column inchikey14; the metric key differs for ~1.6% of structures, so counts are approximate).
Library files are data: parsed as text or parquet, nothing from them is run. Aggregates only.

  python -I scripts/light_pseudo_count.py --out out.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "ext"
RDLogger.DisableLog("rdApp.*")


def train_keys(path: Path) -> set:
    f = pq.ParquetFile(path)
    keys = set()
    for g in range(f.num_row_groups):
        keys |= set(f.read_row_group(g, columns=["inchikey14"]).column(0).to_pylist())
    return keys


def msnlib() -> pd.DataFrame:
    t = pd.read_parquet(EXT / "msnlib_23494858/msnlib_ms2.parquet", columns=["inchikey", "smiles", "parent_mass", "adduct", "source_instrument", "description"])
    return pd.DataFrame(dict(key=t.inchikey.str[:14], smiles=t.smiles, mass=pd.to_numeric(t.parent_mass, errors="coerce"), adduct=t.adduct,
                             instrument=t.source_instrument, source=t.description))


def massbank() -> pd.DataFrame:
    rows, r = [], {}
    with open(EXT / "massbank_2026_03/MassBank_NISTformat.msp", errors="replace") as f:
        for ln in f:
            k, _, v = ln.partition(": ")
            if k == "Name":
                if r:
                    rows.append(r)
                r = {}
            elif k in ("InChIKey", "SMILES", "ExactMass", "Precursor_type", "Instrument_type", "DB#", "Spectrum_type"):
                r[k] = v.strip()
    rows.append(r)
    t = pd.DataFrame(rows)
    t = t[t.get("Spectrum_type", "MS2") == "MS2"]
    return pd.DataFrame(dict(key=t.InChIKey.str[:14], smiles=t.SMILES, mass=pd.to_numeric(t.ExactMass, errors="coerce"), adduct=t.Precursor_type,
                             instrument=t.Instrument_type, source=t["DB#"].str.extract(r"MSBNK-([A-Za-z0-9_]+)-", expand=False)))


def key_mass(s: str):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    return Chem.MolToInchiKey(m)[:14], Descriptors.ExactMolWt(m)


def gnps(jobs: int) -> pd.DataFrame:
    rows, r = [], {}
    with gzip.open(EXT / "gnps_2026_03/ALL_GNPS_NO_PROPOGATED.mgf.gz", "rt", errors="replace") as f:
        for ln in f:
            if ln.startswith("BEGIN IONS"):
                r = {}
            elif ln.startswith("END IONS"):
                if r.get("SMILES") not in (None, "", "N/A"):
                    rows.append(r)
            elif re.match(r"(SMILES|LIBRARYNAME|SOURCE_INSTRUMENT|ADDUCT|MSMANUFACTURER|MSMASSANALYZER)=", ln):
                k, _, v = ln.partition("=")
                r[k] = v.strip()
    t = pd.DataFrame(rows)
    u = t.SMILES.unique().tolist()
    with Pool(jobs) as p:
        km = dict(zip(u, p.map(key_mass, u, chunksize=2000)))
    return pd.DataFrame(dict(key=t.SMILES.map(lambda s: km[s][0]), smiles=t.SMILES, mass=t.SMILES.map(lambda s: km[s][1]), adduct=t.get("ADDUCT"),
                             instrument=t.get("MSMASSANALYZER"), source=t.get("LIBRARYNAME")))


def summary(t: pd.DataFrame, train: set) -> dict:
    t = t[t.key.notna() & (t.key.str.len() == 14)]
    new = t[~t.key.isin(train)]
    light = new[new.mass <= 500]
    per = light.groupby("key").size()
    u = light.drop_duplicates("key")
    return dict(spectra=len(t), structures=int(t.key.nunique()), not_in_train=int(new.key.nunique()), light=int(light.key.nunique()),
                light_spectra=len(light), light_ge2_spectra=int((per >= 2).sum()), mass_median=round(float(u.mass.median()), 1) if len(u) else None,
                top_sources=Counter(u.source.astype(str)).most_common(8), instruments=Counter(light.instrument.astype(str)).most_common(6),
                adducts=Counter(light.adduct.astype(str)).most_common(6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    ap.add_argument("--libs", default="msnlib,massbank")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    train = train_keys(a.train)
    res = dict(train_structures=len(train))
    for n in a.libs.split(","):
        t = gnps(a.jobs) if n == "gnps" else {"msnlib": msnlib, "massbank": massbank}[n]()
        res[n] = summary(t, train)
        print(n, json.dumps(res[n], ensure_ascii=False), flush=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
