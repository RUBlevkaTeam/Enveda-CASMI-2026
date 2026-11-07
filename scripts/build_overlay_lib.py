"""Reference spectra of structures out of train for the overlay probe (EXPERIMENTS §75): Enveda-180 Zenodo, MSnLib, MassBank, GNPS.

Enveda-180 positive m/z get −0.000548 Da, as the hidden test has. GNPS-ALKYLAMINES and salts stay out. Library files are parsed as data.

  python scripts/build_overlay_lib.py --out artifacts/kaggle/casmi_overlay_lib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_pseudotest_light as L

ELECTRON = 0.000548


def enveda() -> pd.DataFrame:
    t = pd.read_parquet(ROOT / "artifacts/x1/e180_s0/enveda-180_nontrain.parquet", columns=["smiles", "pepmass", "adduct", "ionmode", "mzs", "intensities"])
    pos = t.ionmode.str.contains("Positive")
    shift = np.where(pos, ELECTRON, 0.0)
    return pd.DataFrame(dict(source="enveda180", smiles=t.smiles, prec=pd.to_numeric(t.pepmass) - shift, mode=np.where(pos, 1, -1),
                             mz=[np.asarray(m, np.float32) - np.float32(s) for m, s in zip(t.mzs, shift)], it=[np.asarray(i, np.float32) for i in t.intensities]))


def libs() -> pd.DataFrame:
    rows = L.read_massbank(5) + L.read_msnlib(5) + L.read_gnps(5)
    return pd.DataFrame([dict(source=r["source"], smiles=r["smiles"], prec=r["prec"], mode=1 if r["adduct"].endswith("+") else -1,
                              mz=np.array([p[0] for p in r["peaks"]], np.float32), it=np.array([p[1] for p in r["peaks"]], np.float32)) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    f = pq.ParquetFile(a.train)
    train = set()
    for g in range(f.num_row_groups):
        train |= set(f.read_row_group(g, columns=["inchikey14"]).column(0).to_pylist())
    t = pd.concat([enveda(), libs()], ignore_index=True)
    t = t[~t.smiles.str.contains(r"[*|.]", regex=True)]
    key = {}
    for s in t.smiles.unique():
        m = Chem.MolFromSmiles(s)
        key[s] = Chem.MolToInchiKey(m)[:14] if m else None
    t["key"] = t.smiles.map(key)
    t = t[t.key.notna() & ~t.key.isin(train)]
    print(t.groupby("source").agg(spectra=("key", "size"), structures=("key", "nunique")).to_string())
    a.out.mkdir(parents=True, exist_ok=True)
    t["mz"] = [x.tolist() for x in t.mz]
    t["it"] = [x.tolist() for x in t.it]
    t.to_parquet(a.out / "overlay_lib.parquet", index=False)
    print(len(t), t.key.nunique(), round((a.out / "overlay_lib.parquet").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
