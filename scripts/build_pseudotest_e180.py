"""timsTOF pseudotest from the Enveda-180 Zenodo release (EXPERIMENTS §72): structures out of train, the instrument of the hidden test.

The release has the raw peaks of train; positive m/z get −0.000548 Da, as the hidden test has. Same output as build_pseudotest.py.
Evaluation only. The chemistry is synthetic, the hidden test is natural products.

  python scripts/build_pseudotest_e180.py --src artifacts/x1/e180_s0/enveda-180_nontrain.parquet --out <dir> --n 150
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
import build_pseudotest as bp
from casmi.metric import metric_ik14

ELECTRON = 0.000548
ADDUCTS = {**bp.ADDUCTS, "[M+CH2O2-H]-": "[M+CH2O2-H]-"}


def energies(s: str) -> np.ndarray:
    return np.array(sorted({abs(float(x)) for x in str(s).split(",") if x.strip()}), np.float64)


def spectrum_row(mid: str, r, key: str) -> dict | None:
    mz, it = np.asarray(r.mzs, np.float64), np.asarray(r.intensities, np.float64)
    if len(mz) < 3 or it.max() <= 0:
        return None
    pos = r.adduct.endswith("+")
    shift = ELECTRON if pos else 0.0
    o = np.argsort(mz, kind="stable")
    ce = energies(r.collision_energies)
    return dict(molecule_id=mid, spectrum_id="s_" + bp._hex(str(r.title) + key, 8), ms2_mzs=mz[o] - shift, ms2_normalized_intensities=it[o] / it.max(),
                base_peak_intensity=float(it.max()), adduct=r.adduct, ionization_mode="positive" if pos else "negative", instrument_type="timsTOF",
                precursor_mz=float(r.pepmass) - shift, collision_energy_orig=str(r.collision_energies), collision_energy_ev=ce, collision_energy_orig_units="eV")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    t = pd.read_parquet(a.src)
    t["adduct"] = t.adduct.map(ADDUCTS)
    t = t[t.adduct.notna()].copy()
    t["key"] = t.smiles.map({s: metric_ik14(s) for s in t.smiles.unique()})
    t = t[t.key.notna()]
    f = pq.ParquetFile(a.train)
    parts = [f.read_row_group(g, columns=["inchikey14", "normalized_smiles", "molecular_formula"]).to_pandas().drop_duplicates("normalized_smiles") for g in range(f.num_row_groups)]
    ts = pd.concat(parts).drop_duplicates("normalized_smiles")
    ts["formula"] = ts.molecular_formula.astype(str).str.replace(r"[+-]\d*$", "", regex=True)
    near = ts[ts.formula.isin(set(t.formula))]
    print("структур train тех же формул:", len(near), flush=True)
    tk = {metric_ik14(s) for s in near.normalized_smiles.astype(str)} | set(ts.inchikey14.astype(str))
    t = t[~t.key.isin(tk)]
    keys = sorted(t.key.unique())
    print("вне train по ключу метрики:", len(keys), flush=True)
    rng = np.random.default_rng(a.seed)
    keys = sorted(rng.permutation(keys)[:a.n])
    rows, ans = [], []
    for key in keys:
        g = t[t.key == key]
        g = g.iloc[rng.permutation(len(g))].head(a.max_spectra)
        mid = "e_" + bp._hex(key, 6)
        got = [x for x in (spectrum_row(mid, r, key) for r in g.itertuples()) if x]
        if not got:
            continue
        rows += got
        s = g.smiles.iloc[0]
        ans.append(dict(molecule_id=mid, smiles=s, metric_key=key, formula=g.formula.iloc[0], contributor="enveda180", n_spectra=len(got),
                        adducts=";".join(sorted(set(g.adduct))), instruments="timsTOF", mass=round(Descriptors.ExactMolWt(Chem.MolFromSmiles(s)), 3)))
    a.out.mkdir(parents=True, exist_ok=True)
    te, an = pd.DataFrame(rows), pd.DataFrame(ans)
    te.to_parquet(a.out / "pseudo_test.parquet", index=False)
    an.to_csv(a.out / "answers.csv", index=False)
    an[["molecule_id"]].assign(smiles="CCO").to_csv(a.out / "pseudo_sample_submission.csv", index=False)
    print(f"псевдотест timsTOF: {len(an)} молекул, {len(te)} спектров; масса медиана {an.mass.median()}, > 500: {(an.mass > 500).mean():.2f}; "
          f"аддукты {te.adduct.value_counts().to_dict()}; пиков медиана {te.ms2_mzs.map(len).median()}")


if __name__ == "__main__":
    main()
