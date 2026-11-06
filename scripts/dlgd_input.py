"""Input of the DualLGD kill test (EXPERIMENTS §69): light pseudotest molecules as .ms files and labels of the msg format.

One spectrum per molecule: [M+H]+ first, then [M+Na]+, then the most peaks (the model covers positive mode only, elements
C H O P N S Cl F). Molecules in the MassSpecGym train split are left out, their score would be memorised.

  python scripts/dlgd_input.py --out artifacts/kaggle/casmi_dlgd_input
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = {"C", "H", "O", "P", "N", "S", "Cl", "F"}
ADDUCT_ORDER = {"[M+H]+": 0, "[M+Na]+": 1}


def supported(formula: str) -> bool:
    return set(re.findall(r"[A-Z][a-z]?", formula)) <= ELEMENTS


def pick(spectra: pd.DataFrame):
    """Best spectrum of a molecule or None."""
    s = spectra[spectra.adduct.isin(ADDUCT_ORDER)]
    if s.empty:
        return None
    n = s.ms2_mzs.map(len)
    return s.assign(_a=s.adduct.map(ADDUCT_ORDER), _n=n).sort_values(["_a", "_n"], ascending=[True, False]).iloc[0]


def ms_text(spec: str, formula: str, parent: float, ion: str, ikey: str, smiles: str, mz, inten) -> str:
    head = [f">compound {spec}", f">formula {formula}", f">parentmass {parent:.4f}", f">ionization {ion}", ">InChi None", f">InChiKey {ikey}",
            f"#smiles {smiles}", "#instrumentation Orbitrap", f"#_FILE {spec}", "", ">ms2peaks"]
    return "\n".join(head + [f"{m:.4f} {i:.6f}" for m, i in zip(mz, inten)]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--msg-train", type=Path, default=ROOT / "artifacts/x1/dlgd_s1a/msg_train_ik14.txt")
    a = ap.parse_args()
    seen = set(a.msg_train.read_text().split())
    sets = [("r1l", ROOT / "artifacts/pseudo_light/answers.csv", ROOT / "artifacts/x1/r1l_v1/pseudo_comp/test.parquet", None),
            ("r1n", ROOT / "artifacts/pseudo/answers.csv", ROOT / "artifacts/x1/r1n_v1/pseudo_comp/test.parquet", 500.0)]
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    (a.out / "ms").mkdir(parents=True, exist_ok=True)
    rows, drop = [], {"msg_train": 0, "elements": 0, "adduct": 0, "heavy": 0}
    for tag, ans, spectra, limit in sets:
        t = pd.read_parquet(spectra)
        for r in pd.read_csv(ans).itertuples():
            smiles = str(r.smiles).split(",")[0]
            m = Chem.MolFromSmiles(smiles)
            if m is None or (limit and Descriptors.ExactMolWt(m) > limit):
                drop["heavy"] += 1
                continue
            if r.metric_key in seen:
                drop["msg_train"] += 1
                continue
            if not supported(r.formula):
                drop["elements"] += 1
                continue
            s = pick(t[t.molecule_id == r.molecule_id])
            if s is None:
                drop["adduct"] += 1
                continue
            spec = f"CASMI{tag}{r.molecule_id}"
            (a.out / "ms" / f"{spec}.ms").write_text(ms_text(spec, r.formula, s.precursor_mz, s.adduct, r.metric_key, smiles, s.ms2_mzs, np.asarray(s.ms2_normalized_intensities)))
            rows.append(dict(dataset="CASMI", spec=spec, ionization=s.adduct, formula=r.formula, smiles=smiles, inchikey=r.metric_key, instrument="Orbitrap", set=tag))
    t = pd.DataFrame(rows)
    t.drop(columns="set").to_csv(a.out / "labels_ours.tsv", sep="\t", index=False)
    print(len(t), t.set.value_counts().to_dict(), t.ionization.value_counts().to_dict(), "отсев", drop)


if __name__ == "__main__":
    main()
