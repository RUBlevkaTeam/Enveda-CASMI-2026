"""FPNet H logits for the R1h pseudotest molecules (EXPERIMENTS §115): where our own retriever ranks the answer among all PubChem isomers.

  python scripts/make_pseudo_fpz_h.py     # dataset kratosyan/casmi-pseudo-fpz-h + kernel casmi26-pseudo-fpz-h

Same kernel as scripts/make_pseudo_fpz.py (§85); queries are the 333 R1h molecules with their spectra and the true formula.
Then: scripts/isomer_top_local.py --fpz artifacts/pseudo_h/fpz --tag r1h.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_frigid_x as F  # noqa: E402
import make_pseudo_fpz as P  # noqa: E402


def queries() -> list:
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    a["molecule_id"] = a.molecule_id.astype(str)
    a = a.set_index("molecule_id")
    t = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    out = []
    for gid, (m, g) in enumerate(t.groupby(t.molecule_id.astype(str))):
        spectra = []
        for r in g.itertuples():
            ce = [float(x) for x in np.atleast_1d(r.collision_energy_ev)] if r.collision_energy_ev is not None else []
            spectra.append(dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities], prec=float(r.precursor_mz), adduct=str(r.adduct),
                                ce=float(np.mean(ce)) if len(ce) else None, ce_n=max(len(ce), 1), mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
        out.append(dict(gid=gid, name=f"r1h:{m}", formula=CalcMolFormula(Chem.MolFromSmiles(a.smiles[m])), key=str(a.ik14[m]), a_formulas=[], spectra=spectra))
    return out


def main() -> None:
    d = ROOT / "artifacts/kaggle/casmi_pseudo_fpz_h"
    d.mkdir(exist_ok=True)
    q = queries()
    (d / "all_queries.json").write_text(json.dumps(q))
    (d / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-pseudo-fpz-h", id="kratosyan/casmi-pseudo-fpz-h", licenses=[dict(name="other")])))
    run = (F.SRC / "run.py").read_text()
    line = [x for x in run.split("\n") if x.startswith("PREP = ")][0]
    head = run[:run.index("\nDEV = ")].replace(line, 'PREP = [f"{OUT}/fpz_queries.parquet", f"{OUT}/fpz_all.npz"]')
    k = ROOT / "artifacts/kaggle/pseudo_fpz_h_kernel"
    k.mkdir(exist_ok=True)
    (k / "run.py").write_text(head + "\n" + P.BODY)
    meta = json.loads((F.SRC / "kernel-metadata.json").read_text())
    meta.update(id="kratosyan/casmi26-pseudo-fpz-h", title="casmi26-pseudo-fpz-h", dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-pseudo-fpz-h"],
                kernel_sources=meta["kernel_sources"] + ["kratosyan/casmi-e1fpnet-hs0"], is_private=True)
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(q), "spectra", sum(len(x["spectra"]) for x in q), "ce none", sum(s["ce"] is None for x in q for s in x["spectra"]))


if __name__ == "__main__":
    main()
