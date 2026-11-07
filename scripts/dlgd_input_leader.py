"""DualLGD with the formula of our leader (EXPERIMENTS §74): molecules without an answer in the final list, as on the hidden test.

The model takes its atoms from the SMILES of the label, so the label is the leader itself; the true answer stays local.

  python scripts/dlgd_input_leader.py --out artifacts/kaggle/casmi_dlgd_input2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import dlgd_input as D
import make_frigid_x as F

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names = pd.read_parquet(ROOT / "artifacts/x1/frigid_x/c3_queries_x.parquet").name.tolist()
    (a.out / "ms").mkdir(parents=True, exist_ok=True)
    rows, drop = [], dict(has_answer=0, elements=0, adduct=0)
    for tag, (d, ans) in F.SETS.items():
        dump = json.loads((ROOT / d / "pseudo_dump.json").read_text())
        fin = json.loads((ROOT / d / "pseudo_dump_final.json").read_text())["lists"]["final"]
        A = pd.read_csv(ROOT / ans).set_index("molecule_id")
        t = pd.read_parquet(ROOT / d / "pseudo_comp/test.parquet")
        info = lambda s, k: (dump["smiles"].get(s) or {}).get(k)  # noqa: E731
        for n in names:
            if not n.startswith(tag):
                continue
            m = n.split(":")[1]
            lst = [s for s in fin[m] if s != "CCO"]
            if A.metric_key[m] in [info(s, "key") for s in lst]:
                drop["has_answer"] += 1
                continue
            lead = next((s for s in lst if info(s, "formula") and D.supported(info(s, "formula"))), None)
            if lead is None:
                drop["elements"] += 1
                continue
            s = D.pick(t[t.molecule_id == m].assign(ms2_mzs=lambda x: x.ms2_mzs.map(lambda v: json.loads(v) if isinstance(v, str) else v)))
            if s is None:
                drop["adduct"] += 1
                continue
            it = json.loads(s.ms2_normalized_intensities) if isinstance(s.ms2_normalized_intensities, str) else s.ms2_normalized_intensities
            spec = f"CASMI{tag}{m}"
            f = info(lead, "formula")
            (a.out / "ms" / f"{spec}.ms").write_text(D.ms_text(spec, f, float(s.precursor_mz), s.adduct, info(lead, "key"), lead, s.ms2_mzs, np.asarray(it)))
            rows.append(dict(dataset="CASMI", spec=spec, ionization=s.adduct, formula=f, smiles=lead, inchikey=info(lead, "key"), instrument="Orbitrap", true_formula=str(A.formula[m])))
    t = pd.DataFrame(rows)
    t.drop(columns="true_formula").to_csv(a.out / "labels_ours.tsv", sep="\t", index=False)
    (a.out / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-dlgd-input2", id="kratosyan/casmi-dlgd-input2", licenses=[dict(name="other")])))
    print(len(t), "формула лидера верна", int((t.formula == t.true_formula).sum()), "отсев", drop)


if __name__ == "__main__":
    main()
