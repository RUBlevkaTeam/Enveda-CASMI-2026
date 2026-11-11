"""FPNet H logits for every molecule of the three pseudotests (EXPERIMENTS §85): input of the wider isomer check.

  python scripts/make_pseudo_fpz.py       # dataset kratosyan/casmi-pseudo-fpz + kernel casmi26-pseudo-fpz

Same environment and model as the FRIGID kernel (make_frigid_x.py: head of casmi-c3-frigid0 run.py, FPNet H from
casmi-e1fpnet-hs0, casmi.gen3.prep.query_logits on all spectra of a molecule); the queries are all molecules of R1t, R1l
and R1n with their spectra, the true formula and the first two formulas of our final list. No FRIGID run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_frigid_x as F  # noqa: E402

BODY = r'''
import numpy as np
Xs = json.load(open(find("all_queries.json")))
from casmi.e1 import fpnet
from casmi.gen3.prep import query_logits
dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
B = fpnet.ModelBank([find("H/holdout_H.pt")], device=dev)
rows, zs = [], []
for q in Xs:
    sp = [dict(s, mz=np.asarray(s["mz"], np.float32), it=np.asarray(s["it"], np.float32)) for s in q.pop("spectra")]
    if not sp:
        continue
    zs.append(query_logits(B, sp))
    rows.append(q)
pd.DataFrame(rows).to_parquet(f"{OUT}/fpz_queries.parquet", index=False)
np.savez_compressed(f"{OUT}/fpz_all.npz", gid=np.array([r["gid"] for r in rows], np.int64), z=np.stack(zs).astype(np.float32))
log("FPZ DONE", len(rows))
'''


def queries() -> list:
    out, gid = [], 0
    for tag, (d, ans) in F.SETS.items():
        dump = json.loads((ROOT / d / "pseudo_dump.json").read_text())
        fin = json.loads((ROOT / d / "pseudo_dump_final.json").read_text())["lists"]["final"]
        a = pd.read_csv(ROOT / ans).set_index("molecule_id")
        t = pd.read_parquet(ROOT / d / "pseudo_comp/test.parquet")
        info = lambda s, k: (dump["smiles"].get(s) or {}).get(k)  # noqa: E731
        for m, g in t.groupby("molecule_id"):
            if m not in a.index or not isinstance(a.metric_key[m], str) or not isinstance(a.formula[m], str):
                continue
            forms = []
            for s in fin.get(m, [])[:3]:
                f = info(s, "formula")
                if f and f not in forms:
                    forms.append(f)
            spectra = []
            for r in g.itertuples():
                mz = json.loads(r.ms2_mzs) if isinstance(r.ms2_mzs, str) else list(r.ms2_mzs)
                it = json.loads(r.ms2_normalized_intensities) if isinstance(r.ms2_normalized_intensities, str) else list(r.ms2_normalized_intensities)
                ce = json.loads(r.collision_energy_ev) if isinstance(r.collision_energy_ev, str) else list(r.collision_energy_ev)
                spectra.append(dict(mz=[float(x) for x in mz], it=[float(x) for x in it], prec=float(r.precursor_mz), adduct=str(r.adduct),
                                    ce=float(np.mean(ce)) if len(ce) else None, ce_n=max(len(ce), 1),
                                    mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
            out.append(dict(gid=gid, name=f"{tag}:{m}", formula=str(a.formula[m]), key=str(a.metric_key[m]), a_formulas=forms[:2], spectra=spectra))
            gid += 1
    return out


def main() -> None:
    d = ROOT / "artifacts" / "kaggle" / "casmi_pseudo_fpz"
    d.mkdir(exist_ok=True)
    q = queries()
    (d / "all_queries.json").write_text(json.dumps(q))
    (d / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-pseudo-fpz", id="kratosyan/casmi-pseudo-fpz", licenses=[dict(name="other")])))
    run = (F.SRC / "run.py").read_text()
    line = [x for x in run.split("\n") if x.startswith("PREP = ")][0]
    head = run[:run.index("\nDEV = ")].replace(line, 'PREP = [f"{OUT}/fpz_queries.parquet", f"{OUT}/fpz_all.npz"]')
    k = ROOT / "artifacts" / "kaggle" / "pseudo_fpz_kernel"
    k.mkdir(exist_ok=True)
    (k / "run.py").write_text(head + "\n" + BODY)
    meta = json.loads((F.SRC / "kernel-metadata.json").read_text())
    meta.update(id="kratosyan/casmi26-pseudo-fpz", title="casmi26-pseudo-fpz", dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-pseudo-fpz"],
                kernel_sources=meta["kernel_sources"] + ["kratosyan/casmi-e1fpnet-hs0"])
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(q), pd.Series([x["name"][:3] for x in q]).value_counts().to_dict(), "spectra", sum(len(x["spectra"]) for x in q))


if __name__ == "__main__":
    main()
