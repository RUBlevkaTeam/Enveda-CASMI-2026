"""FRIGID on our labelled molecules (EXPERIMENTS §74): the 40 of the DualLGD test plus 20 of R1t without an answer in the lists.

  python scripts/make_frigid_x.py     # dataset folder casmi_frigid_x and kernel casmi26-frigid-x

Reuses the kernel casmi-c3-frigid0 (assets, runner casmi.gen3.frigid_run). New here: the condition is FPNet H on these spectra
and the formulas are the true one (ours_truef) and the first formulas of our final list (ours).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "kaggle" / "casmi-c3-frigid0"
SETS = {"r1l": ("artifacts/x1/r1l_v1", "artifacts/pseudo_light/answers.csv"), "r1n": ("artifacts/x1/r1n_v1", "artifacts/pseudo/answers.csv"),
        "r1t": ("artifacts/x1/r1t_v1", "artifacts/pseudo_e180/answers.csv")}

BODY = r'''
import numpy as np
ensure = None
Xs = json.load(open(find("x_queries.json")))
from casmi.e1 import fpnet
from casmi.gen3 import cond
from casmi.gen3.prep import query_logits
dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
B = fpnet.ModelBank([find("H/holdout_H.pt")], device=dev)
rows, zs = [], []
for q in Xs:
    sp = [dict(s, mz=np.asarray(s["mz"], np.float32), it=np.asarray(s["it"], np.float32)) for s in q.pop("spectra")]
    zs.append(query_logits(B, sp))
    rows.append(dict(q, true_ecfp4=cond.ecfp4_true(q["smiles"]) or []))
del B
__import__("torch").cuda.empty_cache()
pd.DataFrame(rows).to_parquet(f"{OUT}/c3_queries_x.parquet", index=False)
np.savez_compressed(f"{OUT}/c3_z_x.npz", gid=np.array([r["gid"] for r in rows], np.int64), z=np.stack(zs))
log("запросов", len(rows), "| правило", rule)
ps = [frigid(f"x{k}", k, "--sets", "clean", "--variants", "ours_truef", "ours", "--cond-rule", rule, "--budget", "128", "--part", f"{k}/2",
             "--hours", "6", "--score-workers", "1", "--device", "cuda", wait=False) for k in (0, 1)]
for p in ps:
    p.wait()
    frigid_tail(p)
json.dump(dict(rc=[p.returncode for p in ps], rule=rule, n=len(rows)), open(f"{OUT}/frigid_x_done.json", "w"))
log("готово")
'''


def queries() -> list:
    lab = pd.read_csv(ROOT / "artifacts/kaggle/casmi_dlgd_input/labels_ours.tsv", sep="\t")
    want = {"r1l": set(), "r1n": set(), "r1t": set()}
    for s in lab.spec:
        want[s[5:8]].add(s[8:])
    out, gid = [], 0
    for tag, (d, ans) in SETS.items():
        dump = json.loads((ROOT / d / "pseudo_dump.json").read_text())
        fin = json.loads((ROOT / d / "pseudo_dump_final.json").read_text())["lists"]["final"]
        a = pd.read_csv(ROOT / ans).set_index("molecule_id")
        t = pd.read_parquet(ROOT / d / "pseudo_comp/test.parquet")
        info = lambda s, k: (dump["smiles"].get(s) or {}).get(k)  # noqa: E731
        ids = sorted(want[tag])
        if tag == "r1t":
            absent = [m for m in a.index if a.metric_key[m] not in [info(s, "key") for s in fin.get(m, [])]]
            ids = sorted(np.random.default_rng(0).permutation(absent)[:20])
        for m in ids:
            forms = []
            for s in fin.get(m, [])[:3]:
                f = info(s, "formula")
                if f and f not in forms:
                    forms.append(f)
            spectra = []
            for r in t[t.molecule_id == m].itertuples():
                mz = json.loads(r.ms2_mzs) if isinstance(r.ms2_mzs, str) else list(r.ms2_mzs)
                it = json.loads(r.ms2_normalized_intensities) if isinstance(r.ms2_normalized_intensities, str) else list(r.ms2_normalized_intensities)
                ce = json.loads(r.collision_energy_ev) if isinstance(r.collision_energy_ev, str) else list(r.collision_energy_ev)
                spectra.append(dict(mz=[float(x) for x in mz], it=[float(x) for x in it], prec=float(r.precursor_mz), adduct=str(r.adduct),
                                    ce=float(np.mean(ce)) if len(ce) else None, ce_n=max(len(ce), 1), mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
            out.append(dict(gid=gid, set="clean", name=f"{tag}:{m}", smiles=str(a.smiles[m]).split(",")[0], formula=str(a.formula[m]), key=str(a.metric_key[m]),
                            v14=str(a.metric_key[m]), a_formulas=forms[:2], spectra=spectra))
            gid += 1
    return out


def main() -> None:
    d = ROOT / "artifacts" / "kaggle" / "casmi_frigid_x"
    d.mkdir(exist_ok=True)
    q = queries()
    (d / "x_queries.json").write_text(json.dumps(q))
    (d / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-frigid-x", id="kratosyan/casmi-frigid-x", licenses=[dict(name="other")])))
    run = (SRC / "run.py").read_text()
    line = [x for x in run.split("\n") if x.startswith("PREP = ")][0]
    head = run[:run.index("\nDEV = ")].replace(line, 'PREP = [f"{OUT}/c3_queries_x.parquet", f"{OUT}/c3_z_x.npz"]')
    k = ROOT / "artifacts" / "kaggle" / "frigid_x_kernel"
    k.mkdir(exist_ok=True)
    (k / "run.py").write_text(head + "\n" + BODY)
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta.update(id="kratosyan/casmi26-frigid-x", title="casmi26-frigid-x", dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-frigid-x"],
                kernel_sources=meta["kernel_sources"] + ["kratosyan/casmi-e1fpnet-hs0"])
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(q), pd.Series([x["name"][:3] for x in q]).value_counts().to_dict(), "формул лидера", sum(bool(x["a_formulas"]) for x in q), "верная в них",
          sum(x["formula"] in x["a_formulas"] for x in q), "спектров", sum(len(x["spectra"]) for x in q))


if __name__ == "__main__":
    main()
