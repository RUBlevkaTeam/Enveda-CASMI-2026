"""Where the fork loses answers and what the isomer layer can still recover (EXPERIMENTS §100; offline, R1t / R1l / R1n).

  .venv/bin/python scripts/fork_error_decomp.py

Fork lists = baseline_submission.csv of casmi26-fork-pseudo v2 (built-in zz3t3rn41 v2 pipeline). For each molecule: place of the answer
in the fork list (1 / 2-3 / 4-25 / absent), whether the fork leader has the answer's formula, whether the answer's formula is anywhere
in the list, and the answer's rank among ALL PubChem isomers of its formula by FPNet, MSNet-DANN (m0), DreaMS-MSNet epoch 6 (m1) and the
z-sum ensembles. The rank among isomers bounds what an isomer layer can do: an absent answer ranked k-th among isomers can enter the
list only if the layer inserts >= k isomers. Split: all / precursor mass <= 500 (the hidden test is lighter than the pseudotests).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
TAGS = ["pcdann", "dreamse6"]
kc = {}


def kf(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = (Chem.MolToInchiKey(m)[:14], CalcMolFormula(m)) if m else (None, None)
    return kc[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -3.0) if ok.sum() > 1 else np.zeros(len(v))


fork = pd.read_csv(ROOT / "artifacts/x1/fork_pseudo_v2/baseline_submission.csv")
fl = dict(zip(fork.molecule_id.astype(str), fork.smiles.astype(str)))
te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
meta = te.groupby("molecule_id").agg(adduct=("adduct", "first"), pmz=("precursor_mz", "first"), nspec=("spectrum_id", "count"))
rows = []
for tag in ("r1t", "r1l", "r1n"):
    F = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, [{} for _ in TAGS]
    for f in sorted(F.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        for j, t in enumerate(TAGS):
            g = f.with_name(f.name.replace("sets_", f"scores_{t}_"))
            if g.exists():
                sc[j].update(json.loads(g.read_text()))
    for name, out in sets.items():
        mid = name.split(":", 1)[1]
        fid = f"{tag}_{mid}"
        if fid not in fl:
            continue
        ans_s, ans = [(s, k) for s, k, _, y in out if y == 1][0]
        form = kf(ans_s)[1]
        toks = [x for x in fl[fid].split(";") if x and x != "CCO"][:25]
        lk, forms = [], []
        for x in toks:
            k, f = kf(x)
            if k and k not in lk:
                lk.append(k)
                forms.append(f)
        place = lk.index(ans) + 1 if ans in lk else 0
        smis = [s for s, *_ in out]
        lab = np.array([y for *_, y in out])
        cols = {"fpnet": np.array([f for _, _, f, _ in out], float)}
        for j, t in enumerate(TAGS):
            d = sc[j].get(name) or {}
            cols[t] = np.array([np.nan if d.get(x) is None else d.get(x) for x in smis], float)
        cols["fp+m0"] = z(cols["fpnet"]) + z(cols["pcdann"])
        cols["fp+m0+m1"] = z(cols["fpnet"]) + z(cols["pcdann"]) + z(cols["dreamse6"])
        rk = {}
        for c, v in cols.items():
            v = np.where(np.isfinite(v), v, -1e9)
            rk[c] = int((v > v[lab == 1][0]).sum()) + 1
        m = meta.loc[fid]
        rows.append(dict(set=tag, place=place, lead_form_ok=bool(forms) and forms[0] == form, form_in_list=form in forms,
                         n_iso=len(out), light=m.pmz <= 500, adduct=m.adduct, **{f"rk_{c}": r for c, r in rk.items()}))
df = pd.DataFrame(rows)


def bucket(p):
    return "1" if p == 1 else "2-3" if p in (2, 3) else "4-25" if p else "absent"


df["bucket"] = df.place.map(bucket)
for title, sub in (("ALL", df), ("PRECURSOR m/z <= 500 (LB-like)", df[df.light])):
    print(f"\n===== {title}: n {len(sub)}  (R1t {int((sub.set == 'r1t').sum())}, R1l {int((sub.set == 'r1l').sum())}, R1n {int((sub.set == 'r1n').sum())})")
    print("place of the answer in the fork list:", sub.bucket.value_counts().reindex(["1", "2-3", "4-25", "absent"]).fillna(0).astype(int).to_dict(),
          f"| fork MRR {np.mean([1 / p if p else 0 for p in sub.place]):.3f}")
    ab = sub[sub.place == 0]
    print(f"absent {len(ab)}: leader formula = answer formula {int(ab.lead_form_ok.sum())}, answer formula somewhere in the list "
          f"{int(ab.form_in_list.sum())}, median isomers of the formula {int(ab.n_iso.median()) if len(ab) else 0}")
    for c in ("fpnet", "pcdann", "dreamse6", "fp+m0", "fp+m0+m1"):
        r = ab[f"rk_{c}"]
        print(f"  absent answers by rank among isomers, {c:9s}: 1: {int((r == 1).sum()):3d} | 2-3: {int(r.between(2, 3).sum()):3d} | "
              f"4-10: {int(r.between(4, 10).sum()):3d} | 11-25: {int(r.between(11, 25).sum()):3d} | 26-100: {int(r.between(26, 100).sum()):3d} | "
              f">100: {int((r > 100).sum()):3d}")
    wrong1 = sub[sub.place > 1]
    print(f"answer in the list but not first ({len(wrong1)}): leader formula = answer formula {int(wrong1.lead_form_ok.sum())}; "
          f"ensemble fp+m0+m1 ranks the answer 1st among isomers in {int((wrong1['rk_fp+m0+m1'] == 1).sum())}")
    ok1 = sub[sub.place == 1]
    print(f"answer first ({len(ok1)}): ensemble fp+m0+m1 also 1st among isomers in {int((ok1['rk_fp+m0+m1'] == 1).sum())}")
    print("by adduct (n, fork MRR, absent):", {a: (len(g), round(float(np.mean([1 / p if p else 0 for p in g.place])), 3), int((g.place == 0).sum()))
                                              for a, g in sub.groupby("adduct") if len(g) >= 5})
