"""Offline rules for MSNet+FPNet PubChem candidates in our final lists (R1t full isomer sets, EXPERIMENTS §86).

  .venv/bin/python scripts/sim_msnet_insert.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "r1t"
D = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{TAG}")
sets, sc = {}, {}
for f in sorted(D.glob("sets_*.json")):
    sets.update(json.loads(f.read_text()))
    sc.update(json.loads(f.with_name(f.name.replace("sets_", "scores_f0_both_hard_")).read_text()))
sub = pd.read_csv(f"artifacts/x1/{TAG}_v1/submission.csv")
from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")
kc = {}


def k(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
    return kc[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))


rows = []
for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
    name = f"{TAG}:" + mid
    if name not in sets:
        continue
    out = sets[name]
    ans = [kk for _, kk, _, y in out if y == 1][0]
    keys = [kk for _, kk, _, _ in out]
    fz = np.array([f for _, _, f, _ in out], float)
    ms = np.array([np.nan if (sc.get(name) or {}).get(s) is None else sc[name][s] for s, *_ in out], float)
    comb = z(fz) + z(ms)
    o = np.argsort(-comb, kind="stable")
    lk = [k(x) for x in smis.split(";") if x and x != "CCO"][:25]
    rows.append(dict(ans=ans, lk=lk, ranked=[keys[i] for i in o[:10]], gap=float(comb[o[0]] - comb[o[1]]) if len(o) > 1 else 0.0,
                     top=float(comb[o[0]])))


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst else 0.0


base = np.mean([rr(r["lk"], r["ans"]) for r in rows])
print(TAG, "n", len(rows), "base MRR %.4f" % base, "| PubChem MSNet+FPNet alone %.4f" % np.mean([rr(r["ranked"], r["ans"]) for r in rows]))
for n in (1, 2, 3):
    for pos in (1, 2, 3, 5):
        new = []
        for r in rows:
            ins = [x for x in r["ranked"] if x not in r["lk"]][:n]
            new.append(rr((r["lk"][:pos - 1] + ins + r["lk"][pos - 1:])[:25], r["ans"]))
        print(f"top{n} not in list -> place {pos}: {np.mean(new) - base:+.4f}")
for g in (0.5, 1.0, 1.5, 2.0, 3.0):
    new = []
    for r in rows:
        ins = [x for x in r["ranked"] if x not in r["lk"]][:1]
        pos = 1 if (r["gap"] >= g and r["ranked"][0] not in r["lk"]) else 3
        new.append(rr((r["lk"][:pos - 1] + ins + r["lk"][pos - 1:])[:25], r["ans"]))
    print(f"gap>={g}: place 1 else 3: {np.mean(new) - base:+.4f}")

print("--- RRF merge of our list and the MSNet+FPNet PubChem ranking (top 10)")
for kk in (1, 3, 10):
    for w in (0.25, 0.5, 1.0):
        new = []
        for r in rows:
            sc_ = {}
            for i, x in enumerate(r["lk"]):
                sc_[x] = sc_.get(x, 0) + 1 / (kk + i + 1)
            for i, x in enumerate(r["ranked"]):
                sc_[x] = sc_.get(x, 0) + w / (kk + i + 1)
            new.append(rr(sorted(sc_, key=lambda x: -sc_[x])[:25], r["ans"]))
        print(f"k {kk} w {w}: {np.mean(new) - base:+.4f}")
