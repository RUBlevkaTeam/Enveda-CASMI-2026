"""Layers on the FORK's lists of the pseudotests (TASKS: evaluate on the fork, not on A0): offline, R1t / R1l / R1n.

  .venv/bin/python scripts/sim_fork_lists.py [coverage|eval]

Fork lists = baseline_submission.csv of kratosyan/casmi26-fork-pseudo v2 (zz3t3rn41 v2 built-in pipeline on fpz_test, ids <set>_<id>).
Isomer pools with MSNet-DANN scores: the true-formula set (msnet_isomer_check full) or the A0 wrong-formula sets (two_formula sets);
a fork leader formula with neither -> missing (built by `sets` of two_formula_check on demand).
Variants: full RRF (k 10, w 0.25) and leader frozen (places 2-25 fused) at several (k, w); second formula (union of the first two
formulas of the fork list).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
TF = Path("/mnt/raid/ashot/gen/msnet_check/two_formula")
FORK = ROOT / "artifacts/x1/fork_pseudo_v2/baseline_submission.csv"
EXTRA = Path("/mnt/raid/ashot/gen/msnet_check/fork_sets")
kc = {}


def kf(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = (Chem.MolToInchiKey(m)[:14], CalcMolFormula(m)) if m else (None, None)
    return kc[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst else 0.0


def rrf(lk, ranked, k=10, w=0.25):
    sc = {}
    for i, x in enumerate(lk):
        sc[x] = sc.get(x, 0) + 1 / (k + i + 1)
    for i, x in enumerate(ranked):
        sc[x] = sc.get(x, 0) + w / (k + i + 1)
    return sorted(sc, key=lambda x: -sc[x])[:25]


def rank_all(pool):
    if not pool:
        return []
    c = z([p[1] for p in pool]) + sum(z([np.nan if p[2][j] is None else p[2][j] for p in pool]) for j in range(len(MS)))
    return [pool[i][0] for i in np.argsort(-c, kind="stable")]


def top10(pool):
    if not pool:
        return []
    c = z([p[1] for p in pool]) + sum(z([np.nan if p[2][j] is None else p[2][j] for p in pool]) for j in range(len(MS)))
    return [pool[i][0] for i in np.argsort(-c, kind="stable")[:10]]


q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
wrong = json.loads((TF / "sets.json").read_text())
MS = os.environ.get("MS", "pcdann").split(",")   # MSNet score tags; several -> sum of their z-scores (ensemble)


def ms_load(d: Path, tag: str) -> dict:
    f = d / f"scores_{tag}.json"
    return json.loads(f.read_text()) if f.exists() else {}


wms = [ms_load(TF, t) for t in MS]
if (EXTRA / "sets.json").exists():
    wrong.update(json.loads((EXTRA / "sets.json").read_text()))
    for j, t in enumerate(MS):
        wms[j].update(ms_load(EXTRA, t))


def msv(dicts, key, s):
    return tuple((d.get(key) or {}).get(s) for d in dicts)
fork = pd.read_csv(FORK)
fl = dict(zip(fork.molecule_id.astype(str), fork.smiles.astype(str)))
rows, missing = [], []
for tag in ("r1t", "r1l", "r1n"):
    F = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, [{} for _ in MS]
    for f in sorted(F.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        for j, t in enumerate(MS):
            g = f.with_name(f.name.replace("sets_", f"scores_{t}_"))
            if g.exists():
                sc[j].update(json.loads(g.read_text()))
    for name in sets:
        mid = name.split(":", 1)[1]
        if f"{tag}_{mid}" not in fl:
            continue
        ans = [kk for _, kk, _, y in sets[name] if y == 1][0]
        toks = [x for x in fl[f"{tag}_{mid}"].split(";") if x and x != "CCO"][:25]
        lk, forms, lkf = [], [], []
        for x in toks:
            k, f = kf(x)
            if k and k not in lk:
                lk.append(k)
                lkf.append(f)
                if f not in forms:
                    forms.append(f)
        pools = []
        for f in forms[:2]:
            if f == q.formula[name]:
                pools.append([(kk, fz, msv(sc, name, s)) for s, kk, fz, _ in sets[name]])
            elif f"{name}|{f}" in wrong:
                pools.append([(kk, fz, msv(wms, f"{name}|{f}", s)) for s, kk, fz, _ in wrong[f"{name}|{f}"]])
            else:
                pools.append(None)
                missing.append((name, f, len(pools) - 1))
        rows.append(dict(set=tag, name=name, ans=ans, lk=lk, pools=pools, lkf=lkf, lead_ok=bool(forms) and forms[0] == q.formula[name]))

if len(sys.argv) > 1 and sys.argv[1] == "coverage":
    for tag in ("r1t", "r1l", "r1n"):
        g = [r for r in rows if r["set"] == tag]
        m1 = sum(1 for r in g if r["pools"] and r["pools"][0] is None)
        m2 = sum(1 for r in g if len(r["pools"]) > 1 and r["pools"][1] is None)
        print(f"{tag}: n {len(g)} | leader formula = true {sum(r['lead_ok'] for r in g)} | pool missing: 1st formula {m1}, 2nd {m2}")
    json.dump(sorted({(n, f) for n, f, _ in missing}), open("/mnt/raid/ashot/gen/msnet_check/fork_missing.json", "w"))
    sys.exit()

if len(sys.argv) > 1 and sys.argv[1] == "adduct":
    # EXPERIMENTS §100: the pseudotests differ from the test in adducts (R1t: 56 of 150 molecules [M+NH4]+, test ~0.3% of spectra).
    # Per-molecule Δ of each variant, by adduct, and the totals reweighted to the visible test's spectrum adduct shares.
    TEST_SHARE = {"[M+H]+": 959, "[M-H]-": 193, "[M+CH2O2-H]-": 31, "[M+Na]+": 22, "[M+NH4]+": 4, "[M+K]+": 2, "[M+Cl]-": 2}
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    add = te.groupby("molecule_id").adduct.agg(lambda v: v.value_counts().index[0]).to_dict()
    V = (("base", None, 0, 0), ("full k10 w0.25", "full", 10, 0.25), ("frozen k10 w0.25", "fr", 10, 0.25),
         ("frozen k10 w0.5", "fr", 10, 0.5), ("swap leader", "swap", 0, 0), ("frozen w0.5 PubChem-only", "frpc", 10, 0.5),
         ("reorder-only w0.5", "ro", 10, 0.5), ("reorder-only w1.0", "ro", 10, 1.0), ("reorder-only w2.0", "ro", 10, 2.0))
    out = []
    for r in rows:
        lk, a = r["lk"], r["ans"]
        ranked = top10(r["pools"][0] if r["pools"] and r["pools"][0] else [])
        d = {"set": r["set"], "name": r["name"], "adduct": add[r["name"].replace(":", "_", 1)], "base": rr(lk, a)}
        for lab, kind, k, w in V[1:]:
            if kind == "swap":
                nw = lk if not ranked or ranked[0] == lk[0] else ([ranked[0], lk[0]] + [x for x in lk[1:] if x != ranked[0]])[:25]
            elif kind == "ro":
                # §106: no PubChem insertion — only the fork's own candidates of the leader formula are re-ordered (leader frozen)
                own = set(lk)
                ro = [x for x in rank_all(r["pools"][0] if r["pools"] and r["pools"][0] else []) if x in own]
                nw = rrf(lk, ro, k, w) if ro else lk
                if lk:
                    nw = ([lk[0]] + [x for x in nw if x != lk[0]])[:25]
            elif kind == "frpc":
                # §102: entries of the leader's formula that are not PubChem isomers (fork-generated variants) leave places 2-25
                pc = {kk for kk, *_ in r["pools"][0]} if r["pools"] and r["pools"][0] else None
                lf = r["lkf"][0] if r["lkf"] else None
                lk2 = lk if pc is None else [lk[0]] + [x for x, f in zip(lk[1:], r["lkf"][1:]) if f != lf or x in pc]
                nw = rrf(lk2, ranked, k, w) if ranked else lk2
                if lk:
                    nw = ([lk[0]] + [x for x in nw if x != lk[0]])[:25]
            else:
                nw = rrf(lk, ranked, k, w) if ranked else lk
                if kind == "fr" and lk:
                    nw = ([lk[0]] + [x for x in nw if x != lk[0]])[:25]
            d[lab] = rr(nw, a) - d["base"]
        out.append(d)
    o_ = pd.DataFrame(out)
    if os.environ.get("DUMP"):
        o_.to_csv(os.environ["DUMP"], index=False)
    labs = [v[0] for v in V]
    print("by adduct (all sets): n, base MRR, Δ of each variant")
    print(o_.groupby("adduct")[labs].agg(["mean"]).round(4).assign(n=o_.groupby("adduct").size()).to_string())
    for g, sub in [("all", o_)] + list(o_.groupby("set")):
        w = sub.adduct.map(lambda x: TEST_SHARE.get(x, 0) / sub.adduct.map(lambda y: 1).groupby(sub.adduct).transform("sum").get(0, 1))
        cnt = sub.adduct.value_counts()
        wt = sub.adduct.map(lambda x: TEST_SHARE.get(x, 0) / cnt[x])
        wt = wt / wt.sum()
        print(f"{g:4s} n {len(sub):3d} | unweighted: " + " ".join(f"{l} {sub[l].mean():+.4f}" for l in labs) +
              "\n          | test-adduct weights: " + " ".join(f"{l} {(sub[l] * wt).sum():+.4f}" for l in labs) +
              f"  (adducts present: {dict(cnt)})")
    sys.exit()

print("set: n base | full RRF k10 w0.25 | frozen k10 w0.25 / w0.5 / w1.0 | frozen k3 w0.5 | 2 formulas frozen k10 w0.5 | missing pools")
for tag in ("r1t", "r1l", "r1n"):
    g = [r for r in rows if r["set"] == tag]
    base = np.mean([rr(r["lk"], r["ans"]) for r in g])
    out = []
    for kind, k, w in (("full", 10, 0.25), ("fr", 10, 0.25), ("fr", 10, 0.5), ("fr", 10, 1.0), ("fr", 3, 0.5), ("fr2", 10, 0.5)):
        v = []
        for r in g:
            lk = r["lk"]
            if kind == "fr2":
                ps = [p for p in r["pools"] if p]
                pool = [x for p in ps for x in p]
                ranked = top10(pool)
            else:
                ranked = top10(r["pools"][0] if r["pools"] and r["pools"][0] else [])
            nw = rrf(lk, ranked, k, w) if ranked else lk
            if kind != "full" and lk:
                nw = ([lk[0]] + [x for x in nw if x != lk[0]])[:25]
            v.append(rr(nw, r["ans"]))
        d = np.array(v) - np.array([rr(r["lk"], r["ans"]) for r in g])
        out.append(f"{d.mean():+.4f} (+{(d > 0).sum()}/-{(d < 0).sum()})")
    miss = sum(1 for r in g if r["pools"] and r["pools"][0] is None)
    print(f"{tag}: {len(g)} {base:.4f} | " + " | ".join(out) + f" | {miss}")
