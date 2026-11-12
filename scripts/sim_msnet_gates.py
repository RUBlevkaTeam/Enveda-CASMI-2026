"""Gates and speed limits for the MSNet+FPNet PubChem fusion, offline on the three pseudotests (EXPERIMENTS §86).

  .venv/bin/python scripts/sim_msnet_gates.py

(a) library gate: fuse only when lib_max of the molecule (pipeline dump) < tau; (b) FPNet prefilter: MSNet only on the top-N
isomers by f·z, z-scores inside them; (c) leader formula: where the first formula of our list differs from the true one, the
PubChem ranking cannot hold the answer (its set would be other isomers) — the answer is removed from it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
kc = {}
import os
MS = os.environ.get("MS", "f0_both_hard")


def k(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
    return kc[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst else 0.0


def rrf(lk, ranked, kk, w):
    sc = {}
    for i, x in enumerate(lk):
        sc[x] = sc.get(x, 0) + 1 / (kk + i + 1)
    for i, x in enumerate(ranked):
        sc[x] = sc.get(x, 0) + w / (kk + i + 1)
    return sorted(sc, key=lambda x: -sc[x])[:25]


q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
for tag in ("r1t", "r1l", "r1n"):
    D = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, {}
    for f in sorted(D.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        sc.update(json.loads(f.with_name(f.name.replace("sets_", f"scores_{MS}_")).read_text()))
    dump = json.loads((ROOT / f"artifacts/x1/{tag}_v1/pseudo_dump.json").read_text())
    sub = pd.read_csv(ROOT / f"artifacts/x1/{tag}_v1/submission.csv")
    rows = []
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        name = f"{tag}:{mid}"
        if name not in sets:
            continue
        out = sets[name]
        ans = [kk for _, kk, _, y in out if y == 1][0]
        keys = np.array([kk for _, kk, _, _ in out])
        fz = np.array([f for _, _, f, _ in out], float)
        ms = np.array([np.nan if (sc.get(name) or {}).get(s) is None else sc[name][s] for s, *_ in out], float)
        lead_ok = (list(q.a_formulas[name])[:1] or [None])[0] == q.formula[name]
        r = dict(ans=ans, lk=[k(x) for x in smis.split(";") if x and x != "CCO"][:25], lib=float(dump["lib_max"].get(mid, 0.0)), lead_ok=lead_ok, one_formula=len(list(q.a_formulas[name])) == 1)
        for N in (500, 2000, 10**9):
            sel = np.argsort(-np.where(np.isfinite(fz), fz, -1e9), kind="stable")[:N]
            comb = z(fz[sel]) + z(ms[sel])
            ranked = list(keys[sel][np.argsort(-comb, kind="stable")[:10]])
            if not lead_ok:
                ranked = [x for x in ranked if x != ans]
            r[N] = ranked
        rows.append(r)
    base = np.mean([rr(r["lk"], r["ans"]) for r in rows])
    print(f"{tag}: n {len(rows)} base {base:.4f} leader formula wrong {sum(not r['lead_ok'] for r in rows)} lib>=0.9 {sum(r['lib'] >= 0.9 for r in rows)} one-formula {sum(r['one_formula'] for r in rows)} (wrong among them {sum(r['one_formula'] and not r['lead_ok'] for r in rows)})")
    for N in (500,):
        for kk, w in ((10, 0.5), (10, 0.25), (3, 0.5), (1, 0.25)):
            line = []
            for tau in (9.0, 0.95, 0.9, 0.8):
                new = [rr(rrf(r["lk"], r[N], kk, w), r["ans"]) if r["lib"] < tau else rr(r["lk"], r["ans"]) for r in rows]
                line.append(f"lib<{tau if tau < 9 else 'all'}: {np.mean(new) - base:+.4f}")
            g1 = [rr(rrf(r["lk"], r[N], kk, w), r["ans"]) if r["one_formula"] else rr(r["lk"], r["ans"]) for r in rows]
            line.append(f"one-formula: {np.mean(g1) - base:+.4f}")
            print(f"  N {'all' if N > 10**8 else N:>4} k {kk:2d} w {w}: " + "  ".join(line))
