"""Leader swap by MSNet+FPNet over all isomers of the formula, offline on the three pseudotests (plan 0.52, step 2).

  .venv/bin/python scripts/sim_leader_swap.py

Per molecule: z(f·z) + z(MSNet) over all PubChem isomers of the formula (full sets of msnet_isomer_check.py full); the leader
of our list and the best isomer; gap = score(best) - score(leader). Rule: if best != leader, gap >= g and lib_max < tau, the
best goes first and the old leader second. Molecules whose leader formula differs from the true one are left unchanged
(their isomer set would be another formula).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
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


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst else 0.0


q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
allrows = []
for tag in ("r1t", "r1l", "r1n"):
    D = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, {}
    for f in sorted(D.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        sc.update(json.loads(f.with_name(f.name.replace("sets_", "scores_f0_both_hard_")).read_text()))
    dump = json.loads((ROOT / f"artifacts/x1/{tag}_v1/pseudo_dump.json").read_text())
    sub = pd.read_csv(ROOT / f"artifacts/x1/{tag}_v1/submission.csv")
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        name = f"{tag}:{mid}"
        if name not in sets:
            continue
        out = sets[name]
        ans = [kk for _, kk, _, y in out if y == 1][0]
        keys = [kk for _, kk, _, _ in out]
        fz = np.array([f for _, _, f, _ in out], float)
        ms = np.array([np.nan if (sc.get(name) or {}).get(s) is None else sc[name][s] for s, *_ in out], float)
        comb = z(fz) + z(ms)
        lk = [k(x) for x in smis.split(";") if x and x != "CCO"][:25]
        lead_ok = (list(q.a_formulas[name])[:1] or [None])[0] == q.formula[name]
        pos = {kk: i for i, kk in enumerate(keys)}
        bi = int(np.argmax(comb))
        li = pos.get(lk[0]) if lk else None
        allrows.append(dict(set=tag, ans=ans, lk=lk, lib=float(dump["lib_max"].get(mid, 0.0)), lead_ok=lead_ok, best=keys[bi],
                            gap=float(comb[bi] - comb[li]) if li is not None else np.nan, lead_in=li is not None))
df = pd.DataFrame(allrows)
for tag, g in df.groupby("set"):
    base = np.mean([rr(r.lk, r.ans) for r in g.itertuples()])
    lead_right = sum(r.lk[:1] == [r.ans] for r in g.itertuples())
    best_right = sum(r.best == r.ans for r in g.itertuples())
    print(f"{tag}: n {len(g)} base {base:.4f} | leader right {lead_right} | MSNet+FPNet best right {best_right} | leader in isomer set {int(g.lead_in.sum())}")
    for tau in (9.0, 0.9, 0.8):
        line = []
        for gap in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            new = []
            for r in g.itertuples():
                lst = r.lk
                if r.lead_ok and r.lib < tau and r.lk and r.best != r.lk[0] and (np.isnan(r.gap) or r.gap >= gap):
                    lst = [r.best] + [x for x in r.lk if x != r.best]
                new.append(rr(lst[:25], r.ans))
            line.append(f"g>={gap}: {np.mean(new) - base:+.4f}")
        print(f"   lib<{tau if tau < 9 else 'all'}  " + "  ".join(line))
