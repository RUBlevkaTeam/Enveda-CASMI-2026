"""Where the MSNet+FPNet fusion wins and loses (EXPERIMENTS §94): offline on the three pseudotests, MSNet-DANN, leader formula.

  .venv/bin/python scripts/sim_fusion_decompose.py

1) how often RRF (k 10, w 0.25) changes the leader and in which direction; 2) Δ split into the leader part (only the new
leader, the rest of the list in the old order) and the tail part (old leader kept, places 2-25 fused); 3) leader frozen
(places 2-25 fused) at several weights. Lists are our A0-like final lists of the pseudotests — not the fork's lists.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
TF = Path("/mnt/raid/ashot/gen/msnet_check/two_formula")
kc = {}


def k14(s):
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


def rrf(lk, ranked, k=10, w=0.25):
    sc = {}
    for i, x in enumerate(lk):
        sc[x] = sc.get(x, 0) + 1 / (k + i + 1)
    for i, x in enumerate(ranked):
        sc[x] = sc.get(x, 0) + w / (k + i + 1)
    return sorted(sc, key=lambda x: -sc[x])[:25]


q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
wrong = json.loads((TF / "sets.json").read_text())
wms = json.loads((TF / "scores_pcdann.json").read_text())
rows = []
for tag in ("r1t", "r1l", "r1n"):
    F = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, {}
    for f in sorted(F.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        sc.update(json.loads(f.with_name(f.name.replace("sets_", "scores_pcdann_")).read_text()))
    sub = pd.read_csv(ROOT / f"artifacts/x1/{tag}_v1/submission.csv")
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        name = f"{tag}:{mid}"
        if name not in sets:
            continue
        ans = [kk for _, kk, _, y in sets[name] if y == 1][0]
        lk = [k14(x) for x in smis.split(";") if x and x != "CCO"][:25]
        f1 = (list(q.a_formulas[name])[:1] or [None])[0]
        if f1 == q.formula[name]:
            pool = [(kk, fz, (sc.get(name) or {}).get(s)) for s, kk, fz, _ in sets[name]]
        else:
            key = f"{name}|{f1}"
            pool = [(kk, fz, (wms.get(key) or {}).get(s)) for s, kk, fz, _ in wrong.get(key, [])]
        ranked = []
        if pool:
            c = z([p[1] for p in pool]) + z([np.nan if p[2] is None else p[2] for p in pool])
            ranked = [pool[i][0] for i in np.argsort(-c, kind="stable")[:10]]
        rows.append(dict(set=tag, ans=ans, lk=lk, ranked=ranked))

for tag in ("r1t", "r1l", "r1n"):
    g = [r for r in rows if r["set"] == tag]
    base = np.mean([rr(r["lk"], r["ans"]) for r in g])
    ch = good = bad = neutral = 0
    full, lead_only, tail_only = [], [], []
    for r in g:
        lk, a = r["lk"], r["ans"]
        new = rrf(lk, r["ranked"])
        full.append(rr(new, a))
        if lk and new[:1] != lk[:1]:
            ch += 1
            was, now = lk[0] == a, new[0] == a
            good += (not was) and now
            bad += was and not now
            neutral += (not was) and (not now)
            lead_only.append(rr([new[0]] + [x for x in lk if x != new[0]], a))
        else:
            lead_only.append(rr(lk, a))
        fr = ([lk[0]] + [x for x in new if x != lk[0]])[:25] if lk else new
        tail_only.append(rr(fr, a))
    print(f"{tag}: n {len(g)} base {base:.4f} | full RRF {np.mean(full) - base:+.4f} | leader changed {ch} "
          f"(right->wrong {bad}, wrong->right {good}, wrong->wrong {neutral}) | leader part {np.mean(lead_only) - base:+.4f} | "
          f"places 2-25 part {np.mean(tail_only) - base:+.4f}")
print("--- leader frozen, places 2-25 fused: k, w")
for k, w in ((10, 0.25), (10, 0.5), (10, 1.0), (3, 0.5), (3, 1.0), (1, 0.5)):
    line = []
    for tag in ("r1t", "r1l", "r1n"):
        g = [r for r in rows if r["set"] == tag]
        base = np.mean([rr(r["lk"], r["ans"]) for r in g])
        new = []
        for r in g:
            lk = r["lk"]
            nw = rrf(lk, r["ranked"], k, w)
            nw = ([lk[0]] + [x for x in nw if x != lk[0]])[:25] if lk else nw
            new.append(rr(nw, r["ans"]))
        line.append(f"{tag} {np.mean(new) - base:+.4f}")
    print(f"  k {k:2d} w {w}: " + "  ".join(line))
