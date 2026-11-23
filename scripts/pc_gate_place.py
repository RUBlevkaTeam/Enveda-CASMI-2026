"""Вставка первых кандидатов канала PubChem только в списки с library_max ≥ порога: место и число (EXPERIMENTS §190).

  .venv/bin/python scripts/pc_gate_place.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

data = []
for which in ("h", "t", "k"):
    run, af = P.SETS[which]
    run = ROOT / run
    ans = P.answers(af)
    pc = json.load(open(run / "pc_lists.json"))
    ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
    grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
    sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x] + [x for v in pc.values() for x in v.get("pc", [])])
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        if m in ans:
            data.append((name_of(which, m, grp), lib.get(m, 0.0), ans[m], [kc.get(x) for x in v.split(";") if x], [kc.get(x) for x in (pc.get(m) or {}).get("pc", [])]))
rr = lambda l, a: 1 / (l.index(a) + 1) if a in l[:25] else 0.0  # noqa: E731
for th in (0.9, 0.85, 0.8):
    for place in (2, 3):
        for n in (1, 2, 3):
            acc = {}
            for s, L, a, ks, pk in data:
                if L < th:
                    continue
                new = [k for k in dict.fromkeys(pk[:n]) if k and k not in ks]
                # канал мог поставить в список того же кандидата ниже — поднимаем тоже
                up = [k for k in dict.fromkeys(pk[:n]) if k and k not in ks[:place - 1]]
                z = ks[:place - 1] + up + [k for k in ks[place - 1:] if k not in up]
                d = rr(z, a) - rr(ks, a)
                t = acc.setdefault(s, [0, 0, 0, 0.0])
                t[0] += 1
                t[1] += d > 0
                t[2] += d < 0
                t[3] += d
            print(f"library_max ≥ {th}, место {place}, первые {n}: " + " | ".join(f"{s} {t[0]}: +{t[1]}/−{t[2]} {t[3]:+.2f}" for s, t in acc.items()) + f" | всего {sum(t[3] for t in acc.values()):+.2f}")
