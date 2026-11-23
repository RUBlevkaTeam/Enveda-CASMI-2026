"""Списки с сильным библиотечным совпадением (library_max ≥ 0.9): база не подмешивает в них канал PubChem? (EXPERIMENTS §190)

  .venv/bin/python scripts/pc_gate_check.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

rows = []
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
        if m not in ans:
            continue
        ks = [kc.get(x) for x in v.split(";") if x]
        pk = [kc.get(x) for x in (pc.get(m) or {}).get("pc", [])]
        L = lib.get(m, 0)
        rows.append(dict(set=name_of(which, m, grp), bin="≥ 0.9" if L >= .9 else "0.7–0.9" if L >= .7 else "< 0.7", r=ks.index(ans[m]) + 1 if ans[m] in ks else 0,
                         n=len(ks), share=sum(k in ks for k in pk) / max(len(pk), 1), pcr=pk.index(ans[m]) + 1 if ans[m] in pk else 0))
d = pd.DataFrame(rows)
for (s, b), x in d.groupby(["set", "bin"]):
    print(f"{s:26s} {b:8s} списков {len(x):3d} | доля канала PubChem внутри итоговых 25: {x.share.mean():.2f} | лидер верен {int((x.r == 1).sum()):3d}, ответа нет {int((x.r == 0).sum()):3d} | "
          f"лидер канала PubChem — ответ, а лидер списка нет: {int(((x.pcr == 1) & (x.r != 1)).sum())}; из них ответа нет в списке {int(((x.pcr == 1) & (x.r == 0)).sum())}; лидер канала верен и лидер списка верен {int(((x.pcr == 1) & (x.r == 1)).sum())}")
