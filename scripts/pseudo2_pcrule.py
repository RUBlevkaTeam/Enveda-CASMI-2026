"""Правило «лидер канала PubChem базы, если его нет в итоговых 25, → 3-е место» на прогоне `t2` (EXPERIMENTS §155).

  .venv/bin/python scripts/pseudo2_pcrule.py      # из корня репозитория; по наборам R1t / R1l / R1n, итог и список до ExtLib
"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import pandas as pd
import pseudo2_profile as P
run, af = P.SETS["t"]; run = P.ROOT / run
ans = P.answers(af)
sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
pre = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
pc = json.load(open(run / "pc_lists.json"))
def L(v):
    if isinstance(v, dict): v = v.get("smiles") or v.get("pc") or []
    return [x for x in v if isinstance(x, str)]
allsm = [x for t in (sub, pre) for v in t.smiles for x in v.split(";") if x] + [x for v in pc.values() for x in L(v)[:3]]
kc = P.keys_for(allsm)
for name, t in (("итог", sub), ("до ExtLib", pre)):
    for pfx in ("r1t_", "r1l_", "r1n_"):
        for top in (1, 2):
            ins = ret = shift = 0; d = 0.0
            for m, s in zip(t.molecule_id, t.smiles):
                if not m.startswith(pfx) or m not in pc: continue
                c = [x for x in s.split(";") if x]; ks = [kc.get(x) for x in c]
                a = ans[m]; r = ks.index(a) + 1 if a in ks else 0
                new = [x for x in L(pc[m])[:top] if kc.get(x) and kc.get(x) not in ks][:1]
                if not new or len(c) < 3: continue
                ins += 1
                if kc[new[0]] == a: ret += 1; d += 1 / 3
                elif r >= 3:
                    shift += 1; d += (1 / (r + 1) if r < 25 else 0) - 1 / r
            print(f"{name:10s} {pfx} первые {top} канала: вставок {ins}, вернула {ret}, сдвинула {shift}, ΔRR {d:+.2f}")
