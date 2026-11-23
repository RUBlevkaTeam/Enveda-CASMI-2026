"""Вставка лидера канала PubChem на 3-е место, если его нет в итоговых 25 (EXPERIMENTS §190, внешний разбор 23.11).

  .venv/bin/python scripts/pc_insert_sets.py

Наборы h / t / k базы 0.495; стадии: до ExtLib (pre) и итог (final; ExtLib на псевдотестах — утечка ответов, P5 и FR после неё). Для
каждой возвращённой молекулы — где она стояла по стадиям базы и library_max. Слои новой базы после P5 меняют только порядок.
ΔRR полный и «как на LB» (только возвраты, 1/3 за каждый).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

STAGES = ["submission_e006_control", "submission_baseline0465", "submission_control_V2", "submission_before_mass_lead", "submission_pre_n035net", "submission_pre_apex_extlib", "submission"]


def main():
    tot = {}
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = ROOT / run
        ans = P.answers(af)
        pc = json.load(open(run / "pc_lists.json"))
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        st = {s: pd.read_csv(run / f"{s}.csv", dtype=str, keep_default_na=False) for s in STAGES if (run / f"{s}.csv").exists()}
        kc = P.keys_for([x for t in st.values() for v in t.smiles for x in v.split(";") if x] + [x for v in pc.values() for x in v.get("pc", [])])
        rk = {s: P.ranks(t, ans, kc) for s, t in st.items()}
        for stage in ("submission_pre_apex_extlib", "submission"):
            acc, det = {}, []
            for m, v in zip(st[stage].molecule_id.astype(str), st[stage].smiles):
                if m not in ans:
                    continue
                c = [x for x in v.split(";") if x]
                ks = [kc.get(x) for x in c]
                pk = [kc.get(x) for x in (pc.get(m) or {}).get("pc", [])]
                s = name_of(which, m, grp)
                a = acc.setdefault(s, dict(n=0, noans=0, anypc=0, ins=0, ret=0, sh=0, d=0.0))
                r = ks.index(ans[m]) + 1 if ans[m] in ks else 0
                a["n"] += 1
                a["noans"] += r == 0
                a["anypc"] += r == 0 and ans[m] in pk
                if not pk or not pk[0] or pk[0] in ks or len(c) < 3:
                    continue
                a["ins"] += 1
                if pk[0] == ans[m]:
                    a["ret"] += r == 0
                    a["d"] += 1 / 3
                    det.append(f"{m} (library_max {lib.get(m, 0):.2f}; места по стадиям " + " → ".join(str(rk[x].get(m)) for x in st) + ")")
                elif r >= 3:
                    a["sh"] += 1
                    a["d"] += (1 / (r + 1) if r < 25 else 0) - 1 / r
            for s, a in acc.items():
                print(f"[{stage.replace('submission_', '')}] {s:26s} молекул {a['n']:3d}, без ответа {a['noans']:3d} (ответ есть в канале PubChem у {a['anypc']}) | вставок {a['ins']}, вернула {a['ret']}, сдвинула {a['sh']}, ΔRR {a['d']:+.2f}, «как на LB» {a['ret'] / 3:+.2f}")
                t = tot.setdefault((stage, s), a)
            for x in det:
                print("      ", x)


if __name__ == "__main__":
    main()
