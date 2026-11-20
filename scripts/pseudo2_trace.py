"""Где лежат ответы молекул без ответа в итоговых 25: входные списки базы на прогоне псевдотеста (EXPERIMENTS §151).

  .venv/bin/python scripts/pseudo2_trace.py h

Источники — выгрузки прогона: `e004_candidate_inputs.json` (prefusion, engine2, pubchem, base_tail, fusion_overflow) и `pc_lists.json`
(первые 25 канала PubChem). Для каждой молекулы без ответа в итоге — в каких списках ответ есть и на каком месте.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402


def lists(v):
    if isinstance(v, dict):
        v = v.get("smiles") or v.get("pc") or []
    return [x for x in v if isinstance(x, str)]


def main(which):
    run, af = P.SETS[which]
    run = P.ROOT / run
    ans = P.answers(af)
    src = {k: {m: lists(v) for m, v in d.items()} for k, d in json.load(open(run / "e004_candidate_inputs.json")).items()}
    src["pc_lists"] = {m: lists(v) for m, v in json.load(open(run / "pc_lists.json")).items()}
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    kc = P.keys_for([x for d in src.values() for v in d.values() for x in v] + [x for v in sub.smiles for x in v.split(";") if x])
    fin = P.ranks(sub, ans, kc)
    miss = [m for m, r in fin.items() if r == 0]
    print(f"молекул без ответа в итоге: {len(miss)} из {len(fin)}; длины списков (медиана): "
          + ", ".join(f"{k} {int(pd.Series([len(v) for v in d.values()]).median())}" for k, d in src.items()))
    where = Counter()
    rows = []
    for m in miss:
        got = {}
        for k, d in src.items():
            ks = []
            for x in d.get(m, []):
                y = kc.get(x)
                if y and y not in ks:
                    ks.append(y)
            if ans[m] in ks:
                got[k] = ks.index(ans[m]) + 1
        where[tuple(sorted(got)) or ("нигде",)] += 1
        if got:
            rows.append((m, got))
    for k, n in where.most_common():
        print(f"   {n:3d}  {' + '.join(k)}")
    for m, got in rows:
        print("  ", m, got)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "h")
