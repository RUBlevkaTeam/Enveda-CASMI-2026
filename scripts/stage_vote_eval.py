"""Голосование снимков этапов и правило 1↔2 по устойчивости лидера (EXPERIMENTS §208).

  .venv/bin/python scripts/stage_vote_eval.py h [vt509b|p509b] [итоговый снимок, по умолчанию submission; submission_before_vt — без яруса]

Входы — списки всех этапов полного прогона базы на псевдотесте (`pseudo3_eval.py`, /mnt/raid/ashot/gen/pseudo3/<база>_<набор>/x).
(1) Борда: итоговые 25 переставляются по Σ 1/(k + место) во всех снимках (k = 1, 3, 10; итоговый снимок с весом w).
(2) Правило 1↔2: 2-й итога ставится на 1-е, если он был лидером не меньше чем в n снимках, а 1-й итога — меньше чем в m снимках.
Печать: ΔRR к итогу, найдено / потеряно первых мест. Отбор параметров на R1h подтверждать на tln (независимый набор).
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from pseudo3_eval import ANS, G, ORDER  # noqa: E402


def keys(s, kc):
    out = []
    for x in s.split(";"):
        k = kc.get(x)
        if k and k not in out:
            out.append(k)
    return out


def score(lists, ans):
    return {m: (1 / (L[:25].index(ans[m]) + 1) if ans[m] in L[:25] else 0.0) for m, L in lists.items() if m in ans}


def boot(d, n=4000):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].sum(1)
    return f"{d.sum():+6.2f} [{np.percentile(b, 2.5):+.2f}; {np.percentile(b, 97.5):+.2f}]"


def main(which, base, final="submission"):
    ans = P.answers(ANS[which])
    x = G / f"{base}_{which}" / "x"
    order = ORDER[base][:ORDER[base].index(final) + 1]
    st = {s: pd.read_csv(x / f"{s}.csv", dtype=str, keep_default_na=False) for s in order if (x / f"{s}.csv").exists()}
    kc = P.keys_for([v for t in st.values() for s in t.smiles for v in s.split(";") if v])
    L = {s: {m: keys(v, kc) for m, v in zip(t.molecule_id, t.smiles)} for s, t in st.items()}
    fin = L[final]
    ms = sorted(m for m in fin if m in ans)
    f0 = score(fin, ans)
    snaps = [s for s in L if s != final]
    # уникальные снимки (одинаковые соседние этапы дают лишний голос)
    uniq, seen = [], set()
    for s in snaps:
        h = hash(tuple(tuple(L[s].get(m, [])) for m in ms))
        if h not in seen:
            seen.add(h)
            uniq.append(s)
    print(f"{base} / {which} (итог = {final}): молекул {len(ms)}, снимков {len(snaps)}, различных {len(uniq)}; итог MRR {sum(f0[m] for m in ms) / len(ms):.4f}")

    def report(name, new):
        s = score(new, ans)
        d = [s[m] - f0[m] for m in ms]
        fnd = sum(s[m] == 1 and f0[m] != 1 for m in ms)
        lst = sum(f0[m] == 1 and s[m] != 1 for m in ms)
        print(f"  {name:44s} ΔRR {boot(d)}  1-е найдено / потеряно {fnd} / {lst}")

    for k in (1, 3, 10):
        for w in (1, 5, 20):
            new = {}
            for m in ms:
                c = Counter()
                for s in uniq:
                    for i, key in enumerate(L[s].get(m, [])[:25]):
                        c[key] += 1 / (k + i + 1)
                for i, key in enumerate(fin[m][:25]):
                    c[key] += w / (k + i + 1)
                new[m] = sorted(fin[m][:25], key=lambda key: (-c[key], fin[m].index(key)))
            report(f"Борда k={k}, вес итога {w}", new)
    lead = {m: Counter(L[s][m][0] for s in uniq if L[s].get(m)) for m in ms}
    for n in (3, 5, 8, 12):
        for mm in (1, 3, 5):
            new = {}
            for m in ms:
                v = list(fin[m])
                if len(v) > 1 and lead[m][v[1]] >= n and lead[m][v[0]] < mm:
                    v[0], v[1] = v[1], v[0]
                new[m] = v
            report(f"1↔2: 2-й лидер в ≥ {n}, 1-й в < {mm} снимках", new)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "h", sys.argv[2] if len(sys.argv) > 2 else "vt509b", sys.argv[3] if len(sys.argv) > 3 else "submission")
