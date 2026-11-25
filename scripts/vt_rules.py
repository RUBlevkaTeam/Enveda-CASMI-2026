"""Варианты слияния яруса на сохранённых оценках абляции (EXPERIMENTS §203). Своя реализация слияния (проверяется на совпадение с кернелом).

  .venv/bin/python scripts/vt_rules.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402

OUT = P.ROOT / "artifacts/kaggle/vt_ablation_out"


def merge(L, d, c, c1, kmax=10, fill=None, pmin=1):
    tk = d["tower_keys"]
    have = {k for k in tk if k}
    new = [(s, x) for s, k, x in zip(d["smiles"], d["keys"], d["s"]) if k not in have]
    if not new or len(tk) != len(L):
        return L[:25]
    sd = d["fz_sd"] or 1.0
    z = [(f - d["fz_mean"]) / sd if f is not None else -50.0 for f in d["tower_fz"]]
    out, i, j = [], 0, 0
    while len(out) < 25 and (i < len(L) or j < len(new)):
        g = c if out else c1
        if j < len(new) and j < kmax and len(out) + 1 >= pmin and (i >= len(L) or new[j][1] > z[i] + g):
            out.append(new[j][0])
            j += 1
        elif i < len(L):
            out.append(L[i])
            i += 1
        else:
            break
    if fill:
        r0, n = fill
        cut = max([r0 - 1] + [out.index(x) + 1 for x in L[:2] if x in out])
        head = out[:cut]
        blk = [x for x, _ in new[:n] if x not in head]
        res = []
        for x in head + blk + out[cut:] + L:
            if x not in res:
                res.append(x)
        out = res[:25]
    return out


def main():
    ABL = []
    for w in "htk":
        d = pd.read_parquet(OUT / f"{w}_merged.parquet")
        d = d[d.lists == "base"]
        R = json.load(open(OUT / f"{w}_vt_lists.json"))
        ans = P.answers(P.SETS[w][1])
        g = P.ROOT / f"artifacts/pseudo_{w}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if w == "k" and g.exists() else {}
        for r in d.itertuples():
            L = [t for t in r.plain.split(";") if t][:25]
            e = R[r.molecule_id]
            bad = r.author.split(";") != merge(L, e, 1.0, 1.5, fill=(3, 8)) or r.nofill.split(";") != merge(L, e, 1.0, 1.5)
            ABL.append((w, r.molecule_id, L, e, ans.get(r.molecule_id), r.strat, grp.get(r.molecule_id), bad))
    print("молекул", len(ABL), "расхождений со слиянием кернела", sum(x[-1] for x in ABL))
    V = {"база": None}
    for c in (0.5, 1.0, 1.5, 2.0, 3.0):
        V[f"c {c} c1 1.5 без fill"] = dict(c=c, c1=max(1.5, c))
    for f in ((3, 8), (3, 3), (5, 8), (8, 8), (11, 8), (16, 10), (20, 6)):
        V[f"c 1.0 c1 1.5 fill {f}"] = dict(c=1.0, c1=1.5, fill=f)
        V[f"c 2.0 c1 2.0 fill {f}"] = dict(c=2.0, c1=2.0, fill=f)
    V["c 1.0 c1 2.0 fill (3, 8)"] = dict(c=1.0, c1=2.0, fill=(3, 8))
    V["c 1.0 c1 2.5 fill (3, 8)"] = dict(c=1.0, c1=2.5, fill=(3, 8))
    for km in (2, 5):
        V[f"c 1.0 c1 1.5 kmax {km} без fill"] = dict(c=1.0, c1=1.5, kmax=km)
    kc = P.keys_for([x for a in ABL for x in a[2]])
    res = {}
    for n, v in V.items():
        rows = []
        for w, m, L, e, a, st, gr, _ in ABL:
            if not st or gr == "MULTIPLEX" or a is None:
                continue
            key = dict(zip(e["smiles"], e["keys"]))
            S = L if v is None else merge(L, e, **v)
            lk = []
            for x in S:
                k = kc.get(x) or key.get(x)
                if k and k not in lk:
                    lk.append(k)
            rk = lk.index(a) + 1 if a in lk else 0
            rows.append((w, m, rk))
        res[n] = pd.DataFrame(rows, columns=["w", "m", "r"])
    b = res["база"]
    vtonly = [(b.r == 0)]
    for n, x in res.items():
        dl = 1 / x.r.where(x.r > 0)
        dl = dl.fillna(0) - (1 / b.r.where(b.r > 0)).fillna(0)
        gain, loss = dl[b.r == 0].sum(), dl[b.r > 0].sum()
        h = x.w == "h"
        print(f"{n:34s} всего {dl.sum():+6.2f} (ответ был в списке {loss:+6.2f}, не был {gain:+5.2f}) | R1h {dl[h].sum():+6.2f} ({loss and dl[h & (b.r > 0)].sum():+6.2f}, {dl[h & (b.r == 0)].sum():+5.2f}) | 1-е {int(((b.r != 1) & (x.r == 1)).sum())}/{int(((b.r == 1) & (x.r != 1)).sum())}")


if __name__ == "__main__":
    main()
