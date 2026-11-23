"""Хвостовые слои, пересчитанные «как на LB» (EXPERIMENTS §188): на публичной части места 3–25 почти пусты (§129, §139), поэтому
вытеснение ответов с этих мест, которое топит слои на псевдотестах, на LB почти ничего не стоит. Считаются только механизмы:
возвраты ответа в список (и на какое место), изменения мест 1–2, и оценка ΔRR для LB = Σ 1/место возвращённых ответов
+ изменения на местах 1–2 (сдвиги ответов внутри 3–25 не учитываются).

  .venv/bin/python scripts/tail_lb_like.py c3ins     # /mnt/raid/ashot/gen/kg_out/c3ins_pseudo/<набор>_lists_c3ins.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402


def main(layer):
    out = Path(f"/mnt/raid/ashot/gen/kg_out/{layer}_pseudo")
    tot = dict(n=0, noans=0, ret=0, rr=0.0, top2=0.0)
    for which in ("t", "k", "h"):
        f = out / f"{which}_lists_{layer}.csv"
        if not f.exists():
            continue
        run, af = P.SETS[which]
        ans = P.answers(af)
        a = pd.read_csv(P.ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        b = pd.read_csv(f, dtype=str, keep_default_na=False)
        kc = P.keys_for([x for t in (a, b) for v in t.smiles for x in v.split(";") if x])
        ra, rb = P.ranks(a, ans, kc), P.ranks(b, ans, kc)
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        d = pd.DataFrame([dict(m=m, set=name_of(which, m, grp), a=ra[m], b=rb[m]) for m in ra if m in rb])
        for s, x in d.groupby("set"):
            no = x[x.a == 0]
            ret = no[no.b > 0]
            rr = float((1 / ret.b).sum())
            t2 = x[(x.a.isin([1, 2])) | (x.b.isin([1, 2]))]
            d2 = float(((1 / t2.b.where(t2.b > 0)).fillna(0) - (1 / t2.a.where(t2.a > 0)).fillna(0))[(t2.a > 0)].sum())   # только ответы, бывшие в списке на 1–2
            print(f"{s:28s} молекул {len(x):3d} | без ответа {len(no):3d}: возвращено {len(ret)} на места {sorted(ret.b.tolist())} (+{rr:.2f} RR) | "
                  f"ответы с мест 1–2: ΔRR {d2:+.2f} | оценка «как на LB» {rr + d2:+.2f} RR ({100 * len(ret) / max(len(no), 1):.1f}% возвратов)")
            tot["n"] += len(x); tot["noans"] += len(no); tot["ret"] += len(ret); tot["rr"] += rr; tot["top2"] += d2
    print(f"ВСЕГО: молекул {tot['n']}, без ответа {tot['noans']}, возвращено {tot['ret']} ({100 * tot['ret'] / max(tot['noans'], 1):.1f}%), +{tot['rr']:.2f} RR, места 1–2 {tot['top2']:+.2f} RR"
          f" → на 55 молекул без ответа публичной части ≈ {55 * tot['rr'] / max(tot['noans'], 1):+.2f} RR")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "c3ins")
