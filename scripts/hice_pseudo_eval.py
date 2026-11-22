"""Слой hjyact (ICEBERG, дообученная на timsTOF; на LB `t495ah` = 0.492 при базе 0.501) на сохранённых списках псевдотестов (EXPERIMENTS §168).

  .venv/bin/python scripts/hice_pseudo_eval.py

Вход — выход кернела casmi26-hice-pseudo (scripts/make_hice_pseudo.py): списки `pre_apex_extlib` до и после слоя. Сверка наборов
задним числом: на LB слой дал −0.009 MRR; набор, на котором он в минусе, предсказал бы этот счёт.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/kg_out/hice_pseudo")


def main():
    rng = np.random.default_rng(0)
    for tag, which in (("t", "t"), ("k", "k")):
        run, af = P.SETS[which]
        ans = P.answers(af)
        a = pd.read_csv(P.ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        b = pd.read_csv(OUT / f"{tag}_lists_hice.csv", dtype=str, keep_default_na=False)
        kc = P.keys_for([x for t in (a, b) for v in t.smiles for x in v.split(";") if x])
        ra, rb = P.ranks(a, ans, kc), P.ranks(b, ans, kc)
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        d = pd.DataFrame([dict(m=m, set={"t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t"), "k": "R1k " + grp.get(m, "")}[which], a=ra[m], b=rb[m]) for m in ra if m in rb])
        for s, x in d.groupby("set"):
            rr = lambda c: (1 / x[c].where(x[c] > 0)).fillna(0).to_numpy()  # noqa: E731
            dl = rr("b") - rr("a")
            bs = dl[rng.integers(0, len(x), size=(10000, len(x)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"{s:16s} молекул {len(x):4d} | MRR {rr('a').mean():.4f} → {rr('b').mean():.4f}, Δ {dl.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], ΔRR {dl.sum():+.2f} | "
                  f"лидеров найдено / потеряно {int(((x.a != 1) & (x.b == 1)).sum())} / {int(((x.a == 1) & (x.b != 1)).sum())} | ответ вверх / вниз {int((dl > 0).sum())} / {int((dl < 0).sum())}")


if __name__ == "__main__":
    main()
