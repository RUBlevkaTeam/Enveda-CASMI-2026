"""Слой, посчитанный отдельно на сохранённых списках псевдотестов: место ответа до и после (EXPERIMENTS §168, §170).

  .venv/bin/python scripts/layer_pseudo_eval.py hice     # выход casmi26-hice-pseudo:  /mnt/raid/ashot/gen/kg_out/hice_pseudo/<набор>_lists_hice.csv
  .venv/bin/python scripts/layer_pseudo_eval.py c3ins    # выход casmi26-c3ins-pseudo: /mnt/raid/ashot/gen/kg_out/c3ins_pseudo/<набор>_lists_c3ins.csv

«До» — списки `pre_apex_extlib` прогона базы. Наборы: t (R1t / R1l / R1n), k (набор kozykappa, по коллекциям), h (R1h, по
принадлежности ответа таблице NP). Правило отбора слоя (§168): не в минусе на R1n, R1k вне MULTIPLEX и R1h с ответом в таблице NP.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402


def name_of(which, m, grp):
    if which == "t":
        return {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")
    if which == "k":
        return "R1k " + ("MULTIPLEX" if grp.get(m) == "MULTIPLEX" else "вне MULTIPLEX")
    return "R1h, ответ " + ("в таблице NP" if grp.get(m) == "да" else "вне таблицы NP")


def main(layer):
    out = Path(f"/mnt/raid/ashot/gen/kg_out/{layer}_pseudo")
    rng = np.random.default_rng(0)
    for which in ("t", "k", "h"):
        f = out / f"{which}_lists_{layer}.csv"
        if not f.exists():
            print(f"{which}: нет файла {f.name}")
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
            rr = lambda c: (1 / x[c].where(x[c] > 0)).fillna(0).to_numpy()  # noqa: E731
            dl = rr("b") - rr("a")
            lo, hi = np.percentile(dl[rng.integers(0, len(x), size=(10000, len(x)))].mean(1), [2.5, 97.5])
            print(f"{s:28s} молекул {len(x):4d} | MRR {rr('a').mean():.4f} → {rr('b').mean():.4f}, Δ {dl.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], ΔRR {dl.sum():+.2f} | "
                  f"лидеров найдено / потеряно {int(((x.a != 1) & (x.b == 1)).sum())} / {int(((x.a == 1) & (x.b != 1)).sum())} | "
                  f"ответов возвращено / вытеснено {int(((x.a == 0) & (x.b > 0)).sum())} / {int(((x.a > 0) & (x.b == 0)).sum())} | вверх / вниз {int((dl > 0).sum())} / {int((dl < 0).sum())}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hice")
