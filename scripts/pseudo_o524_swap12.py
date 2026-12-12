"""Оценка правила 1↔2 «согласие трёх семейств» на прогонах o524s по псевдотестам (EXPERIMENTS §230; правило зафиксировано до счёта).

  .venv/bin/python scripts/pseudo_o524_swap12.py h <папка с распакованным pseudo_lists.zip> [t <папка>]

Список — итог o524s (submission.csv); претендент L[1]. Условия: (A) атлас, полное хранилище: L[1] первый по косинусу и
z(L[1]) − z(L[0]) ≥ порог (0.3 основной, 0.5 вариант); (J) V10, V9, CrossPhys, V11 — все ставят L[1] выше L[0];
(G) ICE / GL — хотя бы один оценил обоих, каждый оценивший ставит L[1] выше L[0]. Найдено — L[1] верный; потеряно — L[0] верный.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

FULL = Path("/mnt/raid/ashot/gen/ext/atlas_store_full/atlas_store_full.npz")
NEUR = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")


def above(d, a, b):
    """True / False — оба оценены; None — нет."""
    x, y = (d or {}).get(a), (d or {}).get(b)
    return None if x is None or y is None else x > y


def main(args):
    st = isdb.Store(str(FULL))
    rules = {"A0.3+J+G": [0, 0, 0], "A0.5+J+G": [0, 0, 0], "J+G": [0, 0, 0], "A0.3+J": [0, 0, 0], "A0.3+G": [0, 0, 0], "A0.3": [0, 0, 0], "J": [0, 0, 0]}
    for which, d in zip(args[::2], args[1::2]):
        d = Path(d)
        sub = pd.read_csv(d / "submission.csv", dtype=str, keep_default_na=False)
        S = json.loads((d / "c2_state.json").read_text())
        ans = P.answers(P.SETS[which][1])
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";")[:2]] + [x for v in sub.smiles for x in v.split(";")[:25]])
        rk = P.ranks(sub, ans, kc)
        rr = np.mean([1 / r if r else 0 for r in rk.values()])
        test = pd.read_parquet(ROOT / f"artifacts/kaggle/casmi_c3ins_pseudo/{which}_test.parquet")
        test["molecule_id"] = test.molecule_id.astype(str)
        te = test[test["adduct"].isin(list(isdb.MODES))]
        groups = {}
        for (m, ad), g in te.groupby(["molecule_id", "adduct"]):
            groups.setdefault(m, {})[isdb.MODES[str(ad)]] = g.to_dict("records")
        cache = {}
        print(f"== {which}: молекул {len(rk)}, MRR o524s {rr:.4f}, 1-е {sum(r == 1 for r in rk.values())}, 2-е {sum(r == 2 for r in rk.values())}; "
              f"e160 audit {json.dumps({k: (S.get('_audit') or {}).get(k) for k in ('status', 'n_v10_scored', 'n_ice_scored', 'n_gl_scored')})}")
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            L = [x for x in v.split(";") if x]
            if len(L) < 2:
                continue
            a, b = L[1], L[0]
            hit, loss = kc.get(a) == ans[m], kc.get(b) == ans[m]
            J = [above((S.get(n) or {}).get(m), a, b) for n in NEUR]
            j_ok = all(x is True for x in J)
            G = [above((S.get(n) or {}).get(m), a, b) for n in ("_ice_out", "_gl_out")]
            g_ok = any(x is not None for x in G) and all(x is not False for x in G)
            cos = alead.scores(L[:25], groups.get(m, {}), st, cache)
            a_gap = None
            if np.isfinite(cos[0]) and np.isfinite(cos[1]) and np.isfinite(cos).sum() >= 3 and int(np.nanargmax(cos)) == 1:
                z = (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-9)
                a_gap = float(z[1] - z[0])
            A = {t: a_gap is not None and a_gap >= t for t in (0.3, 0.5)}
            fire = {"A0.3+J+G": A[0.3] and j_ok and g_ok, "A0.5+J+G": A[0.5] and j_ok and g_ok, "J+G": j_ok and g_ok,
                    "A0.3+J": A[0.3] and j_ok, "A0.3+G": A[0.3] and g_ok, "A0.3": A[0.3], "J": j_ok}
            for k, f in fire.items():
                if f:
                    rules[k][0] += 1; rules[k][1] += hit; rules[k][2] += loss
                    if k == "A0.3+J+G":
                        print(f"   {which} {m}: срабатывание, верный претендент {hit}, верный лидер {loss}, атлас {a_gap:.2f}, J {J}, G {G}")
    print("== итог (h + t): правило: замен / найдено / потеряно")
    for k, (n, f, l) in rules.items():
        print(f"   {k:10s}: {n:3d} / {f:2d} / {l:2d}")


if __name__ == "__main__":
    main(sys.argv[1:])
