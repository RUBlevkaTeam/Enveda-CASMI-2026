"""Число вставок яруса VT (`kmax`) на псевдотестах: пересчёт слияния по сохранённым записям канала (vt_lists.json) и спискам до яруса.

  .venv/bin/python scripts/vt_kmax_eval.py

Публичная линия 27–28.11 (koushikrudra v80, jiyuhao1213 v167/v168, easonyanyan v65 «kmax1») ставит в ярусе kmax = 1 (одна вставка
по счёту на молекулу, остальное — блоком fill), у нас kmax = 10. Слияние `score` переписано здесь по описанию из vt_core.merge
(c, c1, pmin, kmax, fill); отбор молекул (strat notrestpos) не повторяется, а восстанавливается по факту: молекула в страте, если
итоговый список отличается от списка до яруса; где слияние с kmax = 10 менять список должно было, а не поменяло, — вне страты.
"""
import sys
from pathlib import Path

import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from pseudo3_eval import ANS, G, boot  # noqa: E402

RULE = {"c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 10, "fill": [3, 8]}


def merge(L, d, rule):
    have = set(k for k in (d.get("tower_keys") or []) if k)
    new = [(s, sc) for s, k, sc in zip(d["smiles"], d["keys"], d["s"]) if k not in have]
    if not new or len(d.get("tower_keys") or []) != len(L):
        return L[:25]
    sd = d["fz_sd"] or 1.0
    tz = [((f - d["fz_mean"]) / sd if f is not None else -50.0) for f in d["tower_fz"]]
    out, i, j, n = [], 0, 0, 0
    while (i < len(L) or j < len(new)) and len(out) < 25:
        c = rule["c1"] if not out else rule["c"]
        if j < len(new) and n < rule["kmax"] and len(out) + 1 >= rule["pmin"] and (i >= len(L) or new[j][1] > tz[i] + c):
            out.append(new[j][0]); j += 1; n += 1
        elif i < len(L):
            out.append(L[i]); i += 1
        else:
            break
    if rule.get("fill"):
        f0, fn = rule["fill"]; cut = f0 - 1
        for x in L[:2]:
            if x in out:
                cut = max(cut, out.index(x) + 1)
        head = out[:cut]; hs = set(head)
        block = [x for x, _ in new[:fn] if x not in hs]; bs = set(block)
        out = head + block + [x for x in out[cut:] + L if x not in bs and x not in hs]
        seen = set(); out = [x for x in out if not (x in seen or seen.add(x))][:25]
    return out


def main():
    for which, base in (("h", "vt509b"), ("h", "p509b"), ("tln", "p509b")):
        x = G / f"{base}_{which}" / "x"
        ans = P.answers(ANS[which])
        R = json.loads((x / "vt_lists.json").read_text())
        pre = dict(pd.read_csv(x / "submission_before_vt.csv", dtype=str, keep_default_na=False).values)
        fin = dict(pd.read_csv(x / "submission.csv", dtype=str, keep_default_na=False).values)
        need = {s for v in list(pre.values()) + list(fin.values()) for s in v.split(";") if s}
        kc = {}
        for m, d in R.items():
            kc.update(zip(d["smiles"], d["keys"]))
            L = [s for s in pre.get(m, "").split(";") if s]
            if len(d.get("tower_keys") or []) == len(L):
                kc.update({s: k for s, k in zip(L, d["tower_keys"]) if k})
        miss = sorted(need - set(kc))
        if miss:
            kc.update({s: k for s, k in P.keys_for(miss).items() if s in need and k})

        def rr(lst, m):
            ks = []
            for s in lst:
                k = kc.get(s)
                if k and k not in ks:
                    ks.append(k)
            return 1 / (ks[:25].index(ans[m]) + 1) if ans[m] in ks[:25] else 0.0

        rows = []
        for m in pre:
            if m not in ans or m not in R:
                continue
            L = [s for s in pre[m].split(";") if s]; F = [s for s in fin[m].split(";") if s]
            m10 = merge(L, R[m], RULE)
            if F == L and m10[:25] != L[:25]:
                stratum = False
            else:
                stratum = True
            row = dict(m=m, stratum=stratum, repro=(m10[:25] == F[:25]), pre=rr(L, m), fin=rr(F, m), k10=rr(m10, m) if stratum else rr(L, m))
            for k in (0, 1, 2, 3, 5):
                mk = merge(L, R[m], dict(RULE, kmax=k)) if stratum else L
                row[f"k{k}"] = rr(mk, m)
                row[f"t{k}"] = (mk[:1] != L[:1])
            rows.append(row)
        T = pd.DataFrame(rows)
        S = T[T.stratum]
        print(f"== {which}/{base}: молекул {len(T)}, в страте {len(S)}, слияние kmax=10 воспроизводит итог у {S.repro.mean():.1%} страты")
        print(f"   сумма RR: до яруса {T.pre.sum():.2f}, итог прогона {T.fin.sum():.2f}, пересчёт kmax=10 {T.k10.sum():.2f}")
        for k in (0, 1, 2, 3, 5):
            d = T[f"k{k}"] - T.k10
            print(f"   kmax={k}: {T[f'k{k}'].sum():.2f}, Δ к kmax=10 {boot(d.to_numpy())}, смен лидера vs до яруса {int(T[f't{k}'].sum())}"
                  f" (лучше {int((d > 1e-9).sum())}, хуже {int((d < -1e-9).sum())})")


if __name__ == "__main__":
    main()
