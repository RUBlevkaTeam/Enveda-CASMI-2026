"""Замена лидера по собственным свидетельствам базы с правилом слоя атласа (EXPERIMENTS §177).

  .venv/bin/python scripts/swap_by_evidence.py

Правило то же, что у слоя атласа (casmi.alead.decide): среди кандидатов списка с оценкой берётся z-отрыв первого по оценке от
второго; лидер меняется, если первый по оценке — не лидер, отрыв ≥ порога, у лидера есть оценка и библиотечное совпадение < 0.9.
Оценка — не косинус с атласом, а то, что база уже считает для своих кандидатов: `ice` (ICEBERG), `gl` (GLACIER), их сумма z.
Отличие от атласа: оценка есть и у кандидатов вне баз природных соединений (хранилище атласа их не содержит, а NPX показал, что
ответы там часты). Списки — `pre_apex_extlib`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402


def decide(s, gap, min_scored=3):
    ok = np.isfinite(s)
    if ok.sum() < min_scored or not ok[0]:
        return None
    z = (s - np.nanmean(s)) / (np.nanstd(s) + 1e-9)
    top = int(np.nanargmax(s))
    second = float(np.sort(z[ok])[-2])
    return top if (top != 0 and z[top] - second >= gap) else None


def main():
    rows = []
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = P.ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet")
        ev["m"] = ev.molecule_id.astype(str)
        byk = {(m, k): (i, g) for m, k, i, g in zip(ev.m, ev.metric_key, ev.ice, ev.gl)}
        lib = ev.groupby("m", sort=False).library_max.first().to_dict()
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            ks = []
            for x in v.split(";"):
                k = kc.get(x)
                if k and k not in ks:
                    ks.append(k)
            if not ks:
                continue
            ice = np.array([byk.get((m, k), (np.nan, np.nan))[0] for k in ks], float)
            gl = np.array([byk.get((m, k), (np.nan, np.nan))[1] for k in ks], float)
            zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9) if np.isfinite(a).sum() >= 3 else np.full(len(a), np.nan)  # noqa: E731
            both = zs(ice) + zs(gl)
            i0 = ks.index(ans[m]) if ans[m] in ks else -1
            name = {"h": "R1h " + ("NP" if grp.get(m) == "да" else "вне NP"), "k": "R1k " + ("MULTIPLEX" if grp.get(m) == "MULTIPLEX" else "вне MULTIPLEX"),
                    "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]
            for sig, s in (("ice", ice), ("gl", gl), ("ice+gl", both)):
                for gap in (0.5, 0.75, 1.0, 1.5, 2.0):
                    t = decide(s, gap) if float(lib.get(m, 0.0) or 0.0) < 0.9 else None
                    if t is None:
                        continue
                    rows.append(dict(set=name, sig=sig, gap=gap, found=t == i0, lost=i0 == 0,
                                     d=(1 - 1 / (i0 + 1)) if t == i0 else (-0.5 if i0 == 0 else ((1 / (i0 + 2) - 1 / (i0 + 1)) if 0 < i0 < t else 0.0))))
    d = pd.DataFrame(rows)
    order = ["R1n", "R1k вне MULTIPLEX", "R1h NP", "R1h вне NP", "R1k MULTIPLEX", "R1l", "R1t"]
    for sig in ("ice", "gl", "ice+gl"):
        print(f"\n== оценка {sig}: замен / найдено / потеряно / ΔRR по порогам z-отрыва")
        print(f"{'набор':20s}" + "".join(f"{'порог ' + str(g):>22s}" for g in (0.5, 0.75, 1.0, 1.5, 2.0)))
        for s in order + ["природные вместе"]:
            x = d[(d.sig == sig) & (d.set.isin(["R1n", "R1k вне MULTIPLEX", "R1h NP", "R1h вне NP"]) if s == "природные вместе" else d.set == s)]
            cells = []
            for g in (0.5, 0.75, 1.0, 1.5, 2.0):
                y = x[x.gap == g]
                cells.append(f"{len(y):3d} / {int(y.found.sum()):2d} / {int(y.lost.sum()):2d} / {y.d.sum():+5.2f}")
            print(f"{s:20s}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
