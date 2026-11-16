"""Добавка собственных скоров форка (ICE, GLACIER) к его же итоговому списку на псевдотестах (EXPERIMENTS §120).

  .venv/bin/python scripts/ice_readd_pseudo.py

Слой без новых данных: z(−ln места) + LAM · z(скор) по кандидатам списка; библиотечные лидеры (library_max ≥ 0.9) не трогаются.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402


def main():
    rows = []
    for name, (run, answers) in U.SETS.items():
        L, ans, lib = U.load(run, answers)
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "metric_key", "ice", "gl"])
        ev["molecule_id"] = ev.molecule_id.astype(str)
        g = {m: d.drop_duplicates("metric_key").set_index("metric_key") for m, d in ev.groupby("molecule_id")}
        for m, lst in L.items():
            if m not in ans or m not in g or len(lst) < 2:
                continue
            e = g[m].reindex(lst)
            rows.append(dict(set=m[:3] if name != "R1h" else ("r1h" if m.startswith("h_") else "anc"), m=m, lib=lib.get(m, 0.0), i0=lst.index(ans[m]) if ans[m] in lst else -1,
                             n=len(lst), ice=e.ice.to_numpy(float), gl=e.gl.to_numpy(float)))
    r = pd.DataFrame(rows)
    z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)  # noqa: E731

    def new_rank(x, col, lam, freeze=False, gate=None):
        if x.i0 < 0:
            return -1
        s = getattr(x, col)
        if x.lib >= 0.9 or np.isfinite(s).sum() < 3:
            return x.i0
        zs = np.where(np.isfinite(s), z(s), 0.0)
        if gate is not None and not (np.nanmax(zs) - zs[0] >= gate):
            return x.i0
        sc = z(-np.log(np.arange(1, x.n + 1))) + lam * zs
        if freeze:
            sc[0] = np.inf
        return int(np.sum(sc > sc[x.i0]))

    rr = lambda i: np.where(i >= 0, 1.0 / (np.maximum(i, 0) + 1), 0.0)  # noqa: E731
    base = rr(r.i0.to_numpy())
    sets = ["r1t", "r1l", "r1n", "r1h", "anc"]
    print("молекул", len(r), {s: int((r.set == s).sum()) for s in sets}, "| база MRR", round(base.mean(), 4), "| со скором ICE", int(r.ice.map(lambda v: np.isfinite(v).sum() >= 3).sum()),
          "GL", int(r.gl.map(lambda v: np.isfinite(v).sum() >= 3).sum()))
    for col in ("ice", "gl"):
        for lam in (0.25, 0.5, 1.0):
            for label, kw in (("", {}), (" заморожен", dict(freeze=True)), (" отрыв ≥ 1.5", dict(gate=1.5)), (" отрыв ≥ 2.0", dict(gate=2.0))):
                ni = np.array([new_rank(x, col, lam, **kw) for x in r.itertuples()])
                d = rr(ni) - base
                lead = int(((ni == 0) & (r.i0 != 0)).sum()) - int(((ni != 0) & (r.i0 == 0)).sum())
                print(f"{col.upper():3s} LAM {lam:4.2f}{label:14s} Δ {d.mean():+.4f} " + " ".join(f"{s} {d[(r.set == s).to_numpy()].mean():+.4f}" for s in sets)
                      + f" | лучше {int((d > 0).sum())} хуже {int((d < 0).sum())} | лидеров {lead:+d}")


if __name__ == "__main__":
    main()
