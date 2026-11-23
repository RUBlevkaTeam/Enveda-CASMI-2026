"""Связанные пары поверх простой фрагментации и простая фрагментация поверх ансамбля (EXPERIMENTS §190) — по сохранённым скорам frag_pair.

  .venv/bin/python scripts/frag_pair_combo.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from frag_pair_isomers import D, OUT, z  # noqa: E402

lab = json.load(open(D / "isomer_deep_labels.json"))
sc = {k: json.load(open(D / f"deep_scores_{k}.json")) for k in ("fpnet", "pcdann", "dreamsdann")}
fwd = pd.read_csv(D / "isomer_deep_fwd.csv").set_index("m")
rows = []
for m, v in lab.items():
    f = OUT / f"{m}.npy"
    if not f.exists():
        continue
    cand = [s for s in sc["fpnet"][m] if all(s in sc[k][m] for k in sc)]
    i0 = cand.index(v["answer"])
    R = np.nan_to_num(np.load(f), nan=-1)
    e = np.mean([z([sc[k][m][s] for s in cand]) for k in sc], axis=0)
    rk = lambda s: 1 + int((np.delete(s, i0) > s[i0]).sum()) + 0.5 * int((np.delete(s, i0) == s[i0]).sum())  # noqa: E731
    d = dict(m=m, g="r1h" if v["sub"] == "r1h" else "r1t" if v["sub"] == "r1t" else "r1l+r1n", ens=rk(e), all4=fwd.all4.get(m, np.nan), ice_all=fwd["ice+all"].get(m, np.nan))
    for lo in (0.25, 0.5, 1.0):
        d[f"o{lo}"] = rk(e + lo * z(R[:, 0]))
        for lp in (0.1, 0.25, 0.5):
            d[f"o{lo}p{lp}"] = rk(e + lo * z(R[:, 0]) + lp * z(R[:, 1]))
            d[f"o{lo}c{lp}"] = rk(e + lo * z(R[:, 0]) + lp * z(R[:, 2]))
    rows.append(d)
r = pd.DataFrame(rows)
mrr = lambda x, c: (1 / x[c].where(x[c] <= 25)).fillna(0)  # noqa: E731
print("молекул", len(r))
for c in [c for c in r.columns if c not in ("m", "g")]:
    print(f"{c:10s} MRR@25 {mrr(r, c).mean():.4f} | первых 25 {int((r[c] <= 25).sum())}, 1-х {int((r[c] <= 1).sum())} | по группам " + ", ".join(f"{g} {mrr(x, c).sum():.2f}" for g, x in r.groupby("g")))
rng = np.random.default_rng(0)
for a, b in (("o0.5", "ens"), ("o0.5p0.25", "o0.5"), ("o0.5c0.25", "o0.5")):
    dd = (mrr(r, a) - mrr(r, b)).to_numpy()
    lo, hi = np.percentile(dd[rng.integers(0, len(dd), (10000, len(dd)))].sum(1), [2.5, 97.5])
    print(f"{a} − {b}: ΔΣRR {dd.sum():+.2f} [{lo:+.2f}; {hi:+.2f}], лучше / хуже {int((dd > 0).sum())} / {int((dd < 0).sum())}")
