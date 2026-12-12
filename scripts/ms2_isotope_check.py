"""Изотопные пики (+1.00336 Да) в MS2 видимого теста (EXPERIMENTS §227).

Если окно изоляции пропускает изотополог M+1, отношение I(M+1)/I(M) у предшественника и фрагментов
несёт число атомов углерода (≈ 1.1% на атом C). Скрипт считает, как часто такие пики есть у
предшественника и у пяти сильнейших фрагментов.

  .venv/bin/python scripts/ms2_isotope_check.py          # ~5 с
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D13C = 1.003355
PPM = 10e-6


def main():
    t = pd.read_parquet(ROOT / "data/test.parquet")
    rows = []
    for r in t.itertuples():
        mz = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        if len(mz) < 3:
            continue
        p = r.precursor_mz
        near = lambda x: np.where(np.abs(mz - x) <= x * PPM)[0]  # noqa: E731
        i0, i1 = near(p), near(p + D13C)
        prec = it[i0].max() if len(i0) else 0.0
        prec1 = it[i1].max() if len(i1) else 0.0
        sel = np.where(mz < p - 2)[0]
        top = sel[np.argsort(-it[sel])[:5]] if len(sel) else []
        ratios = [it[near(mz[j] + D13C)].max() / it[j] for j in top if len(near(mz[j] + D13C))]
        rows.append(dict(prec=prec, prec1=prec1, frag_has=len(ratios), ntop=len(top),
                         frag_ratio=np.median(ratios) if ratios else np.nan, mzp=p, n=len(mz)))
    d = pd.DataFrame(rows)
    hasp = d.prec > 0
    rr = (d.prec1 / d.prec)[hasp & (d.prec1 > 0)]
    print("spectra", len(d), "| peaks median", int(d.n.median()), "| precursor m/z median", round(d.mzp.median(), 1))
    print("precursor peak present", round(hasp.mean(), 3),
          "| M+1 present when precursor present", round((d.prec1[hasp] > 0).mean(), 3))
    print("I(M+1)/I(M) precursor p10/p50/p90", rr.quantile([.1, .5, .9]).round(3).tolist())
    print("top-5 fragments with a +1.003 peak: mean", round(d.frag_has.mean(), 2), "of", round(d.ntop.mean(), 2),
          "| fragment I(M+1)/I(M) median", round(d.frag_ratio.median(), 3))


if __name__ == "__main__":
    main()
