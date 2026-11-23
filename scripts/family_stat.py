"""Идея B (EXPERIMENTS §179): «семьи» внутри набора — доля молекул, у которых есть сосед с разностью масс, равной известной
биотрансформации, и похожим спектром (модифицированный косинус).

  .venv/bin/python scripts/family_stat.py     # видимый тест и тесты псевдонаборов: нулевой уровень для считывания на LB

Функция `family_share` дословно вставляется в ячейку считывания (scripts/make_fork_readout.py fam), поэтому зависит только от
numpy / pandas. Спектр молекулы — объединение её спектров одного аддукта ([M+H]+, иначе [M-H]-): 60 самых интенсивных пиков,
корень из интенсивности, норма 1. Пара — один и тот же аддукт, |ΔM − Δ| ≤ 0.003 Да для Δ из таблицы; сходство — жадное сопоставление
пиков с допуском 0.01 Да без сдвига и со сдвигом на Δ.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FAMILY_SRC = r'''
FAM_DELTAS = {'CH2': 14.01565, 'O': 15.99491, 'H2': 2.01565, 'H2O': 18.01056, 'CO': 27.99491, 'CH2O': 30.01056, 'C2H2O': 42.01056, 'CO2': 43.98983,
              'C2H4': 28.03130, 'C5H8': 68.06260, 'C5H8O4': 132.04226, 'C6H10O4': 146.05791, 'C6H10O5': 162.05282, 'C6H8O6': 176.03209, 'SO3': 79.95682,
              'C7H4O4': 152.01096, 'C9H6O3': 162.03169, 'C10H8O3': 176.04734}


def fam_spectra(test):
    """{molecule_id: (adduct, precursor m/z, mz[], w[])} - one merged spectrum per molecule, [M+H]+ preferred, else [M-H]-."""
    import numpy as np
    out = {}
    for mid, g in test.groupby(test.molecule_id.astype(str), sort=False):
        for ad in ('[M+H]+', '[M-H]-'):
            s = g[g.adduct == ad]
            if not len(s):
                continue
            d = {}
            for mz, it in zip(s.ms2_mzs, s.ms2_normalized_intensities):
                mz, it = np.asarray(mz, float), np.asarray(it, float)
                if not len(mz) or it.max() <= 0:
                    continue
                for a, b in zip(np.round(mz, 2), it / it.max()):
                    d[a] = max(d.get(a, 0.0), float(b))
            if len(d) < 5:
                continue
            ks = np.array(sorted(d)); w = np.array([d[k] for k in ks])
            keep = np.sort(np.argsort(-w)[:60])
            ks, w = ks[keep], np.sqrt(w[keep])
            out[mid] = (ad, float(s.precursor_mz.median()), ks, w / np.linalg.norm(w))
            break
    return out


def fam_modcos(a, b, shift, tol=0.01):
    """Greedy modified cosine of two normalised spectra: peaks match directly or shifted by `shift` (b - a)."""
    import numpy as np
    am, aw, bm, bw = a[2], a[3], b[2], b[3]
    pairs = []
    for sh in (0.0, shift):
        lo = np.searchsorted(bm, am + sh - tol, 'left'); hi = np.searchsorted(bm, am + sh + tol, 'right')
        for i in np.flatnonzero(hi > lo):
            for j in range(lo[i], hi[i]):
                pairs.append((aw[i] * bw[j], i, j))
    pairs.sort(reverse=True)
    ua, ub, s, n = set(), set(), 0.0, 0
    for v, i, j in pairs:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); s += v; n += 1
    return s, n


def family_share(test, min_cos=0.6, min_peaks=6, tol=0.003):
    """(share of molecules with a family neighbour, number of such molecules, number of molecules with a usable spectrum)."""
    import numpy as np
    sp = fam_spectra(test)
    ids = list(sp)
    by = {}
    for m in ids:
        by.setdefault(sp[m][0], []).append(m)
    deltas = np.array(sorted(FAM_DELTAS.values()))
    hit = set()
    for ad, ms in by.items():
        pm = np.array([sp[m][1] for m in ms]); o = np.argsort(pm); pm = pm[o]; ms = [ms[i] for i in o]
        for i in range(len(ms)):
            for dlt in deltas:
                lo, hi = np.searchsorted(pm, pm[i] + dlt - tol, 'left'), np.searchsorted(pm, pm[i] + dlt + tol, 'right')
                for j in range(lo, hi):
                    c, n = fam_modcos(sp[ms[i]], sp[ms[j]], pm[j] - pm[i])
                    if c >= min_cos and n >= min_peaks:
                        hit.add(ms[i]); hit.add(ms[j])
    n_all = test.molecule_id.astype(str).nunique()
    return len(hit) / max(n_all, 1), len(hit), len(ids)
'''
exec(FAMILY_SRC)


def main():
    sets = {"видимый тест (Enveda-180, случайные 400)": "data/test.parquet", "R1h (природные, не родственны)": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet",
            "R1t + R1l + R1n": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "R1k (68% — синтетические серии MULTIPLEX)": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}
    for name, f in sets.items():
        t = pd.read_parquet(ROOT / f, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        for mc in (0.5, 0.6, 0.7):
            sh, n, k = family_share(t, min_cos=mc)  # noqa: F821
            print(f"{name:44s} порог косинуса {mc}: молекул с соседом-«родственником» {n:3d} из {t.molecule_id.nunique()} ({100 * sh:.1f}%), со спектром {k}")


if __name__ == "__main__":
    main()
