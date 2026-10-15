# Перенесено из casmi/spectra.py ahmedberatozer (MIT, Copyright (c) 2026 Ahmed Berat Özer; см. LICENSE-MIT-ahmedberatozer.txt;
# источник: ahmedberatozer/casmi26-v3-models code/casmi/spectra.py, sha256 e2481761…ae74).
# Изменения: оставлены только clean_peaks (кэш спектров, build.py) и merge_spectra (merge-аугментация, traindata.py) —
# тела функций дословно, кроме одного: цикл слияния близких m/z в merge_spectra вынесен в _merge_keep под numba
# (@njit(nogil=True): поток предвыборки батчей не держит GIL), логика цикла та же. Без numba (локальное окружение)
# njit — тождественный декоратор, результат тот же, только медленнее.
"""Spectrum kernels (numba): cleaning, merging."""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # нет numba (локальные тесты): те же функции чистым Python
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True)
def clean_peaks(mz, it, prec_mz, floor, topk, max_over_prec):
    """Filter peaks: > prec+max_over_prec removed, relative floor, top-k by intensity; sorted by m/z.
    Returns (mz float32, it float32 normalised to max=1)."""
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float32)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]] / mx
    o = np.argsort(om)
    om2 = np.empty(c, np.float32)
    oi2 = np.empty(c, np.float32)
    for i in range(c):
        om2[i] = om[o[i]]
        oi2[i] = oi[o[i]]
    return om2, oi2


@njit(cache=True, nogil=True)
def _merge_keep(mz, it, mz_tol):
    """Маска пиков после слияния близких m/z (mz по возрастанию): из цепочки ближе mz_tol остаётся самый интенсивный."""
    keep = np.ones(len(mz), np.bool_)
    last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    return keep


def merge_spectra(pairs, mz_tol=0.005, max_peaks=None):
    """Merge several (mz, intensity) lists of one molecule into one peak list (max intensity
    per near-duplicate m/z; each spectrum first normalised to base peak 1)."""
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = _merge_keep(mz, it, mz_tol)
    mz, it = mz[keep], it[keep]
    if max_peaks is not None and len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]; top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)
