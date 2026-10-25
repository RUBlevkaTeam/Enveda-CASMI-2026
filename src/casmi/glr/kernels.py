# Перенесено из casmi/e1/search.py (LOG4, _weights, prep_query, entropy_sim) и casmi/e1/spectra.py (clean_peaks) —
# код ahmedberatozer (MIT, Copyright (c) 2026 Ahmed Berat Özer; см. LICENSE-MIT-ahmedberatozer.txt; источник обоих
# модулей e1: ahmedberatozer/casmi26-v3-models code/casmi/spectra.py, sha256 e2481761…ae74).
# Изменения: (1) отдельный модуль только с ядрами раннера GLACIER — тела функций дословно, флаги fastmath как в e1
# (clean_peaks без fastmath, _weights / prep_query / entropy_sim с fastmath=True); (2) entropy_sim: сходство s < SIM_EPS
# (1e-9, константа модуля) обнуляется — в e1 сравнение с 0.0; (3) экспорт HAVE_NUMBA (метаданные прогона раннера);
# (4) cache=False вместо cache=True: ядра компилируются в каждом процессе и ничего не пишут на диск (NUMBA_CACHE_DIR
# ноутбука — в /kaggle/working, то есть в выходе кернела; эталон кэш тоже не пишет; docs/glr-spec.md, поправки);
# (5) откат на чистый Python при любом исключении импорта numba, а не только ImportError (как у эталона).
# numba необязательна (как в e1): без неё njit — тождественный декоратор, те же функции чистым Python (локальные тесты).
"""Спектральные ядра раннера GLACIER (numba): чистка пиков, подготовка запроса, энтропийное сходство."""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # нет numba (локальные тесты) или она не импортируется: те же функции чистым Python
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

LOG4 = np.log(4.0)
SIM_EPS = 1e-9  # entropy_sim: s < SIM_EPS → 0.0


@njit(cache=False)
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


@njit(cache=False, fastmath=True)
def _weights(it, power, ent_weight):
    """Intensity transform + normalisation to sum 1, with optional entropy weighting (Li 2021)."""
    n = len(it)
    p = np.empty(n, np.float64)
    s = 0.0
    for i in range(n):
        v = it[i] ** power
        p[i] = v; s += v
    if s <= 0:
        return p
    for i in range(n):
        p[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(n):
            if p[i] > 0:
                S -= p[i] * np.log(p[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(n):
                p[i] = p[i] ** w; s2 += p[i]
            if s2 > 0:
                for i in range(n):
                    p[i] /= s2
    return p


@njit(cache=False, fastmath=True)
def prep_query(mz, it, floor, topk, power, ent_weight):
    """Clean (no precursor cut) + weights -> (mz float64, p float64)."""
    n = len(mz)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    thr = floor * mx
    c = 0
    for i in range(n):
        if it[i] >= thr:
            c += 1
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thr:
            idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        k2.sort()
        idx = k2
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float64)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]]
    return om, _weights(oi, power, ent_weight)


@njit(cache=False, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol, ppm_tol):
    """Spectral entropy similarity between two weight-normalised, m/z-sorted peak lists.
    Match tolerance = max(tol Da, ppm_tol * mz * 1e-6)."""
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    SA = 0.0
    for x in range(n):
        if qp[x] > 0:
            SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0:
            SB -= cp[x] * np.log(cp[x])
    SAB = 0.0
    i = 0; j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            v = qp[i] * 0.5; i += 1
        elif d > t:
            v = cp[j] * 0.5; j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5; i += 1; j += 1
        if v > 0:
            SAB -= v * np.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            SAB -= v * np.log(v)
        j += 1
    s = 1.0 - (2.0 * SAB - SA - SB) / LOG4
    if s < SIM_EPS:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s
