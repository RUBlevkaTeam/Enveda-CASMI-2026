"""Спектральные ядра скорера GLACIER (gl_ex_mean, WP11) — своя реализация по спецификации.

  clean_peaks   — чистка пиков запроса: m/z ≤ прекурсор + запас, интенсивность ≥ floor · максимум (максимум — по пикам
                  до прекурсора + запас), m/z > 0, топ-k по интенсивности; → (m/z, интенсивность / максимум) float32 по m/z;
  prep_query    — пики для энтропийного сходства: интенсивность ≥ floor · максимум, топ-k (порядок m/z сохраняется),
                  веса p = I^power / ΣI^power и «энтропийное взвешивание» (Li et al., 2021): при энтропии S < 3 — p^w,
                  w = 0.25 + 0.25 · S, с перенормировкой;
  entropy_sim   — энтропийное сходство спектров с допуском max(tol Да, ppm · m/z): слияние двух отсортированных списков
                  (совпавшие пики складываются пополам), s = 1 − (2·S(AB) − S(A) − S(B)) / ln 4, обрезка в [0, 1];
  post          — предсказание GLACIER (строки [m/z, интенсивность]): без нулевых → слияние одинаковых m/z (4 знака) по
                  максимуму → топ-k → по m/z → / максимум (float32);
  merge         — суммарный спектр из предсказаний при CE 20 / 40 / 60: каждое / свой максимум, сумма по m/z (4 знака),
                  / максимум.
С numba (есть в образе Kaggle) ядра компилируются; без неё — тот же код на numpy / python (медленнее, для тестов).
Порядок при равных интенсивностях на границе топ-k — устойчивая сортировка (единственное место, где возможны отличия от
других реализаций того же определения; см. паритет в docs/glacier-ft-plan.md).
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - зависит от окружения
    import numba
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    numba = None
    HAVE_NUMBA = False

_JIT: dict = {}


def njit(*a, **k):
    """numba.njit с откатом: если компиляция ядра не удалась (версия numba, типы), то же ядро исполняется как python —
    медленнее, но с тем же результатом; без numba — сразу python."""
    def wrap(f):
        if numba is None:
            return f
        jitted = numba.njit(**k)(f)

        def call(*args):
            state = _JIT.get(f.__name__)
            if state == "py":
                return f(*args)
            try:
                return jitted(*args)
            except Exception as e:  # noqa: BLE001 — ошибки типизации / компиляции numba
                if state == "ok":
                    raise
                import warnings
                warnings.warn(f"numba: {f.__name__} не скомпилирован ({type(e).__name__}) — python")
                _JIT[f.__name__] = "py"
                return f(*args)
            finally:
                _JIT.setdefault(f.__name__, "ok")

        call.py_func = f
        return call
    if a and callable(a[0]):
        return wrap(a[0])
    return wrap

LOG4 = float(np.log(4.0))
SIM_EPS = 1e-9


def _topk_by_intensity(vals, k):
    """Позиции k наибольших значений (устойчивый порядок при равенстве: из равных берутся более поздние позиции, как у
    «последних k» после сортировки по возрастанию). В ядрах — та же строка инлайном (вызов из скомпилированного кода)."""
    o = np.argsort(vals, kind="mergesort")
    return o[len(vals) - k:]


@njit(cache=False)
def clean_peaks(mz, it, prec, floor, topk, over):
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec + over and it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    keep = np.empty(n, np.int64)
    c = 0
    for i in range(n):
        if mz[i] <= prec + over and it[i] >= thr and mz[i] > 0:
            keep[c] = i
            c += 1
    idx = keep[:c]
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        idx = idx[np.argsort(v, kind="mergesort")[c - topk:]]
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float64)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]] / mx
    o = np.argsort(om, kind="mergesort")
    return om[o].astype(np.float32), oi[o].astype(np.float32)


@njit(cache=False)
def entropy_weights(it, power, ent_weight):
    n = len(it)
    p = np.empty(n, np.float64)
    s = 0.0
    for i in range(n):
        v = it[i] ** power
        p[i] = v
        s += v
    if s <= 0:
        return p
    for i in range(n):
        p[i] /= s
    if ent_weight:
        ent = 0.0
        for i in range(n):
            if p[i] > 0:
                ent -= p[i] * np.log(p[i])
        if ent < 3.0:
            w = 0.25 + 0.25 * ent
            s2 = 0.0
            for i in range(n):
                p[i] = p[i] ** w
                s2 += p[i]
            if s2 > 0:
                for i in range(n):
                    p[i] /= s2
    return p


@njit(cache=False)
def prep_query(mz, it, floor, topk, power, ent_weight):
    n = len(mz)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    thr = floor * mx
    keep = np.empty(n, np.int64)
    c = 0
    for i in range(n):
        if it[i] >= thr:
            keep[c] = i
            c += 1
    idx = keep[:c]
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c):
            v[i] = it[idx[i]]
        idx = np.sort(idx[np.argsort(v, kind="mergesort")[c - topk:]])
        c = topk
    om = np.empty(c, np.float64)
    oi = np.empty(c, np.float64)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]]
    return om, entropy_weights(oi, power, ent_weight)


@njit(cache=False)
def entropy_sim(qmz, qp, cmz, cp, tol, ppm):
    n = len(qmz)
    m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    sa = 0.0
    for x in range(n):
        if qp[x] > 0:
            sa -= qp[x] * np.log(qp[x])
    sb = 0.0
    for x in range(m):
        if cp[x] > 0:
            sb -= cp[x] * np.log(cp[x])
    sab = 0.0
    i = 0
    j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            v = qp[i] * 0.5
            i += 1
        elif d > t:
            v = cp[j] * 0.5
            j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5
            i += 1
            j += 1
        if v > 0:
            sab -= v * np.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0:
            sab -= v * np.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0:
            sab -= v * np.log(v)
        j += 1
    s = 1.0 - (2.0 * sab - sa - sb) / LOG4
    if s < SIM_EPS:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s


def post(sp: np.ndarray, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
    sp = np.asarray(sp)
    sp = sp[(sp[:, 1] > 0) & (sp[:, 0] > 0)]
    if not len(sp):
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    key = np.round(sp[:, 0].astype(np.float64), 4)
    u, inv = np.unique(key, return_inverse=True)
    it = np.zeros(len(u), np.float64)
    np.maximum.at(it, inv, sp[:, 1].astype(np.float64))
    if len(u) > k:
        o = np.argsort(-it, kind="stable")[:k]
        u, it = u[o], it[o]
    o = np.argsort(u)
    u, it = u[o], it[o]
    return u.astype(np.float32), (it / it.max()).astype(np.float32)


def merge(specs: list) -> tuple[np.ndarray, np.ndarray]:
    mz = np.concatenate([np.asarray(s[0], np.float64) for s in specs])
    it = np.concatenate([np.asarray(s[1], np.float64) / np.max(s[1]) for s in specs])
    u, inv = np.unique(np.round(mz, 4), return_inverse=True)
    w = np.bincount(inv, weights=it)
    return u, w / w.max()


def prep_spectrum(mz, it, prec: float, floor: float = 0.002, topk: int = 256, power: float = 1.0,
                  ent_weight: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Запрос: чистка (0.001, топ-512, ≤ прекурсор + 2) дважды (как кэш библиотеки + скорер) → prep_query."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    m1, i1 = clean_peaks(mz, it, float(prec), 0.001, 512, 2.0)
    m2, i2 = clean_peaks(m1.astype(np.float64), i1.astype(np.float64), float(prec), 0.001, 512, 2.0)
    return prep_query(m2.astype(np.float64), i2.astype(np.float64), floor, topk, power, ent_weight)
