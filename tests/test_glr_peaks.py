"""Пики раннера GLACIER (casmi.glr.peaks) — docs/glr-spec.md §2.6–2.8, §5.2–5.3, §6 п.4–7.

Константы и их типы (специализация numba), prep_spectrum (два прохода clean_peaks по float32-выходу, затем
prep_query), post (ключи np.round до 4 знаков, максимум по ключу, top-k с равенствами к меньшему ключу) и merge (суммы
по ключу в порядке склейки, как np.bincount). Ядра здесь — запасной путь чистого Python (numba в .venv нет); dtype и
правила равенств от этого не зависят.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from casmi.glr import kernels as K
from casmi.glr import peaks as P

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/casmi/glr/peaks.py"
F32, F64 = np.float32, np.float64


def _f32(*rows):
    return np.array(rows, np.float32).reshape(-1, 2)


def _eq(a, b) -> bool:
    """Побитовое равенство массивов (dtype, форма, байты)."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# --------------------------------------------------------------------------------------------- модуль, константы ----
def test_imports_numpy_and_kernels_only():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            assert [a.name for a in n.names] == ["numpy"], ast.unparse(n)
        elif isinstance(n, ast.ImportFrom):
            assert (n.level, n.module) in ((0, "__future__"), (1, "kernels")), ast.unparse(n)


def test_constants_values_and_types():
    """Типы задают специализацию ядер numba (§6 п.4): python float, int и bool именно этих типов."""
    exp = dict(FLOOR=(0.002, float), TOPK=(256, int), POWER=(1.0, float), ENTW=(True, bool), TOL=(0.01, float),
               PPM=(20.0, float), CLEAN_FLOOR=(0.001, float), CLEAN_TOPK=(512, int), CLEAN_OVER=(2.0, float))
    for name, (v, t) in exp.items():
        x = getattr(P, name)
        assert type(x) is t and x == v, name
    assert P.prep_query is K.prep_query and P.clean_peaks is K.clean_peaks


# ------------------------------------------------------------------------------------------------------ post ----
def _post_ref(arr, k=100):
    """Независимая запись §2.7: словарь ключ → максимум, sorted по (−it, ключ), первые k, снова по ключу."""
    d = {}
    for m, i in np.asarray(arr).tolist():
        if i > 0 and m > 0:
            key = float(np.round(m, 4))
            d[key] = max(d.get(key, 0.0), i)
    if not d:
        return np.empty(0, F32), np.empty(0, F32)
    top = sorted(sorted(d.items(), key=lambda t: (-t[1], t[0]))[:k])
    mx = max(v for _, v in top)
    return np.array([a for a, _ in top], F32), np.array([v / mx for _, v in top], F32)


def test_post_p1_filter_and_merge_by_max():
    arr = _f32([150, 0], [100.00001, 0.5], [100.00003, 0.8], [0, 1], [75.5, 0.2], [-1, 0.9], [200, np.nan])
    mz, it = P.post(arr)
    assert _eq(mz, np.array([75.5, 100.0], F32)) and _eq(it, np.array([0.25, 1.0], F32))


@pytest.mark.parametrize("rows,k,mz,it", [
    ([[300, 0.5], [100, 0.5], [200, 0.5], [50, 0.25]], 2, [100.0, 200.0], [1.0, 1.0]),   # P2: равенство → меньшие
    ([[300, 0.4], [100, 0.2], [200, 0.4], [50, 0.3]], 2, [200.0, 300.0], [1.0, 1.0]),    # P3
    ([[300, 0.5], [100, 0.5], [200, 0.5], [50, 0.25]], 3, [100.0, 200.0, 300.0], [1.0, 1.0, 1.0]),
    ([[300, 0.5], [100, 0.5], [200, 0.5], [50, 0.25]], 4, [50.0, 100.0, 200.0, 300.0], [0.5, 1.0, 1.0, 1.0]),
    ([[300, 0.5], [100, 0.5], [200, 0.5], [50, 0.25]], 1, [100.0], [1.0]),
    ([[5, 1], [4, 1], [3, 1], [2, 1], [1, 1]], 2, [1.0, 2.0], [1.0, 1.0]),
    ([[1, 1], [2, 2], [3, 2], [4, 1], [5, 2]], 2, [2.0, 3.0], [1.0, 1.0]),
])
def test_post_topk_ties(rows, k, mz, it):
    a, b = P.post(np.array(rows, F32), k=k)
    assert _eq(a, np.array(mz, F32)) and _eq(b, np.array(it, F32)), (a, b)


def test_post_merged_key_competes_with_its_max():
    """Ключ слитых строк участвует в top-k своим максимумом (не суммой); равные ключи сливаются до отбора."""
    arr = _f32([100.00001, 0.3], [100.00002, 0.3], [200, 0.5], [300, 0.4])
    mz, it = P.post(arr, k=2)
    assert _eq(mz, np.array([200.0, 300.0], F32)) and _eq(it, np.array([1.0, 0.8], F32))
    arr = _f32([100.00001, 0.3], [100.00002, 0.5], [200, 0.5], [300, 0.4])
    mz, it = P.post(arr, k=2)
    assert _eq(mz, np.array([100.0, 200.0], F32)) and _eq(it, np.array([1.0, 1.0], F32))


@pytest.mark.parametrize("arr", [np.zeros((0, 2), F32), _f32([10.0, 0.0]), _f32([0.0, 1.0]), _f32([-5.0, 1.0]),
                                 _f32([np.nan, 1.0]), _f32([10.0, np.nan]), _f32([10.0, -1.0], [np.nan, np.nan])])
def test_post_empty(arr):
    mz, it = P.post(arr)
    assert mz.dtype == it.dtype == F32 and mz.shape == it.shape == (0,)


def test_post_keys_are_rounded_from_float64_of_float32():
    """Ключ — np.round(float64(mz float32), 4), выход — сами ключи (не исходные m/z), float32."""
    v = F32(100.00005)
    assert float(v) == 100.00005340576172 and np.round(100.00005, 4) == 100.0   # float64 тот же текст → 100.0
    mz, _ = P.post(np.array([[v, 1.0]], F32))
    assert _eq(mz, np.array([100.0001], F32))
    mz, _ = P.post(_f32([123.45678, 1.0]))
    assert _eq(mz, np.array([123.4568], F32))
    # numpy-округление, не round Python: 244.82815 → 244.8282 (round → 244.8281); f32-вход — тот же ключ
    assert np.round(244.82815, 4) == 244.8282 and round(244.82815, 4) == 244.8281
    mz, _ = P.post(np.array([[244.82815, 1.0]], F64))
    assert _eq(mz, np.array([244.8282], F32))


def test_post_dtype_chain():
    """it / max — в float64, затем float32; вход float32 → выход float32 той же длины."""
    arr = _f32([50, 3.0], [60, 7.0], [70, 11.0])
    mz, it = P.post(arr)
    w = arr[:, 1].astype(F64)
    assert _eq(it, (w / w.max()).astype(F32)) and mz.dtype == F32
    assert it.max() == F32(1.0)


@pytest.mark.parametrize("seed", range(6))
def test_post_random_vs_reference(seed):
    """Случайные выходы с равными ключами (сетка m/z 1e-5) и равными интенсивностями (целые / 8), k на границе."""
    rng = np.random.default_rng(seed)
    for _ in range(40):
        r = int(rng.integers(0, 300))
        mz = np.round(rng.uniform(-5.0, 1600.0, r), int(rng.choice([1, 2, 5])))
        if r and rng.random() < 0.5:
            mz[rng.integers(0, r, r // 3)] = mz[0] + rng.choice([0.0, 1e-5, 4e-5, 6e-5], r // 3)
        it = rng.integers(-1, 9, r) / 8.0
        it[rng.random(r) < 0.03] = np.nan
        arr = np.stack([mz, it], 1).astype(F32)
        for k in (1, 5, 100, int(rng.integers(1, 400))):
            a, b = P.post(arr, k=k)
            ra, rb = _post_ref(arr, k)
            assert _eq(a, ra) and _eq(b, rb), (seed, k)


def test_post_default_k_100():
    arr = np.stack([np.arange(1, 251, dtype=F64), np.ones(250)], 1).astype(F32)
    mz, it = P.post(arr)
    assert len(mz) == 100 and _eq(mz, np.arange(1, 101).astype(F32))        # все равны → 100 меньших ключей
    assert P.post.__defaults__ == (100,)


# ----------------------------------------------------------------------------------------------------- merge ----
def _merge_ref(parts):
    """Независимая запись §2.8: последовательное накопление словарём в порядке склейки, затем деление на максимум."""
    acc = {}
    for m, i in parts:
        mx = max(i.tolist())
        for a, b in zip(m.tolist(), i.tolist()):
            key = float(np.round(a, 4))
            acc[key] = acc.get(key, 0.0) + b / mx
    keys = sorted(acc)
    w = np.array([acc[k] for k in keys])
    return np.array(keys, F64), w / w.max()


def test_merge_m1():
    parts = [(np.array([100.0, 200.0]), np.array([1.0, 0.5])), (np.array([100.0, 150.0]), np.array([2.0, 4.0])),
             (np.array([200.0]), np.array([0.25]))]
    u, w = P.merge(parts)
    assert _eq(u, np.array([100.0, 150.0, 200.0])) and _eq(w, np.array([1.0, 0.6666666666666666, 1.0]))


def test_merge_m2_rounding_keys():
    parts = [(np.array([100.00004, 100.00006]), np.array([1.0, 1.0])), (np.array([100.0001]), np.array([3.0])),
             (np.array([99.99995]), np.array([1.0]))]
    u, w = P.merge(parts)
    assert _eq(u, np.array([100.0, 100.0001])) and _eq(w, np.array([1.0, 1.0]))


def test_merge_accumulates_in_concatenation_order():
    """Суммы по ключу — слева направо с 0.0 (np.bincount): ((1 + ε) + ε) = 1, а не 1 + 2ε."""
    eps = 2.0 ** -53
    parts = [(np.array([100.0, 300.0]), np.array([1.0, 1.0])), (np.array([100.0, 300.0]), np.array([eps, 1.0])),
             (np.array([100.0, 300.0]), np.array([eps, 1.0]))]
    u, w = P.merge(parts)
    assert _eq(u, np.array([100.0, 300.0]))
    assert w[0] == 1.0 / 3.0                              # (1 + ε) + ε = 1 → 1 / 3
    assert w[0] != (eps + eps + 1.0) / 3.0                # обратный порядок дал бы (1 + 2ε) / 3
    u2, w2 = P.merge(parts[::-1])
    assert w2[0] == (eps + eps + 1.0) / 3.0


def test_merge_part_normalisation_and_dtype():
    parts = [(np.array([50.0], F32), np.array([4.0], F32)), (np.array([50.0, 60.0]), np.array([1.0, 3.0]))]
    u, w = P.merge(parts)
    assert u.dtype == w.dtype == F64
    s50 = 1.0 + 1.0 / 3.0                                   # 4/4 из части 1 + 1/3 из части 2
    assert _eq(u, np.array([50.0, 60.0])) and _eq(w, np.array([1.0, 1.0 / s50]))


def test_merge_single_part_and_empty():
    u, w = P.merge([(np.array([300.0, 100.0, 100.00001]), np.array([1.0, 2.0, 2.0]))])
    assert _eq(u, np.array([100.0, 300.0])) and _eq(w, np.array([1.0, 0.25]))
    with pytest.raises(ValueError):
        P.merge([])


def test_merge_float32_keys_shift_above_1024():
    """§6 п.5: в кэше — float64 от float32-ключей post; merge округляет их снова. При m/z ≥ 1024 половина ulp float32
    (≈6.1e-5) больше 5e-5: ключ 1024.0003 → float32 1024.000244… → 1024.0002; ниже 1024 ключ сохраняется."""
    k_hi, k_lo = float(np.float64(F32(1024.0003))), float(np.float64(F32(512.0003)))
    assert k_hi == 1024.000244140625 and k_lo == 512.0003051757812
    u, w = P.merge([(np.array([F32(1024.0003), F32(512.0003)], F32).astype(F64), np.array([1.0, 0.5]))])
    assert _eq(u, np.array([512.0003, 1024.0002]))
    # тот же путь через post (float64-вход с ключом 1024.0003): post отдаёт float32-ключ, merge сдвигает его
    mz, it = P.post(np.array([[1024.0003, 1.0], [512.0003, 0.5]], F64))
    assert _eq(mz, np.array([512.0003, 1024.0003], F32))
    u, w = P.merge([(mz.astype(F64), it.astype(F64)), (np.array([1024.0002]), np.array([1.0]))])
    assert _eq(u, np.array([512.0003, 1024.0002])) and _eq(w, np.array([0.25, 1.0]))
    # float32-выход модели: ключ post уже от float32-значения — повторное округление его не меняет
    mz, _ = P.post(_f32([1024.0003, 1.0], [2048.00037, 1.0]))
    assert _eq(np.round(mz.astype(F64), 4), np.round(np.array([F32(1024.0003), F32(2048.00037)], F64), 4))


@pytest.mark.parametrize("seed", range(4))
def test_merge_random_vs_reference(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(50):
        parts = []
        for _ in range(int(rng.integers(1, 5))):
            r = int(rng.integers(1, 60))
            mz = np.round(rng.uniform(40.0, 1500.0, r), int(rng.choice([2, 4, 5])))
            if rng.random() < 0.5:
                mz = mz.astype(F32).astype(F64)
            it = rng.integers(1, 6, r) / rng.choice([1.0, 3.0, 7.0])
            parts.append((mz, it.astype(F64)))
        if rng.random() < 0.5:   # общие ключи между частями
            m0 = parts[0][0]
            parts.append((m0 + rng.choice([0.0, 2e-5, -4e-5], len(m0)), rng.uniform(0.1, 1.0, len(m0))))
        u, w = P.merge(parts)
        ru, rw = _merge_ref(parts)
        assert _eq(u, ru) and _eq(w, rw)


# ------------------------------------------------------------------------------------------------ prep_spectrum ----
def _manual(sp, passes=2):
    mz, it = np.array(sp["mz"], F64), np.array(sp["it"], F64)
    for _ in range(passes):
        a, b = K.clean_peaks(mz, it, float(sp["prec"]), 0.001, 512, 2.0)
        mz, it = a.astype(F64), b.astype(F64)
    return K.prep_query(mz, it, 0.002, 256, 1.0, True)


def test_prep_spectrum_dtype_and_pipeline():
    sp = dict(mz=[50.0, 80.0, 120.0, 150.5, 151.2, 160.0], it=[0.2, 1.0, 0.5, 0.3, 0.0005, 9.0], prec=151.0,
              adduct="[M+H]+", mode="positive")
    qm, qp = P.prep_spectrum(sp)
    assert qm.dtype == qp.dtype == F64 and qm.ndim == qp.ndim == 1 and len(qm) == len(qp)
    em, ep = _manual(sp)
    assert _eq(qm, em) and _eq(qp, ep)
    assert _eq(qm, np.array([50.0, 80.0, 120.0, 150.5]))           # 151.2 ниже порога 0.001, 160 > prec + 2
    assert abs(qp.sum() - 1.0) < 1e-12


def test_prep_spectrum_second_pass_drops_float32_rounded_peak():
    """Второй проход clean_peaks — по float64 от float32-выхода первого: m/z 102.000004 ≤ prec + 2 = 102.000005, но
    float32(102.000004) = 102.0000076 > prec + 2 — пик выпадает, нормировка идёт по следующему максимуму."""
    prec = 100.000005
    assert float(F32(102.000004)) > prec + 2.0 >= 102.000004
    sp = dict(mz=[50.0, 80.0, 102.000004], it=[0.5, 0.2, 1.0], prec=prec)
    qm, qp = P.prep_spectrum(sp)
    one = _manual(sp, passes=1)
    assert _eq(qm, np.array([50.0, 80.0])) and len(one[0]) == 3
    assert _eq(qm, _manual(sp)[0]) and _eq(qp, _manual(sp)[1])
    # промежуточный вид после второго прохода: интенсивности снова нормированы на 1 (float32)
    a, b = K.clean_peaks(np.array(sp["mz"]), np.array(sp["it"]), prec, 0.001, 512, 2.0)
    a, b = K.clean_peaks(a.astype(F64), b.astype(F64), prec, 0.001, 512, 2.0)
    assert b.dtype == F32 and b.max() == F32(1.0) and len(a) == 2


def test_prep_spectrum_nan_none_and_errors():
    base = dict(mz=[50.0, 80.0], it=[1.0, 0.5], prec=100.0)
    qm, qp = P.prep_spectrum(dict(base, prec=float("nan")))       # prec NaN → пустой запрос
    assert qm.dtype == qp.dtype == F64 and len(qm) == len(qp) == 0
    qm, qp = P.prep_spectrum(dict(base, mz=[50.0, None, 80.0], it=[1.0, 7.0, 0.5]))   # None → NaN → пик выпадает
    assert _eq(qm, np.array([50.0, 80.0]))
    qm, qp = P.prep_spectrum(dict(base, mz=[], it=[]))
    assert len(qm) == 0 and qm.dtype == F64
    qm, qp = P.prep_spectrum(dict(base, prec="100"))              # float(prec): строка-число допустима
    assert len(qm) == 2
    for bad, exc in ((dict(base, prec=None), TypeError), (dict(base, prec="abc"), ValueError),
                     ({k: v for k, v in base.items() if k != "prec"}, KeyError),
                     ({k: v for k, v in base.items() if k != "mz"}, KeyError)):
        with pytest.raises(exc):
            P.prep_spectrum(bad)


def test_prep_spectrum_kernel_argument_types(monkeypatch):
    """§2.6 / §6 п.4: массивы float64 C-порядка, prec — python float, 0.001 / 2.0 — float, 512 — int; prep_query —
    (f64, f64, float, int, float, bool). Вход — float32 numpy и кортежи."""
    calls = []

    def rec(name, fn):
        def wrap(*args):
            calls.append((name, [(type(a), getattr(a, "dtype", None), bool(getattr(a, "flags", None) is not None
                                                                              and a.flags.c_contiguous))
                                 for a in args]))
            return fn(*args)
        return wrap

    monkeypatch.setattr(P, "clean_peaks", rec("clean_peaks", K.clean_peaks))
    monkeypatch.setattr(P, "prep_query", rec("prep_query", K.prep_query))
    sp = dict(mz=np.array([[50.0, 9.0], [80.0, 9.0]], F32)[:, 0], it=(1.0, 0.5), prec=np.float32(100.0))
    assert not sp["mz"].flags.c_contiguous
    P.prep_spectrum(sp)
    arr = (np.ndarray, np.dtype(F64), True)
    assert [c[0] for c in calls] == ["clean_peaks", "clean_peaks", "prep_query"]
    for _, args in calls[:2]:
        assert args == [arr, arr, (float, None, False), (float, None, False), (int, None, False),
                        (float, None, False)]
    assert calls[2][1] == [arr, arr, (float, None, False), (int, None, False), (float, None, False),
                           (bool, None, False)]
