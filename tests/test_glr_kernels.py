"""Числовые ядра раннера GLACIER (casmi.glr.kernels): копия ядер casmi.e1 с одним изменением — порог SIM_EPS
в entropy_sim.

numba в .venv нет намеренно: проверки под numba идут отдельным процессом с PYTHONPATH=.numba-site:src (установка —
INSTALL ниже), основной процесс pytest остаётся без numba и проверяет чистый Python (запасной путь njit).
Нет .numba-site — тесты под numba падают (не пропускаются): без них побитовое совпадение с e1 не проверено.
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from casmi.e1 import search as e1search
from casmi.e1 import spectra as e1spectra
from casmi.glr import kernels as K

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / ".numba-site"
PY = ROOT / ".venv" / "bin" / "python"
INSTALL = (f"cd {ROOT} && .venv/bin/pip install --target .numba-site --no-deps numba==0.68.0 llvmlite==0.50.0")
E1_SRC = {"clean_peaks": ROOT / "src/casmi/e1/spectra.py", "_weights": ROOT / "src/casmi/e1/search.py",
          "prep_query": ROOT / "src/casmi/e1/search.py", "entropy_sim": ROOT / "src/casmi/e1/search.py"}
GLR_SRC = ROOT / "src/casmi/glr/kernels.py"
TOL, PPM = 0.01, 20.0                     # допуск раннера GLACIER: 0.01 Да / 20 ppm


def _e1(name):
    return getattr(e1spectra if name == "clean_peaks" else e1search, name)


# --------------------------------------------------------------------------------------------- (a) AST против e1 ----
def _defs(path: Path) -> dict:
    return {n.name: n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}


def _blank_cache(fn: ast.FunctionDef) -> list:
    """Значения cache= в декораторах — единственное, что может отличаться в декораторе (кэш numba, не числа)."""
    vals = []
    for d in fn.decorator_list:
        for kw in getattr(d, "keywords", []):
            if kw.arg == "cache":
                vals.append(ast.unparse(kw.value)); kw.value = ast.Constant(None)
    return vals


class _EpsToZero(ast.NodeTransformer):
    def __init__(self):
        self.n = 0

    def visit_Compare(self, node):
        if (len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt) and isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id == "SIM_EPS"):
            self.n += 1
            node.comparators = [ast.Constant(0.0)]
        return node


def test_kernels_ast_equal_e1():
    glr = _defs(GLR_SRC)
    assert set(glr) == {"clean_peaks", "_weights", "prep_query", "entropy_sim"}  # ничего, кроме ядер
    for name, src in E1_SRC.items():
        a, b = glr[name], _defs(src)[name]
        _blank_cache(a); _blank_cache(b)
        if name == "entropy_sim":
            t = _EpsToZero(); a = t.visit(a)
            assert t.n == 1, "entropy_sim: ровно одно сравнение s < SIM_EPS"
        assert ast.dump(a) == ast.dump(b), name
    mods = {p: ast.parse(p.read_text(encoding="utf-8")) for p in (GLR_SRC, E1_SRC["entropy_sim"])}

    def consts(tree):
        return {n.targets[0].id: ast.dump(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    cg, ce = consts(mods[GLR_SRC]), consts(mods[E1_SRC["entropy_sim"]])
    assert cg["LOG4"] == ce["LOG4"]
    assert K.SIM_EPS == 1e-9 and K.LOG4 == np.log(4.0)
    # запасной путь без numba — при любом исключении импорта (как у эталона; в e1 — только ImportError), HAVE_NUMBA
    # True / False
    tr = next(n for n in mods[GLR_SRC].body if isinstance(n, ast.Try))
    assert [ast.unparse(h.type) for h in tr.handlers] == ["Exception"]
    flags = [ast.unparse(s) for s in tr.body + tr.handlers[0].body if isinstance(s, ast.Assign)]
    assert flags == ["HAVE_NUMBA = True", "HAVE_NUMBA = False"]


def test_decorator_flags():
    """clean_peaks — без fastmath, остальные ядра — fastmath=True (как в e1 и у раннера, с которым сверяем числа)."""
    glr = _defs(GLR_SRC)
    for name, fn in glr.items():
        (d,) = fn.decorator_list
        kws = {kw.arg: ast.literal_eval(kw.value) for kw in d.keywords}
        assert ast.unparse(d.func) == "njit"
        assert kws.get("fastmath", False) is (name != "clean_peaks"), name
        assert set(kws) <= {"cache", "fastmath"}, name
        # без дискового кэша numba: NUMBA_CACHE_DIR ноутбука лежит в /kaggle/working, файлы кэша попали бы в выход
        # кернела (эталон кэш не пишет)
        assert kws.get("cache") is False, name


# ------------------------------------------------------------------------------------------ (c) векторы вручную ----
def _h(x):
    return -x * math.log(x)


def _sim(SAB, SA, SB):
    return 1.0 - (2.0 * SAB - SA - SB) / math.log(4.0)


def _f32(*v):
    return np.array(v, np.float32)


def _f64(*v):
    return np.array(v, np.float64)


def _hand(k) -> int:
    """Векторы с ожиданиями, выведенными вручную; k — модуль ядер (под numba или чистым Python). → число проверок."""
    n = 0

    def close(a, b, tol=1e-12):
        nonlocal n
        n += 1
        assert abs(a - b) <= tol, (a, b)

    es = k.entropy_sim
    e = np.empty(0, np.float64)
    # один и тот же единственный пик → 1; не пересекаются → 0 (SAB = ln 2, 2 ln 2 / ln 4 = 1)
    close(es(_f64(100.0), _f64(1.0), _f64(100.0), _f64(1.0), TOL, PPM), 1.0)
    close(es(_f64(100.0), _f64(1.0), _f64(200.0), _f64(1.0), TOL, PPM), 0.0)
    assert es(_f64(100.0), _f64(1.0), _f64(200.0), _f64(1.0), TOL, PPM) == 0.0  # ниже SIM_EPS — ровно 0
    # ровно 0.5: SA = SB = ln 2, SAB = h(0.5) + 2 h(0.25) = 1.5 ln 2 → s = 1 − ln 2 / ln 4
    close(es(_f64(100.0, 200.0), _f64(0.5, 0.5), _f64(100.0, 300.0), _f64(0.5, 0.5), TOL, PPM), 0.5)
    # жадные два указателя: q0 (вес 0.2) берёт c0, хотя q1 (0.8) к c0 ближе; каждый пик — в одной паре
    q, qp, c, cp = _f64(100.000, 100.008), _f64(0.2, 0.8), _f64(100.005), _f64(1.0)
    greedy = _sim(_h(0.6) + _h(0.4), _h(0.2) + _h(0.8), 0.0)
    other = _sim(_h(0.9) + _h(0.1), _h(0.2) + _h(0.8), 0.0)
    assert abs(greedy - other) > 0.1
    close(es(q, qp, c, cp, TOL, PPM), greedy)
    # граница допуска включительно: |d| == t → пара (0.5 Да и m/z точны в двоичной записи; ppm 0 → t = tol)
    for cm in (100.5, 99.5):
        close(es(_f64(100.0), _f64(1.0), _f64(cm), _f64(1.0), 0.5, 0.0), 1.0)
    for cm in (100.5000001, 99.4999999):
        close(es(_f64(100.0), _f64(1.0), _f64(cm), _f64(1.0), 0.5, 0.0), 0.0)
    # допуск = max(tol, ppm · m/z запроса): по m/z кандидата не считается — несимметрично
    close(es(_f64(100.0), _f64(1.0), _f64(101.005), _f64(1.0), 0.0, 1e4), 0.0)    # t = 1.0 < 1.005
    close(es(_f64(101.005), _f64(1.0), _f64(100.0), _f64(1.0), 0.0, 1e4), 1.0)    # t = 1.01005 ≥ 1.005
    close(es(_f64(100.0), _f64(1.0), _f64(101.5), _f64(1.0), 2.0, 1e4), 1.0)      # t = max(2, 1) = 2
    # пустой запрос или кандидат → 0
    for args in ((e, e, _f64(100.0), _f64(1.0)), (_f64(100.0), _f64(1.0), e, e), (e, e, e, e)):
        close(es(*args, TOL, PPM), 0.0)

    cp_ = k.clean_peaks
    # максимум — по пикам m/z <= prec + 2 (103 > 102 не участвует, 102.0 — включительно); порог floor·max включительно
    om, oi = cp_(_f64(50, 60, 100, 101.9, 102.0, 103), _f64(10, 5, 20, 4, 8, 1000), 100.0, 0.25, 512, 2.0)
    assert om.dtype == np.float32 and oi.dtype == np.float32
    assert np.array_equal(om, _f32(50, 60, 100, 102)) and np.array_equal(oi, _f32(0.5, 0.25, 1.0, 0.4)); n += 1
    # пик m/z <= 0 в максимум входит, но в выход не попадает (max 100 от m/z 0 → 50 / 100)
    om, oi = cp_(_f64(0.0, 50, 60), _f64(100, 50, 10), 100.0, 0.2, 512, 2.0)
    assert np.array_equal(om, _f32(50)) and np.array_equal(oi, _f32(0.5)); n += 1
    # top-k оставляет самые интенсивные, выход по m/z
    om, oi = cp_(_f64(10, 20, 30, 40, 50), _f64(5, 1, 4, 2, 3), 100.0, 0.001, 3, 2.0)
    assert np.array_equal(om, _f32(10, 30, 50)) and np.array_equal(oi, _f32(1.0, 0.8, 0.6)); n += 1
    # вход не отсортирован → выход по m/z, интенсивность / max (float32 от float64-деления)
    om, oi = cp_(_f64(300, 100, 200), _f64(1, 2, 3), 400.0, 0.001, 512, 2.0)
    assert np.array_equal(om, _f32(100, 200, 300)) and np.array_equal(oi, np.array([2 / 3, 1.0, 1 / 3], np.float32))
    n += 1
    for mz, it in ((e, e), (_f64(100.0), _f64(0.0)), (_f64(150.0), _f64(1.0))):   # пусто / max 0 / всё выше prec+2
        om, oi = cp_(mz, it, 100.0, 0.001, 512, 2.0)
        assert len(om) == len(oi) == 0 and om.dtype == oi.dtype == np.float32; n += 1

    pq = k.prep_query
    # float32 на входе → float64 на выходе; степень 1, без энтропийного веса → it / sum
    om, p = pq(_f32(100, 200), _f32(1, 3), 0.002, 256, 1.0, False)
    assert om.dtype == np.float64 and p.dtype == np.float64
    assert np.array_equal(om, _f64(100, 200)); close(p[0], 0.25); close(p[1], 0.75)
    # top-k по интенсивности возвращает порядок m/z (k2.sort())
    om, p = pq(_f64(100, 200, 300, 400), _f64(4, 1, 3, 2), 0.002, 2, 1.0, False)
    assert np.array_equal(om, _f64(100, 300)); close(p[0], 4 / 7); close(p[1], 3 / 7)
    # порог floor · max включительно (2 ≥ 0.5 · 4), без precursor-отсечки
    om, p = pq(_f64(100, 200, 300, 9999), _f64(4, 1.999, 2, 4), 0.5, 256, 1.0, False)
    assert np.array_equal(om, _f64(100, 300, 9999)); close(p[0], 0.4); close(p[1], 0.2); close(p[2], 0.4)
    # энтропийный вес (Li 2021): S < 3 → p^(0.25 + 0.25 S), нормировка
    S = _h(0.25) + _h(0.75); w = 0.25 + 0.25 * S
    exp = np.array([0.25 ** w, 0.75 ** w]); exp /= exp.sum()
    om, p = pq(_f64(100, 200), _f64(1, 3), 0.002, 256, 1.0, True)
    close(p[0], exp[0]); close(p[1], exp[1])
    # степень 0.5: sqrt, затем нормировка
    om, p = pq(_f64(100, 200), _f64(1, 9), 0.002, 256, 0.5, False)
    close(p[0], 0.25); close(p[1], 0.75)
    for mz, it in ((e, e), (_f64(100.0, 200.0), _f64(0.0, 0.0))):
        om, p = pq(mz, it, 0.002, 256, 1.0, True)
        assert len(om) == len(p) == 0 and om.dtype == p.dtype == np.float64; n += 1
    return n


def test_hand_vectors_pure_python():
    """(d) запасной путь: в основном процессе numba нет, njit — тождественный декоратор."""
    assert not K.HAVE_NUMBA, "numba не должна стоять в .venv: проверки под numba — отдельным процессом"
    assert not hasattr(K.entropy_sim, "py_func")
    assert _hand(K) > 30


# --------------------------------------------------------------------------- (b) под numba: побитово против e1 ----
def _spec(rng, ties: bool):
    n = int(rng.integers(0, 601))
    if ties:  # целые интенсивности, много равных; m/z на сетке — есть совпадающие
        grid = float(rng.choice([1.0, 0.5, 0.01]))
        mz = np.round(rng.uniform(-2.0, 700.0, n) / grid) * grid
        it = rng.integers(0, int(rng.choice([2, 4, 8])), n).astype(np.float64) * float(rng.choice([1, 10, 999]))
        if n and rng.random() < 0.3:
            mz[rng.integers(0, n, max(1, n // 4))] = mz[0]
    else:
        mz = rng.uniform(-2.0, 700.0, n)
        it = rng.exponential(1.0, n) * rng.uniform(1.0, 1e4)
        it[rng.random(n) < 0.05] = 0.0
        if n and rng.random() < 0.05:
            it[rng.integers(0, n, 3)] = np.nan
    dt = np.float32 if rng.random() < 0.5 else np.float64
    return mz.astype(dt), it.astype(dt)


def _near(rng, mz, it, ties):
    """Кандидат: часть пиков запроса со сдвигом в пределах / за пределами допуска плюс свои пики."""
    keep = rng.random(len(mz)) < rng.uniform(0.1, 0.9)
    shift = rng.choice([0.0, 0.005, 0.01, 0.0123], keep.sum()) * rng.choice([-1.0, 1.0], keep.sum())
    m2, i2 = _spec(rng, ties)
    mz = np.concatenate([mz[keep].astype(np.float64) + (0.0 if ties else shift), m2.astype(np.float64)])
    it = np.concatenate([it[keep].astype(np.float64) * rng.uniform(0.2, 5.0), i2.astype(np.float64)])
    dt = np.float32 if rng.random() < 0.5 else np.float64
    return mz.astype(dt), it.astype(dt)


def _cases(n: int, seed: int, ties: bool):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        q = _spec(rng, ties)
        c = _near(rng, *q, ties)
        prec = float(rng.uniform(80.0, 720.0))
        if i % 2 == 0:  # параметры раннера: кэш библиотеки → clean_peaks ещё раз → prep_query → entropy_sim
            cp = [(0.001, 512, 2.0), (0.001, 512, 2.0)]; pq = (0.002, 256, 1.0, True); tol = (TOL, PPM)
        else:
            cp = [(float(rng.choice([0.0, 0.001, 0.05])), int(rng.integers(1, 700)),
                   float(rng.choice([2.0, 0.0, -1.0])))]
            pq = (float(rng.choice([0.0, 0.002, 0.1])), int(rng.integers(1, 400)), float(rng.choice([1.0, 0.5, 2.0])),
                  bool(rng.random() < 0.5))
            tol = (float(rng.choice([0.0, 0.01, 0.05])), float(rng.choice([0.0, 20.0, 100.0])))
        out.append((q, c, prec, cp, pq, tol))
    return out


def _same(a, b) -> bool:
    """Побитовое равенство (NaN == NaN, −0 ≠ +0): массивы — dtype, форма, байты; числа — байты float64."""
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=True) and a.tobytes() == b.tobytes())
    return np.float64(a).tobytes() == np.float64(b).tobytes() and (a == b or (math.isnan(a) and math.isnan(b)))


def _compare(cases) -> dict:
    r = {"n": 0, "bad": {"clean_peaks": 0, "prep_query": 0, "entropy_sim": 0}, "eps": 0, "nonzero_sim": 0,
         "trunc": 0, "trunc_pq": 0, "examples": []}
    for q, c, prec, cps, pq, tol in cases:
        r["n"] += 1
        preps = []
        for mz, it in (q, c):
            for args in cps:
                a, b = e1spectra.clean_peaks(mz, it, prec, *args), K.clean_peaks(mz, it, prec, *args)
                if not _same(a, b):
                    r["bad"]["clean_peaks"] += 1; r["examples"].append(("clean_peaks", len(mz)))
                if len(mz) and len(a[0]) == args[1]:
                    r["trunc"] += 1
                mz, it = a
            a, b = e1search.prep_query(mz, it, *pq), K.prep_query(mz, it, *pq)
            r["trunc_pq"] += len(a[0]) == pq[1]
            if not _same(a, b):
                r["bad"]["prep_query"] += 1; r["examples"].append(("prep_query", len(mz)))
            preps.append(a)
        s1 = e1search.entropy_sim(*preps[0], *preps[1], *tol)
        s2 = K.entropy_sim(*preps[0], *preps[1], *tol)
        if 0.0 <= s1 < K.SIM_EPS:
            r["eps"] += 1
            ok = s2 == 0.0 and np.float64(s2).tobytes() == np.float64(0.0).tobytes()
        else:
            ok = _same(s1, s2)
        r["nonzero_sim"] += s1 > K.SIM_EPS
        if not ok:
            r["bad"]["entropy_sim"] += 1; r["examples"].append(("entropy_sim", repr(s1), repr(s2)))
    r["examples"] = r["examples"][:10]
    return r


def _eps_cases() -> dict:
    """s ≈ ε у e1 (общий пик с весом ε в обоих спектрах) — вокруг порога SIM_EPS; плюс непересекающиеся (s ≈ ±1e-16)."""
    r = {"below": 0, "above": 0, "bad": []}
    pairs = []
    for eps in np.geomspace(1e-13, 1e-7, 61):
        pairs.append((_f64(100.0, 200.0), _f64(1.0 - eps, eps), _f64(200.0, 300.0), _f64(eps, 1.0 - eps)))
    rng = np.random.default_rng(7)
    for _ in range(40):
        a, b = rng.dirichlet(np.ones(int(rng.integers(1, 30)))), rng.dirichlet(np.ones(int(rng.integers(1, 30))))
        pairs.append((np.sort(rng.uniform(50, 300, len(a))), a, np.sort(rng.uniform(400, 700, len(b))), b))
    for args in pairs:
        s1, s2 = e1search.entropy_sim(*args, TOL, PPM), K.entropy_sim(*args, TOL, PPM)
        if 0.0 <= s1 < K.SIM_EPS:
            r["below"] += s1 > 0.0
            ok = np.float64(s2).tobytes() == np.float64(0.0).tobytes()
        else:
            r["above"] += s1 > K.SIM_EPS
            ok = _same(s1, s2)
        if not ok:
            r["bad"].append((repr(s1), repr(s2)))
    return r


def _numba_main() -> dict:
    """Тело проверки в процессе с numba (PYTHONPATH=.numba-site:src)."""
    import traceback

    import llvmlite
    import numba
    res = {"have_numba": K.HAVE_NUMBA, "numba": numba.__version__, "llvmlite": llvmlite.__version__,
           "jit": {f: hasattr(getattr(K, f), "py_func") and hasattr(_e1(f), "py_func")
                   for f in ("clean_peaks", "_weights", "prep_query", "entropy_sim")}}
    res["random"] = _compare(_cases(300, 0, ties=False))
    res["ties"] = _compare(_cases(300, 1, ties=True))
    res["eps"] = _eps_cases()
    try:
        res["hand"] = _hand(K)
    except Exception:
        res["hand"] = traceback.format_exc()
    # файлы кэша numba в NUMBA_CACHE_DIR: у ядер e1 (cache=True) они есть, у ядер раннера (cache=False) — нет
    names = [f for _, _, fs in os.walk(os.environ["NUMBA_CACHE_DIR"]) for f in fs]
    res["cache_files"] = {"glr": sorted(f for f in names if f.startswith("kernels.")),
                          "e1": sorted(f for f in names if f.startswith(("search.", "spectra.")))}
    return res


_SUB = ("import json, sys; sys.path.append(sys.argv[1]); import test_glr_kernels as T; "
        "print('@@' + json.dumps(T._numba_main()))")
_RES: dict = {}


def _numba() -> dict:
    if not (SITE / "numba").is_dir() or not (SITE / "llvmlite").is_dir():
        pytest.fail(f"нет numba для тестов в {SITE}; установка: {INSTALL}")
    if "r" not in _RES:
        env = {k: v for k, v in os.environ.items() if not k.startswith("NUMBA_")}
        with tempfile.TemporaryDirectory() as tmp:
            env.update(PYTHONPATH=f"{SITE}{os.pathsep}{ROOT / 'src'}", NUMBA_CACHE_DIR=tmp)
            py = str(PY if PY.exists() else sys.executable)
            p = subprocess.run([py, "-c", _SUB, str(Path(__file__).parent)], cwd=tmp, env=env,
                               capture_output=True, text=True, timeout=900)
        line = [s for s in p.stdout.splitlines() if s.startswith("@@")]
        _RES["r"] = json.loads(line[-1][2:]) if p.returncode == 0 and line else {"error": p.stderr[-4000:]}
    if "error" in _RES["r"]:
        pytest.fail("процесс с numba упал:\n" + _RES["r"]["error"])
    return _RES["r"]


def test_numba_active():
    r = _numba()
    assert r["have_numba"] is True
    assert all(r["jit"].values()), r["jit"]


@pytest.mark.parametrize("kind", ["random", "ties"])
def test_numba_bitwise_vs_e1(kind):
    r = _numba()[kind]
    assert r["n"] == 300
    assert r["bad"] == {"clean_peaks": 0, "prep_query": 0, "entropy_sim": 0}, r["examples"]
    assert r["trunc"] > 50 and r["trunc_pq"] > 50 and r["nonzero_sim"] > 50, r   # top-k и совпадения пиков задеты


def test_numba_sim_eps_threshold():
    r = _numba()["eps"]
    assert not r["bad"], r["bad"]
    assert r["below"] >= 10 and r["above"] >= 10, r           # e1 даёт s в (0, 1e-9) → glr 0.0; выше порога — как e1


def test_numba_hand_vectors():
    h = _numba()["hand"]
    assert isinstance(h, int) and h > 30, h


def test_numba_no_disk_cache():
    """Ядра раннера под numba ничего не пишут в NUMBA_CACHE_DIR (в c16 он в /kaggle/working); ядра e1 с cache=True в
    том же процессе пишут — каталог кэша действительно использовался."""
    c = _numba()["cache_files"]
    assert c["glr"] == [] and c["e1"], c
