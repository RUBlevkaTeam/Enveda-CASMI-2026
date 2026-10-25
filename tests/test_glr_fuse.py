"""Модуль, совместимый с gl_fuse (casmi.glr.fuse) — docs/glr-spec.md §1.9, §4, §5.1, §6 п.13.

rerank_multi: векторы V1–V6, сетка равенств, ворота покрытия, z-нормировка встроенным sum (компенсированным в
CPython ≥ 3.12) и равенство нашей ячейке GL_COVERED_CELL (_gc_z / _rerank_covered из scripts/prepare_kaggle_e006.py)
при полном покрытии. run_gl: поддельный раннер gl_runner.py во временном каталоге (командная строка, удаление старых
выходов, тайм-аут, невалидный JSON, «никогда не бросает»), побайтный round-trip gl_in.json c16. loads_audit: журнал
загрузок.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import locale
import math
import os
import statistics
import subprocess
import sys
import time
import types
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from casmi.glr import fuse as FU

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/casmi/glr/fuse.py"
PREP = ROOT / "scripts/prepare_kaggle_e006.py"
C16_IN = Path("/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/c16_out/"
              "gl_work/gl_in.json")
rr = FU.rerank_multi


# ---------------------------------------------------------------------------------------------------- модуль ----
def test_stdlib_only_single_file():
    """§1.9: только stdlib, абсолютные импорты, без casmi.* и относительных импортов; экспорт и _z на уровне модуля."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        assert not isinstance(n, ast.ImportFrom), ast.unparse(n)
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
    assert mods <= {"os", "sys", "json", "math", "time", "subprocess"}, mods
    assert not any(isinstance(n, ast.Name) and n.id == "__file__" for n in ast.walk(tree))
    assert FU.__all__ == ["run_gl", "rerank_multi", "loads_audit"]
    assert callable(FU._z)


def _v1(m):
    return m.rerank_multi(["a", "b", "c", "d"], None, [3.0, 2.0, 1.0, 0.5], ["F", "F", "F", "G"],
                          [{"a": 0.1, "b": 0.9, "c": 0.5}], [1.0])


def test_loads_by_path_and_by_exec(tmp_path):
    """Ноутбук грузит модуль по пути, псевдо-дамп исполняет исходный текст в пустом модуле (§1.9)."""
    spec = importlib.util.spec_from_file_location("gl_fuse_glr_test", SRC)
    m1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m1)
    m2 = types.ModuleType("gl_fuse_exec")
    exec(compile(SRC.read_text(encoding="utf-8"), "<gl_fuse>", "exec"), m2.__dict__)
    for m in (m1, m2):
        assert _v1(m) == [1, 0, 2, 3]
        assert m._z([0.2, 0.1]) == [0.7071067811865472, -0.7071067811865477]
        assert m.loads_audit(str(tmp_path)) == []
        assert set(m.__all__) == {"run_gl", "rerank_multi", "loads_audit"}


# ---------------------------------------------------------------------------------------------------- _z ----
def test_z_spec_vectors():
    z = FU._z
    assert z([np.float32(1.0), 2.0, 3.0]) == [0.0, -0.7071067811865475, 0.7071067811865475]   # float32 не годен
    assert z([np.float64(1.0), 2.0, 3.0]) == [-1.0, 0.0, 1.0]
    assert z([True, 2, 3.0]) == [-1.0, 0.0, 1.0]
    assert z([0.2, 0.1]) == [0.7071067811865472, -0.7071067811865477]                     # асимметрия младших битов
    assert z([]) == [] and z([1.0]) == [0.0] and z([None, 1.0]) == [0.0, 0.0]
    assert z([5.0, 5.0, None]) == [0.0, 0.0, 0.0]                                          # sd = 0
    assert z([np.int64(1), 2.0, 3.0]) == [0.0, -0.7071067811865475, 0.7071067811865475]    # numpy-int не годен
    assert z(["1.0", 2.0, 3.0, Decimal(1), float("nan"), float("inf")]) == [0.0, -0.7071067811865475,
                                                                           0.7071067811865475, 0.0, 0.0, 0.0]
    assert all(type(v) is float for v in z([1, 2, 3]))


def test_z_builtin_sum_is_compensated():
    """§4.2 R7: Σ — встроенный sum (в CPython ≥ 3.12 компенсированный), не ручной цикл: μ([1e16, 1, −1e16, 3]) = 1, а
    у цикла 0.75; [0.1]·10 — sum = 1.0, sd = 0 → все нули, а у цикла sd > 0. Сверка с statistics (точная арифметика)."""
    assert sys.version_info >= (3, 12)
    xs = [1e16, 1.0, -1e16, 3.0]
    z = FU._z(xs)
    assert z[1] == 0.0                                       # x = μ ровно
    mu, sd = statistics.mean(xs), statistics.stdev(xs)
    assert mu == 1.0
    for a, x in zip(z, xs):
        assert math.isclose(a, (x - mu) / sd, rel_tol=1e-15, abs_tol=1e-30)
    loop = 0.0
    for x in xs:
        loop += x
    assert loop / 4 == 0.75                                   # ручной цикл теряет 1 и дал бы z[1] ≠ 0
    assert FU._z([0.1] * 10) == [0.0] * 10
    assert statistics.stdev([0.1] * 10) == 0.0
    loop = 0.0
    for x in [0.1] * 10:
        loop += x
    m = loop / 10
    assert m != 0.1 and sum((x - m) ** 2 for x in [0.1] * 10) > 0   # цикл: sd > 0 и z ≈ 0.95 у всех
    # компенсированная сумма не зависит от того, где стоят большие слагаемые
    assert FU._z([3.0, 1e16, 1.0, -1e16])[2] == 0.0


def test_z_overflow_int_raises_like_gc():
    """math.isfinite(10**400) — OverflowError (как у _gc_z): исключения rerank_multi ловят вызывающие ячейки."""
    with pytest.raises(OverflowError):
        FU._z([10 ** 400, 1.0])


# ------------------------------------------------------------------------------------------- rerank_multi: V ----
def test_v1():
    assert _v1(FU) == [1, 0, 2, 3]


def test_v2_tie_grid():
    args = (["a", "b"], None, [0.2, 0.1], ["F", "F"], [{"a": 0.1, "b": 0.2}, {"a": 0.2, "b": 0.7}], [0.5, 0.5])
    z = FU._z
    fused = [a + (0.5 * b) + (0.5 * c) for a, b, c in zip(z([0.2, 0.1]), z([0.1, 0.2]), z([0.2, 0.7]))]
    assert fused == [-3.3306690738754696e-16, -2.7755575615628914e-16]
    assert rr(*args) == [0, 1]                               # сетка: оба 0 → порядок по позиции
    assert rr(*args, tie_eps=1e-9) == [0, 1]
    assert rr(*args, tie_eps=0) == [1, 0]                    # без сетки «b» впереди
    assert rr(*args, tie_eps=-1.0) == [1, 0]


def test_v2_single_active_scorer_no_grid():
    """Один активный скорер ([{}, gl] в c16) — сетки нет даже при tie_eps > 0: равенство решают младшие биты."""
    sc = [0.5, 0.5 + 1e-15, 0.1]
    gl = {"a": 1.0, "b": 1.0, "c": 1.0}                      # z(gl) = 0 → fused = z(scores)
    o = rr(["a", "b", "c"], None, sc, ["F"] * 3, [{}, gl], [0.3, 1.0], tie_eps=1e-9)
    assert o == [1, 0, 2]
    # тот же случай с двумя активными: оба почти равных попадают в одну клетку сетки → порядок по позиции
    o2 = rr(["a", "b", "c"], None, sc, ["F"] * 3, [gl, gl], [1.0, 1.0], tie_eps=1e-9)
    assert o2 == [0, 1, 2]


def test_v3_gate():
    s, sc, fo = ["a", "b", "c"], [3.0, 2.0, 1.0], ["F"] * 3
    assert rr(s, None, sc, fo, [{"c": 9.0}], [1.0]) == [0, 1, 2]                             # c = 1
    assert rr(s, None, sc, fo, [{"b": 1.0, "c": 9.0}], [1.0], min_covered=3) == [0, 1, 2]    # 2 < max(2, 3)
    assert rr(s, None, sc, fo, [{"b": 1.0, "c": 9.0}], [1.0]) == [0, 2, 1]                   # 2 ≥ max(2, 2)
    assert rr(s, None, sc, fo, [{"b": 1.0, "c": 9.0}], [1.0], min_covered=0) == [0, 2, 1]    # ворота не ниже 2
    two = [{"a": 1.0, "b": 2.0, "c": 3.0}, {"b": 0.0, "c": 10.0}]
    assert rr(s, None, sc, fo, two, [0.5, 0.5], min_covered=3) == [0, 2, 1]
    z = FU._z
    fused = [a + (0.5 * b) + (0.5 * c) for a, b, c in zip(z(sc), z([1.0, 2.0, 3.0]), z([None, 0.0, 10.0]))]
    assert [round(f / 1e-9) for f in fused] == [500000000, -353553391, -146446609]
    # ворота открывает только второй скорер — первый (c = 1) не вносит вклад
    assert rr(s, None, sc, fo, [{"c": 100.0}, {"b": 0.0, "c": 10.0}], [5.0, 1.0]) == [0, 2, 1]
    assert rr(s, None, sc, fo, [{"c": 100.0}, {"b": 0.0, "c": 10.0}], [5.0, 0.1]) == [0, 1, 2]


def test_v4_keys_fallback_and_inactive_lam():
    o = rr(["s0", "s1", "s2"], ["k0", "k1", "k2"], [1.0, 0.9, 0.8], ["F"] * 3,
           [{}, {"s0": None, "k0": 0.0, "k1": 5.0, "s2": 1.0}], [None, 1.0])
    assert o == [1, 0, 2]
    z = FU._z
    fused = [a + b for a, b in zip(z([1.0, 0.9, 0.8]), z([0.0, 5.0, 1.0]))]
    assert [round(f, 4) for f in fused] == [0.2441, 1.1339, -1.378]
    # без keys None по SMILES не проваливается никуда: s0 → None, s1 → None, c = 1 → ворота закрыты
    assert rr(["s0", "s1", "s2"], None, [1.0, 0.9, 0.8], ["F"] * 3,
              [{}, {"s0": None, "k0": 0.0, "k1": 5.0, "s2": 1.0}], [None, 1.0]) == [0, 1, 2]
    for bad in ([], None, {}, 0, ""):    # у неактивных λ не читается вовсе
        assert rr(["a"], None, [1.0], ["F"], [bad], ["not a number"]) == [0]


def test_v5_top_n_window():
    o = rr(list("abcde"), None, [5.0, 4.0, 3.0, 2.0, 1.0], ["F", "G", "F", "G", "F"],
           [{"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0, "e": 100.0}], [2.0], top_n=4)
    assert o == [2, 3, 0, 1, 4]
    assert rr(list("abcde"), None, [5.0, 4.0, 3.0, 2.0, 1.0], ["F", "G", "F", "G", "F"],
              [{"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0, "e": 100.0}], [2.0], top_n=4.9) == [2, 3, 0, 1, 4]


def test_v6_lengths_empty_sequence_scorer():
    with pytest.raises(ValueError):
        rr([], None, [], [], [{}], [])                       # R0 — до проверки n == 0
    assert rr([], None, [], [], [{}], [1.0]) == []
    assert rr(["s0", "s1", "s2"], None, [1.0, 0.9, 0.8], ["F"] * 3, [[0.0, float("nan"), 1.0]], [3.0]) == [2, 1, 0]
    # последовательность короче списка: недостающие — None
    assert rr(["s0", "s1", "s2"], None, [1.0, 0.9, 0.8], ["F"] * 3, [[0.0, 1.0]], [3.0]) == [1, 2, 0]


# ------------------------------------------------------------------------------------- rerank_multi: правила ----
def test_no_active_or_identity():
    s, sc, fo = ["a", "b", "c"], [1.0, 2.0, 3.0], ["F"] * 3
    assert rr(s, None, sc, fo, [], []) == [0, 1, 2]
    assert rr(s, None, sc, fo, [{}, None, []], [1, 2, 3]) == [0, 1, 2]
    assert rr(s, None, sc, fo, [{"a": 1.0}], [1.0]) == [0, 1, 2]          # ворота закрыты, хотя scores не по убыванию


def test_clean_values_r4():
    """R4: '1.5' → 1.5; bool → float; float32 → float (у скорера, в отличие от _z); NaN / inf / объекты → None."""
    s, sc, fo = ["a", "b", "c"], [0.0, 0.0, 0.0], ["F"] * 3
    assert rr(s, None, sc, fo, [{"a": "0.1", "b": "1.5", "c": "x"}], [1.0]) == [1, 2, 0]   # c → None → z = 0
    assert rr(s, None, sc, fo, [{"a": np.float32(0.1), "b": np.float32(1.5), "c": float("inf")}], [1.0]) == [1, 2, 0]
    assert rr(s, None, sc, fo, [{"a": False, "b": True, "c": object()}], [1.0]) == [1, 2, 0]
    assert rr(s, None, sc, fo, [{"a": np.int64(1), "b": [1], "c": 2}], [1.0]) == [2, 1, 0]
    with pytest.raises(OverflowError):
        rr(s, None, sc, fo, [{"a": 10 ** 400, "b": 1.0, "c": 2.0}], [1.0])


def test_raw_scores_not_cleaned():
    """R8: z по СЫРЫМ оценкам ранкера — float32 / строки там не годны и дают 0."""
    s, fo = ["a", "b", "c"], ["F"] * 3
    gl = {"a": 0.0, "b": 0.0, "c": 0.0}                       # sd = 0 → вклад 0, порядок решают scores
    assert rr(s, None, [1.0, 3.0, 2.0], fo, [gl], [1.0]) == [1, 2, 0]
    assert rr(s, None, [np.float32(9.0), 3.0, 2.0], fo, [gl], [1.0]) == [1, 0, 2]   # 9 не годно → 0 — середина
    assert rr(s, None, ["9.0", 3.0, 2.0], fo, [gl], [1.0]) == [1, 0, 2]


def test_slot_preserving_groups_and_none_formula():
    """Группы — по равенству формул (None — тоже формула), позиции внутри группы по возрастанию, слоты сохраняются."""
    smis = list("abcdefg")
    forms = [None, "X", None, "Y", None, "X", "Z"]
    sc = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    gl = {"a": 0.0, "c": 5.0, "e": 9.0, "b": 0.0, "f": 9.0, "d": 1.0, "g": 1.0}
    o = rr(smis, None, sc, forms, [gl], [10.0])
    assert o == [4, 5, 2, 3, 0, 1, 6]
    assert sorted(o) == list(range(7))


def test_lambda_accumulation_left_to_right():
    """R8: fused_j = ((z_r + λ₁z₁) + λ₂z₂) — значения и порядок проверяются на сетке (n_act = 2)."""
    rng = np.random.default_rng(5)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        smis = [f"s{i}" for i in range(n)]
        sc = [float(x) for x in rng.normal(size=n)]
        d1 = {s: float(v) for s, v in zip(smis, rng.normal(size=n))}
        d2 = {s: float(v) for s, v in zip(smis, rng.normal(size=n))}
        l1, l2 = float(rng.uniform(0, 3)), float(rng.uniform(0, 3))
        z = FU._z
        fused = [(a + (l1 * b)) + (l2 * c) for a, b, c in zip(z(sc), z(list(d1.values())), z(list(d2.values())))]
        g = [round(f / 1e-9) for f in fused]
        exp = sorted(range(n), key=lambda j: (-g[j], j))
        assert rr(smis, None, sc, ["F"] * n, [d1, d2], [l1, l2]) == exp


# --------------------------------------------------------------------------- равенство ячейке GL_COVERED_CELL ----
def _gl_covered_cell() -> dict:
    tree = ast.parse(PREP.read_text(encoding="utf-8"))
    code = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GL_COVERED_CELL"
                                                for t in node.targets):
            code = ast.literal_eval(node.value)
    assert code and "_gc_z" in code and "_rerank_covered" in code
    ns: dict = {}
    exec(compile(code, "GL_COVERED_CELL", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def cell():
    return _gl_covered_cell()


def _mixed(rng, n):
    pool = [None, float("nan"), float("inf"), -float("inf"), True, False, 0, 3, -2, "1.5", Decimal("2"),
            np.float32(0.5), np.float64(0.25), np.int64(4), 1e16, -1e16, 0.1, 0.2, 0.3]
    out = []
    for _ in range(n):
        out.append(pool[int(rng.integers(0, len(pool)))] if rng.random() < 0.4 else float(np.round(rng.normal(), 2)))
    return out


def test_z_equals_gc_z(cell):
    rng = np.random.default_rng(11)
    for _ in range(3000):
        v = _mixed(rng, int(rng.integers(0, 12)))
        a, b = FU._z(v), cell["_gc_z"](v)
        assert [repr(x) for x in a] == [repr(x) for x in b], v
    assert FU._z([0.1] * 10) == cell["_gc_z"]([0.1] * 10)
    assert FU._z([1e16, 1.0, -1e16, 3.0]) == cell["_gc_z"]([1e16, 1.0, -1e16, 3.0])


@pytest.mark.parametrize("seed", range(4))
def test_rerank_equals_rerank_covered_full_coverage(cell, seed):
    """При полном покрытии rerank_multi(..., [{}, sim], [ICE_LAM, lam]) ≡ _rerank_covered(..., sim, lam) (§4.2, ячейка
    GL_COVERED_CELL): та же z-арифметика, ключ (−fused, позиция), без сетки при одном активном скорере."""
    rng = np.random.default_rng(seed)
    n_moved = 0
    for _ in range(400):
        n = int(rng.integers(0, 30))
        smis = [f"C{i}" for i in range(n)]
        keys = [f"K{i}" for i in range(n)] if rng.random() < 0.5 else None
        forms = [["F", "G", "H", None][int(rng.integers(0, 4 if rng.random() < 0.7 else 1))] for _ in range(n)]
        sc = [float(np.round(rng.normal(), int(rng.choice([1, 3, 12])))) for _ in range(n)]
        if n and rng.random() < 0.3:
            sc[int(rng.integers(0, n))] = None
        vals = [float(np.round(rng.uniform(0, 1), int(rng.choice([1, 2, 12])))) for _ in range(n)]
        if rng.random() < 0.3:
            vals = [str(v) if rng.random() < 0.3 else v for v in vals]
        if rng.random() < 0.3:
            sim = list(vals)
        else:
            sim = {}
            for i, v in enumerate(vals):
                if keys is not None and rng.random() < 0.3:
                    sim[keys[i]] = v
                    if rng.random() < 0.5:
                        sim[smis[i]] = None                    # None по SMILES → поиск по ключу
                else:
                    sim[smis[i]] = v
        lam = float(rng.choice([0.0, 0.5, 1.0, 2.5, float(rng.uniform(0, 3))]))
        top = int(rng.integers(1, n + 3)) if n else 1
        exp = cell["_rerank_covered"](smis, keys, sc, forms, sim, lam, top_n=top)
        assert rr(smis, keys, sc, forms, [{}, sim], [0.7, lam], top_n=top) == exp
        assert rr(smis, keys, sc, forms, [sim], [lam], top_n=top) == exp
        exp_all = cell["_rerank_covered"](smis, keys, sc, forms, sim, lam)
        assert rr(smis, keys, sc, forms, [{}, sim], [0.7, lam], top_n=max(n, 1)) == exp_all
        n_moved += exp_all != list(range(n))
    assert n_moved > 50


# ------------------------------------------------------------------------------------------------------ run_gl ----
FAKE_RUNNER = r'''
import json, os, sys, time
pkg, fin, fout = sys.argv[1:4]
wd = os.path.dirname(fin)
mode = open(os.path.join(pkg, "mode.txt")).read().strip()
with open(os.path.join(wd, "seen.json"), "w") as f:
    json.dump(dict(argv=sys.argv[1:], pid=os.getpid(), stale_out=os.path.exists(fout),
                   stale_meta=os.path.exists(fout + ".meta.json"), items=json.load(open(fin))), f)
items = json.load(open(fin))
out = {str(it.get("mid")): {c: (None if i % 2 else 0.25 * (i + 1)) for i, c in enumerate(it.get("cands") or [])}
       for it in items}
meta = dict(model="glacier", status="ok", n_mols=len(out), n_mols_scored=len(out), n_mols_covered=len(out),
            n_cands=9, n_scored=4, errors=[], rdkit="2025.03.6", seconds=1.5, pred_per_s=86.0, device="cpu")
def w(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, allow_nan=False)
print("fake runner start", mode, flush=True)
if mode == "ok":
    w(fout, out); w(fout + ".meta.json", meta)
elif mode == "nometa":
    w(fout, out)
elif mode == "badjson":
    open(fout, "w").write("{not json")
elif mode == "badmeta":
    w(fout, out); open(fout + ".meta.json", "w").write("garbage")
elif mode == "metalist":
    w(fout, out); w(fout + ".meta.json", [1, 2])
elif mode == "nothing":
    print("boom", file=sys.stderr, flush=True)
    sys.exit(3)
elif mode == "crash_after_write":
    w(fout, out)
    raise SystemExit(1)
elif mode == "sleep":
    w(fout, out)
    print("partial written", flush=True)
    time.sleep(60)
elif mode == "nonutf8":
    w(fout, out); w(fout + ".meta.json", meta)
    sys.stdout.flush(); sys.stdout.buffer.write(b"\xff\xfe bad bytes\n"); sys.stdout.buffer.flush()
elif mode == "long":
    w(fout, out)
    sys.stdout.write("x" * 10000 + "END")
'''

ITEMS = [{"mid": "m1", "cands": ["CCO", "CCC", "CCN"], "spectra": [{"mz": [50.0], "it": [1.0], "prec": 100.0,
                                                                   "adduct": "[M+H]+", "mode": "positive"}]},
         {"mid": 5, "cands": ["C"], "spectra": []}]
EXP_OUT = {"m1": {"CCO": 0.25, "CCC": None, "CCN": 0.75}, "5": {"C": 0.25}}


class _Pkg:
    """Каталог пакета с поддельным раннером; режим раннера — файл mode.txt рядом с ним."""

    def __init__(self, d: Path):
        self.d = d
        d.mkdir()
        (d / "gl_runner.py").write_text(FAKE_RUNNER, encoding="utf-8")
        self.setmode("ok")

    def __str__(self):
        return str(self.d)

    def __truediv__(self, name):
        return self.d / name

    def setmode(self, m):
        (self.d / "mode.txt").write_text(m, encoding="utf-8")


@pytest.fixture
def pkg(tmp_path):
    return _Pkg(tmp_path / "pkg")


class _Log:
    def __init__(self):
        self.calls = []

    def __call__(self, *a):
        self.calls.append(a)


def _run(pkg, tmp_path, mode, **kw):
    pkg.setmode(mode)
    log = kw.pop("log", _Log())
    wd = tmp_path / "work"
    kw.setdefault("device", "cpu")
    kw.setdefault("budget_s", 60.0)
    kw.setdefault("site", str(tmp_path / "site"))
    out = FU.run_gl(str(pkg), ITEMS, workdir=str(wd), log=log, **kw)
    seen = wd / "seen.json"
    return out, log, (json.loads(seen.read_text()) if seen.exists() else None), wd


def test_run_gl_ok_command_line_and_meta_log(pkg, tmp_path):
    out, log, seen, wd = _run(pkg, tmp_path, "ok", wheels="/w/heels", extra_args=("--any-rdkit", "--bs", "8"),
                              budget_s=4000)
    assert out == EXP_OUT
    fin, fout = str(wd / "gl_in.json"), str(wd / "gl_out.json")
    assert seen["argv"] == [str(pkg), fin, fout, "--device", "cpu", "--budget", "4000.0", "--site",
                            str(tmp_path / "site"), "--wheels", "/w/heels", "--any-rdkit", "--bs", "8"]
    assert seen["items"] == ITEMS and not seen["stale_out"] and not seen["stale_meta"]
    assert (wd / "gl_in.json").read_text() == json.dumps(ITEMS)
    assert len(log.calls) == 2 and all(len(c) == 1 for c in log.calls)
    assert "fake runner start ok" in log.calls[0][0]
    m = log.calls[1][0]
    assert list(m) == ["status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored", "seconds",
                       "pred_per_s", "device", "rdkit", "max_mem_gb"]
    assert m["status"] == "ok" and m["n_scored"] == 4 and m["device"] == "cpu" and m["max_mem_gb"] is None


def test_run_gl_command_line_exact(monkeypatch, tmp_path):
    """argv по §4.1: интерпретатор, <pkg>/gl_runner.py, pkg, fin, fout, --device, --budget str(float), --site,
    [--wheels], extra_args; stdout+stderr одним потоком, text, timeout = budget + grace при budget > 0."""
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="tail")
    monkeypatch.setattr(subprocess, "run", fake_run)
    wd = tmp_path / "w"
    kw = dict(workdir=str(wd), log=None)
    assert FU.run_gl("pk", [], **kw) == {}
    assert FU.run_gl("pk", [], device="cuda:1", budget_s=0, site="S", wheels="", python="/py", extra_args=["-x"],
                     **kw) == {}
    assert FU.run_gl("pk", [], budget_s=-3, grace_s=7, wheels=None, **kw) == {}
    assert FU.run_gl("pk", [], budget_s=100, grace_s=7, wheels="WH", **kw) == {}
    fin, fout = str(wd / "gl_in.json"), str(wd / "gl_out.json")
    base = [os.path.join("pk", "gl_runner.py"), "pk", fin, fout]
    assert seen[0][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "2400.0", "--site", "/tmp/ice_site"]
    assert seen[1][0] == ["/py"] + base + ["--device", "cuda:1", "--budget", "0.0", "--site", "S", "-x"]
    assert seen[2][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "-3.0", "--site", "/tmp/ice_site"]
    assert seen[3][0] == [sys.executable] + base + ["--device", "cuda", "--budget", "100.0", "--site", "/tmp/ice_site",
                                                    "--wheels", "WH"]
    common = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert seen[0][1] == dict(common, timeout=2700.0)
    assert seen[1][1] == dict(common, timeout=None)
    assert seen[2][1] == dict(common, timeout=None)
    assert seen[3][1] == dict(common, timeout=107)
    assert FU.run_gl.__defaults__ == ("/tmp/gl_work", "cuda", 2400.0, "/tmp/ice_site", None, None, (), 300.0, print)


def test_run_gl_deletes_stale_outputs(pkg, tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    (wd / "gl_out.json").write_text(json.dumps({"old": {"X": 1.0}}))
    (wd / "gl_out.json.meta.json").write_text(json.dumps({"status": "ok"}))
    (wd / "gl_in.json").write_text("stale input")
    out, log, seen, _ = _run(pkg, tmp_path, "nothing")
    assert out == {} and not seen["stale_out"] and not seen["stale_meta"]
    assert not (wd / "gl_out.json").exists() and not (wd / "gl_out.json.meta.json").exists()
    assert json.loads((wd / "gl_in.json").read_text()) == ITEMS
    assert len(log.calls) == 1 and "boom" in log.calls[0][0]       # код возврата не проверяется, meta нет


@pytest.mark.parametrize("mode,exp,n_log", [("nometa", EXP_OUT, 1), ("crash_after_write", EXP_OUT, 1),
                                            ("badjson", {}, 2), ("badmeta", {}, 2), ("metalist", {}, 2)])
def test_run_gl_partial_and_invalid(pkg, tmp_path, mode, exp, n_log):
    out, log, _, _ = _run(pkg, tmp_path, mode)
    assert out == exp and len(log.calls) == n_log
    if not exp:
        assert "run_gl failed" in log.calls[-1][0]


def test_run_gl_meta_not_read_without_log(pkg, tmp_path):
    """Ошибка чтения meta даёт {} только когда meta читается — при заданном log."""
    out, _, _, _ = _run(pkg, tmp_path, "badmeta", log=None)
    assert out == EXP_OUT


def test_run_gl_timeout_returns_last_out(pkg, tmp_path):
    t0 = time.time()
    out, log, seen, _ = _run(pkg, tmp_path, "sleep", budget_s=1.0, grace_s=1.0)
    assert time.time() - t0 < 30
    assert out == EXP_OUT
    tail = log.calls[0][0]
    assert "timed out" in tail and "partial written" in tail and len(tail) < 2200
    with pytest.raises(ProcessLookupError):
        os.kill(seen["pid"], 0)                                     # ребёнок убит и собран


def test_run_gl_long_output_tail(pkg, tmp_path):
    out, log, _, _ = _run(pkg, tmp_path, "long")
    assert out == EXP_OUT and len(log.calls[0][0]) == 3000 and log.calls[0][0].endswith("END")


@pytest.mark.skipif(locale.getpreferredencoding(False).lower().replace("-", "") != "utf8",
                    reason="кодировка по умолчанию не UTF-8")
def test_run_gl_non_utf8_output(pkg, tmp_path):
    out, log, _, _ = _run(pkg, tmp_path, "nonutf8")
    assert out == {} and "UnicodeDecodeError" in log.calls[-1][0]


def test_run_gl_never_raises(pkg, tmp_path):
    log = _Log()
    wd = str(tmp_path / "w2")
    assert FU.run_gl(str(pkg), [{"mid": np.int64(1)}], workdir=wd, log=log) == {}           # numpy-тип в items
    assert "TypeError" in log.calls[-1][0]
    assert FU.run_gl(str(pkg), ITEMS, workdir=wd, python="/nonexistent/python", log=log) == {}
    assert FU.run_gl(str(pkg), ITEMS, workdir=wd, site=None, log=log) == {}
    assert FU.run_gl(str(tmp_path / "nopkg"), ITEMS, workdir=wd, budget_s=30, log=log) == {}
    (tmp_path / "file").write_text("x")
    assert FU.run_gl(str(pkg), ITEMS, workdir=str(tmp_path / "file"), log=log) == {}         # workdir — файл
    assert FU.run_gl(str(pkg), ITEMS, workdir=wd, log=None, python="/nonexistent/python") == {}

    # исключение самого log в ветке ошибки не глотается (как у эталона): log падает на хвосте вывода, затем ещё раз
    # в ветке ошибки — наружу выходит второе
    calls = []

    def bad_log(*a):
        calls.append(a)
        raise RuntimeError(f"log broken {len(calls)}")
    pkg.setmode("ok")
    with pytest.raises(RuntimeError, match="log broken 2"):
        FU.run_gl(str(pkg), ITEMS, workdir=wd, log=bad_log)
    assert len(calls) == 2 and "run_gl failed" in calls[1][0] and "log broken 1" in calls[1][0]


def test_run_gl_returns_all_null_as_is(pkg, tmp_path):
    items = [{"mid": "m1", "cands": ["CCC"]}]
    pkg.setmode("ok")
    out = FU.run_gl(str(pkg), items, workdir=str(tmp_path / "w3"), log=None)
    assert out == {"m1": {"CCC": 0.25}}
    items = [{"mid": "m1", "cands": ["CCC", "CCO"]}]
    (pkg / "gl_runner.py").write_text(FAKE_RUNNER.replace("0.25 * (i + 1)", "None"), encoding="utf-8")
    out = FU.run_gl(str(pkg), items, workdir=str(tmp_path / "w3"), log=None)
    assert out == {"m1": {"CCC": None, "CCO": None}}


def test_items_json_roundtrip_c16(pkg, tmp_path):
    """§4.1 п.2: json.dump(json.load(gl_in c16)) побайтно равен файлу; run_gl пишет его так же."""
    if not C16_IN.exists():
        pytest.skip("нет эталонного gl_in.json c16")
    raw = C16_IN.read_bytes()
    items = json.loads(raw)
    assert json.dumps(items).encode() == raw
    pkg.setmode("nothing")
    FU.run_gl(str(pkg), items, workdir=str(tmp_path / "w4"), log=None)
    assert (tmp_path / "w4" / "gl_in.json").read_bytes() == raw


def test_items_allow_nan(pkg, tmp_path):
    """allow_nan включён: NaN / Infinity во входе пишутся JSON-токенами (§1.2)."""
    pkg.setmode("nothing")
    items = [{"mid": "m", "cands": ["C"], "spectra": [{"mz": [float("nan")], "it": [float("inf")], "prec": 1.0}]}]
    FU.run_gl(str(pkg), items, workdir=str(tmp_path / "w5"), log=None)
    assert (tmp_path / "w5" / "gl_in.json").read_text() == json.dumps(items)
    assert "NaN" in (tmp_path / "w5" / "gl_in.json").read_text()


# ------------------------------------------------------------------------------------------------ loads_audit ----
def test_loads_audit(tmp_path):
    p = tmp_path / "glr_loads.jsonl"
    assert FU.loads_audit(str(tmp_path)) == []                       # нет файла
    rows = [{"pid": 1, "linsat": "paper", "ckpt_sha256": "ab", "numba": "0.61.0"}, {"pid": 2, "cpu": "x"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == rows
    assert FU.loads_audit(tmp_path) == rows                          # Path тоже годится
    p.write_text(json.dumps(rows[0]) + "\n{torn", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == []
    p.write_text(json.dumps(rows[0]) + "\n[1, 2]\n", encoding="utf-8")
    assert FU.loads_audit(str(tmp_path)) == []
    p.write_bytes(b"\xff\xfe\n")
    assert FU.loads_audit(str(tmp_path)) == []
    p.unlink()
    p.mkdir()
    assert FU.loads_audit(str(tmp_path)) == []
    assert FU.loads_audit(None) == []
