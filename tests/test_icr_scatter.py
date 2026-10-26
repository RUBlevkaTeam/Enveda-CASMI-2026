"""Подмножество torch_scatter раннера ICEBERG (casmi.icr.tscatter; docs/icr-spec.md §6.6–6.8; дизайн §3.3, §3.5).

L0 — ручные векторы §6.6: трансляция индекса, нормировка dim, размер выхода по транслированному индексу, out (проверка
на None, накопление на месте), пустой слот scatter_max / scatter_min = 0 и arg = длина оси, наименьшая позиция при
равенствах, softmax по слотам; формы вызовов вендора (connected_components, random_walk_pe, inten_model); каждая
строка группы T таблицы §6.8.
L1 — эталоны float64 для сегментных sum / mean / softmax / max / min.
L2 — трассы TorchDispatchMode по таблице §6.7 (M7–M12): scatter_add_ в new_zeros, scatter_reduce amax / amin с
include_self, new_full(−inf), gather / eq / where / full для arg, деления после clamp(min=1).
CUDA-случаи без CUDA пропускаются (на Kaggle — replay-кернел, icr.selfcheck('cuda'): scatter_ref, determinism,
raise_rows).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from casmi.icr import tscatter
from casmi.icr.dglsub import IcrUnsupported

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "icr-spec.md"
CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="нет CUDA: на Kaggle — icr.selfcheck('cuda') (scatter_ref, determinism)")
ts = tscatter.build()
L = torch.long
T = torch.tensor
NAN = float("nan")


def lst(t):
    return t.tolist()


def test_module_surface():
    assert ts.__name__ == "torch_scatter"
    names = {"scatter", "scatter_add", "scatter_sum", "scatter_mean", "scatter_max", "scatter_min", "scatter_softmax"}
    assert names <= set(dir(ts)) and ts.scatter_add is ts.scatter_sum
    for absent in ("scatter_mul", "scatter_log_softmax", "segment_csr"):
        assert not hasattr(ts, absent)


# ============================================================================================== L0: векторы ====
def test_scatter_sum_vectors_and_out():
    src, idx = T([1.0, 2.0, 3.0, 4.0]), T([0, 2, 0, 1])
    assert lst(ts.scatter_add(src, idx)) == [4.0, 4.0, 2.0]
    assert lst(ts.scatter_sum(src, idx, dim_size=5)) == [4.0, 4.0, 2.0, 0.0, 0.0]
    assert lst(ts.scatter(src, idx, reduce="add")) == lst(ts.scatter(src, idx)) == [4.0, 4.0, 2.0]
    assert lst(ts.scatter_add(src, idx.to(torch.int32), 0)) == [4.0, 4.0, 2.0]       # индекс → long
    out = torch.zeros(1)                                                  # ложный тензор: проверка на None
    with pytest.raises(RuntimeError):                                     # out (1,) мал для индекса 2
        ts.scatter_add(src, idx, out=out)
    out = torch.full((3,), 10.0)
    res = ts.scatter_add(src, idx, out=out, dim_size=99)                  # dim_size при out не используется
    assert res is out and lst(out) == [14.0, 14.0, 12.0]
    z = torch.zeros(3)
    assert ts.scatter(src, idx, 0, z, None, "sum") is z and lst(z) == [4.0, 4.0, 2.0]
    i = ts.scatter_add(T([1, 2, 3]), T([1, 1, 0]))                        # целые — без повышения типа
    assert i.dtype == L and lst(i) == [3, 3]


def test_index_broadcast_and_dim():
    src = T([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # одномерный индекс по оси dim (view + expand_as)
    assert lst(ts.scatter_add(src, T([0, 1, 0]), dim=-1)) == [[4.0, 2.0], [10.0, 5.0]]
    assert lst(ts.scatter_add(src, T([1, 0]), dim=0)) == [[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]
    assert lst(ts.scatter_add(src, T([0, 1, 0]), dim=-3)) == [[4.0, 2.0], [10.0, 5.0]]   # −3 mod 2 = 1
    assert lst(ts.scatter_add(src, T([0, 1, 0]), dim=3)) == [[4.0, 2.0], [10.0, 5.0]]    # 3 mod 2 = 1
    assert lst(ts.scatter_add(src, T([1]), dim=1)) == [[0.0, 6.0], [0.0, 15.0]]          # длина 1 — трансляция
    assert lst(ts.scatter_add(src, T([[2, 0, 2]]), dim=1)) == [[2.0, 0.0, 4.0], [5.0, 0.0, 10.0]]   # expand_as
    # размер выхода — по транслированному индексу: src пуст по другой оси → ось dim выхода 0
    assert ts.scatter_add(torch.zeros(0, 3), T([0, 1, 5]), dim=1).shape == (0, 0)
    assert ts.scatter_max(torch.zeros(0, 3), T([0, 1, 5]), dim=1)[0].shape == (0, 0)
    assert ts.scatter_add(torch.zeros(0, 3), T([0, 1, 5]), dim=1, dim_size=2).shape == (0, 2)


def test_scatter_mean_vectors():
    src, idx = T([1.0, 2.0, 3.0, 4.0]), T([0, 0, 1, 3])
    assert lst(ts.scatter_mean(src, idx)) == [1.5, 3.0, 0.0, 4.0]                     # пустой слот: 0 / 1
    out = torch.full((4,), 7.0)
    assert lst(ts.scatter_mean(src, idx, out=out)) == [1.5, 3.0, 0.0, 4.0] and lst(out) == [7.0] * 4
    assert lst(ts.scatter(src, idx, reduce="mean", dim_size=5)) == [1.5, 3.0, 0.0, 4.0, 0.0]


def test_scatter_max_min_vectors():
    src, idx = T([3.0, -5.0, 3.0, -3.0, 1.0]), T([0, 2, 0, 2, 0])
    v, a = ts.scatter_max(src, idx, dim_size=4)
    assert lst(v) == [3.0, 0.0, -3.0, 0.0] and lst(a) == [0, 5, 3, 5]    # равенство → наименьшая позиция
    v, a = ts.scatter_min(src, idx, dim_size=4)
    assert lst(v) == [1.0, 0.0, -5.0, 0.0] and lst(a) == [4, 5, 1, 5]
    assert a.dtype == L and v.dtype == torch.float32
    assert lst(ts.scatter(src, idx, reduce="max")) == [3.0, 0.0, -3.0]
    assert lst(ts.scatter(src, idx, reduce="min")) == [1.0, 0.0, -5.0]
    v, a = ts.scatter_max(src, idx, out=torch.full((3,), 9.0))           # out игнорируется
    assert lst(v) == [3.0, 0.0, -3.0]
    m = T([[1, 4, 4, 0], [2, 2, 7, 1]])
    v, a = ts.scatter_max(m, T([[0, 1, 1, 0], [1, 1, 1, 0]]), dim=-1, dim_size=3)
    assert lst(v) == [[1, 4, 0], [1, 7, 0]] and lst(a) == [[0, 1, 4], [3, 2, 4]]


def test_vendor_call_shapes():
    # connected_components (VEN dgl_graph_ops): scatter_min по long-меткам, dim_size = N; пустой слот → 0
    labels, src, dst = T([1, 2, 3, 4, 5]), T([0, 1, 3, 1]), T([1, 0, 1, 3])
    m, _ = ts.scatter_min(labels[src], dst, dim=0, dim_size=5)
    assert lst(m) == [2, 1, 0, 2, 0] and m.dtype == L
    # random_walk_pe (VEN nn_utils): scatter(long, row, dim_size=N, reduce='sum')
    val, row = T([1, 2, 1, 3]), T([0, 0, 2, 1])
    s = ts.scatter(val, row, dim_size=4, reduce="sum")
    assert lst(s) == [3, 3, 1, 0] and s.dtype == L
    # inten_model (OFF): softmax / scatter_add / scatter_max по последней оси трёхмерных тензоров
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(2, 3, 8, generator=gen)
    ii = torch.randint(0, 5, (2, 3, 8), generator=gen)
    p = ts.scatter_softmax(w, index=ii, dim=-1)
    tot = ts.scatter_add(p, index=ii, dim=-1, dim_size=6)
    hit = (tot > 0)
    assert torch.allclose(tot[hit], torch.ones(int(hit.sum()))) and float(tot[~hit].abs().sum()) == 0
    vp = ts.scatter_max(torch.ones(2, 3, 8, dtype=L), index=ii, dim_size=6, dim=-1)[0].bool()
    assert torch.equal(vp, hit)


def test_scatter_softmax_vectors():
    src, idx = T([1.0, 2.0, 3.0, 0.0]), T([0, 0, 1, 1])
    out = ts.scatter_softmax(src, idx)
    e = [math.exp(-1.0), 1.0, 1.0, math.exp(-3.0)]
    want = [e[0] / (e[0] + e[1]), e[1] / (e[0] + e[1]), e[2] / (e[2] + e[3]), e[3] / (e[2] + e[3])]
    assert np.allclose(lst(out), want, rtol=1e-6)
    assert lst(ts.scatter_softmax(T([-99999.0, 5.0]), T([0, 0]))) == [0.0, 1.0]
    assert ts.scatter_softmax(T([1.0, 2.0]), T([0, 3]), dim_size=6).shape == (2,)


# ===================================================================================== L0: таблица §6.8, группа T ====
ROWS = {}


def row(rid):
    def deco(f):
        ROWS[rid] = f
        return f
    return deco


ALL_FNS = {  # имя → вызов, возвращающий тензор (у max / min — значения)
    "scatter_add": lambda s, i, **k: ts.scatter_add(s, i, **k),
    "scatter_mean": lambda s, i, **k: ts.scatter_mean(s, i, **k),
    "scatter_max": lambda s, i, **k: ts.scatter_max(s, i, **k)[0],
    "scatter_min": lambda s, i, **k: ts.scatter_min(s, i, **k)[0],
    "scatter_softmax": lambda s, i, **k: ts.scatter_softmax(s, i, **k),
    "scatter": lambda s, i, **k: ts.scatter(s, i, **k),
}


@row("T1")
def _t1():
    for name, f in ALL_FNS.items():
        with pytest.raises(ZeroDivisionError):
            f(T(1.0), T(0))


@row("T2")
def _t2():
    src = torch.ones(2, 3)
    for name, f in ALL_FNS.items():
        for bad in (T([0, 1]), T([], dtype=L)):
            with pytest.raises(RuntimeError):
                f(src, bad, dim=1)
        assert f(src, T([1]), dim=1).shape[0] == 2                        # длина 1 — трансляция


@row("T3")
def _t3():
    for name, f in ALL_FNS.items():
        with pytest.raises(RuntimeError):
            f(torch.ones(2, 3), torch.zeros(3, 2, dtype=L), dim=1)


@row("T4")
def _t4():
    src, idx = T([1.0, 2.0, 3.0]), T([0, 4, 1])
    for name, f in ALL_FNS.items():
        with pytest.raises(RuntimeError):
            f(src, idx, dim_size=3)
        with pytest.raises(RuntimeError):
            f(src, T([0, -1, 1]))
        with pytest.raises(RuntimeError):
            f(src, T([0, -1, 1]), dim_size=3)
    # F-ice-21: scatter_add_ / scatter_reduce бросают RuntimeError при любом числе осей (в отличие от index_add_)
    src2 = torch.ones(2, 3)
    for name, f in ALL_FNS.items():
        for bad, size in ((T([[0, 4, 1], [1, 0, 2]]), 3), (T([[0, -1, 1], [1, 0, 2]]), None)):
            with pytest.raises(RuntimeError) as ei:
                f(src2, bad, dim=1, dim_size=size)
            assert not isinstance(ei.value, IndexError), name
        with pytest.raises(RuntimeError):                                 # одномерный индекс по оси dim
            f(src2, T([0, 3, 1]), dim=1, dim_size=2)


@row("T5")
def _t5():
    for name, f in ALL_FNS.items():
        assert f(torch.zeros(0), T([], dtype=L)).shape == (0,)
        r = f(torch.zeros(0), T([], dtype=L), dim_size=4)
        assert r.shape == ((0,) if name == "scatter_softmax" else (4,))   # у softmax — форма src
        assert float(r.abs().sum()) == 0
        assert f(torch.zeros(2, 0), T([], dtype=L), dim=1).shape == (2, 0)
    v, a = ts.scatter_min(torch.zeros(0), T([], dtype=L), dim_size=3)
    assert lst(v) == [0.0] * 3 and lst(a) == [0] * 3                     # arg = длина оси (0)


@row("T6")
def _t6():
    src, idx = T([1.0, 2.0]), T([0, 1])
    with pytest.raises(RuntimeError):
        ts.scatter_add(src, idx, out=torch.zeros(2, dtype=torch.float64))
    with pytest.raises(RuntimeError):
        ts.scatter(src, idx, out=torch.zeros(2, dtype=L))
    out = torch.ones(2)
    assert ts.scatter_sum(src, idx, out=out) is out and lst(out) == [2.0, 3.0]


@row("T7")
def _t7():
    r = ts.scatter_mean(T([1, 2, 4]), T([0, 0, 2]), out=torch.zeros(3, dtype=L))
    assert r.is_floating_point() and lst(r) == [1.5, 0.0, 4.0]
    assert lst(ts.scatter(T([1, 2]), T([0, 0]), reduce="mean")) == [1.5]


@row("T8")
def _t8():
    for f in (ts.scatter_max, ts.scatter_min):
        v, a = f(T([NAN, 1.0, 2.0, 5.0]), T([1, 1, 3, 3]), dim_size=4)
        assert v[0] == 0.0 and math.isnan(v[1]) and v[2] == 0.0 and lst(a)[:3] == [4, 4, 4]
        assert lst(a)[3] == (3 if f is ts.scatter_max else 2)


@row("T9")
def _t9():
    for red in ("mul", "prod", "amax", "std", None):
        with pytest.raises(NotImplementedError) as ei:
            ts.scatter(T([1.0]), T([0]), reduce=red)
        assert isinstance(ei.value, IcrUnsupported)
    with pytest.raises(NotImplementedError):                              # проверка reduce — до нормировки dim
        ts.scatter(T(1.0), T(0), reduce="mul")


@row("T10")
def _t10():
    for dt in (L, torch.int32, torch.bool):
        with pytest.raises(RuntimeError):
            ts.scatter_softmax(T([1, 2]).to(dt), T([0, 0]))


@row("T11")
def _t11():
    with pytest.raises(TypeError):
        ts.scatter_softmax(T([1.0, 2.0]), T([0, 0]), out=torch.zeros(1))
    with pytest.raises(TypeError):
        ts.scatter_softmax(T([1.0, 2.0]), T([0, 0]), -1, torch.zeros(1), 4)


def test_raise_table_rows_complete():
    text = SPEC.read_text(encoding="utf-8")
    sec = text[text.index("### 6.8"):text.index("### 6.9")]
    want = {m.group(1) for m in re.finditer(r"^\| (T\d+) ?★? \|", sec, re.M)}
    assert len(want) == 11 and set(ROWS) == want


@pytest.mark.parametrize("rid", sorted(ROWS, key=lambda r: int(r[1:])))
def test_raise_table(rid):
    ROWS[rid]()


# ================================================================================== L1: эталоны float64 ====
def _ref(src, idx, n, op):
    out = np.zeros((src.shape[0], n))
    for b in range(src.shape[0]):
        for s in range(n):
            vals = src[b][idx[b] == s]
            if op == "sum":
                out[b, s] = vals.sum()
            elif op == "mean":
                out[b, s] = vals.mean() if len(vals) else 0.0
            elif op == "max":
                out[b, s] = vals.max() if len(vals) else 0.0
            elif op == "min":
                out[b, s] = vals.min() if len(vals) else 0.0
    return out


@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 3e-6), (torch.float64, 1e-13)])
def test_segment_reductions_float64_reference(dtype, rtol):
    gen = torch.Generator().manual_seed(1)
    src = torch.randn(3, 200, generator=gen, dtype=dtype) * 4
    idx = torch.randint(0, 25, (3, 200), generator=gen)
    n = 30                                                                # слоты 25..29 пусты
    s64, i = src.double().numpy(), idx.numpy()
    for op, f in (("sum", ts.scatter_add), ("mean", ts.scatter_mean)):
        np.testing.assert_allclose(f(src, idx, dim=-1, dim_size=n).double().numpy(), _ref(s64, i, n, op),
                                   rtol=rtol, atol=rtol * 10)
    for op, f in (("max", ts.scatter_max), ("min", ts.scatter_min)):
        v, a = f(src, idx, dim=-1, dim_size=n)
        assert np.array_equal(v.double().numpy(), _ref(s64, i, n, op))   # выбор элемента — точно
        for b in range(3):
            for s in range(n):
                pos = np.nonzero(i[b] == s)[0]
                want = pos[np.argmax(s64[b][pos])] if op == "max" and len(pos) else \
                    pos[np.argmin(s64[b][pos])] if len(pos) else 200
                assert int(a[b, s]) == int(want)
    p = ts.scatter_softmax(src, idx, dim=-1).double().numpy()
    want = np.zeros_like(s64)
    for b in range(3):
        for s in range(25):
            pos = i[b] == s
            if pos.any():
                e = np.exp(s64[b][pos] - s64[b][pos].max())
                want[b][pos] = e / e.sum()
    np.testing.assert_allclose(p, want, rtol=rtol * 4, atol=rtol)


# ============================================================================================ L2: трассы §6.7 ====
class Trace(TorchDispatchMode):
    """Запись (имя пакета aten, аргументы, kwargs, выход, снимок созданного накопителя) каждого op ниже autograd."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.overloadpacket.__name__
        snap = out.clone() if name in ("new_zeros", "new_full", "full") else None
        self.ops.append((name, args, kwargs, out, snap))
        return out

    def only(self, *names):
        return [o for o in self.ops if o[0] in names]


FLOAT_OPS = ("new_zeros", "new_full", "full", "ones_like", "scatter_add_", "scatter_reduce", "gather", "sub", "exp",
             "eq", "where", "clamp", "div")


def _same(a, b):
    return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.data_ptr() == b.data_ptr()


def _include_self(op):
    return op[2].get("include_self", op[1][5] if len(op[1]) > 5 else True)


def _data():
    gen = torch.Generator().manual_seed(2)
    return torch.randn(2, 3, 7, generator=gen), torch.randint(0, 4, (2, 3, 7), generator=gen)


def test_l2_m7_scatter_add():
    src, idx = _data()
    with Trace() as t:
        out = ts.scatter_add(src, idx, dim=-1, dim_size=15)
    ops = t.only(*FLOAT_OPS)
    assert [o[0] for o in ops] == ["new_zeros", "scatter_add_"]
    nz, sa = ops
    assert list(nz[1][1]) == [2, 3, 15] and nz[3].dtype == src.dtype and float(nz[4].abs().sum()) == 0
    assert _same(sa[1][0], nz[3]) and sa[1][1] == 2 and _same(sa[1][3], src) and _same(out, nz[3])
    o = torch.zeros(2, 3, 15)
    with Trace() as t:
        ts.scatter_add(src, idx, dim=2, out=o)
    ops = t.only(*FLOAT_OPS)
    assert [x[0] for x in ops] == ["scatter_add_"] and _same(ops[0][1][0], o)
    # random_walk_pe: long-значения, тот же примитив
    with Trace() as t:
        ts.scatter(T([1, 2, 3]), T([0, 0, 1]), dim_size=3, reduce="sum")
    ops = t.only(*FLOAT_OPS)
    assert [x[0] for x in ops] == ["new_zeros", "scatter_add_"] and ops[0][3].dtype == L


def test_l2_m8_scatter_mean():
    src, idx = _data()
    with Trace() as t:
        ts.scatter_mean(src, idx, dim=-1)
    ops = t.only(*FLOAT_OPS)
    assert [o[0] for o in ops] == ["new_zeros", "scatter_add_", "ones_like", "new_zeros", "scatter_add_", "clamp",
                                   "div"]
    assert _same(ops[4][1][3], ops[2][3]) and ops[5][1][1] == 1 and _same(ops[6][1][1], ops[5][3])


def test_l2_m9_m10_scatter_softmax():
    src, idx = _data()
    with Trace() as t:
        out = ts.scatter_softmax(src, idx, dim=-1)
    ops = t.only(*FLOAT_OPS)
    assert [o[0] for o in ops] == ["new_full", "scatter_reduce", "gather", "sub", "exp", "new_zeros", "scatter_add_",
                                   "gather", "div"]
    nf, sr, g1, sb, ex, nz, sa, g2, dv = ops
    assert nf[1][2] == float("-inf") and nf[3].dtype == src.dtype and bool((nf[4] == float("-inf")).all())
    assert _same(sr[1][0], nf[3]) and sr[1][1] == 2 and _same(sr[1][3], src) and sr[1][4] == "amax"
    assert _include_self(sr) is True
    assert _same(g1[1][0], sr[3]) and _same(sb[1][0], src) and _same(sb[1][1], g1[3]) and _same(ex[1][0], sb[3])
    assert nz[3].dtype == src.dtype and float(nz[4].abs().sum()) == 0 and _same(sa[1][0], nz[3])
    assert _same(sa[1][3], ex[3]) and _same(g2[1][0], nz[3]) and _same(dv[1][0], ex[3]) and _same(dv[1][1], g2[3])
    assert _same(out, dv[3])


@pytest.mark.parametrize("which,reduce", [("scatter_max", "amax"), ("scatter_min", "amin")])
def test_l2_m11_m12_scatter_max_min(which, reduce):
    src, idx = _data()
    with Trace() as t:
        vals, arg = getattr(ts, which)(src, idx, dim=-1, dim_size=5)
    ops = t.only(*FLOAT_OPS)
    assert [o[0] for o in ops] == ["new_zeros", "scatter_reduce", "gather", "eq", "where", "full", "scatter_reduce"]
    nz, sr, ga, eq, wh, fu, sr2 = ops
    assert nz[3].dtype == src.dtype and float(nz[4].abs().sum()) == 0 and list(nz[1][1]) == [2, 3, 5]
    assert _same(sr[1][0], nz[3]) and sr[1][1] == 2 and sr[1][4] == reduce and _include_self(sr) is False
    assert _same(ga[1][0], sr[3]) and _same(eq[1][0], src) and _same(eq[1][1], ga[3])
    assert fu[2]["dtype"] == L and bool((fu[4] == 7).all()) and list(fu[1][0]) == [2, 3, 5]      # длина оси
    assert _same(sr2[1][0], fu[3]) and sr2[1][4] == "amin" and _include_self(sr2) is True
    assert _same(vals, sr[3]) and _same(arg, sr2[3])


# ================================================================================================= CUDA ====
@CUDA
def test_cuda_scatter_matches_cpu():
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        src, idx = _data()
        for f in (lambda s, i: ts.scatter_softmax(s, i, dim=-1), lambda s, i: ts.scatter_add(s, i, dim=-1, dim_size=9),
                  lambda s, i: ts.scatter_max(s, i, dim=-1, dim_size=9)[1]):
            a, b = f(src, idx), f(src.cuda(), idx.cuda()).cpu()
            assert torch.allclose(a.double(), b.double(), rtol=1e-6, atol=1e-7)
            assert torch.equal(f(src.cuda(), idx.cuda()).cpu(), b)       # повторяемость
    finally:
        torch.use_deterministic_algorithms(False)
