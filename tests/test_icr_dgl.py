"""Подмножество DGL раннера ICEBERG (casmi.icr.dglsub; docs/icr-spec.md §6.1–6.5, §6.7, §6.8; дизайн §3.5).

L0 — ручные векторы §6: порядок рёбер после batch / subgraph / reorder, _ID, счётчики членов батча, восстановление
local_scope, нули apply_edges по подмножеству, трансляция сообщений, пулинг; и каждая строка групп G, B, S, R, A, N, X
таблицы исключений §6.8 (группы P и C — замены ms-pred, test_icr_patches; группа T — test_icr_scatter).
L1 — эталоны float64 для сегментных сумм и средних; функции вендора (VEN dgl_graph_ops, nn_utils.random_walk_pe),
исполненные на наших модулях, против независимых эталонов; GatedGraphConv.forward вендора на dglsub против шагов
замены §3.2 — побитно.
L2 — трассы TorchDispatchMode: примитивы aten, оси, начальные значения и dtype накопителей по таблице §6.7.
L3 — AST-инвентарь имён dgl.* / torch_scatter.* и членов графа в замыкании вендора ICE (дизайн §1.1, 21 файл): каждое
имя разрешается в наших модулях, имена вне поверхности дизайна §3.2 при вызове дают IcrUnsupported; строки import
вендора исполняются в подпроцессе с нашими модулями в sys.modules.

Наши модули в sys.modules процесса pytest не ставятся. CUDA-случаи без CUDA пропускаются (на Kaggle — replay-кернел,
icr.selfcheck('cuda'): device_rules, determinism, raise_rows, dgl_ref).
"""
from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from casmi.icr import dglsub, tscatter
from casmi.icr.dglsub import IcrNotImplemented, IcrUnsupported, IcrUnsupportedAttribute

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "icr-spec.md"
VEN = ROOT / "src" / "casmi" / "glft" / "vendor" / "ms_pred"
ICR_VEN = ROOT / "src" / "casmi" / "icr" / "vendor" / "ms_pred"       # 4 настоящих файла 708148c2 (дизайн §1.1)
OFF = Path(os.environ.get("ICR_MSPRED_OFF", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                            "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/ice/"
                                            "mspred_708148c2/src/ms_pred"))
VEN_FILES = (["__init__.py"]
             + [f"common/{n}.py" for n in ("__init__", "chem_utils", "denoising_utils", "fingerprint", "misc_utils",
                                           "parallel_utils", "splitter")]
             + ["iceberg/dag_data.py", "magma/fragmentation.py"]
             + [f"nn_utils/{n}.py" for n in ("__init__", "dgl_graph_ops", "dgl_modules", "form_embedder", "mol_graph",
                                             "nn_utils", "transformer_layer")])
OFF_FILES = ["iceberg/gen_model.py", "iceberg/inten_model.py", "iceberg/joint_model.py", "magma/run_magma.py"]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="нет CUDA: на Kaggle — icr.selfcheck('cuda') (device_rules, determinism)")

MODS = dglsub.build()
dgl, fn = MODS["dgl"], MODS["dgl.function"]
TS = tscatter.build()
L = torch.long


def mk(src, dst, n=None, **ndata):
    g = dgl.graph((torch.tensor(src, dtype=L), torch.tensor(dst, dtype=L)), num_nodes=n)
    for k, v in ndata.items():
        g.ndata[k] = v
    return g


def lst(t):
    return t.tolist()


# ================================================================================================ L0: модули ====
def test_build_modules_fresh_and_wired():
    before = set(sys.modules)
    a, b = dglsub.build(), dglsub.build()
    assert set(sys.modules) == before                          # build ничего не ставит в sys.modules
    names = ["dgl", "dgl.function", "dgl.nn", "dgl.nn.pytorch", "dgl.backend", "dgl.backend.pytorch"]
    assert list(a) == names
    for k in names:
        assert a[k] is not b[k] and a[k].__name__ == k
    d = a["dgl"]
    assert d.function is a["dgl.function"] and d.nn is a["dgl.nn"] and d.backend is a["dgl.backend"]
    assert d.nn.pytorch is a["dgl.nn.pytorch"] and d.backend.pytorch is a["dgl.backend.pytorch"]
    assert d.NID == d.EID == "_ID" and isinstance(d.__version__, str)
    assert d.DGLGraph is dglsub.DGLGraph and isinstance(d.graph(([0], [1])), d.DGLGraph)
    for pkg in ("dgl", "dgl.nn", "dgl.backend"):
        assert a[pkg].__path__ == []
    ts1, ts2 = tscatter.build(), tscatter.build()
    assert ts1 is not ts2 and ts1.__name__ == "torch_scatter"


def test_no_torch_at_import_subprocess():
    """IcrUnsupported импортируется без torch (фасад и core, дизайн §2.2); torch — только в build()."""
    code = ("import sys\nfrom casmi.icr import dglsub, tscatter\nassert 'torch' not in sys.modules\n"
            "assert issubclass(dglsub.IcrUnsupportedAttribute, AttributeError)\n"
            "assert tscatter.IcrUnsupported is dglsub.IcrUnsupported\n"
            "dglsub.build(); tscatter.build(); assert 'torch' in sys.modules\nprint('OK')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr


# ================================================================================================ L0: граф §6.1 ====
def test_graph_creation_and_members():
    s, d = torch.tensor([0, 2, 1]), torch.tensor([1, 0, 2])
    g = dgl.graph((s, d))
    assert g.num_nodes() == g.number_of_nodes() == 3 and g.num_edges() == 3
    assert g.edges()[0] is s and g.edges()[1] is d                          # сами хранимые тензоры
    assert g.edges(order="eid")[0] is s and g.edges("uv", "srcdst")[1] is d  # аргументы игнорируются
    assert g.is_homogeneous is True and g.idtype == torch.int64 and g.device == torch.device("cpu")
    assert lst(g.batch_num_nodes()) == [3] and lst(g.batch_num_edges()) == [3] and g.batch_size == 1
    assert g.batch_num_nodes().dtype == L and g.num_nodes("_N") == 3 and g.num_edges("_E") == 3
    assert lst(g.in_degrees()) == [1, 1, 1] and lst(g.out_degrees()) == [1, 1, 1]
    assert dgl.graph(data=([0, 1], [1, 3]), num_nodes=7, idtype=torch.int32, row_sorted=True).num_nodes() == 7
    g2 = dgl.graph((np.array([0, 1], dtype=np.int32), [1.0, 1.0]))          # → long через as_tensor
    assert g2.edges()[0].dtype == L and g2.edges()[1].dtype == L and g2.num_nodes() == 2
    assert dgl.graph(([], [])).num_nodes() == 0 and dgl.graph(([], [])).num_edges() == 0
    assert lst(mk([0, 0, 1], [1, 2, 2], 4).in_degrees()) == [0, 1, 2, 0]   # bincount, minlength=N
    with pytest.raises(TypeError):
        g.number_of_nodes("_N")
    with pytest.raises(TypeError):
        g.in_degrees(0)
    with pytest.raises(TypeError):
        g.out_degrees(0)
    with pytest.raises(IcrUnsupported):
        dgl.DGLGraph(([0], [1]))
    assert "num_nodes=3" in repr(g)


def test_set_batch_num_and_to_clone():
    g = mk([0, 1], [1, 2], h=torch.arange(6.0).view(3, 2))
    g.edata["e"] = torch.ones(2, 1)
    g.set_batch_num_nodes([1, 2])
    g.set_batch_num_edges(torch.tensor([0, 2], dtype=torch.int32))
    assert lst(g.batch_num_nodes()) == [1, 2] and g.batch_num_edges().dtype == L and g.batch_size == 2
    g.set_batch_num_nodes([7, 9, 11])                                       # без проверок (G8)
    assert g.batch_size == 3
    c = g.clone()
    assert c is not g and c.edges()[0] is g.edges()[0] and c.batch_num_nodes() is g.batch_num_nodes()
    assert c.ndata is not g.ndata and c.ndata["h"] is g.ndata["h"]          # поверхностная копия
    c.ndata["x"] = torch.ones(3)
    assert "x" not in g.ndata
    t = g.to("cpu", non_blocking=True)
    assert t is not g and t.num_nodes() == 3 and t.ndata is not g.ndata and set(t.ndata) == {"h"}
    assert lst(t.batch_num_nodes()) == [7, 9, 11] and lst(t.batch_num_edges()) == [0, 2]
    gd = dgl.graph(([0], [1]), device="cpu")
    assert gd.device == torch.device("cpu")


def test_local_scope_restores_original_dicts():
    g = mk([0, 1], [1, 2], h=torch.zeros(3, 2))
    g.edata["e"] = torch.ones(2)
    nd, ed, h, e = g.ndata, g.edata, g.ndata["h"], g.edata["e"]
    with g.local_scope():
        assert g.ndata is not nd and g.ndata["h"] is h
        g.ndata["h"] = torch.ones(3, 2)                                   # замена ключа
        g.ndata["new"] = torch.ones(3)                                    # новый ключ
        g.edata.update({"_e": torch.zeros(2)})
        del g.edata["e"]
        h.add_(5.0)                                                       # на месте — остаётся
    assert g.ndata is nd and g.edata is ed and set(nd) == {"h"} and g.ndata["h"] is h and g.edata["e"] is e
    assert float(h[0, 0]) == 5.0 and set(ed) == {"e"}
    with g.local_scope():
        with g.local_scope():
            g.ndata["deep"] = h
        assert "deep" not in g.ndata
    assert g.ndata is nd


def test_unknown_attribute_g10():
    g = mk([0], [1])
    with pytest.raises(IcrUnsupported) as ei:
        g.srcdata
    assert isinstance(ei.value, AttributeError) and "srcdata" in str(ei.value)
    assert not hasattr(g, "canonical_etypes") and getattr(g, "apply_nodes", 7) == 7
    with pytest.raises(IcrUnsupportedAttribute):
        g.number_of_edges()
    g.user_attr = 3                                                       # обычный класс: присваивание работает
    assert g.user_attr == 3


# ===================================================================================== L0: функции модуля §6.2 ====
def test_batch_order_offsets_and_counts():
    g1 = mk([0, 1], [1, 0], h=torch.tensor([[1.0], [2.0]]))
    g1.edata["e"] = torch.tensor([10, 11])
    g2 = mk([2, 0, 1], [0, 1, 2], h=torch.tensor([[3.0], [4.0], [5.0]]))
    g2.edata["e"] = torch.tensor([20, 21, 22])
    b = dgl.batch([g1, g2])
    assert lst(b.edges()[0]) == [0, 1, 4, 2, 3] and lst(b.edges()[1]) == [1, 0, 2, 3, 4]
    assert b.num_nodes() == 5 and lst(b.batch_num_nodes()) == [2, 3] and lst(b.batch_num_edges()) == [2, 3]
    assert lst(b.ndata["h"].view(-1)) == [1, 2, 3, 4, 5] and lst(b.edata["e"]) == [10, 11, 20, 21, 22]
    bb = dgl.batch((x for x in [b, g1]))                                  # итерируемое; батч батчей уплощается
    assert lst(bb.batch_num_nodes()) == [2, 3, 2] and lst(bb.batch_num_edges()) == [2, 3, 2]
    assert lst(bb.edges()[0]) == [0, 1, 4, 2, 3, 5, 6] and bb.batch_size == 3
    sub = dgl.batch([g1], ndata=["h"], edata=None)                       # ndata / edata игнорируются
    assert set(sub.ndata) == {"h"} and set(sub.edata) == {"e"}


def test_unbatch_roundtrip():
    g1 = mk([0, 1], [1, 0], h=torch.tensor([[1.0], [2.0]]))
    g2 = mk([2, 0, 1], [0, 1, 2], h=torch.tensor([[3.0], [4.0], [5.0]]))
    parts = dgl.unbatch(dgl.batch([g1, g2]))
    assert len(parts) == 2
    for p, g in zip(parts, (g1, g2)):
        assert p.num_nodes() == g.num_nodes() and lst(p.edges()[0]) == lst(g.edges()[0])
        assert lst(p.edges()[1]) == lst(g.edges()[1]) and torch.equal(p.ndata["h"], g.ndata["h"])
        assert lst(p.batch_num_nodes()) == [g.num_nodes()] and lst(p.batch_num_edges()) == [g.num_edges()]


def test_node_subgraph_mask_vector():
    # 0→1, 1→2, 2→3, 3→0, 1→3, 0→2; оставляем {0, 2, 3}
    g = mk([0, 1, 2, 3, 1, 0], [1, 2, 3, 0, 3, 2], h=torch.arange(4.0).view(4, 1))
    g.edata["e"] = torch.arange(6) * 10
    sg = dgl.node_subgraph(g, torch.tensor([True, False, True, True]))
    assert sg.num_nodes() == 3 and sg.num_edges() == 3
    assert lst(sg.edges()[0]) == [1, 2, 0] and lst(sg.edges()[1]) == [2, 0, 1]   # eid 2, 3, 5 по возрастанию
    assert lst(sg.ndata["_ID"]) == [0, 2, 3] and lst(sg.edata["_ID"]) == [2, 3, 5]
    assert lst(sg.ndata["h"].view(-1)) == [0, 2, 3] and lst(sg.edata["e"]) == [20, 30, 50]
    assert lst(sg.batch_num_nodes()) == [3] and lst(sg.batch_num_edges()) == [3]
    assert sg.ndata["_ID"].dtype == L and sg.edata["_ID"].dtype == L
    # индекс-тензор: порядок как задан; старый _ID перезаписывается; store_ids=False
    sg2 = dgl.node_subgraph(sg, torch.tensor([2, 0], dtype=torch.int32))
    assert lst(sg2.ndata["_ID"]) == [2, 0] and lst(sg2.ndata["h"].view(-1)) == [3, 0]
    assert lst(sg2.edges()[0]) == [0] and lst(sg2.edges()[1]) == [1] and lst(sg2.edata["_ID"]) == [1]  # 2→0
    sg3 = dgl.node_subgraph(g, [True, True, False, False], store_ids=False, relabel_nodes=False, output_device="x")
    assert "_ID" not in sg3.ndata and lst(sg3.edges()[0]) == [0] and lst(sg3.edata["e"]) == [0]
    sg4 = g.subgraph(torch.tensor([True, False, True, True]), store_ids=False)   # параметры по умолчанию
    assert "_ID" in sg4.ndata and lst(sg4.edges()[0]) == lst(sg.edges()[0])


def test_node_subgraph_batch_counts():
    a = mk([0, 1], [1, 2], h=torch.zeros(3, 1))                          # путь 0-1-2
    b = mk([0], [1], h=torch.zeros(2, 1))
    c = mk([0, 1], [1, 0], h=torch.zeros(2, 1))
    bg = dgl.batch([a, b, c])                                             # вершины 0..2 | 3..4 | 5..6
    sg = dgl.node_subgraph(bg, torch.tensor([True, True, False, False, False, True, True]))
    assert lst(sg.batch_num_nodes()) == [2, 0, 2] and lst(sg.batch_num_edges()) == [1, 0, 2]   # нулевой член
    assert sg.batch_size == 3 and sg.batch_num_nodes().dtype == L


def test_reorder_graph_custom_stable():
    # рёбра: 0→1, 2→1, 1→0, 0→2, 2→0; perm [2, 0, 1]: новая i = старая perm[i] → старые 2,0,1 → новые 0,1,2
    g = mk([0, 2, 1, 0, 2], [1, 1, 0, 2, 0], h=torch.tensor([[10.0], [11.0], [12.0]]))
    g.edata["e"] = torch.arange(5)
    bn, be = g.batch_num_nodes(), g.batch_num_edges()
    r = dgl.reorder_graph(g, "custom", permute_config={"nodes_perm": torch.tensor([2, 0, 1])})
    # новые концы по eid: (1→2), (0→2), (2→1), (1→0), (0→1); устойчиво по новому источнику: eid 1, 4, 0, 3, 2
    assert lst(r.edata["_ID"]) == [1, 4, 0, 3, 2] and lst(r.edata["e"]) == [1, 4, 0, 3, 2]
    assert lst(r.edges()[0]) == [0, 0, 1, 1, 2] and lst(r.edges()[1]) == [2, 1, 2, 0, 1]
    assert lst(r.ndata["h"].view(-1)) == [12.0, 10.0, 11.0] and lst(r.ndata["_ID"]) == [2, 0, 1]
    assert r.batch_num_nodes() is bn and r.batch_num_edges() is be and r.num_nodes() == 3
    rd = dgl.reorder_graph(g, "custom", "dst", permute_config={"nodes_perm": [2, 0, 1]})
    assert lst(rd.edata["_ID"]) == [3, 2, 4, 0, 1] and lst(rd.edges()[1]) == [0, 1, 1, 2, 2]
    rn = dgl.reorder_graph(g, "custom", None, store_ids=False, permute_config={"nodes_perm": [2, 0, 1]})
    assert lst(rn.edges()[0]) == [1, 0, 2, 1, 0] and "_ID" not in rn.edata
    ri = dgl.reorder_graph(g)                                             # тождество + сортировка по источнику
    assert lst(ri.edges()[0]) == [0, 0, 1, 2, 2] and lst(ri.edata["_ID"]) == [0, 3, 2, 1, 4]


def test_apply_edges_all_and_subset():
    g = mk([0, 1, 2], [1, 2, 0], h=torch.tensor([[1.0], [2.0], [3.0]]))
    g.edata["w"] = torch.tensor([10.0, 20.0, 30.0])
    seen = {}

    def udf(edges):
        seen["keys"] = sorted(edges.src)
        return {"s": edges.src["h"] + edges.dst["h"], "w2": edges.data["w"] * 2}
    g.apply_edges(udf)
    assert seen["keys"] == ["h"] and lst(g.edata["s"].view(-1)) == [3.0, 5.0, 4.0]
    assert lst(g.edata["w2"]) == [20.0, 40.0, 60.0]
    val = torch.tensor([7.0, 8.0], dtype=torch.float64).view(2, 1)
    g.apply_edges(lambda e: {"x": e.src["h"] * 0 + val[: len(e.data["w"])]}, torch.tensor([2, 0]))
    assert g.edata["x"].dtype == torch.float64 and lst(g.edata["x"].view(-1)) == [8.0, 0.0, 7.0]  # нули + запись
    old = g.edata["w"]
    g.apply_edges(lambda e: {"w": e.data["w"] + torch.tensor([1.5, 2.5], dtype=torch.float64)}, [1, 2])
    assert g.edata["w"] is not old and g.edata["w"].dtype == torch.float32      # приведение к dtype поля
    assert lst(g.edata["w"]) == [10.0, 21.5, 32.5] and lst(old) == [10.0, 20.0, 30.0]   # копия, старое цело


def test_update_all_builtins_vectors():
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    g = mk([0, 1, 2, 2], [1, 2, 0, 1], h=h)
    g.edata["w"] = torch.tensor([1.0, 2.0, 3.0, 4.0])                   # (E,) против (E, F): дополнение справа
    g.edata["x"] = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    g.update_all(fn.copy_u("h", "m"), fn.sum("m", "a"))
    assert lst(g.ndata["a"]) == [[5.0, 6.0], [6.0, 8.0], [3.0, 4.0]] and "m" not in g.edata
    g.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "b"))
    assert lst(g.ndata["b"]) == [[15.0, 18.0], [21.0, 26.0], [6.0, 8.0]]
    g.update_all(fn.u_add_e("h", "x", "m"), fn.sum("m", "c"))
    assert lst(g.ndata["c"]) == [[8.0, 9.0], [11.0, 13.0], [5.0, 6.0]]
    g.update_all(fn.u_mul_v("h", "h", "m"), fn.sum("m", "d"))
    assert lst(g.ndata["d"]) == [[5.0, 12.0], [3 + 15.0, 8 + 24.0], [15.0, 24.0]]
    g.update_all(fn.copy_e("x", "m"), fn.mean("m", "e"))                 # средние; степень 0 → деление на 1
    assert lst(g.ndata["e"]) == [[3.0, 3.0], [2.5, 2.5], [2.0, 2.0]]
    g0 = mk([0], [1], 3, h=h)
    g0.update_all(fn.copy_src("h", "m"), fn.mean("m", "z"))
    assert lst(g0.ndata["z"]) == [[0.0, 0.0], [1.0, 2.0], [0.0, 0.0]]
    i = mk([0, 1], [1, 0], h=torch.tensor([1, 2]))                        # целочисленное сообщение
    i.update_all(fn.copy_u("h", "m"), fn.sum("m", "s"))
    assert i.ndata["s"].dtype == L and lst(i.ndata["s"]) == [2, 1]


def test_function_constructors_signatures():
    assert fn.copy_src is fn.copy_u and fn.copy_edge is fn.copy_e
    for f in (fn.copy_u(u="h", out="m"), fn.copy_u("h", "m"), fn.copy_e(e="x", out="m"),
              fn.u_mul_e(lhs_field="h", rhs_field="w", out="m"), fn.u_add_e("h", "w", "m"),
              fn.u_mul_v(lhs_field="h", rhs_field="h", out="m"), fn.sum(msg="m", out="h"), fn.mean("m", "h"),
              fn.max(msg="m", out="h"), fn.min("m", "h")):
        assert f is not None and "dgl.function" in repr(f)
    for bad in (lambda: fn.copy_u(src="h", out="m"), lambda: fn.copy_u("h"), lambda: fn.sum(m="m", out="h"),
                lambda: fn.u_mul_e("h", "w"), lambda: fn.copy_e(edge="x", out="m")):
        with pytest.raises(TypeError):
            bad()


def test_readout_and_pooling_vectors():
    g = dgl.batch([mk([0], [1], h=torch.tensor([[1.0, 2.0], [3.0, 4.0]])),
                   mk([], [], 0, h=torch.zeros(0, 2)),
                   mk([0], [0], 1, h=torch.tensor([[5.0, 6.0]]))])
    assert lst(dgl.sum_nodes(g, "h")) == [[4.0, 6.0], [0.0, 0.0], [5.0, 6.0]]
    assert lst(dgl.mean_nodes(g, "h")) == [[2.0, 3.0], [0.0, 0.0], [5.0, 6.0]]
    assert lst(dgl.sum_nodes(g, g.ndata["h"] * 2, weight="w")) == [[8.0, 12.0], [0.0, 0.0], [10.0, 12.0]]
    assert lst(dgl.mean_nodes(g, "h", "anything", ntype="_N")) == [[2.0, 3.0], [0.0, 0.0], [5.0, 6.0]]
    avg, sp = dgl.nn.AvgPooling(), dgl.nn.SumPooling()
    assert isinstance(avg, torch.nn.Module) and list(avg.parameters()) == [] and avg.state_dict() == {}
    assert lst(avg(g, g.ndata["h"])) == [[2.0, 3.0], [0.0, 0.0], [5.0, 6.0]]
    assert lst(sp(g, g.ndata["h"])) == [[4.0, 6.0], [0.0, 0.0], [5.0, 6.0]]
    assert dgl.nn.pytorch.AvgPooling is dgl.nn.AvgPooling
    one = dgl.sum_nodes(mk([0], [1], h=torch.tensor([1.0, 2.0])), "h")    # одномерный признак
    assert one.shape == (1,) and float(one) == 3.0
    m1 = dgl.mean_nodes(mk([0], [1], h=torch.tensor([1.0, 2.0])), "h")
    assert m1.shape == (1,) and float(m1) == 1.5


# ================================================================== L0: таблица исключений §6.8 (G B S R A N X) ====
ROWS = {}


def row(rid):
    def deco(f):
        ROWS[rid] = f
        return f
    return deco


@row("G1")
def _g1():
    with pytest.raises(ValueError):
        dgl.graph(([0], [1], [2]))
    with pytest.raises(TypeError):
        dgl.graph(5)


@row("G2")
def _g2():
    with pytest.raises(ValueError):
        dgl.graph(([[0, 1], [2]], [0, 1]))
    with pytest.raises(ValueError):
        dgl.graph((["a"], [0]))
    with pytest.raises(TypeError):
        dgl.graph(("ab", [0]))


@row("G3")
def _g3():
    assert dgl.graph(([0, 5], [1, 2])).num_nodes() == 6 and dgl.graph(([0], [7])).num_nodes() == 8
    assert dgl.graph(([], [])).num_nodes() == 0


@row("G4")
def _g4():
    g = dgl.graph(([0, 1, 4], [1, 4, 0]), num_nodes=3)
    assert g.num_nodes() == 3 and lst(g.batch_num_nodes()) == [3]
    assert lst(g.in_degrees()) == [1, 1, 0, 0, 1]                        # длина max(N, max приёмник + 1)
    g.ndata["h"] = torch.ones(3, 2)
    with pytest.raises(IndexError):                                       # источник 4 ≥ R: сборка
        g.update_all(fn.copy_u("h", "m"), fn.sum("m", "o"))
    g2 = dgl.graph(([0, 1], [1, 4]), num_nodes=3)
    g2.ndata["h"], g2.ndata["v"], g2.edata["x"] = torch.ones(3, 2), torch.ones(3, 2), torch.ones(2, 2)
    with pytest.raises(RuntimeError):                                     # приёмник ≥ N: index_add_
        g2.update_all(fn.copy_u("h", "m"), fn.sum("m", "o"))
    with pytest.raises(RuntimeError):
        g2.update_all(fn.copy_e("x", "m"), fn.sum("m", "o"))
    with pytest.raises(IndexError):                                       # u_mul_v: приёмник ≥ R — сборка
        g2.update_all(fn.u_mul_v("h", "v", "m"), fn.sum("m", "o"))
    g2.ndata["s"], g2.edata["y"] = torch.ones(3), torch.ones(2)          # F-ice-21: одномерное сообщение —
    for f in (fn.copy_u("s", "m"), fn.copy_e("y", "m")):                  # класс ошибки index_add_ — IndexError
        with pytest.raises(IndexError):
            g2.update_all(f, fn.sum("m", "o"))
    with pytest.raises(IndexError):                                       # маска длины N, конец ≥ N
        dgl.node_subgraph(g2, torch.ones(3, dtype=torch.bool))
    assert lst(dgl.sum_nodes(g2, "h")) == [[3.0, 3.0]]
    assert lst(dgl.nn.AvgPooling()(g2, g2.ndata["h"])) == [[1.0, 1.0]]
    with pytest.raises(RuntimeError):                                     # строк признака ≠ N → N2
        dgl.sum_nodes(g2, torch.ones(5, 2))


@row("G5")
def _g5():
    g = dgl.graph(([0, 1, 2], [1, 2]), num_nodes=3)
    assert g.num_edges() == 3 and lst(g.batch_num_edges()) == [3] and lst(g.in_degrees()) == [0, 1, 1]
    g.ndata["h"], g.ndata["s"] = torch.ones(3, 2), torch.ones(3)
    for field in ("h", "s"):                                              # 3 сообщения, 2 приёмника: RuntimeError
        with pytest.raises(RuntimeError) as ei:                           # при любом числе осей (F-ice-21)
            g.update_all(fn.copy_u(field, "m"), fn.sum("m", "o"))
        assert not isinstance(ei.value, IndexError)
    assert dgl.graph(([0, 1], [])).num_nodes() == 2


@row("G6")
def _g6():
    g = dgl.graph(([-1, 0], [1, 2]))
    assert g.num_nodes() == 3
    with pytest.raises(RuntimeError):
        g.out_degrees()
    assert lst(g.in_degrees()) == [0, 1, 1]
    with pytest.raises(RuntimeError):
        dgl.graph(([0, 1], [-1, 2])).in_degrees()
    h = torch.arange(6.0).view(3, 2)
    # copy_e источники не читает: никакое значение источника исключения не даёт
    ge = dgl.graph(([-10, 99], [1, 2]), num_nodes=3)
    ge.edata["x"] = torch.ones(2, 2)
    ge.update_all(fn.copy_e("x", "m"), fn.sum("m", "o"))
    assert lst(ge.ndata["o"]) == [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
    for f in (fn.copy_u("h", "m"), fn.u_mul_e("h", "w", "m"), fn.u_add_e("h", "w", "m"), fn.u_mul_v("h", "h", "m")):
        g = dgl.graph(([-1, 0], [1, 2]), num_nodes=3)                       # источник в [−R, 0): строка с конца
        g.ndata["h"], g.edata["w"] = h, torch.ones(2, 2)
        g.update_all(f, fn.sum("m", "o"))
        assert g.ndata["o"].shape == (3, 2)
        g = dgl.graph(([-4, 0], [1, 2]), num_nodes=3)                       # источник < −R
        g.ndata["h"], g.edata["w"] = h, torch.ones(2, 2)
        with pytest.raises(IndexError):
            g.update_all(f, fn.sum("m", "o"))
    gc = dgl.graph(([-1, 0], [1, 2]), num_nodes=3)
    gc.ndata["h"] = h
    gc.update_all(fn.copy_u("h", "m"), fn.sum("m", "o"))
    assert lst(gc.ndata["o"]) == [[0.0, 0.0], [4.0, 5.0], [0.0, 1.0]]
    for f in (fn.copy_u("h", "m"), fn.u_mul_e("h", "w", "m"), fn.u_add_e("h", "w", "m"), fn.copy_e("w", "m")):
        g = dgl.graph(([0, 1], [-1, 2]), num_nodes=3)                       # отрицательный приёмник → index_add_
        g.ndata["h"], g.edata["w"] = h, torch.ones(2, 2)
        with pytest.raises(RuntimeError):
            g.update_all(f, fn.sum("m", "o"))
        g.ndata["h"], g.edata["w"] = torch.arange(3.0), torch.ones(2)      # одномерное сообщение: IndexError
        with pytest.raises(IndexError):                                   # (F-ice-21)
            g.update_all(f, fn.sum("m", "o"))
    for dst, exc in ((-1, RuntimeError), (-4, IndexError)):               # u_mul_v: < −R — сборка по приёмнику
        g = dgl.graph(([0, 1], [dst, 2]), num_nodes=3)
        g.ndata["h"] = h
        with pytest.raises(exc):
            g.update_all(fn.u_mul_v("h", "h", "m"), fn.sum("m", "o"))


@row("G7")
def _g7():
    g = dgl.graph(([0.7, 1.9], [1.2, 0.1]))
    assert lst(g.edges()[0]) == [0, 1] and lst(g.edges()[1]) == [1, 0] and g.num_nodes() == 2


@row("G8")
def _g8():
    g = mk([0], [1])
    g.set_batch_num_nodes([5, -3, 0.5])
    g.set_batch_num_edges(np.array([9]))
    assert lst(g.batch_num_nodes()) == [5, -3, 0] and lst(g.batch_num_edges()) == [9]
    with pytest.raises((TypeError, ValueError)):
        g.set_batch_num_nodes("ab")
    with pytest.raises((TypeError, ValueError)):
        g.set_batch_num_edges([[1, 2], [3]])


@row("G9")
def _g9():
    g = mk([0], [1], h=torch.zeros(2))
    nd = g.ndata
    with pytest.raises(ZeroDivisionError):
        with g.local_scope():
            g.ndata["tmp"] = torch.ones(2)
            1 / 0
    assert g.ndata is nd and "tmp" not in nd


@row("G10")
def _g10():
    g = mk([0], [1])
    for name in ("srcdata", "dstdata", "nodes", "apply_nodes", "number_of_edges", "canonical_etypes", "long"):
        with pytest.raises(AttributeError) as ei:
            getattr(g, name)
        assert isinstance(ei.value, IcrUnsupported) and name in str(ei.value)
        assert not hasattr(g, name)


@row("B1")
def _b1():
    with pytest.raises(IndexError):
        dgl.batch([])
    with pytest.raises(IndexError):
        dgl.batch(iter(()))


@row("B2")
def _b2():
    g1, g2 = mk([0], [1], h=torch.zeros(2)), mk([0], [1])
    with pytest.raises(KeyError):
        dgl.batch([g1, g2])
    g1.edata["e"] = torch.zeros(1)
    with pytest.raises(KeyError):
        dgl.batch([g1, mk([0], [1], h=torch.zeros(2))])


@row("B3")
def _b3():
    g1, g2 = mk([0], [1]), mk([0], [1], h=torch.zeros(2))
    g2.edata["e"] = torch.zeros(1)
    b = dgl.batch([g1, g2])
    assert b.ndata == {} and b.edata == {} and b.num_nodes() == 4


@row("B4")
def _b4():
    with pytest.raises(RuntimeError):
        dgl.batch([mk([0], [1], h=torch.zeros(2, 3)), mk([0], [1], h=torch.zeros(2, 4))])


@row("B5")
def _b5():
    b = dgl.batch([mk([0], [1], h=torch.zeros(2)), mk([0], [1], h=torch.zeros(2, dtype=torch.float64))])
    assert b.ndata["h"].dtype == torch.float64


@row("B6")
def _b6():
    b = dgl.batch([mk([0], [1]), mk([], [], 0), mk([], [], 2)])
    assert lst(b.batch_num_nodes()) == [2, 0, 2] and lst(b.batch_num_edges()) == [1, 0, 0] and b.num_nodes() == 4


@row("B7")
def _b7():
    meta = dgl.graph((torch.tensor([0], device="meta"), torch.tensor([1], device="meta")), num_nodes=2)
    with pytest.raises(RuntimeError):                                     # устройства различны (на CUDA — так же)
        dgl.batch([mk([0], [1]), meta])


@row("S1")
def _s1():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2))
    g.edata["e"] = torch.ones(2)
    sg = dgl.node_subgraph(g, torch.zeros(3, dtype=torch.bool))
    assert sg.num_nodes() == 0 and sg.num_edges() == 0 and sg.ndata["h"].shape == (0, 2)
    assert sg.ndata["_ID"].dtype == L and sg.ndata["_ID"].numel() == 0 and sg.edata["_ID"].numel() == 0
    assert lst(sg.batch_num_nodes()) == [0] and lst(sg.batch_num_edges()) == [0]
    b = dgl.batch([g, g])
    sb = dgl.node_subgraph(b, torch.zeros(6, dtype=torch.bool))
    assert lst(sb.batch_num_nodes()) == [0, 0] and lst(sb.batch_num_edges()) == [0, 0]


@row("S2")
def _s2():
    g = mk([0, 1], [1, 2])
    for bad in ([3], [-4]):
        with pytest.raises(IndexError):
            dgl.node_subgraph(g, torch.tensor(bad))


@row("S3")
def _s3():
    g = mk([0, 2, 0], [2, 0, 1], h=torch.tensor([[10.0], [11.0], [12.0]]))
    sg = dgl.node_subgraph(g, torch.tensor([-1, 0]))                       # вершины 2, 0
    assert lst(sg.ndata["_ID"]) == [-1, 0] and lst(sg.ndata["h"].view(-1)) == [12.0, 10.0]
    assert lst(sg.edges()[0]) == [1, 0] and lst(sg.edges()[1]) == [0, 1] and lst(sg.edata["_ID"]) == [0, 1]


@row("S4")
def _s4():
    g = mk([0, 2], [1, 0], 4)
    with pytest.raises(IndexError):                                       # маска короче, конец 2 ≥ 2
        dgl.node_subgraph(g, torch.tensor([True, True]))
    gs = mk([0], [1], 4)
    assert dgl.node_subgraph(gs, torch.tensor([True, True])).num_edges() == 1     # концы в пределах маски
    with pytest.raises(IndexError):                                       # маска длиннее, True за N
        dgl.node_subgraph(gs, torch.tensor([True, False, False, False, True]))
    assert dgl.node_subgraph(gs, torch.tensor([True, True, False, False, False])).num_nodes() == 2


@row("S5")
def _s5():
    g = mk([0, 2], [1, 3], 4)
    g.set_batch_num_nodes([1, 1])                                         # сумма 2 ≠ N = 4
    g.set_batch_num_edges([1, 1])
    sg = dgl.node_subgraph(g, torch.tensor([True, True, False, False]))
    assert lst(sg.batch_num_nodes()) == [1, 1] and lst(sg.batch_num_edges()) == [1, 0]
    with pytest.raises(IndexError):
        dgl.node_subgraph(g, torch.tensor([False, False, True, True]))


@row("S6")
def _s6():
    sg = dgl.node_subgraph(mk([0, 1], [1, 2]), torch.tensor([0, 0, 1]))
    assert sg.num_nodes() == 3


@row("S7")
def _s7():
    if not torch.cuda.is_available():
        pytest.skip("нет CUDA: на Kaggle S7 покрывает icr.selfcheck('cuda') (device_rules)")
    g = mk([0, 1], [1, 2], h=torch.ones(3, 1))
    sg = g.subgraph(torch.tensor([True, True, False], device="cuda"))
    assert sg.device == torch.device("cpu") and sg.ndata["h"].device == torch.device("cpu")
    assert lst(sg.edges()[0]) == [0]


@row("R1")
def _r1():
    with pytest.raises(NotImplementedError) as ei:
        dgl.reorder_graph(mk([0], [1]), "rcmk")
    assert isinstance(ei.value, IcrUnsupported)


@row("R2")
def _r2():
    with pytest.raises(TypeError):
        dgl.reorder_graph(mk([0], [1]), "custom")
    with pytest.raises(KeyError):
        dgl.reorder_graph(mk([0], [1]), "custom", permute_config={})


@row("R3")
def _r3():
    g = mk([0, 1], [1, 2], 4, h=torch.arange(4.0))
    r = dgl.reorder_graph(g, "custom", permute_config={"nodes_perm": [2, 0, 1]})
    assert r.num_nodes() == 4 and r.ndata["h"].shape == (3,) and lst(r.ndata["h"]) == [2.0, 0.0, 1.0]
    with pytest.raises(IndexError):                                       # значение вне [−P, P)
        dgl.reorder_graph(g, "custom", permute_config={"nodes_perm": [3, 0, 1]})
    with pytest.raises(IndexError):                                       # конец ребра 3 ≥ P
        dgl.reorder_graph(mk([0, 3], [1, 2], 4), "custom", permute_config={"nodes_perm": [2, 0, 1]})


@row("R4")
def _r4():
    r = dgl.reorder_graph(mk([0, 1], [1, 2]), "custom", permute_config={"nodes_perm": [0, 0, 1]})
    assert r.num_nodes() == 3


@row("R5")
def _r5():
    with pytest.raises(NotImplementedError) as ei:
        dgl.reorder_graph(mk([0], [1]), "custom", "bogus", permute_config={"nodes_perm": [1, 0]})
    assert isinstance(ei.value, IcrUnsupported)
    with pytest.raises(NotImplementedError):
        dgl.reorder_graph(mk([0], [1]), None, "weight")
    with pytest.raises(IndexError):                                       # R3 раньше R5
        dgl.reorder_graph(mk([0], [1]), "custom", "bogus", permute_config={"nodes_perm": [5, 0]})
    with pytest.raises(TypeError):                                        # R2 раньше R5
        dgl.reorder_graph(mk([0], [1]), "custom", "bogus")


@row("R6")
def _r6():
    e = mk([], [], 0)
    assert dgl.reorder_graph(e).num_nodes() == 0
    assert dgl.reorder_graph(e, "custom", permute_config={"nodes_perm": []}).num_edges() == 0


@row("A1")
def _a1():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2))
    g.edata["w"] = torch.ones(2)
    with pytest.raises(AttributeError):
        g.apply_edges(lambda e: [("x", e.data["w"])])
    g.ndata["short"] = torch.ones(1, 2)                                   # поле короче концов: не читается
    g.apply_edges(lambda e: {"x": e.data["w"] * 3})
    assert lst(g.edata["x"]) == [3.0, 3.0]
    with pytest.raises(IndexError):                                       # чтение — внутри пользовательской функции
        g.apply_edges(lambda e: {"y": e.src["short"]})
    with pytest.raises(ValueError):
        g.apply_edges(lambda e: (_ for _ in ()).throw(ValueError("udf")))


@row("A2")
def _a2():
    g = mk([0, 1], [1, 2])
    with pytest.raises(IndexError):
        g.apply_edges(lambda e: {"x": torch.ones(1, 2)}, torch.tensor([5]))


@row("A3")
def _a3():
    g = mk([0, 1, 2], [1, 2, 0])
    with pytest.raises(RuntimeError):
        g.apply_edges(lambda e: {"x": torch.ones(3, 2)}, torch.tensor([0, 1]))
    g.apply_edges(lambda e: {"x": torch.tensor([[4.0, 5.0]])}, torch.tensor([0, 2]))   # одна строка — трансляция
    assert lst(g.edata["x"]) == [[4.0, 5.0], [0.0, 0.0], [4.0, 5.0]]


@row("A4")
def _a4():
    g = mk([0, 1], [1, 2])
    g.edata["x"] = torch.zeros(2, 2)
    with pytest.raises(RuntimeError):
        g.apply_edges(lambda e: {"x": torch.ones(1, 3)}, torch.tensor([0]))


@row("A5")
def _a5():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2))
    for f in (fn.copy_u("nope", "m"), fn.copy_e("nope", "m"), fn.u_mul_e("h", "nope", "m"),
              fn.u_mul_v("h", "nope", "m"), fn.u_add_e("nope", "h", "m")):
        with pytest.raises(KeyError):
            g.update_all(f, fn.sum("m", "o"))


@row("A6")
def _a6():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 3), v=torch.ones(3, 2))
    g.edata["w"] = torch.ones(2, 2)
    for f in (fn.u_mul_e("h", "w", "m"), fn.u_add_e("h", "w", "m"), fn.u_mul_v("h", "v", "m")):
        with pytest.raises(RuntimeError):
            g.update_all(f, fn.sum("m", "o"))


@row("A7")
def _a7():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2), v=torch.ones(3, 3))
    for red in (fn.max("m", "o"), fn.min("m", "o")):
        with pytest.raises(NotImplementedError) as ei:
            g.update_all(fn.copy_u("h", "m"), red)
        assert isinstance(ei.value, IcrNotImplemented) and "o" not in g.ndata
        with pytest.raises(KeyError):                                     # A5 раньше
            g.update_all(fn.copy_u("nope", "m"), red)
        with pytest.raises(RuntimeError) as ei:                           # A6 раньше
            g.update_all(fn.u_mul_v("h", "v", "m"), red)
        assert not isinstance(ei.value, NotImplementedError)
        gi = dgl.graph(([0, 5], [1, 2]), num_nodes=3)                       # IndexError сборки раньше
        gi.ndata["h"] = torch.ones(3, 2)
        with pytest.raises(IndexError):
            gi.update_all(fn.copy_u("h", "m"), red)
        gr = dgl.graph(([0, 1], [1, 9]), num_nodes=3)                       # RuntimeError свёртки — нет
        gr.ndata["h"] = torch.ones(3, 2)
        with pytest.raises(NotImplementedError):
            gr.update_all(fn.copy_u("h", "m"), red)


@row("A8")
def _a8():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2))
    with pytest.raises(NotImplementedError) as ei:
        g.update_all(fn.copy_u("h", "m"), fn.sum("m", "o"), lambda nodes: {"z": nodes})
    assert isinstance(ei.value, IcrNotImplemented)
    assert lst(g.ndata["o"]) == [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]   # записано до исключения


@row("A9")
def _a9():
    h = torch.ones(3, 2)

    def run(src, dst, f):
        g = dgl.graph((src, dst), num_nodes=3)
        g.ndata["h"], g.edata["w"] = h, torch.ones(len(src), 2)
        g.update_all(f, fn.sum("m", "o"))
        return g
    for d in (3, -1):
        with pytest.raises(RuntimeError):
            run([0, 1], [1, d], fn.copy_e("w", "m"))
        for f in (fn.copy_u("h", "m"), fn.u_mul_e("h", "w", "m"), fn.u_add_e("h", "w", "m")):
            with pytest.raises(RuntimeError) as ei:
                run([0, 1], [1, d], f)
            assert not isinstance(ei.value, IndexError)
        # F-ice-21: класс ошибки index_add_ — по числу осей сообщения; одномерное (поле формы (·,)) → IndexError
        g1 = dgl.graph(([0, 1], [1, d]), num_nodes=3)
        g1.ndata["s"], g1.edata["y"] = torch.ones(3), torch.ones(2)
        for f in (fn.copy_u("s", "m"), fn.copy_e("y", "m"), fn.u_mul_e("s", "y", "m"), fn.u_add_e("s", "y", "m")):
            with pytest.raises(IndexError):
                g1.update_all(f, fn.sum("m", "o"))
    with pytest.raises(IndexError):
        run([0, 1], [1, 3], fn.u_mul_v("h", "h", "m"))
    with pytest.raises(RuntimeError):
        run([0, 1], [1, -2], fn.u_mul_v("h", "h", "m"))
    assert run([-3, 1], [1, 2], fn.u_mul_e("h", "w", "m")).ndata["o"].shape == (3, 2)
    with pytest.raises(NotImplementedError):                              # при max — раньше A7
        g = dgl.graph(([0, 1], [1, 3]), num_nodes=3)
        g.ndata["h"] = h
        g.update_all(fn.copy_u("h", "m"), fn.max("m", "o"))


@row("A10")
def _a10():
    g = mk([], [], 3, h=torch.ones(3, 2))
    g.update_all(fn.copy_u("h", "m"), fn.sum("m", "s"))
    g.update_all(fn.copy_u("h", "m"), fn.mean("m", "a"))
    assert lst(g.ndata["s"]) == [[0.0, 0.0]] * 3 and lst(g.ndata["a"]) == [[0.0, 0.0]] * 3
    with pytest.raises(KeyError):
        g.update_all(fn.copy_e("x", "m"), fn.sum("m", "o"))
    g.edata["x"] = torch.ones(0, 4)
    g.update_all(fn.copy_e("x", "m"), fn.sum("m", "o"))
    assert g.ndata["o"].shape == (3, 4) and float(g.ndata["o"].abs().sum()) == 0.0


@row("A11")
def _a11():
    g = mk([0, 1], [1, 2], h=torch.ones(3, 2))
    for x in (torch.ones(3, 2), torch.ones(3)):                           # при любом числе осей (F-ice-21)
        g.edata["x"] = x
        with pytest.raises(RuntimeError) as ei:
            g.update_all(fn.copy_e("x", "m"), fn.sum("m", "o"))
        assert not isinstance(ei.value, IndexError)


@row("N1")
def _n1():
    g = mk([], [], 0, h=torch.zeros(0, 3))
    for f in (dgl.sum_nodes, dgl.mean_nodes):
        out = f(g, "h")
        assert out.shape == (1, 3) and float(out.abs().sum()) == 0.0
    assert dgl.nn.AvgPooling()(g, g.ndata["h"]).shape == (1, 3)


@row("N2")
def _n2():
    g = mk([0], [1], h=torch.ones(2, 2))
    for f in (dgl.sum_nodes, dgl.mean_nodes):
        for x in (torch.ones(3, 2), torch.ones(3)):                       # при любом числе осей (F-ice-21)
            with pytest.raises(RuntimeError) as ei:
                f(g, x)
            assert not isinstance(ei.value, IndexError)
    with pytest.raises(RuntimeError):
        dgl.nn.AvgPooling()(g, torch.ones(1, 2))


@row("N3")
def _n3():
    g = mk([0], [1], h=torch.ones(2, 2))
    g.set_batch_num_nodes([3, -1])
    with pytest.raises(RuntimeError):
        dgl.sum_nodes(g, "h")


@row("N4")
def _n4():
    with pytest.raises(KeyError):
        dgl.sum_nodes(mk([0], [1]), "h")
    with pytest.raises(KeyError):
        dgl.mean_nodes(mk([0], [1]), "h")


@row("N5")
def _n5():
    g = mk([], [], 0)
    g.set_batch_num_nodes([])
    assert dgl.sum_nodes(g, torch.zeros(0, 2)).shape == (0, 2)
    assert dgl.mean_nodes(g, torch.zeros(0, 2)).shape == (0, 2)


@row("N6")
def _n6():
    g = mk([0], [1], h=torch.tensor([[1.0], [3.0]]))
    for w in (None, "h", torch.zeros(2, 1), object()):
        assert lst(dgl.sum_nodes(g, "h", w)) == [[4.0]] and lst(dgl.mean_nodes(g, "h", weight=w)) == [[2.0]]


@row("X1")
def _x1():
    with pytest.raises(NotImplementedError) as ei:
        dgl.nn.GraphConv(4, 4, allow_zero_in_degree=True)
    assert isinstance(ei.value, IcrNotImplemented)


@row("X2")
def _x2():
    f = dgl.backend.pytorch.pad_packed_tensor
    for args in ((torch.ones(3, 2), torch.tensor([1, 2]), 0), (torch.ones(3, 2), [1, 2], 0.0, 4),
                 (torch.ones(5, 2), torch.tensor([1, 2]), 0)):
        with pytest.raises(IcrUnsupported):
            f(*args)
    for args in ((torch.ones(3, 2), [1, 2]), (torch.ones(3, 2), [1, 2], 0, 4, 5)):
        with pytest.raises(TypeError):
            f(*args)


@row("X3")
def _x3():
    with pytest.raises(IcrUnsupported):
        dgl.backend.pytorch.pack_padded_tensor(torch.ones(2, 3, 1), torch.tensor([1, 2, 3]))
    with pytest.raises(IcrUnsupported):
        dgl.backend.pytorch.pack_padded_tensor(torch.ones(2, 3, 1), torch.tensor([1, 2]))


@row("X4")
def _x4():
    with pytest.raises(IcrUnsupported):
        dgl.rand_graph(3, 4)


@row("X5")
def _x5():
    with pytest.raises(IcrUnsupported):
        dgl.nn.GlobalAttentionPooling(torch.nn.Linear(4, 1))
    with pytest.raises(IcrUnsupported):
        dgl.nn.pytorch.GlobalAttentionPooling(torch.nn.Linear(4, 1))


def spec_rows(groups):
    """Номера строк таблицы §6.8 (между заголовками 6.8 и 6.9) из групп groups."""
    text = SPEC.read_text(encoding="utf-8")
    sec = text[text.index("### 6.8"):text.index("### 6.9")]
    return {m.group(1) for m in re.finditer(r"^\| ([A-Z]\d+) ?★? \|", sec, re.M) if m.group(1)[0] in groups}


def test_raise_table_rows_complete():
    want = spec_rows("GBSRANX")
    assert len(want) == 10 + 7 + 7 + 6 + 11 + 6 + 5 and set(ROWS) == want


@pytest.mark.parametrize("rid", sorted(ROWS, key=lambda r: (r[0], int(r[1:]))))
def test_raise_table(rid):
    ROWS[rid]()


# ======================================================================== L1: эталоны float64 и функции вендора ====
def _rand_graph(n, e, f, seed, dtype=torch.float32):
    gen = torch.Generator().manual_seed(seed)
    src = torch.randint(0, n, (e,), generator=gen)
    dst = torch.randint(0, n, (e,), generator=gen)
    g = dgl.graph((src, dst), num_nodes=n)
    g.ndata["h"] = torch.randn(n, f, generator=gen, dtype=dtype)
    g.edata["w"] = torch.randn(e, generator=gen, dtype=dtype)
    return g


@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 2e-5), (torch.float64, 1e-12)])
def test_segment_sum_mean_float64_reference(dtype, rtol):
    g = _rand_graph(40, 300, 5, 0, dtype)
    src, dst = (x.numpy() for x in g.edges())
    h, w = g.ndata["h"].double().numpy(), g.edata["w"].double().numpy()
    ref_sum, deg = np.zeros((40, 5)), np.zeros(40)
    for s, d, ww in zip(src, dst, w):
        ref_sum[d] += h[s] * ww
        deg[d] += 1
    g.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "s"))
    g.update_all(fn.u_mul_e("h", "w", "m"), fn.mean("m", "a"))
    assert g.ndata["s"].dtype == dtype
    np.testing.assert_allclose(g.ndata["s"].double().numpy(), ref_sum, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(g.ndata["a"].double().numpy(), ref_sum / np.maximum(deg, 1)[:, None], rtol=rtol,
                               atol=rtol)
    sizes = [7, 0, 13, 20]
    g.set_batch_num_nodes(sizes)
    seg = np.repeat(np.arange(4), sizes)
    ref = np.zeros((4, 5))
    for i, s in enumerate(seg):
        ref[s] += h[i]
    np.testing.assert_allclose(dgl.sum_nodes(g, "h").double().numpy(), ref, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(dgl.mean_nodes(g, "h").double().numpy(), ref / np.maximum(sizes, 1)[:, None],
                               rtol=rtol, atol=rtol)


def parse(path):
    """AST файла вендора (SyntaxWarning от его строк с «\\.» — не наши)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(path.read_text(encoding="utf-8"))


def _vendor_ns(names, path):
    """Функции вендора names из файла path, исполненные в пространстве с нашими dgl / torch_scatter (без импорта
    ms_pred и без sys.modules)."""
    common = SimpleNamespace(CHEM_ELEMENT_NUM=2, MAX_H=3, ELEMENT_GROUP_DIM=0, element_to_ind={"H": 1})
    ns = {"torch": torch, "dgl": dgl, "fn": fn, "torch_scatter": TS, "np": np, "math": math, "DGLGraph": dgl.DGLGraph,
          "Tuple": Tuple, "List": List, "common": common, "_TORCH_SP_SUPPORT": True}
    tree = parse(path)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in body) == sorted(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _mol(src, dst, n, etype=None):
    """Молекулярный граф как у dag_data.dgl_featurize: прямые рёбра, затем обратные; h, n_id, e, e_ind."""
    s, d = torch.tensor(src + dst), torch.tensor(dst + src)
    g = dgl.graph(data=(s, d), num_nodes=n)
    et = torch.tensor((etype or [1] * len(src)) * 2)
    g.ndata["h"] = torch.arange(n * 3, dtype=torch.float32).view(n, 3) / 7.0
    g.ndata["n_id"] = torch.arange(n, dtype=torch.long)
    g.edata["e"] = torch.nn.functional.one_hot(et, 4).float()
    g.edata["e_ind"] = et.long()
    return g


def test_vendor_batch_remove_single_atoms_on_dglsub():
    ns = _vendor_ns(["connected_components", "batch_remove_single_atoms", "slice_batched_graph"],
                    VEN / "nn_utils" / "dgl_graph_ops.py")
    chain = _mol([0, 1, 2, 3], [1, 2, 3, 4], 5)                           # 0-1-2-3-4
    ring = _mol([0, 1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 0, 6], 7, [1, 2, 1, 2, 1, 2, 1])  # кольцо + ветвь 6 у 0
    fb = dgl.batch([chain, ring])
    batch_idx, sel_idx = torch.tensor([0, 1, 0]), torch.tensor([2, 3, 1])
    subg, broken, info = ns["batch_remove_single_atoms"](fb, batch_idx, sel_idx, {"job": torch.tensor([10, 11, 12])})
    bn, be = lst(subg.batch_num_nodes()), lst(subg.batch_num_edges())
    assert sum(bn) == subg.num_nodes() and sum(be) == subg.num_edges()
    frags, off = [], 0
    for n in bn:
        frags.append(sorted(lst(subg.ndata["n_id"][off:off + n])))
        off += n
    assert frags == [[0, 1], [3, 4], [0, 1, 2, 4, 5, 6], [2, 3, 4]]     # компоненты по возрастанию мин. вершины
    owner = torch.repeat_interleave(torch.arange(len(bn)), torch.tensor(bn))
    s, d = subg.edges()
    assert torch.equal(owner[s], owner[d])                                # рёбра — внутри фрагментов
    eo = torch.repeat_interleave(torch.arange(len(be)), torch.tensor(be))
    assert torch.equal(eo, owner[s])                                      # блоки рёбер по BE
    assert lst(info["job"]) == [10, 10, 11, 12] and lst(broken) == [1.0, 1.0, 3.0, 1.0]   # кольцо: (1+2)·2/2


def test_vendor_mask_subgraph_and_hash_on_dglsub():
    ns = _vendor_ns(["batched_mask_subgraph", "msg_passing_frag_graph_hash", "frag_to_form_vec"],
                    VEN / "nn_utils" / "dgl_graph_ops.py")
    g = dgl.batch([_mol([0, 1, 2], [1, 2, 3], 4), _mol([0, 1], [1, 2], 3, [2, 3])])
    mask = torch.tensor([True, True, True, False, False, True, True])
    sg = ns["batched_mask_subgraph"](g, mask, torch.tensor([3, 2]))
    assert lst(sg.batch_num_nodes()) == [3, 2] and lst(sg.batch_num_edges()) == [4, 2]
    hsh = ns["msg_passing_frag_graph_hash"](sg)
    assert set(sg.ndata) == {"h", "n_id", "_ID"} and set(sg.edata) == {"e", "e_ind", "_ID"}
    src, dst = (x.numpy() for x in sg.edges())
    h, w = sg.ndata["h"].double().numpy(), sg.edata["e_ind"].double().numpy()
    node = np.zeros_like(h)
    for s, d, ww in zip(src, dst, w):
        node[d] += h[s] * ww
    ref = np.stack([node[:3].sum(0), node[3:].sum(0)])
    np.testing.assert_allclose(hsh.double().numpy(), ref, rtol=1e-6)
    form = ns["frag_to_form_vec"](sg, True, False)
    hh = sg.ndata["h"]
    want = torch.stack([hh[:3, :2].sum(0), hh[3:, :2].sum(0)])
    nh = (hh[:, 2:5] * torch.arange(3)).sum(1)
    want[:, 1] = torch.stack([nh[:3].sum(), nh[3:].sum()])
    assert torch.allclose(form, want) and set(sg.ndata) == {"h", "n_id", "_ID"}


def test_vendor_random_walk_pe_on_dglsub():
    ns = _vendor_ns(["random_walk_pe"], VEN / "nn_utils" / "nn_utils.py")
    g = dgl.batch([_mol([0, 1, 2, 0], [1, 2, 3, 2], 4, [1, 2, 1, 3]), _mol([0], [1], 2, [2])])
    pe = ns["random_walk_pe"](g, 5, eweight_name="e_ind")
    src, dst = (x.numpy() for x in g.edges())
    val = g.edata["e_ind"].double().numpy()
    tot = np.zeros(g.num_nodes())
    np.add.at(tot, src, val)
    adj = np.zeros((g.num_nodes(),) * 2)
    adj[src, dst] = val / (tot[src] + 1e-30)
    ref, out = [], adj.copy()
    for _ in range(5):
        ref.append(np.diag(out))
        out = out @ adj
    assert pe.shape == (6, 5) and pe.dtype == torch.float32
    np.testing.assert_allclose(pe.double().numpy(), np.stack(ref, -1), rtol=1e-5, atol=1e-7)


GGC_CHECK = r'''
import importlib.util, sys, torch
from casmi.icr import dglsub
mods = dglsub.build()
sys.modules.update(mods)
spec = importlib.util.spec_from_file_location("ven_dgl_modules", sys.argv[1])
ven = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ven)
dgl = mods["dgl"]
torch.manual_seed(0)
conv = ven.GatedGraphConv(5, 8, 3, 4).eval()
n, e = 9, 40
src, dst = torch.randint(0, n, (e,)), torch.randint(0, n, (e,))
et = torch.randint(0, 4, (e,))
et[et == 2] = 1                                                           # пустой тип
g = dgl.graph((src, dst), num_nodes=n)
x = torch.randn(n, 5)
with torch.no_grad():
    out = conv(g, x, et)
    feat = torch.cat([x, x.new_zeros((n, 3))], -1)                          # §3.2, шаги 1–7
    for _ in range(3):
        msg = feat.new_zeros((e, 8))
        for i in range(4):
            pos = torch.nonzero(et == i, as_tuple=False).view(-1)
            if len(pos):
                msg[pos] = conv.linears[i](feat[src[pos]])
        agg = feat.new_zeros((n, 8))
        agg.index_add_(0, dst, msg)
        feat = conv.gru(agg, feat)
assert torch.equal(out, feat), float((out - feat).abs().max())
assert not g.ndata and not g.edata                                        # local_scope вендора
print("OK")
'''


def test_l1_vendor_ggc_forward_on_dglsub_subprocess():
    """Спец. §3.2: GatedGraphConv.forward вендора (без замены) на нашем dglsub — apply_edges по подмножествам типов и
    update_all(copy_e, sum) — побитно равен шагам 1–7 замены (Linear на собранных строках, запись в нули (E, F),
    index_add_ по приёмникам, GRU). Импорт dgl_modules вендора требует dgl в sys.modules → отдельный процесс."""
    r = subprocess.run([sys.executable, "-c", GGC_CHECK, str(VEN / "nn_utils" / "dgl_modules.py")],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr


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
        snap = out.clone() if name in ("new_zeros", "new_full", "full") else None   # накопитель до записи
        self.ops.append((name, args, kwargs, out, snap))
        return out

    def only(self, *names):
        return [o for o in self.ops if o[0] in names]


FLOAT_OPS = ("new_zeros", "new_full", "index_add_", "scatter_add_", "scatter_reduce", "index_put_", "div", "mul",
             "add", "exp", "sub", "clamp", "_to_copy", "clone", "gather")


def _same(a, b):
    return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.data_ptr() == b.data_ptr()


def test_l2_m3_update_all_u_mul_e_sum():
    g = _rand_graph(6, 9, 4, 1)
    with Trace() as t:
        g.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "o"))
    ops = t.only(*FLOAT_OPS)
    assert [o[0] for o in ops] == ["mul", "new_zeros", "index_add_"]
    mul, nz, ia = ops
    assert tuple(mul[1][0].shape) == (9, 4) and tuple(mul[1][1].shape) == (9, 1)      # дополнение справа
    assert list(nz[1][1]) == [6, 4] and nz[3].dtype == torch.float32 and float(nz[4].abs().sum()) == 0
    assert _same(ia[1][0], nz[3]) and ia[1][1] == 0 and _same(ia[1][2], g.edges()[1]) and _same(ia[1][3], mul[3])
    assert len(ia[1]) == 4 and not ia[2]                                  # без alpha
    assert _same(g.ndata["o"], nz[3])


def test_l2_m4_update_all_mean():
    g = _rand_graph(6, 9, 4, 2)
    with Trace() as t:
        g.update_all(fn.copy_u("h", "m"), fn.mean("m", "o"))
    ops = t.only(*FLOAT_OPS, "bincount")
    assert [o[0] for o in ops] == ["new_zeros", "index_add_", "bincount", "clamp", "_to_copy", "div"]
    nz, ia, bc, cl, tc, dv = ops
    assert _same(ia[1][0], nz[3]) and ia[1][1] == 0 and _same(bc[1][0], g.edges()[1]) and bc[1][2] == 6
    assert cl[1][1] == 1 and tc[2]["dtype"] == torch.float32
    assert _same(dv[1][0], nz[3]) and tuple(dv[1][1].shape) == (6, 1)


@pytest.mark.parametrize("pool", ["sum_nodes", "SumPooling", "mean_nodes", "AvgPooling"])
def test_l2_m5_m6_readout(pool):
    g = dgl.batch([_rand_graph(3, 4, 4, 3), _rand_graph(5, 7, 4, 4), _rand_graph(2, 1, 4, 5)])
    x = g.ndata["h"]
    call = {"sum_nodes": lambda: dgl.sum_nodes(g, "h"), "mean_nodes": lambda: dgl.mean_nodes(g, "h"),
            "SumPooling": lambda: dgl.nn.SumPooling()(g, x), "AvgPooling": lambda: dgl.nn.AvgPooling()(g, x)}[pool]
    with Trace() as t:
        out = call()
    ops = t.only(*FLOAT_OPS)
    mean = pool in ("mean_nodes", "AvgPooling")
    assert [o[0] for o in ops] == ["new_zeros", "index_add_"] + (["clamp", "_to_copy", "div"] if mean else [])
    nz, ia = ops[:2]
    assert list(nz[1][1]) == [3, 4] and nz[3].dtype == x.dtype and _same(ia[1][0], nz[3]) and ia[1][1] == 0
    assert lst(ia[1][2]) == [0] * 3 + [1] * 5 + [2] * 2 and _same(ia[1][3], x)
    if mean:
        cl, tc, dv = ops[2:]
        assert _same(cl[1][0], g.batch_num_nodes()) and cl[1][1] == 1 and tc[2]["dtype"] == x.dtype
        assert tuple(dv[1][1].shape) == (3, 1) and _same(dv[1][0], nz[3]) and _same(out, dv[3])
    else:
        assert _same(out, nz[3])


def test_l2_subset_apply_edges_and_copy_e_sum():
    """Путь GGC вендора на dglsub (оракул L1 замены GGC): Linear на собранных строках, нули (E, F), копия, индексная
    запись без накопления; затем update_all(copy_e, sum) — index_add_ по приёмникам (M1 / M3)."""
    g = _rand_graph(5, 8, 3, 6)
    lin = torch.nn.Linear(3, 3)
    eids = torch.tensor([1, 4, 6])
    with Trace() as t, torch.no_grad():
        g.apply_edges(lambda e: {"W": lin(e.src["h"])}, eids)
        g.update_all(fn.copy_e("W", "m"), fn.sum("m", "a"))
    ops = t.only("index", "addmm", "new_zeros", "clone", "index_put_", "index_add_")
    names = [o[0] for o in ops]
    assert names == ["index", "index", "index", "addmm", "new_zeros", "clone", "index_put_", "new_zeros",
                     "index_add_"]
    gather, mm, nz, cl, ip = ops[2], ops[3], ops[4], ops[5], ops[6]
    assert tuple(gather[3].shape) == (3, 3) and tuple(mm[3].shape) == (3, 3)      # E_i × F, один вызов Linear
    assert list(nz[1][1]) == [8, 3] and _same(cl[1][0], nz[3]) and _same(ip[1][0], cl[3])
    assert len(ip[1]) == 3 or ip[1][3] is False                           # accumulate=False
    assert _same(ip[1][1][0], eids) and _same(ops[8][1][2], g.edges()[1])


def test_l2_structure_ops_have_no_float_reduction():
    g = dgl.batch([_rand_graph(4, 6, 2, 7), _rand_graph(3, 2, 2, 8)])
    with Trace() as t:
        sg = dgl.node_subgraph(g, torch.tensor([True, False, True, True, True, False, True]))
        dgl.reorder_graph(sg, "custom", permute_config={"nodes_perm": torch.tensor([3, 0, 2, 1, 4])})
        dgl.batch([g, g])
    arith = t.only("index_add_", "scatter_add_", "scatter_reduce", "div", "mul", "add", "sub", "sum")
    assert arith and not [o for o in arith if any(isinstance(a, torch.Tensor) and a.is_floating_point()
                                                  for a in o[1])]           # только целочисленные сдвиги вершин


# ====================================================================================== L3: инвентарь замыкания ====
SURFACE = {"dgl", "dgl.function", "dgl.nn", "dgl.backend.pytorch", "torch_scatter", "dgl.DGLGraph", "dgl.NID",
           "dgl.graph", "dgl.batch", "dgl.unbatch", "dgl.node_subgraph", "dgl.reorder_graph", "dgl.sum_nodes",
           "dgl.function.copy_u", "dgl.function.copy_e", "dgl.function.sum", "dgl.function.u_mul_e",
           "dgl.nn.AvgPooling", "torch_scatter.scatter", "torch_scatter.scatter_min", "torch_scatter.scatter_max",
           "torch_scatter.scatter_add", "torch_scatter.scatter_softmax"}
OFF_SURFACE = {  # имя вне пути → вызов (должен дать IcrUnsupported)
    "dgl.nn.GlobalAttentionPooling": lambda f: f(torch.nn.Linear(4, 1)),
    "dgl.nn.GraphConv": lambda f: f(4, 4, allow_zero_in_degree=True),
    "dgl.nn.expand_as_pair": lambda f: f(torch.ones(2), mk([0], [1])),
    "dgl.backend.pytorch.pad_packed_tensor": lambda f: f(torch.ones(3, 2), torch.tensor([1, 2]), 0),
    "dgl.backend.pytorch.pack_padded_tensor": lambda f: f(torch.ones(2, 2, 2), torch.tensor([1, 2])),
}
EXTRA_OFF = {"dgl.rand_graph": lambda f: f(3, 4), "dgl.DGLGraph": lambda f: f(), "dgl.nn.pytorch.GraphConv":
             lambda f: f(4, 4), "dgl.nn.pytorch.expand_as_pair": lambda f: f(torch.ones(1))}
GRAPH_MEMBERS = {"is_homogeneous", "idtype", "device", "num_nodes", "number_of_nodes", "num_edges", "edges",
                 "in_degrees", "out_degrees", "batch_size", "batch_num_nodes", "batch_num_edges", "set_batch_num_nodes",
                 "set_batch_num_edges", "to", "clone", "local_scope", "subgraph", "apply_edges", "update_all", "ndata",
                 "edata"}
DGL_GRAPH_API = GRAPH_MEMBERS | {  # публичный API DGLGraph (документация DGL), вне §6.1
    "add_edges", "add_nodes", "add_self_loop", "adj", "adj_external", "adj_tensors", "adjacency_matrix", "all_edges",
    "apply_nodes", "canonical_etypes", "cpu", "create_formats_", "dstdata", "dstnodes", "dsttypes",
    "edge_attr_schemes", "edge_ids", "edge_subgraph", "edge_type_subgraph", "etypes", "filter_edges", "filter_nodes",
    "find_edges", "formats", "get_etype_id", "get_ntype_id", "has_edges_between", "has_nodes", "in_edges",
    "in_subgraph", "inc", "incidence_matrix", "int", "is_block", "is_multigraph", "is_pinned", "is_unibipartite",
    "khop_in_subgraph", "khop_out_subgraph", "line_graph", "local_var", "long", "metagraph", "multi_update_all",
    "node_attr_schemes", "node_subgraph", "node_type_subgraph", "nodes", "ntypes", "num_dst_nodes", "num_src_nodes",
    "number_of_dst_nodes", "number_of_edges", "number_of_src_nodes", "out_edges", "out_subgraph", "pin_memory_",
    "predecessors", "prop_edges", "prop_nodes", "pull", "push", "record_stream", "remove_edges", "remove_nodes",
    "remove_self_loop", "reverse", "send_and_recv", "set_e_initializer", "set_n_initializer", "shared_memory",
    "srcdata", "srcnodes", "srctypes", "successors", "to_canonical_etype", "to_simple", "unpin_memory_"}


def closure_files():
    files = [VEN / f for f in VEN_FILES]
    for f in OFF_FILES:
        p = ICR_VEN / f if (ICR_VEN / f).is_file() else OFF / f
        if not p.is_file():
            pytest.skip(f"нет файла 708148c2 {f} (ни в icr/vendor, ни в {OFF})")
        files.append(p)
    assert len(files) == 21 and all(p.is_file() for p in files)
    return files


def inventory(files):
    """→ (имена dgl.* / torch_scatter.* {полное имя: файлы}, строки import этих модулей, имена атрибутов)."""
    names, imports, attrs = {}, [], set()
    for path in files:
        tree = parse(path)
        alias = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in ("dgl", "torch_scatter"):
                        names.setdefault(a.name, set()).add(path.name)
                        alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                        imports.append(ast.unparse(node))
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("dgl", "torch_scatter"):
                imports.append(ast.unparse(node))
                for a in node.names:
                    names.setdefault(f"{node.module}.{a.name}", set()).add(path.name)
                    alias[a.asname or a.name] = f"{node.module}.{a.name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                chain, cur = [], node
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id in alias:
                    names.setdefault(".".join([alias[cur.id]] + chain[::-1]), set()).add(path.name)
                else:
                    attrs.add(node.attr)
    return names, imports, attrs


def resolve(name, mods):
    parts = name.split(".")
    obj = mods[parts[0]]
    for p in parts[1:]:
        obj = getattr(obj, p)
    return obj


def all_mods():
    m = dict(dglsub.build())
    m["torch_scatter"] = tscatter.build()
    return m


def test_l3_inventory_resolves_and_classified():
    names, imports, _ = inventory(closure_files())
    mods = all_mods()
    assert {"dgl.graph", "dgl.batch", "dgl.node_subgraph", "dgl.function.u_mul_e", "torch_scatter.scatter_softmax",
            "dgl.nn.AvgPooling", "dgl.backend.pytorch.pad_packed_tensor"} <= set(names)
    for name in names:
        assert resolve(name, mods) is not None, name
    unknown = set(names) - SURFACE - set(OFF_SURFACE)
    assert not unknown, f"имена вне классификации (дизайн §3.2): {sorted(unknown)}"
    for name, call in OFF_SURFACE.items():
        assert name in names, name                                        # таблица не устарела
        with pytest.raises(IcrUnsupported):
            call(resolve(name, mods))
    for name, call in EXTRA_OFF.items():
        with pytest.raises(IcrUnsupported):
            call(resolve(name, mods))
    modnames = {i.split()[1] for i in imports if i.startswith("import ")} | \
               {i.split()[1] for i in imports if i.startswith("from ")}
    assert {m.split(" as ")[0] for m in modnames} <= set(mods)


def test_l3_graph_members_inventory():
    _, _, attrs = inventory(closure_files())
    used = attrs & DGL_GRAPH_API
    assert {"ndata", "edata", "local_scope", "batch_num_nodes", "set_batch_num_nodes", "apply_edges", "update_all",
            "subgraph", "edges", "num_nodes", "is_homogeneous", "idtype", "srcdata", "dstdata"} <= used
    g = mk([0, 1], [1, 2], h=torch.ones(3))
    for name in sorted(used):
        if name in GRAPH_MEMBERS:
            getattr(g, name)
        else:
            with pytest.raises(IcrUnsupportedAttribute):
                getattr(g, name)


def test_l3_vendor_import_lines_subprocess():
    """Строки import dgl / torch_scatter замыкания и вызовы уровня модуля dgl_modules (copy_u(u=…), sum(msg=…))
    исполняются с нашими модулями в sys.modules (отдельный процесс)."""
    _, imports, _ = inventory(closure_files())
    code = "\n".join([
        "import sys",
        "from casmi.icr import dglsub, tscatter",
        "sys.modules.update(dglsub.build()); sys.modules['torch_scatter'] = tscatter.build()",
        f"lines = {sorted(set(imports))!r}",
        "for line in lines:",
        "    exec(line, {})",
        "import dgl.function as fn",
        "from dgl.nn import expand_as_pair",
        "import dgl.nn as dgl_nn",
        "from dgl.backend import pytorch as dgl_F",
        "import torch_scatter as ts",
        "gcn_msg = fn.copy_u(u='h', out='m'); gcn_reduce = fn.sum(msg='m', out='h')",
        "assert dgl_nn.AvgPooling is sys.modules['dgl.nn'].AvgPooling and callable(dgl_F.pad_packed_tensor)",
        "assert ts.scatter_softmax and sys.modules['dgl'].function is fn",
        "print('OK', len(lines))",
    ])
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.startswith("OK"), r.stderr


# ================================================================================================= CUDA ====
@CUDA
def test_cuda_devices():
    s, d = torch.tensor([0, 1], device="cuda"), torch.tensor([1, 2])
    g = dgl.graph((s, d))
    assert g.device.type == "cuda" and g.edges()[1].device.type == "cuda" and g.batch_num_nodes().device.type == "cuda"
    e = dgl.graph((torch.tensor([], dtype=L, device="cuda"), torch.tensor([], dtype=L, device="cuda")))
    assert e.device.type == "cuda" and e.num_nodes() == 0                 # граф без рёбер сохраняет устройство
    c = mk([0, 1], [1, 2], h=torch.ones(3, 2)).to("cuda")
    assert c.ndata["h"].device.type == "cuda" and c.batch_num_nodes().device.type == "cuda"
    with pytest.raises(RuntimeError):                                     # B7
        dgl.batch([c, mk([0], [1], h=torch.ones(2, 2))])


@CUDA
def test_cuda_deterministic_reductions_repeat():
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        outs = []
        for _ in range(2):
            g = _rand_graph(300, 5000, 64, 9).to("cuda")
            g.update_all(fn.u_mul_e("h", "w", "m"), fn.sum("m", "o"))
            outs.append((g.ndata["o"].cpu(), dgl.sum_nodes(g, "o").cpu()))
        assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    finally:
        torch.use_deterministic_algorithms(False)
