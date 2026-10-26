"""Подмножество DGL для раннера ICEBERG (docs/icr-spec.md §6.1–6.5, §6.7, §6.8; docs/icr-design.md §3).

Чистая комната: поведение воспроизводится по спецификации — семантика графа, порядок рёбер и строк, примитивы torch
float-редукций (§6.7) и таблица исключений (§6.8), — а не по коду обёртки. Поверхность — ровно то, что вызывает путь
ICEBERG (дизайн §3.2). Имена, которые ms-pred импортирует, но путь не вызывает (GlobalAttentionPooling, GraphConv,
rand_graph, dgl.backend.pytorch, expand_as_pair, update_all с max / min или с функцией вершин, ...), разрешаются при
импорте, а вызов даёт IcrUnsupported.

build() → {имя модуля: модуль} для 'dgl', 'dgl.function', 'dgl.nn', 'dgl.nn.pytorch', 'dgl.backend',
'dgl.backend.pytorch'. Модули новые при каждом вызове; в sys.modules их ставит загрузчик (loader.py), не build.

torch импортируется лениво, в build(): IcrUnsupported отсюда импортируют tscatter и core, а фасад раннера не должен
тянуть torch до настройки окружения (дизайн §2.2).

Исключения (§6.8). Где эталон бросает встроенный класс, а дизайн требует IcrUnsupported, бросается класс-наследник
обоих: IcrUnsupportedAttribute (G10: атрибут графа вне §6.1 — hasattr ведёт себя как у эталона) и IcrNotImplemented
(A7, A8, R1, R5, X1; T9 в tscatter). Остальные исключения приходят из тех же примитивов torch и Python, что у эталона:
индексация (IndexError), index_add_ / scatter_add_ / bincount / cat (ошибка torch), распаковка пары, ключ словаря.
Класс ошибки index_add_ при индексе вне [0, N) на CPU зависит от числа осей (одна ось — IndexError, больше —
RuntimeError); на пути признаки двумерные.
"""
from __future__ import annotations

import contextlib
import types
from collections.abc import Mapping

NID = EID = '_ID'            # dgl.NID / dgl.EID: поле исходных id в ndata / edata (§6.2)
ALL = '__ALL__'              # apply_edges: все рёбра (значение по умолчанию, как в DGL)
VERSION = '0.0+icr'          # dgl.__version__ (МОЖНО любую строку, §6.2)
SURFACE_DOC = 'docs/icr-spec.md §6, docs/icr-design.md §3.2'

torch = None                 # модуль torch: ставит _need_torch() (build)


# ------------------------------------------------------------------------------------------------- исключения ----
class IcrUnsupported(Exception):
    """Вызов вне поверхности пути ICEBERG (дизайн §3.2). Раннер обрабатывает его как любое исключение батча (E4) и
    считает в n_unsupported (E5)."""


class IcrUnsupportedAttribute(IcrUnsupported, AttributeError):
    """G10: атрибут графа вне §6.1. Наследник AttributeError: hasattr / getattr с умолчанием — как у эталона."""


class IcrNotImplemented(IcrUnsupported, NotImplementedError):
    """Вариант, на который эталон отвечает NotImplementedError (A7, A8, R1, R5, X1, T9)."""


def _unsupported(name):
    """Имя вне пути: разрешается при импорте, вызов → IcrUnsupported (дизайн §3.2)."""
    def fn(*args, **kwargs):
        raise IcrUnsupported(f'{name}: вне поверхности пути ICEBERG ({SURFACE_DOC})')
    fn.__name__ = fn.__qualname__ = name.rsplit('.', 1)[-1]
    return fn


def _need_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def _long(x, device=None):
    """Значение → long-тензор (torch.as_tensor; тензор остаётся на своём устройстве, если device не задан)."""
    return torch.as_tensor(x, dtype=torch.int64, device=device)


def _counts(values, device):
    return torch.tensor(values, dtype=torch.int64, device=device)


def _degree_counts(ends, n):
    """Степени вершин по одному концу рёбер (§6.1): torch.bincount с minlength = n — конец ≥ n удлиняет вектор,
    отрицательный конец — ошибка bincount (G4, G6)."""
    return torch.bincount(ends, minlength=n)


# ------------------------------------------------------------------------------------------------------ граф ----
class DGLGraph:
    """Граф §6.1: концы рёбер (long, порядок = eid), N, ndata / edata (обычные dict), счётчики членов батча BN / BE
    (long на устройстве графа). Создаётся только функциями модуля (graph, batch, node_subgraph, ...). Обычный класс
    без __slots__: присваивание атрибута работает, чтение отсутствующего — G10."""

    def __init__(self, *args, **kwargs):
        raise IcrUnsupported(f'dgl.DGLGraph(...): прямое создание вне поверхности ({SURFACE_DOC}); '
                             'граф строят dgl.graph / dgl.batch / dgl.node_subgraph')

    def __getattr__(self, name):
        # вызывается только для имён, которых нет у класса и экземпляра (§6.1, G10)
        raise IcrUnsupportedAttribute(f'DGLGraph.{name}: атрибут вне подмножества DGL icr ({SURFACE_DOC})')

    def __repr__(self):
        return f'DGLGraph(num_nodes={self._n}, num_edges={self.num_edges()}, batch_size={self.batch_size})'

    # -------- свойства
    @property
    def is_homogeneous(self):
        return True

    @property
    def idtype(self):
        return torch.int64

    @property
    def device(self):
        return self._src.device

    @property
    def batch_size(self):
        return int(self._bn.numel())

    # -------- рёбра: концы, их число, степени (§6.1)
    def edges(self, form='uv', order='eid', etype=None):
        """(источники, приёмники) — те самые тензоры, что хранит граф, в порядке eid; form, order и etype на результат
        не влияют."""
        return (self._src, self._dst)

    def num_edges(self, etype=None):
        """E — длина тензора источников (int); тип рёбер не учитывается."""
        return int(self._src.size(0))

    def out_degrees(self):
        """Исходящие степени (по источникам); аргументов нет — в отличие от DGL."""
        return _degree_counts(self._src, self._n)

    def in_degrees(self):
        """Входящие степени (по приёмникам); аргументов нет — в отличие от DGL."""
        return _degree_counts(self._dst, self._n)

    # -------- вершины
    def num_nodes(self, ntype=None):
        """N; тип вершин не учитывается."""
        return self._n

    def number_of_nodes(self):
        """Старое имя DGL для num_nodes(); аргументов не принимает."""
        return self.num_nodes()

    def batch_num_nodes(self, ntype=None):
        return self._bn

    def batch_num_edges(self, etype=None):
        return self._be

    def set_batch_num_nodes(self, val):
        """Список или тензор → long на устройстве графа; длины и суммы не сверяются (G8)."""
        self._bn = _long(val, self.device)

    def set_batch_num_edges(self, val):
        self._be = _long(val, self.device)

    # -------- копии и области
    def to(self, device, **kwargs):
        """Новый граф: концы, все поля, BN и BE перенесены; N тот же; прочие именованные аргументы игнорируются."""
        return _new(self._src.to(device), self._dst.to(device), self._n,
                    {k: v.to(device) for k, v in self.ndata.items()},
                    {k: v.to(device) for k, v in self.edata.items()},
                    self._bn.to(device), self._be.to(device))

    def clone(self):
        """Те же тензоры концов, BN и BE; поверхностные копии словарей."""
        return _new(self._src, self._dst, self._n, dict(self.ndata), dict(self.edata), self._bn, self._be)

    @contextlib.contextmanager
    def local_scope(self):
        """На входе ndata / edata — поверхностные копии; на выходе (и по исключению, G9) — исходные объекты словарей.
        Новые и заменённые ключи пропадают, изменения тензоров на месте остаются."""
        ndata, edata = self.ndata, self.edata
        self.ndata, self.edata = dict(ndata), dict(edata)
        try:
            yield
        finally:
            self.ndata, self.edata = ndata, edata

    def subgraph(self, nodes, **kwargs):
        """= node_subgraph(граф, nodes) с параметрами по умолчанию; именованные аргументы игнорируются."""
        return node_subgraph(self, nodes)

    # -------- передача сообщений (§6.3)
    def apply_edges(self, func, edges=ALL, etype=None):
        """Все рёбра: каждый ключ результата func пишется в edata как есть. Подмножество eid: поле, которого нет, —
        нули (E, …) с dtype и хвостовой формой результата; затем копия поля, в строки eid пишется результат,
        приведённый к dtype поля (индексная запись), копия заменяет поле (A2–A4)."""
        if isinstance(edges, str) and edges == ALL:
            batch = _EdgeBatch(_Rows(self.ndata, self._src), _Rows(self.ndata, self._dst), dict(self.edata))
            for key, val in func(batch).items():
                self.edata[key] = val
            return
        eids = _long(edges, self.device)
        src, dst = self._src[eids], self._dst[eids]
        batch = _EdgeBatch(_Rows(self.ndata, src), _Rows(self.ndata, dst), _Rows(self.edata, eids))
        n_edges = self.num_edges()
        for key, val in func(batch).items():
            base = self.edata[key] if key in self.edata else val.new_zeros((n_edges,) + tuple(val.shape[1:]))
            full = base.clone()
            full[eids] = val.to(full.dtype)
            self.edata[key] = full

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        """Только встроенные функции dgl.function (§6.3). Порядок (F-ice-8): сообщение M (поля, сборка по источнику,
        у u_mul_v — и по приёмнику, трансляция), затем проверка свёртки (max / min → A7), затем свёртка: нули (N, …)
        dtype сообщения и index_add_ по оси 0 с индексом-приёмником (M3); mean — деление на bincount приёмников
        (clamp(min=1), dtype сообщения, форма (N, 1, …); M4). Результат — в ndata[out]; функция вершин → A8."""
        if not isinstance(message_func, _MessageFn):
            raise IcrNotImplemented(f'update_all: функция сообщения {message_func!r} — не встроенная dgl.function '
                                    f'({SURFACE_DOC})')
        msg = _message(self, message_func)
        if not isinstance(reduce_func, _ReduceFn) or reduce_func.op not in ('sum', 'mean'):
            raise IcrNotImplemented(f'update_all: свёртка {reduce_func!r} не поддерживается ({SURFACE_DOC})')
        out = msg.new_zeros((self._n,) + tuple(msg.shape[1:]))
        out.index_add_(0, self._dst, msg)
        if reduce_func.op == 'mean':
            deg = torch.bincount(self._dst, minlength=self._n).clamp(min=1).to(msg.dtype)
            out = out / deg.view((self._n,) + (1,) * (msg.dim() - 1))
        self.ndata[reduce_func.out] = out
        if apply_node_func is not None:
            raise IcrNotImplemented(f'update_all: функция вершин не поддерживается ({SURFACE_DOC})')


def _new(src, dst, n, ndata, edata, bn, be):
    g = object.__new__(DGLGraph)
    g._src, g._dst, g._n = src, dst, n
    g.ndata, g.edata = ndata, edata
    g._bn, g._be = bn, be
    return g


class _Rows(Mapping):
    """Поля store (ndata / edata), собранные по индексу idx при обращении. Все поля доступны; сборка — в момент
    обращения, поэтому её исключения возникают внутри пользовательской функции (A1)."""

    __slots__ = ('_store', '_idx')

    def __init__(self, store, idx):
        self._store, self._idx = store, idx

    def __getitem__(self, key):
        return self._store[key][self._idx]

    def __iter__(self):
        return iter(self._store)

    def __len__(self):
        return len(self._store)


class _EdgeBatch:
    """Пакет рёбер для apply_edges: .src / .dst — признаки вершин по концам выбранных рёбер, .data — признаки рёбер."""

    __slots__ = ('src', 'dst', 'data')

    def __init__(self, src, dst, data):
        self.src, self.dst, self.data = src, dst, data


def _pad_right(a, b):
    """Трансляция × / +: тензор меньшего ранга дополняется осями размера 1 справа ((E,) → (E, 1) против (E, F))."""
    if a.dim() < b.dim():
        a = a.view(tuple(a.shape) + (1,) * (b.dim() - a.dim()))
    elif b.dim() < a.dim():
        b = b.view(tuple(b.shape) + (1,) * (a.dim() - b.dim()))
    return a, b


def _message(g, f):
    """Сообщение M (E × …) встроенной функции f в порядке F-ice-8: поле левого операнда (KeyError), сборка по
    источникам (IndexError вне [−R, R)), поле правого операнда (у u_mul_v — сборка по приёмникам), трансляция."""
    if f.op == 'copy_e':
        return g.edata[f.lhs]
    rows = g.ndata[f.lhs][g._src]
    if f.op == 'copy_u':
        return rows
    other = g.ndata[f.rhs][g._dst] if f.op == 'u_mul_v' else g.edata[f.rhs]
    rows, other = _pad_right(rows, other)
    return rows + other if f.op == 'u_add_e' else rows * other


# ------------------------------------------------------------------------------------------- dgl.function ----
class _MessageFn:
    """Встроенная функция сообщения: op ∈ copy_u / copy_e / u_mul_e / u_add_e / u_mul_v; имя выхода игнорируется."""

    __slots__ = ('op', 'lhs', 'rhs', 'out')

    def __init__(self, op, lhs, rhs, out):
        self.op, self.lhs, self.rhs, self.out = op, lhs, rhs, out

    def __repr__(self):
        return f'dgl.function.{self.op}({self.lhs!r}, {self.rhs!r}, out={self.out!r})'


class _ReduceFn:
    """Встроенная свёртка: op ∈ sum / mean / max / min; результат — ndata[out]."""

    __slots__ = ('op', 'msg', 'out')

    def __init__(self, op, msg, out):
        self.op, self.msg, self.out = op, msg, out

    def __repr__(self):
        return f'dgl.function.{self.op}(msg={self.msg!r}, out={self.out!r})'


def copy_u(u, out):
    return _MessageFn('copy_u', u, None, out)


def copy_e(e, out):
    return _MessageFn('copy_e', e, None, out)


def u_mul_e(lhs_field, rhs_field, out):
    return _MessageFn('u_mul_e', lhs_field, rhs_field, out)


def u_add_e(lhs_field, rhs_field, out):
    return _MessageFn('u_add_e', lhs_field, rhs_field, out)


def u_mul_v(lhs_field, rhs_field, out):
    return _MessageFn('u_mul_v', lhs_field, rhs_field, out)


def _reducer(op):
    def make(msg, out):
        return _ReduceFn(op, msg, out)
    make.__name__ = make.__qualname__ = op
    return make


# ---------------------------------------------------------------------------------------- функции модуля ----
def graph(data, num_nodes=None, idtype=None, device=None, **kwargs):
    """Концы → long (torch.as_tensor; приёмники — на устройство источников); N = num_nodes, при None — max id + 1 по
    обоим концам (0 без рёбер); BN = [N], BE = [E]; device → перенос, как to. Проверок нет (G3–G7)."""
    src, dst = data
    src = _long(src)
    dst = _long(dst, src.device)
    if num_nodes is None:
        ends = torch.cat([src.reshape(-1), dst.reshape(-1)])
        n = int(ends.max()) + 1 if ends.numel() else 0
    else:
        n = int(num_nodes)
    dev = src.device
    g = _new(src, dst, n, {}, {}, _counts([n], dev), _counts([int(src.shape[0])], dev))
    return g if device is None else g.to(device)


def batch(graphs, ndata=ALL, edata=ALL):
    """Склейка в порядке графов: устройство первого; сдвиги вершин — исключающая сумма N; поля — ключи первого графа,
    torch.cat по оси 0; BN / BE — склейка BN / BE членов (батч батчей уплощается). Пустой список → IndexError (B1)."""
    graphs = list(graphs)
    dev = graphs[0].device
    src, dst, shift = [], [], 0
    for g in graphs:
        src.append(g._src + shift)
        dst.append(g._dst + shift)
        shift += g._n
    src, dst = torch.cat(src), torch.cat(dst)
    first = graphs[0]
    out_ndata = {k: torch.cat([g.ndata[k] for g in graphs], 0) for k in first.ndata}
    out_edata = {k: torch.cat([g.edata[k] for g in graphs], 0) for k in first.edata}
    bn = torch.cat([g._bn.to(dev) for g in graphs])
    be = torch.cat([g._be.to(dev) for g in graphs])
    return _new(src, dst, shift, out_ndata, out_edata, bn, be)


def unbatch(g, node_split=None, edge_split=None):
    """Члены батча по BN / BE подряд идущими блоками; номера вершин сдвигаются обратно (на пути ICE не вызывается)."""
    sizes_n, sizes_e = g._bn.tolist(), g._be.tolist()
    dev = g.device
    parts_src = torch.split(g._src, sizes_e)
    parts_dst = torch.split(g._dst, sizes_e)
    nd = {k: torch.split(v, sizes_n) for k, v in g.ndata.items()}
    ed = {k: torch.split(v, sizes_e) for k, v in g.edata.items()}
    out, shift = [], 0
    for i, (n, e) in enumerate(zip(sizes_n, sizes_e)):
        out.append(_new(parts_src[i] - shift, parts_dst[i] - shift, n,
                        {k: v[i] for k, v in nd.items()}, {k: v[i] for k, v in ed.items()},
                        _counts([n], dev), _counts([e], dev)))
        shift += n
    return out


def node_subgraph(g, nodes, *, relabel_nodes=True, store_ids=True, output_device=None):
    """Индуцированный подграф (§6.2). nodes → устройство графа; булева маска → id = nonzero по возрастанию, концы
    рёбер проверяются по самой маске; тензор индексов → id в данном порядке (long), маска строится записью в N
    вершин. Новый id = позиция в списке; ребро остаётся ⇔ оба конца оставлены, по возрастанию старого eid; поля —
    строки оставленных; _ID — id и eid (как заданы); BN / BE — bincount номеров членов при batch_size > 1."""
    dev = g.device
    nodes = torch.as_tensor(nodes, device=dev)
    src, dst = g._src, g._dst
    if nodes.dtype == torch.bool:
        keep = torch.nonzero(nodes, as_tuple=True)[0]
        emask = nodes[src] & nodes[dst]
    else:
        keep = nodes.long()
        mask = torch.zeros(g._n, dtype=torch.bool, device=dev)
        mask[keep] = True
        emask = mask[src] & mask[dst]
    new_id = torch.full((g._n,), -1, dtype=torch.int64, device=dev)
    new_id[keep] = torch.arange(keep.shape[0], dtype=torch.int64, device=dev)
    eids = torch.nonzero(emask, as_tuple=True)[0]
    out_ndata = {k: v[keep] for k, v in g.ndata.items()}
    out_edata = {k: v[eids] for k, v in g.edata.items()}
    if store_ids:
        out_ndata[NID] = keep
        out_edata[EID] = eids
    n_batch = g.batch_size
    if n_batch > 1:
        members = torch.arange(n_batch, device=dev)
        bn = torch.bincount(torch.repeat_interleave(members, g._bn)[keep], minlength=n_batch)
        be = torch.bincount(torch.repeat_interleave(members, g._be)[eids], minlength=n_batch)
    else:
        bn, be = _counts([int(keep.shape[0])], dev), _counts([int(eids.shape[0])], dev)
    return _new(new_id[src[eids]], new_id[dst[eids]], int(keep.shape[0]), out_ndata, out_edata, bn, be)


def reorder_graph(g, node_permute_algo=None, edge_permute_algo='src', store_ids=True, permute_config=None):
    """Перестановка вершин ('custom': новая вершина i = старая perm[i]; None — тождество) и рёбер (устойчивая
    сортировка по новому источнику 'src' / приёмнику 'dst'; None — без изменений). Концы перенумеровываются обратной
    перестановкой длины P (R3); BN / BE — те же тензоры; при store_ids — _ID = perm и перестановка рёбер."""
    dev = g.device
    if node_permute_algo == 'custom':
        perm = _long(permute_config['nodes_perm'], dev)
    elif node_permute_algo is None:
        perm = torch.arange(g._n, dtype=torch.int64, device=dev)
    else:
        raise IcrNotImplemented(f'reorder_graph: node_permute_algo={node_permute_algo!r} не поддерживается (R1)')
    inv = torch.zeros(perm.shape[0], dtype=torch.int64, device=dev)
    inv[perm] = torch.arange(perm.shape[0], dtype=torch.int64, device=dev)
    src, dst = inv[g._src], inv[g._dst]
    if edge_permute_algo == 'src':
        eperm = torch.argsort(src, stable=True)
    elif edge_permute_algo == 'dst':
        eperm = torch.argsort(dst, stable=True)
    elif edge_permute_algo is None:
        eperm = torch.arange(src.shape[0], dtype=torch.int64, device=dev)
    else:
        raise IcrNotImplemented(f'reorder_graph: edge_permute_algo={edge_permute_algo!r} не поддерживается (R5)')
    out_ndata = {k: v[perm] for k, v in g.ndata.items()}
    out_edata = {k: v[eperm] for k, v in g.edata.items()}
    if store_ids:
        out_ndata[NID] = perm
        out_edata[EID] = eperm
    return _new(src[eperm], dst[eperm], g._n, out_ndata, out_edata, g._bn, g._be)


def _feat(g, feat):
    return g.ndata[feat] if isinstance(feat, str) else feat


def _member_sum(g, x):
    """Сумма строк x по членам батча (M5): нули (B, …) dtype x, index_add_ по оси 0 с номером члена вершины
    repeat_interleave(arange(B), BN) (arange на устройстве признака)."""
    n_batch = int(g._bn.numel())
    member = torch.repeat_interleave(torch.arange(n_batch, device=x.device), g._bn)
    out = x.new_zeros((n_batch,) + tuple(x.shape[1:]))
    out.index_add_(0, member, x)
    return out


def sum_nodes(g, feat, weight=None, *, ntype=None):
    """§6.4, M5: feat — имя поля ndata или тензор; weight и тип игнорируются (N6)."""
    return _member_sum(g, _feat(g, feat))


def mean_nodes(g, feat, weight=None, *, ntype=None):
    """§6.4, M6: сумма M5, делённая на BN.clamp(min=1) в dtype признака формы (B, 1, …); weight игнорируется."""
    x = _feat(g, feat)
    out = _member_sum(g, x)
    cnt = g._bn.clamp(min=1).to(x.dtype)
    return out / cnt.view((int(g._bn.numel()),) + (1,) * (x.dim() - 1))


# ----------------------------------------------------------------------------------------------- dgl.nn ----
_NN = None                   # классы nn.Module (создаются после импорта torch)


def _nn_classes():
    global _NN
    if _NN is None:
        nn = torch.nn

        class AvgPooling(nn.Module):
            """dgl.nn.AvgPooling (§6.4): как mean_nodes по тензору (M6); без параметров и весов."""

            def forward(self, graph, feat):
                return mean_nodes(graph, feat)

        class SumPooling(nn.Module):
            """dgl.nn.SumPooling (§6.4): как sum_nodes по тензору (M5); без параметров и весов."""

            def forward(self, graph, feat):
                return sum_nodes(graph, feat)

        class GlobalAttentionPooling(nn.Module):
            """Вне пути (pool_op='avg', §3.1): создание → IcrUnsupported (X5)."""

            def __init__(self, *args, **kwargs):
                raise IcrUnsupported(f'dgl.nn.GlobalAttentionPooling: вне поверхности пути ICEBERG ({SURFACE_DOC})')

        class GraphConv(nn.Module):
            """Вне пути: эталон бросает NotImplementedError при создании (X1)."""

            def __init__(self, *args, **kwargs):
                raise IcrNotImplemented(f'dgl.nn.GraphConv: вне поверхности пути ICEBERG ({SURFACE_DOC})')

        _NN = {c.__name__: c for c in (AvgPooling, SumPooling, GlobalAttentionPooling, GraphConv)}
        for c in _NN.values():
            c.__qualname__ = c.__name__
    return _NN


# ----------------------------------------------------------------------------------------------- модули ----
def _module(name, doc, package=False, **attrs):
    mod = types.ModuleType(name, doc)
    if package:
        mod.__path__ = []
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def build():
    """→ {'dgl', 'dgl.function', 'dgl.nn', 'dgl.nn.pytorch', 'dgl.backend', 'dgl.backend.pytorch': модуль}. Модули
    новые при каждом вызове; sys.modules не трогается."""
    _need_torch()
    nn_cls = _nn_classes()
    fn = _module('dgl.function', 'dgl.function (icr): встроенные функции сообщений и свёрток (§6.3)',
                 copy_u=copy_u, copy_src=copy_u, copy_e=copy_e, copy_edge=copy_e,
                 u_mul_e=u_mul_e, u_add_e=u_add_e, u_mul_v=u_mul_v,
                 **{op: _reducer(op) for op in ('sum', 'mean', 'max', 'min')})
    nn_names = dict(nn_cls, expand_as_pair=_unsupported('dgl.nn.expand_as_pair'))
    nn_pt = _module('dgl.nn.pytorch', 'dgl.nn.pytorch (icr): пулинг (§6.4)', package=True, **nn_names)
    nn = _module('dgl.nn', 'dgl.nn (icr): пулинг (§6.4)', package=True, pytorch=nn_pt, **nn_names)
    be_pt = _module('dgl.backend.pytorch', 'dgl.backend.pytorch (icr): вне пути (§6.5)',
                    pad_packed_tensor=_pad_packed_tensor, pack_padded_tensor=_pack_padded_tensor)
    be = _module('dgl.backend', 'dgl.backend (icr)', package=True, pytorch=be_pt)
    dgl = _module('dgl', 'dgl (icr): подмножество DGL на torch для раннера ICEBERG (src/casmi/icr/dglsub.py)',
                  package=True, __version__=VERSION, NID=NID, EID=EID, DGLGraph=DGLGraph,
                  graph=graph, batch=batch, unbatch=unbatch, node_subgraph=node_subgraph,
                  reorder_graph=reorder_graph, sum_nodes=sum_nodes, mean_nodes=mean_nodes,
                  rand_graph=_unsupported('dgl.rand_graph'), function=fn, nn=nn, backend=be)
    return {'dgl': dgl, 'dgl.function': fn, 'dgl.nn': nn, 'dgl.nn.pytorch': nn_pt, 'dgl.backend': be,
            'dgl.backend.pytorch': be_pt}


def _pad_packed_tensor(input, lengths, value, l_min=None):
    """dgl.backend.pytorch.pad_packed_tensor: вне пути (set_layers=0, §6.5) → IcrUnsupported при любых аргументах."""
    raise IcrUnsupported(f'dgl.backend.pytorch.pad_packed_tensor: вне поверхности пути ICEBERG ({SURFACE_DOC})')


def _pack_padded_tensor(input, lengths):
    """dgl.backend.pytorch.pack_padded_tensor: вне пути (§6.5) → IcrUnsupported."""
    raise IcrUnsupported(f'dgl.backend.pytorch.pack_padded_tensor: вне поверхности пути ICEBERG ({SURFACE_DOC})')


_pad_packed_tensor.__name__ = _pad_packed_tensor.__qualname__ = 'pad_packed_tensor'
_pack_padded_tensor.__name__ = _pack_padded_tensor.__qualname__ = 'pack_padded_tensor'
