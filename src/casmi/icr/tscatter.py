"""Подмножество torch_scatter для раннера ICEBERG (docs/icr-spec.md §6.6–6.8; docs/icr-design.md §3.3).

Чистая комната: семантика и примитивы — по спецификации. Каждая float-редукция — ровно примитив таблицы §6.7:
сумма — scatter_add_ в new_zeros (M7), а не scatter_reduce('sum') (так в casmi.glft.msp для GLACIER, там и остаётся);
максимум / минимум — scatter_reduce в new_zeros с include_self=False, пустой слот = 0 (M11), arg — наименьшая позиция
со значением слота, у пустого слота и слота NaN — длина оси (M12); softmax — scatter_reduce amax от −inf с
include_self=True, exp, scatter_add_, деление (M9, M10).

Общее (§6.6): dim по модулю src.dim() (нульмерный src → ZeroDivisionError, T1); индекс → long; одномерный индекс при
многомерном src кладётся по оси dim (view + expand_as), иначе при отличии формы — expand_as(src); размер выхода — форма
src с осью dim = dim_size или max + 1 по транслированному индексу (0, если он пуст).

build() → модуль 'torch_scatter' (новый при каждом вызове; sys.modules не трогается). torch — лениво, в build().
"""
from __future__ import annotations

import types

from .dglsub import IcrNotImplemented, IcrUnsupported  # noqa: F401  (IcrUnsupported — общий класс пакета)

REDUCES = ('sum', 'add', 'mean', 'max', 'min')   # scatter(reduce=...): иное → NotImplementedError (T9)

torch = None                 # модуль torch: ставит _need_torch() (build)


def _need_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def _norm(src, index, dim):
    """→ (dim, индекс): dim по модулю src.dim(); индекс long, транслированный до формы src (T1–T3)."""
    dim = dim % src.dim()
    index = index.long()
    if index.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape).expand_as(src)
    elif index.shape != src.shape:
        index = index.expand_as(src)
    return dim, index


def _size(src, index, dim, dim_size):
    """Форма выхода: форма src, ось dim = dim_size или max + 1 по транслированному индексу (0 для пустого, T5)."""
    size = list(src.shape)
    if dim_size is None:
        size[dim] = int(index.max()) + 1 if index.numel() > 0 else 0
    else:
        size[dim] = dim_size
    return size


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    """M7: выход — src.new_zeros(размер), если out is None (проверка на None, а не на истинность), иначе сам out;
    затем scatter_add_ по оси dim. Переданный out накапливается на месте и возвращается (T6)."""
    dim, index = _norm(src, index, dim)
    if out is None:
        out = src.new_zeros(_size(src, index, dim, dim_size))
    return out.scatter_add_(dim, index, src)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    """M8: сумма (M7, без out), делённая на такую же сумму единиц, ограниченную снизу 1; out игнорируется (T7)."""
    total = scatter_sum(src, index, dim, None, dim_size)
    count = scatter_sum(torch.ones_like(src), index, dim, None, dim_size)
    return total / count.clamp(min=1)


def _extreme(src, index, dim, dim_size, reduce):
    """M11 + M12: значения — new_zeros + scatter_reduce(reduce, include_self=False); arg — наименьшая позиция по оси
    dim, где src равен значению своего слота (gather, eq, where, scatter_reduce amin в full(длина оси))."""
    dim, index = _norm(src, index, dim)
    size = _size(src, index, dim, dim_size)
    vals = src.new_zeros(size).scatter_reduce(dim, index, src, reduce, include_self=False)
    n = src.shape[dim]
    shape = [1] * src.dim()
    shape[dim] = n
    pos = torch.arange(n, device=src.device).view(shape).expand_as(src)
    cand = torch.where(src == vals.gather(dim, index), pos, n)
    arg = torch.full(size, n, dtype=torch.int64, device=src.device)
    arg = arg.scatter_reduce(dim, index, cand, 'amin', include_self=True)
    return vals, arg


_EXTREMES = {'max': 'amax', 'min': 'amin'}   # имя свёртки torch_scatter → reduce у scatter_reduce (M11)


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    """→ (значения, arg); пустой слот: 0 и длина оси (T8); out игнорируется."""
    return _extreme(src, index, dim, dim_size, _EXTREMES['max'])


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    """→ (значения, arg) с amin вместо amax; пустой слот — 0 (на этом держатся метки connected_components вендора)
    и arg = длина оси; out не используется."""
    return _extreme(src, index, dim, dim_size, _EXTREMES['min'])


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):
    """Общий вход torch_scatter.scatter (§6.6). reduce проверяется первым — вне REDUCES → IcrNotImplemented
    (NotImplementedError, T9) ещё до нормировки dim; 'max' / 'min' → только значения _extreme; 'mean' → scatter_mean
    (out не нужен); 'sum' / 'add' → scatter_sum с out."""
    if reduce not in REDUCES:
        raise IcrNotImplemented(f'torch_scatter.scatter: reduce={reduce!r} не поддерживается (§6.6, T9)')
    if reduce in _EXTREMES:
        values, _ = _extreme(src, index, dim, dim_size, _EXTREMES[reduce])
        return values
    if reduce == 'mean':
        return scatter_mean(src, index, dim, dim_size=dim_size)
    return scatter_sum(src, index, dim, out, dim_size)


def scatter_softmax(src, index, dim=-1, dim_size=None):
    """M9, M10: максимум слота — scatter_reduce amax с include_self=True в new_full(−inf) (целый src → ошибка
    torch, T10); числитель — exp(src − gather максимума); знаменатель — scatter_add_ числителя в new_zeros; результат —
    числитель / gather знаменателя. Параметра out нет (T11)."""
    dim, index = _norm(src, index, dim)
    size = _size(src, index, dim, dim_size)
    peak = src.new_full(size, float('-inf')).scatter_reduce(dim, index, src, 'amax', include_self=True)
    num = torch.exp(src - peak.gather(dim, index))
    den = src.new_zeros(size).scatter_add_(dim, index, num)
    return num / den.gather(dim, index)


def build():
    """→ модуль 'torch_scatter' (новый при каждом вызове; sys.modules не трогается)."""
    _need_torch()
    return _make_module()


def _make_module():
    mod = types.ModuleType('torch_scatter', 'torch_scatter (icr): подмножество на torch для раннера ICEBERG '
                                            '(src/casmi/icr/tscatter.py)')
    for name, fn in (('scatter', scatter), ('scatter_add', scatter_sum), ('scatter_sum', scatter_sum),
                     ('scatter_mean', scatter_mean), ('scatter_max', scatter_max), ('scatter_min', scatter_min),
                     ('scatter_softmax', scatter_softmax)):
        setattr(mod, name, fn)
    return mod
