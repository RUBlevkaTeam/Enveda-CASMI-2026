# Наш код по статье LinSAT (Wang, Zhang, Guo, Chen, Yang, Yan, «LinSATNet: The Positive Linear Satisfiability Neural
# Networks», ICML 2023, Algorithm 1) и вендорному пакету LinSATNet v0.1.3 (MIT, Copyright (c) 2023 Thinklab@SJTU;
# src/casmi/glft/vendor/LinSATNet, см. NOTICE.md там же). Код пакета сюда не копировался: варианты 'official' и 'v1'
# вызывают вендорную linsat_layer без изменений, остальные написаны заново по статье.
"""LinSAT для GLACIER: варианты порядка float-операций одного и того же Алгоритма 1 (docs/glr-spec.md §7).

GLACIER (вендорный ms_pred/glacier/joint_model.py, node_ranking) вызывает linsat_layer(x, E=ones(1, N_atom), f=[k],
no_warning=True, max_iter=1, tau=linsat_tau) для k = 1, 2, 3; x — [B·N, N_atom] float32, атомы вне молекулы — −1e9. Из
выхода берутся только множества top-k, поэтому важны насыщения (точные 1.0 и 0.0 во float32), а они зависят от порядка
операций. Какой порядок у эталона, решает спайк на GPU; set_linsat(name) ставит вариант в загруженный joint_model.

Математика (только равенства E x = f, E ≥ 0, f ≥ 0). Лог-матрица 2 × n: L = [x/τ ; dummy/τ]. max_iter раз для каждого
ограничения c:
  строки к целям t = (f_c, ΣE_c − f_c), обрезанным снизу нулём, с весами E_c:
      L_r ← L_r − log Σ_j E_cj·exp(L_rj) + log t_r      (только столбцы с E_cj > 0; t_r = 0 → строка −inf, без NaN);
  затем столбцы по двум строкам: L_·j ← L_·j − log Σ_r exp(L_rj).
Выход — exp(L_0), форма и dtype как у x. Неравенства (A, b, C, d) и constr_dict не поддерживаются; mode, grouped и
no_warning принимаются ради сигнатуры вендора и игнорируются (предупреждений о нарушении ограничений нет).
"""
from __future__ import annotations

import importlib
import sys

import torch

from .pins import DEFAULT_LINSAT  # noqa: F401  (имя по умолчанию — в pins.py, чтобы api читал его без torch)

JOINT_MODEL = "ms_pred.glacier.joint_model"
_NEG_INF = float("-inf")

# Базовые опции варианта 'paper' (буквальный Алгоритм 1); остальные варианты меняют по одной.
_BASE = {
    "recip": False,     # x·(1/τ) вместо x/τ
    "f64": False,       # вычисления во float64, выход — к dtype x
    "norm": False,      # маргиналы, нормированные к 1: веса E/ΣE, цели t/ΣE
    "mul": False,       # веса — множитель под суммой (сдвиг на максимум вручную), а не +log E под logsumexp
    "shift": False,     # строка: L + (log t − s), а не (L − s) + log t
    "col": "lse",       # нормировка столбцов: lse (torch.logsumexp) | lae (torch.logaddexp) | logsig (F.logsigmoid)
    "colfirst": False,  # начальная нормировка столбцов до итераций
}


# ---------------- ядро ----------------

def _check(x, A, b, C, d, E, f, constr_dict):
    if any(v is not None for v in (A, b, C, d)):
        raise NotImplementedError("linsat: поддерживаются только равенства E x = f (A, b, C, d не поддерживаются)")
    if constr_dict is not None:
        raise NotImplementedError("linsat: constr_dict не поддерживается")
    if E is None or f is None:
        raise ValueError("linsat: нужны E и f")
    if x.dim() not in (1, 2):
        raise ValueError(f"linsat: x должен быть 1-D или 2-D, получено {tuple(x.shape)}")
    n = x.shape[-1]
    if E.dim() != 2 or f.dim() != 1 or E.shape[0] != f.shape[0] or E.shape[1] != n:
        raise ValueError(f"linsat: формы не согласованы: x {tuple(x.shape)}, E {tuple(E.shape)}, f {tuple(f.shape)}")
    pos = E > 0
    neg_e, neg_f, empty_row, free_col = torch.stack((
        (E < 0).any(), (f < 0).any(), ~pos.any(dim=1).all(), ~pos.any(dim=0).all())).tolist()
    if neg_e or neg_f:
        raise ValueError("linsat: элементы E и f должны быть неотрицательны")
    if empty_row:
        raise ValueError("linsat: ограничение с нулевой строкой E")
    if free_col:
        raise ValueError("linsat: переменная не входит ни в одно ограничение (столбец E без положительных элементов)")


def _row_lse(L, w, logw, sup, o):
    """log Σ_j w_j·exp(L_rj) по столбцам опоры → [B, 2, 1]."""
    if not o["mul"]:
        return torch.logsumexp(L + logw, dim=2, keepdim=True)
    Lm = torch.where(sup, L, _NEG_INF)
    m = Lm.amax(dim=2, keepdim=True)
    return torch.log((w * torch.exp(Lm - m)).sum(dim=2, keepdim=True)) + m


def _col_norm(L, o):
    """Нормировка столбцов по двум строкам [B, 2, n]."""
    if o["col"] == "lse":
        return L - torch.logsumexp(L, dim=1, keepdim=True)
    if o["col"] == "lae":
        return L - torch.logaddexp(L[:, :1], L[:, 1:])
    d = L[:, 0] - L[:, 1]
    return torch.stack((torch.nn.functional.logsigmoid(d), torch.nn.functional.logsigmoid(-d)), dim=1)


def _project(x, E, f, tau, max_iter, dummy_val, o):
    vec = x.dim() == 1
    xb = x.unsqueeze(0) if vec else x
    dt = torch.float64 if o["f64"] else xb.dtype
    xs = xb.to(dt)
    S = torch.stack((xs, torch.full_like(xs, dummy_val)), dim=1)  # [B, 2, n]
    L = S * (1.0 / tau) if o["recip"] else S / tau
    E = E.to(device=xs.device, dtype=dt)
    f = f.to(device=xs.device, dtype=dt)
    tot = E.sum(dim=1)                                     # ΣE_c
    t = torch.stack((f, tot - f), dim=1).clamp(min=0)      # [n_c, 2]
    w = E
    if o["norm"]:
        w, t = E / tot[:, None], t / tot[:, None]
    logw, logt = torch.log(w), torch.log(t)
    sup = E > 0
    if o["colfirst"]:
        L = _col_norm(L, o)
    for _ in range(max_iter):
        for c in range(E.shape[0]):
            s = _row_lse(L, w[c], logw[c], sup[c], o)      # [B, 2, 1]
            lt = logt[c][None, :, None]
            R = L + (lt - s) if o["shift"] else L - s + lt
            R = torch.where(t[c][None, :, None] > 0, R, _NEG_INF)
            L = torch.where(sup[c], _col_norm(R, o), L)
    out = torch.exp(L[:, 0]).to(x.dtype)
    return out.squeeze(0) if vec else out


def _variant(name, why, **opt):
    o = {**_BASE, **opt}
    unknown = set(o) - set(_BASE)
    if unknown:
        raise ValueError(f"linsat: неизвестные опции {sorted(unknown)}")

    def linsat_layer(x, A=None, b=None, C=None, d=None, E=None, f=None, constr_dict=None, tau=0.05, max_iter=100,
                     dummy_val=0, mode='v2', grouped=True, no_warning=False):
        _check(x, A, b, C, d, E, f, constr_dict)
        return _project(x, E, f, tau, max_iter, dummy_val, o)

    linsat_layer.__name__ = linsat_layer.__qualname__ = f"linsat_{name}"
    linsat_layer.__doc__ = why
    linsat_layer.options = dict(o)
    return linsat_layer


# ---------------- вендорный пакет ----------------

def _vendor_layer():
    """Исходная linsat_layer из вендорного модуля LinSATNet.linsat (подмены атрибутов пакета её не затрагивают)."""
    return importlib.import_module("LinSATNet.linsat").linsat_layer


def _official(x, A=None, b=None, C=None, d=None, E=None, f=None, constr_dict=None, tau=0.05, max_iter=100,
              dummy_val=0, mode='v2', grouped=True, no_warning=False):
    return _vendor_layer()(x, A=A, b=b, C=C, d=d, E=E, f=f, constr_dict=constr_dict, tau=tau, max_iter=max_iter,
                           dummy_val=dummy_val, mode=mode, grouped=grouped, no_warning=no_warning)


def _v1(x, A=None, b=None, C=None, d=None, E=None, f=None, constr_dict=None, tau=0.05, max_iter=100,
        dummy_val=0, mode='v2', grouped=True, no_warning=False):
    return _vendor_layer()(x, A=A, b=b, C=C, d=d, E=E, f=f, constr_dict=constr_dict, tau=tau, max_iter=max_iter,
                           dummy_val=dummy_val, mode='v1', grouped=False, no_warning=no_warning)


_official.__name__ = _official.__qualname__ = "linsat_official"
_official.__doc__ = ("вендорный LinSATNet 0.1.3 по умолчанию (grouped dense v2: начальная нормировка столбцов, "
                     "фиктивные переменные, b += 1e-7 при нулевой цели, ранний останов) — путь, с которым GLACIER "
                     "работает без подмены")
_v1.__name__ = _v1.__qualname__ = "linsat_v1"
_v1.__doc__ = ("вендорный LinSATNet 0.1.3, mode='v1', grouped=False: Алгоритм 1 без начальной нормировки, "
               "нормированные маргиналы, столбцы на взвешенных значениях (+log A … −log A), b += 1e-7")


# ---------------- реестр ----------------
# Одна опция от 'paper' на вариант (norm_mul — две). Отброшены как побитовые дубли на пробе GLACIER (E = ones,
# f ∈ {1, 2, 3}, τ = 0.01, паддинг −1e9; CPU): ручной logsumexp со сдвигом на максимум (тот же порядок операций, что у
# torch.logsumexp), веса множителем без нормировки (×1 и +log 1 = +0 точны), log целей во float64 (torch.log float32 на
# этих числах округляет так же; и с нормировкой), раскладка [B, n, 2] вместо [B, 2, n], x/τ после склейки строк.

VARIANTS = {
    "paper": _variant(
        "paper", "буквальный Алгоритм 1: L = [x/τ; dummy/τ], строка — torch.logsumexp(L + log E), (L − s) + log t "
                 "с t = (f, ΣE − f), затем столбцы torch.logsumexp; всё во float32"),
    "recip": _variant(
        "recip", "x·(1/τ) вместо x/τ — частая запись температуры; на CUDA деление тензора на скаляр-τ и так идёт "
                 "через обратное, поэтому на GPU ожидается совпадение с paper", recip=True),
    "shift": _variant(
        "shift", "сдвиг строки одним числом: L + (log t − s) — сначала поправка строки, потом одно сложение",
        shift=True),
    "norm": _variant(
        "norm", "маргиналы как распределения (сумма 1), как в пакете: веса E/ΣE, цели t/ΣE", norm=True),
    "norm_mul": _variant(
        "norm_mul", "нормированные веса множителем под суммой: m + log Σ (E_j/ΣE)·exp(L_j − m) — нормировка строк "
                    "Алгоритма 1 в мультипликативной форме со сдвигом на максимум", norm=True, mul=True),
    "lae": _variant(
        "lae", "столбцы двух строк через torch.logaddexp(L_0, L_1) (log1p-форма) вместо logsumexp", col="lae"),
    "logsig": _variant(
        "logsig", "столбцы двух строк через logsigmoid(±(L_0 − L_1)): выход — exp(logsigmoid(L_0 − L_1))",
        col="logsig"),
    "f64": _variant(
        "f64", "всё во float64 (аккуратная реализация), выход приводится к float32", f64=True),
    "colfirst": _variant(
        "colfirst", "начальная нормировка столбцов до итераций, как в dense v2 пакета (без фиктивных переменных, "
                    "+1e-7 и раннего останова), дальше Алгоритм 1", colfirst=True),
    "official": _official,
    "v1": _v1,
}


def set_linsat(name):
    """Безусловно ставит VARIANTS[name] в атрибут linsat_layer загруженного ms_pred.glacier.joint_model (его глобал
    вызывает JointModel.node_ranking) → функция. Неизвестное имя — KeyError; модуль не загружен — RuntimeError."""
    if not isinstance(name, str) or name not in VARIANTS:
        raise KeyError(f"неизвестный вариант LinSAT {name!r}; есть: {', '.join(VARIANTS)}")
    jm = sys.modules.get(JOINT_MODEL)
    if jm is None:
        raise RuntimeError(f"{JOINT_MODEL} не загружен: set_linsat вызывается после подключения вендора")
    fn = VARIANTS[name]
    jm.linsat_layer = fn
    if jm.linsat_layer is not fn:
        raise RuntimeError(f"не удалось установить вариант LinSAT {name!r}")
    return fn


def active_linsat():
    """Имя варианта, стоящего сейчас в joint_model.linsat_layer, или None (модуль не загружен или стоит не наш)."""
    jm = sys.modules.get(JOINT_MODEL)
    fn = getattr(jm, "linsat_layer", None)
    return next((k for k, v in VARIANTS.items() if v is fn), None)
