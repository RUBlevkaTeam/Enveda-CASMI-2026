"""Загрузка вендора ms-pred (GLACIER) без DGL / torch_scatter / pygmtools / pytorch_lightning.

Вендор (src/casmi/glft/vendor, NOTICE.md): подмножество coleygroup/ms-pred (MIT, коммит 708148c2) и LinSATNet (MIT,
Thinklab-SJTU, v0.1.3) — файлы без изменений. Сторонние пакеты, которых на Kaggle нет или которые нужны только вне пути
GLACIER, заменяются здесь своими модулями (sys.modules, только в процессе, вызвавшем load()):
  dgl              — graph() / DGLGraph (ndata, edata, edges, num_nodes, num_edges): путь GLACIER использует DGL только для
                     PE случайного блуждания (TreeProcessor.get_pe_for_tensor → nn_utils.random_walk_pe, плотная ветка);
                     прочие имена (dgl.nn, dgl.function, dgl.backend) — заглушки уровня импорта: вызов на пути GLACIER не
                     нужен, а вне его (GNN-корень, ICEBERG) — ошибка при первом обращении к результату;
  torch_scatter    — scatter (sum / mean / max / min) и scatter_max на torch.scatter_reduce;
  pygmtools        — sinkhorn (лог-пространство, батч с n1 / n2; для контрастного члена CF) и hungarian (scipy);
  pytorch_lightning — LightningModule (nn.Module + save_hyperparameters / hparams / log / freeze), Trainer-заглушка,
                     utilities.rank_zero_only, loggers.logger (Logger, rank_zero_experiment — уровень импорта);
  ray              — «не установлен» (необязательные модули тюнинга ms-pred пропускаются сами);
  einops, h5py, multiprocess, matplotlib, seaborn, cairosvg — если не установлены, заглушки уровня импорта (на пути
                     GLACIER не используются).
load(inference=True) — путь инференса (раннер casmi.glr): модули ms-pred вне него (common.plot_utils,
nn_utils.tune_utils, nn_utils.base_hyperopt) не исполняются, вместо них пустые модули (у plot_utils — пустышки plot_*,
которые реэкспортирует ms_pred.common). Импорт вендора тогда не трогает matplotlib, seaborn, rdkit.Chem.Draw, ray, yaml.
Вызывать load() в отдельном процессе (раннер, обучение): подмена модулей глобальна для процесса.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import sys
import types
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"
MS_PRED_COMMIT = "708148c2a8eb0c32120644436fefd2fe90cd2214"
LINSAT_COMMIT = "bf4a44a6b0f5aa241dfb1a623426c573378e9aa2"
BLOCKED = ("ray",)
OPTIONAL = ("einops", "h5py", "multiprocess", "matplotlib", "seaborn", "cairosvg", "platformdirs", "tqdm")
# load(inference=True): модуль вендора → имена функций-пустышек в нём
INFERENCE_PLACEHOLDERS = {"ms_pred.common.plot_utils": ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"),
                          "ms_pred.nn_utils.tune_utils": (),
                          "ms_pred.nn_utils.base_hyperopt": ()}
_LOADED = False


# ---------------- заглушки уровня импорта ----------------

class _Absent:
    """Имя стороннего модуля, которое на пути GLACIER не используется: импорт и атрибуты допустимы (базовые классы,
    декораторы, константы уровня модуля), вызов возвращает такую же заглушку, а логическая проверка, итерация и
    арифметика — ошибка с именем (тихо проглотить использование нельзя)."""

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Absent(f"{self._name}.{k}")

    def __call__(self, *a, **k):
        return _Absent(f"{self._name}()")

    def __mro_entries__(self, bases):
        return (type(self._name.rsplit(".", 1)[-1], (object,), {"__init__": _absent_init(self._name)}),)

    def _fail(self, *a, **k):
        raise NotImplementedError(f"{self._name}: не поддерживается (заглушка casmi.glft.msp)")

    __bool__ = __iter__ = __len__ = __add__ = __mul__ = __getitem__ = _fail


def _absent_init(name):
    def init(self, *a, **k):
        raise NotImplementedError(f"{name}: не поддерживается (заглушка casmi.glft.msp)")
    return init


class _AbsentModule(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        v = _Absent(f"{self.__name__}.{k}")
        setattr(self, k, v)
        return v


class _AbsentFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Искатель и загрузчик в одном объекте: любое имя с корнем из roots (сам корень и все его подмодули) получает
    модуль-заглушку _AbsentModule. Заглушка оформлена пакетом с пустым __path__, поэтому и подмодули приходят
    сюда."""

    def __init__(self, roots):
        self.roots = set(roots)

    def _serves(self, name):
        return name.partition(".")[0] in self.roots

    def find_spec(self, name, path=None, target=None):
        # spec без origin (у загрузчика нет файла), помечен пакетом
        return importlib.util.spec_from_loader(name, self, is_package=True) if self._serves(name) else None

    def create_module(self, spec):
        stub = _AbsentModule(spec.name)
        stub.__path__ = []              # пакет без файлов: подмодули ищутся снова через meta_path
        stub.__casmi_absent__ = True    # метка заглушки (по ней видно, какие корни подменены)
        return stub

    def exec_module(self, module):
        """Тела у заглушки нет: всё нужное поставил create_module."""


class _BlockFinder(importlib.abc.MetaPathFinder):
    """Корни roots «не установлены» (ModuleNotFoundError с name = корень), даже если пакет есть: необязательные модули
    тюнинга ms-pred (ray) ловят именно это и пропускаются."""

    def __init__(self, roots):
        self.roots = set(roots)

    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root in self.roots:
            raise ModuleNotFoundError(f"No module named {root!r} (casmi.glft.msp)", name=root)
        return None


def _do_nothing(name):
    def fn(*a, **k):
        return None
    fn.__name__ = fn.__qualname__ = name
    return fn


class _PlaceholderFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Модули из таблицы {имя: функции} приходят пустыми, исходник вендора не исполняется: в модуле есть только
    функции-пустышки (принимают что угодно, возвращают None). Ищется точное имя модуля, подмодули не затрагиваются."""

    def __init__(self, table):
        self.table = {k: tuple(v) for k, v in table.items()}

    def find_spec(self, name, path=None, target=None):
        if name not in self.table:
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return None                     # обычный пустой модуль

    def exec_module(self, module):
        for fn in self.table[module.__name__]:
            setattr(module, fn, _do_nothing(fn))
        module.__casmi_placeholder__ = True


# ---------------- dgl ----------------

def _make_dgl():
    import torch

    dgl = _AbsentModule("dgl")
    dgl.__path__ = []

    class DGLGraph:
        """Минимальный граф: рёбра (src, dst), данные вершин / рёбер — словари тензоров."""

        def __init__(self, src, dst, num_nodes=None):
            self._src = torch.as_tensor(list(src) if not hasattr(src, "__len__") else src, dtype=torch.int64)
            self._dst = torch.as_tensor(list(dst) if not hasattr(dst, "__len__") else dst, dtype=torch.int64)
            n = int(num_nodes) if num_nodes is not None else (
                int(max(self._src.max(), self._dst.max())) + 1 if len(self._src) else 0)
            self._n = n
            self.ndata, self.edata = {}, {}

        def edges(self):
            return self._src, self._dst

        def num_nodes(self):
            return self._n

        def num_edges(self):
            return int(len(self._src))

        @property
        def device(self):
            return self._src.device

    def graph(data, num_nodes=None, **_):
        src, dst = data
        src = torch.as_tensor(src if len(src) else [], dtype=torch.int64)
        dst = torch.as_tensor(dst if len(dst) else [], dtype=torch.int64)
        return DGLGraph(src, dst, num_nodes)

    dgl.DGLGraph, dgl.graph = DGLGraph, graph
    subs = {}
    for name in ("nn", "function", "backend", "backend.pytorch", "nn.pytorch"):
        m = _AbsentModule(f"dgl.{name}")
        m.__path__ = []
        subs[name] = m
    dgl.nn, dgl.function, dgl.backend = subs["nn"], subs["function"], subs["backend"]
    subs["backend"].pytorch = subs["backend.pytorch"]
    subs["nn"].pytorch = subs["nn.pytorch"]
    return dgl, {f"dgl.{k}": v for k, v in subs.items()}


# ---------------- torch_scatter ----------------

def _make_torch_scatter():
    import torch

    ts = types.ModuleType("torch_scatter")

    def _prep(src, index, dim, dim_size):
        dim = dim if dim >= 0 else src.dim() + dim
        if index.dim() != src.dim():
            shape = [1] * src.dim()
            shape[dim] = -1
            index = index.view(shape).expand_as(src)
        size = list(src.shape)
        size[dim] = int(index.max()) + 1 if dim_size is None and index.numel() else (dim_size or 0)
        return dim, index, size

    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        dim, index, size = _prep(src, index, dim, dim_size)
        red = {"sum": "sum", "add": "sum", "mean": "mean", "max": "amax", "min": "amin", "mul": "prod"}[reduce]
        o = torch.zeros(size, dtype=src.dtype, device=src.device)
        return o.scatter_reduce(dim, index, src, reduce=red, include_self=False)

    def scatter_max(src, index, dim=-1, out=None, dim_size=None):
        """(максимумы, argmax) как torch_scatter: пустые позиции — 0, их argmax — размер измерения src."""
        dim, idx, size = _prep(src, index, dim, dim_size)
        o = torch.zeros(size, dtype=src.dtype, device=src.device)
        val = o.scatter_reduce(dim, idx, src, reduce="amax", include_self=False)
        arg = torch.full(size, src.shape[dim], dtype=torch.int64, device=src.device)
        pos = torch.arange(src.shape[dim], device=src.device)
        shape = [1] * src.dim()
        shape[dim] = -1
        pos = pos.view(shape).expand_as(src)
        hit = src == val.gather(dim, idx)
        cand = torch.where(hit, pos, torch.full_like(pos, src.shape[dim]))
        arg = arg.scatter_reduce(dim, idx, cand, reduce="amin", include_self=True)
        return val, arg

    ts.scatter, ts.scatter_max = scatter, scatter_max
    ts.scatter_add = lambda src, index, dim=-1, out=None, dim_size=None: scatter(src, index, dim, None, dim_size, "sum")
    return ts


# ---------------- pygmtools ----------------

def sinkhorn(s, n1=None, n2=None, unmatch1=None, unmatch2=None, dummy_row=False, max_iter=10, tau=1.0,
             batched_operation=False, backend=None):
    """Sinkhorn в лог-пространстве по батчу [B, N1, N2] (поведение pygmtools.sinkhorn, backend pytorch, без
    unmatch / dummy_row): log s / tau, вне n1 × n2 — −inf; итерации чередуют нормировку строк (чётные) и столбцов;
    если n1 > n2 — считается на транспонированной матрице. → exp, вне n1 × n2 — 0."""
    import torch
    if unmatch1 is not None or unmatch2 is not None or dummy_row:
        raise NotImplementedError("sinkhorn: unmatch / dummy_row не поддерживаются")
    if s.dim() == 2:
        return sinkhorn(s.unsqueeze(0), n1, n2, max_iter=max_iter, tau=tau)[0]
    b, r, c = s.shape
    dev = s.device
    n1 = torch.full((b,), r, dtype=torch.int64, device=dev) if n1 is None else torch.as_tensor(n1, device=dev)
    n2 = torch.full((b,), c, dtype=torch.int64, device=dev) if n2 is None else torch.as_tensor(n2, device=dev)
    out = torch.zeros_like(s)
    for i in range(b):
        a, k = int(n1[i]), int(n2[i])
        x = s[i, :a, :k] / tau
        tr = a > k
        if tr:
            x = x.t()
        for it in range(max_iter):
            x = x - torch.logsumexp(x, dim=1 if it % 2 == 0 else 0, keepdim=True)
        x = x.exp()
        out[i, :a, :k] = x.t() if tr else x
    return out


def hungarian(s, n1=None, n2=None, backend=None, **_):
    """Максимальное паросочетание по весам s [B, N1, N2] (scipy.optimize.linear_sum_assignment) → 0/1-матрица."""
    import numpy as np
    import torch
    from scipy.optimize import linear_sum_assignment
    if s.dim() == 2:
        return hungarian(s.unsqueeze(0), n1, n2)[0]
    b, r, c = s.shape
    out = torch.zeros_like(s)
    x = s.detach().cpu().numpy()
    for i in range(b):
        a = r if n1 is None else int(n1[i])
        k = c if n2 is None else int(n2[i])
        rows, cols = linear_sum_assignment(-np.asarray(x[i, :a, :k], np.float64))
        out[i, rows, cols] = 1.0
    return out


def _make_pygmtools():
    m = types.ModuleType("pygmtools")
    m.sinkhorn, m.hungarian = sinkhorn, hungarian
    m.BACKEND = "pytorch"
    return m


# ---------------- pytorch_lightning ----------------

def _make_pl():
    import torch

    pl = types.ModuleType("pytorch_lightning")
    pl.__path__ = []
    util = types.ModuleType("pytorch_lightning.utilities")

    def rank_zero_only(fn):
        return fn

    util.rank_zero_only = rank_zero_only

    class AttributeDict(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError as e:
                raise AttributeError(k) from e

    class LightningModule(torch.nn.Module):
        """Подмножество API LightningModule, которое использует JointModel вне Trainer."""

        def save_hyperparameters(self, *args, **kwargs):
            frame = inspect.currentframe().f_back
            info = inspect.getargvalues(frame)
            hp = {}
            for name in info.args[1:]:
                hp[name] = info.locals[name]
            if info.keywords and isinstance(info.locals.get(info.keywords), dict):
                hp.update(info.locals[info.keywords])
            self._hparams = AttributeDict(hp)

        @property
        def hparams(self):
            return getattr(self, "_hparams", AttributeDict())

        def log(self, *a, **k):
            logs = self.__dict__.setdefault("_logged", {})
            if a:
                v = a[1] if len(a) > 1 else k.get("value")
                logs[a[0]] = float(v.detach()) if hasattr(v, "detach") else v

        def freeze(self):
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

        def unfreeze(self):
            for p in self.parameters():
                p.requires_grad = True
            self.train()

        @property
        def device(self):
            for p in self.parameters():
                return p.device
            return torch.device("cpu")

    class Trainer:
        def __init__(self, *a, **k):
            raise NotImplementedError("pytorch_lightning.Trainer: не поддерживается (свой цикл casmi.glft.train)")

    loggers = types.ModuleType("pytorch_lightning.loggers")
    loggers.__path__ = []
    logger = types.ModuleType("pytorch_lightning.loggers.logger")

    class Logger:
        """База логгеров (ConsoleLogger ms-pred наследует её на уровне импорта; на пути GLACIER не нужен)."""

    logger.Logger, logger.rank_zero_experiment = Logger, rank_zero_only
    loggers.logger = logger
    pl.LightningModule, pl.Trainer, pl.utilities, pl.loggers = LightningModule, Trainer, util, loggers
    return pl, {"pytorch_lightning.utilities": util, "pytorch_lightning.loggers": loggers,
                "pytorch_lightning.loggers.logger": logger}


# ---------------- загрузка ----------------

def _importable(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def load(site: str | None = None, inference: bool = False) -> types.ModuleType:
    """Подключает вендор и замены; → модуль ms_pred. Повторный вызов, пока ms_pred загружен, — без действий; если
    модули вендора выгружены (setup_env раннера glr выгружает их перед загрузкой), загрузка повторяется.

    inference=True — только путь инференса: модули INFERENCE_PLACEHOLDERS приходят пустыми (_PlaceholderFinder)."""
    global _LOADED
    if _LOADED and "ms_pred" in sys.modules:
        return sys.modules["ms_pred"]
    if site:
        sys.path.insert(0, str(site))
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    for k in [k for k in list(sys.modules) if k.split(".")[0] in ("ms_pred", "LinSATNet")]:
        del sys.modules[k]
    dgl, dsubs = _make_dgl()
    pl, psubs = _make_pl()
    sys.modules.update({"dgl": dgl, **dsubs, "torch_scatter": _make_torch_scatter(), "pygmtools": _make_pygmtools(),
                        "pytorch_lightning": pl, **psubs})
    for k in [k for k in list(sys.modules) if k.split(".")[0] in BLOCKED]:
        del sys.modules[k]
    sys.meta_path.insert(0, _BlockFinder(BLOCKED))
    absent = [m for m in OPTIONAL if not _importable(m)]
    if absent:
        sys.meta_path.insert(0, _AbsentFinder(absent))
    if inference and not any(isinstance(f, _PlaceholderFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PlaceholderFinder(INFERENCE_PLACEHOLDERS))
    import warnings
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    import ms_pred  # noqa: F401
    import ms_pred.glacier.joint_model  # noqa: F401
    import ms_pred.glacier.dataset  # noqa: F401
    import LinSATNet  # noqa: F401
    mod = sys.modules["LinSATNet"]
    if not str(getattr(mod, "__file__", "")).startswith(str(VENDOR)):
        raise ImportError(f"LinSATNet не из вендора: {mod.__file__}")
    if not str(sys.modules["ms_pred"].__file__).startswith(str(VENDOR)):
        raise ImportError(f"ms_pred не из вендора: {sys.modules['ms_pred'].__file__}")
    _LOADED = True
    return sys.modules["ms_pred"]


def vendor_files() -> list[Path]:
    return sorted(p for p in VENDOR.rglob("*.py"))
