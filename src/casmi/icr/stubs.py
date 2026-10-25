"""Заглушки окружения раннера ICEBERG (docs/icr-spec.md §2.3, §2.7; docs/icr-design.md §2.4): absent-заглушка
необязательных пакетов, плейсхолдеры трёх модулей ms-pred вне пути инференса, блок ray и заглушка pytorch_lightning
(только диагностика --icr-stub-pl).

Наш код (MIT); от casmi.glft.msp во время работы не зависит. Приёмы те же (искатели в sys.meta_path, модули-заглушки),
но семантика absent своя — по спецификации §2.3 п.4: заглушка ложна, итерация пустая, атрибут модуля с заглавной буквы —
наследуемый класс (msp._Absent, наоборот, падает на bool / iter / len).

Уровень модуля — только stdlib; torch импортируется внутри build_pl_stub. install_absent, import_or_absent,
install_placeholders, block_ray и install_pl_stub меняют состояние всего процесса (sys.modules, sys.meta_path): их
вызывает loader.load_iceberg в подпроцессе раннера, тесты — тоже в подпроцессе. make_absent_module, build_pl_stub и
классы заглушек ничего не ставят.

Искатели модуля стоят в sys.meta_path раньше PathFinder, поэтому обслуживаемые ими имена не доходят ни до site, ни до
образа. Множества имён у искателей не пересекаются, и порядок между ними на результат не влияет; по дизайну (§2.4 п.3)
плейсхолдеры — первый элемент sys.meta_path, остальные искатели встают сразу за ними.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import sys
import types

# §2.3 п.3 (F-ice-3): ровно эти корни сначала импортируются по-настоящему, а при любом BaseException отдаются
# absent-заглушкой. Остальные модули (einops, tqdm, pandas, rdkit, настоящий PL, …) импортируются обычным образом.
ABSENT_ROOTS = ('pygmtools', 'h5py', 'multiprocess', 'platformdirs')
# §2.3 п.2: модули ms-pred вне пути инференса → пустые модули; у plot_utils — функции-пустышки, которые реэкспортирует
# ms_pred.common (from .plot_utils import plot_mol_as_vector, plot_compare_ms, plot_ms).
PLACEHOLDERS = {'ms_pred.common.plot_utils': ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms'),
                'ms_pred.nn_utils.tune_utils': (),
                'ms_pred.nn_utils.base_hyperopt': ()}
BLOCKED_ROOTS = ('ray',)       # «не установлен», даже если пакет есть: ms-pred пропускает модули тюнинга сам
PL_ROOT = 'pytorch_lightning'
PL_STUB = 'icr stub'           # значение meta['pl'] под заглушкой PL (docs/icr-design.md §2.3 п.8)
ABSENT_MARK = '__icr_absent__'           # метка модуля-заглушки absent
PLACEHOLDER_MARK = '__icr_placeholder__'  # метка плейсхолдера (проверка происхождения вендора её пропускает)
STUB_MARK = '__icr_stub__'               # метка модулей заглушки PL


# ------------------------------------------------------------------------------------------------- absent ----
class AbsentStub:
    """Объект-заглушка (§2.3 п.4, F-ice-11).

    - ложен в логическом контексте; итерация пустая; len() = 0 (у эталона не определён, на пути не вызывается — §10);
    - вызов с любыми аргументами и элемент по любому индексу — новый объект-заглушка; присваивание элемента ничего не
      делает;
    - атрибуты, которые есть у типа (__class__, __init__, …), работают обычным образом; отсутствующий атрибут с именем
      на '__' → AttributeError; любой иной отсутствующий атрибут — новый объект-заглушка (не кэшируется).

    Классы-заглушки (атрибуты модуля-заглушки с заглавной буквы) — наследники этого типа: вызываются с любыми
    аргументами, от них можно наследоваться, их экземпляры ведут себя ровно как объекты-заглушки. Атрибуты самого класса
    — обычные атрибуты типа: отсутствующий даёт AttributeError."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(f'absent-заглушка icr: нет атрибута {name!r}', name=name, obj=self)
        return AbsentStub()

    def __call__(self, *args, **kwargs):
        return AbsentStub()

    def __getitem__(self, key):
        return AbsentStub()

    def __setitem__(self, key, value):
        pass

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __repr__(self):
        return f'<icr absent {type(self).__qualname__}>'


def _absent_class(name, module):
    """Новый класс-заглушка: наследник AbsentStub с именем name, модуль — module."""
    return type(name, (AbsentStub,), {'__module__': module, '__qualname__': name,
                                      '__doc__': 'Класс-заглушка icr (docs/icr-spec.md §2.3 п.4).'})


class AbsentModule(types.ModuleType):
    """Модуль-заглушка (§2.3 п.4): пакет (__path__ = []), любой подмодуль корня — такая же заглушка (её отдаёт искатель
    install_absent). Существующий атрибут (__name__, __path__, …) возвращается обычным образом; отсутствующий с именем
    на '__' → AttributeError; иное имя создаётся при первом обращении и кэшируется на модуле: если первый символ —
    заглавная буква, это новый класс-наследник AbsentStub, иначе — новый объект-заглушка."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(f'absent-модуль icr {self.__name__!r}: нет атрибута {name!r}', name=name, obj=self)
        value = _absent_class(name, self.__name__) if name[:1].isupper() else AbsentStub()
        setattr(self, name, value)
        return value


def make_absent_module(name):
    """Модуль-заглушка с именем name (пакет, помечен ABSENT_MARK). В sys.modules не ставится."""
    module = AbsentModule(name)
    module.__path__ = []
    setattr(module, ABSENT_MARK, True)
    return module


def is_absent(obj):
    """Модуль-заглушка absent, объект- или класс-заглушка."""
    if isinstance(obj, AbsentModule) or isinstance(obj, AbsentStub):
        return True
    return isinstance(obj, type) and issubclass(obj, AbsentStub)


class _AbsentFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Искатель и загрузчик absent-корней: сам корень и любой его подмодуль получают make_absent_module (пакет без
    файлов, поэтому подмодули снова приходят сюда)."""

    def __init__(self):
        self.roots = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] not in self.roots:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return make_absent_module(spec.name)

    def exec_module(self, module):
        """Тела у заглушки нет: всё поставил create_module."""


# ----------------------------------------------------------------------------------------- плейсхолдеры, ray ----
def _noop(name, module):
    def fn(*args, **kwargs):
        return None
    fn.__name__ = fn.__qualname__ = name
    fn.__module__ = module
    fn.__doc__ = 'Пустышка icr: принимает что угодно, возвращает None (docs/icr-spec.md §2.3 п.2).'
    return fn


class _PlaceholderFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Модули PLACEHOLDERS приходят пустыми, исходник вендора не исполняется: в модуле только функции-пустышки из
    таблицы и метка PLACEHOLDER_MARK. Ищется точное имя; другие модули ms-pred не затрагиваются."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PLACEHOLDERS:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None                     # обычный пустой модуль

    def exec_module(self, module):
        for fn in PLACEHOLDERS[module.__name__]:
            setattr(module, fn, _noop(fn, module.__name__))
        module.__doc__ = 'Плейсхолдер icr: модуль ms-pred вне пути инференса ICEBERG (docs/icr-design.md §2.4).'
        setattr(module, PLACEHOLDER_MARK, True)


class _BlockFinder(importlib.abc.MetaPathFinder):
    """Корни roots «не установлены»: импорт корня или подмодуля → ModuleNotFoundError с name = корень."""

    def __init__(self, roots):
        self.roots = frozenset(roots)

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.partition('.')[0]
        if root in self.roots:
            raise ModuleNotFoundError(f'No module named {root!r} (заблокирован icr)', name=root)
        return None


# ------------------------------------------------------------------------------------ sys.modules и meta_path ----
def _unload(root):
    """Убирает из sys.modules корень root и все его подмодули (в том числе записи None)."""
    for name in [k for k in sys.modules if k == root or k.startswith(root + '.')]:
        del sys.modules[name]


def _finder(cls):
    """Наш искатель класса cls из sys.meta_path или None."""
    for f in sys.meta_path:
        if type(f) is cls:
            return f
    return None


def _insert(finder):
    """Ставит искатель перед всеми прочими, но после плейсхолдеров, если те стоят первыми."""
    at = 1 if sys.meta_path and type(sys.meta_path[0]) is _PlaceholderFinder else 0
    sys.meta_path.insert(at, finder)


# ------------------------------------------------------------------------------------------------------ API ----
def install_absent(root):
    """Корень root (имя без точек) и все его подмодули обслуживает absent-заглушка (§2.3 п.3–4).

    Записи root и root.* удаляются из sys.modules; root добавляется в общий absent-искатель (один на процесс, ставится в
    sys.meta_path раньше PathFinder при первом вызове). → модуль-заглушка root, уже в sys.modules. Повторный вызов для
    того же корня ничего не меняет, кроме выгрузки ранее созданных подмодулей-заглушек."""
    if not isinstance(root, str) or not root or '.' in root:
        raise ValueError(f'install_absent: нужен корень пакета без точек, получено {root!r}')
    _unload(root)
    finder = _finder(_AbsentFinder)
    if finder is None:
        finder = _AbsentFinder()
        _insert(finder)
    finder.roots.add(root)
    return importlib.import_module(root)


def import_or_absent(root):
    """Правило §2.3 п.3 для одного корня: сначала настоящий импорт root; при любом BaseException (не только ImportError)
    — install_absent(root). → True, если root теперь обслуживает absent-заглушка (в том числе уже стоявшая до вызова),
    False — если импортирован настоящий модуль.

    Применять только к корням ABSENT_ROOTS: сбой остальных модулей должен быть громким."""
    try:
        module = importlib.import_module(root)
    except BaseException:
        install_absent(root)
        return True
    return is_absent(module)


def absent_roots():
    """Отсортированный список корней, которые обслуживает absent-искатель процесса (для строки лога)."""
    finder = _finder(_AbsentFinder)
    return sorted(finder.roots) if finder is not None else []


def install_placeholders():
    """Ставит искатель плейсхолдеров первым элементом sys.meta_path (прежний наш искатель, если был, убирается) и
    выгружает из sys.modules уже загруженные модули PLACEHOLDERS без метки. Вызывать до импорта ms_pred: модули
    ms_pred.common и ms_pred.nn_utils берут имена плейсхолдеров при своём импорте. → кортеж имён плейсхолдеров."""
    sys.meta_path[:] = [f for f in sys.meta_path if type(f) is not _PlaceholderFinder]
    sys.meta_path.insert(0, _PlaceholderFinder())
    for name in PLACEHOLDERS:
        module = sys.modules.get(name)
        if name in sys.modules and not getattr(module, PLACEHOLDER_MARK, False):
            del sys.modules[name]
    return tuple(PLACEHOLDERS)


def block_ray():
    """Корни BLOCKED_ROOTS (ray) «не установлены»: записи ray и ray.* удаляются из sys.modules, импорт корня или
    подмодуля дальше даёт ModuleNotFoundError с name='ray' (ms-pred ловит именно его и пропускает модули тюнинга).
    Повторный вызов искатель не дублирует."""
    for root in BLOCKED_ROOTS:
        _unload(root)
    if _finder(_BlockFinder) is None:
        _insert(_BlockFinder(BLOCKED_ROOTS))


# ------------------------------------------------------------------------------------- pytorch_lightning ----
class AttributeDict(dict):
    """dict с доступом к ключам как к атрибутам (hparams)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _identity(fn):
    return fn


def _init_args(frame):
    """Аргументы __init__ кадра frame: именованные параметры, кроме первого (self), и содержимое **kwargs."""
    info = inspect.getargvalues(frame)
    hp = {name: info.locals[name] for name in info.args[1:] if name in info.locals}
    extra = info.locals.get(info.keywords) if info.keywords else None
    if isinstance(extra, dict):
        hp.update(extra)
    return hp


def _stub_module(name, package=True):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=package)
    if package:
        module.__path__ = []           # подмодулей, кроме поставленных здесь, нет: импорт другого — громкая ошибка
    setattr(module, STUB_MARK, True)
    return module


def build_pl_stub():
    """Семейство модулей заглушки pytorch_lightning (диагностика --icr-stub-pl; спец. §2.7, дизайн §2.4).
    → {имя: модуль} для pytorch_lightning, pytorch_lightning.utilities, pytorch_lightning.loggers,
    pytorch_lightning.loggers.logger; в sys.modules ничего не ставится. Импортирует torch.

    Поверхность — ровно то, что берёт вендор ICEBERG:
    - pytorch_lightning.LightningModule — наследник torch.nn.Module: save_hyperparameters, hparams, freeze / unfreeze,
      log (ничего не делает), device;
    - pytorch_lightning.utilities.rank_zero_only, pytorch_lightning.loggers.logger.Logger и rank_zero_experiment —
      уровень импорта ms_pred.common.misc_utils (LightningLoggerBase нет, как в PL ≥ 1.9: вендор берёт ветку
      loggers.logger).
    Все модули — пакеты с пустым __path__ и меткой STUB_MARK."""
    import torch

    class LightningModule(torch.nn.Module):
        """Подмножество LightningModule, которое ICEBERG использует вне Trainer: save_hyperparameters в __init__
        FragGNN / IntenGNN, freeze на каждом JointModel.predict_mol."""

        def save_hyperparameters(self, *args, ignore=None, frame=None, logger=True):
            """→ self.hparams (AttributeDict). Без аргументов — аргументы __init__ вызывающего кадра (именованные
            параметры кроме self и содержимое **kwargs); строки — только эти имена; один dict — сам словарь; ignore —
            имя или имена, которые не сохраняются. logger не используется."""
            if frame is None:
                frame = inspect.currentframe().f_back
            if len(args) == 1 and isinstance(args[0], dict):
                hp = dict(args[0])
            else:
                init = _init_args(frame)
                hp = {name: init[name] for name in args} if args else init
            skip = {ignore} if isinstance(ignore, str) else set(ignore or ())
            self.__dict__['_hparams'] = AttributeDict((k, v) for k, v in hp.items() if k not in skip)

        @property
        def hparams(self):
            return self.__dict__.setdefault('_hparams', AttributeDict())

        def freeze(self):
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

        def unfreeze(self):
            for p in self.parameters():
                p.requires_grad = True
            self.train()

        def log(self, *args, **kwargs):
            return None

        @property
        def device(self):
            for p in self.parameters():
                return p.device
            return torch.device('cpu')

    class Logger:
        """База логгеров PL: от неё наследуется ConsoleLogger ms-pred на уровне импорта; на пути инференса не нужна."""

    pl = _stub_module(PL_ROOT)
    utilities = _stub_module(PL_ROOT + '.utilities')
    loggers = _stub_module(PL_ROOT + '.loggers')
    logger = _stub_module(PL_ROOT + '.loggers.logger', package=False)
    LightningModule.__module__, LightningModule.__qualname__ = pl.__name__, 'LightningModule'
    Logger.__module__, Logger.__qualname__ = logger.__name__, 'Logger'
    utilities.rank_zero_only = _identity
    logger.Logger, logger.rank_zero_experiment = Logger, _identity
    loggers.logger, loggers.Logger = logger, Logger
    pl.LightningModule, pl.utilities, pl.loggers = LightningModule, utilities, loggers
    return {m.__name__: m for m in (pl, utilities, loggers, logger)}


def install_pl_stub():
    """Ставит build_pl_stub() в sys.modules вместо pytorch_lightning: сначала выгружаются все записи pytorch_lightning*
    (настоящий PL, если был загружен). Импорт других подмодулей PL дальше — ModuleNotFoundError. → отсортированный
    список имён поставленных модулей."""
    _unload(PL_ROOT)
    modules = build_pl_stub()
    sys.modules.update(modules)
    return sorted(modules)
