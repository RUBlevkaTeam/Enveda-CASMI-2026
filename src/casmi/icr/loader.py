"""Загрузчик вендора ICEBERG (docs/icr-spec.md §2.2, §2.3, §2.6, §2.8; docs/icr-design.md §2.4).

load_iceberg(vendor_root, *, stub_pl=False) готовит процесс раннера и импортирует путь ICEBERG вендора ms-pred 708148c2
(icr/vendor) — шаги 1–7 дизайна §2.4. Меняет состояние всего процесса (sys.modules, sys.meta_path): вызывает
api.setup_env в подпроцессе раннера, после того как поставил vendor_root первым в sys.path и выгрузил корни rdkit,
dgl, torch_scatter, ms_pred, pytorch_lightning, pygmtools. Тесты зовут его тоже только в подпроцессе.

Уровень модуля — только stdlib и свои модули без torch: torch подтягивают dglsub.build() / tscatter.build() внутри
вызова.
"""
from __future__ import annotations

import importlib
import os
import sys

from . import dglsub, patches, stubs, tscatter

VENDOR_ROOT = 'ms_pred'       # корень пакета вендора
REPLACED_ROOTS = ('dgl', 'torch_scatter')    # корни, которые обслуживают наши замены (§2.2, §6)
ICEBERG_MODULES = ('ms_pred.nn_utils', 'ms_pred.iceberg.gen_model', 'ms_pred.iceberg.inten_model',
                   'ms_pred.iceberg.joint_model')   # путь ICEBERG; joint_model подтягивает magma.run_magma


class VendorProvenanceError(ImportError):
    """Модуль ms_pred* загружен не из vendor_root (дизайн §2.4 п.6): чужой ms-pred победил в sys.path, или запись в
    sys.modules поставлена в обход вендора."""


def _unload(root):
    for name in [k for k in sys.modules if k == root or k.startswith(root + '.')]:
        del sys.modules[name]


def _forms(path):
    """Два написания пути: abspath (симлинки не раскрываются — файлы icr/vendor указывают в glft/vendor) и путь с
    раскрытым каталогом, но не самим файлом (раскладка ноутбука: ICE_PKG/icr — симлинк на датасет)."""
    a = os.path.abspath(path)
    return a, os.path.join(os.path.realpath(os.path.dirname(a)), os.path.basename(a))


def _inside(path, root):
    """path лежит под root (в любом из двух написаний _forms; root — каталог, раскрытый целиком)."""
    roots = {os.path.abspath(root), os.path.realpath(root)}
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for p in _forms(path) for r in roots)


def check_provenance(vendor_root):
    """Шаг 6 дизайна §2.4. У каждого загруженного модуля ms_pred* с __file__ файл лежит под vendor_root; у пакетов-
    пространств имён (без __file__, iceberg / magma) под vendor_root лежит каждый элемент __path__; плейсхолдеры
    (stubs.PLACEHOLDER_MARK) пропускаются; иная запись без файла — тоже ошибка. → отсортированный список проверенных
    имён; нарушение → VendorProvenanceError со списком модулей."""
    bad, seen = [], []
    for name, mod in sorted(sys.modules.items()):
        if not (name == VENDOR_ROOT or name.startswith(VENDOR_ROOT + '.')) or mod is None:
            continue
        if getattr(mod, stubs.PLACEHOLDER_MARK, False):
            continue
        seen.append(name)
        file = getattr(mod, '__file__', None)
        if file is not None:
            if not _inside(file, vendor_root):
                bad.append(f'{name}: {file}')
            continue
        paths = getattr(mod, '__path__', None)
        if paths is None:
            bad.append(f'{name}: нет __file__ и __path__')
            continue
        paths = list(paths)
        outside = [p for p in paths if not _inside(p, vendor_root)]
        if not paths or outside:
            bad.append(f'{name}: __path__ {paths}')
    if bad:
        raise VendorProvenanceError(f'модули ms_pred не из вендора {vendor_root}: {bad}')
    return seen


def load_iceberg(vendor_root, *, stub_pl=False):
    """Окружение и вендор ICEBERG (дизайн §2.4, шаги 1–7) → список корней, заглушённых absent (в порядке
    stubs.ABSENT_ROOTS; для строки лога «stubbed (absent) modules»).

    1. sys.modules: семейство dgl из dglsub.build() и torch_scatter из tscatter.build() (прежние записи этих корней
       выгружаются); при stub_pl — заглушка pytorch_lightning (диагностика --icr-stub-pl).
    2. Ровно корни stubs.ABSENT_ROOTS (pygmtools, h5py, multiprocess, platformdirs): сначала настоящий импорт, при любом
       BaseException записи корня удаляются и он отдаётся absent-заглушкой (§2.3 п.3). Остальное (einops, tqdm, pandas,
       rdkit, настоящий PL, …) импортируется обычным образом, сбой громкий.
    3. Плейсхолдеры трёх модулей ms-pred — первым элементом sys.meta_path; блок ray.
    4. import ms_pred.common, затем patches.redirect_cache() — до любой проверки SMILES (§2.8).
    5. import ms_pred.nn_utils и ms_pred.iceberg.{gen_model, inten_model, joint_model}.
    6. check_provenance(vendor_root).
    vendor_root должен стоять в sys.path раньше любого другого ms_pred (это делает api.setup_env), иначе шаг 6
    падает."""
    vendor_root = os.path.abspath(os.fspath(vendor_root))
    # 1. замены DGL / torch_scatter (§2.2: установленные в образе пакеты победить не должны), PL-заглушка
    for root in REPLACED_ROOTS:
        _unload(root)
    sys.modules.update(dglsub.build())
    sys.modules['torch_scatter'] = tscatter.build()
    if stub_pl:
        stubs.install_pl_stub()
    # 2. четыре необязательных корня: настоящий импорт или absent
    stubbed = [root for root in stubs.ABSENT_ROOTS if stubs.import_or_absent(root)]
    # 3. плейсхолдеры первыми в sys.meta_path, блок ray
    stubs.install_placeholders()
    stubs.block_ray()
    # 4. ms_pred.common и перенаправление кэша правил до первой проверки SMILES
    importlib.import_module('ms_pred.common')
    patches.redirect_cache()
    # 5. путь ICEBERG
    for name in ICEBERG_MODULES:
        importlib.import_module(name)
    # 6. происхождение
    check_provenance(vendor_root)
    # 7.
    return stubbed
