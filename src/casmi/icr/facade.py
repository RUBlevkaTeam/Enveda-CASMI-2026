"""icr_runner.py — фасад раннера ICEBERG casmi-icr (docs/icr-spec.md §1.1, §2.5; docs/icr-design.md §1.3, §1.4, §2.2).
В датасете — icr_facade.py; ноутбук копирует его в <ICE_PKG>/icr_runner.py, рядом с каталогом icr/.

Пакет icr грузится по пути под приватным именем _icr_pkg (spec_from_file_location с submodule_search_locations, как
glr/facade.py): имя casmi в процессе раннера не нужно, sys.path не меняется. Импорт тянет только stdlib, numpy и (если
есть) numba через _glr.kernels; torch, RDKit, замены DGL / torch_scatter и вендор — позже, в setup_env / load_models,
поэтому CUBLAS_WORKSPACE_CONFIG из main успевает встать до импорта torch.
CLI: python icr_runner.py PKG INP OUT [опции] → код выхода api.main.

Первым делом, до остальных импортов, выключается запись байткода (sys.dont_write_bytecode) на весь процесс: site колёс
лежит в /kaggle/working и попадает в выход кернела (§2.5).
"""
import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import os  # noqa: E402

_NAME = '_icr_pkg'
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'icr')

if _NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_NAME, os.path.join(_DIR, '__init__.py'),
                                                   submodule_search_locations=[_DIR])
    sys.modules[_NAME] = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(sys.modules[_NAME])
    except BaseException:
        del sys.modules[_NAME]
        raise

from _icr_pkg.api import *  # noqa: E402,F401,F403
from _icr_pkg.api import main  # noqa: E402,F401

if __name__ == '__main__':
    sys.exit(main())
