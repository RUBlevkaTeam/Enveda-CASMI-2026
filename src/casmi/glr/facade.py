"""gl_runner.py — фасад раннера GLACIER casmi-glr (docs/glr-spec.md §1.1, §1.8, §1.9); в пакет ноутбука копируется как
<GL_PKG>/gl_runner.py, рядом с каталогом glr/.

Пакет glr грузится по пути под приватным именем _glr_pkg: имя casmi в процессе ноутбука занято чужим пакетом, sys.path
не меняется. Импорт тянет только stdlib, numpy и (если есть) numba; torch и RDKit — позже, в setup_env / load_model.
CLI: python gl_runner.py PKG INP OUT [опции]; как модуль (драйвер N1) отдаёт имена glr.api.

Первым делом, до остальных импортов, выключается запись байткода (sys.dont_write_bytecode) на весь процесс — и в CLI,
и при загрузке модулем: иначе __pycache__ появляется у пакета glr и у модулей из site колёс (/kaggle/working/ice_site),
то есть в выходе кернела. Так же ведёт себя эталон (docs/glr-spec.md, поправки).
"""
import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import os  # noqa: E402

_NAME = '_glr_pkg'
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'glr')

if _NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_NAME, os.path.join(_DIR, '__init__.py'),
                                                   submodule_search_locations=[_DIR])
    sys.modules[_NAME] = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(sys.modules[_NAME])
    except BaseException:
        del sys.modules[_NAME]
        raise

from _glr_pkg.api import *  # noqa: E402,F401,F403
from _glr_pkg.api import _CANON, HAVE_NUMBA, main  # noqa: E402,F401

if __name__ == '__main__':
    sys.exit(main())
