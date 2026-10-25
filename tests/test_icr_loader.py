"""Загрузчик вендора ICEBERG (src/casmi/icr/loader.py; docs/icr-spec.md §2.2, §2.3, §2.6, §2.8; docs/icr-design.md §2.4
шаги 1–7, §6).

- load_iceberg ставит наши dgl / torch_scatter (а не установленные пакеты и не прежние записи), PL-заглушку при
  stub_pl, absent-заглушки ровно для корней, чей настоящий импорт падает (любым BaseException), плейсхолдеры первыми в
  sys.meta_path и блок ray; перенаправляет кэш правил до проверок SMILES; импортирует путь ICEBERG; возвращает список
  заглушённых корней (локально: pygmtools, h5py, multiprocess; platformdirs настоящий).
- Проверка происхождения: модули ms_pred* — из vendor_root (симлинки не раскрываются), iceberg / magma — пакеты-
  пространства имён под vendor_root; чужой корень и подставленная запись без файла → VendorProvenanceError.
- Сбой einops и настоящего PL громкий.

Всё — в подпроцессе с -B (пакет icr под приватным именем _icr_pkg, дизайн §1.4); tests/fixtures/icr_einops — в
PYTHONPATH подпроцесса (тестовый плейсхолдер einops).
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from casmi.icr import stubs as S

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / 'src/casmi/icr'
VENDOR = ICR / 'vendor'
EINOPS_FIXTURE = ROOT / 'tests/fixtures/icr_einops'
DGL_FAMILY = ['dgl', 'dgl.backend', 'dgl.backend.pytorch', 'dgl.function', 'dgl.nn', 'dgl.nn.pytorch']
ICEBERG = ['ms_pred.iceberg.gen_model', 'ms_pred.iceberg.inten_model', 'ms_pred.iceberg.joint_model',
           'ms_pred.magma.run_magma', 'ms_pred.nn_utils']

PRELUDE = r'''
import importlib, importlib.util, json, os, sys, types, warnings
ICR, VENDOR = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.loader as L
import _icr_pkg.patches as P
import _icr_pkg.stubs as S
import _icr_pkg.dglsub as D
import _icr_pkg.tscatter as T
warnings.filterwarnings('ignore', category=SyntaxWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
'''


def run_py(code, *args, cwd, pythonpath=(EINOPS_FIXTURE,), ok=True):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    if pythonpath:
        env['PYTHONPATH'] = os.pathsep.join(map(str, pythonpath))
    r = subprocess.run([sys.executable, '-B', '-c', PRELUDE + code, str(ICR), str(VENDOR), *map(str, args)],
                       capture_output=True, text=True, env=env, cwd=cwd, timeout=600)
    assert (r.returncode == 0) is ok, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1]) if ok else r


@functools.lru_cache(maxsize=None)
def _installed():
    """Какие пакеты установлены в окружении — в чистом подпроцессе: в процессе pytest другие тесты могут оставить в
    sys.modules свои заглушки (find_spec на них падает или врёт)."""
    roots = (*S.ABSENT_ROOTS, 'einops', 'pytorch_lightning')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    code = ('import importlib.util, json, sys; '
            'print(json.dumps({r: importlib.util.find_spec(r) is not None for r in sys.argv[1:]}))')
    r = subprocess.run([sys.executable, '-B', '-c', code, *roots], capture_output=True, text=True, env=env,
                       timeout=120, check=True)
    return json.loads(r.stdout)


def _real(root):
    return _installed()[root]


# --------------------------------------------------------------------------------------------- шаги 1–7 ----
_LOAD = r'''
real = {r: importlib.util.find_spec(r) is not None for r in S.ABSENT_ROOTS}
sys.modules['dgl.stale'] = types.ModuleType('dgl.stale')              # прежние записи корней замен выгружаются
sys.modules['torch_scatter.stale'] = types.ModuleType('torch_scatter.stale')
sys.path.insert(0, VENDOR)
stubbed = L.load_iceberg(VENDOR, stub_pl=True)
import ms_pred.nn_utils.nn_utils as nn_mod
import ms_pred.nn_utils.dgl_graph_ops as ops
import ms_pred.common.chem_utils as chem_utils
import pytorch_lightning as pl
mods = {k: v for k, v in sys.modules.items() if k == 'ms_pred' or k.startswith('ms_pred.')}
files = {k: getattr(v, '__file__', None) for k, v in mods.items()}
seen = L.check_provenance(VENDOR)
try:
    import ray
    ray_res = 'imported'
except ModuleNotFoundError as e:
    ray_res = e.name
print(json.dumps({
    'stubbed': stubbed, 'expected': [r for r in S.ABSENT_ROOTS if not real[r]],
    'absent_marks': {r: bool(getattr(sys.modules[r], S.ABSENT_MARK, False)) for r in S.ABSENT_ROOTS},
    'dgl_family': sorted(k for k in sys.modules if k == 'dgl' or k.startswith('dgl.')),
    'scatter_family': sorted(k for k in sys.modules if k == 'torch_scatter' or k.startswith('torch_scatter.')),
    'dgl_ours': sys.modules['dgl'].graph is D.graph and sys.modules['dgl'].DGLGraph is D.DGLGraph,
    'scatter_ours': sys.modules['torch_scatter'].scatter_softmax is T.scatter_softmax,
    'vendor_binds_ours': nn_mod.dgl is sys.modules['dgl'] and nn_mod.torch_scatter is sys.modules['torch_scatter']
                         and ops.dgl is sys.modules['dgl'],
    'pl_stub': bool(getattr(pl, S.STUB_MARK, False)),
    'meta_path_first': type(sys.meta_path[0]).__name__,
    'ray': ray_res,
    'placeholders': [bool(getattr(sys.modules[n], S.PLACEHOLDER_MARK, False)) for n in S.PLACEHOLDERS],
    'cache': [P.cache_root() is not None, chem_utils.user_cache_dir is P.user_cache_dir],
    'patches_installed': getattr(sys.modules['ms_pred.nn_utils.dgl_modules'].GatedGraphConv.forward,
                                 P.PATCH_MARK, False),
    'outside': sorted(k for k, f in files.items() if f is not None and not f.startswith(VENDOR + os.sep)),
    'nameless': sorted(k for k, f in files.items() if f is None and not getattr(mods[k], S.PLACEHOLDER_MARK, False)),
    'ns_paths': {k: list(mods[k].__path__) for k in ('ms_pred.iceberg', 'ms_pred.magma')},
    'seen': seen, 'loaded': sorted(mods),
}))
'''


def test_load_iceberg_steps_and_stubbed_roots(tmp_path):
    """Шаги 1–7 дизайна §2.4 и возвращаемый список заглушённых корней."""
    got = run_py(_LOAD, cwd=tmp_path)
    assert got['stubbed'] == got['expected']                       # порядок — stubs.ABSENT_ROOTS
    assert got['absent_marks'] == {r: r in got['stubbed'] for r in S.ABSENT_ROOTS}
    if _real('platformdirs') and not any(_real(r) for r in ('pygmtools', 'h5py', 'multiprocess')):
        assert got['stubbed'] == ['pygmtools', 'h5py', 'multiprocess']        # локальное окружение (venv)
    assert got['dgl_family'] == DGL_FAMILY and got['scatter_family'] == ['torch_scatter']
    assert got['dgl_ours'] and got['scatter_ours'] and got['vendor_binds_ours']
    assert got['pl_stub'] and got['meta_path_first'] == '_PlaceholderFinder' and got['ray'] == 'ray'
    assert got['placeholders'] == [True, True, True]
    assert got['cache'] == [True, True]
    assert got['patches_installed'] is False                       # GGC / pack ставит api.load_models, не загрузчик
    assert got['outside'] == []
    assert got['nameless'] == ['ms_pred.iceberg', 'ms_pred.magma']
    assert got['ns_paths'] == {'ms_pred.iceberg': [str(VENDOR / 'ms_pred' / 'iceberg')],
                               'ms_pred.magma': [str(VENDOR / 'ms_pred' / 'magma')]}
    assert set(ICEBERG) <= set(got['loaded'])
    placeholders = set(S.PLACEHOLDERS)
    assert got['seen'] == sorted(set(got['loaded']) - placeholders)


_ANY_BASE_EXCEPTION = r'''
sys.path.insert(0, VENDOR)
stubbed = L.load_iceberg(VENDOR, stub_pl=True)
import ms_pred.common as common
smi = common.smiles_from_inchi(common.inchi_from_smiles('OCC'))
print(json.dumps({'stubbed': stubbed, 'smiles': smi,
                  'files': sorted(os.listdir(os.path.join(P.cache_root(), 'ms-pred')))}))
'''


def test_absent_on_any_base_exception(tmp_path):
    """§2.3 п.3: корень, настоящий импорт которого бросает не ImportError (SystemExit, KeyboardInterrupt, ошибка в
    теле), отдаётся absent-заглушкой; без platformdirs кэш правил по-прежнему работает (патч 3)."""
    fake = tmp_path / 'fake_site'
    for root, body in (('platformdirs', 'raise SystemExit(3)\n'), ('h5py', 'raise KeyboardInterrupt\n'),
                       ('multiprocess', '1 / 0\n')):
        (fake / root).mkdir(parents=True)
        (fake / root / '__init__.py').write_text(body)
    got = run_py(_ANY_BASE_EXCEPTION, cwd=tmp_path, pythonpath=(EINOPS_FIXTURE, fake))
    assert set(got['stubbed']) >= {'platformdirs', 'h5py', 'multiprocess'}
    assert got['stubbed'] == [r for r in S.ABSENT_ROOTS if r in got['stubbed']]
    assert got['smiles'] == 'CCO' and got['files'][0].startswith('tautomer_transform_rdkit')


# ------------------------------------------------------------------------------------------ происхождение ----
_FOREIGN_ROOT = r'''
other = sys.argv[3]
sys.path.insert(0, VENDOR)
try:
    L.load_iceberg(other, stub_pl=True)
    res = {'raised': None}
except L.VendorProvenanceError as e:
    res = {'raised': type(e).__name__, 'import_error': isinstance(e, ImportError),
           'mentions': 'ms_pred.common' in str(e)}
print(json.dumps(res))
'''


def test_provenance_rejects_foreign_root(tmp_path):
    """ms_pred загружен не из переданного vendor_root → VendorProvenanceError (наследник ImportError)."""
    other = tmp_path / 'other_vendor'
    other.mkdir()
    got = run_py(_FOREIGN_ROOT, other, cwd=tmp_path)
    assert got == {'raised': 'VendorProvenanceError', 'import_error': True, 'mentions': True}


_INJECTED = r'''
sys.path.insert(0, VENDOR)
L.load_iceberg(VENDOR, stub_pl=True)
res = {}


def check():
    try:
        L.check_provenance(VENDOR)
        return None
    except L.VendorProvenanceError as e:
        return str(e)


sys.modules['ms_pred.injected'] = types.ModuleType('ms_pred.injected')        # запись без файла и __path__
res['no_file'] = check()
del sys.modules['ms_pred.injected']
ns = types.ModuleType('ms_pred.elsewhere')
ns.__file__ = None
ns.__path__ = ['/tmp']                                                       # «пространство имён» вне вендора
sys.modules['ms_pred.elsewhere'] = ns
res['ns_outside'] = check()
del sys.modules['ms_pred.elsewhere']
mod = types.ModuleType('ms_pred.common.fake')
mod.__file__ = '/tmp/fake.py'
sys.modules['ms_pred.common.fake'] = mod
res['file_outside'] = check()
setattr(mod, S.PLACEHOLDER_MARK, True)                                       # плейсхолдеры пропускаются
res['placeholder'] = check()
del sys.modules['ms_pred.common.fake']
sys.modules['ms_pred.gone'] = None                                           # запись None — не модуль
res['none_entry'] = check()
print(json.dumps(res))
'''


def test_provenance_rejects_injected_modules(tmp_path):
    got = run_py(_INJECTED, cwd=tmp_path)
    assert 'ms_pred.injected' in got['no_file']
    assert 'ms_pred.elsewhere' in got['ns_outside']
    assert 'ms_pred.common.fake' in got['file_outside'] and '/tmp/fake.py' in got['file_outside']
    assert got['placeholder'] is None and got['none_entry'] is None


_SYMLINKED_ROOT = r'''
link = sys.argv[3]
sys.path.insert(0, link)
stubbed = L.load_iceberg(VENDOR, stub_pl=True)        # корень передан реальным путём, sys.path — через симлинк
import ms_pred.common as common
print(json.dumps({'file': common.__file__, 'seen': len(L.check_provenance(link))}))
'''


def test_provenance_accepts_symlinked_package_dir(tmp_path):
    """Раскладка ноутбука: <ICE_PKG>/icr — симлинк на датасет; vendor_root и sys.path могут быть записаны по-разному."""
    link = tmp_path / 'icr_link'
    link.symlink_to(VENDOR, target_is_directory=True)
    got = run_py(_SYMLINKED_ROOT, link, cwd=tmp_path)
    assert got['file'].startswith(str(link) + os.sep) and got['seen'] > 20


# ------------------------------------------------------------------------------------------- громкие сбои ----
_LOUD = r'''
mode = sys.argv[3]
sys.path.insert(0, VENDOR)
try:
    L.load_iceberg(VENDOR, stub_pl=(mode != 'real_pl'))
    res = {'raised': None}
except ModuleNotFoundError as e:
    res = {'raised': type(e).__name__, 'name': e.name}
print(json.dumps(res))
'''


@pytest.mark.skipif(_real('einops'), reason='einops установлен: сбой не воспроизвести')
def test_missing_einops_is_loud(tmp_path):
    """einops не входит в четыре absent-корня: без него загрузка падает (на Kaggle — настоящее колесо)."""
    got = run_py(_LOUD, 'stub_pl', cwd=tmp_path, pythonpath=())
    assert got == {'raised': 'ModuleNotFoundError', 'name': 'einops'}


@pytest.mark.skipif(_real('pytorch_lightning'), reason='PL установлен: ветка настоящего PL работает')
def test_missing_real_pl_is_loud(tmp_path):
    """Без stub_pl нужен настоящий pytorch_lightning (из site): его отсутствие — громкий сбой, а не заглушка."""
    got = run_py(_LOUD, 'real_pl', cwd=tmp_path)
    assert got == {'raised': 'ModuleNotFoundError', 'name': 'pytorch_lightning'}


def test_loader_module_level_has_no_torch(tmp_path):
    """Импорт loader / patches не тянет torch (фасад раннера импортирует пакет до настройки окружения, дизайн §2.2)."""
    got = run_py("print(json.dumps({'torch': 'torch' in sys.modules}))", cwd=tmp_path)
    assert got == {'torch': False}
