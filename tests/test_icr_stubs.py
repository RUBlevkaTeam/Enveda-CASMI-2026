"""Заглушки раннера ICEBERG (src/casmi/icr/stubs.py; docs/icr-spec.md §2.3, §2.7; docs/icr-design.md §2.4, §6
test_icr_stubs).

В процессе pytest — только то, что ничего не ставит: объект-, класс- и модуль-заглушка absent (make_absent_module) и
LightningModule из build_pl_stub. Всё, что меняет sys.modules / sys.meta_path (install_absent, import_or_absent,
плейсхолдеры, блок ray, install_pl_stub, импорт вендора), — в подпроцессе с -B; пакет icr там грузится по пути под
приватным именем _icr_pkg, как в раннере (дизайн §1.4).

Импорт настоящего вендора идёт с тестовым плейсхолдером einops (tests/fixtures/icr_einops в PYTHONPATH подпроцесса) и
absent-заглушками dgl / torch_scatter вместо icr.dglsub / icr.tscatter — это подпорки теста, а не путь раннера.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from casmi.icr import stubs as S

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / 'src/casmi/icr'
VENDOR = ICR / 'vendor'
EINOPS_FIXTURE = ROOT / 'tests/fixtures/icr_einops'
PL_NAMES = ['pytorch_lightning', 'pytorch_lightning.loggers', 'pytorch_lightning.loggers.logger',
            'pytorch_lightning.utilities']

PRELUDE = r'''
import importlib, importlib.util, json, sys, types, warnings
ICR = sys.argv[1]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.stubs as S
'''


def run_py(code, *args, cwd, pythonpath=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    if pythonpath:
        env['PYTHONPATH'] = str(pythonpath)
    r = subprocess.run([sys.executable, '-B', '-c', PRELUDE + code, str(ICR), *map(str, args)], capture_output=True,
                       text=True, env=env, cwd=cwd, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------------------- absent (в процессе) ----
def test_absent_object_semantics():
    o = S.AbsentStub()
    assert not o and bool(o) is False
    assert list(o) == [] and len(o) == 0 and 'x' not in o
    for v in (o(), o(1, 2, k=3), o[0], o['key'], o.attr, o._private, o.attr.deeper(1)[2]):
        assert type(v) is S.AbsentStub and v is not o
    assert o.attr is not o.attr                       # атрибут объекта не кэшируется
    o[1] = 2                                          # присваивание элемента ничего не делает
    assert type(o[1]) is S.AbsentStub
    with pytest.raises(AttributeError):
        o.__missing_dunder__
    assert o.__class__ is S.AbsentStub and callable(o.__init__)   # атрибуты типа — обычным образом
    assert S.is_absent(o) and not S.is_absent(object())


def test_absent_module_semantics():
    m = S.make_absent_module('icr_fake_root')
    assert m.__name__ == 'icr_fake_root' and m.__path__ == [] and getattr(m, S.ABSENT_MARK) is True
    assert 'icr_fake_root' not in sys.modules                     # make_absent_module ничего не ставит
    with pytest.raises(AttributeError):
        m.__all__
    thing = m.thing
    assert type(thing) is S.AbsentStub and m.thing is thing       # имя модуля кэшируется
    assert type(m._helper) is S.AbsentStub                        # одно подчёркивание — не dunder
    Klass = m.Klass
    assert isinstance(Klass, type) and issubclass(Klass, S.AbsentStub) and m.Klass is Klass
    assert Klass.__name__ == 'Klass' and Klass.__module__ == 'icr_fake_root'
    assert m.Other is not Klass and not issubclass(m.Other, Klass)
    with pytest.raises(AttributeError):
        Klass.missing_class_attr                                  # атрибуты класса — обычные атрибуты типа
    inst = Klass(1, 2, key=3)
    assert isinstance(inst, S.AbsentStub) and not inst and list(inst) == [] and len(inst) == 0
    assert type(inst.anything) is S.AbsentStub and type(inst(5)) is S.AbsentStub and type(inst[0]) is S.AbsentStub

    class Sub(m.Base):
        def __init__(self, a):
            super().__init__(a, extra=1)
            self.a = a

        def double(self):
            return 2 * self.a

    s = Sub(21)
    assert s.a == 21 and s.double() == 42 and type(s.unknown) is S.AbsentStub and not s
    assert S.is_absent(m) and S.is_absent(Klass) and S.is_absent(s)


def test_constants():
    assert S.ABSENT_ROOTS == ('pygmtools', 'h5py', 'multiprocess', 'platformdirs')
    assert 'einops' not in S.ABSENT_ROOTS            # einops на Kaggle — настоящее колесо; код раннера его не глушит
    assert S.PLACEHOLDERS == {'ms_pred.common.plot_utils': ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms'),
                              'ms_pred.nn_utils.tune_utils': (), 'ms_pred.nn_utils.base_hyperopt': ()}
    assert S.BLOCKED_ROOTS == ('ray',)


# ----------------------------------------------------------------------------------- PL-заглушка (в процессе) ----
def test_pl_stub_build_installs_nothing():
    before = {n: sys.modules.get(n) for n in PL_NAMES}
    mods = S.build_pl_stub()
    assert sorted(mods) == PL_NAMES
    assert {n: sys.modules.get(n) for n in PL_NAMES} == before
    for name, m in mods.items():
        assert m.__name__ == name and getattr(m, S.STUB_MARK) is True and m.__spec__.name == name
    pl = mods['pytorch_lightning']
    assert pl.utilities is mods['pytorch_lightning.utilities'] and pl.loggers is mods['pytorch_lightning.loggers']
    assert mods['pytorch_lightning.loggers'].logger is mods['pytorch_lightning.loggers.logger']
    assert issubclass(pl.LightningModule, torch.nn.Module)
    assert pl.LightningModule.__module__ == 'pytorch_lightning' and pl.LightningModule.__qualname__ == 'LightningModule'
    f = lambda: 1  # noqa: E731
    assert pl.utilities.rank_zero_only(f) is f and mods['pytorch_lightning.loggers.logger'].rank_zero_experiment(f) is f


def test_pl_stub_lightning_module_api():
    pl = S.build_pl_stub()['pytorch_lightning']

    class Tiny(pl.LightningModule):
        def __init__(self, hidden_size: int, layers: int = 2, dropout: float = 0.0, **kwargs):
            super().__init__()
            self.save_hyperparameters()
            self.lin = torch.nn.Linear(hidden_size, layers)

    t = Tiny(4, layers=3, mpnn_type='GGNN', embed_instrument=True)
    assert dict(t.hparams) == {'hidden_size': 4, 'layers': 3, 'dropout': 0.0, 'mpnn_type': 'GGNN',
                               'embed_instrument': True}
    assert t.hparams.hidden_size == 4 and t.hparams['mpnn_type'] == 'GGNN'
    assert t.log('loss', torch.tensor(1.0), batch_size=2) is None
    assert t.device == torch.device('cpu')
    t.freeze()
    assert not t.training and all(not p.requires_grad for p in t.parameters())
    t.unfreeze()
    assert t.training and all(p.requires_grad for p in t.parameters())

    class Picky(pl.LightningModule):
        def __init__(self, a, b=1, c='x'):
            super().__init__()
            self.save_hyperparameters(ignore='c')

    assert dict(Picky(5).hparams) == {'a': 5, 'b': 1}
    assert dict(pl.LightningModule().hparams) == {}


# ---------------------------------------------------------------------------------------------- подпроцессы ----
_ABSENT_INSTALL = r'''
import tempfile, os
d = sys.argv[2]
os.makedirs(os.path.join(d, 'icr_boom'))
with open(os.path.join(d, 'icr_boom', '__init__.py'), 'w') as f:
    f.write('from . import part\nraise SystemExit(3)\n')
with open(os.path.join(d, 'icr_boom', 'part.py'), 'w') as f:
    f.write('X = 1\n')
with open(os.path.join(d, 'icr_err.py'), 'w') as f:
    f.write('raise RuntimeError("boom")\n')
sys.path.insert(0, d)
res = {}
sys.modules['icr_fake.leftover'] = types.ModuleType('icr_fake.leftover')     # «настоящий» подмодуль до заглушки
root = S.install_absent('icr_fake')
res['leftover_gone'] = 'icr_fake.leftover' not in sys.modules
import icr_fake.sub.deep as deep
from icr_fake.sub import Klass, thing
import icr_fake.leftover as lo
res['all_absent'] = all(isinstance(m, S.AbsentModule) and getattr(m, S.ABSENT_MARK)
                        for m in (root, sys.modules['icr_fake.sub'], deep, lo))
res['is_pkg'] = all(m.__path__ == [] for m in (root, deep))
res['same'] = sys.modules['icr_fake'] is root and root.sub.deep is deep
res['klass'] = isinstance(Klass, type) and issubclass(Klass, S.AbsentStub) and not Klass() and not thing
res['spec_origin'] = root.__spec__.origin
try:
    S.install_absent('icr_fake.sub')
except ValueError:
    res['dotted'] = 'ValueError'
res['real_json'] = S.import_or_absent('json')
import json as js
res['json_real'] = hasattr(js, 'dumps') and not S.is_absent(js)
res['missing'] = S.import_or_absent('icr_missing_module_xyz')
res['boom'] = S.import_or_absent('icr_boom')
res['boom_part_dropped'] = 'icr_boom.part' not in sys.modules
import icr_boom.part as part
res['boom_part_absent'] = S.is_absent(part) and S.is_absent(part.X)
res['err'] = S.import_or_absent('icr_err')
res['again'] = S.import_or_absent('icr_fake')
res['roots'] = S.absent_roots()
res['finders'] = sum(type(f).__name__ == '_AbsentFinder' for f in sys.meta_path)
res['before_path_finder'] = [type(f).__name__ for f in sys.meta_path].index('_AbsentFinder') < [
    f for f in sys.meta_path].index(importlib.machinery.PathFinder)
print(json.dumps(res))
'''


def test_install_absent_and_import_or_absent(tmp_path):
    got = run_py(_ABSENT_INSTALL, tmp_path / 'pkgs', cwd=tmp_path)
    assert got == {'leftover_gone': True, 'all_absent': True, 'is_pkg': True, 'same': True, 'klass': True,
                   'spec_origin': None, 'dotted': 'ValueError', 'real_json': False, 'json_real': True,
                   'missing': True, 'boom': True, 'boom_part_dropped': True, 'boom_part_absent': True, 'err': True,
                   'again': True, 'roots': ['icr_boom', 'icr_err', 'icr_fake', 'icr_missing_module_xyz'],
                   'finders': 1, 'before_path_finder': True}


_PLACEHOLDERS = r'''
for name in ('ms_pred', 'ms_pred.common', 'ms_pred.nn_utils'):      # поддельные родители: исходник вендора не нужен
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m
sys.modules['ms_pred.nn_utils.tune_utils'] = types.ModuleType('ms_pred.nn_utils.tune_utils')   # без метки → выгрузка
S.install_placeholders()
names = S.install_placeholders()                                    # повторный вызов не дублирует искатель
res = {'names': list(names), 'first': type(sys.meta_path[0]).__name__,
       'n_finders': sum(type(f).__name__ == '_PlaceholderFinder' for f in sys.meta_path)}
import ms_pred.common.plot_utils as pu
import ms_pred.nn_utils.tune_utils as tu
import ms_pred.nn_utils.base_hyperopt as bh
res['marks'] = [getattr(m, S.PLACEHOLDER_MARK, None) for m in (pu, tu, bh)]
res['files'] = [getattr(m, '__file__', None) for m in (pu, tu, bh)]
res['plot'] = [getattr(pu, f)(1, 'a', key=[2]) for f in ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms')]
res['public'] = [sorted(n for n in vars(m) if not n.startswith('_')) for m in (pu, tu, bh)]
try:
    import ms_pred.common.chem_utils
except ModuleNotFoundError:
    res['other'] = 'ModuleNotFoundError'                            # точное имя: остальное finder не трогает
print(json.dumps(res))
'''


def test_placeholders(tmp_path):
    got = run_py(_PLACEHOLDERS, cwd=tmp_path)
    assert got == {'names': list(S.PLACEHOLDERS), 'first': '_PlaceholderFinder', 'n_finders': 1,
                   'marks': [True, True, True], 'files': [None, None, None], 'plot': [None, None, None],
                   'public': [['plot_compare_ms', 'plot_mol_as_vector', 'plot_ms'], [], []],
                   'other': 'ModuleNotFoundError'}


_RAY = r'''
sys.modules['ray'] = types.ModuleType('ray')                        # как будто ray установлен и уже загружен
sys.modules['ray.tune'] = types.ModuleType('ray.tune')
S.install_placeholders()
S.block_ray()
S.block_ray()
res = {'gone': [n for n in ('ray', 'ray.tune') if n in sys.modules],
       'n_finders': sum(type(f).__name__ == '_BlockFinder' for f in sys.meta_path),
       'first': type(sys.meta_path[0]).__name__, 'second': type(sys.meta_path[1]).__name__}
for stmt in ('import ray', 'import ray.tune', 'from ray import tune', 'from ray.tune import Trainable'):
    try:
        exec(stmt)
    except ModuleNotFoundError as err:
        res[stmt] = err.name
try:                                                                 # приём ms_pred/nn_utils/__init__.py
    import ray.tune
except ModuleNotFoundError as err:
    if err.name != 'ray':
        raise
    res['vendor_idiom'] = 'skipped'
print(json.dumps(res))
'''


def test_block_ray(tmp_path):
    got = run_py(_RAY, cwd=tmp_path)
    assert got == {'gone': [], 'n_finders': 1, 'first': '_PlaceholderFinder', 'second': '_BlockFinder',
                   'import ray': 'ray', 'import ray.tune': 'ray', 'from ray import tune': 'ray',
                   'from ray.tune import Trainable': 'ray', 'vendor_idiom': 'skipped'}


_PL_INSTALL = r'''
import torch
ck_path = sys.argv[2]
sys.modules['pytorch_lightning.callbacks'] = types.ModuleType('pytorch_lightning.callbacks')    # «настоящий» хвост
names = S.install_pl_stub()
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
try:                                                                 # приём ms_pred/common/misc_utils.py
    from pytorch_lightning.loggers import LightningLoggerBase as Logger
    branch = 'old'
except ImportError:
    from pytorch_lightning.loggers.logger import Logger, rank_zero_experiment
    branch = 'logger'

class ConsoleLogger(Logger):
    @property
    @rank_zero_experiment
    def experiment(self):
        return 'exp'

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        return metrics

res = {'names': names, 'branch': branch, 'stub': getattr(pl, S.STUB_MARK, False),
       'console': [ConsoleLogger().experiment, ConsoleLogger().log_metrics({'a': 1})]}
try:
    import pytorch_lightning.callbacks
except ModuleNotFoundError:
    res['callbacks'] = 'ModuleNotFoundError'

class Tiny(pl.LightningModule):
    def __init__(self, hidden_size, layers=2, mpnn_type='PNA', root_encode='gnn', set_layers=2, dropout=0.0,
                 pe_embed_k=0, embed_instrument=False, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.mpnn_type = mpnn_type
        self.lin = torch.nn.Linear(hidden_size, layers)
        self.register_buffer('scale', torch.arange(layers, dtype=torch.float32))

torch.manual_seed(0)
hp = dict(hidden_size=16, layers=1, mpnn_type='GGNN', root_encode='gnn', set_layers=0, dropout=0.0, pe_embed_k=14,
          embed_instrument=True, pool_op='avg', frag_set_layers=None, include_unshifted_mz=True)
src = Tiny(**hp)
torch.save({'hyper_parameters': dict(src.hparams), 'state_dict': src.state_dict()}, ck_path)
ck = torch.load(ck_path, map_location='cpu', weights_only=True)
dst = Tiny(**ck['hyper_parameters'])
miss = dst.load_state_dict(ck['state_dict'], strict=True)
dst.freeze()
res.update({
    'hp_equal': dict(dst.hparams) == hp and ck['hyper_parameters'] == hp,
    'hp_attr': [dst.hparams.mpnn_type, dst.mpnn_type],
    'missing': [list(miss.missing_keys), list(miss.unexpected_keys)],
    'bitwise': all(torch.equal(a, b) for a, b in zip(src.state_dict().values(), dst.state_dict().values())),
    'keys': list(dst.state_dict()),
    'frozen': (not dst.training) and all(not p.requires_grad for p in dst.parameters()),
})
print(json.dumps(res))
'''


def test_pl_stub_install_and_tiny_checkpoint(tmp_path):
    got = run_py(_PL_INSTALL, tmp_path / 'tiny.pt', cwd=tmp_path)
    assert got == {'names': PL_NAMES, 'branch': 'logger', 'stub': True, 'console': ['exp', {'a': 1}],
                   'callbacks': 'ModuleNotFoundError', 'hp_equal': True, 'hp_attr': ['GGNN', 'GGNN'],
                   'missing': [[], []], 'bitwise': True, 'keys': ['scale', 'lin.weight', 'lin.bias'],
                   'frozen': True}


_VENDOR_IMPORT = r'''
import os
vendor = sys.argv[2]
warnings.filterwarnings('ignore', category=SyntaxWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
real = {r: importlib.util.find_spec(r) is not None for r in S.ABSENT_ROOTS}
for r in ('dgl', 'torch_scatter'):                 # подпорка теста: icr.dglsub / icr.tscatter здесь не участвуют
    S.install_absent(r)
stubbed = [r for r in S.ABSENT_ROOTS if S.import_or_absent(r)]
S.install_placeholders()
S.block_ray()
S.install_pl_stub()
sys.path.insert(0, vendor)
import ms_pred
import ms_pred.common as common
import ms_pred.nn_utils as nn_utils
import ms_pred.iceberg.gen_model, ms_pred.iceberg.inten_model, ms_pred.iceberg.joint_model as jm
import pytorch_lightning as pl
mods = {k: v for k, v in sys.modules.items() if k == 'ms_pred' or k.startswith('ms_pred.')}
files = {k: getattr(v, '__file__', None) for k, v in mods.items()}
outside = [k for k, f in files.items() if f is not None and not os.path.abspath(f).startswith(vendor + os.sep)]
nameless = sorted(k for k, f in files.items() if f is None and not getattr(mods[k], S.PLACEHOLDER_MARK, False))
namespace = sorted(k for k in nameless
                   if mods[k].__spec__.origin is None and mods[k].__spec__.submodule_search_locations)
ns_paths = {k: [os.path.abspath(p) for p in mods[k].__path__] for k in ('ms_pred.iceberg', 'ms_pred.magma')}
print(json.dumps({
    'stubbed': stubbed, 'expected': [r for r in S.ABSENT_ROOTS if not real[r]],
    'placeholders': [getattr(sys.modules[n], S.PLACEHOLDER_MARK, None) for n in S.PLACEHOLDERS],
    'plot_reexport': common.plot_ms is common.plot_utils.plot_ms and common.plot_ms(1, 2) is None,
    'outside': outside, 'nameless': nameless, 'namespace': namespace, 'ns_paths': ns_paths,
    'run_magma': files['ms_pred.magma.run_magma'],
    'joint_pl': issubclass(jm.JointModel, pl.LightningModule),
    'ray': [k for k in sys.modules if k == 'ray' or k.startswith('ray.')],
    'torch_scatter_absent': S.is_absent(sys.modules['torch_scatter']),
}))
'''


def test_vendor_imports_with_stubs(tmp_path):
    """Настоящий вендор icr/vendor импортируется с плейсхолдерами, блоком ray, PL-заглушкой и absent-корнями; все модули
    ms_pred* с __file__ — из icr/vendor (по пути симлинка), iceberg/magma — пакеты-пространства имён."""
    assert (EINOPS_FIXTURE / 'einops' / '__init__.py').is_file()
    got = run_py(_VENDOR_IMPORT, VENDOR, cwd=tmp_path, pythonpath=EINOPS_FIXTURE)
    assert got['stubbed'] == got['expected'] and set(got['stubbed']) <= set(S.ABSENT_ROOTS)
    assert got['placeholders'] == [True, True, True] and got['plot_reexport']
    assert got['outside'] == []
    assert got['nameless'] == got['namespace'] == ['ms_pred.iceberg', 'ms_pred.magma']     # без __file__ — только они
    assert got['ns_paths'] == {'ms_pred.iceberg': [str(VENDOR / 'ms_pred' / 'iceberg')],
                               'ms_pred.magma': [str(VENDOR / 'ms_pred' / 'magma')]}
    assert got['run_magma'] == str(VENDOR / 'ms_pred' / 'magma' / 'run_magma.py')
    assert got['joint_pl'] and got['ray'] == [] and got['torch_scatter_absent']
