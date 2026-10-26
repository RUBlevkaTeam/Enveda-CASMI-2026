"""Замены функций ms-pred (src/casmi/icr/patches.py; docs/icr-spec.md §3.2, §2.8, §6.8 группы P и C; docs/icr-design.md
§2.5, §3.5 L1, §6 test_icr_patches).

L1-оракулы — функции вендора, исполненные на нашем dglsub (код обёртки нигде не исполняется):
- патч 1: forward GatedGraphConv вендора против ggc_forward — побитно на случайных графах (несколько типов рёбер, пустой
  тип, 2–3 шага, float32, батчи с членом без рёбер, etypes=None при одном типе, модуль GGNN вендора с edata['e_ind']);
  замена читает у графа только edges() (никаких записей в ndata / edata); граф без рёбер: вендор падает, замена — GRU
  от нулевых агрегатов; типы вне диапазона (C2) — как вендор на графе без этих рёбер; C4–C6;
- патч 2: pack_padded_tensor вендора против векторного — побитно на случайных длинах, включая нули; оба имени ms-pred;
  ни одного _local_scalar_dense (синхронизации с хостом на строку); строки P1–P6;
- патч 3: кэш правил таутомеров — каталог процесса под /tmp, в ~/.cache ничего не пишется (и с absent platformdirs),
  каталог удаляется при выходе.

Всё, что ставит вендор и замены в sys.modules, — в подпроцессе с -B: пакет icr грузится по пути под приватным именем
_icr_pkg (дизайн §1.4), tests/fixtures/icr_einops — в PYTHONPATH подпроцесса (плейсхолдер einops только для тестов),
PL — заглушка (stub_pl=True). CUDA-случаи без CUDA пропускаются (на Kaggle — icr.selfcheck('cuda'): ggc_oracle,
ggc_edgeless, pack_oracle).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from casmi.icr import patches as P

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / 'src/casmi/icr'
VENDOR = ICR / 'vendor'
EINOPS_FIXTURE = ROOT / 'tests/fixtures/icr_einops'
RULES = ('// Name SMARTS Bonds Charges\n'
         '1,3 hetero atom H shift\t[#7,S,O,Se,Te;!H0]-[#7X2,#6,#15]=[#7,#16,#8,Se,Te]\n'
         '1,3 (thio)keto/enol r\t[O,S,Se,Te;X2!H0]-[C]=[C]\n')        # файл правил вендора (спец. §2.8)

PRELUDE = r'''
import importlib, importlib.util, json, os, sys, types, warnings
ICR, VENDOR = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.loader as L
import _icr_pkg.patches as P
from _icr_pkg.dglsub import IcrUnsupported
warnings.filterwarnings('ignore', category=SyntaxWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)
sys.path.insert(0, VENDOR)
'''
LOAD = r'''
STUBBED = L.load_iceberg(VENDOR, stub_pl=True)
import torch
import dgl
import ms_pred.common as common
import ms_pred.nn_utils as nn_pkg
import ms_pred.nn_utils.dgl_modules as dgl_modules
import ms_pred.nn_utils.nn_utils as nn_mod
VENDOR_GGC = dgl_modules.GatedGraphConv.forward
VENDOR_PACK = nn_mod.pack_padded_tensor
GGC_MODE = P.install()
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def bits_equal(a, b):
    """Побитное равенство float-тензоров (view как целые той же ширины): различает −0.0 / +0.0 и NaN-ы."""
    if a.dtype != b.dtype or a.shape != b.shape or a.device != b.device:
        return False
    if a.is_floating_point():
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(width), b.contiguous().view(width))
    return torch.equal(a, b)


def outcome(fn, *args):
    try:
        with torch.no_grad():
            return fn(*args), None
    except Exception as e:            # noqa: BLE001 — класс исключения и есть результат
        return None, type(e).__name__
'''


def run_py(code, *args, cwd, env_extra=None, env_drop=(), pythonpath=EINOPS_FIXTURE):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    for k in env_drop:
        env.pop(k, None)
    if pythonpath:
        env['PYTHONPATH'] = str(pythonpath)
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, '-B', '-c', PRELUDE + code, str(ICR), str(VENDOR), *map(str, args)],
                       capture_output=True, text=True, env=env, cwd=cwd, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------ патч 1: GGC ----
_GGC_ORACLE = LOAD + r'''
GGC = dgl_modules.GatedGraphConv
ours = GGC.forward
assert ours is P.ggc_forward and VENDOR_GGC is not ours and P.VENDOR['ggc_forward'] is VENDOR_GGC


class Spy:
    """Прокси графа: пишет имена атрибутов, к которым обращается forward."""

    def __init__(self, g):
        object.__setattr__(self, '_g', g)
        object.__setattr__(self, 'seen', [])

    def __getattr__(self, name):
        self.seen.append(name)
        return getattr(self._g, name)


def conv_for(gen, in_feats, out_feats, steps, n_etypes, dev):
    conv = GGC(in_feats, out_feats, steps, n_etypes)
    with torch.no_grad():
        for p in conv.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    return conv.to(dev).eval()


def rand_graph(gen, n, e, types, dev):
    src = torch.randint(0, n, (e,), generator=gen)
    dst = torch.randint(0, n, (e,), generator=gen)
    tt = torch.tensor(types, dtype=torch.long)
    et = tt[torch.randint(0, len(types), (e,), generator=gen)]
    return dgl.graph((src, dst), num_nodes=n).to(dev), et.to(dev)


res = {'devices': DEVICES, 'cases': 0, 'equal': 0, 'bad': [], 'seen': set(), 'empty_types': 0, 'batched': 0,
       'none_dense': 0, 'ggnn': 0}
for dev in DEVICES:
    gen = torch.Generator().manual_seed(0)
    for case in range(240):
        n_etypes = (1, 3, 4, 5)[case % 4]
        steps = (2, 3)[(case // 4) % 2]
        out_feats = (8, 16)[(case // 8) % 2]
        in_feats = out_feats - case % 3
        conv = conv_for(gen, in_feats, out_feats, steps, n_etypes, dev)
        types = list(range(n_etypes))
        if n_etypes > 1:
            types.remove(case % n_etypes)            # пустой тип
            res['empty_types'] += 1
        if case % 5 == 0:                            # батч: член без рёбер в середине
            parts = [rand_graph(gen, int(torch.randint(1, 9, (1,), generator=gen)),
                                int(torch.randint(1, 20, (1,), generator=gen)), types, dev) for _ in range(2)]
            lonely = dgl.graph((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)), num_nodes=3)
            g = dgl.batch([parts[0][0], lonely.to(dev), parts[1][0]])
            et = torch.cat([parts[0][1], parts[1][1]])
            res['batched'] += 1
        else:
            g, et = rand_graph(gen, int(torch.randint(1, 15, (1,), generator=gen)),
                               int(torch.randint(1, 40, (1,), generator=gen)), types, dev)
        feat = torch.randn(g.num_nodes(), in_feats, generator=gen).to(dev)
        etypes_list = [et] + ([None] if n_etypes == 1 else [])      # быстрая ветка вендора: etypes=None, один тип
        for etypes in etypes_list:
            a, ea = outcome(VENDOR_GGC, conv, g, feat, etypes)
            spy = Spy(g)
            b, eb = outcome(ours, conv, spy, feat, etypes)
            res['seen'].update(spy.seen)
            res['cases'] += 1
            res['none_dense'] += etypes is None
            if ea is None and eb is None and bits_equal(a, b):
                res['equal'] += 1
            else:
                res['bad'].append([dev, case, ea, eb])
    # модуль GGNN вендора (как на пути: типы — edata['e_ind']), переключение атрибута класса
    gen = torch.Generator().manual_seed(1)
    for case in range(20):
        ggnn = nn_mod.GGNN(hidden_size=16, edge_feats=4, num_step_message_passing=2)
        with torch.no_grad():
            for p in ggnn.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
        ggnn = ggnn.to(dev).eval()
        g, et = rand_graph(gen, 10, 24, [0, 1, 3], dev)
        g.ndata['_h'] = torch.randn(10, 16, generator=gen).to(dev)
        g.edata['e_ind'] = et
        GGC.forward = VENDOR_GGC
        a, ea = outcome(ggnn, g)
        GGC.forward = ours
        b, eb = outcome(ggnn, g)
        res['ggnn'] += ea is None and eb is None and bits_equal(a, b)
        res['cases'] += 1
        res['equal'] += ea is None and eb is None and bits_equal(a, b)
res['seen'] = sorted(res['seen'])
print(json.dumps(res))
'''


def test_ggc_oracle_bitwise_random_graphs(tmp_path):
    """L1: forward вендора на dglsub против замены, побитно (требование (а) дизайна §2.5); замена берёт у графа только
    edges() — записей в ndata / edata нет (требование (в))."""
    got = run_py(_GGC_ORACLE, cwd=tmp_path)
    n_dev = len(got['devices'])
    assert got['bad'] == []
    assert got['cases'] == got['equal'] == n_dev * (240 + 60 + 20)       # 60 — etypes=None при одном типе
    assert got['empty_types'] == n_dev * 180 and got['batched'] == n_dev * 48 and got['none_dense'] == n_dev * 60
    assert got['ggnn'] == n_dev * 20
    assert got['seen'] == ['edges']


_GGC_EDGES = LOAD + r'''
GGC = dgl_modules.GatedGraphConv
ours = GGC.forward
gen = torch.Generator().manual_seed(2)
res = {}


def conv_for(in_feats, out_feats, steps, n_etypes):
    conv = GGC(in_feats, out_feats, steps, n_etypes)
    with torch.no_grad():
        for p in conv.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    return conv.eval()


def gru_of_zeros(conv, feat, steps):
    """Ожидание C1: дополнение нулями, затем steps раз GRU от нулевого агрегата."""
    with torch.no_grad():
        f = torch.cat([feat, feat.new_zeros((feat.shape[0], conv._out_feats - feat.shape[1]))], -1)
        for _ in range(steps):
            f = conv.gru(torch.zeros_like(f), f)
    return f


empty = torch.zeros(0, dtype=torch.long)
# C1: граф без рёбер — вендор падает, замена нет (n_etypes 1 и > 1; 0, 2 и 3 шага); и батч одиночных атомов
for n_etypes in (1, 3):
    for steps in (0, 2, 3):
        conv = conv_for(5, 8, steps, n_etypes)
        g = dgl.graph((empty, empty), num_nodes=4)
        feat = torch.randn(4, 5, generator=gen)
        _, ea = outcome(VENDOR_GGC, conv, g, feat, empty)
        b, eb = outcome(ours, conv, g, feat, empty)
        res[f'edgeless n_etypes={n_etypes} steps={steps}'] = [ea, eb, bits_equal(b, gru_of_zeros(conv, feat, steps))]
conv = conv_for(8, 8, 3, 4)
singles = dgl.batch([dgl.graph((empty, empty), num_nodes=1) for _ in range(5)])
feat = torch.randn(5, 8, generator=gen)
_, ea = outcome(VENDOR_GGC, conv, singles, feat, empty)
b, eb = outcome(ours, conv, singles, feat, empty)
res['edgeless batch of single atoms'] = [ea, eb, bits_equal(b, gru_of_zeros(conv, feat, 3))]
# etypes=None при одном типе на графе без рёбер: быстрая ветка вендора не падает — побитно
conv = conv_for(6, 8, 2, 1)
g = dgl.graph((empty, empty), num_nodes=3)
feat = torch.randn(3, 6, generator=gen)
a, ea = outcome(VENDOR_GGC, conv, g, feat, None)
b, eb = outcome(ours, conv, g, feat, None)
res['edgeless etypes=None n_etypes=1'] = [ea, eb, ea is None and bits_equal(a, b)]
# C2: типы вне [0, _n_etypes) — вендор AssertionError, замена = вендор на графе без этих рёбер
bad_c2 = 0
for case in range(40):
    conv = conv_for(8, 8, 2 + case % 2, 3)
    n, e = 9, 30
    src = torch.randint(0, n, (e,), generator=gen)
    dst = torch.randint(0, n, (e,), generator=gen)
    et = torch.randint(-2, 6, (e,), generator=gen)
    feat = torch.randn(n, 8, generator=gen)
    keep = (et >= 0) & (et < 3)
    _, ea = outcome(VENDOR_GGC, conv, dgl.graph((src, dst), num_nodes=n), feat, et)
    b, eb = outcome(ours, conv, dgl.graph((src, dst), num_nodes=n), feat, et)
    a, ea2 = outcome(VENDOR_GGC, conv, dgl.graph((src[keep], dst[keep]), num_nodes=n), feat, et[keep])
    bad_c2 += not (ea == 'AssertionError' and eb is None and ea2 is None and bits_equal(a, b))
res['C2 mismatches'] = bad_c2
# C4: ширина признаков больше _out_feats — ошибка torch, как у вендора
conv = conv_for(4, 4, 2, 2)
g = dgl.graph((torch.tensor([0, 1]), torch.tensor([1, 0])), num_nodes=2)
feat = torch.randn(2, 6, generator=gen)
res['C4'] = [outcome(VENDOR_GGC, conv, g, feat, torch.tensor([0, 1]))[1], outcome(ours, conv, g, feat,
                                                                                  torch.tensor([0, 1]))[1]]
# C5: тензор типов длиннее E с типом из диапазона на позиции ≥ E — IndexError при шагах ≥ 1, без исключения при 0
feat = torch.randn(2, 4, generator=gen)
long_et = torch.tensor([0, 1, 1])
res['C5'] = [outcome(ours, conv_for(4, 4, 2, 2), g, feat, long_et)[1],
             outcome(ours, conv_for(4, 4, 0, 2), g, feat, long_et)[1],
             outcome(ours, conv_for(4, 4, 2, 2), g, feat, torch.tensor([0, 7, 9]))[1],
             outcome(ours, conv_for(4, 4, 2, 2), g, feat, torch.tensor([1]))[1]]
# C6: источник вне [−R, R) — IndexError (сборка строк); приёмник ≥ R — ошибка index_add_; при 0 шагах — без исключения
far = dgl.graph((torch.tensor([0, 5]), torch.tensor([1, 0])), num_nodes=6)
far_dst = dgl.graph((torch.tensor([0, 1]), torch.tensor([1, 5])), num_nodes=6)
res['C6'] = [outcome(ours, conv_for(4, 4, 2, 2), far, feat, torch.tensor([0, 1]))[1],
             outcome(ours, conv_for(4, 4, 2, 2), far_dst, feat, torch.tensor([0, 1]))[1],
             outcome(ours, conv_for(4, 4, 0, 2), far, feat, torch.tensor([0, 1]))[1]]
print(json.dumps(res))
'''


def test_ggc_edgeless_out_of_range_and_raise_rows(tmp_path):
    """C1 (вендор падает, замена — GRU от нулевых агрегатов, побитно), C2 (= вендор без рёбер вне диапазона), C4–C6
    таблицы §6.8."""
    got = run_py(_GGC_EDGES, cwd=tmp_path)
    for steps in (0, 2, 3):
        # n_etypes = 1: поля сообщений нет (KeyError); > 1: минимум пустого тензора типов (ошибка torch)
        assert got[f'edgeless n_etypes=1 steps={steps}'] == ['KeyError' if steps else None, None, True]
        assert got[f'edgeless n_etypes=3 steps={steps}'] == ['RuntimeError', None, True]
    assert got['edgeless batch of single atoms'] == ['RuntimeError', None, True]
    assert got['edgeless etypes=None n_etypes=1'] == [None, None, True]
    assert got['C2 mismatches'] == 0
    assert got['C4'] == ['RuntimeError', 'RuntimeError']
    assert got['C5'] == ['IndexError', None, None, None]
    assert got['C6'] == ['IndexError', 'RuntimeError', None]


# ------------------------------------------------------------------------------------------ патч 2: pack ----
_PACK = LOAD + r'''
from torch.utils._python_dispatch import TorchDispatchMode
ours = nn_pkg.pack_padded_tensor
res = {'bound': [ours is P.pack_padded_tensor, nn_mod.pack_padded_tensor is P.pack_padded_tensor,
                 P.VENDOR['pack_padded_tensor'] is VENDOR_PACK, VENDOR_PACK is not P.pack_padded_tensor],
       'devices': DEVICES, 'cases': 0, 'equal': 0, 'zero_rows': 0, 'all_zero': 0}


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


for dev in DEVICES:
    gen = torch.Generator().manual_seed(3)
    for case in range(600):
        b = int(torch.randint(1, 9, (1,), generator=gen))
        width = int(torch.randint(1, 13, (1,), generator=gen))
        tail = ((), (3,), (2, 5))[case % 3]
        dtype = (torch.float32, torch.bool, torch.int64)[(case // 3) % 3]
        x = torch.randn((b, width) + tail, generator=gen)
        x = x > 0 if dtype is torch.bool else (x * 100).long() if dtype is torch.int64 else x
        lengths = torch.randint(0, width + 1, (b,), generator=gen)
        if case % 7 == 0:
            lengths[:] = 0
            res['all_zero'] += 1
        res['zero_rows'] += int((lengths == 0).sum())
        x, lengths = x.to(dev), lengths.to(dev)
        a, ea = outcome(VENDOR_PACK, x, lengths)
        r, er = outcome(ours, x, lengths)
        res['cases'] += 1
        res['equal'] += ea is None and er is None and bits_equal(a, r)
    # как на пути (joint_model.predict_mol): маска фрагментов, затем атомы фрагментов
    frags = torch.rand((3, 100, 17), generator=gen) > 0.5
    nfrags = torch.tensor([5, 0, 100])
    natoms = torch.tensor([17, 4, 9])
    m_v, m_o = VENDOR_PACK(frags.to(dev), nfrags.to(dev)), ours(frags.to(dev), nfrags.to(dev))
    rep = natoms.repeat_interleave(nfrags).to(dev)
    res['joint'] = bits_equal(m_v, m_o) and bits_equal(VENDOR_PACK(m_v, rep), ours(m_o, rep))
# синхронизации с хостом: у вендора на каждую строку, у замены — ни одной .item()
x = torch.randn(64, 7, 3)
lengths = torch.randint(0, 8, (64,), generator=torch.Generator().manual_seed(4))
for name, fn in (('vendor', VENDOR_PACK), ('ours', ours)):
    with Ops() as ops:
        fn(x, lengths)
    res[f'sync_{name}'] = ops.names.count('_local_scalar_dense')
    res[f'ops_{name}'] = len(ops.names)
# строки P1–P6 таблицы §6.8 (вне области пути — по маске)
res['P'] = {
    'P1 fewer lengths': outcome(ours, torch.randn(3, 4), torch.tensor([1, 2]))[1],
    'P1 more lengths': outcome(ours, torch.randn(2, 4), torch.tensor([1, 2, 3]))[1],
    'P2 empty': list(outcome(ours, torch.zeros(0, 4, 2), torch.zeros(0, dtype=torch.long))[0].shape),
    'P2 vendor': outcome(VENDOR_PACK, torch.zeros(0, 4, 2), torch.zeros(0, dtype=torch.long))[1],
    'P3 negative': outcome(ours, torch.arange(12.).view(3, 4), torch.tensor([2, -1, 1]))[0].tolist(),
    'P4 longer': outcome(ours, torch.arange(8.).view(2, 4), torch.tensor([9, 1]))[0].tolist(),
    'P5 one axis': outcome(ours, torch.randn(4), torch.tensor([1, 1, 1, 1]))[1],
    'P6 list': outcome(ours, torch.arange(8.).view(2, 4), [3, 2])[0].tolist(),
    'P6 vendor list': outcome(VENDOR_PACK, torch.arange(8.).view(2, 4), [3, 2])[1],
}
print(json.dumps(res))
'''


def test_pack_oracle_bitwise_and_no_host_sync(tmp_path):
    """L1: pack вендора против векторного на любых длинах 0…L, включая нули, побитно; замена стоит в обоих именах
    ms-pred; без синхронизации с хостом на строку; строки P1–P6 §6.8."""
    got = run_py(_PACK, cwd=tmp_path)
    n_dev = len(got['devices'])
    assert got['bound'] == [True, True, True, True]
    assert got['cases'] == got['equal'] == n_dev * 600
    assert got['zero_rows'] > n_dev * 300 and got['all_zero'] == n_dev * 86
    assert got['joint'] is True
    assert got['sync_vendor'] == 64 + 1 and got['sync_ours'] == 0 and got['ops_ours'] <= 6
    assert got['P'] == {'P1 fewer lengths': 'IndexError', 'P1 more lengths': 'IndexError', 'P2 empty': [0, 2],
                        'P2 vendor': 'RuntimeError', 'P3 negative': [0.0, 1.0, 8.0], 'P4 longer': [0.0, 1.0, 2.0, 3.0,
                                                                                                    4.0],
                        'P5 one axis': 'IndexError', 'P6 list': [0.0, 1.0, 2.0, 4.0, 5.0],
                        'P6 vendor list': 'AttributeError'}


# -------------------------------------------------------------------------------------------- install ----
_INSTALL = LOAD + r'''
GGC = dgl_modules.GatedGraphConv
res = {'first': GGC_MODE, 'state1': P.installed()}
res['again'] = P.install()
res['vendor_kept'] = P.VENDOR['ggc_forward'] is VENDOR_GGC and P.VENDOR['pack_padded_tensor'] is VENDOR_PACK
res['vendor_mode'] = P.install(vendor_ggc=True)
res['state2'] = P.installed()
res['vendor_restored'] = GGC.__dict__['forward'] is VENDOR_GGC and nn_pkg.pack_padded_tensor is P.pack_padded_tensor
res['back'] = P.install()
res['state3'] = P.installed()
GGC.forward = lambda self, graph, feat, etypes=None: P.ggc_forward(self, graph, feat, etypes)   # обёртка поверх замены
nn_mod.pack_padded_tensor = lambda input, lengths: P.pack_padded_tensor(input, lengths)
res['state_wrapped'] = P.installed()
P.install(vendor_ggc=True)
res['wrapped_not_vendor'] = (GGC.__dict__['forward'] is VENDOR_GGC and P.VENDOR['pack_padded_tensor'] is VENDOR_PACK
                             and nn_mod.pack_padded_tensor is P.pack_padded_tensor)
P.install()
res['marks'] = [getattr(f, P.PATCH_MARK, False) for f in (P.ggc_forward, P.pack_padded_tensor, P.user_cache_dir,
                                                           VENDOR_GGC, VENDOR_PACK)]
print(json.dumps(res))
'''


def test_install_idempotent_and_vendor_ggc(tmp_path):
    """Повторный install не теряет функции вендора (и не принимает за неё обёртку поверх замены); vendor_ggc=True
    (--icr-vendor-ggc) возвращает forward вендора, pack остаётся заменой; значение для meta['ggc']."""
    got = run_py(_INSTALL, cwd=tmp_path)
    assert got['first'] == got['again'] == got['back'] == 'icr' and got['vendor_mode'] == 'vendor'
    assert got['state1'] == got['state3'] == {'ggc': 'icr', 'pack': 'icr'}
    assert got['state2'] == {'ggc': 'vendor', 'pack': 'icr'}
    assert got['state_wrapped'] == {'ggc': 'other', 'pack': 'other'}
    assert got['vendor_kept'] and got['vendor_restored'] and got['wrapped_not_vendor']
    assert got['marks'] == [True, True, True, False, False]


# ------------------------------------------------------------------------------------- патч 3: кэш правил ----
_CACHE = r'''
mode = sys.argv[3]
if mode == 'absent':                   # настоящего platformdirs «нет»: импорт падает → absent-заглушка (§2.3)
    sys.modules['platformdirs'] = None
''' + LOAD + r'''
import ms_pred.common.chem_utils as chem_utils
root = P.cache_root()
res = {'stubbed': STUBBED, 'root': root, 'pid_in_name': f'_{os.getpid()}_' in os.path.basename(root),
       'is_dir': os.path.isdir(root), 'writable': os.access(root, os.W_OK), 'empty_before': os.listdir(root),
       'ours': chem_utils.user_cache_dir is P.user_cache_dir, 'same_root': P.redirect_cache() == root,
       'mode': chem_utils._RD_TAUTOMER_CANONICALIZER}
pd = sys.modules['platformdirs']
res['platformdirs_absent'] = bool(getattr(pd, '__icr_absent__', False))
if not res['platformdirs_absent']:
    res['real_dir'] = pd.user_cache_dir('ms-pred')
# первая проверка SMILES вендора: круг InChI с канонизацией таутомеров пишет файл правил
res['smiles'] = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo('CC(=O)CC(C)=O')))
files = []
for cur, _, names in os.walk(root):
    files += [os.path.relpath(os.path.join(cur, n), root) for n in names]
res['files'] = sorted(files)
res['rules'] = open(os.path.join(root, files[0])).read() if files else None
home = os.environ['HOME']
res['home_files'] = sorted(os.path.relpath(os.path.join(c, n), home) for c, _, ns in os.walk(home) for n in ns)
print(json.dumps(res))
'''


@pytest.mark.parametrize('mode', ['real', 'absent'])
def test_cache_redirect_writes_nothing_to_home(tmp_path, mode):
    """Патч 3: файл правил таутомеров — в свежем каталоге процесса под /tmp (не под /kaggle/working), ~/.cache не
    трогается; работает и с absent-заглушкой platformdirs; каталог удаляется при выходе процесса."""
    home = tmp_path / 'home'
    home.mkdir()
    got = run_py(_CACHE, mode, cwd=tmp_path, env_extra={'HOME': str(home)}, env_drop=('XDG_CACHE_HOME',))
    root = got['root']
    assert root.startswith('/tmp/' + P.CACHE_PREFIX) and not root.startswith('/kaggle/working')
    assert got['pid_in_name'] and got['is_dir'] and got['writable'] and got['empty_before'] == []
    assert got['ours'] and got['same_root'] and got['mode'] == 'v2'
    assert got['platformdirs_absent'] is (mode == 'absent')
    assert ('platformdirs' in got['stubbed']) is (mode == 'absent')
    if mode == 'real':
        assert got['real_dir'].startswith(str(home))       # куда писал бы вендор без патча
    assert got['smiles'] == 'CC(=O)CC(C)=O'
    assert len(got['files']) == 1 and got['files'][0].startswith('ms-pred/tautomer_transform_rdkit')
    assert got['rules'] == RULES
    assert got['home_files'] == [] and not (home / '.cache').exists()
    assert not os.path.exists(root)                         # atexit: каталог процесса удалён


def test_cache_dir_outside_kaggle_working():
    """Корень кэша под /kaggle/working запрещён (выход кернела) — ValueError до любого импорта вендора."""
    if P.cache_root() is None:
        with pytest.raises(ValueError, match='/kaggle/working'):
            P.redirect_cache('/kaggle/working')
        with pytest.raises(ValueError, match='/kaggle/working'):
            P.redirect_cache('/kaggle/working/sub')
    assert P.CACHE_BASE == '/tmp' and P.FORBIDDEN_CACHE_ROOT == '/kaggle/working'
