"""Пытка ICEBERG (L6; docs/icr-design.md §3.5 L6, §6 test_icr_torture; docs/icr-spec.md §3.3, §6.8).

Вендорные FragGNN + IntenGNN (ms-pred 708148c2 из icr/vendor) с крошечными весами — hp нашего экспорта по таблице
дизайна §1.2 (GGNN, pool_op='avg', root_encode='gnn', set_layers=0, pe_embed_k 14 / 0, include_unshifted_mz,
embed_instrument), но hidden_size 16 и один слой, seed 0; node_feats — как у обучения ms-pred (TreeProcessor вендора
.get_node_feats()). Остальные hp экспорта дизайн не перечисляет: вариант 'table' берёт для них значения по умолчанию,
вариант 'embed' дополнительно включает необязательные ветки вендора (embed_adduct, embed_collision,
embed_elem_group, encode_forms, add_hs). Модель работает на наших dglsub / tscatter и заменах patches.install().

JointModel.predict_mol (smi — всегда список, §3.3) на молекулах: C, O, CO (каждая одна в батче), [Na+].[Cl-],
Fe / Co / B / Si, изотопы, SMILES длиннее 140 символов, несвязные молекулы и все вместе одним батчем. Граф без рёбер
приходит в GGC у молекул без связей (C, O, [Na+].[Cl-], а также Cl[Fe](Cl)Cl — круг InChI вендора отрывает металл):
корень gen и единственный фрагмент inten. У CO — нет: одноатомные остатки после удаления атома вендор отбрасывает сам
(batch_remove_single_atoms: метка компоненты 0 у изолированной вершины, §6.6 «пустой слот = 0»), и дерево фрагментов
заканчивается на корне; это фиксирует тест.
Ожидание: ни одного IcrUnsupported (считаются и пойманные — по созданию экземпляра), исключения только классов таблицы
§6.8; сейчас все случаи проходят без исключений; повторный прогон побитно равен первому (детерминизм). Контраст: с
forward GGC вендора (--icr-vendor-ggc) молекулы без связей падают — замена нужна, а на молекулах со связями весь
выход predict_mol (спектры и фрагменты) побитно равен выходу с заменой (сквозной L1).

Подпроцесс с -B, пакет icr под приватным именем _icr_pkg, tests/fixtures/icr_einops в PYTHONPATH, PL — заглушка.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / 'src/casmi/icr'
VENDOR = ICR / 'vendor'
EINOPS_FIXTURE = ROOT / 'tests/fixtures/icr_einops'

LONG = 'CC(=O)N' + 'CC(=O)NCC(=O)N' * 10        # 147 символов: делитель 8 в cut_size (§3.7)
CASES = {
    'C': ['C'], 'O': ['O'], 'CO': ['CO'],
    'NaCl': ['[Na+].[Cl-]'],
    'Fe': ['[CH-]1C=CC=C1.[CH-]1C=CC=C1.[Fe+2]'], 'FeCl3': ['Cl[Fe](Cl)Cl'],
    'Co': ['CC(=O)[O-].CC(=O)[O-].[Co+2]'],
    'B': ['OB(O)c1ccccc1'], 'Si': ['C[Si](C)(C)OC'],
    'isotopes': ['[13CH3]OC(=O)c1ccccc1', 'OC([2H])([2H])[2H]', '[15NH2]CC(=O)O'],
    'long': [LONG],
    'disconnected': ['CCO.O', 'c1ccccc1.CC(=O)O', 'C[N+](C)(C)C.[Cl-]'],
}
CASES['all'] = [s for v in CASES.values() for s in v]
# одни в батче: в GGC приходит граф без рёбер (FeCl3: круг InChI вендора отрывает металл — ионы без связей)
EDGELESS = ('C', 'O', 'NaCl', 'FeCl3')
# контраст с forward GGC вендора: молекулы без связей падают, на остальных выход побитно равен нашему
VENDOR_RAISES = ('C', 'NaCl', 'FeCl3')
VENDOR_SAME = ('CO', 'Fe', 'B', 'Si', 'isotopes', 'long', 'disconnected')
VENDOR_CONTRAST = VENDOR_RAISES + VENDOR_SAME
# §6.8: классы, которые бросает эталон (и вендор: C2 — его assert); IcrUnsupported сюда не входит
TABLE_CLASSES = {'ValueError', 'TypeError', 'IndexError', 'KeyError', 'RuntimeError', 'AttributeError',
                 'NotImplementedError', 'ZeroDivisionError', 'AssertionError'}

_TORTURE = r'''
import hashlib, importlib.util, json, sys, traceback, warnings
ICR, VENDOR, variant, cases = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
VENDOR_CONTRAST = json.loads(sys.argv[5])
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.loader as L
import _icr_pkg.patches as P
import _icr_pkg.dglsub as D
warnings.filterwarnings('ignore', category=SyntaxWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)
sys.path.insert(0, VENDOR)
L.load_iceberg(VENDOR, stub_pl=True)
import torch
import ms_pred.iceberg.dag_data as dag_data
import ms_pred.iceberg.gen_model as gen_model
import ms_pred.iceberg.inten_model as inten_model
import ms_pred.iceberg.joint_model as joint_model
import ms_pred.nn_utils as nn_pkg
import ms_pred.nn_utils.dgl_modules as dgl_modules

# все созданные IcrUnsupported (и наследники), в том числе пойманные внутри вендора
CREATED = []
_init = D.IcrUnsupported.__init__


def counting_init(self, *args, **kwargs):
    CREATED.append(type(self).__name__)
    super(D.IcrUnsupported, self).__init__(*args, **kwargs)


D.IcrUnsupported.__init__ = counting_init

extra = {}
if variant == 'embed':
    extra = dict(embed_adduct=True, embed_collision=True, embed_elem_group=True, encode_forms=True, add_hs=True)


def node_feats(k):
    return dag_data.TreeProcessor(root_encode='gnn', pe_embed_k=k, add_hs=extra.get('add_hs', False),
                                  embed_elem_group=extra.get('embed_elem_group', False)).get_node_feats()


torch.manual_seed(0)
gen = gen_model.FragGNN(hidden_size=16, layers=1, set_layers=0, mpnn_type='GGNN', pool_op='avg', root_encode='gnn',
                        pe_embed_k=14, embed_instrument=True, dropout=0.0, node_feats=node_feats(14), **extra)
inten = inten_model.IntenGNN(hidden_size=16, gnn_layers=1, set_layers=0, frag_set_layers=1, mpnn_type='GGNN',
                             pool_op='avg', root_encode='gnn', pe_embed_k=0, include_unshifted_mz=True,
                             embed_instrument=True, dropout=0.0, node_feats=node_feats(0), **extra)
model = joint_model.JointModel(gen, inten).to('cpu').eval()
P.install()
attrs = {'gen': [gen.mpnn_type, gen.pool_op, gen.root_encode, gen.set_layers, gen.pe_embed_k, gen.hidden_size],
         'inten': [inten.mpnn_type, inten.pool_op, inten.root_encode, inten.set_layers, inten.pe_embed_k,
                   inten.include_unshifted_mz, inten.hidden_size]}

# счётчики: вызовы GGC на графе без рёбер и вызовы pack (числа не меняются: внутри — те же функции)
STATS = {'edgeless_ggc': 0, 'pack': 0}
GGC = dgl_modules.GatedGraphConv


def counted_ggc(fwd):
    def forward(self, graph, feat, etypes=None):
        STATS['edgeless_ggc'] += graph.num_edges() == 0
        return fwd(self, graph, feat, etypes)
    return forward


def counted_pack(input, lengths):
    STATS['pack'] += 1
    return P.pack_padded_tensor(input, lengths)


nn_pkg.pack_padded_tensor = counted_pack


def predict(smis, adduct, instrument, ce):
    n = len(smis)
    with torch.no_grad():
        r = model.predict_mol(smi=list(smis), collision_eng=[float(ce)] * n, precursor_mz=[0.0] * n,
                              adduct=[adduct] * n, threshold=0.0, device='cpu', max_nodes=100,
                              instrument=[instrument] * n, binned_out=False)
    h = hashlib.sha256()
    for s, f in zip(r['spec'], r['frag']):
        h.update(s.float().cpu().numpy().tobytes())
        h.update(f.cpu().numpy().tobytes())
    return [list(s.shape) for s in r['spec']], h.hexdigest()


def attempt(smis, adduct='[M+H]+', instrument='QTOF', ce=40.0):
    before = len(CREATED)
    STATS['edgeless_ggc'] = STATS['pack'] = 0
    try:
        shapes, digest = predict(smis, adduct, instrument, ce)
        shapes2, digest2 = predict(smis, adduct, instrument, ce)
        out = {'outcome': 'ok', 'shapes': shapes, 'digest': digest,
               'deterministic': shapes == shapes2 and digest == digest2}
    except Exception as e:                # noqa: BLE001 — класс исключения и есть результат
        frame = traceback.extract_tb(e.__traceback__)[-1]
        out = {'outcome': type(e).__name__, 'icr': isinstance(e, D.IcrUnsupported),
               'where': f'{frame.filename.rsplit("/", 1)[-1]}:{frame.lineno}', 'msg': str(e)[:200]}
    out.update(created=CREATED[before:], edgeless_ggc=STATS['edgeless_ggc'], pack=STATS['pack'])
    return out


GGC.forward = counted_ggc(P.ggc_forward)
res = {'attrs': attrs, 'cases': {name: attempt(smis) for name, smis in cases.items()}}
res['all_na_orbitrap'] = attempt(cases['all'], '[M+Na]+', 'Orbitrap', 20.0)
# контраст: forward GGC вендора (диагностика --icr-vendor-ggc) на одноатомных молекулах
P.install(vendor_ggc=True)
GGC.forward = counted_ggc(P.VENDOR['ggc_forward'])
res['vendor_ggc'] = {name: attempt(cases[name]) for name in VENDOR_CONTRAST}
print(json.dumps(res))
'''


def run_torture(variant, cwd):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(EINOPS_FIXTURE))
    r = subprocess.run([sys.executable, '-B', '-c', _TORTURE, str(ICR), str(VENDOR), variant, json.dumps(CASES),
                        json.dumps(VENDOR_CONTRAST)],
                       capture_output=True, text=True, env=env, cwd=cwd, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_case(name, got):
    """Нет IcrUnsupported (ни брошенного, ни созданного); исключение — только класс таблицы §6.8."""
    assert got['created'] == [], (name, got)
    if got['outcome'] != 'ok':
        assert got['outcome'] in TABLE_CLASSES and not got['icr'], (name, got)


@pytest.mark.parametrize('variant', ['table', 'embed'])
def test_torture(variant, tmp_path):
    assert len(LONG) > 140
    got = run_torture(variant, tmp_path)
    assert got['attrs'] == {'gen': ['GGNN', 'avg', 'gnn', 0, 14, 16], 'inten': ['GGNN', 'avg', 'gnn', 0, 0, True, 16]}
    results = dict(got['cases'], all_na_orbitrap=got['all_na_orbitrap'])
    for name, res in results.items():
        check_case(name, res)
    # сейчас все случаи проходят: исход, детерминизм (второй прогон побитно равен первому), один спектр на SMILES
    outcomes = {name: res['outcome'] for name, res in results.items()}
    assert outcomes == {name: 'ok' for name in results}, {k: v for k, v in results.items() if v['outcome'] != 'ok'}
    for name, res in results.items():
        assert res['deterministic'], name
        n_smi = len(CASES['all'] if name == 'all_na_orbitrap' else CASES[name])
        assert len(res['shapes']) == n_smi and all(s[0] > 0 and s[0] % 26 == 0 and s[1] == 2 for s in res['shapes'])
        assert res['pack'] == 2 * 2                         # два вызова pack на predict_mol, два прогона
    # граф без рёбер действительно доходит до замены GGC
    for name in EDGELESS:
        assert got['cases'][name]['edgeless_ggc'] > 0, name
    assert got['cases']['CO']['edgeless_ggc'] == 0         # одноатомные фрагменты CO вендор отбрасывает сам
    # контраст: forward вендора падает на графе без рёбер (§6.8 C1), без IcrUnsupported; на молекуле со связями — ok
    vend = got['vendor_ggc']
    for name in VENDOR_RAISES:
        assert vend[name]['outcome'] == 'RuntimeError' and vend[name]['where'].startswith('dgl_modules.py'), vend[name]
        check_case(name, vend[name])
    for name in VENDOR_SAME:
        assert vend[name]['outcome'] == 'ok' and vend[name]['created'] == [], vend[name]
        assert vend[name]['deterministic'] and vend[name]['digest'] == got['cases'][name]['digest'], name
