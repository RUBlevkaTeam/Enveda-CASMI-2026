"""Раскладка пакета icr и его вендора (docs/icr-design.md §1.1, §2.1, §2.8, §6 test_icr_vendor; docs/icr-spec.md §2.6).

- vendor/: 17 файлов замыкания ICEBERG — относительные симлинки на src/casmi/glft/vendor/ms_pred (побайтно равны ему),
  4 новых файла 708148c2 — настоящие файлы с пинами дизайна §1.1, LICENSE-ms-pred — симлинк, таблица NOTICE.md равна
  диску; в iceberg/ и magma/ нет __init__.py; plot_utils / tune_utils / base_hyperopt не поставляются.
- _glr/: ровно 8 симлинков на неизменённые файлы src/casmi/glr (msp.py, linsat.py, fuse.py, facade.py не подключены);
  _glr.api грузится в пакете под приватным именем без torch, msp и linsat.
- pins.py — только литералы, равные дизайну §1.2; модули icr не импортируют casmi.*.
- glft/msp.load() по-прежнему работает (подпроцесс). Неизменность src/casmi/glr проверяет
  tests/test_prepare_glr.py::test_glr_snapshot_current.

Подпроцессы запускаются с -B: импорт по симлинкам не оставляет __pycache__ в дереве icr.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / 'src/casmi/icr'
VENDOR = ICR / 'vendor'
GLFT_VENDOR = ROOT / 'src/casmi/glft/vendor'
GLR = ROOT / 'src/casmi/glr'
MS_PRED_COMMIT = '708148c2a8eb0c32120644436fefd2fe90cd2214'

# 17 файлов, общих с вендором GLACIER (симлинки), и 4 новых файла 708148c2 с пинами docs/icr-design.md §1.1
SHARED = ('ms_pred/__init__.py',
          'ms_pred/common/__init__.py', 'ms_pred/common/chem_utils.py', 'ms_pred/common/denoising_utils.py',
          'ms_pred/common/fingerprint.py', 'ms_pred/common/misc_utils.py', 'ms_pred/common/parallel_utils.py',
          'ms_pred/common/splitter.py',
          'ms_pred/iceberg/dag_data.py',
          'ms_pred/magma/fragmentation.py',
          'ms_pred/nn_utils/__init__.py', 'ms_pred/nn_utils/dgl_graph_ops.py', 'ms_pred/nn_utils/dgl_modules.py',
          'ms_pred/nn_utils/form_embedder.py', 'ms_pred/nn_utils/mol_graph.py', 'ms_pred/nn_utils/nn_utils.py',
          'ms_pred/nn_utils/transformer_layer.py')
NEW = {'ms_pred/iceberg/gen_model.py': ('f2091cd6757139e1f38b3183cd691c8b6aad8c62f9b0a904b15a55b6ba59f4b6', 34130),
       'ms_pred/iceberg/inten_model.py': ('75d3d0534d213518a35d0cd9d4ee4d3f398f0b1518e2f5083491eba1a6cd572d', 33766),
       'ms_pred/iceberg/joint_model.py': ('6db7008dcd16dd545a19a80350f3de925b3e8bab614c387810924cc5fd601034', 7769),
       'ms_pred/magma/run_magma.py': ('a2d3b71b17aa9eb781b35f06532c55cbff9327e628cb4114bec8d92913c34222', 22485)}
LICENSE = 'LICENSE-ms-pred'
NOT_SHIPPED = ('ms_pred/common/plot_utils.py', 'ms_pred/nn_utils/tune_utils.py', 'ms_pred/nn_utils/base_hyperopt.py')
GLR_LINKS = ('__init__.py', 'conds.py', 'kernels.py', 'peaks.py', 'core.py', 'api.py', 'pins.py',
             'LICENSE-MIT-ahmedberatozer.txt')
PINS = {'ICR_GEN_SHA256': '96aa974b6521e759863e134fa515197788ceed4fdce32c1c6c65f23c4b55c823',
        'ICR_GEN_BYTES': 14561116,
        'ICR_INTEN_SHA256': 'a9bd8c8905b2857dd6f64a9918b70698ba36cdc871b4a71f63977869fbdba838',
        'ICR_INTEN_BYTES': 13792909}


def sha_bytes(path: Path):
    b = path.read_bytes()
    return hashlib.sha256(b).hexdigest(), len(b)


def tree(d: Path) -> set:
    """Файлы и симлинки под d (относительные posix-пути), без __pycache__ и *.pyc; симлинки на каталоги не обходятся."""
    out = set()
    for cur, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x != '__pycache__']
        for f in files:
            if not f.endswith('.pyc'):
                out.add((Path(cur) / f).relative_to(d).as_posix())
    return out


def run_py(code, *args, cwd):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    r = subprocess.run([sys.executable, '-B', '-c', code, *map(str, args)], capture_output=True, text=True, env=env,
                       cwd=cwd, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------- vendor ----
def test_vendor_tree_is_exact_closure():
    assert len(SHARED) == 17 and len(NEW) == 4
    assert tree(VENDOR) == set(SHARED) | set(NEW) | {LICENSE, 'NOTICE.md'}
    for rel in NOT_SHIPPED:
        assert not os.path.lexists(VENDOR / rel), rel
    for ns in ('iceberg', 'magma'):            # пакеты-пространства имён, как в ms-pred
        assert (VENDOR / 'ms_pred' / ns).is_dir() and not os.path.lexists(VENDOR / 'ms_pred' / ns / '__init__.py')
    for d in ('', 'common', 'nn_utils'):
        assert (VENDOR / 'ms_pred' / d / '__init__.py').is_file()


def test_shared_files_are_relative_symlinks_to_glft_vendor():
    for rel in SHARED + (LICENSE,):
        link = VENDOR / rel
        target = GLFT_VENDOR / rel
        assert link.is_symlink(), rel
        raw = os.readlink(link)
        assert not os.path.isabs(raw), (rel, raw)
        assert raw == os.path.relpath(target, link.parent), (rel, raw)
        assert link.resolve() == target.resolve() and not target.is_symlink(), rel
        assert link.read_bytes() == target.read_bytes(), rel


def test_new_files_are_pinned_copies():
    for rel, (sha, size) in NEW.items():
        p = VENDOR / rel
        assert p.is_file() and not p.is_symlink(), rel
        assert sha_bytes(p) == (sha, size), rel
        assert b'\r' not in p.read_bytes(), rel    # LF, как в коммите
        assert not (GLFT_VENDOR / rel).exists(), rel  # glft/vendor не менялся: этих файлов там нет


def _pin_rows(text):
    pat = re.compile(r'^\| `(?:ms_pred/)?((?:iceberg|magma)/\w+\.py)` \| `([0-9a-f]{64})` \| (\d+) \|$', re.M)
    return {'ms_pred/' + m[1]: (m[2], int(m[3])) for m in pat.finditer(text)}


def test_new_file_pins_match_design_and_spec():
    assert _pin_rows((ROOT / 'docs/icr-design.md').read_text(encoding='utf-8')) == NEW
    assert _pin_rows((ROOT / 'docs/icr-spec.md').read_text(encoding='utf-8')) == NEW


def test_notice_table_matches_disk():
    text = (VENDOR / 'NOTICE.md').read_text(encoding='utf-8')
    pat = re.compile(r'^\| `([^`]+)` \| `([0-9a-f]{64})` \| (\d+) \| ([^|]+) \|$', re.M)
    rows = {m[1]: (m[2], int(m[3]), m[4].strip()) for m in pat.finditer(text)}
    assert len(rows) == 22 and set(rows) == set(SHARED) | set(NEW) | {LICENSE}
    for rel, (sha, size, kind) in rows.items():
        assert (sha, size) == sha_bytes(VENDOR / rel), rel
        assert kind.startswith('новый' if rel in NEW else 'симлинк'), (rel, kind)
    assert MS_PRED_COMMIT in text and 'MIT' in text and 'https://github.com/coleygroup/ms-pred' in text
    for rel in NOT_SHIPPED:
        assert rel.split('/', 1)[1] in text, rel
    assert '__icr_placeholder__' in text


def test_license_is_ms_pred_mit():
    text = (VENDOR / LICENSE).read_text(encoding='utf-8')
    assert 'MIT License' in text and 'Samuel Goldman' in text


# --------------------------------------------------------------------------------------------------- _glr ----
def test_glr_subpackage_links():
    d = ICR / '_glr'
    assert tree(d) == set(GLR_LINKS)
    for name in GLR_LINKS:
        link = d / name
        assert link.is_symlink(), name
        assert os.readlink(link) == f'../../glr/{name}', name
        assert link.resolve() == (GLR / name).resolve() and not (GLR / name).is_symlink(), name
    for name in ('msp.py', 'linsat.py', 'fuse.py', 'facade.py', 'vendor'):
        assert not os.path.lexists(d / name), name


_GLR_IMPORT = r'''
import importlib.util, json, sys
icr = sys.argv[1]
spec = importlib.util.spec_from_file_location('_icr_pkg', icr + '/__init__.py', submodule_search_locations=[icr])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg._glr.api as api
import _icr_pkg.pins as pins
import _icr_pkg.stubs as stubs
mods = sorted(sys.modules)
print(json.dumps({
    'mods': [m for m in mods if m.startswith('_icr_pkg')],
    'heavy': [m for m in mods if m.split('.')[0] in ('torch', 'rdkit', 'ms_pred', 'LinSATNet', 'casmi', 'dgl',
                                                       'torch_scatter', 'pytorch_lightning', 'einops')],
    'api_file': api.__file__,
    'has': [hasattr(api, n) for n in ('_torch_runtime', 'write_json', 'Log', 'sha256_file', '_site_dir', '_unload',
                                       'wheel_files', 'PIP_INSTALL', 'PIP_TAIL', 'SITE_MARKER', 'CUBLAS_CFG')],
    'pins': {k: getattr(pins, k) for k in dir(pins) if k.startswith('ICR_')},
}))
'''


def test_glr_api_loads_without_msp_linsat_torch(tmp_path):
    got = run_py(_GLR_IMPORT, ICR, cwd=tmp_path)
    assert got['mods'] == ['_icr_pkg', '_icr_pkg._glr', '_icr_pkg._glr.api', '_icr_pkg._glr.conds',
                           '_icr_pkg._glr.core', '_icr_pkg._glr.kernels', '_icr_pkg._glr.peaks', '_icr_pkg._glr.pins',
                           '_icr_pkg.pins', '_icr_pkg.stubs']
    assert got['heavy'] == []
    assert got['api_file'] == str(ICR / '_glr' / 'api.py')
    assert all(got['has'])
    assert got['pins'] == PINS


# ------------------------------------------------------------------------------------------- pins, импорты ----
def test_pins_are_literals_matching_design():
    tree_ = ast.parse((ICR / 'pins.py').read_text(encoding='utf-8'))
    body = tree_.body
    assert isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)       # docstring
    vals = {}
    for node in body[1:]:
        assert isinstance(node, ast.Assign) and len(node.targets) == 1, ast.dump(node)
        assert isinstance(node.value, ast.Constant), ast.dump(node)
        vals[node.targets[0].id] = node.value.value
    assert vals == PINS
    design = (ROOT / 'docs/icr-design.md').read_text(encoding='utf-8')
    rows = {m[1]: (m[2], int(m[3].replace(' ', ''))) for m in
            re.finditer(r'^\| `ckpt/(gen|inten)\.pt` \| `([0-9a-f]{64})` \| ([\d ]+) \|$', design, re.M)}
    assert rows == {'gen': (PINS['ICR_GEN_SHA256'], PINS['ICR_GEN_BYTES']),
                    'inten': (PINS['ICR_INTEN_SHA256'], PINS['ICR_INTEN_BYTES'])}


def test_icr_modules_never_import_casmi():
    """Модули icr (настоящие файлы, без vendor/ и _glr/) импортируют только stdlib, сторонние пакеты и свои модули
    относительно; __init__.py — только docstring."""
    own = [p for p in ICR.glob('*.py') if not p.is_symlink()]
    assert {p.name for p in own} >= {'__init__.py', 'pins.py', 'stubs.py'}
    for p in own:
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or '']
            else:
                continue
            for n in names:
                assert n.split('.')[0] != 'casmi' and 'msp' not in n.split('.'), (p.name, n)
    init = ast.parse((ICR / '__init__.py').read_text(encoding='utf-8')).body
    assert len(init) == 1 and isinstance(init[0], ast.Expr) and isinstance(init[0].value.value, str)


# --------------------------------------------------------------------------------------------------- glft ----
_MSP_LOAD = r'''
import json, sys
from casmi.glft import msp
m = msp.load(inference=True)
print(json.dumps({'file': m.__file__, 'joint': sys.modules['ms_pred.glacier.joint_model'].__file__}))
'''


def test_glft_msp_load_still_works(tmp_path):
    got = run_py(_MSP_LOAD, cwd=tmp_path)
    assert got['file'] == str(GLFT_VENDOR / 'ms_pred' / '__init__.py')
    assert got['joint'] == str(GLFT_VENDOR / 'ms_pred' / 'glacier' / 'joint_model.py')
