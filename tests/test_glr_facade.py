"""Фасад gl_runner.py (casmi.glr.facade) в раскладке пакета ноутбука: <pkg>/gl_runner.py рядом с каталогом glr/
(docs/glr-spec.md §1.8–1.9).

Всё — в подпроцессах, как в ноутбуке c16: импорт фасада (драйвер N1 грузит его по пути под именем gl_runner) при чужом
пакете casmi первым в sys.path, selftest встроенного драйвера N1 (glb_driver.py — строковая константа N1_DRIVER_SRC
ячейки 25 c16, sha256 закреплён) без torch и RDKit, его --fake на эталонном n1_in.json и CLI фасада через fuse.run_gl.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "casmi" / "glr"
NB = ROOT / "artifacts" / "kaggle" / "e006_c16_kernel" / "casmi26-e006-c16.ipynb"
N1_DRIVER_SHA256 = "e919a154b57bda5a52573481348e38d8b4e7c97883532ea5b385bc3cb6f98502"
N1_CELL = 25
C16_OUT = Path(os.environ.get("GLR_C16_OUT", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                              "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/c16_out"))
N1_IN = C16_OUT / "n1_work" / "n1_in.json"


def driver_source() -> str:
    """N1_DRIVER_SRC ячейки 25 c16: литерал строки или ''.join([...литералы...])."""
    src = "".join(json.loads(NB.read_text())["cells"][N1_CELL]["source"])
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["N1_DRIVER_SRC"]:
            v = node.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "join":
                return "".join(ast.literal_eval(v.args[0]))
            return ast.literal_eval(v)
    raise AssertionError("N1_DRIVER_SRC not found in cell 25")


def need_names(text: str) -> list:
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["NEED"]:
            return list(ast.literal_eval(node.value))
    raise AssertionError("NEED not found in the driver")


pytestmark = pytest.mark.skipif(not NB.exists(), reason="нет ноутбука c16")


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    """<tmp>/pkg/gl_runner.py (копия facade.py) + pkg/glr → src/casmi/glr; <tmp>/fake/casmi — чужой пакет casmi, который
    падает при импорте; <tmp>/drv/glb_driver.py — встроенный драйвер N1."""
    base = tmp_path_factory.mktemp("glr_facade")
    pkg = base / "pkg"
    pkg.mkdir()
    shutil.copyfile(SRC / "facade.py", pkg / "gl_runner.py")
    (pkg / "glr").symlink_to(SRC, target_is_directory=True)
    fake = base / "fake" / "casmi"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise ImportError('fake casmi package imported')\n")
    drv = base / "drv"
    drv.mkdir()
    text = driver_source()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == N1_DRIVER_SHA256
    (drv / "glb_driver.py").write_text(text, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(base / "fake"))
    env.pop("GL_WHEELS", None)
    return SimpleNamespace(base=base, pkg=pkg, drv=drv, env=env, need=need_names(text))


def run_py(code, *args, env=None, cwd=None):
    r = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, env=env,
                       cwd=cwd)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


IMPORT = r"""
import importlib.util, json, sys
pkg, need = sys.argv[1], json.loads(sys.argv[2])
before = list(sys.path)

def load():
    spec = importlib.util.spec_from_file_location('gl_runner', pkg + '/gl_runner.py')
    G = importlib.util.module_from_spec(spec)
    sys.modules['gl_runner'] = G
    spec.loader.exec_module(G)
    return G

G = load()
G2 = load()
res = dict(missing=[n for n in need + ['HAVE_NUMBA'] if not hasattr(G, n)],
           heavy=sorted(k for k in ('torch', 'rdkit', 'ms_pred', 'LinSATNet', 'casmi') if k in sys.modules),
           casmi_mods=sorted(k for k in sys.modules if k.startswith('casmi')),
           path_same=sys.path == before,
           canon_shared=G._CANON is sys.modules['_glr_pkg.core']._CANON and G2._CANON is G._CANON,
           pkg_dir=sys.modules['_glr_pkg'].__path__,
           types=[type(G.FLOOR).__name__, type(G.TOPK).__name__, type(G.POWER).__name__, type(G.ENTW).__name__,
                  type(G.TOL).__name__, type(G.PPM).__name__, type(G.HAVE_NUMBA).__name__],
           consts=[G.FLOOR, G.TOPK, G.POWER, G.ENTW, G.TOL, G.PPM, list(G.SUM_CE), type(G.SUM_CE).__name__],
           linsat=G.DEFAULT_LINSAT, main=callable(G.main), no_bytecode=sys.dont_write_bytecode)
try:
    import casmi
    res['fake'] = 'casmi imported'
except ImportError as e:
    res['fake'] = str(e)
print(json.dumps(res))
"""


def test_facade_import_contract(layout):
    got = run_py(IMPORT, layout.pkg, json.dumps(layout.need), env=layout.env, cwd=layout.base)
    assert got["missing"] == [] and got["heavy"] == [] and got["casmi_mods"] == []
    assert got["path_same"] and got["canon_shared"] and got["main"] and got["linsat"] == "paper"
    assert got["no_bytecode"] is True                                  # запись байткода выключена на весь процесс
    assert got["pkg_dir"] == [str(layout.pkg / "glr")]
    assert got["types"] == ["float", "int", "float", "bool", "float", "float", "bool"]
    assert got["consts"] == [0.002, 256, 1.0, True, 0.01, 20.0, [20.0, 40.0, 60.0], "tuple"]
    assert got["fake"] == "fake casmi package imported"                # чужой casmi действительно первым в sys.path
    assert set(layout.need) >= {"setup_env", "load_model", "Predictor", "smiles_ok", "_CANON", "write_json", "Log"}


DRIVER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import glb_driver
G = glb_driver.load_gl(sys.argv[2])                  # как ноутбук: load_gl + selftest в своём процессе
msg = glb_driver.selftest(G)
G2 = glb_driver.load_gl(sys.argv[2])
print(json.dumps(dict(msg=msg, heavy=sorted(k for k in ('torch', 'rdkit', 'ms_pred') if k in sys.modules),
                      same=G2._CANON is G._CANON and G2.Predictor is G.Predictor)))
"""


def test_n1_driver_selftest(layout):
    got = run_py(DRIVER, layout.drv, layout.pkg, env=layout.env, cwd=layout.base)
    assert got["msg"].startswith("glb_driver selftest ok") and got["heavy"] == [] and got["same"]


@pytest.mark.skipif(not N1_IN.exists(), reason="нет n1_work/n1_in.json c16")
def test_n1_driver_fake_mode_on_reference_input(layout, tmp_path):
    """--fake драйвера (без torch и модели) на эталонном n1_in.json c16: план спектров через наш фасад (покрытие,
    корзины CE, merged-CE) даёт ту же структуру выхода и те же счётчики, что эталонный прогон драйвера."""
    out = tmp_path / "n1_out.json"
    r = subprocess.run([sys.executable, str(layout.drv / "glb_driver.py"), str(layout.pkg), str(N1_IN), str(out),
                        "--fake"], capture_output=True, text=True, env=layout.env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    ref_meta = json.loads((C16_OUT / "n1_work" / "n1_out.json.meta.json").read_text())
    assert meta["status"] == "ok" and meta["errors"] == [], meta
    for k in ("n_mols", "n_mols_done", "n_spec", "n_spec_covered", "n_spec_merged", "n_jobs", "done", "n_bad_smiles"):
        assert meta[k] == ref_meta[k], k
    ours = json.loads(out.read_text())
    ref = json.loads((C16_OUT / "n1_work" / "n1_out.json").read_text())
    assert list(ours) == list(ref)
    for mid, mo in ref.items():
        assert ours[mid]["cands"] == mo["cands"]
        assert {s: (v["tag"], v["nb"]) for s, v in ours[mid]["spec"].items()} == {
            s: (v["tag"], v["nb"]) for s, v in mo["spec"].items()}, mid


CKPT = r"""
import sys, torch
from casmi.glft import msp
msp.load()
from ms_pred.glacier import dataset as gl_ds, joint_model as jm
tp = gl_ds.TreeProcessor(pe_embed_k=4, root_encode="graphormer", embed_elem_group=False, multi_hop_max_dist=3)
hp = dict(hidden_size=32, graphormer_layers=1, frag_decoder_layers=1, inten_decoder_layers=1, inten_encoder_layers=1,
          max_breakpoints=8, embed_adduct=True, embed_collision=True, embed_instrument=True, encode_forms=True,
          embed_elem_group=False, pe_embed_k=4, multi_hop_max_dist=3, node_feats=tp.get_node_feats(),
          edge_feats=tp.get_edge_feats(), num_bins=15000, upper_limit=1500, max_broken_bonds=6, inten_dropout=0.0,
          graphormer_dropout=0.0, frag_dropout=0.0)
torch.manual_seed(0)
torch.save({'hyper_parameters': hp, 'state_dict': jm.JointModel(**hp).state_dict()}, sys.argv[1])
print('{}')
"""


def items():
    sp = dict(mz=[45.0335, 27.0229, 29.0386, 31.0178], it=[1.0, 0.3, 0.2, 0.5], prec=47.0491, adduct="[M+H]+",
              mode="positive", instrument="timsTOF", ce_ev=[20.0, 40.0, 60.0], ce_orig="20,40,60", ce_units="eV")
    return [dict(mid="m1", cands=["CCO", "c1ccccc1O", "C1CC"], spectra=[sp]),
            dict(mid="m2", cands=["CCN"], spectra=[dict(sp, mode="negative")]),
            dict(mid="m3", cands=["OCCO"], spectra=[dict(sp, ce_ev=[], ce_orig="")])]


def test_facade_cli_through_run_gl(layout, monkeypatch, tmp_path):
    """CLI фасада, как его зовёт run_gl в c16 (python <pkg>/gl_runner.py PKG IN OUT --device … --budget … --site …),
    при чужом casmi в PYTHONPATH ребёнка: setup_env (--site none) грузит вендор из glr/msp.py, чекпойнт по умолчанию
    <pkg>/ckpt/glacier.pt; журнал загрузок — в <pkg>/glr_loads.jsonl."""
    from casmi.glr import fuse
    ck = layout.pkg / "ckpt" / "glacier.pt"
    if not ck.exists():
        ck.parent.mkdir(exist_ok=True)
        run_py(CKPT, ck, cwd=ROOT)
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    monkeypatch.setenv("PYTHONPATH", layout.env["PYTHONPATH"])
    monkeypatch.delenv("GL_WHEELS", raising=False)
    logs = []
    out = fuse.run_gl(str(layout.pkg), items(), workdir=str(tmp_path / "gl_work"), device="cuda", budget_s=0.0,
                      site="none", python=sys.executable, extra_args=["--any-rdkit", "--ckpt-sha", sha],
                      log=logs.append)
    meta = json.loads((tmp_path / "gl_work" / "gl_out.json.meta.json").read_text())
    assert meta["status"] == "ok", logs
    assert list(out) == ["m1", "m2", "m3"] and list(out["m1"]) == ["CCO", "c1ccccc1O", "C1CC"]
    assert out["m1"]["C1CC"] is None and out["m2"] == {"CCN": None}
    assert all(isinstance(out[m][c], float) for m, c in (("m1", "CCO"), ("m1", "c1ccccc1O"), ("m3", "OCCO")))
    assert (meta["n_mols"], meta["n_mols_covered"], meta["n_mols_scored"], meta["n_bad_smiles"]) == (3, 2, 2, 1)
    assert meta["device"] == "cpu" and meta["linsat"] == "paper" and meta["ckpt_sha256"] == sha
    assert logs[-1]["status"] == "ok" and "[glr" in logs[0]                 # хвост вывода ребёнка, затем сводка meta
    rows = fuse.loads_audit(str(layout.pkg))
    assert rows and rows[-1]["ckpt_sha256"] == sha and rows[-1]["pid"] != os.getpid()


def test_facade_cli_argparse_error(layout, tmp_path):
    r = subprocess.run([sys.executable, str(layout.pkg / "gl_runner.py"), str(layout.pkg)], capture_output=True,
                       text=True, env=layout.env, cwd=tmp_path)
    assert r.returncode == 2 and "usage: gl_runner.py" in r.stderr and os.listdir(tmp_path) == []


def test_facade_writes_no_bytecode(layout, tmp_path):
    """Фасад выключает запись байткода до остальных импортов — и в CLI (bad_input: грузятся api, core, conds, kernels,
    peaks, pins), и при загрузке модулем (как драйвер N1): в копии пакета без __pycache__ у glr он так и не появляется.
    Единственный .pyc — самого фасада при загрузке модулем: загрузчик importlib пишет его до исполнения файла, изнутри
    фасада это не отменить (у эталона так же). Контроль: обычный импорт той же копии __pycache__ пишет."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    shutil.copyfile(SRC / "facade.py", pkg / "gl_runner.py")
    shutil.copytree(SRC, pkg / "glr", ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in layout.env.items() if k != "PYTHONDONTWRITEBYTECODE"}

    def caches():
        return sorted(str(p.relative_to(pkg)) for p in pkg.rglob("__pycache__"))

    out = tmp_path / "out.json"
    r = subprocess.run([sys.executable, str(pkg / "gl_runner.py"), str(pkg), str(tmp_path / "missing.json"), str(out),
                        "--site", "none", "--quiet"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0 and out.read_text() == "{}", r.stderr[-2000:]
    assert caches() == []
    got = run_py(IMPORT, pkg, json.dumps(layout.need), env=env, cwd=tmp_path)
    assert got["missing"] == [] and got["no_bytecode"] is True
    assert caches() == ["__pycache__"]
    assert [p.name.split(".")[0] for p in (pkg / "__pycache__").iterdir()] == ["gl_runner"]
    subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import glr.conds", str(pkg)],
                   check=True, env=env, cwd=tmp_path)
    assert caches() == ["__pycache__", "glr/__pycache__"]
