"""Сборщик форка E006 (scripts/prepare_kaggle_e006.py): allowlist чистой сборки, сочетания флагов, ячейки без Engine 1
и Engine 2 без FP, побайтная неизменность прежних сборок — на скачанном ноутбуке E006
(canqiang/casmi26-e006-window-40-ice-fallback-true, `kaggle kernels pull -m`). Путь к .ipynb — $CASMI_E006_SRC или
artifacts/kaggle/e006_src/ (kernel-metadata.json рядом); нет файла — пропуск. artifacts/kaggle/e006_src/ — локальная
копия чужого ноутбука только как вход тестов и сборки (artifacts/ в .gitignore; в git не класть)."""
from __future__ import annotations

import ast
import builtins
import copy
import glob
import hashlib
import json
import math
import os
import pathlib
import subprocess
import symtable
import sys
import textwrap
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import prepare_kaggle_e006 as pk  # noqa: E402
from prepare_kaggle_fusion import EXTRA_CODE, ours_runner_source  # noqa: E402

from casmi import config  # noqa: E402

E006_NAME = "casmi26-e006-window-40-ice-fallback-true.ipynb"


def _e006_src() -> pathlib.Path | None:
    for p in (os.environ.get("CASMI_E006_SRC"), config.artifacts_dir() / "kaggle" / "e006_src" / E006_NAME):
        if p and pathlib.Path(p).is_file() and (pathlib.Path(p).parent / "kernel-metadata.json").is_file():
            return pathlib.Path(p)
    return None


SRC = _e006_src()
needs_src = pytest.mark.skipif(SRC is None, reason="нет скачанного E006 ($CASMI_E006_SRC)")
CLEAN_MIN = ["--clean", "--no-e1", "--e2-nofp", "--ours-gap-beta", "1.0", "--base-src", "rrf"]
MIN0 = ["--clean", "--no-e1", "--e2-nofp", "--ours-gap-beta", "1.0", "--base-src", "ours", "--ours-model", "A4R",
        "--ours-kernel", "casmi-train-a4ptrain"]      # кандидат Ч-мин (artifacts/kaggle/clean_min0_kernel)
C10 = ["--pairtail", "--ours-gap-beta", "1.0", "--e2rank2", "--pc-rel", "150"]
MIN1 = ["--clean", "--no-e1", "--e2-nofp", "--pc-ours", "--ours-gap-beta", "1.0", "--base-src", "rrf"]   # Ч-мин + наш
PSEUDO = ["--pseudo", "kratosyan/casmi-pseudo"]                       # PubChem (artifacts/kaggle/clean_min1_kernel)
PCM = "PC_OURS_MODULE = "                                             # маркер ячейки PubChem-канала --pc-ours


def _args(flags, meta=None, slug="t"):
    return pk.parse_args(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(meta or SRC.parent /
                          "kernel-metadata.json"), "--slug", slug, "--out", "t"] + list(flags))


def _build(flags, meta=None):
    return pk.build(_args(flags, meta))


def _code(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell(nb, marker):
    hit = [s for s in _code(nb) if marker in s]
    assert len(hit) == 1, (marker, len(hit))
    return hit[0]


def _index(nb, marker):
    return next(i for i, c in enumerate(nb["cells"]) if marker in "".join(c["source"]))


def _eng_sources(nb):
    """Встроенные исходники Engine 2 (ENG_FILES + eng_runner.py) после всех патчей."""
    s = _cell(nb, "ENG_FILES = {")
    out = {}
    for node in ast.parse(s).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ENG_FILES":
            out.update(ast.literal_eval(node.value))
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and node.value.args
              and isinstance(node.value.args[0], ast.Constant) and "eng_runner.py" in ast.get_source_segment(s, node)):
            out["eng_runner.py"] = node.value.args[0].value
    return out


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)


def _cell_names(src):
    """(нужны на уровне модуля, определены, нужны вложенным областям к моменту вызова) — по AST и symtable."""
    need, define, later = set(), set(), set()
    stack = list(ast.iter_child_nodes(ast.parse(src)))
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Name):
            (define if isinstance(n.ctx, ast.Store) else need).add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            define |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            define.add(n.name)
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):   # 3.12: таблиц для них нет
            local = {t.id for g in ast.walk(n) if isinstance(g, ast.comprehension)
                     for t in ast.walk(g.target) if isinstance(t, ast.Name)}
            local |= {a.arg for a in ast.walk(n) if isinstance(a, ast.arg)}
            need |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)} - local
            continue
        if isinstance(n, _SCOPES):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                define.add(n.name)
                stack.extend(n.decorator_list)
                if not isinstance(n, ast.ClassDef):
                    stack.extend(d for d in n.args.defaults + n.args.kw_defaults if d is not None)
            continue
        stack.extend(ast.iter_child_nodes(n))

    def walk(t):
        for ch in t.get_children():
            for sym in ch.get_symbols():
                if sym.is_global() and sym.is_referenced():
                    later.add(sym.get_name())
                if sym.is_declared_global() and sym.is_assigned():
                    define.add(sym.get_name())
            walk(ch)
    walk(symtable.symtable(src, "<cell>", "exec"))
    return need, define, later


def _name_errors(cells, script=False):
    """Статический поиск NameError по ячейкам по порядку: имя нужно до определения в предыдущих ячейках (или в этой же)
    либо функции ссылаются на глобальное имя, которого нет нигде. Код не выполняется; script — файл (есть __file__)."""
    known = set(dir(builtins)) | {"display", "get_ipython", "__name__"} | ({"__file__"} if script else set())
    errors, later_all = [], {}
    for i, src in enumerate(cells):
        need, define, later = _cell_names(src)
        if need - known - define:
            errors.append((i, sorted(need - known - define)))
        known |= define
        for x in later:
            later_all.setdefault(x, i)
    return errors + [(i, [x]) for x, i in later_all.items() if x not in known]


# ---- без новых флагов: прежняя сборка -------------------------------------------------------------------------------
@needs_src
def test_default_build_untouched():
    nb, meta = _build(C10)
    src_meta = json.load(open(SRC.parent / "kernel-metadata.json"))
    assert meta["dataset_sources"] == [d for d in src_meta["dataset_sources"] if d] + [
        "kratosyan/casmi-code", "kratosyan/casmi-artifacts", "kratosyan/casmi-static", "kratosyan/rdkit-wheel"]
    text = "".join("".join(c["source"]) for c in nb["cells"])
    for tag in ("NO-E1", "E2-NOFP", "PC-OFF", "CLEAN (kratosyan)", "NO-DREAMS", "## Attribution", "_extra.json"):
        assert tag not in text, tag
    assert "import v1engine" in text and "dreams_np_mass.npy" in text
    assert "E.find('rank_train.npz')" in _eng_sources(nb)["eng_runner.py"]


@needs_src
def test_clean_check_sees_embedded_sources():
    """Проверка чистоты читает и встроенные исходники Engine 2 (в ячейке они — экранированные строковые литералы)."""
    nb, meta = _build(CLEAN_MIN)
    pk.check_clean(nb, meta, "kratosyan")
    nb_bad, _ = _build(["--no-e1", "--ours-gap-beta", "1.0"])      # Engine 2 с FP и pv-ранкером
    with pytest.raises(ValueError, match="rank_train"):
        pk.check_clean(nb_bad, meta, "kratosyan")


@needs_src
def test_c10_matches_reference(tmp_path, monkeypatch):
    """c10 без новых флагов совпадает с собранным ранее artifacts/kaggle/e006_c10_kernel (кроме OURS_SRC: его исходник —
    наш ноутбук, он меняется независимо)."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / "e006_c10_kernel"
    if not (ref / "casmi26-e006-c10.ipynb").is_file():
        pytest.skip("нет эталона c10")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", "casmi26-e006-c10", "--out", "c10"] + C10)
    out = tmp_path / "kaggle" / "c10"
    assert (out / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()

    def strip(p):
        return [ln for ln in (out if p == "new" else ref).joinpath("casmi26-e006-c10.ipynb").read_text().splitlines()
                if '"OURS_SRC = ' not in ln]
    assert strip("new") == strip("ref")


# Эталонные sha256 сборок без новых флагов (slug casmi26-<имя>): ноутбук без строки OURS_SRC (её исходник — наш ноутбук,
# он меняется независимо; сборку OURS_SRC стережёт test_ours_runner_golden) и kernel-metadata.json. Записаны сборщиком до
# чистой сборки (HEAD fda03ee) на E006 с sha256 ниже; a4g3 — после правки --ours-kernel (подключается только models/).
E006_SHA = ("ee55b55c7f5bdb08f1a8154396b18fdb0203fb7178b3a52429e0999e69ad7e53",
            "2565b0637f002f15021dbfc72dde9bb98c5fc05305eeed4d9f8b89e26a9c9780")
GOLDEN = {
    "ctrl": ([], "cbeb382980bdf97501a620a4ed675ba38aec3376a7d8ae3b43b208ff232bf145",
             "437c367621b69cdce737c840d79e86fa6605b52b27cb0b65850b0548631aa73d"),
    "pairtail": (["--pairtail"], "2f5eac0d9f83d9225fa4bd2703ae79a5d4bd5f33c59094eed0334e260776df0d",
                 "913a746e28262356e8a11b74779c962464fbcdf55f242dc988e11d4e9a90f781"),
    "oursgap": (["--ours-gap-beta", "1.0"], "6d891152889a29bf1dcac9a6fdd04781e8991c57917bb3184764255c9dfebefb",
                "bcd7cbbcee0f28c3f40aff5f3d9355809264493ce19f38dcbdc3f4212f5675a6"),
    "c4": (["--pairtail", "--ours-gap-beta", "1.0"], "2f62fdaa54fb645833ed2d9b286dc95239bc2de5cc31b7b001da750e192676bf",
           "07a839c0ec7ac38844fb4950cd6aad75b7592cf99cf33c50de968569e0bed307"),
    "c5": (["--ours-all-beta", "1.0"], "999ffd148fe55e82388e29fbd315fe4ceb6b33bb7b3146a31abe335e60554173",
           "ca964661329f32f7aededab0b0f09b2679ef463d9944f055f7ef859b12338465"),
    "c6": (["--pairtail", "--ours-nogl-beta", "1.0"], "418b0c80c96d73b3b662df1b1548b63322f398083a6e9bdbc0296eaaf0233540",
           "73e8ecab83766f52e47e2250ccf9cb0dafb3732af4606454c790157d6c611718"),
    "c8": (["--pairtail", "--ours-gap-beta", "1.0", "--zoli-gap-beta", "1.0"],
           "0fcc11a9b6992d315fc30ac37f3d78db03eea1371839194786eede55ee479fa3",
           "18c2ad14afdbf779529682277f0bcad5b8ecd3d4bde0cfa8a667c083ed3ba304"),
    "c9": (["--pairtail", "--ours-gap-beta", "1.0", "--msnet-lam", "0.5"],
           "8d4177e02abf1f8ece4a39ca5da479d9561e6e018759e76d9b091cc0d33dbc2c",
           "45c270a0fc4006d7cf13dfd664908ad674e372b2bea3b4a41d2304eef16901a3"),
    "c10": (C10, "80f3eab09b310740472cf9f6fa0efb2174a32427f52c3ef45bdd6a8d1b143254",
            "b8ce1f16888735d9776214436894919e95f972d1a174c889734999436a876d05"),
    "c10p": (C10 + ["--pseudo", "kratosyan/casmi-pseudo"],
             "1c9185a2a62f32b0ba030e4c59a7d3c12e3e0896e2eaeb337060b2db42bdc16d",
             "32ae4866d0136bf36cabd163e2c0d05d2b76a746b3cb7e03ecf0f7b78436b655"),
    "pseudo": (["--ours-gap-beta", "1.0", "--pseudo", "kratosyan/casmi-pseudo"],
               "93f6b8cb683f2382465f395cfc64361a194192827f3e323c94afb60e7646f5f4",
               "0f3d23e00cb9fd86d0220f0ec171cae6797fabaa209bae0a8f7a34d73ddc609c"),
    "noglp": (["--ours-nogl-beta", "1.0", "--pc-rel", "200", "--pseudo", "kratosyan/casmi-pseudo", "--e2rank2"],
              "377b9ff115e789b9d9a99002c667de5ad76a97ffb3e270defd402c9bb1192d0f",
              "be0fe7e62d54888983048e8b2ede16f8acc3c5145dea146456ec1570200434aa"),
    "a4g3": (["--pairtail", "--ours-all-beta", "0.5", "--ours-model", "A4G3", "--ours-kernel", "casmi-train-a4g3",
              "--msnet-lam", "0.5"], "abd2ec206967e2087596cb63f3384d0fbcd8394e6cbdc9f4e994cad96f9522c3",
             "21500c8051142932ecf758371700cb912d7d0ac1e0bf792593948781394cc55d"),
}


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


@needs_src
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_default_builds_golden(name):
    """Сборки без новых флагов побайтно прежние (кроме строки OURS_SRC)."""
    if (_sha(SRC), _sha(SRC.parent / "kernel-metadata.json")) != E006_SHA:
        pytest.skip("другая версия E006 — эталонные sha256 к ней не относятся")
    flags, nb_sha, meta_sha = GOLDEN[name]
    nb, meta = pk.build(pk.parse_args(["--user", "kratosyan", "--src", str(SRC), "--src-meta",
                                       str(SRC.parent / "kernel-metadata.json"), "--slug", f"casmi26-{name}",
                                       "--out", "k"] + flags))
    text = "\n".join(ln for ln in json.dumps(nb, ensure_ascii=False, indent=1).splitlines() if '"OURS_SRC = ' not in ln)
    assert hashlib.sha256(text.encode()).hexdigest() == nb_sha
    assert hashlib.sha256(json.dumps(meta, indent=1).encode()).hexdigest() == meta_sha


def test_ours_runner_golden(tmp_path):
    """Сборка скрипта OURS из ноутбука (без extra) прежняя: синтетический ноутбук, sha256 — от сборщика HEAD fda03ee."""
    cells = ["MODEL = 'ltr4_ENP'   # модель\nPROBE = 'x'\nGEN = False\nICE = True\nK = 1\n",
             "import os\nprint('setup')\n", "print('cache')\n",
             "if MODEL:\n    score = 1\n    preds = ltr.rank_top(f, score)\n"
             "    if GEN:\n        preds = {m: gen_preds.get(m, v) for m, v in preds.items()}\nprint(len(preds))\n"]
    nb = {"cells": [{"cell_type": "markdown", "source": ["# t\n"]}]
          + [{"cell_type": "code", "source": c.splitlines(True)} for c in cells]}
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps(nb))
    for kw, want in ((dict(), "e7b39e1efc60310a6a484c17c943a65a0e3d70a69b68f4543d16507c0be2be5e"),
                     (dict(k=25, model="A4R"), "9d62cff72e2f1e5cb764d00da16ddb07d7691ff258ac3314a3dc096af1f38644"),
                     (dict(gen=True), "146b09ebb666f5db4be78754599c2265040d6f46d9e488c9957f3d872fbf8f3b")):
        assert hashlib.sha256(ours_runner_source(p, **kw).encode()).hexdigest() == want, kw
        assert ours_runner_source(p, extra=False, **kw) == ours_runner_source(p, **kw)


# ---- --clean: allowlist ---------------------------------------------------------------------------------------------
def test_allowlist_constants():
    allowed = pk.clean_allowed("kratosyan")
    assert not allowed & set(pk.CLEAN_DROP)
    assert set(pk.ZOLI_DATASETS) <= set(pk.CLEAN_DROP) and set(pk.E2NOFP_DROP) <= set(pk.CLEAN_DROP)
    assert "ahmedberatozer/casmi26-pubchem-tier" in allowed
    assert "ahmedberatozer/casmi26-pubchem-tier" not in pk.clean_allowed("kratosyan", pc_ours=True)
    assert set(pk.PC_OURS_DROP) == {"ahmedberatozer/casmi26-v3-models", "ahmedberatozer/casmi26-pubchem-tier"}
    assert pk.PC_OURS_REL_PROMO < pk.PC_OURS_REL_TH


@needs_src
def test_clean_min0():
    nb, meta = _build(CLEAN_MIN)
    ds = meta["dataset_sources"]
    assert set(ds) <= pk.clean_allowed("kratosyan") and not set(ds) & set(pk.CLEAN_DROP)
    for d in ("ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier", "megayak/casmi26-simulated-ranker-rows",
              "prvsiyan/coconut-casmi26-candidates", "prvsiyan/chebi-lipidmaps-casmi26", "kratosyan/casmi-code",
              "kratosyan/casmi-artifacts", "kratosyan/casmi-static", "metric/rdkit-2026-3-3-wheel",
              "ahmedberatozer/casmi26-pubchem-tier"):
        assert d in ds, d
    assert meta["kernel_sources"] == [] and meta["model_sources"] == []
    code = _code(nb)
    for s in code:
        compile(s, "<cell>", "exec")
        for t in pk.CLEAN_FORBIDDEN:
            assert t not in s, t
    # PubChem-канал выключен, smoke-проверка его не требует; хвост DreaMS удалён
    pc = _cell(nb, "PC-OFF: PubChem channel disabled")
    assert "PC = {}" in pc and "subprocess" not in pc
    assert pk.PC_OFF_SMOKE_NEW in _cell(nb, "def _e004_postflight(scope):")
    assert "_dm_paths = []" in _cell(nb, "METRIC_SOURCE_SHA256")
    first = "".join(nb["cells"][0]["source"])
    assert first.startswith("# CASMI26 E006 fork: t") and "## Attribution" in first
    for name in ("ms-pred", "708148c2", "arXiv:2606.29161", "10.1101/2025.05.28.656653", "MassSpecGym", "COCONUT",
                 "dmitriigluzdov", "prvsiyan", "megayak", "ahmedberatozer", "samanyu1808", "LIPID MAPS", "PubChem"):
        assert name in first, name


STALE_TEXT = ["checks the v4b model files against their manifest", "prvsiyan's fingerprint models and MetFrag-lite",
              "blends two gradient-boosted rankers", "engine FP bank fpnet_full1 (v4m", "fe_v4 feature families computed",
              "PubChem-only candidates enter the main list only when", "are the ms-pred MassSpecGym models as packaged",
              "weight None for all molecules"]


@needs_src
def test_min0_candidate(tmp_path, monkeypatch):
    """Кандидат Ч-мин: BASE из OURS (A4R из выхода casmi-train-a4ptrain), тексты не описывают отключённое как работающее;
    собранный artifacts/kaggle/clean_min0_kernel совпадает со свежей сборкой."""
    nb, meta = _build(MIN0)
    assert set(meta["dataset_sources"]) <= pk.clean_allowed("kratosyan")
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] and meta["model_sources"] == []
    code = "\n".join(_code(nb))
    assert "BASE_SRC, BASE_ALPHA, BASE_KRR = 'ours', 0.6, 3.0" in code
    ours_src = next(ast.literal_eval(n.value) for n in ast.parse(_cell(nb, "# OURS (kratosyan)")).body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "OURS_SRC")
    assert "    MODEL = 'A4R'\n" in ours_src and "_ours_extra" in ours_src
    text = "".join("".join(c["source"]) for c in nb["cells"])
    for t in STALE_TEXT:
        assert t not in text, t
    first = "".join(nb["cells"][0]["source"])
    assert "A4R learning-to-rank list" in first and "casmi-train-a4ptrain" in first
    assert "tensor equality with the official ms-pred checkpoints is being verified" in first
    assert "licence of their wrapper code" in first and "is not stated" in first
    credits = _cell(nb, pk.CREDITS_MARK)
    for t in ("(removed in this fork)", "(his fingerprint models and ranker rows are not used in this fork)",
              "nor the FPNet A+B of the PubChem channel", "is in the first cell"):
        assert t in credits, t
    assert "the PubChem channel that uses them is off" in _cell(nb, pk.SETUP_DOC_MARK)
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / "clean_min0_kernel"
    if not (ref / "casmi26-clean-min0.ipynb").is_file():
        pytest.skip("нет собранного clean_min0_kernel")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", "casmi26-clean-min0", "--out", "m"] + MIN0)
    out = tmp_path / "kaggle" / "m"
    assert (out / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()
    assert (out / "casmi26-clean-min0.ipynb").read_bytes() == (ref / "casmi26-clean-min0.ipynb").read_bytes()


@needs_src
def test_clean_texts_follow_flags():
    """Без --clean тексты E006 прежние; --e2-nofp правит только описание Engine 2; --no-e1 без --clean — титры
    говорят, что FPNet A+B PubChem-канала ещё работает."""
    nb, _ = _build(["--e2-nofp"])
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "checks the v4b model files against their manifest" in text and "engine FP bank fpnet_full1 (v4m" in text
    assert "blends two gradient-boosted rankers" not in text and "(removed in this fork)" in text
    nb, _ = _build(["--no-e1"])
    credits = _cell(nb, pk.CREDITS_MARK)
    assert "the PubChem channel still uses his FPNet A+B" in credits and "(removed in this fork)" not in credits
    assert "blends two gradient-boosted rankers" in "".join("".join(c["source"]) for c in nb["cells"])


@needs_src
@pytest.mark.parametrize("inject", [
    pk.PAIRTAIL,                                                    # PairTail целиком (строки fppair FPNet megayak)
    "z = np.load(E.find('sim_rank_rows_fp16k.npz'))\n",
    "m = torch.load(glob.glob('/kaggle/input/**/ours_fpnet_f0.pt', recursive=True)[0])\n",
    "rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'])\n",
])
def test_clean_rejects_fp_rows_and_old_pc_runner(inject):
    """check_clean — последний рубеж: строки и веса FPNet megayak из allowlist-датасета и раннер PubChem v3 не проходят,
    даже если попали в ноутбук в обход флагов."""
    nb, meta = _build(CLEAN_MIN)
    pk.check_clean(nb, meta, "kratosyan")
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    cell["source"] = (inject + "".join(cell["source"])).splitlines(keepends=True)
    with pytest.raises(ValueError, match="недопустимых весов"):
        pk.check_clean(nb, meta, "kratosyan")


@needs_src
def test_ours_kernel_links_models_only(tmp_path):
    """--ours-kernel: в ours_input подключается только models/ выхода кернела — find нашего ноутбука (первое совпадение
    glob) видит один A4R.json, а не оценку из results/."""
    nb, _ = _build(MIN0)
    s = _cell(nb, "# OURS (kratosyan)")
    i, j = s.index("    # OURS-KERNEL (kratosyan)"), s.index(pk.OURS_KERNEL_AT)
    snippet = "\n".join(ln[4:] for ln in s[i:j].splitlines()).replace("/kaggle/input", str(tmp_path / "input"))
    out = tmp_path / "input" / "notebooks" / "kratosyan" / "casmi-train-a4ptrain" / "art"
    for sub in ("models", "results"):
        (out / sub).mkdir(parents=True)
        (out / sub / "A4R.json").write_text(json.dumps({"sub": sub}))
    (out / "models" / "A4R__0.txt").write_text("tree")
    oi = tmp_path / "ours_input"
    oi.mkdir()
    import glob as _glob
    exec(compile(snippet, "ours_kernel", "exec"), {"glob": _glob, "os": os, "_oi": str(oi)})
    hits = _glob.glob(f"{oi}/**/A4R.json", recursive=True)
    assert len(hits) == 1 and json.load(open(hits[0])) == {"sub": "models"}
    assert _glob.glob(f"{oi}/**/A4R__0.txt", recursive=True)
    (out / "models" / "A4R.json").unlink()
    (oi / "casmi-train-a4ptrain").unlink()
    with pytest.raises(AssertionError, match="OURS-KERNEL"):
        exec(compile(snippet, "ours_kernel", "exec"), {"glob": _glob, "os": os, "_oi": str(oi)})


@needs_src
def test_clean_rejects_unknown_dataset(tmp_path):
    meta = json.load(open(SRC.parent / "kernel-metadata.json"))
    meta["dataset_sources"] = meta["dataset_sources"] + ["someone/new-weights"]
    (tmp_path / "kernel-metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="someone/new-weights"):
        _build(CLEAN_MIN, meta=tmp_path / "kernel-metadata.json")
    nb, m = _build([], meta=tmp_path / "kernel-metadata.json")     # без --clean allowlist не действует
    assert "someone/new-weights" in m["dataset_sources"]


@needs_src
def test_clean_rejects_msnet_datasets():
    with pytest.raises(ValueError, match="casmi-code-gnn"):
        _build(CLEAN_MIN + ["--msnet-lam", "0.5"])


@needs_src
def test_clean_pseudo_and_ours_kernel():
    nb, meta = _build(CLEAN_MIN + ["--pseudo", "kratosyan/casmi-pseudo", "--ours-kernel", "casmi-train-a4ptrain"])
    assert "kratosyan/casmi-pseudo" in meta["dataset_sources"]
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"]
    dump = _cell(nb, "PSEUDO-DUMP (kratosyan)")
    assert "ours_extra=globals().get('OURS_EXTRA', {})" in dump
    with pytest.raises(ValueError, match="someone"):
        _build(CLEAN_MIN + ["--pseudo", "someone/pseudo"])


@pytest.mark.parametrize("flags", [
    ["--clean"], ["--clean", "--no-e1"], ["--clean", "--e2-nofp"],
    CLEAN_MIN + ["--zoli-gap-beta", "1.0"], ["--clean", "--no-e1", "--e2-nofp", "--join-n", "50"],
    ["--no-e1", "--join-n", "50"], ["--e2-nofp", "--pairtail"], ["--base-src", "ours"],
    ["--pc-ours", "--join-n", "50"], ["--pc-rel-th", "80"], ["--pc-calib", "c.json"], ["--pc-taut-top", "200"],
    ["--pc-ours", "--pc-taut-top", "-1"],
    ["--fill-empty-ours"], ["--pairtail", "--fill-empty-ours"], ["--gl-covered-only", "x"],
    ["--ours-gap-beta", "1.0", "--gl-covered-only", "final", "--msnet-lam", "0.5"],
    ["--pc-e1", "--pc-ours"], ["--pc-e1", "k0"], ["--pc-e1", "k0", "k1", "k2"], ["--pc-e1", "kratosyan/k0", "k1"],
    ["--pc-e1", "--join-n", "50"], ["--clean", "--no-e1", "--e2-nofp", "--bio-src", "prvsiyan"], ["--bio-src", "x"],
])
def test_bad_flag_combinations(flags):
    with pytest.raises(SystemExit):
        pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + flags)


# ---- --pc-ours: PubChem-канал на нашей FPNet (WP4) ------------------------------------------------------------------
def _assign(src, target):
    """Значение литерала присваивания верхнего уровня ячейки с целью target (как в исходнике: 'A' или 'A, B')."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]).strip("()") == target:
            return ast.literal_eval(n.value)
    raise KeyError(target)


def _top_assigned(src):
    """Имена, которым ячейка присваивает значение на верхнем уровне."""
    return {t.id for n in ast.parse(src).body if isinstance(n, ast.Assign)
            for tg in n.targets for t in ast.walk(tg) if isinstance(t, ast.Name)}


@needs_src
def test_pc_ours_min1():
    """Ч-мин с нашим PubChem-каналом: ячейка канала — наш раннер (встроены текущие исходники), без v3 и tier; пороги гейта
    (REL_TH, продвижение по rel) — только константы ячейки канала (предварительные), остальное слияние и smoke-проверка
    наблюдателя — как в E006."""
    nb, meta = _build(MIN1)
    ds = meta["dataset_sources"]
    assert set(ds) <= pk.clean_allowed("kratosyan", pc_ours=True)
    assert not set(ds) & (set(pk.CLEAN_DROP) | set(pk.PC_OURS_DROP))
    for d in ("dmitriigluzdov/casmi26-pubchem-popularity-prior", "ahmedberatozer/casmi26-v2-pool", "kratosyan/casmi-code",
              "kratosyan/casmi-artifacts", "ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier"):
        assert ds.count(d) == 1, d
    pk.check_clean(nb, meta, "kratosyan", pc_ours=True)
    with pytest.raises(ValueError, match="pubchem-tier"):          # tier при --pc-ours — вне allowlist
        pk.check_clean(nb, dict(meta, dataset_sources=ds + ["ahmedberatozer/casmi26-pubchem-tier"]), "kratosyan",
                       pc_ours=True)
    pc = _cell(nb, PCM)
    assert _assign(pc, "PC_OURS_MODULE") == (config.PROJECT_ROOT / "src" / "casmi" / "pubchem_channel.py").read_text()
    assert _assign(pc, "PC_OURS_RUNNER") == (config.PROJECT_ROOT / "scripts" / "pc_channel_runner.py").read_text()
    assert _assign(pc, "PC_OURS_CALIB") is None and "PROVISIONAL" in pc
    assert _assign(pc, "REL_TH, PC_REL_PROMO") == (pk.PC_OURS_REL_TH, pk.PC_OURS_REL_PROMO)
    assert _assign(pc, "PC_OURS_TAUT_TOP, PC_OURS_DEADLINE, PC_OURS_WORKERS") == (0, pk.PC_OURS_DEADLINE,
                                                                                    pk.PC_OURS_WORKERS)
    code = _code(nb)
    text = "\n".join(code)
    for t in ("'/kaggle/working/pc_runner.py'", pk.PC_WRITE_OLD, "V3CODE", "V3MOD", "rel > 250.0", "PC-OFF"):
        assert t not in text, t
    assert [i for i, s in enumerate(code) if {"REL_TH", "PC_REL_PROMO"} & _top_assigned(s)] == [code.index(pc)]
    assert pk.PC_OURS_TH_NEW in _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    # ячейка слияния: E006 (как в чистой сборке без канала), кроме порога продвижения и записи в run_manifest
    merge = _cell(nb, "def promote(base, base_keys")
    nb0, _ = _build(CLEAN_MIN)
    assert merge.replace(pk.PC_OURS_PROMO_NEW, pk.PC_REL_OLD).replace(pk.PC_OURS_MANIFEST_ADD, "") == \
        _cell(nb0, "def promote(base, base_keys")
    assert "slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE" in merge
    assert pk.PC_OFF_SMOKE_OLD in _cell(nb, "def _e004_postflight(scope):")   # коммит: списки PC у всех 12 молекул
    assert _index(nb, "# OURS (kratosyan)") < _index(nb, PCM) < _index(nb, "BASE_SRC, BASE_ALPHA")
    # тексты: канал описан как наш, пороги — как предварительные, атрибуция хранилища и алгоритма
    first = "".join(nb["cells"][0]["source"])
    for t in ("our PubChem-only channel instead of the FPNet A+B runner", "PROVISIONAL", "casmi26-pubchem-tier/",
              "PubChem-only channel (this build)", "Apache-2.0; the probe core is by ahmedberatozer, MIT"):
        assert t in first, t
    assert "PROVISIONAL" in _cell(nb, "## 4. PubChem-only channel on our FPNet")
    assert "PROVISIONAL" in _cell(nb, "'''## 8. Gated PubChem merge\n\nE006's gate")
    assert "passed to our PubChem-channel runner" in _cell(nb, pk.SETUP_DOC_MARK)
    assert "nor the FPNet A+B of the PubChem channel" in _cell(nb, pk.CREDITS_MARK)
    for t in ("PubChem channel disabled", "a no-op in this clean build", "the PubChem channel that uses them is off",
              "S1 code snapshot + FPNet A+B"):
        assert t not in "".join("".join(c["source"]) for c in nb["cells"]), t


@needs_src
@pytest.mark.parametrize("flags,slug,out", [(MIN1, "casmi26-clean-min1", "clean_min1_kernel"),
                                            (MIN1 + PSEUDO, "casmi26-clean-min1-pseudo", "clean_min1_pseudo")])
def test_min1_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_min1_* совпадают со свежей сборкой побайтно (в ноутбуке — текущие исходники
    канала: после правки pubchem_channel.py или раннера артефакты надо пересобрать)."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    new = tmp_path / "kaggle" / "m"
    assert (new / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()
    assert (new / f"{slug}.ipynb").read_bytes() == (ref / f"{slug}.ipynb").read_bytes()


@needs_src
def test_pc_ours_pseudo_dump():
    nb, meta = _build(MIN1 + PSEUDO)
    dump = _cell(nb, "PSEUDO-DUMP (kratosyan)")
    assert pk.PSEUDO_DUMP_PC_NEW in dump and "ours_extra=globals().get('OURS_EXTRA', {})" in dump
    assert meta["dataset_sources"][-1] == "kratosyan/casmi-pseudo"
    nb0, _ = _build(CLEAN_MIN + PSEUDO)
    assert "PC_OURS" not in _cell(nb0, "PSEUDO-DUMP (kratosyan)")


def _calib(path, gate=None, models=None, sha=None, **cfg):
    """pc_calib.json как у casmi.pubchem_channel calibrate: узлы rel, сдвиг S, гейт и настройки прогона (fit_cfg)."""
    from dataclasses import asdict

    from casmi import pubchem_channel as pcc
    sig = pcc.run_signature(dict(cfg=asdict(pcc.ChannelCfg(**cfg)), instr=None, name="fpnet", models=models or [0, 1],
                                 model_sha256=sha or {"fpnet_f0.pt": "0" * 64}, paths=dict(delta=False)))
    path.parent.mkdir(parents=True, exist_ok=True)
    pcc.Calibration(rel_x=[0.0, 4.0, 15.0], rel_y=[0.0, 150.0, 600.0], fz_scale=40.0, s_shift=0.5,
                    info=dict(gate={**pcc.GATE, **(gate or {})}, n=40, fit_cfg=sig)).save(path)
    return path


@needs_src
def test_pc_ours_thresholds_and_calibration(tmp_path):
    """Пороги: флаги --pc-rel-th / --pc-rel; --pc-calib встраивает калибровку, пороги — гейт, под который она подобрана,
    раннеру — --strict-calib; калибровка с другими настройками раннера или без fit_cfg — ошибка сборки."""
    pc = _cell(_build(MIN1 + ["--pc-rel-th", "80", "--pc-rel", "20"])[0], PCM)
    assert _assign(pc, "REL_TH, PC_REL_PROMO") == (80.0, 20.0) and "thresholds set by flag" in pc
    with pytest.raises(ValueError, match="ниже REL_TH"):
        _build(MIN1 + ["--pc-rel-th", "10", "--pc-rel", "20"])
    p = _calib(tmp_path / "a" / "pc_calib.json")
    nb, _ = _build(MIN1 + ["--pc-calib", str(p)])
    pc = _cell(nb, PCM)
    assert _assign(pc, "PC_OURS_CALIB") == p.read_text() and "'--strict-calib'" in pc
    assert _assign(pc, "REL_TH, PC_REL_PROMO") == (600.0, 150.0)
    assert "calibrated on the pseudo-test" in "".join(nb["cells"][0]["source"])
    assert "PROVISIONAL" not in "".join("".join(c["source"]) for c in nb["cells"])
    p250 = _calib(tmp_path / "b" / "pc_calib.json", gate=dict(rel_promo=250.0))
    assert _assign(_cell(_build(MIN1 + ["--pc-calib", str(p250)])[0], PCM),
                   "REL_TH, PC_REL_PROMO") == (600.0, 250.0)
    pt = _calib(tmp_path / "c" / "pc_calib.json", taut_top=200)
    with pytest.raises(ValueError, match="cfg.taut_top"):
        _build(MIN1 + ["--pc-calib", str(pt)])
    pc = _cell(_build(MIN1 + ["--pc-calib", str(pt), "--pc-taut-top", "200"])[0], PCM)
    assert _assign(pc, "PC_OURS_TAUT_TOP, PC_OURS_DEADLINE, PC_OURS_WORKERS")[0] == 200
    raw = json.loads(p.read_text())
    raw["info"].pop("fit_cfg")
    (tmp_path / "nofit.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="fit_cfg"):
        _build(MIN1 + ["--pc-calib", str(tmp_path / "nofit.json")])


@needs_src
def test_pc_ours_without_clean():
    """--pc-ours без --clean (c10 + наш канал — сравнение каналов при прочих равных): Engine 1 и его датасеты на месте,
    v3 и tier отключены, пути v3 из ячейки настройки убраны; порог продвижения — из --pc-rel."""
    nb, meta = _build(C10 + ["--pc-ours"])
    ds = meta["dataset_sources"]
    assert not set(ds) & set(pk.PC_OURS_DROP)
    assert "ahmedberatozer/casmi26-v4b-models" in ds and "ahmedberatozer/casmi26-fpnet-full1" in ds
    setup = _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    assert "V3CODE" not in setup and "V3MOD" not in setup and "V4MOD = " in setup and pk.PC_OURS_V3_NEW in setup
    pc = _cell(nb, PCM)
    assert _assign(pc, "REL_TH, PC_REL_PROMO") == (pk.PC_OURS_REL_TH, 150.0)
    assert "rel > 150.0" not in "\n".join(_code(nb)) and "import v1engine" in "\n".join(_code(nb))
    nb1, meta1 = _build(["--no-e1", "--pc-ours"])
    assert "nor the FPNet A+B of the PubChem channel" in _cell(nb1, pk.CREDITS_MARK)
    assert meta1["dataset_sources"].count("kratosyan/casmi-code") == 1


@needs_src
def test_pc_ours_cell_runs_on_toy_inputs(tmp_path, monkeypatch):
    """Ячейка канала целиком (наш раннер в своём процессе) на игрушечных входах в раскладке /kaggle/input
    (prepare_kaggle_pcchan.make_toy_inputs; в casmi-code нет pubchem_channel.py — работает встроенный): коммит — 12
    непустых списков формата pc_runner; калибровка применяется; калибровка чужих моделей (--strict-calib) и хранилище не
    из зеркала роняют коммит, а на скрытом прогоне канал отключается (PC = {})."""
    pytest.importorskip("rdkit")
    pytest.importorskip("torch")
    import glob
    import subprocess
    import time

    from prepare_kaggle_pcchan import make_toy_inputs

    from casmi import pubchem_channel as pcc
    toy = make_toy_inputs(tmp_path / "input")
    monkeypatch.setenv("CASMI_POP_DIR", toy["pop_dir"])
    comp = tmp_path / "comp"
    comp.mkdir()
    te = pd.read_parquet(toy["test"])
    keep = sorted(te.molecule_id.astype(str).unique())[:12]
    te[te.molecule_id.astype(str).isin(keep)].to_parquet(comp / "test.parquet")

    def run(nb, name, is_rerun=False, pc_dir=None):
        work = tmp_path / name
        work.mkdir()
        src = _cell(nb, PCM).replace("/kaggle/input", toy["root"]).replace("/kaggle/working",
                                                                                                str(work))
        g = {"os": os, "sys": sys, "glob": glob, "subprocess": subprocess, "time": time, "json": json, "pd": pd,
             "T0": time.time(), "COMP": str(comp), "POOL_DIR": os.path.dirname(toy["pool_meta"]),
             "PC_DIR": pc_dir or toy["pc_dir"], "POP_LAM": 0.25, "POP_UNION": 200, "IS_RERUN": is_rerun}
        exec(compile(src, "pc_ours", "exec"), g)
        return g, work

    g, work = run(_build(MIN1)[0], "raw")
    PC = g["PC"]
    assert sorted(PC) == keep and all(PC[m]["pc"] for m in keep)
    assert all(list(v) == list(pcc.OUT_FIELDS) and len(v["pc"]) == len(v["pc_keys"]) <= 25 for v in PC.values())
    assert g["PC_OURS_INFO"]["n_nonempty"] == 12 and g["PC_OURS_INFO"]["calibrated"] is False
    assert (work / "pc_lists.diag.json").is_file() and "pc_channel done 12" in (work / "pc_channel.log").read_text()
    # калибровка, подобранная на тех же моделях: S сдвинут на s_shift
    sha = pcc.model_hashes(toy["models"], "fpnet", [0, 1])
    cal = _calib(tmp_path / "calibs" / "ok.json", models=[0, 1], sha=sha, k=25)
    g, work = run(_build(MIN1 + ["--pc-calib", str(cal)])[0], "cal")
    raw = json.loads((work / "pc_lists.diag.json").read_text())["mols"]
    assert g["PC_OURS_INFO"]["calibrated"] is True and sorted(g["PC"]) == keep
    assert all(g["PC"][m]["S"] == pytest.approx(raw[m]["raw"]["S"] + 0.5) for m in keep)
    # калибровка чужих моделей: раннер с --strict-calib падает — коммит падает, скрытый прогон — без канала
    bad = _build(MIN1 + ["--pc-calib", str(_calib(tmp_path / "calibs" / "bad.json", models=[0, 1], k=25))])[0]
    with pytest.raises(AssertionError, match="раннер"):
        run(bad, "bad_commit")
    g, _ = run(bad, "bad_rerun", is_rerun=True)
    assert g["PC"] == {}
    # хранилище PubChem не из зеркала dmitriigluzdov (сам tier) — до запуска раннера
    with pytest.raises(AssertionError, match="зеркала"):
        run(_build(MIN1)[0], "tier_commit", pc_dir=toy["tier_dir"])
    g, _ = run(_build(MIN1)[0], "tier_rerun", is_rerun=True, pc_dir=toy["tier_dir"])
    assert g["PC"] == {} and g["PC_OURS_INFO"].get("n_lists") is None


# ---- --e2-nofp ------------------------------------------------------------------------------------------------------
@needs_src
def test_e2_nofp_alone():
    nb, meta = _build(["--e2-nofp", "--ours-gap-beta", "1.0"])
    ds = meta["dataset_sources"]
    assert not set(ds) & set(pk.E2NOFP_DROP)
    assert "ahmedberatozer/casmi26-v4b-models" in ds          # без --clean Engine 1 и его датасеты на месте
    assert "import v1engine" in "".join(_code(nb))
    src = _eng_sources(nb)
    run = src["eng_runner.py"]
    assert "fp_models = []" in run and "E.find('rank_train.npz')" not in run and "bl = S['ours']" in run
    assert "blend_scores" not in run
    tree = ast.parse(src["casmi_engine.py"])
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    called = {n.func.id for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "fit_pv_rankers" not in called and "blend_scores" not in called and "fit_rankers" in called
    assert "_dm_paths = []" in _cell(nb, "METRIC_SOURCE_SHA256")
    for s in _code(nb):
        compile(s, "<cell>", "exec")


@needs_src
def test_e2_nofp_sources_static():
    """Исправленные casmi_engine.py и eng_runner.py — статически (скачанный код не выполняется): все имена определены,
    pv-ранкер не вызывается, в E.main уходят fp_models=[] и None вместо rank_train.npz."""
    nb, _ = _build(["--e2-nofp"])
    src = _eng_sources(nb)
    for name in ("casmi_engine.py", "eng_runner.py"):
        assert _name_errors([src[name]], script=True) == [], name
    tree = ast.parse(src["casmi_engine.py"])
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    sub = next(n for n in ast.walk(main) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "make_submissions")
    assert [k.value for k in sub.args[2].keys] == ["ours"]
    assert any(isinstance(n, ast.Assert) and "pv_rank_path is None" in ast.unparse(n) for n in ast.walk(main))
    run = ast.parse(src["eng_runner.py"])
    call = next(n for n in ast.walk(run) if isinstance(n, ast.Call) and ast.unparse(n.func) == "E.main")
    assert isinstance(call.args[4], ast.Constant) and call.args[4].value is None
    assert ast.unparse(call.args[5]) == "fp_models"
    assert any(ast.unparse(n) == "fp_models = []" for n in ast.walk(run) if isinstance(n, ast.Assign))
    assert any(ast.unparse(n) == "bl = S['ours']" for n in ast.walk(run) if isinstance(n, ast.Assign))
    assert "S['pv']" not in ast.unparse(run)


# ---- --no-e1 --------------------------------------------------------------------------------------------------------
@needs_src
def test_no_e1_alone_layout():
    nb, meta = _build(["--no-e1"])
    src_meta = json.load(open(SRC.parent / "kernel-metadata.json"))
    assert meta["dataset_sources"][:len([d for d in src_meta["dataset_sources"] if d])] == \
        [d for d in src_meta["dataset_sources"] if d]
    assert "kratosyan/casmi-code" in meta["dataset_sources"]          # OURS нужен для BASE и без --ours-*-beta
    text = "\n".join(_code(nb))
    for t in ("import v1engine", "V.run(", "rank_score(", "POOL_POP", "del V, E, bank", "families=MAN['families']"):
        assert t not in text, t
    assert "'/kaggle/working/pc_runner.py'" in text                    # PubChem-канал без --clean не трогается
    assert "BASE_SRC, BASE_ALPHA, BASE_KRR = 'ours', 0.6, 3.0" in text   # по умолчанию — как E006 (ENG вливается раз)
    i_eng, i_ours = _index(nb, "ENG_FILES = {"), _index(nb, "# OURS (kratosyan)")
    i_shim, i_base, i_ice = _index(nb, "chem = SimpleNamespace("), _index(nb, "BASE_SRC, BASE_ALPHA"), \
        _index(nb, "ICE_SCORES, ice_stats = {}")
    assert i_eng < i_ours < i_shim < i_base < i_ice
    first_chem = min(i for i, c in enumerate(nb["cells"]) if "chem." in "".join(c["source"])
                     and c["cell_type"] == "code" and "OURS_SRC" not in "".join(c["source"])
                     and "PC = {}\ntry:" not in "".join(c["source"]))
    assert first_chem >= i_shim
    assert "_extra.json" in _cell(nb, "# OURS (kratosyan)")
    ice = _cell(nb, "ICE_SCORES, ice_stats = {}")
    assert pk.NO_E1_DEL_NEW in ice and pk.NO_E1_DEL_OLD not in ice
    # вход ICE как в E006: молекулы без списка Engine 2 пропускаются (их скоры ICE/GL нигде не используются)
    assert "            if not e or not e.get('smiles'):\n                continue\n" in ice
    nb2, _ = _build(["--no-e1", "--base-src", "rrf"])
    assert "BASE_SRC, BASE_ALPHA, BASE_KRR = 'rrf', 0.6, 3.0" in "\n".join(_code(nb2))
    # с одним --no-e1 OURS — только основа BASE: заметки о третьем голосе слияния (веса None) нет
    first = "".join(nb["cells"][0]["source"])
    assert "fusion vote" not in first and "base lists = 'ours'" in first


def _run_no_e1_cells(nb, tmp_path, ours, eng, extra, is_rerun=True):
    """Ячейки «общие импорты + chem» и BASE на синтетическом тесте (RDKit, без Kaggle)."""
    pytest.importorskip("rdkit")
    pytest.importorskip("torch")
    te = pd.DataFrame({"molecule_id": ["m1", "m1", "m2"], "precursor_mz": [47.04914, 69.03109, 91.0],
                       "adduct": ["[M+H]+", "[M+Na]+", "[M+CH2O2-H]-"]})
    te.to_parquet(tmp_path / "test.parquet")
    (tmp_path / "extra.json").write_text(json.dumps(extra))
    g = {"os": os, "json": json, "time": __import__("time"), "T0": 0.0, "COMP": str(tmp_path), "IS_RERUN": is_rerun,
         "TOPN": 60, "OURS": ours, "ENG": eng}
    exec(compile(_cell(nb, "chem = SimpleNamespace("), "shim", "exec"), g)
    base = _cell(nb, "BASE_SRC, BASE_ALPHA").replace("/kaggle/working/ours_lists_extra.json", str(tmp_path / "extra.json"))
    exec(compile(base, "base", "exec"), g)
    return g


@needs_src
def test_no_e1_base_rrf(tmp_path):
    nb, _ = _build(CLEAN_MIN)
    # A, B — ацетон и его енол (один ключ метрики), C — этанол, D — пропанол
    A, A2, C, D = "CC(C)=O", "C=C(C)O", "CCO", "CCCO"
    ours = {"m1": [A, A2, C], "m2": [C]}
    g0 = _run_no_e1_cells(nb, tmp_path, ours, {}, {})
    key = g0["chem"].score_key
    assert key(A) == key(A2) and key(A) != key(C)
    eng = {"m1": {"smiles": [C, D], "keys": [key(C), key(D)]}, "m2": {"smiles": [], "keys": []}}
    g = _run_no_e1_cells(nb, tmp_path, ours, eng, {"m1": {"lib_max": 0.93}, "m2": {"lib_max": 0.1}})
    smis, keys, lib_max, scs, forms = g["BASE"]["m1"]
    # A: 1/(3+1); C: 1/(3+2) + 0.6/(3+1); D: 0.6/(3+2); енол A2 голоса не добавляет
    assert smis == [C, A, D] and keys == [key(C), key(A), key(D)]
    assert scs == pytest.approx([1 / 5 + 0.6 / 4, 1 / 4, 0.6 / 5])
    assert forms == ["C2H6O", "C3H6O", "C3H8O"] and lib_max == 0.93
    assert g["BASE"]["m2"][0] == [C] and g["n_err"] == 0 and set(g["BASE"]) == {"m1", "m2"}
    assert g["BASE_TAIL_CANDIDATES"] == {"m1": [C, A, D], "m2": [C]}
    # нейтральная масса: этанол 46.04186 из [M+H]+ и [M+Na]+
    nm = g["te"].nm.to_numpy()
    assert nm[0] == pytest.approx(46.041865, abs=2e-5) and nm[1] == pytest.approx(46.041865, abs=2e-5)
    assert nm[2] == pytest.approx(91.0 - (12.0 + 2 * 1.00782503207 + 2 * 15.99491461956 - 1.00782503207)
                                  - 0.000548579909, abs=1e-6)


@needs_src
def test_no_e1_base_ours_and_smoke_guard(tmp_path):
    nb, _ = _build(CLEAN_MIN[:-1] + ["ours"])
    ours = {"m1": ["CC(C)=O", "CCO"], "m2": ["CCCO"]}
    eng = {"m1": {"smiles": ["CCCC"], "keys": ["X"]}}
    g = _run_no_e1_cells(nb, tmp_path, ours, eng, {"m1": {"lib_max": 0.5}, "m2": {}})
    assert g["BASE"]["m1"][0] == ["CC(C)=O", "CCO"] and g["BASE"]["m2"][2] == 0.0
    with pytest.raises(AssertionError, match="OURS"):     # коммит: молекула без нашего списка роняет сборку BASE
        _run_no_e1_cells(nb, tmp_path, {"m1": ["CCO"]}, eng, {"m1": {}}, is_rerun=False)


# ---- выгрузка lib_max в раннере OURS ----------------------------------------------------------------------------------
def test_ours_runner_extra():
    nbp = config.PROJECT_ROOT / "notebooks" / "casmi26_submission.ipynb"
    base = ours_runner_source(nbp, k=40, model="A4P")
    assert base == ours_runner_source(nbp, k=40, model="A4P", extra=False) and "_ours_extra" not in base
    src = ours_runner_source(nbp, k=40, model="A4P", extra=True)
    compile(src, "ours", "exec")
    assert "_extra.json" in src and "_ours_extra = {str(m)" in src
    f = pd.DataFrame({"molecule_id": ["a", "a", "b", "c"], "cos_max": [0.2, 0.7, np.nan, 0.4],
                      "ent_max": [0.1, 0.3, np.nan, np.nan]})
    g = {"f": f}
    exec(EXTRA_CODE, g)
    assert g["_ours_extra"] == {"a": {"lib_max": 0.7, "lib_ent": 0.3}, "b": {"lib_max": 0.0, "lib_ent": 0.0},
                                "c": {"lib_max": 0.4, "lib_ent": 0.0}}


# ---- статически: ни одна ячейка не обращается к неопределённому имени ----------------------------------------------
@needs_src
@pytest.mark.parametrize("flags", [
    C10, CLEAN_MIN, CLEAN_MIN[:-1] + ["ours"], CLEAN_MIN + ["--pseudo", "kratosyan/casmi-pseudo", "--e2rank2"],
    MIN0, MIN0 + ["--pseudo", "kratosyan/casmi-pseudo"], ["--no-e1"], ["--e2-nofp", "--ours-gap-beta", "1.0"],
    MIN1, MIN1 + PSEUDO, MIN1 + PSEUDO + ["--e2rank2"], C10 + ["--pc-ours"], ["--no-e1", "--pc-ours"],
    MIN0 + ["--e2rank2"] + ["--gl-covered-only", "final", "--fill-empty-ours"],
    MIN0 + PSEUDO + ["--e2rank2", "--gl-covered-only", "final", "--fill-empty-ours"],
    ["--pairtail", "--ours-gap-beta", "1.0", "--gl-covered-only", "final", "--fill-empty-ours"],
    ["--gl-covered-only", "final"], ["--no-e1", "--fill-empty-ours"], MIN1 + ["--gl-covered-only", "final"],
])
def test_no_name_errors(flags):
    nb, _ = _build(flags)
    assert _name_errors(_code(nb)) == []


@needs_src
def test_name_check_catches_engine1_leftovers():
    """Без правки яч. 22 (del V, E, bank) или без локального chem проверка имён падает — она видит такие поломки."""
    nb, _ = _build(CLEAN_MIN)
    code = [s.replace(pk.NO_E1_DEL_NEW, pk.NO_E1_DEL_OLD) for s in _code(nb)]
    assert any(set(m) == {"E", "V", "bank"} for _, m in _name_errors(code))
    code = [s for s in _code(nb) if "chem = SimpleNamespace(" not in s]
    assert any("chem" in m for _, m in _name_errors(code))


# ---- шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8): --gl-covered-only, --fill-empty-ours ------------
# Эталон перестановки E006 — дословно функции gl_fuse.py (casmi26-glacier) и fuse.py (casmi26-iceberg) из пакетов
# ahmedberatozer (исходники сохранены в дампе псевдотеста, PSEUDO_DUMP['sources']); только для сравнения в тестах.
GL_FUSE_REF = r'''def _z(vals):
    """= fuse._z: pandas groupby-transform z: (x - mean) / std(ddof=1) over non-missing; missing / std 0 / n < 2 -> 0."""
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def _getter(smis, keys, sc):
    if isinstance(sc, dict):
        def of(i):
            v = sc.get(smis[i])
            if v is None and keys is not None:
                v = sc.get(keys[i])
            return v
    else:
        def of(i):
            return sc[i] if sc is not None and i < len(sc) else None
    return of


def _clean(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def rerank_multi(smis, keys, scores, formulas, score_dicts, lams, top_n=60, min_covered=2, tie_eps=1e-9):
    """New order (list of indices into smis) after re-scoring same-formula groups inside the top_n with several
    re-scorers. smis / keys / scores / formulas: aligned lists in the CURRENT ranked order (index 0 = best); scores =
    ranker score (higher = better). score_dicts: list of {smiles: score | None} (a key from `keys` is also accepted)
    or lists aligned with smis (None / {} = re-scorer absent); lams: one weight per re-scorer. For each formula group
    among the first top_n positions with >= 2 members of which >= min_covered are covered by at least ONE re-scorer,
    the members are re-sorted by z(score) + sum_k lam_k * z(score_k) (all z within the group; uncovered -> z 0;
    stable on ties) and put back into the SAME positions. Everything else stays put.
    Ties: when >= 2 re-scorers contribute to a group, fused values are compared on a tie_eps grid, so exact-arithmetic
    ties that float rounding would break at random (e.g. a 2-member group where ice and gl both oppose the ranker:
    +-0.7071 * (1 - 0.5 - 0.5) = 0 for both) keep the current order ("stable on ties"); tie_eps=0 disables this.
    One contributing re-scorer -> identical arithmetic to fuse.rerank, so with a single score dict the result is
    exactly fuse.rerank(smis, keys, scores, formulas, score_dicts[0], lams[0], top_n, min_covered)."""
    n = len(smis)
    order = list(range(n))
    if len(score_dicts) != len(lams):
        raise ValueError('one lam per score dict')
    use = [(_getter(smis, keys, sc), float(l)) for sc, l in zip(score_dicts, lams) if sc]
    if n == 0 or not use:
        return order
    m = min(int(top_n), n)
    groups = {}
    for i in range(m):
        groups.setdefault(formulas[i], []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        cols = []
        for of, lam in use:
            v = [_clean(of(i)) for i in idx]
            cols.append((v, lam, sum(x is not None for x in v)))
        if not any(c >= max(2, min_covered) for _, _, c in cols):
            continue
        fused = _z([scores[i] for i in idx])
        n_act = 0
        for v, lam, c in cols:
            if c >= 2:                                   # n < 2 -> z 0 (fuse._z); skip the no-op addition
                zi = _z(v)
                fused = [a + lam * b for a, b in zip(fused, zi)]
                n_act += 1
        if n_act >= 2 and tie_eps > 0:
            fused = [round(x / tie_eps) for x in fused]  # monotone: never reverses an order, only merges float noise
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):                  # idx is ascending = the group's slots
            order[slot] = src
    return order
'''
ICE_RERANK_REF = r'''def rerank(smis, keys, scores, formulas, ice_scores, lam=0.5, top_n=60, min_covered=2):
    """New order (list of indices into smis) after ICEBERG re-scoring of same-formula groups inside the top_n.

    smis / keys / scores / formulas: aligned lists in the CURRENT ranked order (index 0 = best); scores = ranker
    score (higher = better). ice_scores: {smiles: score | None} (runner output for this molecule; a key from `keys`
    is also accepted) or a list aligned with smis. For each formula group among the first top_n positions with
    >= min_covered covered members, the group's members are re-sorted by z(score) + lam * z(ice) (both z within the
    group; uncovered -> z 0; stable on ties) and put back into the SAME positions. Everything else stays put."""
    n = len(smis)
    order = list(range(n))
    if n == 0 or not ice_scores:
        return order
    m = min(int(top_n), n)
    if isinstance(ice_scores, dict):
        def ice_of(i):
            v = ice_scores.get(smis[i])
            if v is None and keys is not None:
                v = ice_scores.get(keys[i])
            return v
    else:
        def ice_of(i):
            return ice_scores[i] if i < len(ice_scores) else None
    groups = {}
    for i in range(m):
        groups.setdefault(formulas[i], []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        ice = [ice_of(i) for i in idx]
        ice = [float(v) if v is not None and math.isfinite(float(v)) else None for v in ice]
        if sum(v is not None for v in ice) < max(2, min_covered):
            continue
        zs = _z([scores[i] for i in idx]); zi = _z(ice)
        fused = [a + lam * b for a, b in zip(zs, zi)]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):                      # idx is ascending = the group's slots
            order[slot] = src
    return order
'''


L0 = ["--gl-covered-only", "final", "--fill-empty-ours"]
M1 = MIN0 + ["--e2rank2"]                              # Ч-мин + rank2 (artifacts/kaggle/clean_m1_kernel)
C4 = ["--pairtail", "--ours-gap-beta", "1.0"]
L0_TAGS = ["GL-COVERED", "_rerank_covered", "FILL-EMPTY-OURS", "FILL_EMPTY_OURS", "fill_ours", "GL_COVERED_ONLY",
           "isomer-combiner step 0"]


def _ref_fuse():
    g = {"math": math}
    exec(compile(GL_FUSE_REF + "\n\n" + ICE_RERANK_REF, "e006_rerank_ref", "exec"), g)
    return g


def _covered_cell():
    g = {}
    exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
    return g


@pytest.mark.skipif(not os.environ.get("CASMI_PSEUDO_DUMP"), reason="нет дампа псевдотеста ($CASMI_PSEUDO_DUMP)")
def test_rerank_reference_is_verbatim():
    """Эталон в тесте — дословно функции модулей, которые работают на Kaggle (исходники из дампа прогона --pseudo)."""
    src = json.load(open(os.environ["CASMI_PSEUDO_DUMP"]))["sources"]
    assert GL_FUSE_REF in src["gl_fuse"] and ICE_RERANK_REF in src["ice_fuse"]


def test_rerank_covered_full_coverage_is_rerank_multi():
    """При полном покрытии _rerank_covered ≡ gl_fuse.rerank_multi(..., [{}, sim], [ICE_LAM, lam]) ≡ ice_fuse.rerank
    (совпадения скоров, NaN в слитом скоре, поиск скора по SMILES и по ключу, список вместо словаря, top_n)."""
    ref, cov = _ref_fuse(), _covered_cell()["_rerank_covered"]
    rng = np.random.default_rng(20261016)
    moved = 0
    for t in range(600):
        n = int(rng.integers(0, 30))
        smis, keys = [f"s{i}" for i in range(n)], [f"k{i}" for i in range(n)]
        forms = [f"F{x}" for x in rng.integers(0, 4, n)]
        scores = [float(x) for x in np.round(rng.normal(size=n), int(rng.integers(0, 3)))]
        if n and t % 7 == 0:
            scores[int(rng.integers(0, n))] = float("nan")
        vals = [float(x) for x in np.round(rng.normal(size=n), int(rng.integers(0, 3)))]
        sim = vals if t % 5 == 0 else {(smis[i] if i % 2 else keys[i]): vals[i] for i in range(n)}
        lam = float(rng.choice([0.5, 1.0, 2.0]))
        top = n if t % 3 else int(rng.integers(0, n + 1))
        want = ref["rerank_multi"](smis, keys, scores, forms, [{}, sim], [1.0, lam], top_n=top)
        assert ref["rerank"](smis, keys, scores, forms, sim, lam=lam, top_n=top) == want
        assert cov(smis, keys, scores, forms, sim, lam, top_n=top) == want, t
        if top == n:
            assert cov(smis, keys, scores, forms, sim, lam) == want
        moved += want != list(range(n))
    assert moved > 200


def test_rerank_covered_partial_coverage():
    """Неполное покрытие: двигаются только покрытые члены группы (≥ 2 покрытых), между своими слотами, по
    z(слитый скор по всей группе) + lam · z(скор симулятора по покрытым); непокрытые стоят на месте."""
    ref, g = _ref_fuse(), _covered_cell()
    cov = g["_rerank_covered"]
    forms = ["F"] * 3
    sim = {"A": 0.0, "B": None, "C": 1.0}
    # B без скора: в E006 у него z = 0 при z(A) = z(C) − 1.41 — B выходит на первое место; covered-only его не трогает
    assert ref["rerank_multi"](["A", "B", "C"], None, [3.0, 2.9, 1.0], forms, [{}, sim], [1.0, 1.0]) == [1, 0, 2]
    assert cov(["A", "B", "C"], None, [3.0, 2.9, 1.0], forms, sim, 1.0) == [0, 1, 2]
    # покрытые A и C меняются слотами 0 и 2, B стоит на слоте 1
    assert cov(["A", "B", "C"], None, [3.0, 2.9, 2.8], forms, sim, 3.0) == [2, 1, 0]
    assert g["GL_COVERED_STATS"]["final"] == dict(calls=2, groups=2, partial_groups=2, uncovered_kept=2)
    rng = np.random.default_rng(7)
    for t in range(400):
        n = int(rng.integers(1, 25))
        smis = [f"s{i}" for i in range(n)]
        forms = [f"F{x}" for x in rng.integers(0, 3, n)]
        scores = [float(x) for x in np.round(rng.normal(size=n), 1)]
        mask = rng.random(n) < 0.6
        sim = {smis[i]: (float(np.round(rng.normal(), 1)) if mask[i] else [None, float("nan"), "x"][i % 3])
               for i in range(n)}
        lam = float(rng.choice([0.5, 1.0, 2.0]))
        o = cov(smis, None, scores, forms, sim, lam)
        assert sorted(o) == list(range(n))
        for f in set(forms):
            idx = [i for i in range(n) if forms[i] == f]
            c = [i for i in idx if mask[i]]
            if len(idx) < 2 or len(c) < 2:
                assert all(o[i] == i for i in idx)
                continue
            assert all(o[i] == i for i in idx if not mask[i])      # непокрытые — на месте
            assert sorted(o[i] for i in c) == c                    # покрытые — только на слотах покрытых
            zf = ref["_z"]([scores[i] for i in idx])
            zs = ref["_z"]([sim[smis[i]] if mask[i] else None for i in idx])
            fused = {i: zf[k] + lam * zs[k] for k, i in enumerate(idx)}
            assert [o[i] for i in c] == sorted(c, key=lambda i: (-fused[i], i))
        if mask.all():
            assert o == ref["rerank_multi"](smis, None, scores, forms, [{}, sim], [1.0, lam], top_n=n)


@needs_src
@pytest.mark.parametrize("flags", [M1, C4, MIN1, M1 + PSEUDO])
def test_l0_patch_applied_once(flags):
    """С флагами шага 0 каждое место правится ровно один раз: функция — одна ячейка перед оверлеем, в оверлее и в
    rerank_row не остаётся вызовов rerank_multi / ice_fuse.rerank финального слияния; предохранитель — последняя ячейка
    (после rank2); чистая сборка остаётся чистой, датасеты те же."""
    nb, meta = _build(flags + L0)
    nb0, meta0 = _build(flags)
    assert meta["dataset_sources"] == meta0["dataset_sources"] and meta["kernel_sources"] == meta0["kernel_sources"]
    code = _code(nb)
    text = "\n".join(code)
    assert text.count("def _rerank_covered(") == 1 and text.count("GL_COVERED_ONLY = 'final'") == 1
    i_gl, i_ov = _index(nb, "def _rerank_covered("), _index(nb, "EXPERIMENT = 'metric_identity_fusion'")
    assert i_ov == i_gl + 1
    ov = _cell(nb, "EXPERIMENT = 'metric_identity_fusion'")
    assert ov.count(pk.GLC_OVERLAY_NEW) == 1 and "rerank_multi(" not in ov
    fac = _cell(nb, "def _factorial_entry(scope):")
    assert fac.count('scope["_rerank_covered"](') == 2 and fac.count(pk.GLC_GL_NEW) == fac.count(pk.GLC_ICE_NEW) == 1
    assert 'scope["gl_fuse"].rerank_multi(' not in fac and 'scope["ice_fuse"].rerank(' not in fac
    assert fac.count(pk.GLC_STATS_PRINT) == 1 and fac.startswith(pk.FILL_CONST)
    assert fac.count(pk.FILL_NOENG_NEW) == fac.count(pk.FILL_REPORT) == 1
    assert text.count("FILL_EMPTY_OURS = True") == 1
    assert "".join(nb["cells"][-1]["source"]) == pk.FILL_GUARD_CELL
    if "--e2rank2" in flags:
        assert _index(nb, "E2RANK2 (kratosyan fork)") == len(nb["cells"]) - 2
    if "--pseudo" in flags:
        assert pk.PSEUDO_DUMP_L0_NEW in _cell(nb, "PSEUDO-DUMP (kratosyan)")
        assert _index(nb, "PSEUDO-DUMP (kratosyan)") < len(nb["cells"]) - 1
    if "--clean" in flags:
        pk.check_clean(nb, meta, "kratosyan", "--pc-ours" in flags)
    first = "".join(nb["cells"][0]["source"])
    assert "isomer-combiner step 0 (covered-only)" in first and "isomer-combiner step 0 (fill-empty-ours)" in first
    with pytest.raises(NotImplementedError, match="all"):
        _build(flags + ["--gl-covered-only", "all"])


def _strip_l0(nb):
    """Сборка с флагами шага 0 минус его ячейки и обратные замены (без первой ячейки — заметок); источник — строкой."""
    nb = copy.deepcopy(nb)
    back = [(pk.GLC_OVERLAY_NEW, pk.GLC_OVERLAY_OLD), (pk.GLC_GL_NEW, pk.GLC_GL_OLD), (pk.GLC_ICE_NEW, pk.GLC_ICE_OLD),
            (pk.GLC_STATS_PRINT, ""), (pk.FILL_CONST, ""), (pk.FILL_NOENG_NEW, pk.FILL_NOENG_OLD), (pk.FILL_REPORT, ""),
            (pk.PSEUDO_DUMP_L0_NEW, pk.PSEUDO_DUMP_L0_OLD)]
    cells = []
    for c in nb["cells"][1:]:
        s = "".join(c["source"])
        if s in (pk.GL_COVERED_CELL, pk.FILL_GUARD_CELL):
            continue
        for new, old in back:
            s = s.replace(new, old)
        cells.append(dict(c, source=s))
    return cells


def _joined(nb):
    return [dict(c, source="".join(c["source"])) for c in nb["cells"][1:]]


@needs_src
@pytest.mark.parametrize("flags", [[], C4, C4 + ["--zoli-gap-beta", "1.0"], C10, CLEAN_MIN, M1, MIN1, M1 + PSEUDO])
def test_l0_flags_off_byte_identity(flags):
    """Без флагов шага 0 в сборке нет ни строчки от него (побайтность прежних сборок — test_default_builds_golden,
    test_c10_matches_reference, test_min0_candidate, test_min1_artifacts_match_build); с флагами меняются только
    перечисленные места: после обратных замен — ровно сборка без флагов."""
    nb0, meta0 = _build(flags)
    text0 = "".join("".join(c["source"]) for c in nb0["cells"])
    for tag in L0_TAGS:
        assert tag not in text0, tag
    l0 = L0 if flags else ["--gl-covered-only", "final"]          # без OURS fill недоступен
    nb1, meta1 = _build(flags + l0)
    assert meta1 == meta0
    assert _strip_l0(nb1) == _joined(nb0)


@needs_src
@pytest.mark.parametrize("out,slug,flags", [("clean_m1_kernel", "casmi26-clean-m1", M1),
                                            ("clean_m2_kernel", "casmi26-clean-m2", M1 + L0)])
def test_l0_artifacts_match_build(out, slug, flags, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m1_kernel (Ч-мин + rank2) и clean_m2_kernel (+ шаг 0) совпадают со свежей
    сборкой побайтно (прежние сборки c10 / clean_min0 / clean_min1 стерегут test_c10_matches_reference,
    test_min0_candidate и test_min1_artifacts_match_build)."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    new = tmp_path / "kaggle" / "m"
    assert (new / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()
    assert (new / f"{slug}.ipynb").read_bytes() == (ref / f"{slug}.ipynb").read_bytes()


# игрушечное финальное слияние: формулы, ключи метрики (X2 — другая запись X), списки движков и скоры симуляторов
_TOY_FORMS = {"A": "F1", "B": "F1", "C": "F1", "D": "F2", "E": "F2", "P": "F4", "Q": "F4", "R": "F4", "S": "F5",
              "X": "F6", "X2": "F6", "Y": "F6", "CCO": "C2H6O"}
_TOY_IDENT = {"X2": "X"}


def _toy_scope():
    """Глобальные имена ноутбука, нужные ячейкам финального слияния: m1 — GLACIER покрывает A и C из группы F1
    (A, B, C), m2 — без Engine 2, в выходе только 'CCO', m3 — запасной ICE покрывает P и Q из группы F4 (R, Q, P)."""
    def metric_identity(s):
        return (_TOY_IDENT.get(s, s),) if s in _TOY_FORMS else None

    def safe_extend(original, extra, limit=25):            # = safe_extend финального прохода E006
        out, seen = [], set()
        for smi in list(original) + list(extra):
            smi = str(smi).strip()
            identity = metric_identity(smi)
            if identity is not None and identity not in seen:
                seen.add(identity)
                out.append(smi)
                if len(out) == limit:
                    break
        return out
    ref = _ref_fuse()
    gl = {"m1": {"A": 0.0, "C": 1.0, "B": None}}
    g = {"pd": pd, "json": json, "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(),
         "te": pd.DataFrame({"molecule_id": ["m1", "m2", "m3"]}),
         "ENG": {"m1": {"smiles": ["A", "B", "E"]}, "m2": {"smiles": [], "keys": []}, "m3": {"smiles": ["R"]}},
         "PREFUSION_LISTS": {"m1": ["A", "B", "C", "D"], "m2": ["CCO"], "m3": ["Q", "S", "P", "R"]},
         "ICE_SCORES": {"m1": {"A": 0.5}, "m3": {"P": 0.0, "Q": 1.0}}, "gl_of": lambda m: gl.get(str(m), {}),
         "OURS": {"m1": ["C", "A"], "m2": ["X", "X2", "Y"], "m3": ["P"]},
         "ALPHA": 0.6, "KRR": 3.0, "ICE_LAM": 1.0, "GL_LAM": 1.0, "chem": SimpleNamespace(score_key=lambda s: s),
         "metric_identity": metric_identity, "safe_extend": safe_extend, "_form2": lambda s: _TOY_FORMS.get(s, s),
         "gl_fuse": SimpleNamespace(rerank_multi=ref["rerank_multi"]),
         "ice_fuse": SimpleNamespace(rerank=ref["rerank"])}
    exec(pk.GAP_FUSE3.format(beta=1.0, beta_all=None, beta_nogl=None), g)   # как в ячейке OURS при --ours-gap-beta 1.0
    return g


def _run_final_fusion(cells, g):
    """Выход финального прохода (яч. 27) → [GL-COVERED] → оверлей → e004_verification.json (наблюдатель) → E005–E007."""
    pd.DataFrame({"molecule_id": ["m1", "m2", "m3"], "smiles": ["A;B;C;D;E", "CCO", "R;Q;S;P"]}).to_csv(
        "submission.csv", index=False)
    if "gl" in cells:
        exec(compile(cells["gl"], "gl_covered", "exec"), g)
    exec(compile(cells["overlay"], "overlay", "exec"), g)
    pathlib.Path("e004_verification.json").write_text(json.dumps(dict(
        experiment="E004", hashes={"submission.csv": g["sha256"]("submission.csv")}, processed_ids=["m1", "m2", "m3"])))
    exec(compile(cells["factorial"], "factorial", "exec"), g)
    return ({r.molecule_id: r.smiles for r in pd.read_csv(f, dtype=str).itertuples()}
            for f in ("submission_e004_control.csv", "submission.csv"))


def _final_cells(nb):
    out = {"overlay": _cell(nb, "EXPERIMENT = 'metric_identity_fusion'"),
           "factorial": _cell(nb, "def _factorial_entry(")}
    if any("def _rerank_covered(" in s for s in _code(nb)):
        out["gl"] = _cell(nb, "def _rerank_covered(")
    return out


@needs_src
def test_l0_final_fusion_runs_on_toy_inputs(tmp_path, monkeypatch):
    """Ячейки финального слияния Ч-мин с шагом 0 и без него на игрушечных входах: восстановление контроля E004 в
    rerank_row проходит (оба места перестановки правятся вместе); covered-only оставляет непокрытый B (GLACIER) и R
    (запасной ICE) на слотах, которые E006 у них отнимал; молекула без Engine 2 с выходом 'CCO' получает OURS[:25] без
    дубля ключа — только в варианте; правка одного rerank_row без оверлея роняет восстановление контроля; предохранитель
    после rank2 идемпотентен и не трогает неактивные молекулы."""
    monkeypatch.chdir(tmp_path)
    nb0, nb1 = _build(M1)[0], _build(M1 + L0)[0]
    ctrl, sub = _run_final_fusion(_final_cells(nb0), _toy_scope())
    assert ctrl == {"m1": "B;A;C;D;E", "m2": "CCO", "m3": "R;Q;S;P"}
    assert sub == {"m1": "B;A;C;D;E", "m2": "CCO", "m3": "Q;R;S;P"}
    g = _toy_scope()
    ctrl, sub = _run_final_fusion(_final_cells(nb1), g)
    assert ctrl == {"m1": "A;B;C;D;E", "m2": "CCO", "m3": "R;Q;S;P"}
    assert sub == {"m1": "A;B;C;D;E", "m2": "X;Y", "m3": "R;Q;S;P"}
    rep = g["FACTORIAL_REPORT"]
    assert rep["fill_ours_rows"] == 1 and rep["ours_gap_rows"] == 0 and rep["changed_rows"] == 1
    st = g["GL_COVERED_STATS"]
    assert st["overlay"] == st["control"] == dict(calls=1, groups=1, partial_groups=1, uncovered_kept=1)
    assert st["final"]["calls"] == 1 and st["ice_final"] == dict(calls=1, groups=1, partial_groups=1, uncovered_kept=1)
    # только rerank_row с covered-only, оверлей прежний — контроль E004 не восстанавливается
    with pytest.raises(AssertionError, match="E004 control reconstruction mismatch"):
        _run_final_fusion(dict(_final_cells(nb1), overlay=_final_cells(nb0)["overlay"]), _toy_scope())
    # предохранитель (последняя ячейка, после rank2): после финального слияния заполнять нечего
    guard = _cell(nb1, "_fe_act = set(")
    pathlib.Path("submission.csv").write_text("molecule_id,smiles\nm1,A;B;C;D;E\nm2,X;Y\nm3,R;Q;S;P\n")
    before = pathlib.Path("submission.csv").read_bytes()
    exec(compile(guard, "guard", "exec"), g)
    assert g["fill_ours_rows"] == 0 and pathlib.Path("submission.csv").read_bytes() == before
    # пустая строка активной молекулы заполняется, неактивная (m9 — не в te) и строка с кандидатами — нет
    g["OURS"]["m9"] = ["Y"]
    pathlib.Path("submission.csv").write_text("molecule_id,smiles\nm1,A;B;C;D;E\nm2,CCO\nm3,CCO;R\nm9,CCO\n")
    exec(compile(guard, "guard", "exec"), g)
    out = dict(pd.read_csv("submission.csv", dtype=str).itertuples(index=False))
    assert g["fill_ours_rows"] == 1 and out == {"m1": "A;B;C;D;E", "m2": "X;Y", "m3": "CCO;R", "m9": "CCO"}


# ---- --pc-e1 (план B WP4), --bio-src, --robust ---------------------------------------------------------------------
M3 = M1 + ["--pc-e1", "casmi-e1fpnet-hs0", "casmi-e1fpnet-s1", "--bio-src", "sergiomalv", "--robust"]   # clean_m3_kernel
E1K = ["kratosyan/casmi-e1fpnet-hs0", "kratosyan/casmi-e1fpnet-s1"]
BIO_P, BIO_S = pk.BIO_DATASETS["prvsiyan"], pk.BIO_DATASETS["sergiomalv"]
WEIGHTS_DS = ("ahmedberatozer/casmi26-v3-models", "ahmedberatozer/casmi26-v4b-models", "ahmedberatozer/casmi26-fpnet-full1")
PC_E1_TARGET = "PC_E1_KERNELS, PC_E1_MODELS, PC_E1_CODE"


def _code_and_literals(nb):
    out = []
    for s in _code(nb):
        out += [s] + [n.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return out


def _e006_cell(marker):
    """Ячейка кода скачанного E006 (до сборки) с marker."""
    hit = ["".join(c["source"]) for c in json.load(open(SRC))["cells"]
           if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, marker
    return hit[0]


def test_allowlist_pc_e1_and_bio():
    """MIT-порт и sergiomalv — в allowlist; веса v3 / v4b / fpnet-full1 — ни при каких флагах; prvsiyan (NC-SA) — только
    без --bio-src (прежние чистые сборки побайтно прежние)."""
    for pc_ours in (False, True):
        for bio in (None, "sergiomalv", "none"):
            allowed = pk.clean_allowed("kratosyan", pc_ours, bio)
            assert not allowed & set(WEIGHTS_DS) and not allowed & set(pk.CLEAN_DROP)
            assert "kratosyan/casmi-e1fpnet-code" in allowed and BIO_S in allowed
            assert (BIO_P in allowed) == (bio is None)
    assert set(pk.PC_E1_DROP) <= set(pk.CLEAN_DROP)
    assert "ahmedberatozer/casmi26-pubchem-tier" in pk.clean_allowed("kratosyan")      # хранилище PubChem — данные
    assert set(pk.PC_E1_TOKENS) <= set(pk.CLEAN_FORBIDDEN)
    assert {"casmi26-v3-models/", "casmi26-v4b-models/"} <= set(pk.CLEAN_FORBIDDEN)


@needs_src
def test_m3_clean_pc_e1():
    """m3 = m1 + PubChem-канал E006 на наших S0 / S1 + ChEBI sergiomalv + robust: датасеты (замена ChEBI на месте, порт
    кода, v3 / v4b / fpnet-full1 нет), ядра (A4R + оба кернела e1fpnet), ячейка канала — E006 дословно (кроме строки-
    описания), V3MOD / V3CODE задаёт только ячейка PC-E1, пороги и smoke-проверка PC — E006, тексты."""
    nb, meta = _build(M3)
    nb1, meta1 = _build(M1)
    ds = meta["dataset_sources"]
    assert ds == [BIO_S if d == BIO_P else d for d in meta1["dataset_sources"]] + ["kratosyan/casmi-e1fpnet-code"]
    assert set(ds) <= pk.clean_allowed("kratosyan", bio_src="sergiomalv")
    assert not set(ds) & (set(WEIGHTS_DS) | {BIO_P}) and "ahmedberatozer/casmi26-pubchem-tier" in ds
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + E1K and meta["model_sources"] == []
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv")
    with pytest.raises(ValueError, match="pc_runner|V3MOD"):          # без pc_e1 раннер E006 — недопустимый (v3)
        pk.check_clean(nb, meta, "kratosyan", bio_src="sergiomalv")
    texts = _code_and_literals(nb)
    for t in ("casmi26-v3-models/", "casmi26-v4b-models/", "find('casmi26-v", "fpnet_full1.pt", "V4MOD", "V4CODE",
              "V3MOD = os.path.dirname(", "V3CODE = os.path.dirname("):
        assert not any(t in s for s in texts), t                     # ни одного пути к весам v3 / v4b
    code = _code(nb)
    pc, e1 = _cell(nb, pk.PC_RUN_OLD), _cell(nb, pk.PC_E1_MARK)
    orig = _e006_cell(pk.PC_RUN_OLD)
    assert pc == orig.replace(pk.PC_E1_DOC_OLD, pk.PC_E1_DOC_NEW) and pc != orig
    assert _index(nb, pk.PC_E1_MARK) + 1 == _index(nb, pk.PC_RUN_OLD)
    assert _assign(e1, PC_E1_TARGET) == (tuple(pk.PC_E1_KERNELS), pk.PC_E1_MODELS, pk.PC_E1_CODE)
    assert [i for i, s in enumerate(code) if {"V3MOD", "V3CODE"} & pk._stored_names(s)] == [code.index(e1)]
    assert "LIB_TAU, REL_TH = 0.9, 600.0\n" in _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    merge = _cell(nb, "def promote(base, base_keys")
    assert pk.PC_REL_OLD in merge and merge.count(pk.PC_E1_MANIFEST_ADD) == 1
    assert merge.replace(pk.PC_E1_MANIFEST_ADD, "") == _cell(nb1, "def promote(base, base_keys")
    assert pk.PC_OFF_SMOKE_OLD in _cell(nb, "def _e004_postflight(scope):")   # коммит: списки PC у всех 12 молекул
    assert _index(nb, "# OURS (kratosyan)") < _index(nb, pk.PC_E1_MARK) < _index(nb, "BASE_SRC, BASE_ALPHA")
    # Engine 2: тот же код, перед ним — проверка датасета sergiomalv; robust: сид первой ячейкой, rank2 в try/except
    assert _eng_sources(nb) == _eng_sources(nb1)
    assert _index(nb, "# BIO-SRC (kratosyan)") + 1 == _index(nb, "ENG_FILES = {")
    assert code[0] == pk.ROBUST_SEED_CELL
    assert _cell(nb, "E2RANK2 (kratosyan fork)") == (pk.E2RANK2_ROBUST_HEAD + textwrap.indent(pk.E2RANK2_CELL, "    ")
                                                    + pk.E2RANK2_ROBUST_TAIL)
    first = "".join(nb["cells"][0]["source"])
    for t in ("E006's PubChem-only channel unchanged", "fpnet_0 = S0/fpnet_S0.pt (casmi-e1fpnet-hs0)",
              "kratosyan/casmi-e1fpnet-code", "promotion rel > 250", "PubChem-only channel (this build): E006's channel",
              "`casmi-e1fpnet-hs0` and `casmi-e1fpnet-s1`", "sergiomalv (ChEBI/LIPID MAPS structures", BIO_S,
              "PYTHONHASHSEED=0", "falls back to E006's submission.csv"):
        assert t in first, t
    assert "COCONUT and ChEBI/LIPID MAPS candidate pools" not in first
    assert "nor the FPNet A+B of the PubChem channel" in _cell(nb, pk.CREDITS_MARK)
    assert "passed to E006's PubChem-channel runner" in _cell(nb, pk.SETUP_DOC_MARK)
    assert "sergiomalv's" in _cell(nb, "## 3. Engine 2")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    for t in ("PC-OFF", "PubChem channel disabled", "a no-op in this clean build", "S1 code snapshot + FPNet A+B",
              "the PubChem channel that uses them is off", "PC_OURS"):
        assert t not in text, t


@needs_src
def test_pc_e1_without_clean_and_kernels():
    """--pc-e1 без --clean (c10 + канал план B — сравнение при прочих равных): Engine 1 на месте, v3 отключён, пути v3 из
    настройки убраны; иначе ноутбук — c10 (кроме ячейки PC-E1, строки-описания и записи в run_manifest); порог rel —
    из --pc-rel; свои кернелы, один кернел дважды, --pseudo."""
    nb, meta = _build(C10 + ["--pc-e1"])
    nb0, meta0 = _build(C10)
    ds = meta["dataset_sources"]
    assert ds == [d for d in meta0["dataset_sources"] if d not in pk.PC_E1_DROP] + ["kratosyan/casmi-e1fpnet-code"]
    assert "ahmedberatozer/casmi26-v4b-models" in ds and meta["kernel_sources"] == E1K
    setup = _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    assert not {"V3CODE", "V3MOD"} & pk._stored_names(setup) and "V4MOD = " in setup and pk.PC_E1_V3_NEW in setup
    assert pk.PC_OURS_V3_PRINT[0] not in setup and "rel_promo=150.0" in _cell(nb, pk.PC_E1_MARK)
    assert "import v1engine" in "\n".join(_code(nb))

    def norm(nb_, pairs):
        out = []
        for c in nb_["cells"][1:]:
            s = "".join(c["source"])
            if not s.startswith(pk.PC_E1_MARK):
                for a, b in pairs:
                    s = s.replace(a, b)
                out.append(dict(c, source=s))
        return out
    assert norm(nb, [(pk.PC_E1_DOC_NEW, pk.PC_E1_DOC_OLD), (pk.PC_E1_MANIFEST_ADD, ""),
                     (pk.PC_E1_V3_NEW, pk.PC_OURS_V3_OLD)]) == norm(nb0, [pk.PC_OURS_V3_PRINT])
    nb2, meta2 = _build(["--no-e1", "--pc-e1", "k0", "k0"])
    assert meta2["kernel_sources"] == ["kratosyan/k0"]
    assert _assign(_cell(nb2, pk.PC_E1_MARK), PC_E1_TARGET)[0] == ("k0", "k0")
    assert "nor the FPNet A+B of the PubChem channel" in _cell(nb2, pk.CREDITS_MARK)
    nb3, meta3 = _build(M3 + PSEUDO)
    assert pk.PSEUDO_DUMP_PC_E1_NEW in _cell(nb3, "PSEUDO-DUMP (kratosyan)")
    assert meta3["dataset_sources"][-2:] == ["kratosyan/casmi-pseudo", "kratosyan/casmi-e1fpnet-code"]


def _pc_e1_inputs(root, port=None):
    """Раскладка /kaggle/input для ячейки PC-E1: MIT-порт (port — каталог с fpnet / chem / spectra.py, на них ссылки;
    без него — заглушки с той же связью fpnet → from . import chem), выходы кернелов hs0 (раскладка notebooks/<user>/
    <slug>, рядом H) и s1 (/kaggle/input/<slug>), каталоги пула и популярности (данные)."""
    inp = root / "input"
    e1 = inp / "datasets" / "kratosyan" / pk.PC_E1_CODE / "casmi" / "e1"
    e1.mkdir(parents=True)
    if port is None:
        (e1 / "chem.py").write_text("def score_key(s):\n    return s\n")
        (e1 / "fpnet.py").write_text("from . import chem\n\n\ndef prep_peaks(*a):\n    return a\n\n\nclass ModelBank:\n"
                                     "    pass\n")
        (e1 / "spectra.py").write_text("def merge_spectra(pairs):\n    return pairs\n")
    else:
        for f in ("chem.py", "fpnet.py", "spectra.py"):
            (e1 / f).symlink_to(pathlib.Path(port) / f)
    (e1 / "LICENSE-MIT-ahmedberatozer.txt").write_text("MIT\n")
    (e1.parent / "fpnet.py").write_text("# casmi.fpnet порта: наши фолды IK14, не ModelBank\n")
    k0, k1 = inp / "notebooks" / "kratosyan" / "casmi-e1fpnet-hs0", inp / "casmi-e1fpnet-s1"
    for d, files in ((k0, {"S0/fpnet_S0.pt": b"s0", "H/holdout_H.pt": b"h", "H/ckpt_H_last.pt": b"hl"}),
                     (k1, {"S1/fpnet_S1.pt": b"s1"})):
        for rel, data in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_bytes(data)
    pool = inp / "datasets" / "ahmedberatozer" / "casmi26-v2-pool"
    pop = inp / "datasets" / "dmitriigluzdov" / "casmi26-pubchem-popularity-prior"
    pool.mkdir(parents=True)
    pop.mkdir(parents=True)
    return dict(inp=inp, e1=e1, k0=k0, k1=k1, pool=pool, pop=pop)


def _run_pc_e1_cell(nb, t, work, monkeypatch, pool=None, pc_dir=None):
    """Ячейка PC-E1 с /kaggle/input → t['inp'], /kaggle/working → work; глобальные имена — как после ячейки настройки."""
    monkeypatch.setenv("CASMI_POP_DIR", str(t["pop"]))
    work.mkdir(exist_ok=True)
    src = _cell(nb, pk.PC_E1_MARK).replace("/kaggle/input", str(t["inp"])).replace("/kaggle/working", str(work))
    g = {"os": os, "sys": sys, "glob": glob, "json": json, "subprocess": subprocess, "time": time, "T0": time.time(),
         "REL_TH": 600.0, "POOL_DIR": str(pool or t["pool"]), "PC_DIR": str(pc_dir or t["pop"]),
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}
    exec(compile(src, "pc_e1", "exec"), g)
    return g


@needs_src
def test_pc_e1_cell_on_fake_dir(tmp_path, monkeypatch):
    """Ячейка PC-E1 на поддельном /kaggle/input: V3MOD — ровно две ссылки на S0 / S1 (H и старый fpnet_2.pt не видны),
    V3CODE/casmi — ссылки на модули порта, раннер (тот же порядок sys.path) берёт casmi из порта, PC_E1_INFO."""
    nb = _build(M3)[0]
    t = _pc_e1_inputs(tmp_path)
    work = tmp_path / "working"
    (work / "pc_e1" / "models").mkdir(parents=True)
    (work / "pc_e1" / "models" / "fpnet_2.pt").write_bytes(b"stale")      # от прошлого запуска — не должен остаться
    g = _run_pc_e1_cell(nb, t, work, monkeypatch)
    v3mod, pkg = pathlib.Path(g["V3MOD"]), pathlib.Path(g["V3CODE"]) / "casmi"
    assert v3mod.parent == pkg.parent.parent == work / "pc_e1"
    assert sorted(p.name for p in v3mod.iterdir()) == ["fpnet_0.pt", "fpnet_1.pt"]
    assert os.readlink(v3mod / "fpnet_0.pt") == str(t["k0"] / "S0" / "fpnet_S0.pt")
    assert os.readlink(v3mod / "fpnet_1.pt") == str(t["k1"] / "S1" / "fpnet_S1.pt")
    assert sorted(p.name for p in pkg.iterdir() if p.name != "__pycache__") == ["__init__.py", "chem.py", "fpnet.py",
                                                                                "spectra.py"]
    assert all(os.readlink(pkg / f) == str(t["e1"] / f) for f in ("chem.py", "fpnet.py", "spectra.py"))
    info = g["PC_E1_INFO"]
    assert info["models"] == {
        "fpnet_0.pt": dict(kernel="casmi-e1fpnet-hs0", file="S0/fpnet_S0.pt", sha256=hashlib.sha256(b"s0").hexdigest()),
        "fpnet_1.pt": dict(kernel="casmi-e1fpnet-s1", file="S1/fpnet_S1.pt", sha256=hashlib.sha256(b"s1").hexdigest())}
    assert info["rel_th"] == 600.0 and info["rel_promo"] == 250.0 and info["code"] == str(t["e1"])
    assert info["code_sha256"]["chem.py"] == hashlib.sha256((t["e1"] / "chem.py").read_bytes()).hexdigest()
    json.dumps(info)                                                   # уходит в run_manifest.json


@needs_src
@pytest.mark.parametrize("breakage,match", [
    ("no_s1", "модель"), ("dup_s0", "модель"), ("same_bytes", "один файл"), ("v3", "casmi26-v3-models"),
    ("no_license", "MIT-порт"), ("two_ports", "MIT-порт"), ("shadow", "не из порта"), ("pool_in_kernel", "find"),
    ("no_kernel", "не подключён"),
])
def test_pc_e1_cell_asserts(breakage, match, tmp_path, monkeypatch):
    """Громкие assert ячейки PC-E1 (вне try: падают и коммит, и скрытый прогон): нет модели или их две на слот,
    S0 = S1, подключён casmi26-v3-models, порт без лицензии или их два, casmi в /kaggle/working перекрывает порт,
    find() E006 взял каталог из выхода кернела, кернел не подключён."""
    import shutil
    nb = _build(M3)[0]
    t = _pc_e1_inputs(tmp_path)
    work = tmp_path / "working"
    work.mkdir()
    pool = None
    s1 = t["k1"] / "S1" / "fpnet_S1.pt"
    if breakage == "no_s1":
        s1.unlink()
    elif breakage == "dup_s0":
        (t["k0"] / "old" / "S0").mkdir(parents=True)
        (t["k0"] / "old" / "S0" / "fpnet_S0.pt").write_bytes(b"s0-old")
    elif breakage == "same_bytes":
        s1.write_bytes(b"s0")
    elif breakage == "v3":
        (t["inp"] / "datasets" / "ahmedberatozer" / "casmi26-v3-models").mkdir(parents=True)
    elif breakage == "no_license":
        (t["e1"] / "LICENSE-MIT-ahmedberatozer.txt").unlink()
    elif breakage == "two_ports":
        shutil.copytree(t["e1"], t["e1"].parent.parent / "copy" / "e1")
    elif breakage == "shadow":                                        # обычный пакет (каталог без __init__.py —
        shutil.copytree(t["e1"], work / "casmi")                       # пространство имён, его перекроет V3CODE)
        (work / "casmi" / "__init__.py").write_text("")
    elif breakage == "pool_in_kernel":
        pool = t["k0"] / "S0"
    elif breakage == "no_kernel":
        shutil.rmtree(t["k1"])
    with pytest.raises(AssertionError, match=match):
        _run_pc_e1_cell(nb, t, work, monkeypatch, pool=pool)


@needs_src
def test_pc_e1_runner_end_to_end(tmp_path, monkeypatch):
    """Ячейка PC-E1 + ячейка канала E006 (pc_runner, probe_core2, V17 дословно, свой процесс) на игрушечных входах: порт —
    ссылки на src/casmi/e1, две крошечные FPNet в формате чекпойнта fpnet_full1 (casmi.e1.fpnet.save_ckpt; nbits — по
    fp_bits.npy игрушечного пула), пул / хранилище PubChem / популярность в формате v2-pool и dmitriigluzdov. Списки
    формата pc_runner у всех молекул непустые, ключи вне пула, best_pool_fz посчитан."""
    pytest.importorskip("rdkit")
    torch = pytest.importorskip("torch")
    from prepare_kaggle_pcchan import TOY_POOL, TOY_PUBCHEM, _mass, _spectra

    from casmi.e1 import chem as e1chem
    from casmi.e1 import fpnet as e1fpnet
    t = _pc_e1_inputs(tmp_path, port=config.PROJECT_ROOT / "src" / "casmi" / "e1")
    bits = np.arange(0, e1chem.FP_RAW_BITS, 256)                      # 65 бит, 16 — в блоке ECFP4 (проход 1)
    torch.manual_seed(0)
    for d, rel in ((t["k0"], "S0/fpnet_S0.pt"), (t["k1"], "S1/fpnet_S1.pt")):
        e1fpnet.save_ckpt(str(d / rel), e1fpnet.FPNet(len(bits), d=16, layers=1, heads=2), step=1)
    pool = t["pool"]
    pm = pd.DataFrame({"smiles": TOY_POOL, "mass": [_mass(s) for s in TOY_POOL],
                       "key": [e1chem.score_key(s) for s in TOY_POOL]}).sort_values("mass", kind="stable")
    pm.to_parquet(pool / "pool_meta.parquet")
    np.save(pool / "fp_bits.npy", bits)
    np.save(pool / "pool_fp.npy", np.packbits(np.stack([e1chem.raw_fingerprint(s)[bits] for s in pm.smiles]), axis=1))
    store = t["pop"] / "casmi26-pubchem-tier"                          # зеркало хранилища в датасете dmitriigluzdov
    store.mkdir()
    mass = np.array([_mass(s) for s in TOY_PUBCHEM])
    order = np.argsort(mass, kind="stable")
    raw = [TOY_PUBCHEM[i].encode() for i in order]
    np.save(store / "pc_mass.npy", mass[order])
    np.save(store / "pc_off.npy", np.concatenate([[0], np.cumsum([len(b) for b in raw])]).astype(np.int64))
    np.save(store / "pc_smiles.npy", np.frombuffer(b"".join(raw), np.uint8))
    rng = np.random.default_rng(0)
    for f in ("pc_lsid.npy", "pc_lpmid.npy"):
        np.save(t["pop"] / f, rng.uniform(0, 8, len(TOY_PUBCHEM)).astype(np.float16))
    comp = tmp_path / "comp"
    comp.mkdir()
    rows = []
    for i, s in enumerate(["OCC(O)C(O)C(O)C(O)C=O", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]):
        rows += _spectra(f"m{i}", s, "[M-H]-" if i == 0 else "[M+H]+", rng)
    pd.DataFrame(rows).to_parquet(comp / "test.parquet")
    monkeypatch.setenv("CASMI_POP_LAM", "0.25")
    monkeypatch.setenv("CASMI_POP_UNION", "200")
    nb = _build(M3)[0]
    work = tmp_path / "working"
    g = _run_pc_e1_cell(nb, t, work, monkeypatch, pool=pool, pc_dir=store)
    monkeypatch.chdir(work)
    g.update(COMP=str(comp))
    exec(compile(_cell(nb, pk.PC_RUN_OLD).replace("/kaggle/working", str(work)), "pc_channel", "exec"), g)
    PC, rr = g["PC"], g.get("rr")
    assert sorted(PC) == ["m0", "m1", "m2"], (rr.stdout[-2000:], rr.stderr[-3000:]) if rr else None
    assert "pc_runner done 3" in rr.stdout
    pool_keys = set(pm.key)
    for m, v in PC.items():
        assert set(v) == {"pc", "pc_fz", "pc_keys", "fz_top", "S", "top_pop", "best_pool_fz", "target"}, m
        assert v["pc"] and len(v["pc"]) == len(v["pc_keys"]) == len(v["pc_fz"]) <= 25 and not set(v["pc_keys"]) & pool_keys
        assert np.isfinite(v["best_pool_fz"]) and v["fz_top"] is not None and isinstance(v["S"], float)


# ---- --bio-src -------------------------------------------------------------------------------------------------------
@needs_src
def test_bio_src_variants(tmp_path):
    """Явный prvsiyan = без флага; sergiomalv — тот же код Engine 2, датасет на месте prvsiyan, ячейка проверки перед
    Engine 2; none — без датасета и без блока BIO в casmi_engine.py; оба датасета — ошибка сборки; чистая сборка
    с явным --bio-src не пропускает prvsiyan."""
    base = ["--e2-nofp", "--ours-gap-beta", "1.0"]
    nb0, meta0 = _build(base)
    assert _build(base + ["--bio-src", "prvsiyan"]) == (nb0, meta0)
    nbs, metas = _build(base + ["--bio-src", "sergiomalv"])
    assert metas["dataset_sources"] == [BIO_S if d == BIO_P else d for d in meta0["dataset_sources"]]
    assert _eng_sources(nbs) == _eng_sources(nb0)
    assert _index(nbs, "# BIO-SRC (kratosyan)") + 1 == _index(nbs, "ENG_FILES = {")
    nbn, metan = _build(base + ["--bio-src", "none"])
    assert metan["dataset_sources"] == [d for d in meta0["dataset_sources"] if d != BIO_P]
    eng = _eng_sources(nbn)
    assert eng["casmi_engine.py"] == _eng_sources(nb0)["casmi_engine.py"].replace(pk.BIO_BLOCK_OLD, pk.BIO_BLOCK_NONE)
    assert "bio_" not in "".join(eng.values()) and _name_errors([eng["casmi_engine.py"]], script=True) == []
    assert not any("# BIO-SRC (kratosyan)" in s for s in _code(nbn))
    assert "sergiomalv's" in _cell(nbs, "## 3. Engine 2") and "is off in this fork" in _cell(nbn, "## 3. Engine 2")
    for nb, note in ((nbs, f"engine 2's ChEBI/LIPID MAPS structures from {BIO_S} instead of {BIO_P}"),
                     (nbn, "engine 2 without the ChEBI/LIPID MAPS structures")):
        assert _name_errors(_code(nb)) == [] and note in "".join(nb["cells"][0]["source"])
    meta = json.load(open(SRC.parent / "kernel-metadata.json"))
    meta["dataset_sources"].append(BIO_S)
    (tmp_path / "kernel-metadata.json").write_text(json.dumps(meta))
    for flags in (base, base + ["--bio-src", "sergiomalv"]):
        with pytest.raises(ValueError, match="ChEBI"):
            _build(flags, meta=tmp_path / "kernel-metadata.json")
    nb1, meta1 = _build(M1)
    pk.check_clean(nb1, meta1, "kratosyan")
    with pytest.raises(ValueError, match="allowlist"):
        pk.check_clean(nb1, meta1, "kratosyan", bio_src="none")
    with pytest.raises(ValueError, match="ChEBI"):
        pk.check_clean(nb1, dict(meta1, dataset_sources=meta1["dataset_sources"] + [BIO_S]), "kratosyan")
    nb2, meta2 = _build(M1 + ["--bio-src", "none"])
    assert BIO_P not in meta2["dataset_sources"]
    assert "ChEBI/LIPID MAPS\n  off in this build" in "".join(nb2["cells"][0]["source"])


@needs_src
@pytest.mark.parametrize("case,match", [("ok", None), ("clash", "find"), ("both", "оба"), ("no_meta", "bio_"),
                                        ("missing", "не подключён")])
def test_bio_check_cell(case, match, tmp_path):
    """Ячейка проверки sergiomalv на поддельном /kaggle/input: bio_* на месте, нет имён, которые find() ищет по всем
    датасетам, нет второго датасета ChEBI / LIPID MAPS."""
    src = _cell(_build(M3)[0], "# BIO-SRC (kratosyan)").replace("/kaggle/input", str(tmp_path / "input"))
    d = tmp_path / "input" / "datasets" / "sergiomalv" / "casmi-chebi-lmsd-structures" / "data"
    if case != "missing":
        d.mkdir(parents=True)
        for f in ("bio_fp.npy", "bio_mass.npy", "bio_meta.pkl", "README.md"):
            if not (case == "no_meta" and f == "bio_meta.pkl"):
                (d / f).write_bytes(b"x")
    if case == "clash":
        (d / "fp_bits.npy").write_bytes(b"x")
    if case == "both":
        (tmp_path / "input" / "chebi-lipidmaps-casmi26").mkdir()
    g = {"os": os, "glob": glob}
    if match is None:
        exec(compile(src, "bio", "exec"), g)
        assert g["_bio_h"] == [str(d.parent)]
    else:
        with pytest.raises(AssertionError, match=match):
            exec(compile(src, "bio", "exec"), g)


# ---- --robust --------------------------------------------------------------------------------------------------------
def _unwrap_robust(nb):
    """Сборка с --robust минус её правки (ячейка сида, обёртка rank2; без первой ячейки — заметок)."""
    wrapped = pk.E2RANK2_ROBUST_HEAD + textwrap.indent(pk.E2RANK2_CELL, "    ") + pk.E2RANK2_ROBUST_TAIL
    cells = []
    for c in nb["cells"][1:]:
        s = "".join(c["source"])
        if s != pk.ROBUST_SEED_CELL:
            cells.append(dict(c, source=pk.E2RANK2_CELL if s == wrapped else s))
    return cells


@needs_src
@pytest.mark.parametrize("flags", [C10, M1, M1 + PSEUDO, ["--no-e1"], M3])
def test_robust_changes_only_seed_and_rank2(flags):
    """--robust: первая ячейка кода — PYTHONHASHSEED=0, ячейка rank2 (если есть) — в обёртке; больше ничего (в E006
    шаблона max(set(adducts)) нет — замен ноль), датасеты те же, имена определены."""
    if "--robust" in flags:
        flags = [f for f in flags if f != "--robust"]
    nb0, meta0 = _build(flags)
    nb1, meta1 = _build(flags + ["--robust"])
    assert meta1 == meta0
    code = _code(nb1)
    assert code[0] == pk.ROBUST_SEED_CELL and _unwrap_robust(nb1) == _joined(nb0)
    assert (pk.E2RANK2_ROBUST_HEAD in "".join(code)) == ("--e2rank2" in flags)
    assert not any(pk.ADDUCT_TIE_RE.search(s) for s in code) and pk.fix_adduct_ties(copy.deepcopy(nb0)) == 0
    assert _name_errors(code) == []
    if "--clean" in flags:
        pk.check_clean(nb1, meta1, "kratosyan", pc_e1="--pc-e1" in flags, bio_src="sergiomalv" if "sergiomalv" in flags
                       else None)


def test_fix_adduct_ties():
    """max(set(adducts), key=adducts.count) → max(adducts, …) и в коде, и во встроенном исходнике (литерал); markdown и
    другие имена не трогаются; аддукт при равенстве частот — первый по списку (не зависит от хеш-сида)."""
    lit = {"engine.py": "def merged(adducts):\n    return max(set(adducts), key=adducts.count)\n"}
    nb = {"cells": [{"cell_type": "markdown", "source": ["max(set(adducts), key=adducts.count)\n"]},
                    {"cell_type": "code", "source": [f"FILES = {lit!r}\n"]},
                    {"cell_type": "code", "source": ["ad = max(set(adducts),key=adducts.count)\n",
                                                     "b = max(set(x), key=x.count)\n"]}]}
    assert pk.fix_adduct_ties(nb) == 2
    files = _assign("".join(nb["cells"][1]["source"]), "FILES")
    assert files["engine.py"] == "def merged(adducts):\n    return max(adducts, key=adducts.count)\n"
    assert "".join(nb["cells"][2]["source"]) == "ad = max(adducts,key=adducts.count)\nb = max(set(x), key=x.count)\n"
    assert nb["cells"][0]["source"] == ["max(set(adducts), key=adducts.count)\n"]
    g = {}
    exec(files["engine.py"], g)
    assert g["merged"](["[M+Na]+", "[M+H]+", "[M+H]+", "[M+Na]+"]) == "[M+Na]+"


@needs_src
def test_robust_rank2_falls_back(tmp_path, monkeypatch):
    """Обёртка rank2: исправный прогон — как ячейка без обёртки; сбой после записи submission.csv — файл E006 на месте,
    скрытый прогон идёт дальше, коммит падает."""
    pytest.importorskip("rdkit")
    monkeypatch.chdir(tmp_path)
    cell = _cell(_build(M3)[0], "E2RANK2 (kratosyan fork)")
    sub = "molecule_id,smiles\nm1,CCO;CCCO\nm2,CC(C)O\n"
    (tmp_path / "sample_submission.csv").write_text("molecule_id,smiles\nm1,CCO\nm2,CCO\n")

    def run(src, is_rerun=True):
        pathlib.Path("submission.csv").write_text(sub)
        exec(compile(src, "rank2", "exec"), {
            "pd": pd, "json": json, "os": os, "COMP": str(tmp_path), "IS_RERUN": is_rerun,
            "ENG": {"m1": {"smiles": ["CCCCO"]}, "m2": {"smiles": ["CC(C)O"]}},
            "chem": SimpleNamespace(score_key=lambda s: s)})
        return pathlib.Path("submission.csv").read_text()
    out = run(cell)
    assert out == run(pk.E2RANK2_CELL) and out.splitlines()[1] == "m1,CCO;CCCCO;CCCO"
    pathlib.Path("probe_applied.txt").unlink()
    pathlib.Path("probe_applied.txt").mkdir()                          # сбой после записи submission.csv
    assert run(cell) == sub
    with pytest.raises(IsADirectoryError):
        run(cell, is_rerun=False)
    assert pathlib.Path("submission.csv").read_text() == sub


# ---- новые сборки: имена, артефакты ---------------------------------------------------------------------------------
@needs_src
@pytest.mark.parametrize("flags", [
    M3, M3 + PSEUDO, C10 + ["--pc-e1", "--robust"], ["--no-e1", "--pc-e1", "--bio-src", "none"],
    M1 + ["--pc-e1", "--bio-src", "none"] + L0, MIN0 + ["--pc-e1", "--bio-src", "sergiomalv"],
])
def test_new_flags_no_name_errors(flags):
    nb, meta = _build(flags)
    assert _name_errors(_code(nb)) == []
    if "--clean" in flags:
        pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src=flags[flags.index("--bio-src") + 1])


@needs_src
@pytest.mark.parametrize("flags,slug,out", [(M3, "casmi26-clean-m3", "clean_m3_kernel"),
                                            (M3 + PSEUDO, "casmi26-clean-m3-pseudo", "clean_m3_pseudo")])
def test_m3_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m3_* совпадают со свежей сборкой побайтно."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    new = tmp_path / "kaggle" / "m"
    assert (new / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()
    assert (new / f"{slug}.ipynb").read_bytes() == (ref / f"{slug}.ipynb").read_bytes()
