"""Сборщик форка E006 (scripts/prepare_kaggle_e006.py): allowlist чистой сборки, сочетания флагов, ячейки без Engine 1
и Engine 2 без FP, побайтная неизменность прежних сборок — на скачанном ноутбуке E006
(canqiang/casmi26-e006-window-40-ice-fallback-true, `kaggle kernels pull -m`). Путь к .ipynb — $CASMI_E006_SRC или
artifacts/kaggle/e006_src/ (kernel-metadata.json рядом); нет файла — пропуск. artifacts/kaggle/e006_src/ — локальная
копия чужого ноутбука только как вход тестов и сборки (artifacts/ в .gitignore; в git не класть)."""
from __future__ import annotations

import ast
import builtins
import copy
import fnmatch
import glob
import hashlib
import json
import math
import os
import pathlib
import pickle
import re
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
import build_e2_banks as EB  # noqa: E402
import e2banks_key as BK  # noqa: E402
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
    # сборки --pseudo: эталон ноутбука пересчитан намеренно (2026-10-18, дамп K3 — docs/benchmark-plan.md, BM3: ключи
    # offline, PSEUDO-IDENT, итоговый дамп после rank2 с rank2_applied); прочие правки --pseudo — прежние
    # (test_pseudo_changes_only_listed), kernel-metadata.json — прежний. Было: c10p 1c9185a2…, pseudo 93f6b8cb…, noglp
    # 377b9ff1…. T14 (2026-10-26): дамп --pseudo несёт исходник GL_COVERED_CELL (sources.gl_covered_cell) — эталоны
    # пересчитаны с новой ячейкой; с прежним текстом ячейки (sha256 GLC_CELL_OLD_SHA256) сборка давала ровно прежние
    # c10p c9804a5b…, pseudo 2ac27e1b…, noglp 8249ac85…, kernel-metadata.json не менялся. X1 (2026-11-04): ячейка снимка
    # PSEUDO-E1 после ячейки BASE (скоры E1 для base_e1 дампа) — было c10p 27f543b0…, pseudo 8dc33d37…, noglp f962c853….
    "c10p": (C10 + ["--pseudo", "kratosyan/casmi-pseudo"],
             "b4ea21b8435f6413272710d20efa4f212683e36afd7c4389e60df7bc36638093",
             "32ae4866d0136bf36cabd163e2c0d05d2b76a746b3cb7e03ecf0f7b78436b655"),
    "pseudo": (["--ours-gap-beta", "1.0", "--pseudo", "kratosyan/casmi-pseudo"],
               "d7f06a34162f34f7c93c5086e717dbb01df6bd1515c4e7b39c2cce54e9155a2b",
               "0f3d23e00cb9fd86d0220f0ec171cae6797fabaa209bae0a8f7a34d73ddc609c"),
    "noglp": (["--ours-nogl-beta", "1.0", "--pc-rel", "200", "--pseudo", "kratosyan/casmi-pseudo", "--e2rank2"],
              "3c9b29b1fd0864e72bbe1ff5671442a46493fda3adec0982b130a8cce708fe8b",
              "be0fe7e62d54888983048e8b2ede16f8acc3c5145dea146456ec1570200434aa"),
    "a4g3": (["--pairtail", "--ours-all-beta", "0.5", "--ours-model", "A4G3", "--ours-kernel", "casmi-train-a4g3",
              "--msnet-lam", "0.5"], "abd2ec206967e2087596cb63f3384d0fbcd8394e6cbdc9f4e994cad96f9522c3",
             "21500c8051142932ecf758371700cb912d7d0ac1e0bf792593948781394cc55d"),
}


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ячейки дампа K3 сборок --pseudo / --bench (PSEUDO-DUMP, PSEUDO-IDENT, итоговый PSEUDO-DUMP-FINAL)
DUMP_TAGS = ("# PSEUDO-DUMP (kratosyan)", "# PSEUDO-IDENT (kratosyan)", "# PSEUDO-DUMP-FINAL (kratosyan)")


def _without_dump(nb):
    """Ячейки ноутбука без ячеек дампа (и без снимка PSEUDO-E1 сборок --pseudo, X1)."""
    return [c for c in nb["cells"] if not "".join(c["source"]).startswith(DUMP_TAGS + (pk.PSEUDO_E1_TAG,))]


def _glc_t14_normalized(raw: bytes) -> bytes:
    """Ноутбук, собранный до T14 (ячейка covered-only — прежний текст, sha256 pk.GLC_CELL_OLD_SHA256), с этой ячейкой,
    замененной текущим pk.GL_COVERED_CELL; сериализация — как у сборщика (json, ensure_ascii=False, indent=1). Ноутбук
    без прежней ячейки возвращается как есть. Текст прежней ячейки не читается и не печатается: только её хэш."""
    nb = json.loads(raw)
    hit = [c for c in nb["cells"] if c["cell_type"] == "code"
           and hashlib.sha256("".join(c["source"]).encode("utf-8")).hexdigest() == pk.GLC_CELL_OLD_SHA256]
    if not hit:
        return raw
    assert json.dumps(nb, ensure_ascii=False, indent=1).encode("utf-8") == raw, "сериализация ноутбука не сборщика"
    for c in hit:
        c["source"] = pk.GL_COVERED_CELL.splitlines(keepends=True)
    return json.dumps(nb, ensure_ascii=False, indent=1).encode("utf-8")


def _assert_artifact(new, ref, slug, flags):
    """Свежая сборка (каталог new) = собранный артефакт ref: kernel-metadata.json и ноутбук побайтно. У сборок --pseudo
    ноутбук — без ячеек дампа: дамп K3 поменял их намеренно (собранные раньше clean_*_pseudo — со старым дампом, ключи в
    ядре), а в свежей сборке дамп — новый (ключи offline) с PSEUDO-IDENT и итоговым дампом. Артефакт, собранный до T14 с
    --gl-covered-only, сравнивается после замены прежней ячейки covered-only текущей (_glc_t14_normalized); сравнение —
    по sha256, чтобы при расхождении не печатать текст ячеек."""
    assert (new / "kernel-metadata.json").read_bytes() == (ref / "kernel-metadata.json").read_bytes()
    a, b = (new / f"{slug}.ipynb").read_bytes(), _glc_t14_normalized((ref / f"{slug}.ipynb").read_bytes())
    if "--pseudo" not in flags:
        assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()
        return
    na, nr = json.loads(a), json.loads(b)
    assert _without_dump(na) == _without_dump(nr)
    dn = ["".join(c["source"]) for c in na["cells"] if "".join(c["source"]).startswith(DUMP_TAGS)]
    dr = ["".join(c["source"]) for c in nr["cells"] if "".join(c["source"]).startswith(DUMP_TAGS)]
    assert len(dn) == 3 and "PSEUDO_KEYS_MODE = 'offline'" in dn[1] and dn[2].startswith(DUMP_TAGS[2])
    assert len(dr) == 1 and "_smi = {s: dict(key=chem.score_key(s), formula=_form2(s), ident=metric_identity(s))" in dr[0]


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
    ["--e1-own", "--no-e1"], ["--e1-own", "k0"], ["--e1-own", "k0", "k1", "k2"], ["--e1-own", "kratosyan/k0", "k1"],
    ["--e1-own", "--join-n", "50"], ["--e1-own", "--base-src", "ours"], ["--clean", "--e1-own"],
    ["--clean", "--e1-own", "--e2-nofp", "--join-n", "50"], ["--e1-own", "--fill-empty-ours"],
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
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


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
# Оракулы перестановки E006 (T14, docs/icr-design.md): наши модули casmi.glr.fuse (gl_fuse) и casmi.icr.fuse (ice_fuse).
# Поведение модулей, работавших на Kaggle, записано векторами tests/fixtures/t14/vectors_ref.json.gz, поведение блока
# covered-only (GL_COVERED_CELL) — vectors_gc.json.gz; загрузчик — tests/helpers.py (t14_*).


L0 = ["--gl-covered-only", "final", "--fill-empty-ours"]
M1 = MIN0 + ["--e2rank2"]                              # Ч-мин + rank2 (artifacts/kaggle/clean_m1_kernel)
C4 = ["--pairtail", "--ours-gap-beta", "1.0"]
L0_TAGS = ["GL-COVERED", "_rerank_covered", "FILL-EMPTY-OURS", "FILL_EMPTY_OURS", "fill_ours", "GL_COVERED_ONLY",
           "isomer-combiner step 0"]


def _ref_fuse():
    """Оракулы перестановки E006: нормировка glr.fuse._z, многоскорерная glr.fuse.rerank_multi (= gl_fuse), односкорерная
    icr.fuse.rerank (= ice_fuse); их равенство записанному поведению модулей Kaggle —
    test_rerank_oracles_match_recorded_vectors."""
    from casmi.glr import fuse as glr_fuse
    from casmi.icr import fuse as icr_fuse
    return {"_z": glr_fuse._z, "rerank_multi": glr_fuse.rerank_multi, "rerank": icr_fuse.rerank}


def _covered_cell():
    g = {}
    exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
    return g


def _t14_ref_cases(kind):
    """Случаи vectors_ref: multi → (args, kwargs) вызова rerank_multi, single → вызова icr rerank; ожидание."""
    from helpers import t14_sim, t14_value, t14_vectors
    for c in t14_vectors("vectors_ref")[kind]:
        i = c["input"]
        head = (i["names"], i["alt_names"], [t14_value(v) for v in i["base"]], i["groups"])
        if kind == "multi":
            args = head + ([t14_sim(x) for x in i["signals"]], [t14_value(v) for v in i["weights"]])
            kw = dict(top_n=t14_value(i["window"]), min_covered=i["min_covered"], tie_eps=t14_value(i["grid"]))
        else:
            args = head + (t14_sim(i["scorer"]),)
            kw = dict(lam=t14_value(i["weight"]), top_n=t14_value(i["window"]), min_covered=i["min_covered"])
        yield args, kw, c["output"]


def _t14_check_ref(fn, kind):
    from helpers import t14_call
    n = bad = raised = 0
    for args, kw, want in _t14_ref_cases(kind):
        got = t14_call(fn, args, kw)
        n += 1
        raised += "raises" in want
        bad += got != want
    return n, bad, raised


def test_rerank_oracles_match_recorded_vectors():
    """Оракулы _ref_fuse = записанное поведение модулей перестановки, работавших на Kaggle (vectors_ref: multi —
    rerank_multi, single — rerank; порядок или класс исключения): glr.fuse.rerank_multi и icr.fuse.rerank."""
    ref = _ref_fuse()
    assert _t14_check_ref(ref["rerank_multi"], "multi") == (505, 0, 5)
    assert _t14_check_ref(ref["rerank"], "single") == (502, 0, 25)


@pytest.mark.skipif(not os.environ.get("CASMI_PSEUDO_DUMP"), reason="нет дампа псевдотеста ($CASMI_PSEUDO_DUMP)")
def test_dump_fuse_modules_match_vectors():
    """Модули перестановки из дампа прогона --pseudo (sources.gl_fuse / sources.ice_fuse, загрузка как в Replay) ведут
    себя как записанные векторы: rerank_multi модуля GL — multi, rerank модуля ICE — single (и у сборки --own-ice, где
    ice_fuse — наш icr/fuse.py)."""
    import pseudo_eval as pe
    src = json.load(open(os.environ["CASMI_PSEUDO_DUMP"]))["sources"]
    gl, ice = pe.load_module("gl_fuse", src["gl_fuse"]), pe.load_module("ice_fuse", src["ice_fuse"])
    assert _t14_check_ref(gl.rerank_multi, "multi") == (505, 0, 5)
    assert _t14_check_ref(ice.rerank, "single") == (502, 0, 25)


def _covered_oracle(smis, keys, scores, forms, sim, lam, top_n=None):
    """Оракул блока covered-only на арифметике glr.fuse (_z, _value, _clean): в каждой группе одной метки среди первых
    top_n позиций с >= 2 покрытыми покрытые члены сортируются по (-(z(база) + lam * z(sim)), номер) на свои слоты."""
    from casmi.glr import fuse as FU
    n = len(smis)
    order = list(range(n))
    if not n or not sim:
        return order
    groups = {}
    for i in range(n if top_n is None else min(int(top_n), n)):
        groups.setdefault(forms[i], []).append(i)
    for idx in groups.values():
        vals = [FU._clean(FU._value(sim, i, smis, keys)) for i in idx]
        cov = [k for k, v in enumerate(vals) if v is not None]
        if len(idx) < 2 or len(cov) < 2:
            continue
        fused = [a + (float(lam) * b) for a, b in zip(FU._z([scores[i] for i in idx]), FU._z(vals))]
        for k_slot, k_new in zip(cov, sorted(cov, key=lambda k: (-fused[k], k))):
            order[idx[k_slot]] = idx[k_new]
    return order


def test_covered_cell_matches_recorded_vectors():
    """Блок covered-only (GL_COVERED_CELL) в свежем пространстве имён на каждый случай vectors_gc: порядок, счётчики
    тега (или их отсутствие) и класс исключения; нормировка _gc_z — побитно (float.hex) или класс исключения. Тот же
    случай на оракуле glr (_covered_oracle): порядок и класс исключения."""
    from helpers import t14_call, t14_sim, t14_value, t14_vectors
    V = t14_vectors("vectors_gc")
    assert len(V["reorder"]) == 475 and len(V["z"]) == 639
    n_raised = n_moved = 0
    for c in V["reorder"]:
        i = c["input"]
        g = {"print": lambda *a, **k: None}
        exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
        kw = {"tag": i["tag"]}
        if i["window"] is not None:
            kw["top_n"] = t14_value(i["window"])
        args = (i["names"], i["alt_names"], [t14_value(v) for v in i["base"]], i["groups"], t14_sim(i["sim"]),
                t14_value(i["weight"]))
        got = t14_call(g["_rerank_covered"], args, kw)
        assert dict(got, stats_for_tag=g["GL_COVERED_STATS"].get(i["tag"])) == c["output"], c["id"]
        assert t14_call(_covered_oracle, args, {k: v for k, v in kw.items() if k != "tag"}) == got, c["id"]
        n_raised += "raises" in got
        n_moved += "order" in got and got["order"] != list(range(len(i["names"])))
    assert n_raised == 18 and n_moved == 241
    z = _covered_cell()["_gc_z"]
    for c in V["z"]:
        xs = [t14_value(v) for v in c["input"]]
        try:
            got = {"values": [v.hex() for v in z(xs)]}
        except Exception as e:  # noqa: BLE001
            got = {"raises": type(e).__name__}
        assert got == c["output"], c["input"]


def test_covered_cell_log_and_stats_repr(capsys):
    """Ячейка печатает ровно строку лога GL-COVERED-ONLY и пишет пустой GL_COVERED_STATS; repr счётчиков (строка
    GLC_STATS_PRINT) — теги в порядке первого вызова, счётчики calls, groups, partial_groups, uncovered_kept."""
    g = {}
    exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
    assert capsys.readouterr().out == "GL-COVERED-ONLY: final (final fusion: overlay + rerank_row)\n"
    assert g["GL_COVERED_ONLY"] == "final" and g["GL_COVERED_STATS"] == {}
    rc = g["_rerank_covered"]
    rc(["A", "B", "C"], None, [3.0, 2.9, 2.8], ["F"] * 3, {"A": 0.0, "C": 1.0}, 3.0, tag="overlay")
    rc(["A", "B"], None, [1.0, 2.0], ["F", "G"], {"A": 1.0}, 1.0, tag="control")
    rc([], None, [], [], {"A": 1.0}, 1.0, tag="final")
    rc(["A"], None, [1.0], ["F"], {}, 1.0, tag="ice_final")
    assert repr(g["GL_COVERED_STATS"]) == ("{'overlay': {'calls': 1, 'groups': 1, 'partial_groups': 1, 'uncovered_kept': "
                                           "1}, 'control': {'calls': 1, 'groups': 0, 'partial_groups': 0, "
                                           "'uncovered_kept': 0}}")
    # повторное исполнение ячейки — пустые счётчики
    exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
    assert g["GL_COVERED_STATS"] == {}


def test_covered_cell_is_stdlib_only():
    """Блок исполняется без пакета casmi и без gl_fuse / ice_fuse: импорты — только math, ни одного чтения глобалей
    ноутбука при определении; все свои имена — GL_COVERED_ONLY, GL_COVERED_STATS, _rerank_covered и _gc_*."""
    tree = ast.parse(pk.GL_COVERED_CELL)
    imps = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(a.name, a.asname) for n in imps for a in n.names] == [("math", "_gc_math")]
    names = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets} | {
        n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert names == {"GL_COVERED_ONLY", "GL_COVERED_STATS", "_rerank_covered", "_gc_z", "_gc_sim"}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"gl_fuse", "ice_fuse", "casmi", "fsum"}, used
    g = {"__builtins__": builtins.__dict__}
    exec(compile(pk.GL_COVERED_CELL, "gl_covered", "exec"), g)
    assert set(g) - {"__builtins__"} == names | {"_gc_math"}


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
    tail = 2 if "--pseudo" in flags else 1      # --pseudo: последняя ячейка — итоговый дамп K3 (после rank2 и FILL)
    assert "".join(nb["cells"][-tail]["source"]) == pk.FILL_GUARD_CELL
    if "--e2rank2" in flags:
        assert _index(nb, "E2RANK2 (kratosyan fork)") == len(nb["cells"]) - 1 - tail
    if "--pseudo" in flags:
        assert pk.PSEUDO_DUMP_L0_NEW in _cell(nb, "PSEUDO-DUMP (kratosyan)")
        assert _index(nb, "PSEUDO-DUMP (kratosyan)") < len(nb["cells"]) - tail
        assert "".join(nb["cells"][-1]["source"]) == pk.PSEUDO_DUMP_FINAL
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
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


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
M3 = M1 + ["--pc-e1", "casmi-e1fpnet-hs0", "casmi-e1fpnet-s1", "--bio-src", "sergiomalv", "--robust"]
M3R = M3 + ["--pc-rel", "150"]                       # clean_m3_kernel как собран и отправлен (LB 0.368)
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


def _pc_e1_toy_channel(tmp_path, monkeypatch, nb):
    """Ячейка PC-E1 + ячейка канала E006 сборки nb (pc_runner, probe_core2, V17, свой процесс) на игрушечных входах: порт —
    ссылки на src/casmi/e1, две крошечные FPNet в формате чекпойнта fpnet_full1 (casmi.e1.fpnet.save_ckpt; nbits — по
    fp_bits.npy игрушечного пула), пул / хранилище PubChem / популярность в формате v2-pool и dmitriigluzdov.
    → (глобальные имена после ячейки канала, pool_meta)."""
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
    work = tmp_path / "working"
    g = _run_pc_e1_cell(nb, t, work, monkeypatch, pool=pool, pc_dir=store)
    monkeypatch.chdir(work)
    g.update(COMP=str(comp), Path=pathlib.Path)
    exec(compile(_cell(nb, pk.PC_RUN_OLD).replace("/kaggle/working", str(work)), "pc_channel", "exec"), g)
    return g, pm


@needs_src
def test_pc_e1_runner_end_to_end(tmp_path, monkeypatch):
    """Канал E006 на нашей паре FPNet (_pc_e1_toy_channel, сборка m3): списки формата pc_runner у всех молекул
    непустые, ключи вне пула, best_pool_fz посчитан."""
    pytest.importorskip("rdkit")
    g, pm = _pc_e1_toy_channel(tmp_path, monkeypatch, _build(M3)[0])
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
@pytest.mark.parametrize("flags,slug,out", [(M3R, "casmi26-clean-m3", "clean_m3_kernel"),
                                            (M3R + PSEUDO, "casmi26-clean-m3-pseudo", "clean_m3_pseudo")])
def test_m3_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m3_* (с --pc-rel 150, как отправлен m3) совпадают со свежей сборкой побайтно."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


# ---- --e1-own (WP7): Engine 1 = E1-lite на наших весах -----------------------------------------------------------------
M4 = ["--e1-own" if f == "--no-e1" else f for f in M3R]          # m3 с E1-lite вместо --no-e1 (--base-src — только
del M4[M4.index("--base-src"):M4.index("--base-src") + 2]         # с --no-e1) + шаг 0 L0a: clean_m4_kernel
M4 += ["--gl-covered-only", "final"]
E1OWN_K = ["kratosyan/casmi-e1fpnet-hs0", "kratosyan/casmi-e1rank"]
E1_ENGINE_HEAD = pk.E1_OWN_ENGINE.split("\n")[0]
# ячейки Engine 1 трёх вариантов (v4n E006, E1-lite, без Engine 1): описания, код, движок / заглушка, BASE
ENGINE1_MARKERS = ("## 5. Engine 1:", pk.E1_OWN_MARK, "build_spec_cache", "engine ready; ranker features",
                   "import v1engine", pk.NO_E1_STUB, "chem = SimpleNamespace(", "## 6. Main candidate lists",
                   "## 6. Base lists without Engine 1", "POOLPOP_MU = 0.15", "BASE_SRC, BASE_ALPHA")
# строки, которыми варианты Engine 1 отличаются в общих ячейках (ICE, слияние PubChem, настройка)
ENGINE1_LINES = [(pk.E1_OWN_DEL_NEW, "<DEL>"), (pk.NO_E1_DEL_NEW, "<DEL>"), (pk.NO_E1_DEL_OLD, "<DEL>"),
                 (pk.E1_OWN_MAN_NEW, "<MAN>"), (pk.NO_E1_MAN_NEW, "<MAN>"), (pk.NO_E1_MAN_OLD, "<MAN>"),
                 (pk.C7_DOC_E1_OWN, "<C7DOC>"), (pk.C7_DOC_NEW, "<C7DOC>"), (pk.E1_OWN_V4_NEW, "<V4>"),
                 (pk.E1_OWN_V4_OLD, "<V4>"), (pk.E1_OWN_C7_MAN_NEW, "<C7MAN>"), (pk.C7_MAN_OLD, "<C7MAN>")]


def _apply(s, pairs):
    for old, new in pairs:
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    return s


def _strip_engine1(nb):
    """Сборка без ячеек Engine 1 (любого варианта), без первой ячейки (заметки) и титров, с общими ячейками, где
    варианты различаются строками ENGINE1_LINES, — в метках; строка OURS_SRC (раннер OURS: с --no-e1 он выгружает
    ещё lib_max) — вычеркнута."""
    out = []
    for c in nb["cells"][1:]:
        s = "".join(c["source"])
        if any(m in s for m in ENGINE1_MARKERS) or pk.CREDITS_MARK in s:
            continue
        for old, new in ENGINE1_LINES:
            s = s.replace(old, new)
        s = "".join(ln for ln in s.splitlines(keepends=True) if not ln.startswith("OURS_SRC = "))
        out.append(dict(c, source=s))
    return out


def test_allowlist_e1_own():
    """Веса Engine 1 ahmedberatozer (v4b, fpnet-full1) — вне allowlist при любых флагах и отключаются --e1-own и без
    --clean; порт кода — в allowlist; банк E1-lite — тот же S0, что слот 0 PubChem-канала план B; имена find() во входах
    E1 — не меньше, чем у проверки ChEBI sergiomalv."""
    for pc_ours in (False, True):
        for bio in (None, "sergiomalv", "none"):
            assert not pk.clean_allowed("kratosyan", pc_ours, bio) & set(pk.E1_OWN_DROP)
    assert set(pk.E1_OWN_DROP) <= set(pk.CLEAN_DROP) and "kratosyan/casmi-e1fpnet-code" in pk.clean_allowed("kratosyan")
    assert pk.E1_OWN_FILES[0] == pk.PC_E1_MODELS[0] and pk.E1_OWN_KERNELS[0] == pk.PC_E1_KERNELS[0]
    assert set(pk.BIO_FIND_NAMES) <= set(pk.e1_own_find_names()) and "pool_lsid.npy" in pk.e1_own_find_names()
    assert {f"{d}.py" for d in ("engine", "speclib", "pool", "frag", "derive", "ranker", "search", "fpnet", "chem",
                                "spectra", "build")} == set(pk.E1_OWN_MODULES)
    for m in pk.E1_OWN_MODULES + (pk.E1_OWN_LICENSE,):                # все модули есть в порте (src/casmi/e1)
        assert (config.PROJECT_ROOT / "src" / "casmi" / "e1" / m).is_file(), m
    a = pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o", "--clean",
                       "--e1-own", "--e2-nofp"])
    assert a.e1_own == list(pk.E1_OWN_KERNELS) and not a.no_e1 and a.base_src is None
    a = pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o", "--e1-own", "a", "b"])
    assert a.e1_own == ["a", "b"]
    assert M4[:3] == ["--clean", "--e1-own", "--e2-nofp"] and "--no-e1" not in M4 and "--base-src" not in M4


@needs_src
def test_m4_clean_e1_own():
    """m4 = m3 (как отправлен) с E1-lite вместо --no-e1 + шаг 0: датасеты как у m3 (порт уже подключён каналом PC-E1),
    ядра + casmi-e1rank; чистота (allowlist, CLEAN_FORBIDDEN, check_e1_own); ячейки Engine 1 — правки E006 по шапке
    rank.py (код движка, BASE с POOLPOP, ICE — дословно E006 кроме перечисленных строк), всё остальное — ровно m3 + L0."""
    nb, meta = _build(M4)
    nb3, meta3 = _build(M3R + ["--gl-covered-only", "final"])
    ds = meta["dataset_sources"]
    assert ds == meta3["dataset_sources"] and "ahmedberatozer/casmi26-v2-pool" in ds
    assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in ds    # POOLPOP: pool_lsid / pool_lpmid (данные)
    assert not set(ds) & (set(WEIGHTS_DS) | set(pk.E1_OWN_DROP) | {BIO_P})
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + E1K + ["kratosyan/casmi-e1rank"]
    assert meta["model_sources"] == []
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)
    for d in WEIGHTS_DS:                                               # веса Engine 1 / PubChem A+B — вне allowlist
        with pytest.raises(ValueError, match="allowlist"):
            pk.check_clean(nb, dict(meta, dataset_sources=ds + [d]), "kratosyan", pc_e1=True, bio_src="sergiomalv",
                           e1_own=True)
    texts = _code_and_literals(nb)
    for t in ("casmi26-v3-models/", "casmi26-v4b-models/", "find('casmi26-v", "V4MOD", "V4CODE", "import v1engine",
              "V1FE(", "V.run(", "V.mods", "MAN[", "fe_v4')", "self_test()", "fpnet_0.pt')", "_FULL[0]"):
        assert not any(t in s for s in texts), t
    code = _code(nb)
    assert _name_errors(code) == []
    i_doc, i_e1, i_cache, i_eng = (_index(nb, "## 5. Engine 1:"), _index(nb, pk.E1_OWN_MARK),
                                   _index(nb, "from casmi.e1.build import build_spec_cache"), _index(nb, E1_ENGINE_HEAD))
    i_bdoc, i_base, i_ice = _index(nb, "## 6. Main candidate lists"), _index(nb, "POOLPOP_MU = 0.15"), \
        _index(nb, "ICE_SCORES, ice_stats = {}")
    assert _index(nb, pk.PC_RUN_OLD) < i_doc and [i_e1, i_cache, i_eng, i_bdoc, i_base] == list(range(i_doc + 1, i_doc + 6))
    assert i_base < i_ice
    assert _cell(nb, pk.E1_OWN_MARK).startswith(pk.E1_OWN_MARK)
    assert _assign(_cell(nb, pk.E1_OWN_MARK), "E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE") == (
        tuple(pk.E1_OWN_KERNELS), pk.E1_OWN_FILES, pk.PC_E1_CODE)
    # правки ячеек E006 — ровно перечисленные (POOLPOP, спектры запроса, порядок и топ-60 — как в E006)
    assert _cell(nb, "build_spec_cache") == _apply(_e006_cell("from casmi.build import build_spec_cache"), pk.E1_OWN_CACHE)
    assert _cell(nb, E1_ENGINE_HEAD) == pk.E1_OWN_ENGINE
    base = _cell(nb, "POOLPOP_MU = 0.15")
    assert base == _apply(_e006_cell("POOLPOP_MU = 0.15"), pk.E1_OWN_BASE)
    assert "POOL_POP = np.load(find('pool_lsid.npy')).astype(np.float64) + np.load(find('pool_lpmid.npy'))" in base
    assert _cell(nb, "ICE_SCORES, ice_stats = {}") == _e006_cell("ICE_SCORES, ice_stats = {}").replace(
        pk.NO_E1_DEL_OLD, pk.E1_OWN_DEL_NEW)
    merge = _cell(nb, "def promote(base, base_keys")
    assert merge == _cell(nb3, "def promote(base, base_keys").replace(pk.NO_E1_MAN_NEW, pk.E1_OWN_MAN_NEW)
    assert "e1_own=E1_OWN_INFO" in merge and "families=[]" in merge
    assert _cell(nb, "## 6. Main candidate lists") == _apply(_e006_cell("## 6. Main candidate lists"), pk.E1_OWN_BASE_DOC)
    assert _cell(nb, "## 5. Engine 1:") == pk.E1_OWN_DOC
    # ячейки движка импортируют только casmi.e1.* (пакет E1CODE из ссылок на порт)
    imports = {n.module for s in code for n in ast.walk(ast.parse(s)) if isinstance(n, ast.ImportFrom)
               and n.module and n.module.startswith("casmi")}
    assert imports == {"casmi.e1.build", "casmi.e1.speclib", "casmi.e1.pool", "casmi.e1.engine", "casmi.e1"}
    # всё остальное — m3 (как отправлен) + шаг 0: другие ячейки и строки не тронуты
    assert _strip_engine1(nb) == _strip_engine1(nb3)
    assert pk.GL_COVERED_CELL in code
    first = "".join(nb["cells"][0]["source"])
    for t in ("engine 1 as E1-lite on our weights instead of ahmedberatozer's v4n", "S0/fpnet_S0.pt (casmi-e1fpnet-hs0)",
              "ranker_e1lite.pkl, casmi-e1rank", "no fe_v4 feature families", "pool popularity re-rank of the base lists is "
              "kept", "- Engine 1 (this build): E1-lite.", "(`casmi-e1fpnet-hs0`, our training", "(`casmi-e1rank`,",
              "isomer-combiner step 0 (covered-only)", "E006's PubChem-only channel unchanged", "promotion rel > 150"):
        assert t in first, t
    for t in ("no engine 1 (ahmedberatozer v4n)", "base lists = 'ours'", "the base list is the same list"):
        assert t not in first, t
    assert first.index("- Engine 1 (this build)") < first.index(pk.ATTRIBUTION_E1_AT)
    credits = _cell(nb, pk.CREDITS_MARK)
    assert "runs his engine-1 code, MIT, as E1-lite" in credits and "nor the FPNet A+B of the PubChem channel" in credits
    setup = _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    assert pk.C7_DOC_E1_OWN in setup and pk.C7_DOC_NEW not in setup and pk.C7_V_NEW in setup
    text = "".join("".join(c["source"]) for c in nb["cells"])
    for t in ("Engine 1: off in this build", "Base lists without Engine 1", "NO-E1", "v4n scores candidates",
              "engine FP bank fpnet_full1 (v4m", "this fork does not run his engine 1"):
        assert t not in text, t


@needs_src
@pytest.mark.parametrize("cell,old,new", [
    ("engine", "print('engine FP bank: our S0'", "V = v1engine.V1FE(E, [], [], device=dev)\nprint('engine FP bank: our S0'"),
    ("engine", "from casmi.e1.speclib import Library", "from casmi.library import Library"),
    ("engine", "from casmi.e1 import fpnet, chem", "from casmi import fpnet, chem"),
    ("engine", "fpnet.ModelBank([_s0], device=dev)", "fpnet.ModelBank([_s0, '/kaggle/input/x/fpnet_0.pt'], device=dev)"),
    ("engine", "_s0 = E1_OWN_INFO['s0']['path']", "_s0 = glob.glob('/kaggle/input/**/fpnet_S0.pt', recursive=True)[0]"),
    ("ice", "del E, bank;", "del V, E, bank;"),
    ("base", "C, X, info = E.run(spectra, target)", "C, X, F, names, info = V.run(spectra, target)"),
    ("merge", "families=[],", "families=MAN['families'],"),
    ("merge", "def merge(base,", "bank = None\ndef merge(base,"),
    ("ours", "# OURS (kratosyan)", "E1CODE = '/tmp'\n# OURS (kratosyan)"),
])
def test_e1_own_check_rejects(cell, old, new):
    """check_e1_own (и check_clean с e1_own) — последний рубеж: обёртка V1FE, импорт casmi не из casmi.e1, второй банк
    или банк не из E1_OWN_INFO, del V, V.run, MANIFEST, bank / E1CODE вне своих ячеек — ValueError."""
    nb, meta = _build(M4)
    pk.check_e1_own(nb)
    marker = {"engine": E1_ENGINE_HEAD, "ice": "ICE_SCORES, ice_stats = {}", "base": "POOLPOP_MU = 0.15",
              "merge": "def promote(base, base_keys", "ours": "# OURS (kratosyan)"}[cell]
    c = next(c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"]))
    s = "".join(c["source"])
    assert old in s, old
    c["source"] = s.replace(old, new, 1).splitlines(keepends=True)
    with pytest.raises(ValueError, match="--e1-own"):
        pk.check_e1_own(nb)
    with pytest.raises(ValueError):
        pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)


@needs_src
def test_e1_own_without_clean():
    """--e1-own без --clean (c10 с E1-lite вместо v4n — сравнение при прочих равных): v4b и fpnet-full1 отключены,
    PubChem-канал E006 на FPNet A+B (v3) не тронут, из ячейки настройки убраны только пути v4b и проверка MANIFEST;
    остальное — c10. С --pc-e1 пути v3 убирает канал (печать — без V3CODE)."""
    nb, meta = _build(C10 + ["--e1-own"])
    nb0, meta0 = _build(C10)
    assert meta["dataset_sources"] == [d for d in meta0["dataset_sources"] if d not in pk.E1_OWN_DROP] + [
        "kratosyan/casmi-e1fpnet-code"]
    assert "ahmedberatozer/casmi26-v3-models" in meta["dataset_sources"] and meta["kernel_sources"] == E1OWN_K
    setup = _cell(nb, "POP_LAM, POP_UNION = 0.25, 200")
    assert {"V3CODE", "V3MOD"} <= pk._stored_names(setup) and not {"V4CODE", "V4MOD", "MAN"} & pk._stored_names(setup)
    assert pk.E1_OWN_V4_NEW in setup and pk.E1_OWN_C7_MAN_NEW in setup
    assert "'/kaggle/working/pc_runner.py'" in "\n".join(_code(nb))
    assert _name_errors(_code(nb)) == [] and pk.check_e1_own(nb) is None
    assert _strip_engine1(nb) == _strip_engine1(nb0)
    assert "the PubChem channel still uses his FPNet A+B" in _cell(nb, pk.CREDITS_MARK)
    nb2, meta2 = _build(C10 + ["--e1-own", "--pc-e1", "--robust"])
    setup2 = _cell(nb2, "POP_LAM, POP_UNION = 0.25, 200")
    assert not {"V3CODE", "V3MOD", "V4CODE", "V4MOD", "MAN"} & pk._stored_names(setup2)
    assert pk.E1_OWN_C7_MAN_NEW.replace(pk.PC_OURS_V3_PRINT[0], "") in setup2
    assert not set(meta2["dataset_sources"]) & set(WEIGHTS_DS)
    assert meta2["kernel_sources"] == E1K + ["kratosyan/casmi-e1rank"]
    assert _name_errors(_code(nb2)) == []
    nb3, meta3 = _build(["--e1-own", "k0", "k0"])                     # один кернел дважды — одно ядро
    assert meta3["kernel_sources"] == ["kratosyan/k0"]
    assert _assign(_cell(nb3, pk.E1_OWN_MARK), "E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE")[0] == ("k0", "k0")


@needs_src
@pytest.mark.parametrize("flags", [
    M4, M4 + PSEUDO, M4 + ["--fill-empty-ours"], C10 + ["--e1-own"], ["--e1-own"], ["--e1-own", "--pc-ours"],
    ["--clean", "--e1-own", "--e2-nofp"], ["--clean", "--e1-own", "--e2-nofp", "--pc-ours", "--bio-src", "none"],
    ["--clean", "--e1-own", "--e2-nofp", "--ours-gap-beta", "1.0", "--pc-e1"] + L0 + PSEUDO,
])
def test_e1_own_no_name_errors(flags):
    nb, meta = _build(flags)
    assert _name_errors(_code(nb)) == []
    pk.check_e1_own(nb)
    if "--clean" in flags:
        pk.check_clean(nb, meta, "kratosyan", pc_ours="--pc-ours" in flags, pc_e1="--pc-e1" in flags,
                       bio_src=flags[flags.index("--bio-src") + 1] if "--bio-src" in flags else None, e1_own=True)


@needs_src
def test_e1_own_pseudo():
    """--pseudo с E1-lite: псевдотест вместо test.parquet, дамп, ячейки E1-OWN те же."""
    nb, meta = _build(M4 + PSEUDO)
    nb0, meta0 = _build(M4)
    assert meta["dataset_sources"] == meta0["dataset_sources"][:-1] + ["kratosyan/casmi-pseudo",
                                                                        "kratosyan/casmi-e1fpnet-code"]
    assert meta["kernel_sources"] == meta0["kernel_sources"]
    for m in (pk.E1_OWN_MARK, E1_ENGINE_HEAD, "POOLPOP_MU = 0.15"):
        assert _cell(nb, m) == _cell(nb0, m)
    assert pk.PSEUDO_DUMP_PC_E1_NEW in _cell(nb, "PSEUDO-DUMP (kratosyan)")
    assert pk.PSEUDO_DUMP_NOE1_NEW not in _cell(nb, "PSEUDO-DUMP (kratosyan)")


def _e1own_inputs(root, port=None, ranker=None):
    """Раскладка /kaggle/input для ячейки E1-OWN: MIT-порт (port — каталог с модулями casmi/e1, на них ссылки; без него —
    заглушки), выход casmi-e1fpnet-hs0 (раскладка notebooks/<user>/<slug>: S0, рядом H и прочее), выход casmi-e1rank
    (/kaggle/input/<slug>: ranker_e1lite.pkl + отчёты), данные пула и популярности."""
    inp = root / "input"
    e1 = inp / "datasets" / "kratosyan" / pk.PC_E1_CODE / "e1"         # как в датасете: __init__.py, e1/, fpnet.py
    e1.mkdir(parents=True)
    for f in pk.E1_OWN_MODULES:
        if port is None:
            (e1 / f).write_text(f"# заглушка {f}\n")
        else:
            (e1 / f).symlink_to(pathlib.Path(port) / f)
    for f in ("sim.py", "train.py", "rank.py", "__init__.py"):          # прочие модули порта — не связываются
        (e1 / f).write_text("# не модуль движка\n")
    (e1 / pk.E1_OWN_LICENSE).write_text("MIT\n")
    (e1.parent / "fpnet.py").write_text("# casmi.fpnet порта: наши фолды IK14, не ModelBank\n")
    (e1.parent / "__init__.py").write_text("")
    k0, k1 = inp / "notebooks" / "kratosyan" / "casmi-e1fpnet-hs0", inp / "casmi-e1rank"
    for rel, data in {"S0/fpnet_S0.pt": b"s0", "H/holdout_H.pt": b"h", "H/ckpt_H_last.pt": b"hl",
                      "e1_split.parquet": b"x", "train_S0.log": b"log"}.items():
        (k0 / rel).parent.mkdir(parents=True, exist_ok=True)
        (k0 / rel).write_bytes(data)
    k1.mkdir(parents=True)
    rk = ranker if ranker is not None else dict(features=[f"f{i}" for i in range(94)], boosters=["tree0", "tree1"],
                                                kind="e1lite", lightgbm="4.6.0", rounds=500,
                                                cv={"all": {"mrr": 0.635}})
    with open(k1 / "ranker_e1lite.pkl", "wb") as f:
        pickle.dump(rk, f)
    (k1 / "ranker_e1lite.pkl.json").write_text("{}")
    (k1 / "e1rank_oof.parquet").write_bytes(b"x")
    pool = inp / "datasets" / "ahmedberatozer" / "casmi26-v2-pool"
    pop = inp / "datasets" / "dmitriigluzdov" / "casmi26-pubchem-popularity-prior"
    pool.mkdir(parents=True)
    pop.mkdir(parents=True)
    return dict(inp=inp, e1=e1, k0=k0, k1=k1, pool=pool, pop=pop)


def _e1own_src(nb, t, work, markers=(pk.E1_OWN_MARK,)):
    return "\n".join(_cell(nb, m) for m in markers).replace("/kaggle/input", str(t["inp"])).replace(
        "/kaggle/working", str(work))


def _run_e1own_cell(nb, t, work):
    """Ячейка E1-OWN в этом процессе (модулей casmi она не импортирует); глобальные имена — как после настройки."""
    work.mkdir(exist_ok=True)
    g = {"os": os, "sys": sys, "glob": glob, "re": re, "json": json, "time": time, "T0": time.time(),
         "pickle": pickle,
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}
    exec(compile(_e1own_src(nb, t, work), "e1own", "exec"), g)
    return g


@needs_src
def test_e1_own_cell_on_fake_dir(tmp_path):
    """Ячейка E1-OWN на поддельном /kaggle/input: E1CODE/casmi/e1 — ссылки ровно на модули движка порта (+ лицензия;
    sim / train / rank и casmi.fpnet порта не видны), остаток прошлого запуска удалён; E1_OWN_INFO — S0 (а не H) и ранкер
    с sha256, число бустеров и CV из pickle; уходит в run_manifest.json."""
    nb = _build(M4)[0]
    t = _e1own_inputs(tmp_path)
    work = tmp_path / "working"
    (work / "e1own" / "code" / "casmi" / "e1").mkdir(parents=True)
    (work / "e1own" / "code" / "casmi" / "e1" / "library.py").write_text("stale")   # от прошлого запуска
    g = _run_e1own_cell(nb, t, work)
    code = pathlib.Path(g["E1CODE"])
    assert code == work / "e1own" / "code" and g["E1_PORT"] == str(t["e1"])
    pkg = code / "casmi" / "e1"
    assert sorted(p.name for p in pkg.iterdir()) == sorted(pk.E1_OWN_MODULES + (pk.E1_OWN_LICENSE, "__init__.py"))
    assert all(os.readlink(pkg / f) == str(t["e1"] / f) for f in pk.E1_OWN_MODULES + (pk.E1_OWN_LICENSE,))
    assert not (pkg / "__init__.py").is_symlink() and (code / "casmi" / "__init__.py").is_file()
    assert sorted(p.name for p in (code / "casmi").iterdir()) == ["__init__.py", "e1"]
    info = g["E1_OWN_INFO"]
    sha = lambda b: hashlib.sha256(b).hexdigest()                       # noqa: E731
    assert info["s0"] == dict(kernel="casmi-e1fpnet-hs0", file="S0/fpnet_S0.pt", path=str(t["k0"] / "S0" / "fpnet_S0.pt"),
                              sha256=sha(b"s0"))
    assert info["ranker"] == dict(kernel="casmi-e1rank", file="ranker_e1lite.pkl", path=str(t["k1"] / "ranker_e1lite.pkl"),
                                  sha256=sha((t["k1"] / "ranker_e1lite.pkl").read_bytes()), n_boosters=2, rounds=500,
                                  lightgbm="4.6.0", cv_mrr=0.635)
    assert info["code"] == str(t["e1"]) and set(info["code_sha256"]) == set(pk.E1_OWN_MODULES)
    assert info["patched"] == {}                                       # в заглушках нет max(set(adducts), …)
    json.dumps(info)
    assert "_rk" not in g                                              # pickle ранкера не держится в памяти ячейки


@needs_src
@pytest.mark.parametrize("robust", [True, False])
def test_e1_own_robust_tie_fix(robust, tmp_path):
    """--robust: engine.py порта с max(set(adducts), key=adducts.count) — копия с max(adducts, …) (порядок множества
    строк в ядре зависит от его хеш-сида), остальные модули — ссылки; без --robust — ссылка. Сборки различаются только
    сидом, обёрткой rank2, флагом правки и заметкой."""
    flags = M4 if robust else [f for f in M4 if f != "--robust"]
    nb = _build(flags)[0]
    t = _e1own_inputs(tmp_path)
    eng = t["e1"] / "engine.py"
    eng.write_text("def merged(adducts):\n    ad = max(set(adducts), key=adducts.count)\n    return ad\n")
    g = _run_e1own_cell(nb, t, tmp_path / "working")
    pkg = pathlib.Path(g["E1CODE"]) / "casmi" / "e1"
    others = [f for f in pk.E1_OWN_MODULES if f != "engine.py"]
    assert all(os.readlink(pkg / f) == str(t["e1"] / f) for f in others)
    if robust:
        assert not (pkg / "engine.py").is_symlink()
        assert (pkg / "engine.py").read_text() == eng.read_text().replace("max(set(adducts),", "max(adducts,")
        assert g["E1_OWN_INFO"]["patched"] == {"engine.py": dict(n=1, sha256=hashlib.sha256(
            (pkg / "engine.py").read_bytes()).hexdigest())}
        assert os.path.realpath(pkg / "engine.py") in g["_E1_OK"]
        ns = {}
        exec((pkg / "engine.py").read_text(), ns)
        assert ns["merged"](["[M+Na]+", "[M+H]+", "[M+H]+", "[M+Na]+"]) == "[M+Na]+"   # первый из самых частых
    else:
        assert os.readlink(pkg / "engine.py") == str(eng) and g["E1_OWN_INFO"]["patched"] == {}
    nb0 = _build([f for f in M4 if f != "--robust"])[0]
    nb1 = _build(M4)[0]
    a = [dict(c, source=s.replace("E1_OWN_TIE_FIX = True", "E1_OWN_TIE_FIX = False")) for c in _unwrap_robust(nb1)
         for s in [c["source"]]]
    assert a == _joined(nb0)


@needs_src
@pytest.mark.parametrize("breakage,match", [
    ("no_s0", "файл"), ("dup_s0", "файл"), ("no_ranker", "файл"), ("not_e1lite", "не ранкер E1-lite"),
    ("short_features", "не ранкер E1-lite"), ("weights_v4b", "подключены веса"), ("weights_full1", "подключены веса"),
    ("bad_file", "файлы весов"), ("no_license", "MIT-порт"), ("no_module", "MIT-порт"), ("two_ports", "MIT-порт"),
    ("clash", "find"), ("whl", "find"), ("no_kernel", "не подключён"), ("no_port", "не подключён"),
])
def test_e1_own_cell_asserts(breakage, match, tmp_path):
    """Громкие assert ячейки E1-OWN (вне try: падают и коммит, и скрытый прогон)."""
    import shutil
    nb = _build(M4)[0]
    ranker = {"not_e1lite": dict(features=["f"] * 94, boosters=["t"], kind="v4b"),
              "short_features": dict(features=["f"] * 160, boosters=["t"], kind="e1lite")}.get(breakage)
    t = _e1own_inputs(tmp_path, ranker=ranker)
    if breakage == "no_s0":
        (t["k0"] / "S0" / "fpnet_S0.pt").unlink()
    elif breakage == "dup_s0":
        (t["k0"] / "old" / "S0").mkdir(parents=True)
        (t["k0"] / "old" / "S0" / "fpnet_S0.pt").write_bytes(b"s0-old")
    elif breakage == "no_ranker":
        (t["k1"] / "ranker_e1lite.pkl").unlink()
    elif breakage == "weights_v4b":
        (t["inp"] / "datasets" / "ahmedberatozer" / "casmi26-v4b-models").mkdir(parents=True)
    elif breakage == "weights_full1":
        (t["inp"] / "casmi26-fpnet-full1").mkdir(parents=True)
    elif breakage == "bad_file":
        (t["pool"] / "models").mkdir()
        (t["pool"] / "models" / "fpnet_full1.pt").write_bytes(b"w")
    elif breakage == "no_license":
        (t["e1"] / pk.E1_OWN_LICENSE).unlink()
    elif breakage == "no_module":
        (t["e1"] / "derive.py").unlink()
    elif breakage == "two_ports":
        shutil.copytree(t["e1"], t["e1"].parent / "copy" / "e1")
    elif breakage == "clash":
        (t["k1"] / "pool_lsid.npy").write_bytes(b"x")
    elif breakage == "whl":
        (t["k0"] / "rdkit-2026.3.3-cp312-x.whl").write_bytes(b"x")
    elif breakage == "no_kernel":
        shutil.rmtree(t["k1"])
    elif breakage == "no_port":
        shutil.rmtree(t["e1"].parent)
    with pytest.raises(AssertionError, match=match):
        _run_e1own_cell(nb, t, tmp_path / "working")


_E1OWN_PRELUDE = '''import os, sys, glob, re, subprocess, time, json, hashlib, pickle
from pathlib import Path
T0 = time.time()
TOPN = 60
def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]
def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()
'''


def _run_e1own_script(body, t, work, tmp_path):
    """Код ячеек в отдельном процессе (чистый sys.modules, как ядро Kaggle): /kaggle/input → t['inp'], /kaggle/working →
    work (он же cwd)."""
    work.mkdir(exist_ok=True)
    sd = tmp_path / "script"
    sd.mkdir(exist_ok=True)
    p = sd / "cells.py"
    p.write_text((_E1OWN_PRELUDE + body).replace("/kaggle/input", str(t["inp"])).replace("/kaggle/working", str(work)))
    return subprocess.run([sys.executable, str(p)], cwd=str(work), capture_output=True, text=True, timeout=900)


@needs_src
def test_e1_own_modules_come_from_port(tmp_path):
    """Порт — ссылки на src/casmi/e1: ячейки движка импортируют casmi.e1.* из E1CODE, _e1_own_check видит только модули
    порта; casmi, импортированный до ячейки из другого места, — assert."""
    pytest.importorskip("torch")
    nb = _build(M4)[0]
    t = _e1own_inputs(tmp_path, port=config.PROJECT_ROOT / "src" / "casmi" / "e1")
    imp = ("sys.path.insert(0, E1CODE)\nfrom casmi.e1.build import build_spec_cache\n"
           "from casmi.e1.engine import Engine, EngineCfg, FEATURES\nfrom casmi.e1 import fpnet, chem\n"
           "from casmi.e1 import derive, ranker\nimport casmi\n"
           "print('MODS', json.dumps(_e1_own_check()), casmi.__file__)\n")
    r = _run_e1own_script(_cell(nb, pk.E1_OWN_MARK) + "\n" + imp, t, tmp_path / "w1", tmp_path)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("MODS "))
    mods = json.loads(line.split(" ", 1)[1].rsplit(" ", 1)[0])
    assert {"casmi", "casmi.e1", "casmi.e1.engine", "casmi.e1.build", "casmi.e1.fpnet", "casmi.e1.speclib",
            "casmi.e1.derive", "casmi.e1.ranker"} <= set(mods)
    assert line.endswith(str(tmp_path / "w1" / "e1own" / "code" / "casmi" / "__init__.py"))
    shadow = f"sys.path.insert(0, {str(config.PROJECT_ROOT / 'src')!r})\nimport casmi\n"   # чужой casmi уже загружен
    r = _run_e1own_script(shadow + _cell(nb, pk.E1_OWN_MARK) + "\n" + imp, t, tmp_path / "w2", tmp_path)
    assert r.returncode != 0 and "casmi не из MIT-порта" in r.stderr, r.stderr[-2000:]


def _e1own_world(tmp_path, flags, nbits=None, between=""):
    """Ячейки E1-OWN, кода движка, движка и BASE сборки flags в своём процессе на игрушечном мире tests/test_e1_sim.py:
    порт — ссылки на src/casmi/e1, S0 / H / S1 — крошечные FPNet в формате чекпойнта (nbits — {имя: число бит} вместо
    пула), ранкер — настоящий pickle casmi.e1.rank train, пул / популярность / train.parquet — в раскладке Kaggle;
    between — код между ячейкой E1-OWN и ячейкой кода движка. → (результат процесса, выход e2e.json или None, t, w)."""
    import shutil

    import test_e1_sim as ts

    from casmi.e1 import fpnet as e1fpnet
    from casmi.e1 import rank as e1rank
    (tmp_path / "world").mkdir()
    w = ts.make_world(tmp_path / "world")
    t = _bank_inputs(tmp_path, port=config.PROJECT_ROOT / "src" / "casmi" / "e1")
    import torch
    torch.manual_seed(0)
    for name, path in (("S0", t["k0"] / "S0" / "fpnet_S0.pt"), ("H", t["k0"] / "H" / "holdout_H.pt"),
                       ("S1", t["k2"] / "S1" / "fpnet_S1.pt")):
        path.unlink()
        e1fpnet.save_ckpt(str(path), e1fpnet.FPNet((nbits or {}).get(name, len(w["bits"])), d=32, layers=1, heads=2), 1)
    rows = tmp_path / "rows"
    rows.mkdir()
    ts._synthetic_rows(rows, n_groups=30)
    e1rank.main(["train", "--rows", str(rows / "rows_s*_p*.parquet"), "--groups", str(rows / "groups_s*.parquet"),
                 "--out", str(t["k1"] / "ranker_e1lite.pkl"), "--rounds", "5", "--seeds", "0", "1", "--folds", "1",
                 "--threads", "1", "--params", '{"min_data_in_leaf": 3, "num_leaves": 5}'])
    (t["k1"] / "ranker_e1lite.pkl.json").unlink()                      # отчёт обучения — не нужен ячейке
    for f in w["pool_dir"].iterdir():                                  # v2-pool: пул и таблицы
        shutil.copy(f, t["pool"] / f.name)
    n_pool = len(w["pool"])
    rng = np.random.default_rng(0)
    np.save(t["pop"] / "pool_lsid.npy", rng.uniform(0, 5, n_pool).astype(np.float16))
    np.save(t["pop"] / "pool_lpmid.npy", rng.uniform(0, 3, n_pool).astype(np.float16))
    comp = t["inp"] / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True)
    shutil.copy(w["train"], comp / "train.parquet")
    tr = pd.read_parquet(w["train"])
    st = w["st"].set_index("inchikey14")
    q = tr[(tr.ingest_lib == "enveda-180") & (tr.adduct == "[M+H]+")
           & tr.inchikey14.map(st["sid"]).isin([2, 7])].copy()
    q["molecule_id"] = ["m%d" % st.loc[k, "sid"] for k in q.inchikey14]
    q["spectrum_id"] = [f"s{i}" for i in range(len(q))]
    q.drop(columns=["inchikey14"]).to_parquet(comp / "test.parquet", index=False)
    nb = _build(flags)[0]
    epi = '''
json.dump(dict(n_err=n_err, n_pp=n_pp, info=E1_OWN_INFO, mods=_e1_own_check(),
               leaked=[n for n in ('_bv', '_bm') if n in globals()],
               base={str(k): [list(v[0]), list(v[1]), float(v[2]), [float(x) for x in v[3]], list(v[4])]
                     for k, v in BASE.items()}, tail=BASE_TAIL_CANDIDATES), open('e2e.json', 'w'), default=str)
'''
    body = ("POOL_DIR = os.path.dirname(find('pool_meta.parquet'))\nCOMP = os.path.dirname(find('test.parquet'))\n"
            + _cell(nb, pk.E1_OWN_MARK) + "\n" + between + "\n"
            + "\n".join(_cell(nb, m) for m in ("from casmi.e1.build import build_spec_cache", E1_ENGINE_HEAD,
                                                "POOLPOP_MU = 0.15")) + epi)
    work = tmp_path / "working"
    r = _run_e1own_script(body, t, work, tmp_path)
    out = json.load(open(work / "e2e.json")) if r.returncode == 0 else None
    return r, out, t, w


@needs_src
def test_e1_own_cells_end_to_end(tmp_path):
    """Ячейки E1-OWN, кода движка, движка и BASE (E006 с правками --e1-own) в своём процессе на игрушечном мире
    (_e1own_world). BASE у каждой молекулы — (smis, keys, lib_max, scores, forms), ошибок нет, POOLPOP сработал, истинная
    в списке, E1_OWN_INFO — наши модели."""
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("rdkit")
    r, out, t, w = _e1own_world(tmp_path, M4)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert out["n_err"] == 0 and out["n_pp"] == 2 and sorted(out["base"]) == ["m2", "m7"]
    for sid in (2, 7):
        smis, keys, lib_max, scs, forms = out["base"][f"m{sid}"]
        assert smis and len(smis) == len(keys) == len(scs) == len(forms) <= 60 and len(set(keys)) == len(keys)
        assert w["st"].loc[sid, "key"] in keys, (sid, keys)              # истинная — среди кандидатов движка
        assert 0.0 <= lib_max <= 1.0 and all(np.isfinite(scs))
        assert out["tail"][f"m{sid}"] == smis
    info = out["info"]
    assert info["s0"]["path"] == str(t["k0"] / "S0" / "fpnet_S0.pt") and info["nbits"] == len(w["bits"])
    assert info["device"] == "cpu" and info["ranker"]["n_boosters"] == 2 and info["ranker"]["cv_mrr"] is None
    assert set(info["modules"]) <= set(out["mods"]) and all(m == "casmi" or m.startswith("casmi.e1") for m in out["mods"])
    assert list(info["patched"]) == ["engine.py"] and info["patched"]["engine.py"]["n"] == 1   # --robust (M4)
    assert "engine FP bank: our S0" in r.stdout and "engine ready; ranker features 94 boosters 2" in r.stdout
    assert "mean |logit|" not in r.stdout and "without BCE" not in r.stdout and out["leaked"] == []


@needs_src
@pytest.mark.parametrize("flags,slug,out", [(M4, "casmi26-clean-m4", "clean_m4_kernel"),
                                            (M4 + PSEUDO, "casmi26-clean-m4-pseudo", "clean_m4_pseudo")])
def test_m4_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m4_* совпадают со свежей сборкой побайтно."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


# ---- --e1-bank / --e1-rank-kernel / --e2-depth (m5) ------------------------------------------------------------------
BANK3 = ["--e1-bank", "S0,S1,H"]
DEPTH7 = ["--e2-depth", "7"]
M5 = M4 + BANK3 + DEPTH7                                         # clean_m5_kernel: m4 + банк S0+S1+H + глубина 7 у E2
M5A = M4 + DEPTH7                                                # clean_m5a_kernel: m4 + только глубина 7
M5B = M4 + BANK3                                                 # clean_m5b_kernel (+ pseudo): m4 + только банк
SWEEP = ["--e1-rank-kernel", "casmi-e1rank-sweep"]
BANK_LABEL = "S0 + S1 + H"


def _bank_inputs(root, port=None, ranker=None):
    """_e1own_inputs + выход casmi-e1fpnet-s1 (раскладка /kaggle/input/<slug>: S1 и лог) и casmi-e1rank-sweep
    (notebooks/<user>/<slug>: ranker_e1lite_v2.pkl, рядом приманка ranker_e1lite.pkl и отчёт)."""
    t = _e1own_inputs(root, port=port, ranker=ranker)
    k2 = t["inp"] / "casmi-e1fpnet-s1"
    (k2 / "S1").mkdir(parents=True)
    (k2 / "S1" / "fpnet_S1.pt").write_bytes(b"s1")
    (k2 / "train_S1.log").write_bytes(b"log")
    ks = t["inp"] / "notebooks" / "kratosyan" / "casmi-e1rank-sweep"
    ks.mkdir(parents=True)
    rk = dict(features=[f"f{i}" for i in range(94)], boosters=["t0", "t1", "t2"], kind="e1lite", lightgbm="4.6.0",
              rounds=800, cv={"all": {"mrr": 0.651}})
    with open(ks / "ranker_e1lite_v2.pkl", "wb") as f:
        pickle.dump(rk, f)
    with open(ks / "ranker_e1lite.pkl", "wb") as f:                     # приманка: не то имя
        pickle.dump(dict(rk, cv={"all": {"mrr": 0.1}}), f)
    (ks / "ranker_e1lite_v2.pkl.json").write_text("{}")
    return dict(t, k2=k2, ks=ks)


def _hash(nb, meta):
    return (hashlib.sha256(json.dumps(nb, ensure_ascii=False, indent=1).encode()).hexdigest(),
            hashlib.sha256(json.dumps(meta, indent=1).encode()).hexdigest())


@needs_src
@pytest.mark.parametrize("extra", [["--e1-bank", "S0"], ["--e1-bank", " S0 "], ["--e1-rank-kernel", "casmi-e1rank"],
                                   ["--e1-rank-kernel", "casmi-e1rank", "ranker_e1lite.pkl"],
                                   ["--e1-bank", "S0", "--e1-rank-kernel", "casmi-e1rank"]])
def test_e1_bank_rank_defaults_byte_identical(extra):
    """Банк из одного S0 и ранкер casmi-e1rank / ranker_e1lite.pkl, заданные явно, — побайтно та же сборка (m4, m4-pseudo,
    без --clean)."""
    for base in (M4, M4 + PSEUDO, C10 + ["--e1-own"]):
        assert _hash(*_build(base + extra)) == _hash(*_build(base)), (base, extra)


@pytest.mark.parametrize("flags,match", [
    (["--e1-bank", "S0,S1"], "только с --e1-own"), (["--e1-rank-kernel", "casmi-e1rank-sweep"], "только с --e1-own"),
    (["--no-e1", "--e1-bank", "S0,H"], "только с --e1-own"),
    (["--e1-own", "--e1-bank", "S1,S0"], "S0 первой"), (["--e1-own", "--e1-bank", "S0,S1,S1"], "S0 первой"),
    (["--e1-own", "--e1-bank", "S0,B"], "S0 первой"), (["--e1-own", "--e1-bank", ""], "S0 первой"),
    (["--e1-own", "--e1-rank-kernel", "casmi-x"], "неизвестно"),
    (["--e1-own", "--e1-rank-kernel", "kratosyan/casmi-e1rank-sweep"], "без '<user>/'"),
    (["--e1-own", "--e1-rank-kernel", "k", "r.json"], r"\*\.pkl"), (["--e1-own", "--e1-rank-kernel", "k", "../r.pkl"], "pkl"),
    (["--e1-own", "--e1-rank-kernel", "k", "/r.pkl"], "pkl"), (["--e1-own", "--e1-rank-kernel", "k", "*.pkl"], "шаблон"),
    (["--e1-own", "--e1-rank-kernel", "k", "a.pkl", "b"], r"KERNEL \[FILE\]"),
    (["--e1-own", "s0k", "casmi-e1rank", "--e1-rank-kernel", "casmi-e1rank-sweep"], "задаёт кернел ранкера"),
    (["--e2-depth", "6"], "не 6"), (["--e2-depth", "1"], "2…16"), (["--e2-depth", "17"], "2…16"),
])
def test_bank_depth_bad_flags(flags, match, capsys):
    with pytest.raises(SystemExit):
        pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + flags)
    assert re.search(match, capsys.readouterr().err), flags


def test_bank_spec_and_rank_args():
    """Имя → (кернел, файл): S0 и H — кернел слота S0 --e1-own, S1 — второй кернел --pc-e1 (без него — casmi-e1fpnet-s1);
    --e1-rank-kernel — второй кернел --e1-own и имя pickle (известное или явное); тот же кернел в --e1-own — можно."""
    def a(*flags):
        return pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + list(flags))
    x = a("--e1-own", *BANK3)
    assert x.e1_bank == ["S0", "S1", "H"] and pk.e1_bank_label(x) == BANK_LABEL
    assert pk.e1_bank_spec(x) == (("S0", "casmi-e1fpnet-hs0", "S0/fpnet_S0.pt"), ("S1", "casmi-e1fpnet-s1", "S1/fpnet_S1.pt"),
                                  ("H", "casmi-e1fpnet-hs0", "H/holdout_H.pt"))
    assert pk.e1_bank_kernels(x) == ["casmi-e1fpnet-hs0", "casmi-e1fpnet-s1"]
    x = a("--e1-own", "a", "b", "--pc-e1", "p0", "p1", "--e1-bank", "S0,H,S1")
    assert pk.e1_bank_spec(x) == (("S0", "a", "S0/fpnet_S0.pt"), ("H", "a", "H/holdout_H.pt"), ("S1", "p1", "S1/fpnet_S1.pt"))
    x = a("--e1-own")
    assert pk.e1_bank_spec(x) == (("S0", "casmi-e1fpnet-hs0", "S0/fpnet_S0.pt"),) and pk.e1_bank_label(x) is None
    assert x.e1_rank_file == "ranker_e1lite.pkl" and x.e2_depth is None
    x = a("--e1-own", *SWEEP)
    assert x.e1_own == ["casmi-e1fpnet-hs0", "casmi-e1rank-sweep"] and x.e1_rank_file == "ranker_e1lite_v2.pkl"
    x = a("--e1-own", "s0k", "casmi-e1rank-sweep", "--e1-rank-kernel", "casmi-e1rank-sweep", "v2/ranker_x.pkl")
    assert x.e1_own == ["s0k", "casmi-e1rank-sweep"] and x.e1_rank_file == "v2/ranker_x.pkl"
    assert pk.E1_BANK_FILES["S0"] == pk.E1_OWN_FILES[0] and pk.E1_BANK_FILES["S1"] == pk.PC_E1_MODELS[1]
    assert pk.E1_RANK_FILES[pk.E1_OWN_KERNELS[1]] == pk.E1_OWN_FILES[1]


def _cell_diff(a, b):
    """(удалённые, добавленные) строки ячейки a → b."""
    import difflib
    d = list(difflib.ndiff(a.splitlines(), b.splitlines()))
    return [ln[2:] for ln in d if ln.startswith("- ")], [ln[2:] for ln in d if ln.startswith("+ ")]


@needs_src
def test_m5_build():
    """m5 = m4 + банк S0+S1+H + глубина 7: датасеты и ядра — как у m4 (S1 уже подключён каналом PC-E1), чистота
    (allowlist, CLEAN_FORBIDDEN, check_e1_own), имена; банк меняет ровно ячейки E1-OWN / движка / описаний / титров,
    глубина — ровно ячейку Engine 2; тексты называют банк и источник глубины."""
    nb, meta = _build(M5)
    nb4, meta4 = _build(M4)
    nbb, metab = _build(M4 + BANK3)
    nbd, metad = _build(M4 + DEPTH7)
    assert meta == meta4 == metab == metad
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + E1K + ["kratosyan/casmi-e1rank"]
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)
    pk.check_e1_own(nb)
    code, code4, codeb, coded = _code(nb), _code(nb4), _code(nbb), _code(nbd)
    assert _name_errors(code) == [] and len(code) == len(code4) == len(codeb) == len(coded)
    eng = _index(nb, "ENG_FILES = {")
    bank_cells = {_index(nb, m) for m in (pk.CREDITS_MARK, "## 5. Engine 1:", pk.E1_OWN_MARK, E1_ENGINE_HEAD,
                                          "## 6. Main candidate lists")}
    cells = [c for c in nb["cells"]]
    diff = lambda x, y: {i for i, (p, q) in enumerate(zip(x["cells"], y["cells"])) if p != q}   # noqa: E731
    assert diff(nb, nbd) == bank_cells | {0} and diff(nb, nbb) == {eng, 0} and diff(nbb, nb4) == bank_cells | {0}
    assert diff(nbd, nb4) == {eng, 0} and len(cells) == len(nb4["cells"])
    # ячейка движка: ровно блок банка и строка описания
    e5, e4 = _cell(nb, E1_ENGINE_HEAD), _cell(nb4, E1_ENGINE_HEAD)
    assert e5.replace(pk.E1_BANK_ENGINE_NEW, pk.E1_BANK_ENGINE_OLD).replace(
        f"= our {BANK_LABEL} (logits averaged; no fallback)", "= our S0 only (no fallback)") == e4 == pk.E1_OWN_ENGINE
    # ячейка E1-OWN: убраны только строка проверки find-имён и печать, добавлен банк
    rm, add = _cell_diff(_cell(nb4, pk.E1_OWN_MARK), _cell(nb, pk.E1_OWN_MARK))
    assert len(rm) == 2 and rm[0].startswith("_clash = sorted({(_s, os.path.relpath(p, _e1_input(_s))) for _s in ") \
        and rm[1].startswith("print('E1-OWN: E1CODE'")
    assert _assign(_cell(nb, pk.E1_OWN_MARK), "E1_OWN_BANK") == (
        ("S0", "casmi-e1fpnet-hs0", "S0/fpnet_S0.pt"), ("S1", "casmi-e1fpnet-s1", "S1/fpnet_S1.pt"),
        ("H", "casmi-e1fpnet-hs0", "H/holdout_H.pt"))
    assert "for _n, _slug, _rel in E1_OWN_BANK:" in "\n".join(add) and "tuple(_b[1] for _b in E1_OWN_BANK)" in "\n".join(add)
    # Engine 2: глубина 7 в обоих GBM, остальное — m4
    s5, s4 = _eng_sources(nb), _eng_sources(nb4)
    for f in ("casmi_engine.py", "pv.py"):
        assert s5[f] == s4[f].replace(pk.E2_DEPTH_GBM, pk.E2_DEPTH_GBM.replace("max_depth=6", "max_depth=7")) != s4[f]
    assert s5["pv_fp.py"] == s4["pv_fp.py"]
    first = "".join(nb["cells"][0]["source"])
    for tx in ("FPNet bank = our S0/fpnet_S0.pt (casmi-e1fpnet-hs0) + S1/fpnet_S1.pt (casmi-e1fpnet-s1) + H/holdout_H.pt "
               "(casmi-e1fpnet-hs0), logits averaged: FPNet inference x3", "with our FPNets S0 + S1 + H\n  "
               "(`casmi-e1fpnet-hs0`, `casmi-e1fpnet-s1`; our training loop", "max_depth 7 instead of 6",
               "dmitriigluzdov/casmi-26-from-spectra-to-structures v51", "only the nofp ranker runs"):
        assert tx in first, tx
    assert "on our FPNets S0 + S1 + H and our ranker" in _cell(nb, pk.CREDITS_MARK)
    nobce = "(S1 trained without the BCE term, --w-bce 0: its raw logits are not anchored as probability logits"
    attr = pk.E2_DEPTH_ATTR.format(n=7)
    firstb, firstd = ("".join(x["cells"][0]["source"]) for x in (nbb, nbd))
    assert nobce in first and nobce in firstb and nobce not in firstd
    assert first.count(attr) == firstd.count(attr) == 1 and attr not in firstb
    assert first.index(attr) < first.index(pk.E2_DEPTH_ATTR_AT) and "ghazarosbarseghyan91 / evgendvorkin v14" in attr
    assert "Its FPNet bank averages our models S0 + S1 + H (`casmi-e1fpnet-hs0`, `casmi-e1fpnet-s1`;" in _cell(
        nb, "## 5. Engine 1:")
    assert f"our FPNets {BANK_LABEL} with averaged logits" in _cell(nb, "## 6. Main candidate lists")


@needs_src
def test_e1_bank_without_pc_e1_adds_s1_kernel():
    """Без --pc-e1 кернел S1 банка подключается сам (после ядер --e1-own); H — того же кернела, что S0."""
    nb, meta = _build(["--clean", "--e1-own", "--e2-nofp", "--e1-bank", "S0,S1"])
    assert meta["kernel_sources"] == ["kratosyan/casmi-e1fpnet-hs0", "kratosyan/casmi-e1rank", "kratosyan/casmi-e1fpnet-s1"]
    pk.check_clean(nb, meta, "kratosyan", e1_own=True)
    assert _name_errors(_code(nb)) == []
    nb, meta = _build(["--clean", "--e1-own", "--e2-nofp", "--e1-bank", "S0,H"])
    assert meta["kernel_sources"] == ["kratosyan/casmi-e1fpnet-hs0", "kratosyan/casmi-e1rank"]
    assert _assign(_cell(nb, pk.E1_OWN_MARK), "E1_OWN_BANK") == (("S0", "casmi-e1fpnet-hs0", "S0/fpnet_S0.pt"),
                                                                  ("H", "casmi-e1fpnet-hs0", "H/holdout_H.pt"))
    pk.check_e1_own(nb)


@needs_src
def test_e1_bank_no_bce_note():
    """Пометка о моделях без BCE (E1_BANK_NO_BCE: S1, --w-bce 0) — в заметке первой ячейки только у банка с S1; печать в
    ячейке движка — по именам банка во время работы (одна и та же для любого банка, сверяется AST-проверкой целиком)."""
    assert pk.E1_BANK_NO_BCE == ("S1",)
    for bank, has in (("S0,H", False), ("S0,S1", True), ("S0,S1,H", True)):
        nb = _build(M4 + ["--e1-bank", bank])[0]
        first = "".join(nb["cells"][0]["source"])
        assert ("(S1 trained without the BCE term, --w-bce 0:" in first) == has, bank
        assert "without the BCE term" not in first.replace("(S1 trained without the BCE term", ""), bank
        assert "_bnb = [_bnm for _bnm in E1_OWN_INFO['bank'] if _bnm in ('S1',)]" in _cell(nb, E1_ENGINE_HEAD)
    assert "BCE" not in "".join(_build(M4)[0]["cells"][0]["source"])


@needs_src
def test_e1_own_doc_names_custom_kernels():
    """Описание раздела 5 называет кернелы --e1-own как есть: со слагами по умолчанию — ровно E1_OWN_DOC, с другими
    (S0 foo-s0, ранкер foo-rank) — их слаги вместо casmi-e1fpnet-hs0 / casmi-e1rank; с банком — кернелы банка."""
    assert _cell(_build(M4)[0], "## 5. Engine 1:") == pk.E1_OWN_DOC
    custom = pk.E1_OWN_DOC.replace("(`casmi-e1fpnet-hs0`, our training", "(`foo-s0`, our training").replace(
        "(`casmi-e1rank`, trained", "(`foo-rank`, trained")
    assert custom.count("`foo-s0`") == custom.count("`foo-rank`") == 1
    for flags in (["--e1-own", "foo-s0", "foo-rank"], ["--e1-own", "foo-s0", "foo-rank", "--e1-rank-kernel", "foo-rank",
                                                       "r/ranker.pkl"]):
        doc = _cell(_build(flags)[0], "## 5. Engine 1:")
        assert doc == custom and "casmi-e1fpnet-hs0" not in doc and "casmi-e1rank" not in doc, flags
    doc = _cell(_build(["--e1-own", "foo-s0", "foo-rank", "--e1-bank", "S0,H"])[0], "## 5. Engine 1:")
    assert "Its FPNet bank averages our models S0 + H (`foo-s0`;\nour training loop" in doc
    assert "(`foo-rank`, trained" in doc
    assert "casmi-e1fpnet-hs0" not in doc and "casmi-e1rank" not in doc


@needs_src
@pytest.mark.parametrize("flags", [M5, M5 + PSEUDO, M5 + SWEEP, C10 + ["--e1-own"] + BANK3 + DEPTH7, C10 + DEPTH7,
                                   ["--e1-own", "--e1-bank", "S0,H"], M4 + ["--e1-bank", "S0,S1", "--fill-empty-ours"]])
def test_bank_depth_no_name_errors(flags):
    nb, meta = _build(flags)
    assert _name_errors(_code(nb)) == []
    if "--e1-own" in flags:
        pk.check_e1_own(nb)
    if "--clean" in flags:
        pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)


@needs_src
@pytest.mark.parametrize("cell,old,new", [
    ("engine", pk.E1_BANK_ASSIGN, "_bank = [_s0, '/kaggle/input/x/fpnet_0.pt']"),
    ("engine", pk.E1_BANK_CALL, "fpnet.ModelBank(_bank + ['/kaggle/input/x/fpnet_full1.pt'], device=dev)"),
    ("engine", pk.E1_BANK_CALL, "fpnet.ModelBank([_s0], device=dev)"),
    ("engine", "_tb = time.time()\n", "_bank = _bank[:1]\n_tb = time.time()\n"),
    ("engine", "for _p, (_n, _k, _f) in zip(_bank, E1_OWN_BANK)), \\", "for _p, (_n, _k, _f) in zip(_bank, E1_OWN_BANK)) or 1, \\"),
    ("engine", "_bv.models = [_bm]\n", "_bv.models = [_bm]; bank = _bv\n"),
    ("ice", "del E, bank;", "_bank = []; del E, bank;"),
    ("merge", "def merge(base,", "E1_OWN_BANK = ()\ndef merge(base,"),
])
def test_e1_bank_check_rejects(cell, old, new):
    """check_e1_own на банке: ModelBank — только (_bank) и только в ячейке движка, _bank — ровно E1_BANK_ASSIGN (пути из
    E1_OWN_INFO['bank']) рядом с проверками, E1_OWN_BANK — только в ячейке E1-OWN (значение сверяет сама ячейка:
    test_e1_bank_cell_asserts, test_e1_bank_engine_asserts)."""
    nb, meta = _build(M5)
    pk.check_e1_own(nb)
    marker = {"engine": E1_ENGINE_HEAD, "ice": "ICE_SCORES, ice_stats = {}", "merge": "def promote(base, base_keys"}[cell]
    c = next(c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"]))
    s = "".join(c["source"])
    assert s.count(old) == 1, old
    c["source"] = s.replace(old, new).splitlines(keepends=True)
    with pytest.raises(ValueError, match="--e1-own"):
        pk.check_e1_own(nb)
    with pytest.raises(ValueError):
        pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)


@needs_src
def test_e1_own_default_rejects_bank_names():
    """Сборка с банком из одного S0: _bank / E1_OWN_BANK в коде ячеек — ошибка (их не должно быть)."""
    nb = _build(M4)[0]
    c = next(c for c in nb["cells"] if c["cell_type"] == "code" and "def promote(base, base_keys" in "".join(c["source"]))
    c["source"] = ["_bank = []\n"] + c["source"]
    with pytest.raises(ValueError, match="--e1-own"):
        pk.check_e1_own(nb)


@needs_src
def test_e1_bank_cell_on_fake_dir(tmp_path):
    """Ячейка E1-OWN с банком S0+S1+H: каждая модель — ровно свой файл выхода нашего кернела (H — не S0 и не ckpt_H_last,
    S1 — из casmi-e1fpnet-s1), sha256 в E1_OWN_INFO['bank'] (S0 — тот же, что E1_OWN_INFO['s0']); уходит в run_manifest."""
    nb = _build(M5)[0]
    t = _bank_inputs(tmp_path)
    g = _run_e1own_cell(nb, t, tmp_path / "working")
    info = g["E1_OWN_INFO"]
    sha = lambda b: hashlib.sha256(b).hexdigest()                       # noqa: E731
    assert info["bank"] == {
        "S0": dict(kernel="casmi-e1fpnet-hs0", file="S0/fpnet_S0.pt", path=str(t["k0"] / "S0" / "fpnet_S0.pt"), sha256=sha(b"s0")),
        "S1": dict(kernel="casmi-e1fpnet-s1", file="S1/fpnet_S1.pt", path=str(t["k2"] / "S1" / "fpnet_S1.pt"), sha256=sha(b"s1")),
        "H": dict(kernel="casmi-e1fpnet-hs0", file="H/holdout_H.pt", path=str(t["k0"] / "H" / "holdout_H.pt"), sha256=sha(b"h"))}
    assert info["s0"] == info["bank"]["S0"] and list(info["bank"]) == ["S0", "S1", "H"]
    assert info["ranker"]["kernel"] == "casmi-e1rank" and info["ranker"]["cv_mrr"] == 0.635
    json.dumps(info)


@needs_src
@pytest.mark.parametrize("breakage,match", [
    ("no_h", "модель банка"), ("dup_s1", "модель банка"), ("same_file", "без повторов"), ("no_s1_kernel", "не подключён"),
    ("clash_s1", "find"), ("whl_s1", "find"), ("full1_in_s1", "файлы весов"),
])
def test_e1_bank_cell_asserts(breakage, match, tmp_path):
    """Громкие assert ячейки E1-OWN на банке (вне try): нет модели, две, один файл дважды, кернел не подключён,
    find-имена или колесо во выходе кернела банка, чужие веса во входах."""
    import shutil
    nb = _build(M5)[0]
    t = _bank_inputs(tmp_path)
    if breakage == "no_h":
        (t["k0"] / "H" / "holdout_H.pt").unlink()
    elif breakage == "dup_s1":
        (t["k2"] / "old" / "S1").mkdir(parents=True)
        (t["k2"] / "old" / "S1" / "fpnet_S1.pt").write_bytes(b"s1-old")
    elif breakage == "same_file":
        (t["k2"] / "S1" / "fpnet_S1.pt").write_bytes(b"s0")
    elif breakage == "no_s1_kernel":
        shutil.rmtree(t["k2"])
    elif breakage == "clash_s1":
        (t["k2"] / "pool_lsid.npy").write_bytes(b"x")
    elif breakage == "whl_s1":
        (t["k2"] / "rdkit-2026.3.3-cp312-x.whl").write_bytes(b"x")
    elif breakage == "full1_in_s1":
        (t["k2"] / "fpnet_full1.pt").write_bytes(b"w")
    with pytest.raises(AssertionError, match=match):
        _run_e1own_cell(nb, t, tmp_path / "working")


@needs_src
def test_e1_bank_cells_end_to_end(tmp_path):
    """Ячейки E1-OWN, кода движка, движка и BASE сборки m5 на игрушечном мире: банк — три крошечные FPNet (S0, S1, H),
    ModelBank из трёх моделей, замер цены банка в логе и E1_OWN_INFO['bank_timing'], BASE как у m4."""
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("rdkit")
    r, out, t, w = _e1own_world(tmp_path, M5)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert out["n_err"] == 0 and out["n_pp"] == 2 and sorted(out["base"]) == ["m2", "m7"]
    for sid in (2, 7):
        smis, keys, lib_max, scs, forms = out["base"][f"m{sid}"]
        assert smis and len(smis) == len(keys) == len(scs) == len(forms) <= 60 and w["st"].loc[sid, "key"] in keys
        assert all(np.isfinite(scs))
    info = out["info"]
    assert list(info["bank"]) == ["S0", "S1", "H"] and info["bank"]["S1"]["path"] == str(t["k2"] / "S1" / "fpnet_S1.pt")
    assert info["bank"]["H"]["path"] == str(t["k0"] / "H" / "holdout_H.pt") and info["nbits"] == len(w["bits"])
    bt = info["bank_timing"]
    assert bt["n_models"] == 3 and bt["load_s"] >= 0 and bt["molecule_s"] > 0
    assert "engine FP bank: our S0 + S1 + H" in r.stdout and "E1-OWN: FPNet bank of 3 models on cpu (inference x3" in r.stdout
    za = bt["mean_abs_logit"]                                          # шкала логитов: каждая модель и их среднее
    assert list(za) == ["S0", "S1", "H", "mean"] and all(np.isfinite(v) and v > 0 for v in za.values())
    assert len({za["S0"], za["S1"], za["H"]}) == 3 and za["mean"] <= (za["S0"] + za["S1"] + za["H"]) / 3 + 1e-3
    assert f"E1-OWN: mean |logit| per bank model and of their average (synthetic molecule): {za}" in r.stdout
    assert "E1-OWN: note: bank models trained without BCE (--w-bce 0): ['S1'] - their raw logits" in r.stdout
    assert out["leaked"] == []                                         # копий банка нет: del E, bank освобождает GPU
    assert "| bank S0 + S1 + H | ranker" in r.stdout


@needs_src
@pytest.mark.parametrize("case,match", [("nbits", "банк не под пул"), ("foreign", "не из наших кернелов")])
def test_e1_bank_engine_asserts(case, match, tmp_path):
    """Ячейка движка с банком: модель другой ширины, чем пул, — assert до первой молекулы (а не torch.stack внутри
    Engine.run); путь модели не из её кернела (подменён после ячейки E1-OWN) — assert."""
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("rdkit")
    if case == "nbits":
        r, out, t, w = _e1own_world(tmp_path, M5, nbits={"H": 5})
    else:
        between = ("import shutil as _sh\n_x = os.path.join(POOL_DIR, 'holdout_H.pt')\n"
                   "_sh.copy(E1_OWN_INFO['bank']['H']['path'], _x)\nE1_OWN_INFO['bank']['H']['path'] = _x\n")
        r, out, t, w = _e1own_world(tmp_path, M5, between=between)
    assert r.returncode != 0 and match in r.stderr, (r.stdout[-2000:], r.stderr[-3000:])


@needs_src
def test_e1_rank_kernel_sweep(tmp_path):
    """--e1-rank-kernel casmi-e1rank-sweep: ядро вместо casmi-e1rank, ячейка ищет ровно ranker_e1lite_v2.pkl (приманка
    ranker_e1lite.pkl рядом не берётся; два v2 — assert), тексты называют кернел и файл; остальное — m4."""
    nb, meta = _build(M4 + SWEEP)
    nb4, meta4 = _build(M4)
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + E1K + ["kratosyan/casmi-e1rank-sweep"]
    assert dict(meta, kernel_sources=None) == dict(meta4, kernel_sources=None)
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)
    cell = _cell(nb, pk.E1_OWN_MARK)
    assert _assign(cell, "E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE") == (
        ("casmi-e1fpnet-hs0", "casmi-e1rank-sweep"), ("S0/fpnet_S0.pt", "ranker_e1lite_v2.pkl"), pk.PC_E1_CODE)
    rm, add = _cell_diff(_cell(nb4, pk.E1_OWN_MARK), cell)
    assert len(rm) == len(add) == 1 and rm[0].startswith("E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE = ")
    diff = {i for i, (p, q) in enumerate(zip(nb["cells"], nb4["cells"])) if p != q}
    assert diff == {0, _index(nb, "## 5. Engine 1:"), _index(nb, pk.E1_OWN_MARK)}
    assert "(`casmi-e1rank-sweep`, trained" in _cell(nb, "## 5. Engine 1:") and "`casmi-e1rank`" not in _cell(nb, "## 5. Engine 1:")
    first = "".join(nb["cells"][0]["source"])
    assert "(ranker_e1lite_v2.pkl, casmi-e1rank-sweep)" in first and "(`casmi-e1rank-sweep`, trained" in first
    assert "casmi-e1rank)" not in first and "`casmi-e1rank`" not in first
    t = _bank_inputs(tmp_path / "a")
    g = _run_e1own_cell(nb, t, tmp_path / "a" / "working")
    assert g["E1_OWN_INFO"]["ranker"] == dict(
        kernel="casmi-e1rank-sweep", file="ranker_e1lite_v2.pkl", path=str(t["ks"] / "ranker_e1lite_v2.pkl"),
        sha256=hashlib.sha256((t["ks"] / "ranker_e1lite_v2.pkl").read_bytes()).hexdigest(), n_boosters=3, rounds=800,
        lightgbm="4.6.0", cv_mrr=0.651)
    t = _bank_inputs(tmp_path / "b")
    (t["ks"] / "v2b").mkdir()
    (t["ks"] / "v2b" / "ranker_e1lite_v2.pkl").write_bytes((t["ks"] / "ranker_e1lite_v2.pkl").read_bytes())
    with pytest.raises(AssertionError, match="файл"):
        _run_e1own_cell(nb, t, tmp_path / "b" / "working")
    nb2 = _build(M4 + ["--e1-rank-kernel", "casmi-e1rank-sweep", "v2/ranker_e1lite_v2.pkl"])[0]
    assert _assign(_cell(nb2, pk.E1_OWN_MARK), "E1_OWN_KERNELS, E1_OWN_FILES, E1_OWN_CODE")[1] == (
        "S0/fpnet_S0.pt", "v2/ranker_e1lite_v2.pkl")
    t = _bank_inputs(tmp_path / "c")
    with pytest.raises(AssertionError, match="файл"):                 # v2 лежит в корне выхода, а не в v2/
        _run_e1own_cell(nb2, t, tmp_path / "c" / "working")


def _class_value(src, cls, attr):
    """Значение литерала атрибута класса cls верхнего уровня исходника src."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for b in n.body:
                if isinstance(b, ast.Assign) and ast.unparse(b.targets[0]) == attr:
                    return eval(compile(ast.Expression(b.value), "<gbm>", "eval"))
    raise KeyError((cls, attr))


@needs_src
@pytest.mark.parametrize("base", [M4, C10, M3R])
def test_e2_depth_literals(base):
    """--e2-depth 7: max_depth 7 в RANK.GBM (casmi_engine.py) и CFG.GBM (pv.py), прочие параметры GBM и все остальные
    исходники Engine 2 — как без флага; в eng_runner — assert и печать; меняются только ячейка Engine 2 и заметка."""
    nb, meta = _build(base + DEPTH7)
    nb0, meta0 = _build(base)
    assert meta == meta0
    s, s0 = _eng_sources(nb), _eng_sources(nb0)
    for f, cls in (("casmi_engine.py", "RANK"), ("pv.py", "CFG")):
        g, g0 = _class_value(s[f], cls, "GBM"), _class_value(s0[f], cls, "GBM")
        assert g0["max_depth"] == 6 and g == dict(g0, max_depth=7)
        assert s[f] == s0[f].replace(pk.E2_DEPTH_GBM, pk.E2_DEPTH_GBM.replace("max_depth=6", "max_depth=7"))
    assert s["pv_fp.py"] == s0["pv_fp.py"]
    rm, add = _cell_diff(s0["eng_runner.py"], s["eng_runner.py"])
    assert rm == [] and add == [pk.E2_DEPTH_RUNNER_CHECK.format(n=7).rstrip("\n")] + pk.E2_DEPTH_DONE_PRINT.rstrip(
        "\n").split("\n")
    for v in s.values():
        compile(v, "<eng>", "exec")
    diff = {i for i, (p, q) in enumerate(zip(nb["cells"], nb0["cells"])) if p != q}
    assert diff == {0, _index(nb, "ENG_FILES = {")} and len(nb["cells"]) == len(nb0["cells"])
    assert "max_depth 7 instead of 6" in "".join(nb["cells"][0]["source"])
    has_attr = "## Attribution" in "".join(nb0["cells"][0]["source"])
    assert has_attr == ("--clean" in base)
    assert "".join(nb["cells"][0]["source"]).count(pk.E2_DEPTH_ATTR.format(n=7)) == has_attr
    assert ("only the nofp ranker runs" in "".join(nb["cells"][0]["source"])) == ("--e2-nofp" in base)
    assert _name_errors(_code(nb)) == []


@needs_src
@pytest.mark.parametrize("patched", [True, False])
def test_e2_depth_runner_check(patched, tmp_path):
    """eng_runner сборки m5 на заглушке casmi_engine (классы RANK / CFG — из встроенных исходников): с глубиной 7 —
    отрабатывает и печатает глубину в конце stdout; с классами E006 (6) — assert до E.main."""
    nb = _build(M4 + DEPTH7)[0]
    s = _eng_sources(nb)
    src0 = _eng_sources(_build(M4)[0]) if not patched else s
    tree_e, tree_p = ast.parse(src0["casmi_engine.py"]), ast.parse(src0["pv.py"])
    rank = next(ast.get_source_segment(src0["casmi_engine.py"], n) for n in tree_e.body
                if isinstance(n, ast.ClassDef) and n.name == "RANK")
    cfg = next(ast.get_source_segment(src0["pv.py"], n) for n in tree_p.body if isinstance(n, ast.ClassDef) and n.name == "CFG")
    d = tmp_path / "eng"
    d.mkdir()
    (d / "casmi_engine.py").write_text(
        rank + "\n" + cfg + "\nPOOL = {'smiles': []}\ndef find(n):\n    return n\ndef canon_key(s):\n    return s\n"
        "def main(*a, **k):\n    print('MAIN', RANK.GBM['max_depth'], CFG.GBM['max_depth'])\n    return {}, [], {'ours': {}}\n")
    (d / "eng_runner.py").write_text(s["eng_runner.py"])
    out = tmp_path / "lists.json"
    r = subprocess.run([sys.executable, str(d / "eng_runner.py"), "t", "tr", "ss", str(out)], capture_output=True, text=True,
                       timeout=120, cwd=str(d))
    if patched:
        assert r.returncode == 0, r.stderr[-2000:]
        assert r.stdout.rstrip().splitlines()[-1] == ("E2-DEPTH (kratosyan): HGB max_depth 7 (RANK.GBM, nofp ranker) / 7 "
                                                      "(CFG.GBM, pv ranker); E006: 6")
        assert "MAIN 7 7" in r.stdout and json.load(open(out)) == {}
    else:
        assert r.returncode != 0 and "E2-DEPTH" in r.stderr and "MAIN" not in r.stdout and not out.exists()


@needs_src
@pytest.mark.parametrize("flags,slug,out", [(M5, "casmi26-clean-m5", "clean_m5_kernel"),
                                            (M5 + PSEUDO, "casmi26-clean-m5-pseudo", "clean_m5_pseudo"),
                                            (M5A, "casmi26-clean-m5a", "clean_m5a_kernel"),
                                            (M5A + PSEUDO, "casmi26-clean-m5a-pseudo", "clean_m5a_pseudo"),
                                            (M5B, "casmi26-clean-m5b", "clean_m5b_kernel"),
                                            (M5B + PSEUDO, "casmi26-clean-m5b-pseudo", "clean_m5b_pseudo")])
def test_m5_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m5* (m5, m5a — только глубина, m5b — только банк; с псевдо) совпадают со свежей
    сборкой побайтно."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


# ---- --e2-own-fp (WP8, m6): Engine 2 на наших FPNet и строках ранкеров ----------------------------------------------
M6 = ["--e2-own-fp" if f == "--e2-nofp" else f for f in M5A] + ["--pairtail"]   # clean_m6_kernel: m5a, E2 на наших
M6A = [f for f in M6 if f != "--pairtail"]                                     # clean_m6a_kernel: m6 без PairTail
# отправленный m6 (17.10) собран без глубины 7 (m5a 0.389 — глубину не берём): m4 + E2 на наших + PairTail
M6_SHIPPED = ["--e2-own-fp" if f == "--e2-nofp" else f for f in M4] + ["--pairtail"]
E2OWN_K = ["kratosyan/casmi-pvfp-train", "kratosyan/casmi-e2rows-lib"]
# полное расписание у сокомандника + строки на casmi-pvfp-long-hold0 (будущий кернел строк; с casmi-e2rows-lib — ошибка)
E2OWN_LONG = ["--e2-own-fp", "kartu72/casmi-pvfp-long", "casmi-e2rows-long"]
E2OWN_LONG_K = ("kartu72/casmi-pvfp-long", "kratosyan/casmi-e2rows-long")


def _m6_flags(e2own=("--e2-own-fp",), pairtail=True):
    """M6 с другими значениями --e2-own-fp (и без PairTail)."""
    out = [f for f in M5A if f != "--e2-nofp"] + list(e2own)
    return out + (["--pairtail"] if pairtail else [])


def _e2rows_merge(out, root, n_groups=4, rows=5):
    """Настоящий выход casmi.e2rows.merge (три файла строк + e2rows_groups.parquet) на крошечной части с FP."""
    from casmi import e2rows
    parts = root / "e2rows_parts"
    parts.mkdir(parents=True)
    rng = np.random.default_rng(0)
    G = np.repeat(np.arange(n_groups), rows).astype(np.int64)
    n = len(G)
    arr = dict(G=G, Y=np.tile([1] + [0] * (rows - 1), n_groups).astype(np.int8), S=(G % 2).astype(np.int8),
               Q=np.zeros(n, np.int8), C=np.arange(n, dtype=np.int32))
    for k in e2rows.STORED:
        arr[k] = rng.random((n, e2rows.BLOCK_WIDTH[k.replace("_fp", "").replace("_nofp", "")])).astype(np.float32)
    np.savez(parts / "e2rows_s0_p000.npz", has_fp=np.bool_(True), **arr)
    pd.DataFrame(dict(gid=np.arange(n_groups), qid=np.arange(n_groups) // 2, cls=1 + np.arange(n_groups) % 2,
                      mode="np", src_lib="gnps", n_pos=1, n_cand=rows, rr_lib=0.5, lib_truth=0.0, ana_truth=False,
                      rr_fp=0.5, n_member_v14_mismatch=0)).to_parquet(parts / "e2rows_s0_p000.groups.parquet",
                                                                      index=False)
    summ = e2rows.merge([str(parts / "e2rows_s*_p*.npz")], out)
    (out / "e2rows_summary.json").write_text(json.dumps(summ))
    import shutil
    shutil.rmtree(parts)
    return summ


def _e2rows_inputs(family="ours", shards=3):
    """e2rows_inputs.json кернела сборки строк (MERGE_BODY prepare_kaggle_e2rows.py): по шарду — fp, fp_fold и models
    (справка casmi.e2rows.load_models: имена holdout-FPNet fp_*_<семейство>_h0.pt)."""
    hold = "casmi-pvfp-long-hold0" if family == "long" else "casmi-pvfp-hold0"
    return {f"e2rows_s{k}.json": dict(fp=True, fp_fold=0, done=800, models=dict(nbits=6930, n_single=1, n_merged=1, models=[
        dict(path=f"/kaggle/input/notebooks/kartu72/{hold}/fp_{m}_{family}_h0.pt", name=f"fp_{m}_{family}_h0.pt",
             holdout_fold=0, holdout_source="meta", merged=m == "merged") for m in ("single", "merged")]))
            for k in range(shards)}


def _e2own_inputs(root, fp_slug="casmi-pvfp-train", models=None, rows_slug="casmi-e2rows-lib", rows_family=None):
    """/kaggle/input для ячейки E2-OWN-FP: выход кернела FPNet (раскладка notebooks/<owner>/<slug>: модели, логи,
    pvfp_summary.json, служебные файлы Kaggle), выход кернела строк (/kaggle/input/<slug>: настоящий выход e2rows.merge,
    сводка, e2rows_inputs.json семейства FPNet рантайма), данные."""
    inp = root / "input"
    fpd = inp / "notebooks" / ("kartu72" if "long" in fp_slug else "kratosyan") / fp_slug
    fpd.mkdir(parents=True)
    for m in models or pk.e2own_models(fp_slug):
        (fpd / m).write_bytes(m.encode())
        (fpd / m.replace(".pt", ".log")).write_text("VAL step 11999 bce 0.1 hardneg-top1 0.471  <- best\n")
    (fpd / "pvfp_summary.json").write_text(json.dumps({"fp_single_ours": {"best_hardneg_top1": 0.471}}))
    (fpd / "__notebook__.ipynb").write_text("{}")
    (fpd / "__results___files").mkdir()
    (fpd / "__results___files" / "a.png").write_bytes(b"x")
    rwd = inp / rows_slug
    rwd.mkdir(parents=True)
    _e2rows_merge(rwd, root)
    (rwd / "e2rows_inputs.json").write_text(json.dumps(_e2rows_inputs(rows_family or pk.e2own_family(fp_slug))))
    (rwd / "custom.css").write_text("")
    for d in ("prvsiyan/coconut-casmi26-candidates", "sergiomalv/casmi-chebi-lmsd-structures"):
        (inp / "datasets" / d).mkdir(parents=True)
    return dict(inp=inp, fpd=fpd, rwd=rwd)


def _run_e2own_cell(nb, t, work):
    """Ячейка E2-OWN-FP в этом процессе на поддельном /kaggle/input (глобальные имена — как после настройки E006)."""
    work.mkdir(exist_ok=True)
    src = _cell(nb, pk.E2OWN_MARK).replace("/kaggle/input", str(t["inp"])).replace("/kaggle/working", str(work))
    g = {"os": os, "glob": glob, "json": json, "time": time, "T0": time.time(),
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}
    exec(compile(src, "e2own", "exec"), g)
    return g


def test_e2own_rows_contract():
    """Имена, ширины, массивы и блоки строк, которые ждёт ячейка E2-OWN-FP, — ровно то, что пишет casmi.e2rows.merge."""
    from casmi import e2rows
    spec = {k: (name, w, keys, blocks) for k, name, w, keys, blocks in pk.E2OWN_ROWS}
    assert {k: v[0] for k, v in spec.items()} == {"rank_train": e2rows.RANK_TRAIN, "nofp": e2rows.NOFP,
                                                  "pair": e2rows.FPPAIR}
    for k, blocks in (("rank_train", e2rows.PV_BLOCKS), ("nofp", e2rows.NOFP_BLOCKS), ("pair", e2rows.PAIR_BLOCKS)):
        assert spec[k][1] == sum(e2rows.BLOCK_WIDTH[b] for b in blocks), k
        assert spec[k][3] == (None if k == "rank_train" else tuple(blocks)), k
    assert (spec["rank_train"][1], spec["pair"][1], spec["nofp"][1]) == (31, 39, 51)   # как строки prvsiyan / megayak
    for name in (e2rows.RANK_TRAIN, e2rows.FPPAIR, e2rows.NOFP):          # ни одно имя не в CLEAN_FORBIDDEN / find-именах
        assert not any(t in name for t in pk.CLEAN_FORBIDDEN + pk.E2OWN_FORBIDDEN) and name not in pk.e2own_find_names()
    assert pk.e2own_rows(False) == tuple(r for r in pk.E2OWN_ROWS if r[0] != "pair") and pk.e2own_rows(True) == pk.E2OWN_ROWS


def test_e2own_models_and_refs():
    """Имена FPNet по кернелу (полное расписание casmi-pvfp-long* — *_long.pt), ссылки kernel_sources (слаг — наш,
    '<owner>/<слаг>' — как есть), значения по умолчанию."""
    def a(*flags):
        return pk.parse_args(["--user", "kratosyan", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"]
                             + list(flags))
    assert a("--e2-own-fp").e2_own_fp == list(pk.E2OWN_KERNELS) == ["casmi-pvfp-train", "casmi-e2rows-lib"]
    assert pk.e2own_refs(a("--e2-own-fp")) == tuple(E2OWN_K)
    assert pk.e2own_refs(a(*E2OWN_LONG)) == E2OWN_LONG_K
    for k, want in (("casmi-pvfp-train", "ours"), ("kartu72/casmi-pvfp-long", "long"), ("casmi-pvfp-long", "long"),
                    ("kratosyan/casmi-pvfp-long2", "long"), ("my-pvfp", "ours")):
        assert pk.e2own_models(k) == pk.E2OWN_MODELS[want] and pk.e2own_family(k) == want, k
    assert pk.E2OWN_MODELS == {"ours": ("fp_single_ours.pt", "fp_merged_ours.pt"),
                               "long": ("fp_single_long.pt", "fp_merged_long.pt")}
    assert a().e2_own_fp is None
    # семейства известных кернелов строк и имена holdout-FPNet (casmi.e2rows: fp_*_h<K>.pt кернелов hold<K>)
    assert pk.E2OWN_ROWS_FAMILY == {"casmi-e2rows-lib": "ours", "casmi-e2rows": "ours"}
    for name, fam in (("fp_single_ours_h0.pt", "ours"), ("fp_merged_long_h0.pt", "long"), ("fp_merged_ours_h12.pt", "ours")):
        assert re.fullmatch(pk.E2OWN_HOLD_RE, name).group(2) == fam
    for name in ("fp_single_ours.pt", "fp_single_s2_h0.pt", "interim_fp_single_long_h0.pt", "fp_single_long_h0.pt.tmp"):
        assert not re.fullmatch(pk.E2OWN_HOLD_RE, name), name
    # allowlist выходов: свои FPNet, логи, interim, сводка, wandb; строки — три файла merge и справка; служебные Kaggle
    fp, rows = pk.e2own_allowed("ours")
    assert set(fp) == {"fp_single_ours.pt", "fp_merged_ours.pt", "fp_single_ours.log", "fp_merged_ours.log",
                       "interim_fp_single_ours.pt", "interim_fp_merged_ours.pt", "pvfp_summary.json", "wandb/*", "__*",
                       "custom.css"}
    assert set(rows) == {"rank_train_ours.npz", "sim_rank_rows_nofp_ours.npz", "e2_pair_rows_ours.npz",
                         "e2rows_inputs.json", "e2rows_summary.json", "e2rows_groups.parquet", "__*", "custom.css"}
    assert "fp_single_long.pt" in pk.e2own_allowed("long")[0] and "fp_single_ours.pt" not in pk.e2own_allowed("long")[0]
    for pats in pk.e2own_allowed("ours") + pk.e2own_allowed("long"):   # ни одно find-имя не проходит allowlist
        for name in pk.e2own_find_names() + ("rdkit-2026.3.3-cp312.whl",):
            assert not any(fnmatch.fnmatchcase(name, p) for p in pats), name


@pytest.mark.parametrize("flags,match", [
    (["--e2-own-fp", "--e2-nofp"], "--e2-own-fp и --e2-nofp"), (["--e2-own-fp", "k0"], "FP_KERNEL ROWS_KERNEL"),
    (["--e2-own-fp", "a", "b", "c"], "FP_KERNEL ROWS_KERNEL"), (["--e2-own-fp", "a/b/c", "r"], "FP_KERNEL ROWS_KERNEL"),
    (["--e2-own-fp", "/a", "r"], "FP_KERNEL ROWS_KERNEL"), (["--e2-own-fp", "a", "r*"], "FP_KERNEL ROWS_KERNEL"),
    (["--e2-own-fp", "casmi-pvfp-hold0", "r"], "holdout"), (["--e2-own-fp", "kartu72/casmi-pvfp-long-hold0", "r"], "holdout"),
    (["--clean", "--e1-own", "--e2-nofp", "--pairtail"], "--pairtail без --e2-own-fp"),
    (["--clean", "--e1-own", "--pairtail"], "--e2-nofp или --e2-own-fp"),
    # чужие владельцы (не опечатка оператора, а чужие FPNet / строки) — и с --clean, и без
    (["--e2-own-fp", "prvsiyan/some-public-kernel", "megayak/casmi26-sim-rows-kernel"], "владельцы ['megayak', 'prvsiyan'] не из команды"),
    (["--clean", "--e1-own", "--e2-own-fp", "prvsiyan/casmi-pvfp-train", "casmi-e2rows-lib"], "владельцы ['prvsiyan']"),
    (["--e2-own-fp", "casmi-pvfp-train", "megayak/casmi-e2rows-lib"], "владельцы ['megayak']"),
    # FPNet полного расписания со строками на holdout-FPNet 110 мин (casmi-e2rows-lib) — разный масштаб FP-колонок
    (["--e2-own-fp", "kartu72/casmi-pvfp-long", "casmi-e2rows-lib"], "семейства 'ours'"),
    (["--e2-own-fp", "casmi-pvfp-long", "kartu72/casmi-e2rows"], "семейства 'ours'"),
])
def test_e2own_bad_flags(flags, match, capsys):
    with pytest.raises(SystemExit):
        pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + flags)
    assert re.search(re.escape(match), capsys.readouterr().err), flags


def test_e2own_good_flags():
    """--pairtail в чистой сборке — только с --e2-own-fp; --e2-own-fp годится и для --no-e1, и без --clean; владельцы —
    --user и сокомандники; FPNet полного расписания — со строками неизвестного семейства (проверит ячейка)."""
    for flags in (["--clean", "--e1-own", "--e2-own-fp", "--pairtail"], ["--clean", "--no-e1", "--e2-own-fp"],
                  ["--e2-own-fp", "--pairtail"], E2OWN_LONG, ["--e2-own-fp", "kartu72/casmi-pvfp-long", "u/casmi-e2rows-long"],
                  ["--e2-own-fp", "boyjayy/casmi-pvfp-train", "kartu72/casmi-e2rows-lib"],
                  ["--e2-own-fp", "kratosyan/casmi-pvfp-train", "u/casmi-e2rows-lib"]):
        pk.parse_args(["--user", "u", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + flags)


@needs_src
def test_m6_build():
    """m6 = m5a, где --e2-nofp заменён на --e2-own-fp (+ --pairtail): датасеты — m5a без строк megayak, ядра — m5a + наши
    FPNet и строки; чистота (allowlist, CLEAN_FORBIDDEN + E2OWN_FORBIDDEN, check_e1_own, check_e2_own_fp); встроенные
    исходники Engine 2 — E006 + глубина 7 + ровно правки E2-OWN-FP; новая ячейка E2-OWN-FP перед Engine 2; прочие ячейки
    отличаются от m5a только заметкой, титрами, описанием Engine 2, ячейкой Engine 2 и run_manifest."""
    nb, meta = _build(M6)
    nb5, meta5 = _build(M5A)
    assert meta["dataset_sources"] == [d for d in meta5["dataset_sources"] if d != pk.E2OWN_MEGAYAK]
    assert pk.E2OWN_MEGAYAK in meta5["dataset_sources"] and not set(pk.E2OWN_DROP) & set(meta["dataset_sources"])
    assert meta["kernel_sources"] == meta5["kernel_sources"] + E2OWN_K
    assert {k: v for k, v in meta.items() if k not in ("dataset_sources", "kernel_sources", "id", "title", "code_file")} \
        == {k: v for k, v in meta5.items() if k not in ("dataset_sources", "kernel_sources", "id", "title", "code_file")}
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True, e2_own_fp=tuple(E2OWN_K))
    pk.check_e2_own_fp(nb, E2OWN_K)
    pk.check_e1_own(nb)
    for s in _code_and_literals(nb):
        for t in pk.CLEAN_FORBIDDEN + pk.E2OWN_FORBIDDEN:
            assert t in pk.PC_E1_TOKENS or t not in s, t
    code = _code(nb)
    assert _name_errors(code) == []
    # ячейки: m6 = m5a + ячейка E2-OWN-FP перед Engine 2 (после неё — проверка ChEBI sergiomalv и Engine 2)
    i_own, i_eng = _index(nb, pk.E2OWN_MARK), _index(nb, "ENG_FILES = {")
    assert i_own < _index(nb, "BIO-SRC (kratosyan)") < i_eng
    cells6 = [c for i, c in enumerate(nb["cells"]) if i != i_own]
    assert len(cells6) == len(nb5["cells"])
    diff = {i for i, (p, q) in enumerate(zip(cells6, nb5["cells"])) if p != q}
    want = {0, _index(nb5, pk.CREDITS_MARK), _index(nb5, "'''## 3. Engine 2:"), _index(nb5, "ENG_FILES = {"),
            _index(nb5, pk.PC_OURS_MANIFEST_AT)}
    assert diff == want, (diff, want)
    assert _cell(nb, pk.PC_OURS_MANIFEST_AT) == _cell(nb5, pk.PC_OURS_MANIFEST_AT).replace(
        pk.PC_E1_MANIFEST_ADD, pk.PC_E1_MANIFEST_ADD + pk.E2OWN_MANIFEST_ADD)
    # встроенные исходники: E006 + глубина 7 (сборка только с --e2-depth 7) + правки E2-OWN-FP
    s6, sd = _eng_sources(nb), _eng_sources(_build(DEPTH7)[0])
    assert s6["casmi_engine.py"] == _apply(sd["casmi_engine.py"], pk.E2OWN_ENGINE)
    fp_new = pk.E2OWN_RUNNER_FP_NEW.replace("__NAMES__", repr(list(pk.E2OWN_MODELS["ours"])))
    assert s6["eng_runner.py"] == _apply(sd["eng_runner.py"], [(pk.E2OWN_RUNNER_FP_OLD, fp_new), pk.E2OWN_RUNNER_MAIN])
    assert s6["pv.py"] == sd["pv.py"] and s6["pv_fp.py"] == sd["pv_fp.py"]
    for v in s6.values():
        compile(v, "<eng>", "exec")
    eng = _cell(nb, "ENG_FILES = {")
    assert pk.pairtail_source(True) in eng and pk.PAIRTAIL not in eng and pk.PAIRTAIL_CHECK_NEW in eng
    # ворота PairTail — в конце ячейки, на верхнем уровне (вне try), rr раннера сброшен перед try
    assert eng.endswith(pk.E2OWN_PT_GATE_AT + pk.E2OWN_PT_GATE) and eng.count("_pt_gate = ") == 1
    gate = [n for n in ast.parse(eng).body if isinstance(n, ast.Assert) and "_pt_gate" in ast.unparse(n)]
    assert len(gate) == 1 and eng.index("\nrr = None   # E2-OWN-FP") < eng.index("ENG = {}\ntry:\n")
    assert _cell(nb5, "ENG_FILES = {").endswith(pk.E2OWN_PT_GATE_AT)        # в m5a (E006) ячейка кончается тем же except
    assert _assign(_cell(nb, pk.E2OWN_MARK), "E2_OWN_FP_KERNELS, E2_OWN_FP_MODELS, E2_OWN_FP_ROWS") == (
        tuple(E2OWN_K), pk.E2OWN_MODELS["ours"], pk.E2OWN_ROWS)
    assert _assign(_cell(nb, pk.E2OWN_MARK), "E2_OWN_FP_FAMILY, E2_OWN_FP_ALLOWED, E2_OWN_FP_HOLD_RE") == (
        "ours", pk.e2own_allowed("ours"), pk.E2OWN_HOLD_RE)
    # тексты
    first = "".join(nb["cells"][0]["source"])
    for tx in ("engine 2 on our fingerprint models and ranker rows (WP8): FPNet fp_single_ours.pt + fp_merged_ours.pt "
               "(casmi-pvfp-train;", "PairTail on e2_pair_rows_ours.npz", "trained on our rows e2_pair_rows_ours.npz",
               "max_depth 7 instead of 6", pk.E2OWN_ATTR_MEGAYAK[1], "(`fp_single_ours.pt` + `fp_merged_ours.pt` from "
               "`casmi-pvfp-train`)", "`e2_pair_rows_ours.npz` from `casmi-e2rows-lib`", pk.E2OWN_ATTR_PT.strip()):
        assert tx in first, tx
    for tx in ("only the nofp ranker runs", "megayak sim_rank_rows_fppair.npz", pk.E2OWN_ATTR_MEGAYAK[0],
               "without fingerprint models"):
        assert tx not in first, tx
    assert first.index("- Engine 2 fingerprint models and ranker rows (this build)") < first.index(pk.E2_DEPTH_ATTR_AT)
    assert pk.E2OWN_CREDITS_PV in _cell(nb, pk.CREDITS_MARK) and "(removed in this fork)" in _cell(nb, pk.CREDITS_MARK)
    doc = _cell(nb, "'''## 3. Engine 2:")
    assert "on our fingerprint models and ranker rows" in doc and "(`casmi-pvfp-train`)" in doc
    assert "(`casmi-e2rows-lib`: `rank_train_ours.npz`, `sim_rank_rows_nofp_ours.npz`, `e2_pair_rows_ours.npz`)" in doc
    assert "a PairTail LambdaRank tail" in doc
    # m6-pseudo: те же правки плюс псевдо; заглушка ENG псевдо — сразу после Engine 2
    nbp, metap = _build(M6 + PSEUDO)
    assert metap["kernel_sources"] == meta["kernel_sources"] and "kratosyan/casmi-pseudo" in metap["dataset_sources"]
    assert _index(nbp, pk.E2OWN_MARK) < _index(nbp, "ENG_FILES = {") == _index(nbp, "PSEUDO (kratosyan): Engine 2") - 1
    assert _name_errors(_code(nbp)) == []


@needs_src
def test_e2own_without_pairtail_and_long_kernel():
    """Без --pairtail ячейка не ищет строки PairTail, кода PairTail нет; FPNet полного расписания сокомандника
    (kartu72/casmi-pvfp-long): *_long.pt, его ядро законно в чистой сборке только как ядро --e2-own-fp."""
    nb, meta = _build(_m6_flags(pairtail=False))
    assert _assign(_cell(nb, pk.E2OWN_MARK), "E2_OWN_FP_KERNELS, E2_OWN_FP_MODELS, E2_OWN_FP_ROWS")[2] == pk.e2own_rows(False)
    assert "PAIRTAIL" not in _cell(nb, "ENG_FILES = {") and "fit_lambda_rankers" not in _cell(nb, "ENG_FILES = {")
    first = "".join(nb["cells"][0]["source"])
    assert "PairTail" not in first and "e2_pair_rows_ours.npz" not in first
    assert "e2_pair_rows_ours.npz" not in _cell(nb, "'''## 3. Engine 2:") and "PairTail" not in _cell(nb, "'''## 3. Engine 2:")
    assert "_pt_gate" not in _cell(nb, "ENG_FILES = {") and "rr = None" not in _cell(nb, "ENG_FILES = {")
    pk.check_e2_own_fp(nb, E2OWN_K)
    nb, meta = _build(_m6_flags(E2OWN_LONG))
    assert meta["kernel_sources"][-2:] == list(E2OWN_LONG_K)
    refs = E2OWN_LONG_K
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True, e2_own_fp=refs)
    with pytest.raises(ValueError, match="чужие ядра"):
        pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)
    with pytest.raises(ValueError, match="ячейка E2-OWN-FP ищет"):                   # ячейка ищет *_long.pt, а не *_ours.pt
        pk.check_e2_own_fp(nb, ("kartu72/casmi-pvfp-train", refs[1]))
    assert _assign(_cell(nb, pk.E2OWN_MARK), "E2_OWN_FP_KERNELS, E2_OWN_FP_MODELS, E2_OWN_FP_ROWS")[:2] == (
        refs, pk.E2OWN_MODELS["long"])
    assert _assign(_cell(nb, pk.E2OWN_MARK), "E2_OWN_FP_FAMILY, E2_OWN_FP_ALLOWED, E2_OWN_FP_HOLD_RE")[:2] == (
        "long", pk.e2own_allowed("long"))
    assert "== ['fp_single_long.pt', 'fp_merged_long.pt']" in _eng_sources(nb)["eng_runner.py"]
    assert "FPNet fp_single_long.pt + fp_merged_long.pt (kartu72/casmi-pvfp-long;" in "".join(nb["cells"][0]["source"])


@needs_src
def test_e2own_without_clean():
    """Без --clean (c10 + --e2-own-fp): Engine 1 E006 и DreaMS прежние, датасеты prvsiyan FP / ranker-features и megayak
    отключены, PairTail — на наших строках, атрибуция в первой ячейке; check_e2_own_fp проходит."""
    nb, meta = _build(C10 + ["--e2-own-fp"])
    nb0, meta0 = _build(C10)
    assert meta["dataset_sources"] == [d for d in meta0["dataset_sources"] if d not in pk.E2OWN_DROP]
    assert set(pk.E2OWN_DROP) <= set(meta0["dataset_sources"]) and "hengck23/hengck23-dreams-enveda-casmi26" in \
        meta["dataset_sources"]
    assert meta["kernel_sources"] == meta0["kernel_sources"] + E2OWN_K
    pk.check_e2_own_fp(nb, E2OWN_K)
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "import v1engine" in text and "dreams_np_mass.npy" in text and "sim_rank_rows_fppair" not in text
    assert "## Attribution" in "".join(nb["cells"][0]["source"])
    assert _name_errors(_code(nb)) == []


@needs_src
@pytest.mark.parametrize("flags", [M6, M6 + PSEUDO, _m6_flags(pairtail=False), _m6_flags(E2OWN_LONG), ["--e2-own-fp"],
                                   C10 + ["--e2-own-fp"], ["--clean", "--no-e1", "--e2-own-fp", "--ours-gap-beta", "1.0"],
                                   M6 + BANK3 + ["--fill-empty-ours"]])
def test_e2own_no_name_errors(flags):
    nb, meta = _build(flags)
    assert _name_errors(_code(nb)) == []
    refs = tuple(pk.e2own_refs(_args(flags)))
    pk.check_e2_own_fp(nb, refs)
    if "--clean" in flags:
        pk.check_clean(nb, meta, "kratosyan", pc_e1="--pc-e1" in flags, bio_src=_args(flags).bio_src,
                       e1_own="--e1-own" in flags, e2_own_fp=refs)


def _swap_cell(nb, marker, old, new):
    nb = copy.deepcopy(nb)
    c = next(c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"]))
    s = "".join(c["source"])
    assert s.count(old) == 1, old[:60]
    c["source"] = s.replace(old, new).splitlines(keepends=True)
    return nb


def _swap_literal(nb, anchor, old, new):
    nb = copy.deepcopy(nb)
    pk.patch_literal(nb, "ENG_FILES = {", anchor, [(old, new)])
    return nb


@needs_src
@pytest.mark.parametrize("case", ["runner_find", "runner_glob", "runner_item", "runner_method", "runner_aug", "engine_pv",
                                  "engine_nofp", "engine_fpcheck", "kernels", "models", "setter", "order",
                                  "pairtail_megayak", "pairtail_rows", "family", "allowed", "hold_re", "pt_gate_missing",
                                  "pt_gate_in_if"])
def test_e2own_check_rejects(case):
    """check_e2_own_fp ловит путь в обход ячейки E2-OWN-FP: find() / glob вместо JSON в раннере, fit_* без _ours_rows,
    нет проверки FPNet, чужие кернелы / имена / семейство / allowlist в ячейке, второй setter CASMI_E2_OWN_FP, ячейка
    после Engine 2, PairTail на строках megayak или без assert на имя строк, ворот PairTail нет или они не на верхнем
    уровне в конце ячейки."""
    nb = _build(M6)[0]
    pk.check_e2_own_fp(nb, E2OWN_K)
    if case == "runner_find":
        bad = _swap_literal(nb, "E2_OWN['rank_train']", "E2_OWN['rank_train'], fp_models,",
                            "E.find('rank_train_ours.npz'), fp_models,")
    elif case == "runner_glob":
        bad = _swap_literal(nb, "E2_OWN['rank_train']", "    fp_models = list(E2_OWN['fp_models'])\n",
                            "    fp_models = sorted(glob.glob('/kaggle/input/**/fp_*.pt', recursive=True))\n")
    elif case in ("runner_item", "runner_method", "runner_aug"):   # правка путей после чтения JSON
        extra = {"runner_item": "    E2_OWN['nofp'] = '/kaggle/input/x/sim_rank_rows_nofp_ours.npz'\n",
                 "runner_method": "    E2_OWN.update(nofp='/kaggle/input/x/sim_rank_rows_nofp_ours.npz')\n",
                 "runner_aug": "    fp_models += ['/kaggle/input/x/fp_single_s2.pt']\n"}[case]
        line = "    print('engine fp models', fp_models, flush=True)\n"
        bad = _swap_literal(nb, "E2_OWN['rank_train']", line, extra + line)
    elif case == "engine_pv":
        bad = _swap_literal(nb, "def fit_pv_rankers(", pk.E2OWN_ENGINE[3][1], "    pvr, nfeat = fit_pv_rankers(pv_rank_path)\n")
    elif case == "engine_nofp":
        bad = _swap_literal(nb, "def fit_pv_rankers(", '_ours_rows(our_rank_path, "sim_rank_rows_nofp_ours.npz")',
                            '_ours_rows(our_rank_path, "sim_rank_rows_nofp.npz")')
    elif case == "engine_fpcheck":
        bad = _swap_literal(nb, "def fit_pv_rankers(", pk.E2OWN_ENGINE[1][1], pk.E2OWN_ENGINE[1][0])
    elif case == "kernels":
        bad = _swap_cell(nb, pk.E2OWN_MARK, "'kratosyan/casmi-e2rows-lib'", "'kratosyan/casmi-e2rows'")
    elif case == "models":
        bad = _swap_cell(nb, pk.E2OWN_MARK, "('fp_single_ours.pt', 'fp_merged_ours.pt')",
                         "('fp_single_s2.pt', 'fp_merged_m1.pt')")
    elif case == "setter":                            # второй setter переменной — после Engine 2
        bad = copy.deepcopy(nb)
        c = bad["cells"][_index(bad, pk.E2OWN_MANIFEST_ADD)]
        c["source"] = ["os.environ['CASMI_E2_OWN_FP'] = '/tmp/x.json'\n"] + c["source"]
    elif case == "order":
        bad = copy.deepcopy(nb)
        cell = bad["cells"].pop(_index(bad, pk.E2OWN_MARK))
        bad["cells"].insert(_index(bad, "ENG_FILES = {") + 1, cell)
    elif case == "pairtail_megayak":
        bad = _swap_cell(nb, "ENG_FILES = {", "pair_rank_path=E2_OWN['pair'], workers=",
                         "pair_rank_path=E.find('sim_rank_rows_fppair.npz'), workers=")
    elif case == "family":                            # ячейка сверяет строки с семейством long, рантайм — ours
        bad = _swap_cell(nb, pk.E2OWN_MARK, "E2_OWN_FP_HOLD_RE = 'ours', (", "E2_OWN_FP_HOLD_RE = 'long', (")
    elif case == "allowed":                           # allowlist выхода FPNet пропускает всё
        bad = _swap_cell(nb, pk.E2OWN_MARK, "'wandb/*', ", "'wandb/*', '*', ")
    elif case == "hold_re":
        bad = _swap_cell(nb, pk.E2OWN_MARK, repr(pk.E2OWN_HOLD_RE), repr(r"fp_.*\.pt"))
    elif case == "pt_gate_missing":
        bad = _swap_cell(nb, "ENG_FILES = {", pk.E2OWN_PT_GATE, "")
    elif case == "pt_gate_in_if":                     # ворота есть, но не на верхнем уровне (не выполняются)
        bad = _swap_cell(nb, "ENG_FILES = {", pk.E2OWN_PT_GATE_AT + pk.E2OWN_PT_GATE,
                         pk.E2OWN_PT_GATE_AT + "if ENG and False:\n" + textwrap.indent(pk.E2OWN_PT_GATE, "    "))
    else:
        bad = _swap_cell(nb, "ENG_FILES = {", '_ours_rows(pair_rank_path, "e2_pair_rows_ours.npz")', "pair_rank_path")
    with pytest.raises(ValueError, match="--e2-own-fp"):
        pk.check_e2_own_fp(bad, E2OWN_K)


@needs_src
@pytest.mark.parametrize("inject,match", [
    ("z = np.load(E.find('sim_rank_rows_nofp.npz'))\n", "недопустимых весов"),
    ("m = [p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p]\n",
     "недопустимых весов"),
    ("z = np.load(E.find('rank_train.npz'))\n", "недопустимых весов"),
])
def test_e2own_clean_rejects_third_party_rows(inject, match):
    """check_clean сборки --e2-own-fp: загрузка строк megayak (законная в --e2-nofp), FPNet и строк prvsiyan — ошибка;
    датасет megayak и чужие ядра вне --e2-own-fp — тоже."""
    nb, meta = _build(M6)
    kw = dict(pc_e1=True, bio_src="sergiomalv", e1_own=True, e2_own_fp=tuple(E2OWN_K))
    pk.check_clean(nb, meta, "kratosyan", **kw)
    bad = copy.deepcopy(nb)
    c = next(c for c in bad["cells"] if c["cell_type"] == "code" and "ENG_FILES = {" in "".join(c["source"]))
    c["source"] = (inject + "".join(c["source"])).splitlines(keepends=True)
    with pytest.raises(ValueError, match=match):
        pk.check_clean(bad, meta, "kratosyan", **kw)
    with pytest.raises(ValueError, match="allowlist"):
        pk.check_clean(nb, dict(meta, dataset_sources=meta["dataset_sources"] + [pk.E2OWN_MEGAYAK]), "kratosyan", **kw)
    with pytest.raises(ValueError, match="чужие ядра"):
        pk.check_clean(nb, dict(meta, kernel_sources=meta["kernel_sources"] + ["kartu72/casmi-pvfp-hold0"]), "kratosyan",
                       **kw)
    # ядра --e2-own-fp чужого владельца (сценарий рецензента: prvsiyan / megayak в обход parse_args) — ошибка check_clean
    for alien in (("prvsiyan/some-public-kernel", "megayak/casmi26-sim-rows-kernel"),
                  ("kratosyan/casmi-pvfp-train", "megayak/casmi-e2rows-lib"), ("zoli800/casmi-pvfp-train", E2OWN_K[1])):
        meta_a = dict(meta, kernel_sources=[k for k in meta["kernel_sources"] if k not in E2OWN_K] + list(alien))
        with pytest.raises(ValueError, match="не из команды"):
            pk.check_clean(nb, meta_a, "kratosyan", **dict(kw, e2_own_fp=alien))
    # в сборке --e2-nofp nofp-строки megayak законны: тот же токен без e2_own_fp не мешает
    nb5, meta5 = _build(M5A)
    pk.check_clean(nb5, meta5, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True)
    assert "E.find('sim_rank_rows_nofp.npz')" in _eng_sources(nb5)["eng_runner.py"]


@needs_src
def test_e2own_cell_on_fake_dir(tmp_path, monkeypatch):
    """Ячейка E2-OWN-FP на поддельном /kaggle/input (строки — настоящий выход e2rows.merge): JSON путей для раннера,
    переменная окружения, E2_OWN_FP_INFO (sha256, формы X, сводки кернелов) — сериализуемо для run_manifest."""
    monkeypatch.setenv("CASMI_E2_OWN_FP", "unset")
    nb = _build(M6)[0]
    t = _e2own_inputs(tmp_path)
    work = tmp_path / "working"
    g = _run_e2own_cell(nb, t, work)
    js = work / "e2_own_fp.json"
    assert os.environ["CASMI_E2_OWN_FP"] == str(js) == g["E2_OWN_FP_JSON"]
    own = json.load(open(js))
    assert own == {"fp_models": [str(t["fpd"] / "fp_single_ours.pt"), str(t["fpd"] / "fp_merged_ours.pt")],
                   "rank_train": str(t["rwd"] / "rank_train_ours.npz"), "nofp": str(t["rwd"] / "sim_rank_rows_nofp_ours.npz"),
                   "pair": str(t["rwd"] / "e2_pair_rows_ours.npz")}
    info = g["E2_OWN_FP_INFO"]
    sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()   # noqa: E731
    assert info["kernels"] == E2OWN_K
    assert info["models"]["merged"] == dict(kernel=E2OWN_K[0], file="fp_merged_ours.pt", path=own["fp_models"][1],
                                            sha256=sha(own["fp_models"][1]), mb=0.0)
    assert {k: v["shape"] for k, v in info["rows"].items()} == {"rank_train": [20, 31], "nofp": [20, 51], "pair": [20, 39]}
    assert info["rows"]["nofp"]["sha256"] == sha(own["nofp"]) and info["rows"]["pair"]["kernel"] == E2OWN_K[1]
    assert info["fp_summary"] == {"fp_single_ours": {"best_hardneg_top1": 0.471}} and info["rows_summary"]["rows"] == 20
    assert info["family"] == "ours" and info["rows_fp_models"] == {
        f"e2rows_s{k}.json": ["fp_merged_ours_h0.pt", "fp_single_ours_h0.pt"] for k in range(3)}
    json.dumps(info)
    # каталог по владельцу: тот же слаг у чужого владельца / датасета не мешает, если есть .../kratosyan/<слаг>
    for other in (t["inp"] / "notebooks" / "kartu72" / "casmi-pvfp-train", t["inp"] / "datasets" / "x" / "casmi-pvfp-train"):
        other.mkdir(parents=True)
        (other / "fp_single_ours.pt").write_bytes(b"other")
    g = _run_e2own_cell(nb, t, work)
    assert json.load(open(js))["fp_models"][0] == str(t["fpd"] / "fp_single_ours.pt")
    # wandb / interim в выходе FPNet (задание C) и без PairTail: строки PairTail не ищутся (и их отсутствие не мешает)
    (t["fpd"] / "wandb" / "offline-run-1" / "files").mkdir(parents=True)
    (t["fpd"] / "wandb" / "offline-run-1" / "files" / "config.yaml").write_text("x")
    (t["fpd"] / "interim_fp_merged_ours.pt").write_bytes(b"i")
    (t["rwd"] / "e2_pair_rows_ours.npz").unlink()
    g = _run_e2own_cell(_build(_m6_flags(pairtail=False))[0], t, work)
    assert "pair" not in json.load(open(js)) and set(g["E2_OWN_FP_INFO"]["rows"]) == {"rank_train", "nofp"}


@needs_src
def test_e2own_cell_long_kernel(tmp_path, monkeypatch):
    """Ячейка сборки на FPNet полного расписания сокомандника (kartu72/casmi-pvfp-long, *_long.pt) со строками на
    casmi-pvfp-long-hold0: проходит; те же строки на holdout-FPNet 110 мин (fp_*_ours_h0) — громкий assert семейства."""
    monkeypatch.setenv("CASMI_E2_OWN_FP", "unset")
    nb = _build(_m6_flags(E2OWN_LONG))[0]
    t = _e2own_inputs(tmp_path, fp_slug="casmi-pvfp-long", rows_slug="casmi-e2rows-long")
    g = _run_e2own_cell(nb, t, tmp_path / "working")
    assert [os.path.basename(p) for p in json.load(open(os.environ["CASMI_E2_OWN_FP"]))["fp_models"]] == \
        list(pk.E2OWN_MODELS["long"])
    assert g["E2_OWN_FP_INFO"]["family"] == "long" and g["E2_OWN_FP_INFO"]["kernels"] == list(E2OWN_LONG_K)
    (t["rwd"] / "e2rows_inputs.json").write_text(json.dumps(_e2rows_inputs("ours")))
    with pytest.raises(AssertionError, match="другого семейства"):
        _run_e2own_cell(nb, t, tmp_path / "working2")


@needs_src
@pytest.mark.parametrize("breakage,match", [
    ("no_merged", "файл"), ("dup_single", "файл"), ("long_names", "allowlist"), ("no_fp_kernel", "не подключён"),
    ("no_rows_kernel", "не подключён"), ("no_pair", "файл"), ("prvsiyan_fp", "prvsiyan или megayak"),
    ("prvsiyan_rows", "prvsiyan или megayak"), ("megayak", "prvsiyan или megayak"), ("bad_file", "файлы FPNet"),
    ("width", "формат строк"), ("keys", "формат строк"), ("length", "формат строк"), ("blocks", "блоки строк"),
    ("clash", "find"), ("whl", "find"), ("odd_fp", "allowlist"), ("odd_rows", "allowlist"), ("odd_deep", "allowlist"),
    ("ambiguous", "неоднозначен"), ("two_owned", "неоднозначен"), ("no_inputs_json", "файл"),
    ("inputs_family", "другого семейства"), ("inputs_mixed", "другого семейства"), ("inputs_single_only", "пары holdout"),
    ("inputs_nofp", "пары holdout"), ("inputs_empty", "пары holdout"), ("inputs_bad_name", "пары holdout"),
])
def test_e2own_cell_asserts(breakage, match, tmp_path, monkeypatch):
    """Ячейка E2-OWN-FP падает громко (AssertionError вне try): нет модели или строк, их две, кернел не подключён или
    его каталог неоднозначен, подключены датасеты / файлы prvsiyan или megayak, формат строк не тот, во входах Engine 2
    имена, которые find() ищет по всем датасетам, в выходах файлы вне allowlist (в т. ч. fp_*_long.pt в
    casmi-pvfp-train), FP-колонки строк — не от пары holdout-FPNet семейства рантайма."""
    monkeypatch.setenv("CASMI_E2_OWN_FP", "unset")
    nb = _build(M6)[0]
    t = _e2own_inputs(tmp_path, models=pk.E2OWN_MODELS["long"] if breakage == "long_names" else None)
    fpd, rwd, inp = t["fpd"], t["rwd"], t["inp"]
    rt = rwd / "rank_train_ours.npz"
    z = dict(np.load(rt))
    if breakage == "long_names":                     # модели полного расписания в выходе casmi-pvfp-train
        assert sorted(p.name for p in fpd.glob("*.pt")) == ["fp_merged_long.pt", "fp_single_long.pt"]
    elif breakage == "no_merged":
        (fpd / "fp_merged_ours.pt").unlink()
    elif breakage == "dup_single":
        (fpd / "old").mkdir()
        (fpd / "old" / "fp_single_ours.pt").write_bytes(b"old")
    elif breakage == "no_fp_kernel":
        import shutil
        shutil.rmtree(fpd)
    elif breakage == "no_rows_kernel":
        import shutil
        shutil.rmtree(rwd)
    elif breakage == "no_pair":
        (rwd / "e2_pair_rows_ours.npz").unlink()
    elif breakage in ("prvsiyan_fp", "prvsiyan_rows", "megayak"):
        d = {"prvsiyan_fp": "prvsiyan/casmi26-fp-models-v2", "prvsiyan_rows": "prvsiyan/casmi26-ranker-features",
             "megayak": "megayak/casmi26-simulated-ranker-rows"}[breakage]
        (inp / "datasets" / d).mkdir(parents=True)
    elif breakage == "bad_file":
        (inp / "datasets" / "prvsiyan" / "coconut-casmi26-candidates" / "rank_train.npz").write_bytes(b"x")
    elif breakage == "width":
        np.savez(rt, **dict(z, X=z["X"][:, :30]))
    elif breakage == "keys":
        np.savez(rt, **{k: v for k, v in z.items() if k != "M"})
    elif breakage == "length":
        np.savez(rt, **dict(z, Y=z["Y"][:-1]))
    elif breakage == "blocks":
        p = rwd / "sim_rank_rows_nofp_ours.npz"
        zn = dict(np.load(p))
        np.savez(p, **dict(zn, blocks=zn["blocks"][::-1]))
    elif breakage == "clash":
        (fpd / "fp_bits.npy").write_bytes(b"x")
    elif breakage == "whl":
        (rwd / "rdkit-2026.3.3-cp312-x86_64.whl").write_bytes(b"x")
    elif breakage == "odd_fp":                       # FPNet другого рецепта рядом с нашими
        (fpd / "fp_single_s2_ours.pt").write_bytes(b"x")
    elif breakage == "odd_rows":
        (rwd / "rank_train_ours_v0.npz").write_bytes(b"x")
    elif breakage == "odd_deep":                     # внутри служебного каталога Kaggle — только в корне выхода
        (rwd / "sub").mkdir()
        (rwd / "sub" / "__notebook__.ipynb").write_text("{}")
    elif breakage == "ambiguous":                    # слаг строк (раскладка без владельца) ещё и у датасета
        (inp / "datasets" / "someone" / "casmi-e2rows-lib").mkdir(parents=True)
    elif breakage == "two_owned":                    # два каталога .../kratosyan/<слаг> в разных раскладках
        (inp / "datasets" / "kratosyan" / "casmi-pvfp-train").mkdir(parents=True)
    elif breakage.startswith("inputs_") or breakage == "no_inputs_json":
        js = rwd / "e2rows_inputs.json"
        d = _e2rows_inputs()
        if breakage == "no_inputs_json":
            js.unlink()
        else:
            if breakage == "inputs_family":
                d = _e2rows_inputs("long")
            elif breakage == "inputs_mixed":         # один шард — на моделях полного расписания
                d["e2rows_s2.json"] = _e2rows_inputs("long")["e2rows_s2.json"]
            elif breakage == "inputs_single_only":
                d["e2rows_s1.json"]["models"]["models"] = d["e2rows_s1.json"]["models"]["models"][:1]
            elif breakage == "inputs_nofp":
                d["e2rows_s0.json"]["fp"] = False
            elif breakage == "inputs_empty":
                d = {}
            else:
                d["e2rows_s0.json"]["models"]["models"][0]["name"] = "fp_single_s2.pt"
            js.write_text(json.dumps(d))
    else:
        raise KeyError(breakage)
    with pytest.raises(AssertionError, match=match):
        _run_e2own_cell(nb, t, tmp_path / "working")
    assert not (tmp_path / "working" / "e2_own_fp.json").exists() and os.environ["CASMI_E2_OWN_FP"] == "unset"


def _pairtail_code(eng_cell):
    """Код PAIRTAIL ячейки Engine 2 (runtime-патч исходников в ENG_DIR) — от маркера до печати."""
    i = eng_cell.index("# PAIRTAIL (kratosyan)")
    end = "print('PAIRTAIL: engine and runner patched', flush=True)\n"
    return eng_cell[i:eng_cell.index(end) + len(end)]


@needs_src
def test_e2own_pairtail_runtime_patch(tmp_path):
    """PairTail сборки m6 на настоящих встроенных исходниках (после правок E2-OWN-FP и глубины): патч ложится (каждая
    замена — ровно одно вхождение), PairTail читает E2_OWN['pair'] и обучается на _ours_rows(…, e2_pair_rows_ours.npz);
    с исходниками m5a (--e2-nofp, без _ours_rows) — то же, но на строках megayak в сборке без --e2-own-fp."""
    nb = _build(M6)[0]
    cell, src = pk.eng_sources(nb)
    d = tmp_path / "eng"
    d.mkdir()
    for k, v in src.items():
        (d / k).write_text(v)
    exec(compile(_pairtail_code(cell), "pairtail", "exec"), {"os": os, "ENG_DIR": str(d)})
    eng, run = (d / "casmi_engine.py").read_text(), (d / "eng_runner.py").read_text()
    for v in (eng, run):
        compile(v, "<eng>", "exec")
    assert 'pair_models, pair_blocks = fit_lambda_rankers(_ours_rows(pair_rank_path, "e2_pair_rows_ours.npz"))' in eng
    assert "pair_rank_path=E2_OWN['pair'], workers=os.cpu_count(), w_pv=0.88)" in run
    calls = sorted(ast.unparse(n) for n in ast.walk(ast.parse(eng)) if isinstance(n, ast.Call)
                   and ast.unparse(n.func) in ("fit_rankers", "fit_pv_rankers", "fit_lambda_rankers"))
    assert calls == ["fit_lambda_rankers(_ours_rows(pair_rank_path, 'e2_pair_rows_ours.npz'))",
                     "fit_pv_rankers(_ours_rows(pv_rank_path, 'rank_train_ours.npz'))",
                     "fit_rankers(_ours_rows(our_rank_path, 'sim_rank_rows_nofp_ours.npz'))"]
    assert "sim_rank_rows_fppair" not in eng + run and "E.find(" not in run.replace("E.find = _find", "")


def _run_pt_gate(nb, stdout, rr="ns"):
    """Ворота PairTail ячейки Engine 2 сборки (код после except) на stdout раннера; rr=None — раннер не дошёл до конца."""
    eng = _cell(nb, "ENG_FILES = {")
    code = eng[eng.index(pk.E2OWN_PT_GATE_AT) + len(pk.E2OWN_PT_GATE_AT):]
    assert code == pk.E2OWN_PT_GATE
    g = {"re": re, "rr": SimpleNamespace(stdout=stdout) if rr == "ns" else rr}
    exec(compile(code, "pt_gate", "exec"), g)
    return g


@needs_src
@pytest.mark.parametrize("stdout,ok", [
    ("x\nPAIRTAIL lambda gate {'top1_locked_pair_tail': 12, 'baseline_only': 0}\nengine lists 12\n", True),
    ("PAIRTAIL lambda gate {'top1_locked_pair_tail': 395, 'baseline_only': 5}\n", True),
    ("PAIRTAIL lambda gate {'top1_locked_pair_tail': 0, 'baseline_only': 400}\n", False),   # pair пуст — хвост мёртв
    ("engine lists 400\n", False),                                                          # PairTail не вызывался
    ("PAIRTAIL lambda gate {'top1_locked_pair_tail': 3, 'baseline_only': 0}\n" * 2, False),   # две печати — не тот раннер
    ("PAIRTAIL lambda gate {'top1_locked_pair_tail': 3}\n", False),
    (None, False),                                                                           # rr = None (раннер упал)
])
def test_e2own_pairtail_gate(stdout, ok):
    """Ворота PairTail m6 (вне try, в конце ячейки Engine 2): ровно одна печать ворот раннера и > 0 закреплённых молекул;
    формат печати — тот, что в коде PAIRTAIL раннера; rr сбрасывается перед try (устаревший rr канала PubChem не
    засчитается)."""
    nb = _build(M6)[0]
    assert "print('PAIRTAIL lambda gate', gate_stats, flush=True)" in pk.PAIRTAIL
    assert "gate_stats = {}, {'top1_locked_pair_tail': 0, 'baseline_only': 0}" in pk.PAIRTAIL
    if ok:
        g = _run_pt_gate(nb, stdout)
        assert int(g["_pt_gate"][0][0]) > 0
    else:
        with pytest.raises(AssertionError, match="PairTail не отработал"):
            _run_pt_gate(nb, stdout, rr=None if stdout is None else "ns")


def _engine_stub(src, record):
    """casmi_engine-заглушка для раннера: классы RANK / CFG — из встроенных исходников (проверка глубины), main пишет
    аргументы в record и возвращает пустые скоры (pv, ours и PairTail)."""
    seg = lambda f, cls: next(ast.get_source_segment(src[f], n) for n in ast.parse(src[f]).body   # noqa: E731
                              if isinstance(n, ast.ClassDef) and n.name == cls)
    return (seg("casmi_engine.py", "RANK") + "\n" + seg("pv.py", "CFG") + "\nimport json\nPOOL = {'smiles': []}\n"
            "def find(n):\n    return '/nowhere/' + n\ndef canon_key(s):\n    return s\n"
            "def blend_scores(a, b, w):\n    return {}\n"
            "def main(test, train, sample, our_rank_path, pv_rank_path, fp_model_paths, pair_rank_path=None, **kw):\n"
            f"    json.dump(dict(ours=our_rank_path, pv=pv_rank_path, fp=fp_model_paths, pair=pair_rank_path), open({str(record)!r}, 'w'))\n"
            "    return {}, [], {'pv': {}, 'ours': {}, 'pair_lambda': {}}\n")


@needs_src
@pytest.mark.parametrize("case", ["ok", "no_env", "swapped_models", "megayak_rows"])
def test_e2own_runner_end_to_end(case, tmp_path, monkeypatch):
    """Раннер Engine 2 сборки m6 (после runtime-патча PairTail) на заглушке движка с JSON, который написала ячейка
    E2-OWN-FP на поддельных входах: E.main получает ровно наши строки (nofp, pv, PairTail) и FPNet single + merged; без
    переменной окружения или с чужими именами моделей — падает до E.main; _ours_rows движка не пускает строки megayak."""
    monkeypatch.setenv("CASMI_E2_OWN_FP", "unset")
    nb = _build(M6)[0]
    t = _e2own_inputs(tmp_path)
    _run_e2own_cell(nb, t, tmp_path / "working")
    own = json.load(open(os.environ["CASMI_E2_OWN_FP"]))
    cell, src = pk.eng_sources(nb)
    if case == "megayak_rows":                       # _ours_rows настоящего движка: имя файла строк — только наше
        ns = {"os": os}
        fn = next(n for n in ast.parse(src["casmi_engine.py"]).body if isinstance(n, ast.FunctionDef) and n.name == "_ours_rows")
        exec(compile(ast.Module([fn], []), "ours_rows", "exec"), ns)
        assert ns["_ours_rows"](own["nofp"], "sim_rank_rows_nofp_ours.npz") == own["nofp"]
        meg = tmp_path / "sim_rank_rows_nofp.npz"
        meg.write_bytes(b"x")
        for p, name in ((str(meg), "sim_rank_rows_nofp_ours.npz"), (own["nofp"], "rank_train_ours.npz"),
                        (str(tmp_path / "rank_train_ours.npz"), "rank_train_ours.npz"), (None, "rank_train_ours.npz")):
            with pytest.raises(AssertionError, match="E2-OWN-FP: строки не наши"):
                ns["_ours_rows"](p, name)
        return
    d = tmp_path / "eng"
    d.mkdir()
    for k, v in src.items():
        (d / k).write_text(v)
    exec(compile(_pairtail_code(cell), "pairtail", "exec"), {"os": os, "ENG_DIR": str(d)})
    rec = tmp_path / "main_args.json"
    (d / "casmi_engine.py").write_text(_engine_stub(src, rec))
    env = dict(os.environ)
    if case == "no_env":
        env.pop("CASMI_E2_OWN_FP")
    elif case == "swapped_models":
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(dict(own, fp_models=own["fp_models"][::-1])))
        env["CASMI_E2_OWN_FP"] = str(bad)
    out = tmp_path / "lists.json"
    r = subprocess.run([sys.executable, str(d / "eng_runner.py"), "t", "tr", "ss", str(out)], capture_output=True,
                       text=True, timeout=120, cwd=str(d), env=env)
    if case == "ok":
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.load(open(rec)) == dict(ours=own["nofp"], pv=own["rank_train"], fp=own["fp_models"], pair=own["pair"])
        assert "PAIRTAIL lambda gate" in r.stdout and json.load(open(out)) == {}
        assert "E2-DEPTH (kratosyan): HGB max_depth 7" in r.stdout
        # ворота ячейки на настоящем stdout раннера: у заглушки молекул нет → PairTail «мёртв» (0 закреплённых) — падение;
        # та же печать с закреплёнными молекулами — проходит
        assert "PAIRTAIL lambda gate {'top1_locked_pair_tail': 0, 'baseline_only': 0}" in r.stdout
        with pytest.raises(AssertionError, match="PairTail не отработал"):
            _run_pt_gate(nb, r.stdout)
        _run_pt_gate(nb, r.stdout.replace("'top1_locked_pair_tail': 0", "'top1_locked_pair_tail': 7"))
    else:
        assert r.returncode != 0 and not rec.exists() and not out.exists()
        assert ("KeyError: 'CASMI_E2_OWN_FP'" if case == "no_env" else "AssertionError") in r.stderr


@needs_src
@pytest.mark.parametrize("flags,slug,out", [(M6_SHIPPED, "casmi26-clean-m6", "clean_m6_kernel"),
                                            (M6_SHIPPED + PSEUDO, "casmi26-clean-m6-pseudo", "clean_m6_pseudo"),
                                            (M6A, "casmi26-clean-m6a", "clean_m6a_kernel")])
def test_m6_artifacts_match_build(flags, slug, out, tmp_path, monkeypatch):
    """Собранные artifacts/kaggle/clean_m6_* (m5a, Engine 2 на наших FPNet и строках, + PairTail; с псевдо; m6a — без
    PairTail) совпадают со свежей сборкой побайтно."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "m"] + flags)
    _assert_artifact(tmp_path / "kaggle" / "m", ref, slug, flags)


# ---- офлайн-бенчмарк (BM2 + ядро BM3, docs/benchmark-plan.md): --bench, --holdout-models, --e2-nofp-ours, дамп K3 ----
M7 = ["--clean", "--e1-own", "--e1-rank-kernel", "casmi-e1rank3", "ranker_e1lite_v3.pkl", "--e2-nofp", "--ours-gap-beta",
      "1.0", "--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain", "--e2rank2", "--pc-e1", "casmi-e1fpnet-hs0",
      "casmi-e1fpnet-s1", "--bio-src", "sergiomalv", "--robust", "--pc-rel", "150", "--gl-covered-only", "final"]   # m7
BENCH = ["--bench", "kratosyan/casmi-bench", "--holdout-models", "--e2-nofp-ours", "casmi-e2rows-long"]
BENCH_K = ["kratosyan/casmi-train-a4ptrain", "kratosyan/casmi-e1fpnet-hs0", "kratosyan/casmi-e1rank3",
           "kratosyan/casmi-e2rows-long", "kratosyan/casmi-bench"]
MEGAYAK = "megayak/casmi26-simulated-ranker-rows"


def _pa(flags):
    return pk.parse_args(["--user", "kratosyan", "--src", "x", "--src-meta", "y", "--slug", "s", "--out", "o"] + list(flags))


def _lits(src):
    """Значения строковых литералов кода ячейки (встроенные исходники — без экранирования)."""
    return [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _code_ix(nb, marker):
    """Номера ячеек кода (среди всех ячеек ноутбука) с marker."""
    return [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and marker in "".join(c["source"])]


def _prev_code(nb, i):
    """Номер ячейки кода перед ячейкой i."""
    return max(j for j, c in enumerate(nb["cells"][:i]) if c["cell_type"] == "code")


def _bench_template():
    """Блок BENCH ячейки настройки (шаблон с подставленными метками)."""
    return pk.fill(pk.BENCH_COMP_NEW, {"__KERNEL__": repr("kratosyan/casmi-bench"), "__FILES__": repr(pk.BENCH_FILES),
                                       "__FIND_NAMES__": repr(pk.e2own_find_names()), "__TRAIN__": repr(pk.BENCH_TRAIN),
                                       "__REF_MOLS__": repr(pk.BENCH_REF_MOLS), "__MIN_LISTS__": repr(pk.BENCH_MIN_LISTS)})


def _bench_fn(name):
    """Функция name блока BENCH ячейки настройки (исполненная отдельно: os / glob из этого процесса)."""
    tree = ast.parse(_bench_template())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    g = {"os": os, "glob": glob}
    exec(compile(ast.Module([fn], []), name, "exec"), g)
    return g[name]


def test_bench_bad_flags_and_defaults(capsys):
    """--bench — только с --clean, без --pseudo и --pc-ours, кернел — слаг или '<owner>/<слаг>' команды, модели — не
    видевшие структур бенчмарка (--e1-own / --pc-e1 — только с --holdout-models, без --e1-bank; --e2-nofp — только с
    --e2-nofp-ours); --holdout-models — только с --e1-own и --pc-e1 (без --e1-bank); --e2-nofp-ours — только с --e2-nofp
    (по умолчанию casmi-e2rows-long); --dump-keys — только с дампом (по умолчанию offline)."""
    for flags, match in (
            (["--bench", "kratosyan/casmi-bench"], "--bench требует --clean"),
            (M7 + ["--bench", "casmi-bench", "--pseudo", "kratosyan/casmi-pseudo"], "--bench и --pseudo"),
            (MIN1 + ["--bench", "casmi-bench"], "--pc-ours"), (M7 + ["--bench", "someone/casmi-bench"], "владелец"),
            (M7 + ["--bench", "a/b/c"], "слаг"),
            (M7 + ["--bench", "casmi-bench"], "--e1-own / --pc-e1 требует --holdout-models"),
            (M7 + ["--bench", "casmi-bench", "--e2-nofp-ours"], "--e1-own / --pc-e1 требует --holdout-models"),
            (M7 + ["--bench", "casmi-bench", "--holdout-models"], "--e2-nofp требует --e2-nofp-ours"),
            (M7 + ["--bench", "casmi-bench", "--e2-nofp-ours", "--e1-bank", "S0,H"], "--bench и --e1-bank"),
            (MIN0 + ["--bench", "casmi-bench"], "--e2-nofp требует --e2-nofp-ours"),
            (MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours", "--pc-e1"], "требует --holdout-models"),
            (["--holdout-models"], "--holdout-models"),
            (["--e1-own", "--holdout-models"], "нужны оба"), (["--pc-e1", "--holdout-models"], "нужны оба"),
            (M7 + ["--e1-bank", "S0,H", "--holdout-models"], "--e1-bank"),
            (["--e2-nofp-ours"], "только с --e2-nofp"), (["--e2-nofp", "--e2-nofp-ours", "someone/rows"], "владелец"),
            (["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-long-hold0"], "слаг"),
            (["--dump-keys", "offline"], "только с --pseudo или --bench"),
            (["--pseudo", "kratosyan/casmi-pseudo", "--dump-keys", "fast"], "invalid choice")):
        with pytest.raises(SystemExit):
            _pa(flags)
        assert match in capsys.readouterr().err, flags
    a = _pa(M7 + BENCH)
    assert (a.bench, a.holdout_models, a.e2_nofp_ours, a.dump_keys) == ("kratosyan/casmi-bench", True, "casmi-e2rows-long",
                                                                         "offline")
    assert pk.bench_ref(_pa(M7 + BENCH[2:] + ["--bench", "casmi-bench"])) == "kratosyan/casmi-bench"
    assert _pa(MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours"]).bench == "casmi-bench"     # без E1 и PubChem — без H
    assert _pa(["--e2-nofp", "--e2-nofp-ours"]).e2_nofp_ours == pk.E2NOFP_OURS_KERNEL == "casmi-e2rows-long"
    assert pk.e2nofp_ours_ref(_pa(["--e2-nofp", "--e2-nofp-ours", "kartu72/casmi-e2rows-long"])) == "kartu72/casmi-e2rows-long"
    assert _pa(["--pseudo", "p"]).dump_keys == "offline" and _pa(["--pseudo", "p", "--dump-keys", "kernel"]).dump_keys == "kernel"
    assert _pa([]).dump_keys is None and not _pa([]).holdout_models and _pa([]).bench is None
    assert pk.pc_e1_kernels(_pa(["--pc-e1"])) == pk.PC_E1_KERNELS
    assert pk.pc_e1_kernels(_pa(["--e1-own", "--pc-e1", "--holdout-models"])) == ("casmi-e1fpnet-hs0",) * 2


@needs_src
def test_m7_artifacts_match_build(tmp_path, monkeypatch):
    """Собранный artifacts/kaggle/clean_m7_kernel (LB 0.401) совпадает со свежей сборкой побайтно: правки бенчмарка,
    --holdout-models и --e2-nofp-ours без своих флагов сборку не трогают."""
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / "clean_m7_kernel"
    if not (ref / "casmi26-clean-m7.ipynb").is_file():
        pytest.skip("нет собранного clean_m7_kernel")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", "casmi26-clean-m7", "--out", "m"] + M7)
    _assert_artifact(tmp_path / "kaggle" / "m", ref, "casmi26-clean-m7", M7)


@needs_src
@pytest.mark.parametrize("flags", [C10 + PSEUDO, ["--ours-gap-beta", "1.0"] + PSEUDO, M4 + PSEUDO, MIN1 + PSEUDO,
                                   M6 + PSEUDO])
def test_pseudo_changes_only_listed(flags):
    """Сборка --pseudo = сборка без него + ровно правки PSEUDO: подмена COMP, проверка входа, пустые списки Engine 2,
    ячейки дампа K3 (PSEUDO-IDENT сразу после ячейки метрики, PSEUDO-DUMP до rank2, PSEUDO-DUMP-FINAL последней);
    датасеты — плюс псевдотест (эталоны --pseudo пересчитаны только из-за дампа)."""
    nb1, meta1 = _build(flags)
    nb0, meta0 = _build([f for f in flags if f not in PSEUDO])
    assert [d for d in meta1["dataset_sources"] if d != PSEUDO[1]] == meta0["dataset_sources"]
    assert PSEUDO[1] in meta1["dataset_sources"] and meta1["kernel_sources"] == meta0["kernel_sources"]
    back = [(pk.PSEUDO_COMP_NEW, pk.PSEUDO_COMP_OLD), (pk.PSEUDO_PRE_NEW, pk.PSEUDO_PRE_OLD)]
    cells = []
    for c in _without_dump(nb1)[1:]:
        s = "".join(c["source"])
        if s == pk.PSEUDO_ENG_FILL:
            continue
        for new, old in back:
            s = s.replace(new, old)
        cells.append(dict(c, source=s))
    assert cells == _joined(nb0)
    i_id = _code_ix(nb1, DUMP_TAGS[1])
    assert len(i_id) == 1 and _prev_code(nb1, i_id[0]) == _code_ix(nb1, pk.PSEUDO_IDENT_AT)[0]
    assert "".join(nb1["cells"][-1]["source"]) == pk.PSEUDO_DUMP_FINAL
    i_e1 = _code_ix(nb1, pk.PSEUDO_E1_TAG)
    assert len(i_e1) == 1 and _prev_code(nb1, i_e1[0]) == _code_ix(nb1, pk.PSEUDO_E1_AT)[0]
    assert "".join(nb1["cells"][i_e1[0]]["source"]) == pk.PSEUDO_E1_CELL and not _code_ix(nb0, pk.PSEUDO_E1_TAG)
    dump = _cell(nb1, DUMP_TAGS[0])
    assert "PSEUDO_KEYS_MODE = 'offline'" in dump and "chem.score_key(s), formula" not in dump
    if "--e2rank2" in flags:
        assert _code_ix(nb1, DUMP_TAGS[0])[0] < _code_ix(nb1, "E2RANK2 (kratosyan fork)")[0] < len(nb1["cells"]) - 1


@needs_src
def test_bench_changes_only_listed():
    """Сборка --bench = сборка с теми же моделями без него (--holdout-models --e2-nofp-ours) + ровно правки бенчмарка:
    блок BENCH ячейки настройки, проверка входа, маски в Engine 2 / OURS / PubChem-канале / Engine 1, бюджет GLACIER,
    ячейки PSEUDO_ENG_FILL, BENCH-HEALTH, контроля и дампа K3; кернелы — плюс бенчмарк, датасеты — те же. Обратные замены
    во встроенных исходниках — patch_literal (литерал переписывается через repr: у сборки без --bench те же литералы
    прогоняются через repr тождественной заменой)."""
    nb1, meta1 = _build(M7 + BENCH)
    nb0, meta0 = _build(M7 + BENCH[2:])
    assert meta1["dataset_sources"] == meta0["dataset_sources"]
    assert meta1["kernel_sources"] == meta0["kernel_sources"] + ["kratosyan/casmi-bench"]
    for marker, anchor, pairs in (("ENG_FILES = {", "def build_pool(", pk.BENCH_E2_POOL),
                                  ("ENG_FILES = {", "E.find = _find", pk.BENCH_E2_RUNNER),
                                  ("OURS_SRC = ", pk.BENCH_OURS_AT, pk.BENCH_OURS),
                                  (pk.PC_RUN_OLD, "usage: python pc_runner.py", pk.BENCH_PC_RUNNER),
                                  (pk.PC_RUN_OLD, "_init_worker0 = init_worker", pk.BENCH_PC_V17)):
        pk.patch_literal(nb1, marker, pairs[0][1], [(new, old) for old, new in pairs])
        pk.patch_literal(nb0, marker, anchor, [(pairs[0][0], pairs[0][0])])
    setup = pk.fill(pk.BENCH_COMP_NEW, {"__KERNEL__": repr("kratosyan/casmi-bench"), "__FILES__": repr(pk.BENCH_FILES),
                                        "__FIND_NAMES__": repr(pk.e2own_find_names()), "__TRAIN__": repr(pk.BENCH_TRAIN),
                                        "__REF_MOLS__": repr(pk.BENCH_REF_MOLS),
                                        "__MIN_LISTS__": repr(pk.BENCH_MIN_LISTS)})
    back = [(setup, pk.PSEUDO_COMP_OLD), (pk.PSEUDO_PRE_NEW, pk.PSEUDO_PRE_OLD), (pk.BENCH_E1_POOL, pk.BENCH_E1_AT),
            (pk.BENCH_E1_BASE[0][1], pk.BENCH_E1_BASE[0][0]), (pk.BENCH_GL[0][1], pk.BENCH_GL[0][0])]
    drop = (pk.PSEUDO_ENG_FILL, pk.BENCH_CHECK_CELL)
    cells, used = [], set()
    for c in nb1["cells"][1:]:
        src = "".join(c["source"])
        if src in drop or src.startswith(DUMP_TAGS + (pk.BENCH_HEALTH_MARK,)):
            continue
        for new, old in back:
            if new in src:
                used.add(new)
                src = src.replace(new, old)
        cells.append(dict(c, source=src))
    assert cells == _joined(nb0) and len(used) == len(back)
    assert len(nb1["cells"]) - len(nb0["cells"]) == 2 + 3 + 3                     # FILL и контроль, HEALTH ×3, дамп ×3


@needs_src
def test_bench_build_meta_and_cells():
    """m7 + --bench --holdout-models --e2-nofp-ours: кернелы (банк и PubChem — один hs0, без S1; строки nofp; бенчмарк),
    датасеты m7 без megayak и без псевдотеста; каждая ячейка компилируется, имена определены; чистота, E1-OWN,
    E2-NOFP-OURS и бенчмарк проверены сборщиком (check_clean / check_e1_own / check_e2_nofp_ours / check_bench)."""
    nb, meta = _build(M7 + BENCH)
    nb7, meta7 = _build(M7)
    assert meta["kernel_sources"] == BENCH_K and "kratosyan/casmi-e1fpnet-s1" in meta7["kernel_sources"]
    assert meta["dataset_sources"] == [d for d in meta7["dataset_sources"] if d != MEGAYAK] and MEGAYAK in meta7["dataset_sources"]
    code = _code(nb)
    for s in code:
        compile(s, "<cell>", "exec")
    assert _name_errors(code) == []
    text = "\n".join(code + [v for s in code for v in _lits(s)])
    assert "S1/fpnet_S1.pt" not in text and "casmi-e1fpnet-s1" not in text and "E.find('sim_rank_rows_nofp.npz')" not in text
    assert "fpnet_S0.pt" not in text and "fpnet_S0.pt" in "\n".join(_code(nb7) + [v for s in _code(nb7) for v in _lits(s)])
    assert _bench_template() in _cell(nb, pk.BENCH_COMP_MARK)          # функции блока исполняются отдельно (ниже)
    args = _args(M7 + BENCH)
    pk.check_bench(nb, meta, args)
    pk.check_e1_own(nb)
    pk.check_e2_nofp_ours(nb, "kratosyan/casmi-e2rows-long")
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, bio_src="sergiomalv", e1_own=True,
                   e2_nofp_ours="kratosyan/casmi-e2rows-long", bench="kratosyan/casmi-bench")
    with pytest.raises(ValueError, match="вне allowlist"):              # строки megayak без флага — законны, с ним — нет
        pk.check_clean(nb, dict(meta, dataset_sources=meta["dataset_sources"] + [MEGAYAK]), "kratosyan", pc_e1=True,
                       bio_src="sergiomalv", e1_own=True, e2_nofp_ours="kratosyan/casmi-e2rows-long")
    with pytest.raises(ValueError, match="не из команды"):
        pk.check_clean(nb, dict(meta, kernel_sources=meta["kernel_sources"] + ["someone/casmi-bench"]), "kratosyan",
                       pc_e1=True, bio_src="sergiomalv", e1_own=True, bench="someone/casmi-bench")
    first = "".join(nb["cells"][0]["source"])
    assert pk.BENCH_NOTE.format(ref="kratosyan/casmi-bench") in first and "PSEUDO run" not in first
    assert "trained on our simulated rows sim_rank_rows_nofp_ours.npz (kratosyan/casmi-e2rows-long" in first
    assert "fpnet_0 = H/holdout_H.pt (casmi-e1fpnet-hs0), fpnet_1 = H/holdout_H.pt (casmi-e1fpnet-hs0)" in first
    assert "FPNet bank = our H/holdout_H.pt (casmi-e1fpnet-hs0), our holdout model" in first
    assert "only the megayak nofp ranker" not in first and "only the nofp ranker" in first
    assert "simulated ranker rows `sim_rank_rows_nofp.npz`" not in first and "`sim_rank_rows_nofp_ours.npz` from" in first
    assert "with our holdout FPNet H\n  (`casmi-e1fpnet-hs0`" in first and "in both slots (fpnet_0 =" not in first
    assert "on our holdout FPNet H of the same architecture in\n  both slots" in first
    assert pk.HOLDOUT_E1_CREDITS in _cell(nb, pk.CREDITS_MARK)
    assert pk.E2NOFP_OURS_DOC.replace("__KERNEL__", "casmi-e2rows-long") in _cell(nb, pk.ENG_DOC_OLD[0][1])
    assert "holdout model\nH (`casmi-e1fpnet-hs0`" in _cell(nb, "## 5. Engine 1:")


@needs_src
def test_bench_masks_in_every_engine():
    """Маски бенчмарка — в каждом движке: Engine 2 (пул build_pool и выход раннера), OURS (литерал OURS_SRC), PubChem-канал
    E006 (pc_runner и V17_PATCH), Engine 1 (ячейка движка: _BenchPool до Engine); подмена COMP — в ячейке настройки до
    проверки входа и smoke; ячейка контроля — сразу после BASE; подпроцессам маска — файлом CASMI_BENCH_MASK."""
    nb, _ = _build(M7 + BENCH)
    setup = _cell(nb, pk.BENCH_COMP_MARK)
    assert pk.PSEUDO_COMP_OLD + "# BENCH (kratosyan)" in setup and "os.environ['CASMI_BENCH_MASK'] = BENCH_MASK_JSON" in setup
    assert pk.PSEUDO_COMP_NEW not in setup and "POOL_DIR = os.path.dirname(find('pool_meta.parquet'))" in setup
    assert _code_ix(nb, pk.BENCH_COMP_MARK)[0] < _code_ix(nb, pk.PSEUDO_PRE_NEW)[0] < _code_ix(nb, "SMOKE switch")[0]
    src = _eng_sources(nb)
    assert src["casmi_engine.py"].count(pk.BENCH_E2_POOL[0][1]) == 1 and "_bench" not in pk.BENCH_E2_POOL[0][0]
    assert all(new in src["eng_runner.py"] for _, new in pk.BENCH_E2_RUNNER)
    ours = _lits(_cell(nb, "OURS_SRC = "))
    assert sum(pk.BENCH_OURS[0][1] in v for v in ours) == 1
    pc = _lits(_cell(nb, pk.PC_RUN_OLD))
    for _, new in pk.BENCH_PC_RUNNER + pk.BENCH_PC_V17:
        assert sum(new in v for v in pc) == 1, new[:60]
    eng = _cell(nb, E1_ENGINE_HEAD)
    assert eng.index(pk.BENCH_E1_POOL) < eng.index("E = Engine(L, P, tfp,") and eng.count("P = _BenchPool(P,") == 1
    base = _cell(nb, "POOLPOP_MU = 0.15")
    assert base.count(pk.BENCH_E1_BASE[0][1]) == 1 and base.index("pids_.append(") < base.index("BENCH_E1_GEN[str(mid)]")
    i_check = _code_ix(nb, pk.BENCH_CHECK_MARK)
    assert len(i_check) == 1 and _prev_code(nb, i_check[0]) == _code_ix(nb, pk.BENCH_CHECK_AT)[0]
    assert i_check[0] < _code_ix(nb, "ICE_SCORES, ice_stats = {}")[0]          # до ICE (там BASE обрезается до 25)
    assert "".join(nb["cells"][i_check[0]]["source"]) == pk.BENCH_CHECK_CELL
    # BENCH-HEALTH — сразу после каждого движка-подпроцесса (Engine 2 — после PSEUDO_ENG_FILL)
    for name, host in (("engine2", "PSEUDO (kratosyan): Engine 2"), ("ours", "OURS_SRC = "), ("pubchem", pk.PC_RUN_OLD)):
        i_h = _code_ix(nb, f"{pk.BENCH_HEALTH_MARK}: {name} ")
        assert len(i_h) == 1 and _prev_code(nb, i_h[0]) == _code_ix(nb, host)[0], name
        want = pk.BENCH_HEALTH_CELL.format(name=name, call=pk.BENCH_HEALTH[name][1])
        assert "".join(nb["cells"][i_h[0]]["source"]) == want
    assert _prev_code(nb, _code_ix(nb, "PSEUDO (kratosyan): Engine 2")[0]) == _code_ix(nb, "ENG_FILES = {")[0]
    # бюджеты: ICE — в блоке BENCH после строки констант, GLACIER — сразу после своей
    assert setup.index(pk.BENCH_ICE_AT) < setup.index("ICE_BUDGET = round(ICE_BUDGET * BENCH_BUDGET_SCALE)")
    assert _cell(nb, pk.BENCH_GL_AT).count(pk.BENCH_GL[0][1]) == 1
    # без --e1-own (BASE из OURS) и без PubChem-канала: маски Engine 2 и OURS, ячейка контроля — после BASE
    flags2 = MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours"]
    nb2, meta2 = _build(flags2)
    pk.check_bench(nb2, meta2, _args(flags2))
    assert not _code_ix(nb2, "_BenchPool") and "BENCH_ROWS" not in "".join(_code(nb2))
    assert meta2["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain", "kratosyan/casmi-e2rows-long",
                                       "kratosyan/casmi-bench"]
    assert [n for n in pk.BENCH_HEALTH if _code_ix(nb2, f"{pk.BENCH_HEALTH_MARK}: {n} ")] == ["engine2", "ours"]
    # m8 (Engine 2 на наших FPNet и строках): маски и проверки те же
    m8 = ["--e2-own-fp" if f == "--e2-nofp" else f for f in M7] + ["--pairtail"] + BENCH[:3]
    nb3, meta3 = _build(m8)
    pk.check_bench(nb3, meta3, _args(m8))
    assert MEGAYAK not in meta3["dataset_sources"] and "kratosyan/casmi-e1fpnet-s1" not in meta3["kernel_sources"]


@needs_src
def test_bench_dump_cells(tmp_path):
    """Дамп бенчмарка: PSEUDO-IDENT сразу после ячейки метрики, PSEUDO_ENG_FILL после Engine 2, PSEUDO-DUMP до rank2,
    PSEUDO-DUMP-FINAL (+ удаление копии train) последней — после rank2; константы сборки в дампе (keys_mode, bench,
    holdout, rank2, порог продвижения) и исходники ячеек слияния (base64 → тот же текст); ячейки метрики и _form2 для
    scripts/pseudo_keys.py --nb — по одной (PSEUDO-IDENT не определяет metric_identity вторым def)."""
    import pseudo_keys
    nb, _ = _build(M7 + BENCH)
    (tmp_path / "nb.ipynb").write_text(json.dumps(nb))
    ident, form = pseudo_keys.notebook_sources(tmp_path / "nb.ipynb")
    assert pk.PSEUDO_IDENT_AT in ident and "def _form2(" in form
    n = len(nb["cells"])
    assert "".join(nb["cells"][-1]["source"]) == pk.PSEUDO_DUMP_FINAL + pk.BENCH_CLEANUP
    i_dump, i_r2 = _code_ix(nb, DUMP_TAGS[0]), _code_ix(nb, "E2RANK2 (kratosyan fork)")
    assert len(i_dump) == len(i_r2) == 1 and i_dump[0] < i_r2[0] == n - 2
    assert _prev_code(nb, _code_ix(nb, DUMP_TAGS[1])[0]) == _code_ix(nb, pk.PSEUDO_IDENT_AT)[0]
    assert _code_ix(nb, "PSEUDO (kratosyan): Engine 2")[0] == _code_ix(nb, "ENG_FILES = {")[0] + 1
    dump = _cell(nb, DUMP_TAGS[0])
    for t in ("PSEUDO_KEYS_MODE = 'offline'", "bench=True, holdout_models=True", "RANK2_MODE='rank2'",
              "globals().get('PC_REL_PROMO', 150.0)", "REL_TH=REL_TH, PC_E1=PC_E1_INFO", pk.PSEUDO_DUMP_L0_NEW):
        assert t in dump, t
    src = next(n for n in ast.walk(ast.parse(dump)) if isinstance(n, ast.Dict)
               and [getattr(k, "value", None) for k in n.keys] == ["gl_covered_cell", "e2rank2_cell"])
    import base64
    import zlib
    got = {k.value: zlib.decompress(base64.b64decode(v.value)).decode() for k, v in zip(src.keys, src.values)}
    assert got == {"gl_covered_cell": pk.GL_COVERED_CELL, "e2rank2_cell": pk.E2RANK2_CELL}
    nbk, _ = _build(M7 + BENCH + ["--dump-keys", "kernel"])
    assert "PSEUDO_KEYS_MODE = 'kernel'" in _cell(nbk, DUMP_TAGS[0])
    nbp, _ = _build(M4 + PSEUDO)
    assert "bench=False, holdout_models=False" in _cell(nbp, DUMP_TAGS[0]) and pk.BENCH_CLEANUP not in "".join(_code(nbp))


@needs_src
@pytest.mark.parametrize("case", ["e2_pool", "e2_runner", "e2_runner_twice", "ours", "pc_runner", "pc_v17", "e1", "e1_base",
                                  "base", "gl"])
def test_bench_patch_anchors(case):
    """Каждая правка бенчмарка — по якорю: нет якоря (или он не один) — AssertionError сборки, а не тихо непропатченный
    движок."""
    nb, _ = _build(M7)
    args = _args(M7 + BENCH)
    marker, old, new = {
        "e2_pool": ("ENG_FILES = {", "good = np.isfinite(mass)\\n", "good = np.isfinite(mass) \\n"),
        "e2_runner": ("ENG_FILES = {", "E.find = _find\\n", "E.find  = _find\\n"),
        "e2_runner_twice": ("ENG_FILES = {", "            if k is None or k in seen:\\n",
                            "            if k is None or k in seen:\\n            if k is None or k in seen:\\n"),
        "ours": ("OURS_SRC = ", "pool = features.build_pool(cache, None, external, struct_meta)",
                 "pool = features.build_pool(cache, None, external, struct_meta )"),
        "pc_runner": (pk.PC_RUN_OLD, "if b <= a:\\n            tol", "if b<=a:\\n            tol"),
        "pc_v17": (pk.PC_RUN_OLD, "_init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)\\n", "_init_worker0(pc_dir, "
                   "bits_path, pool_meta_path, code_dir)  \\n"),
        "e1": (pk.BENCH_E1_AT, pk.BENCH_E1_AT, "L = Library('work')\nP = Pool('work')\n"),
        "e1_base": ("POOLPOP_MU = 0.15", pk.BENCH_E1_BASE_AT, "    if POOLPOP_MU > 0 and len(scs) >= 2:"),
        "base": (pk.BENCH_CHECK_AT, pk.BENCH_CHECK_AT, "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()} \n"),
        "gl": (pk.BENCH_GL_AT, pk.BENCH_GL_AT, pk.BENCH_GL_AT.replace("4000", "4000.0")),
    }[case]
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1 and "".join(hit[0]["source"]).count(old) == 1, case
    hit[0]["source"] = "".join(hit[0]["source"]).replace(old, new).splitlines(keepends=True)
    with pytest.raises(AssertionError):
        pk.patch_bench(nb, args)


def _swap_lit(nb, marker, anchor, old, new):
    """Копия nb, в которой во встроенном литерале (с anchor) ячейки marker old заменено на new."""
    nb = copy.deepcopy(nb)
    pk.patch_literal(nb, marker, anchor, [(old, new)])
    return nb


@needs_src
@pytest.mark.parametrize("case", ["no_check", "check_moved", "final_not_last", "dump_after_rank2", "pseudo_comp",
                                  "no_e1_mask", "no_e1_gen", "no_ours_mask", "no_pc_mask", "no_runner_filter", "no_ident",
                                  "s1_kernel", "megayak", "s0_bank", "megayak_rows", "no_health", "health_moved",
                                  "health_e2_late", "no_gl_budget", "ice_budget_after", "answers"])
def test_check_bench_rejects(case):
    """check_bench: без ячейки контроля или не сразу после BASE, итоговый дамп не последний, дамп после rank2, подмена COMP
    на псевдотест, нет маски в Engine 1 / OURS / PubChem-канале / на выходе раннера Engine 2, нет PSEUDO-IDENT; модели,
    видевшие структуры бенчмарка (кернел S1, датасет megayak, файл S0 в коде, find() строк megayak); нет BENCH-HEALTH
    или она не сразу после движка (Engine 2 — после PSEUDO_ENG_FILL); бюджеты ICE / GLACIER не по размеру — ValueError."""
    nb, meta = _build(M7 + BENCH)
    args = _args(M7 + BENCH)
    pk.check_bench(nb, meta, args)
    cells = nb["cells"]
    i = _code_ix(nb, pk.BENCH_CHECK_MARK)[0]
    if case == "no_check":
        del cells[i]
    elif case == "check_moved":
        cells.insert(i - 2, cells.pop(i))
    elif case == "final_not_last":
        cells.insert(len(cells) - 2, cells.pop())
    elif case == "dump_after_rank2":
        cells.insert(len(cells) - 1, cells.pop(_code_ix(nb, DUMP_TAGS[0])[0]))
    elif case == "pseudo_comp":
        nb = _swap_cell(nb, pk.BENCH_COMP_MARK, pk.PSEUDO_COMP_OLD, pk.PSEUDO_COMP_NEW)
    elif case == "no_e1_mask":
        nb = _swap_cell(nb, pk.BENCH_E1_AT, pk.BENCH_E1_POOL, pk.BENCH_E1_AT)
    elif case == "no_e1_gen":
        nb = _swap_cell(nb, "POOLPOP_MU = 0.15", pk.BENCH_E1_BASE[0][1], pk.BENCH_E1_BASE_AT)
    elif case == "no_ours_mask":
        nb = _swap_lit(nb, "OURS_SRC = ", pk.BENCH_OURS_AT, pk.BENCH_OURS[0][1], pk.BENCH_OURS_AT)
    elif case == "no_pc_mask":
        nb = _swap_lit(nb, pk.PC_RUN_OLD, "_init_worker0 = init_worker", pk.BENCH_PC_V17[0][1], pk.BENCH_PC_V17[0][0])
    elif case == "no_runner_filter":
        nb = _swap_literal(nb, "E.find = _find", pk.BENCH_E2_RUNNER[1][1], pk.BENCH_E2_RUNNER[1][0])
    elif case == "no_ident":
        del cells[_code_ix(nb, DUMP_TAGS[1])[0]]
    elif case == "s1_kernel":
        meta = dict(meta, kernel_sources=meta["kernel_sources"] + ["kratosyan/casmi-e1fpnet-s1"])
    elif case == "megayak":
        meta = dict(meta, dataset_sources=meta["dataset_sources"] + [MEGAYAK])
    elif case == "s0_bank":
        nb = _swap_cell(nb, pk.E1_OWN_MARK, "'H/holdout_H.pt'", "'S0/fpnet_S0.pt'")
    elif case == "megayak_rows":
        nb = _swap_literal(nb, "os.environ['CASMI_E2_NOFP_OURS'], None", "os.environ['CASMI_E2_NOFP_OURS'], None",
                           "E.find('sim_rank_rows_nofp.npz'), None")
    elif case == "no_health":
        del cells[_code_ix(nb, f"{pk.BENCH_HEALTH_MARK}: ours ")[0]]
    elif case == "health_moved":
        cells.insert(_code_ix(nb, pk.BENCH_CHECK_MARK)[0], cells.pop(_code_ix(nb, f"{pk.BENCH_HEALTH_MARK}: pubchem ")[0]))
    elif case == "health_e2_late":
        h = cells.pop(_code_ix(nb, f"{pk.BENCH_HEALTH_MARK}: engine2 ")[0])
        cells.insert(_code_ix(nb, f"{pk.BENCH_HEALTH_MARK}: ours ")[0] + 1, h)
    elif case == "no_gl_budget":
        nb = _swap_cell(nb, pk.BENCH_GL_AT, pk.BENCH_GL[0][1], pk.BENCH_GL_AT)
    elif case == "ice_budget_after":
        nb = _swap_cell(nb, pk.BENCH_COMP_MARK, pk.BENCH_ICE_AT, "TOPN, ICE_LAM, ICE_PC = 60, 1.0, True\n")
    elif case == "answers":                                # ответы бенчмарка в строковой константе кода
        cells.insert(1, dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                             source=["_a = find('bench_answers.csv')  # комментарий bench_answers сам по себе не ошибка\n"]))
    with pytest.raises(ValueError, match="bench_answers" if case == "answers" else "--bench"):
        pk.check_bench(nb, meta, args)


def _bench_kernel_dir(root, files=None, layout="notebooks", drop_st=None):
    """Выход кернела kratosyan/casmi-bench (раскладка notebooks/<owner>/<slug> или /kaggle/input/<slug>): файлы K1;
    drop_st — счётчики удаления bench_info.json (по умолчанию — под игрушечный train test_bench_setup_on_fake_dir)."""
    inp = root / "input"
    d = inp / "notebooks" / "kratosyan" / "casmi-bench" if layout == "notebooks" else inp / "casmi-bench"
    d.mkdir(parents=True)
    test = pd.DataFrame(dict(molecule_id=["b_00000001", "b_00000001", "b_00000002"], spectrum_id=["s1", "s2", "s3"],
                             precursor_mz=[181.05, 181.05, 195.08], adduct=["[M+H]+"] * 3, instrument_type=["timsTOF"] * 3))
    test.to_parquet(d / "bench_test.parquet", index=False)
    pd.DataFrame(dict(molecule_id=["b_00000001", "b_00000002"], smiles="CCO")).to_csv(d / "bench_sample_submission.csv",
                                                                                     index=False)
    (d / "bench_drop.json").write_text(json.dumps(files or dict(all=["AAAAAAAAAAAAAA"],
                                                                 by_lib={"enveda-np-examples": ["BBBBBBBBBBBBBB"]})))
    (d / "bench_mask.json").write_text(json.dumps(dict(c2b=["KC2B", "IKC2B"], c3=["KC3"])))
    (d / "bench_info.json").write_text(json.dumps(dict(seed=0, counts={"1": 1, "3": 1}, drop=drop_st or dict(
        rows=3, removed=2, removed_by_lib=1, collateral=0, n_all=1, n_by_lib={"enveda-np-examples": 1}, c1_starved=[]))))
    (d / "bench_answers.csv").write_text("molecule_id,smiles\nb_00000001,CCO\n")
    return inp, d


def _toy_train(path, groups, dictionary=False):
    """train.parquet: группы row group'ов из (ingest_lib, inchikey14) + колонки спектра; dictionary — строковые колонки
    словарями (как pandas category: тип в схеме arrow файла)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    st = pa.dictionary(pa.int32(), pa.string()) if dictionary else pa.string()
    schema = pa.schema([("ingest_lib", st), ("inchikey14", st), ("precursor_mz", pa.float64()),
                        ("ms2_mzs", pa.list_(pa.float64()))])
    with pq.ParquetWriter(path, schema) as w:
        for g in groups:
            w.write_table(pa.table(dict(ingest_lib=pa.array([r[0] for r in g]).cast(st),
                                        inchikey14=pa.array([r[1] for r in g], pa.string()).cast(st),
                                        precursor_mz=[float(i) for i in range(len(g))],
                                        ms2_mzs=[[50.0, 60.0 + i] for i in range(len(g))]), schema=schema),
                          row_group_size=len(g))


@pytest.mark.parametrize("dictionary", [False, True])
def test_bench_filter_train(dictionary, tmp_path):
    """Фильтр train бенчмарка (функция ячейки настройки): уходит строка с inchikey14 из all (любая библиотека) и пара
    (ingest_lib, inchikey14) из by_lib (класс 1: строки np-examples, копии в публичных библиотеках остаются); row group —
    группа в группу (пустые пропускаются), схема и данные прочих строк — те же; счётчики сходятся, остаток проверен по
    копии с диска; колонки-словари (pandas category) — так же."""
    import pyarrow.parquet as pq
    f = _bench_fn("_bench_filter_train")
    A, B, C = "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"
    src, dst = tmp_path / "train.parquet", tmp_path / "out" / "train.parquet"
    _toy_train(src, [[("gnps", A), ("enveda-np-examples", A), ("enveda-np-examples", B), ("massbank", B), ("gnps", C),
                      ("gnps", None)],
                     [("enveda-np-examples", A)],
                     [("enveda-180", C), ("enveda-np-examples", C), ("riken", B)]], dictionary=dictionary)
    st = f(str(src), str(dst), dict(all=[A], by_lib={"enveda-np-examples": [B], "riken": []}))
    assert st == dict(row_groups=3, rows=10, kept=6, removed=4, removed_all=3, removed_by_lib_only=1, written=6, left=0)
    pf = pq.ParquetFile(dst)
    assert pf.num_row_groups == 2 and [pf.metadata.row_group(i).num_rows for i in range(2)] == [3, 3]
    assert pf.schema_arrow == pq.ParquetFile(src).schema_arrow
    t = pf.read().to_pylist()
    assert [(r["ingest_lib"], r["inchikey14"]) for r in t] == [("massbank", B), ("gnps", C), ("gnps", None),
                                                               ("enveda-180", C), ("enveda-np-examples", C), ("riken", B)]
    assert [r["ms2_mzs"] for r in t] == [[50.0, 63.0], [50.0, 64.0], [50.0, 65.0], [50.0, 60.0], [50.0, 61.0], [50.0, 62.0]]
    st = f(str(src), str(tmp_path / "o2" / "t.parquet"), dict(all=[], by_lib={}))   # пустой drop — копия как есть
    assert (st["kept"], st["removed"], pq.ParquetFile(tmp_path / "o2" / "t.parquet").num_row_groups) == (10, 0, 3)
    st = f(str(src), str(tmp_path / "o3" / "t.parquet"), dict(all=[A, B, C], by_lib={}))   # всё ушло — пустая копия
    n_rg = pq.ParquetFile(tmp_path / "o3" / "t.parquet").num_row_groups
    assert (st["kept"], st["written"], st["left"], n_rg) == (1, 1, 0, 1)


def _run_bench_setup(t_inp, work, tmp, comp):
    """Блок BENCH ячейки настройки на поддельных /kaggle/input, /kaggle/working и /tmp/casmi_bench (COMP — каталог с
    train.parquet конкурса); глобальные имена — как в ячейке настройки до него."""
    work.mkdir(exist_ok=True)
    src = (_bench_template().replace("/kaggle/input", str(t_inp)).replace("/kaggle/working", str(work))
           .replace("/tmp/casmi_bench", str(tmp)))
    g = {"os": os, "glob": glob, "json": json, "time": time, "T0": time.time(), "COMP": str(comp), "ICE_BUDGET": 5400,
         "find": lambda p: str(comp / p),
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}
    exec(compile(src, "bench_setup", "exec"), g)
    return g


def test_bench_setup_on_fake_dir(tmp_path, monkeypatch):
    """Блок BENCH ячейки настройки: COMP → /kaggle/working/pseudo_comp (тест и sample — копии файлов бенчмарка, train —
    ссылка на отфильтрованную копию в /tmp), маски — BENCH_MASK и файл CASMI_BENCH_MASK (v2 — пустая, если её нет в
    bench_mask.json), BENCH_INFO (sha256 файлов, размеры drop / mask, счётчики фильтра — те же, что у кернела бенчмарка,
    бюджеты, bench_info.json) сериализуемо; ICE_BUDGET — × молекул / BENCH_REF_MOLS; ответы не читаются."""
    monkeypatch.setenv("CASMI_BENCH_MASK", "unset")
    inp, d = _bench_kernel_dir(tmp_path)
    comp = tmp_path / "comp"
    comp.mkdir()
    _toy_train(comp / "train.parquet", [[("gnps", "AAAAAAAAAAAAAA"), ("enveda-np-examples", "BBBBBBBBBBBBBB"),
                                         ("gnps", "BBBBBBBBBBBBBB")]])
    work, tmp = tmp_path / "working", tmp_path / "tmp_bench"
    g = _run_bench_setup(inp, work, tmp, comp)
    pc = work / "pseudo_comp"
    assert g["COMP"] == str(pc) and os.readlink(pc / "train.parquet") == str(tmp / "train.parquet")
    assert (pc / "test.parquet").read_bytes() == (d / "bench_test.parquet").read_bytes()
    assert (pc / "sample_submission.csv").read_bytes() == (d / "bench_sample_submission.csv").read_bytes()
    assert pd.read_parquet(pc / "train.parquet").inchikey14.tolist() == ["BBBBBBBBBBBBBB"]
    assert g["BENCH_MASK"] == {"c2b": {"KC2B", "IKC2B"}, "c3": {"KC3"}, "v2": set()}
    assert os.environ["CASMI_BENCH_MASK"] == str(work / "bench_mask.json")
    assert json.load(open(work / "bench_mask.json")) == {"c2b": ["IKC2B", "KC2B"], "c3": ["KC3"], "v2": []}
    assert g["BENCH_MOLS"] == ["b_00000001", "b_00000002"] and g["BENCH_BUDGET_SCALE"] == 2 / pk.BENCH_REF_MOLS
    assert g["ICE_BUDGET"] == round(5400 * 2 / pk.BENCH_REF_MOLS) == 27
    info = g["BENCH_INFO"]
    assert info["kernel"] == "kratosyan/casmi-bench" and info["dir"] == str(d)
    assert info["drop"] == {"all": 1, "by_lib": {"enveda-np-examples": 1}} and info["mask"] == {"c2b": 2, "c3": 1, "v2": 0}
    assert info["train"]["kept"] == info["train"]["written"] == 1 and info["train"]["removed"] == 2
    assert info["info"]["seed"] == 0 and info["budget"] == dict(molecules=2, ref_molecules=pk.BENCH_REF_MOLS,
                                                                scale=2 / pk.BENCH_REF_MOLS, ice=27)
    assert set(info["sha256"]) == set(pk.BENCH_FILES) and "bench_answers.csv" not in info["sha256"]
    json.dumps(info)
    (d / "bench_mask.json").write_text(json.dumps(dict(c2b=["KC2B"], c3=["KC3"], v2=["KV2", "IKV2"])))
    g = _run_bench_setup(inp, work, tmp, comp)                      # повторный запуск: ссылка пересоздаётся; маска v2
    assert os.readlink(pc / "train.parquet") == str(tmp / "train.parquet")
    assert g["BENCH_MASK"]["v2"] == {"KV2", "IKV2"} and json.load(open(work / "bench_mask.json"))["v2"] == ["IKV2", "KV2"]


@pytest.mark.parametrize("case,match", [("no_mask", "файл"), ("two_tests", "файл"), ("clash", "find"),
                                        ("no_kernel", "не подключён"), ("ambiguous", "неоднозначен"),
                                        ("bad_drop", "формат drop"), ("drop_mismatch", "разошлось"),
                                        ("no_drop_stats", "разошлось")])
def test_bench_setup_asserts(case, match, tmp_path, monkeypatch):
    """Громкие assert блока BENCH (вне try): нет файла бенчмарка или их два, в выходе — имя, которое find() ищет по всем
    датасетам (train.parquet), кернел не подключён или его каталог неоднозначен, drop без by_lib, удаление строк train
    разошлось со счётчиками кернела бенчмарка (или их нет в bench_info.json)."""
    monkeypatch.setenv("CASMI_BENCH_MASK", "unset")
    inp, d = _bench_kernel_dir(tmp_path, layout="flat" if case == "ambiguous" else "notebooks",
                               drop_st=dict(rows=1, removed=0, removed_by_lib=0) if case != "drop_mismatch" else None)
    comp = tmp_path / "comp"
    comp.mkdir()
    _toy_train(comp / "train.parquet", [[("gnps", "CCCCCCCCCCCCCC")]])
    if case == "no_mask":
        (d / "bench_mask.json").unlink()
    elif case == "two_tests":
        (d / "old").mkdir()
        (d / "old" / "bench_test.parquet").write_bytes(b"x")
    elif case == "clash":
        (d / "train.parquet").write_bytes(b"x")
    elif case == "no_kernel":
        import shutil
        shutil.rmtree(d)
    elif case == "ambiguous":
        (inp / "datasets" / "x" / "casmi-bench").mkdir(parents=True)
    elif case == "bad_drop":
        (d / "bench_drop.json").write_text(json.dumps(dict(all=[])))
    elif case == "no_drop_stats":
        (d / "bench_info.json").write_text(json.dumps(dict(seed=0)))
    with pytest.raises(AssertionError, match=match):
        _run_bench_setup(inp, tmp_path / "working", tmp_path / "tmp_bench", comp)


def _bench_defs(g, *names):
    """Функции names блока BENCH ячейки настройки — в пространство имён g (глобальные имена ноутбука — оттуда)."""
    tree = ast.parse(_bench_template())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(fns) == len(names), names
    exec(compile(ast.Module(fns, []), "bench_defs", "exec"), g)
    return g


def _run_bench_check(tmp_path, eng, pc, base, ours=True, pc_e1=True, sides=None, extra=None):
    """Ячейка контроля бенчмарка на игрушечных списках; ours — в сборке есть OURS (OURS_SRC, его список), pc_e1 —
    PubChem-канал (PC_E1_INFO); sides — {файл: json} в /kaggle/working (по умолчанию — отчёты раннеров без утечек);
    extra — ещё глобальные имена (E1_OWN_INFO, BENCH_E1_GEN, BENCH_INFO, BENCH_MOLS); bench_health — из ячейки настройки,
    молекулы бенчмарка — молекулы BASE."""
    work = tmp_path / "working"
    work.mkdir(exist_ok=True)
    for f in work.glob("*_bench.json"):
        f.unlink()
    for f, v in (sides if sides is not None else {
            "eng_lists_bench.json": dict(pool_masked=2, dropped=0, mask=3),
            "ours_lists_bench.json": dict(external_masked=2, pool=10, leaks=0, lit_c2b=1),
            "pc_lists_bench.json": dict(pool_rows_masked=1)}).items():
        (work / f).write_text(json.dumps(v))
    g = {"json": json, "BENCH_MASK": {"c2b": {"KC2B"}, "c3": {"KC3"}, "v2": {"KV2"}}, "BENCH_INFO": {}, "ENG": eng,
         "PC": pc, "BASE": base, "OURS": {"m1": ["X"]} if ours else {}, "BENCH_MOLS": sorted(base),
         "BENCH_MIN_LISTS": pk.BENCH_MIN_LISTS, **(dict(OURS_SRC="") if ours else {}),
         **(dict(PC_E1_INFO={}) if pc_e1 else {}), **(extra or {})}
    _bench_defs(g, "bench_health")
    exec(compile(pk.BENCH_CHECK_CELL.replace("/kaggle/working", str(work)), "bench_check", "exec"), g)
    return g


def test_bench_check_cell(tmp_path):
    """Ячейка контроля: Engine 2 / OURS — без c2b ∪ c3, пул Engine 1 — без c2b ∪ c3 ∪ v2, PubChem — без c3 (c2b и v2
    законны), сгенерированные Engine 1 ('|gen') — только счётчик; каждый подпроцесс сборки отчитался о маске — и с пустым
    списком (сбой подпроцесса); BASE — список у доли ≥ BENCH_MIN_LISTS молекул; снимок ключей хвоста BASE и
    сгенерированных — для дампа. Утечка, отчёта нет или BASE пуст — AssertionError."""
    eng = {"m1": {"smiles": ["a", "b"], "keys": ["K1", "K2"]}, "m2": {"smiles": [], "keys": []}}
    pc = {"m1": {"pc": ["c", "d"], "pc_keys": ["KC2B", "KV2"]}}
    base = {"m1": (["a", "g"], ["K1", "KC3"], 0.5, [1.0, 0.5], ["C2", "C2|gen"])}
    g = _run_bench_check(tmp_path, eng, pc, base, extra=dict(n_err=0))
    assert g["BENCH_INFO"]["leaks"] == dict(engine2=0, pubchem=0, engine1=0, ours=0)
    assert (g["BENCH_INFO"]["check"]["pubchem_c2b"], g["BENCH_INFO"]["check"]["pubchem_v2"]) == (1, 1)
    assert g["BENCH_INFO"]["check"]["engine1_generated"] == 1 and g["BENCH_INFO"]["check"]["engine1_errors"] == 0
    assert g["BASE_TAIL_KEYS"] == {"m1": ["K1", "KC3"]} and g["BASE_GEN"] == {"m1": ["KC3"]}
    assert g["BENCH_INFO"]["health"]["base"] == dict(lists=1, molecules=1, report=None)
    for kw in (dict(eng={"m1": {"smiles": ["a"], "keys": ["KC2B"]}}), dict(pc={"m1": {"pc": ["c"], "pc_keys": ["KC3"]}}),
               dict(base={"m1": (["a"], ["KC2B"], 0.5, [1.0], ["C2"])}),
               dict(base={"m1": (["a"], ["KV2"], 0.5, [1.0], ["C2"])}),          # v2 — вне окон Engine 1
               dict(base={"m1": ([], [], 0.0, [], [])}),                           # BASE пуст (Engine 1 упал)
               dict(sides={"eng_lists_bench.json": dict(pool_masked=0, dropped=0, mask=3),
                           "ours_lists_bench.json": dict(leaks=1), "pc_lists_bench.json": dict(pool_rows_masked=1)}),
               dict(sides={"ours_lists_bench.json": dict(leaks=0), "pc_lists_bench.json": dict(pool_rows_masked=1)}),
               dict(sides={"eng_lists_bench.json": dict(pool_masked=0, dropped=0, mask=3),
                           "ours_lists_bench.json": dict(leaks=0)}),
               dict(sides={"eng_lists_bench.json": dict(pool_masked=0, dropped=0, mask=3),
                           "pc_lists_bench.json": dict(pool_rows_masked=1)}),
               # сбой подпроцессов (ячейки движков его глотают: пустые списки, отчёта нет) — не проходит
               dict(eng={"m1": {"smiles": [], "keys": []}}, pc={}, ours=False, sides={}),
               dict(pc={}, sides={"eng_lists_bench.json": dict(pool_masked=0, dropped=0, mask=3),
                                  "ours_lists_bench.json": dict(leaks=0)})):
        with pytest.raises(AssertionError, match="BENCH"):
            _run_bench_check(tmp_path, **dict(dict(eng=eng, pc=pc, base=base), **kw))
    # в сборке нет OURS и PubChem-канала: их отчёты не нужны, Engine 2 — нужен
    _run_bench_check(tmp_path, eng, {}, base, ours=False, pc_e1=False,
                     sides={"eng_lists_bench.json": dict(pool_masked=0, dropped=0, mask=3)})
    # E1-lite: сгенерированные — по BENCH_E1_GEN ячейки BASE (pid < 0), а не по форме; маска движка обязана стоять
    base1 = {"m1": (["a", "g"], ["K1", "KC3"], 0.5, [1.0, 0.5], ["C2", "C2"])}
    g = _run_bench_check(tmp_path, eng, pc, base1, extra=dict(E1_OWN_INFO={}, BENCH_E1_GEN={"m1": ["KC3"]},
                                                               BENCH_INFO={"e1_pool_rows_masked": 3}))
    assert g["BENCH_INFO"]["check"]["engine1_generated"] == 1 and g["BASE_GEN"] == {"m1": ["KC3"]}
    for extra in (dict(E1_OWN_INFO={}, BENCH_E1_GEN={"m1": []}, BENCH_INFO={"e1_pool_rows_masked": 3}),
                  dict(E1_OWN_INFO={}, BENCH_E1_GEN={"m1": ["KC3"]}, BENCH_INFO={}),
                  dict(E1_OWN_INFO={}, BENCH_INFO={"e1_pool_rows_masked": 3})):
        with pytest.raises(AssertionError, match="BENCH"):
            _run_bench_check(tmp_path, eng, pc, base1 if "BENCH_E1_GEN" in extra else base, extra=extra)


def test_bench_health(tmp_path):
    """bench_health (ячейка настройки; ячейки BENCH-HEALTH после движков): список у доли ≥ BENCH_MIN_LISTS молекул
    бенчмарка, отчёт раннера прочитан, поля need есть, поля zero — нули; сводка — BENCH_INFO['health']. Иначе
    AssertionError (сбой подпроцесса: пустые списки, нет отчёта)."""
    rep = tmp_path / "x_bench.json"
    rep.write_text(json.dumps(dict(pool_masked=3, leaks=0)))
    mols = [f"b_{i}" for i in range(10)]
    g = _bench_defs({"json": json, "BENCH_MOLS": mols, "BENCH_MIN_LISTS": 0.9, "BENCH_INFO": {}}, "bench_health")
    lists = {m: ["x"] for m in mols[:9]}
    h = g["bench_health"]("engine2", dict(lists, b_9=[]), str(rep), need=("pool_masked",), zero=("leaks",))
    assert h == dict(lists=9, molecules=10, report=dict(pool_masked=3, leaks=0))
    assert g["BENCH_INFO"]["health"]["engine2"] == h
    g["bench_health"]("pubchem", {m: {"pc": []} for m in mols})          # PubChem: запись есть, список может быть пуст
    for args, kw in (((dict(list(lists.items())[:8]),), {}),                       # 8 из 10 < 0.9
                     (({},), {}),                                                  # сбой: списков нет
                     ((lists, str(tmp_path / "none.json")), dict(need=("pool_masked",))),   # отчёта нет
                     ((lists, str(rep)), dict(need=("dropped",))),
                     ((lists, str(rep)), dict(zero=("pool_masked",)))):
        with pytest.raises(AssertionError, match="не отработал"):
            g["bench_health"]("x", *args, **kw)


def test_bench_engine2_pool_block(tmp_path, monkeypatch):
    """Правка build_pool Engine 2: записи пула с ключом из c2b ∪ c3 (файл CASMI_BENCH_MASK) — не в пуле (good = False),
    счётчик — BENCH_POOL_MASKED модуля; без переменной окружения — всё как было."""
    block = textwrap.dedent(pk.BENCH_E2_POOL[0][1])
    keys = np.array(["K1", "KC2B", "IKC3", "K4"], dtype=object)
    mass = np.array([100.0, 200.0, np.nan, 300.0])
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps(dict(c2b=["KC2B"], c3=["IKC3"])))
    logs = []
    for env, want, n in ((None, [True, True, False, True], 0), (str(mask), [True, False, False, True], 2)):
        if env:
            monkeypatch.setenv("CASMI_BENCH_MASK", env)
        else:
            monkeypatch.delenv("CASMI_BENCH_MASK", raising=False)
        g = {"np": np, "pd": pd, "os": os, "keys": keys, "mass": mass, "log": logs.append}
        exec(compile(block, "e2_pool", "exec"), g)
        assert g["good"].tolist() == want and g["BENCH_POOL_MASKED"] == n
    assert logs == ["BENCH: masked pool structures 0", "BENCH: masked pool structures 2"]


@needs_src
def test_bench_engine2_runner(tmp_path, monkeypatch):
    """Раннер Engine 2 сборки бенчмарка на заглушке движка: E.main получает строки nofp из CASMI_E2_NOFP_OURS, кандидаты
    с ключом из масок сняты с выхода (страховка), отчёт — eng_lists_bench.json (pool_masked движка, dropped, mask)."""
    nb, _ = _build(M7 + BENCH)
    src = _eng_sources(nb)
    d = tmp_path / "eng"
    d.mkdir()
    for k, v in src.items():
        (d / k).write_text(v)
    rec = tmp_path / "main_args.json"
    stub = _engine_stub(src, rec).replace("POOL = {'smiles': []}", "POOL = {'smiles': ['A', 'KC3', 'B', 'KC2B']}")
    stub = stub.replace("    return {}, [], {'pv': {}, 'ours': {}, 'pair_lambda': {}}\n",
                        "    import numpy as np\n"
                        "    return {}, [dict(mid='m1', cand=np.arange(4))], {'pv': None, 'ours': {'m1': np.array([4., 3, 2, 1])}}\n"
                        "BENCH_POOL_MASKED = 5\n")
    (d / "casmi_engine.py").write_text(stub)
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps(dict(c2b=["KC2B"], c3=["KC3"])))
    rows = tmp_path / "sim_rank_rows_nofp_ours.npz"
    rows.write_bytes(b"x")
    out = tmp_path / "lists.json"
    env = dict(os.environ, CASMI_BENCH_MASK=str(mask), CASMI_E2_NOFP_OURS=str(rows))
    r = subprocess.run([sys.executable, str(d / "eng_runner.py"), "t", "tr", "ss", str(out)], capture_output=True,
                       text=True, timeout=120, cwd=str(d), env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.load(open(rec)) == dict(ours=str(rows), pv=None, fp=[], pair=None)
    assert json.load(open(out)) == {"m1": {"smiles": ["A", "B"], "keys": ["A", "B"]}}
    assert json.load(open(tmp_path / "lists_bench.json")) == dict(pool_masked=5, dropped=2, mask=2)
    env.pop("CASMI_BENCH_MASK")                                          # без маски — прежний выход
    r = subprocess.run([sys.executable, str(d / "eng_runner.py"), "t", "tr", "ss", str(out)], capture_output=True,
                       text=True, timeout=120, cwd=str(d), env=env)
    assert r.returncode == 0 and json.load(open(out))["m1"]["smiles"] == ["A", "KC3", "B", "KC2B"]


def test_bench_ours_block(tmp_path, monkeypatch):
    """Правка раннера OURS: из внешнего пула уходят COCONUT с ключом метрики или inchikey14 из c2b ∪ c3 и записи литслоя
    ('PC:…') из c3; у c2b из COCONUT возвращается копия литслоя (structure_meta её отбросила); отчёт пула —
    <OURS_OUT>_bench.json (утечки — по тому же правилу)."""
    block = textwrap.dedent(pk.BENCH_OURS[0][1])
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps(dict(c2b=["K2B", "IK2B"], c3=["K3", "IK3"])))
    monkeypatch.setenv("CASMI_BENCH_MASK", str(mask))
    monkeypatch.setenv("OURS_OUT", str(tmp_path / "ours_lists.json"))
    cols = ["metric_key", "inchikey14", "smiles", "formula", "mass"]
    coco = pd.DataFrame([["K1", "IK1", "a", "F", 1.0], ["K2B", "IK2B", "b", "F", 2.0], ["X3", "IK3", "c", "F", 3.0]],
                        columns=cols)
    lit_all = pd.DataFrame([["PC:IK2B", "IK2B", "b2", "F", 2.0, 1], ["PC:IK3", "IK3", "c2", "F", 3.0, 0],
                            ["PC:IK5", "IK5", "e", "F", 5.0, 0], ["PC:IK1", "IK1", "a2", "F", 1.0, 1]],
                           columns=cols + ["in_coconut"])
    external = pd.concat([coco, lit_all.loc[lit_all.in_coconut == 0, cols]], ignore_index=True)

    def build_pool(cache, mask_, ext, meta):
        return SimpleNamespace(keys=ext["metric_key"].to_numpy(), ik14=ext["inchikey14"].to_numpy())
    g = {"json": json, "os": os, "np": np, "pd": pd, "external": external, "lit": lit_all, "cache": None,
         "struct_meta": None, "features": SimpleNamespace(build_pool=build_pool)}
    exec(compile(block, "ours_bench", "exec"), g)
    assert g["external"]["metric_key"].tolist() == ["K1", "PC:IK5", "PC:IK2B"]
    rep = json.load(open(tmp_path / "ours_lists_bench.json"))
    assert rep == dict(external_masked=3, pool=3, leaks=0, lit_c2b=1)
    monkeypatch.delenv("CASMI_BENCH_MASK")                          # без маски — внешний пул как был, отчёта нет
    (tmp_path / "ours_lists_bench.json").unlink()
    g = dict(g, external=external.copy())
    exec(compile(block, "ours_bench", "exec"), g)
    assert g["external"].equals(external) and not (tmp_path / "ours_lists_bench.json").exists()


def test_bench_pc_v17_pool_keys(tmp_path, monkeypatch):
    """Правка V17_PATCH: pool_keys воркера PubChem — без c2b (законный кандидат PubChem) и с c3 (исключён везде)."""
    v17 = pk.BENCH_PC_V17[0][1]
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps(dict(c2b=["P2B"], c3=["Q3"])))
    W = {}

    def init0(*a):
        W["pool_keys"] = {"P1", "P2B"}
    src = "def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):\n" + v17
    g = {"os": os, "_W": W, "_init_worker0": init0}
    exec(compile(src, "v17", "exec"), g)
    monkeypatch.setenv("CASMI_BENCH_MASK", str(mask))
    g["init_worker"]("pc", "bits", "meta")
    assert W["pool_keys"] == {"P1", "Q3"}
    monkeypatch.delenv("CASMI_BENCH_MASK")
    g["init_worker"]("pc", "bits", "meta")
    assert W["pool_keys"] == {"P1", "P2B"}


@needs_src
def test_bench_pc_channel_end_to_end(tmp_path, monkeypatch):
    """Ячейки PC-E1 (--holdout-models: оба слота — H) и канала E006 сборки бенчмарка на игрушечных входах (как
    test_pc_e1_runner_end_to_end): с маской аспирин (в пуле, c2b) попадает в список PubChem своей молекулы, а его строка
    пула — не в best_pool_fz (окно из одних масок → NaN); изомер кофеина вне пула (c3) не попадает никуда; отчёт
    раннера — pc_lists_bench.json. Без маски — как прежде."""
    pytest.importorskip("rdkit")
    torch = pytest.importorskip("torch")
    from prepare_kaggle_pcchan import TOY_POOL, TOY_PUBCHEM, _mass, _spectra

    from casmi.e1 import chem as e1chem
    from casmi.e1 import fpnet as e1fpnet
    t = _pc_e1_inputs(tmp_path, port=config.PROJECT_ROOT / "src" / "casmi" / "e1")
    bits = np.arange(0, e1chem.FP_RAW_BITS, 256)
    torch.manual_seed(0)
    e1fpnet.save_ckpt(str(t["k0"] / "H" / "holdout_H.pt"), e1fpnet.FPNet(len(bits), d=16, layers=1, heads=2), step=1)
    pool = t["pool"]
    pm = pd.DataFrame({"smiles": TOY_POOL, "mass": [_mass(s) for s in TOY_POOL],
                       "key": [e1chem.score_key(s) for s in TOY_POOL]}).sort_values("mass", kind="stable")
    pm.to_parquet(pool / "pool_meta.parquet")
    np.save(pool / "fp_bits.npy", bits)
    np.save(pool / "pool_fp.npy", np.packbits(np.stack([e1chem.raw_fingerprint(s)[bits] for s in pm.smiles]), axis=1))
    store = t["pop"] / "casmi26-pubchem-tier"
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
    asp, iso = e1chem.score_key("CC(=O)OC1=CC=CC=C1C(=O)O"), e1chem.score_key("CC1=NC2=C(N1)C(=O)N(C)C(=O)N2C")
    assert asp in set(pm.key) and iso not in set(pm.key)
    mask = tmp_path / "mask.json"
    mask.write_text(json.dumps(dict(c2b=[asp], c3=[iso])))
    nb = _build(M7 + BENCH)[0]
    res = {}
    for name, env in (("bench", str(mask)), ("plain", None)):
        work = tmp_path / f"working_{name}"
        if env:
            monkeypatch.setenv("CASMI_BENCH_MASK", env)
        else:
            monkeypatch.delenv("CASMI_BENCH_MASK", raising=False)
        g = _run_pc_e1_cell(nb, t, work, monkeypatch, pool=pool, pc_dir=store)
        assert {k: v["file"] for k, v in g["PC_E1_INFO"]["models"].items()} == {"fpnet_0.pt": "H/holdout_H.pt",
                                                                                 "fpnet_1.pt": "H/holdout_H.pt"}
        assert len({os.path.realpath(p) for p in pathlib.Path(g["V3MOD"]).iterdir()}) == 1
        monkeypatch.chdir(work)
        g.update(COMP=str(comp))
        exec(compile(_cell(nb, pk.PC_RUN_OLD).replace("/kaggle/working", str(work)), "pc_channel", "exec"), g)
        assert sorted(g["PC"]) == ["m0", "m1", "m2"], (g["rr"].stdout[-2000:], g["rr"].stderr[-3000:])
        res[name] = (g["PC"], work)
    pcb, work = res["bench"]
    pcp, _ = res["plain"]
    assert asp in pcb["m1"]["pc_keys"] and asp not in pcp["m1"]["pc_keys"]
    assert not np.isfinite(pcb["m1"]["best_pool_fz"]) and np.isfinite(pcp["m1"]["best_pool_fz"])
    assert all(iso not in v["pc_keys"] for v in pcb.values())
    assert pcb["m2"]["best_pool_fz"] == pcp["m2"]["best_pool_fz"]
    assert json.load(open(work / "pc_lists_bench.json")) == dict(pool_rows_masked=1)
    assert json.load(open(res["plain"][1] / "pc_lists_bench.json")) == dict(pool_rows_masked=0)


@needs_src
def test_bench_engine1_world(tmp_path):
    """Ячейки E1-OWN, кода движка, движка и BASE сборки бенчмарка (--holdout-models: банк — H) на игрушечном мире
    (_e1own_world): маска c3 с ключом истинной m2 убирает её строку пула из окна (в BASE m2 её нет, кроме
    сгенерированной), m7 не тронута; банк — H/holdout_H.pt."""
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("rdkit")
    flags = M4 + ["--bench", "casmi-bench", "--holdout-models", "--e2-nofp-ours"]
    import test_e1_sim as ts
    from casmi.e1 import chem as e1chem
    k2 = None
    for sid, (smi, _) in ts.TRAIN.items():
        if sid == 2:
            k2 = e1chem.score_key(e1chem.standardize_smiles(smi))
    between = (f"BENCH_MASK = {{'c2b': set(), 'c3': {{{k2!r}}}, 'v2': set()}}\nBENCH_INFO = {{}}\nimport atexit\n"
               "atexit.register(lambda: json.dump(dict(gen=globals().get('BENCH_E1_GEN'), info=BENCH_INFO), "
               "open('bench_e1.json', 'w')))\n")
    r, out, t, w = _e1own_world(tmp_path, flags, between=between)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert out["info"]["s0"]["path"] == str(t["k0"] / "H" / "holdout_H.pt") and out["n_err"] == 0
    assert "engine FP bank: our holdout H" in r.stdout and "BENCH: E1 pool rows masked (c2b + c3 + v2) 1" in r.stdout
    smis, keys, _, _, forms = out["base"]["m2"]
    assert all(k != k2 or f.endswith("|gen") for k, f in zip(keys, forms)), (keys, forms)
    assert w["st"].loc[7, "key"] in out["base"]["m7"][1]
    side = json.load(open(tmp_path / "working" / "bench_e1.json"))
    assert side["info"] == {"e1_pool_rows_masked": 1} and sorted(side["gen"]) == ["m2", "m7"]
    assert (k2 in keys) == (k2 in side["gen"]["m2"]) and all(f.endswith("|gen") == (k in side["gen"]["m2"])
                                                             for k, f in zip(keys, forms))


@needs_src
def test_holdout_models_cells(tmp_path, monkeypatch):
    """--holdout-models без бенчмарка (m7 + флаг): ячейка E1-OWN ищет H/holdout_H.pt, движок проверяет имя H, PubChem —
    оба слота H из одного кернела (assert одной sha256 вместо двух); на поддельном /kaggle/input ячейка PC-E1 ссылается
    обоими слотами на H; S1 не подключён."""
    nb, meta = _build(M7 + ["--holdout-models"])
    assert "kratosyan/casmi-e1fpnet-s1" not in meta["kernel_sources"]
    e1 = _cell(nb, pk.E1_OWN_MARK)
    assert "('H/holdout_H.pt', 'ranker_e1lite_v3.pkl')" in e1
    eng = _cell(nb, E1_ENGINE_HEAD)
    for _, new in pk.HOLDOUT_E1_ENGINE:
        assert eng.count(new) == 1, new
    pc = _cell(nb, pk.PC_E1_MARK)
    assert pk.HOLDOUT_PC_SHA_NEW in pc and pk.HOLDOUT_PC_SHA_OLD not in pc
    assert "PC_E1_KERNELS, PC_E1_MODELS, PC_E1_CODE = ('casmi-e1fpnet-hs0', 'casmi-e1fpnet-hs0'), ('H/holdout_H.pt', " \
           "'H/holdout_H.pt')" in pc
    assert pk.HOLDOUT_PC_DOC in _cell(nb, pk.PC_RUN_OLD)
    pk.check_e1_own(nb)
    t = _pc_e1_inputs(tmp_path)
    g = _run_pc_e1_cell(nb, t, tmp_path / "working", monkeypatch)
    v3mod = pathlib.Path(g["V3MOD"])
    assert [os.readlink(v3mod / f) for f in ("fpnet_0.pt", "fpnet_1.pt")] == [str(t["k0"] / "H" / "holdout_H.pt")] * 2
    assert {m["sha256"] for m in g["PC_E1_INFO"]["models"].values()} == {hashlib.sha256(b"h").hexdigest()}
    nb0 = _build(M7)[0]                                                  # без флага: два одинаковых файла — assert
    (t["k1"] / "S1" / "fpnet_S1.pt").write_bytes(b"s0")
    with pytest.raises(AssertionError, match="один файл"):
        _run_pc_e1_cell(nb0, t, tmp_path / "working2", monkeypatch)


def _e2nofp_inputs(root, rows_slug="casmi-e2rows-long", owner="kratosyan"):
    """/kaggle/input для ячейки E2-NOFP-OURS: выход кернела строк (notebooks/<owner>/<slug>: настоящий выход
    e2rows.merge) и данные."""
    inp = root / "input"
    rwd = inp / "notebooks" / owner / rows_slug
    rwd.mkdir(parents=True)
    _e2rows_merge(rwd, root)
    (inp / "datasets" / "prvsiyan" / "coconut-casmi26-candidates").mkdir(parents=True)
    return dict(inp=inp, rwd=rwd)


def _run_e2nofp_cell(nb, t, work):
    work.mkdir(exist_ok=True)
    src = _cell(nb, pk.E2NOFP_OURS_MARK).replace("/kaggle/input", str(t["inp"])).replace("/kaggle/working", str(work))
    g = {"os": os, "glob": glob, "json": json, "time": time, "T0": time.time(),
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}
    exec(compile(src, "e2nofp", "exec"), g)
    return g


@needs_src
def test_e2_nofp_ours_cell(tmp_path, monkeypatch):
    """Ячейка E2-NOFP-OURS на поддельном /kaggle/input (настоящий выход e2rows.merge): путь строк nofp — в
    CASMI_E2_NOFP_OURS, E2_NOFP_OURS_INFO (sha256, форма) — в run_manifest; megayak подключён, его файл где угодно,
    файла нет или их два, чужие блоки — громкий assert."""
    monkeypatch.setenv("CASMI_E2_NOFP_OURS", "unset")
    nb, meta = _build(M7 + ["--e2-nofp-ours"])
    assert meta["kernel_sources"][-1] == "kratosyan/casmi-e2rows-long" and MEGAYAK not in meta["dataset_sources"]
    assert "e2_nofp_ours=E2_NOFP_OURS_INFO" in _cell(nb, pk.PC_OURS_MANIFEST_AT)
    assert _code_ix(nb, pk.E2NOFP_OURS_MARK)[0] < _code_ix(nb, "ENG_FILES = {")[0]
    t = _e2nofp_inputs(tmp_path)
    g = _run_e2nofp_cell(nb, t, tmp_path / "working")
    p = t["rwd"] / "sim_rank_rows_nofp_ours.npz"
    assert os.environ["CASMI_E2_NOFP_OURS"] == str(p)
    assert g["E2_NOFP_OURS_INFO"] == dict(kernel="kratosyan/casmi-e2rows-long", file="sim_rank_rows_nofp_ours.npz",
                                          path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), shape=[20, 51])
    import shutil
    for case, match in (("megayak", "megayak"), ("megayak_file", "megayak"), ("two", "файл"), ("blocks", "блоки"),
                        ("none", "файл"), ("clash", "find")):
        tt = _e2nofp_inputs(tmp_path / case)
        if case == "megayak":
            (tt["inp"] / "datasets" / "megayak" / "casmi26-simulated-ranker-rows").mkdir(parents=True)
        elif case == "megayak_file":
            (tt["inp"] / "datasets" / "x").mkdir(parents=True)
            (tt["inp"] / "datasets" / "x" / "sim_rank_rows_nofp.npz").write_bytes(b"x")
        elif case == "two":
            (tt["rwd"] / "old").mkdir()
            shutil.copy(tt["rwd"] / "sim_rank_rows_nofp_ours.npz", tt["rwd"] / "old")
        elif case == "blocks":
            z = dict(np.load(tt["rwd"] / "sim_rank_rows_nofp_ours.npz"))
            np.savez(tt["rwd"] / "sim_rank_rows_nofp_ours.npz", **dict(z, blocks=np.array(["base", "libx", "fragx", "anapol"])))
        elif case == "none":
            (tt["rwd"] / "sim_rank_rows_nofp_ours.npz").unlink()
        elif case == "clash":
            (tt["rwd"] / "train.parquet").write_bytes(b"x")
        with pytest.raises(AssertionError, match=match):
            _run_e2nofp_cell(nb, tt, tmp_path / case / "working")


@needs_src
def test_e2_nofp_ours_engine_and_check():
    """--e2-nofp-ours в исходниках Engine 2: E.main — строки из переменной окружения, единственный fit_* — fit_rankers на
    _ours_rows(…, 'sim_rank_rows_nofp_ours.npz') (строки megayak — assert); check_e2_nofp_ours ловит find() megayak,
    вторую ячейку, ячейку после Engine 2 и чужой кернел; без флага --e2-nofp прежний."""
    nb, _ = _build(M7 + ["--e2-nofp-ours", "kartu72/casmi-e2rows-long"])
    src = _eng_sources(nb)
    assert "os.environ['CASMI_E2_NOFP_OURS'], None, fp_models," in src["eng_runner.py"]
    assert "E.find('sim_rank_rows_nofp.npz')" not in src["eng_runner.py"]
    ns = {"os": os}
    fn = next(n for n in ast.parse(src["casmi_engine.py"]).body if isinstance(n, ast.FunctionDef) and n.name == "_ours_rows")
    exec(compile(ast.Module([fn], []), "ours_rows", "exec"), ns)
    with pytest.raises(AssertionError, match="E2-NOFP-OURS: строки не наши"):
        ns["_ours_rows"]("/x/sim_rank_rows_nofp.npz", "sim_rank_rows_nofp_ours.npz")
    pk.check_e2_nofp_ours(nb, "kartu72/casmi-e2rows-long")
    with pytest.raises(ValueError, match="ячейка ищет"):
        pk.check_e2_nofp_ours(nb, "kratosyan/casmi-e2rows-long")
    bad = _swap_literal(nb, "os.environ['CASMI_E2_NOFP_OURS'], None", "os.environ['CASMI_E2_NOFP_OURS'], None",
                        "E.find('sim_rank_rows_nofp.npz'), None")
    with pytest.raises(ValueError, match="не на наших строках"):
        pk.check_e2_nofp_ours(bad, "kartu72/casmi-e2rows-long")
    bad = copy.deepcopy(nb)
    i = _code_ix(bad, pk.E2NOFP_OURS_MARK)[0]
    bad["cells"].insert(_code_ix(bad, "ENG_FILES = {")[0] + 1, bad["cells"].pop(i))
    with pytest.raises(ValueError, match="E2-NOFP-OURS"):
        pk.check_e2_nofp_ours(bad, "kartu72/casmi-e2rows-long")
    nb0, _ = _build(M7)
    assert "E.find('sim_rank_rows_nofp.npz'), None, fp_models," in _eng_sources(nb0)["eng_runner.py"]


@needs_src
def test_e2_nofp_bal_engine(tmp_path):
    """--e2-nofp-bal (rowsdiag): fit_rankers встроенного casmi_engine.py — доля веса класса 1 = wA при любом соотношении
    классов, сумма весов — как у E006 (на равных классах — веса E006); mono — монотонность по колонкам сходства с
    библиотекой и без ранней остановки, plain — RANK.GBM как есть; без --e2-nofp-ours — ошибка parse_args; без флага
    fit_rankers прежний."""
    with pytest.raises(SystemExit):
        _pa(M7 + ["--e2-nofp-bal"])
    flags = M7 + ["--e2-nofp-ours", "kartu72/casmi-e2rows-long"]
    nb0, _ = _build(flags)
    assert pk.E2NOFP_BAL_OLD in _eng_sources(nb0)["casmi_engine.py"]
    rng = np.random.default_rng(0)
    for n0, n1 in ((40, 400), (200, 200)):                       # наши строки (класс 1 в меньшинстве) и строки megayak
        S = np.r_[np.zeros(n0, np.int8), np.ones(n1, np.int8)]
        p = tmp_path / f"sim_rank_rows_nofp_ours_{n0}.npz"
        np.savez(p, X=rng.random((n0 + n1, 51)).astype(np.float32), Y=(rng.random(n0 + n1) < 0.1).astype(np.int8), S=S,
                 G=np.arange(n0 + n1), Q=np.zeros(n0 + n1, np.int8), blocks=np.array(["base", "libx", "anapol", "fragx"]))
        for mode in ("mono", "plain"):
            nb, _ = _build(flags + ["--e2-nofp-bal", mode])
            src = _eng_sources(nb)["casmi_engine.py"]
            assert pk.E2NOFP_BAL_OLD not in src and src.count("E2-NOFP-BAL") >= 2
            fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "fit_rankers")
            got = []

            class RANK:
                W_A, SEEDS, GBM = (0.35, 0.55), (0, 1), {"max_iter": 5}
            ns = {"np": np, "RANK": RANK, "log": lambda *a: None,
                  "_hgb": lambda X, Y, W, sd, gbm: got.append((W, gbm)) or SimpleNamespace(n_iter_=5)}
            exec(compile(ast.Module([fn], []), "fit_rankers", "exec"), ns)
            rankers, blocks = ns["fit_rankers"](str(p))
            assert len(rankers) == 4 and blocks == ["base", "libx", "anapol", "fragx"]
            for (W, gbm), wa in zip(got, (0.35, 0.35, 0.55, 0.55)):
                eng = np.where(S == 0, wa, 1.0 - wa)
                assert math.isclose(W[S == 0].sum() / W.sum(), wa) and math.isclose(W.sum(), eng.sum())
                if n0 == n1:
                    assert np.allclose(W, eng)
                if mode == "plain":
                    assert gbm == RANK.GBM
                else:
                    c = gbm["monotonic_cst"]
                    assert gbm["early_stopping"] is False and gbm["max_iter"] == 5 and len(c) == 51
                    assert [j for j in range(51) if c[j] == 1] == [0, 3, 31, 33, 34, 36]
                    assert [j for j in range(51) if c[j] == -1] == [1, 32, 35]


def _toy_dump_scope(tmp_path, keys_mode="offline"):
    """Глобальные имена ноутбука к ячейке дампа: списки движков, файлы сабмитов и pc_lists.json (PubChem до перестановки
    ICE) в /kaggle/working, ICE / GL, BASE, te, chem (score_key, __file__), _form2, metric_identity с записью
    PSEUDO-IDENT, модули gl_fuse / fuse с исходниками, константы."""
    import importlib.util
    work = tmp_path / "working"
    work.mkdir()
    mods = {}
    for name in ("gl_fuse", "fuse"):
        p = tmp_path / f"{name}.py"
        p.write_text(f"def f():\n    return {name!r}\n")
        spec = importlib.util.spec_from_file_location(f"toy_{name}", p)
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    chem_py = tmp_path / "chem.py"
    chem_py.write_text("# chem порта\n")
    calls = []

    def ident(s):
        calls.append(s)
        return None if s == "bad" else (s.upper().replace("@", "").replace("/", "")[:14], (("C", len(s)),))
    g = {"pd": pd, "json": json, "os": os, "time": time, "metric_identity": ident}
    exec(compile(pk.PSEUDO_IDENT_CELL, "ident", "exec"), g)
    for s in ("a", "b@", "e", "x", "bad"):                              # финальный проход уже посчитал эти ключи
        g["metric_identity"](s)
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["a;b@;e", "x;y"])).to_csv(work / "submission.csv", index=False)
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["a;b@", "x"])).to_csv(work / "submission_reference.csv", index=False)
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["a", "x"])).to_csv(work / "submission_e004_control.csv",
                                                                           index=False)
    (work / "pc_lists.json").write_text(json.dumps({"m1": {"pc": ["p1", "p2"], "pc_keys": ["KP1", "KP2"],
                                                           "pc_fz": [3.0, 2.0]}}))
    (work / "ice_work").mkdir()
    (work / "ice_work" / "ice_out.json.meta.json").write_text(json.dumps(dict(status="ok", n_mols_scored=1)))
    g.update(PREFUSION_LISTS={"m1": ["a", "b@"], "m2": ["x"]}, BASE_TAIL_CANDIDATES={"m1": ["a", "b@", "c"], "m2": ["x"]},
             FUSION_OVERFLOW={"m1": ["d/"]}, OURS={"m1": ["e", "a"]}, OURS_CONF={"m1": {"p1": 0.5, "margin": 1.0}},
             ENG={"m1": {"smiles": ["b@", "z"], "keys": ["KB", "KZ"]}, "m2": {"smiles": [], "keys": []}},
             PC={"m1": {"pc": ["p2", "p1"], "pc_keys": ["KP2", "KP1"], "pc_fz": [3.0, 2.0], "fz_top": 3.0,
                        "best_pool_fz": 1.0, "S": 6.5, "top_pop": 5.0}},
             te=pd.DataFrame(dict(molecule_id=["m1", "m1", "m2"], adduct=["[M+H]+", "[M-H]-", "[M-H]-"])),
             ICE_SCORES={"m1": {"a": 1.0, "b@": None}}, GL_SCORES={"m1": {"a": 0.5}}, gl_of=lambda m: {"a": 0.5} if m == "m1" else {},
             BASE={"m1": (["a", "b@"], ["KA", "KB"], 0.95), "m2": (["x"], ["KX"], 0.2)},
             cands={"m1": ["a", "b@", "c"], "m2": ["x"]},
             ALPHA=0.6, KRR=3.0, ICE_LAM=1.0, GL_LAM=1.0, LIB_TAU=0.9, OURS_GAP_BETA=1.0, REL_TH=600.0,
             PC_E1_INFO={"rel_promo": 150.0}, GL_COVERED_ONLY="final", S_TAU=6.0, POP_TAU=5.0, SLOTS_AGG=[2, 4],
             SLOTS_GENTLE=[4, 8], TOPN=60, POOLPOP_MU=0.15, CELL19_ICE=False, BASE_ICE=False, ICE_PC=True,
             FACTORIAL_REPORT={"window": 40, "ice_fallback": True},
             chem=SimpleNamespace(score_key=lambda s: "SK_" + s, __file__=str(chem_py)), _form2=lambda s: "F_" + s,
             gl_fuse=mods["gl_fuse"], ice_fuse=mods["fuse"], rdkit=SimpleNamespace(__version__="2026.03.3"),
             sha256=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())
    return g, work, calls


@needs_src
@pytest.mark.parametrize("keys_mode", ["offline", "kernel"])
def test_dump_cells_run_on_toy_scope(keys_mode, tmp_path, monkeypatch):
    """Ячейки дампа K3 сборки m4-pseudo на игрушечных списках: ключи offline — даровые (Engine 2, PubChem и его выход до
    перестановки), ident[0] у SMILES без стереометок, у прочих null (kernel — все в ядре); pc_raw — порядок раннера;
    eng_keys, base_keys, ours_conf, ice_meta (порядок бюджета ICE по lib_max, вход ICE), gl_meta ([M+H]+), meta
    (chem_sha256 — того chem.py, что импортирован), константы и исходники ячеек слияния; итоговый дамп — сабмит после
    rank2."""
    flags = M4 + PSEUDO + (["--dump-keys", "kernel"] if keys_mode == "kernel" else [])
    nb, _ = _build(flags)
    g, work, calls = _toy_dump_scope(tmp_path)
    monkeypatch.chdir(work)
    exec(compile(_cell(nb, DUMP_TAGS[0]).replace("/kaggle/working", str(work)), "dump", "exec"), g)
    d, run = json.load(open(work / "pseudo_dump.json")), json.load(open(work / "pseudo_dump_run.json"))
    sm = d["smiles"]
    assert sorted(sm) == ["a", "b@", "c", "d/", "e", "p1", "p2", "x", "y", "z"]
    if keys_mode == "offline":
        assert {s: v["key"] for s, v in sm.items()} == {"a": "A", "b@": "KB", "c": None, "d/": None, "e": "E", "p1": "KP1",
                                                        "p2": "KP2", "x": "X", "y": None, "z": "KZ"}
        assert sm["c"]["ident"] is None and sm["b@"]["ident"] == ["B", [["C", 2]]]
        assert run["keys"] == dict(smiles=10, free=4, from_ident=3, kernel_key=0, kernel_ident=0, ident=4, null_key=3)
    else:
        assert sm["c"]["key"] == "SK_c" and sm["d/"]["key"] == "SK_d/" and sm["a"]["key"] == "A"
        assert sm["c"]["ident"] == ["C", [["C", 1]]] and set(calls) >= {"c", "d/", "y", "p1"}
    assert all(v["formula"] == "F_" + s for s, v in sm.items())
    assert d["lists"]["pubchem"] == {"m1": ["p2", "p1"]} and d["pc_raw"] == {"m1": ["p1", "p2"]}
    assert d["pc_raw_fz"] == {"m1": [3.0, 2.0]} and d["eng_keys"] == {"m1": ["KB", "KZ"], "m2": []}
    assert d["base_keys"] == {"m1": ["KA", "KB"], "m2": ["KX"]} and d["ours_conf"] == {"m1": {"p1": 0.5, "margin": 1.0}}
    assert d["ice_meta"] == {"m1": dict(order=1, n_input=3, n_scored=2, n_finite=1),
                             "m2": dict(order=0, n_input=1, n_scored=0, n_finite=0)}
    assert d["gl_meta"] == {"m1": dict(mh=True, n_scored=1, n_finite=1), "m2": dict(mh=False, n_scored=0, n_finite=0)}
    assert run["stage_meta"]["ice"] == dict(status="ok", n_mols_scored=1) and run["stage_meta"]["glacier"]["status"] == "missing"
    assert d["meta"] == dict(keys_mode=keys_mode, chem_sha256=hashlib.sha256("# chem порта\n".encode()).hexdigest(),
                             rdkit="2026.03.3", bench=False, holdout_models=False)
    assert run["chem_file"] == str(tmp_path / "chem.py") and run["bench"] is None
    assert set(d) == {"lists", "smiles", "ice", "gl", "lib_max", "pc_meta", "consts", "sources", "meta", "eng_keys",
                      "base_keys", "pc_raw", "pc_raw_fz", "ours_conf", "ice_meta", "gl_meta"}
    c = d["consts"]
    assert (c["PC_REL_PROMO"], c["RANK2_MODE"], c["WINDOW"], c["ICE_FALLBACK"], c["REL_TH"], c["GL_COVERED_ONLY"]) == (
        150.0, "rank2", 40, True, 600.0, "final")
    assert (c["S_TAU"], c["POP_TAU"], c["SLOTS_AGG"], c["TOPN"], c["POOLPOP_MU"], c["CELL19_ICE"], c["BASE_ICE"]) == (
        6.0, 5.0, [2, 4], 60, 0.15, False, False)
    assert d["sources"]["gl_covered_cell"] == pk.GL_COVERED_CELL and d["sources"]["e2rank2_cell"] == pk.E2RANK2_CELL
    assert d["sources"]["gl_fuse"] == "def f():\n    return 'gl_fuse'\n"
    assert d["lists"]["submission.csv"] == {"m1": ["a", "b@", "e"], "m2": ["x", "y"]}
    g["_st"] = dict(rows=2, guess=1)                                      # rank2 упал (--robust): _st частичный, файла нет
    exec(compile(_cell(nb, DUMP_TAGS[2]).replace("/kaggle/working", str(work)), "final", "exec"), g)
    assert json.load(open(work / "pseudo_dump_final.json")) == dict(
        lists=dict(final={"m1": ["a", "b@", "e"], "m2": ["x", "y"]}), rank2_applied=False,
        stats=dict(rank2=dict(rows=2, guess=1)))
    (work / "probe_applied.txt").write_text(json.dumps(g["_st"]))        # ячейка rank2 дошла до конца
    exec(compile(_cell(nb, DUMP_TAGS[2]).replace("/kaggle/working", str(work)), "final", "exec"), g)
    assert json.load(open(work / "pseudo_dump_final.json"))["rank2_applied"] is True
    assert "base_tail_keys" not in d                                      # снимок — только ячейкой контроля бенчмарка
    g.update(BASE_TAIL_KEYS={"m1": ["KA", "KB", "KC"], "m2": ["KX"]}, BASE_GEN={"m1": ["KC"], "m2": []})
    exec(compile(_cell(nb, DUMP_TAGS[0]).replace("/kaggle/working", str(work)), "dump", "exec"), g)
    d = json.load(open(work / "pseudo_dump.json"))
    assert d["base_tail_keys"] == {"m1": ["KA", "KB", "KC"], "m2": ["KX"]} and d["base_gen"] == {"m1": ["KC"], "m2": []}
    assert d["base_keys"] == {"m1": ["KA", "KB"], "m2": ["KX"]}


@needs_src
def test_pseudo_e1_snapshot_to_dump(tmp_path, monkeypatch):
    """X1: ячейка PSEUDO-E1 (только --pseudo, сразу после ячейки BASE) снимает скоры и формулы E1 из 5-местного BASE
    до обрезки ячейкой ICE; дамп пишет их полем base_e1 в порядке base_tail. Сбой снимка не роняет прогон (PSEUDO_E1 None
    → поля нет); у --bench и без --pseudo ячейки нет."""
    nb, _ = _build(M4 + PSEUDO)
    g, work, _ = _toy_dump_scope(tmp_path)
    g["BASE"] = {"m1": (["a", "b@", "c"], ["KA", "KB", "KC"], 0.95, [2.5, 1.0, -0.5], ["F1", "F1", "F2|gen"]),
                 "m2": (["x"], ["KX"], 0.2, [np.float32(0.25)], ["F3"])}
    exec(compile(_cell(nb, pk.PSEUDO_E1_TAG), "e1", "exec"), g)
    want = {"m1": dict(keys=["KA", "KB", "KC"], scores=[2.5, 1.0, -0.5], forms=["F1", "F1", "F2|gen"]),
            "m2": dict(keys=["KX"], scores=[0.25], forms=["F3"])}
    assert g["PSEUDO_E1"] == want and type(g["PSEUDO_E1"]["m2"]["scores"][0]) is float
    g["BASE"] = {"m1": (["a", "b@"], ["KA", "KB"], 0.95), "m2": (["x"], ["KX"], 0.2)}          # ячейка ICE обрезала BASE
    monkeypatch.chdir(work)
    exec(compile(_cell(nb, DUMP_TAGS[0]).replace("/kaggle/working", str(work)), "dump", "exec"), g)
    d = json.load(open(work / "pseudo_dump.json"))
    assert d["base_e1"] == want and d["lists"]["base_tail"] == {"m1": ["a", "b@", "c"], "m2": ["x"]}
    g["BASE"] = {"m1": (["a"], ["KA"], 0.95)}                                  # не тот BASE — снимок не роняет прогон
    exec(compile(_cell(nb, pk.PSEUDO_E1_TAG), "e1", "exec"), g)
    assert g["PSEUDO_E1"] is None
    g["BASE"] = {"m1": (["a", "b@"], ["KA", "KB"], 0.95), "m2": (["x"], ["KX"], 0.2)}
    exec(compile(_cell(nb, DUMP_TAGS[0]).replace("/kaggle/working", str(work)), "dump", "exec"), g)
    assert "base_e1" not in json.load(open(work / "pseudo_dump.json"))
    nb_b, _ = _build(M7 + BENCH)
    assert not _code_ix(nb_b, pk.PSEUDO_E1_TAG) and pk.PSEUDO_E1_TAG not in "".join(_code(_build(M4)[0]))


def test_pseudo_ident_cell_records():
    """PSEUDO-IDENT: обёртка metric_identity возвращает то же и записывает результат (в т. ч. None); второго
    «def metric_identity(» нет (scripts/pseudo_keys.py --nb берёт ячейку метрики как единственную с ним)."""
    assert "def metric_identity(" not in pk.PSEUDO_IDENT_CELL and "def metric_identity(" in pk.PSEUDO_IDENT_AT
    g = {"metric_identity": lambda s: None if s == "bad" else (s, ())}
    exec(compile(pk.PSEUDO_IDENT_CELL, "ident", "exec"), g)
    assert g["metric_identity"] is g["_pseudo_ident"]
    assert g["metric_identity"]("a") == ("a", ()) and g["metric_identity"]("bad") is None
    assert g["PSEUDO_IDENT"] == {"a": ("a", ()), "bad": None}


# ---- --ice-budget / --gl-budget: бюджеты ICE / GLACIER скрытого теста -------------------------------------------------
def test_ice_gl_budget():
    """Меняются ровно две строки бюджетов (ячейка настройки и ячейка ICE/GLACIER), остальное как у m7; с --bench и вне
    1…21600 с — ошибка разбора."""
    nb0, _ = _build(M7)
    nb, _ = _build(M7 + ["--ice-budget", "14400", "--gl-budget", "7200"])
    c0, c1 = _code(nb0), _code(nb)
    diff = [(a, b) for a, b in zip(c0, c1) if a != b]
    assert len(c0) == len(c1) and len(diff) == 2
    assert "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 14400, True\n" in diff[0][1]
    assert "changed_vs_ice_top1=0), 1.0, 7200\n" in diff[1][1]
    for bad in (["--ice-budget", "0"], ["--gl-budget", "30000"],
                ["--ice-budget", "9000", "--bench", "kratosyan/casmi-bench", "--holdout-models", "--e2-nofp-ours"]):
        with pytest.raises(SystemExit):
            _args(M7 + bad)


# ---- --e2-banks (E2-BANKS): банки кандидатов Engine 2 — выход нашего кернела ----------------------------------------
_BIO_IX = M7.index("--bio-src")
M12 = M7[:_BIO_IX] + M7[_BIO_IX + 2:] + ["--e2-nofp-ours", "casmi-e2rows-ob", "--e2-banks"]    # m11 на наших банках
C12 = ["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-ob", "--ours-gap-beta", "1.0", "--pc-rel", "150", "--e2rank2",
       "--robust", "--e2-banks"]                                                                # c11 на наших банках
BANKS_REF = "kratosyan/casmi-e2banks"


@pytest.fixture(scope="module")
def m12():
    if SRC is None:
        pytest.skip("нет скачанного E006 ($CASMI_E006_SRC)")
    return _build(M12)


def _check_clean_m12(nb, meta, **kw):
    pk.check_clean(nb, meta, "kratosyan", pc_e1=True, e1_own=True, e2_nofp_ours="kratosyan/casmi-e2rows-ob",
                   **dict(dict(e2_banks=BANKS_REF), **kw))


@needs_src
def test_e2_banks_build(m12):
    """m12 = m7 без --bio-src + строки casmi-e2rows-ob + --e2-banks: три сторонних банка отключены, кернел банков — в
    kernel_sources последним, код Engine 2 тот же; ячейка E2-BANKS ровно перед Engine 2 (после E2-NOFP-OURS);
    run_manifest, описание, заметка, атрибуция (лицензии данных, megayak); имена, чистота; c12 (без --clean) — тоже."""
    nb, meta = m12
    nb0, meta0 = _build([f for f in M12 if f != "--e2-banks"])
    assert set(meta0["dataset_sources"]) & set(pk.E2BANKS_DROP)            # без флага — банки prvsiyan
    assert meta["dataset_sources"] == [d for d in meta0["dataset_sources"] if d not in pk.E2BANKS_DROP]
    assert meta["kernel_sources"][-2:] == ["kratosyan/casmi-e2rows-ob", BANKS_REF]
    assert meta["kernel_sources"][:-1] == meta0["kernel_sources"]
    assert _eng_sources(nb) == _eng_sources(nb0)                            # код Engine 2 не меняется
    i_nofp, i_bank, i_eng = (_code_ix(nb, m)[0] for m in (pk.E2NOFP_OURS_MARK, pk.E2BANKS_MARK, "ENG_FILES = {"))
    assert i_nofp < i_bank < i_eng and _prev_code(nb, i_eng) == i_bank and len(_code_ix(nb, pk.E2BANKS_MARK)) == 1
    assert "e2_banks=E2_BANKS_INFO" in _cell(nb, pk.PC_OURS_MANIFEST_AT)
    assert "e2_nofp_ours=E2_NOFP_OURS_INFO" in _cell(nb, pk.PC_OURS_MANIFEST_AT)
    doc = _cell(nb, "## 3. Engine 2")
    assert "`kratosyan/casmi-e2banks`" in doc and pk.BIO_DOC_OLD not in doc
    head = "".join(nb["cells"][0]["source"])
    assert "engine 2's candidate banks (COCONUT coco_* with fp_bits, ChEBI/LIPID MAPS bio_*) from our kernel " \
           "kratosyan/casmi-e2banks" in head
    assert pk.E2BANKS_ATTR_ENG in head and pk.E2BANKS_ATTR.replace("__KERNEL__", "casmi-e2banks") in head
    assert "COCONUT (CC0)" in head and "simulation recipe" in head and pk.BIO_ATTR_OLD not in head
    # источник рецепта COCONUT (cubres, Apache-2.0); правило fp_bits — обе ветки select_bits; код банков не «public»
    flat = " ".join(head.split())
    assert "after cubres/enveda-casmi-2026 reproduction/legacy-v2 build_coconut.py (Apache-2.0)" in flat
    assert "frequency in 0.005-0.995 (cubres legacy-v2 rule); if that rule does not give exactly 6,930 bits, the 6,930 " \
           "bits with the largest min(f, 1-f)" in flat and "prvsiyan's published rule" not in flat
    for t in (flat, " ".join(doc.split())):
        assert "our public" not in t and "public code" not in t and "public builder" not in t
    assert "our code scripts/build_e2_banks.py" in flat and "our builder scripts/build_e2_banks.py" in flat
    assert "COCONUT (CC BY 4.0)" not in head
    # ровно: + ячейка банков, описание Engine 2, run_manifest, первая ячейка
    c0, c1 = _code(nb0), [c for c in _code(nb) if not c.startswith(pk.E2BANKS_MARK)]
    assert len(c1) == len(c0) and len([1 for a, b in zip(c0, c1) if a != b]) == 2
    assert _name_errors(_code(nb)) == []
    _check_clean_m12(nb, meta)
    pk.check_e2_banks(nb, meta, BANKS_REF)
    nbc, metac = _build(C12)
    assert not set(metac["dataset_sources"]) & set(pk.E2BANKS_DROP) and metac["kernel_sources"][-1] == BANKS_REF
    assert metac["kernel_sources"] == ["kratosyan/casmi-e2rows-ob", BANKS_REF]
    pk.check_e2_banks(nbc, metac, BANKS_REF)
    assert _name_errors(_code(nbc)) == [] and _eng_sources(nbc) == _eng_sources(_build([f for f in C12
                                                                                        if f != "--e2-banks"])[0])


def test_e2_banks_parse_errors(capsys):
    """--e2-banks — только с --e2-nofp и --e2-nofp-ours (строки на наших банках, не casmi-e2rows / -lib / -long), без
    --bio-src и --bench; кернел — слаг или '<owner>/<слаг>' команды; по умолчанию casmi-e2banks."""
    base = ["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-ob", "--e2-banks"]
    for flags, match in (
            (["--e2-nofp", "--e2-banks"], "только с --e2-nofp и --e2-nofp-ours"),
            (["--e2-banks"], "только с --e2-nofp и --e2-nofp-ours"),
            (["--e2-nofp-ours", "casmi-e2rows-ob", "--e2-banks"], "только с --e2-nofp"),
            (base + ["--bio-src", "sergiomalv"], "заменяет и ChEBI / LIPID MAPS"),
            (base + ["--bio-src", "none"], "заменяет и ChEBI / LIPID MAPS"),
            (base + ["--bio-src", "prvsiyan"], "заменяет и ChEBI / LIPID MAPS"),
            (MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours", "casmi-e2rows-ob", "--e2-banks"], "--e2-banks и --bench"),
            (["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-long", "--e2-banks"], "банках prvsiyan / sergiomalv"),
            (["--e2-nofp", "--e2-nofp-ours", "kartu72/casmi-e2rows-lib", "--e2-banks"], "банках prvsiyan / sergiomalv"),
            (["--e2-nofp", "--e2-nofp-ours", "--e2-banks"], "банках prvsiyan / sergiomalv"),   # по умолчанию -long
            (["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-dev", "--e2-banks"], "банках prvsiyan / sergiomalv"),
            (["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-nobanks-zz", "--e2-banks"], "слаг не *-ob"),   # allowlist
            (base + ["someone/x"], "владелец"), (base + ["a/b/c"], "слаг")):
        with pytest.raises(SystemExit):
            _pa(flags)
        assert match in capsys.readouterr().err, flags
    assert _pa(base).e2_banks == pk.E2BANKS_KERNEL == "casmi-e2banks"
    assert pk.e2banks_ref(_pa(base)) == BANKS_REF
    assert pk.e2banks_ref(_pa(["--e2-nofp", "--e2-nofp-ours", "kartu72/casmi-e2rows-ob", "--e2-banks",
                               "kartu72/casmi-e2banks"])) == "kartu72/casmi-e2banks"
    assert _pa(["--e2-nofp"]).e2_banks is None


@needs_src
def test_e2_banks_rows_allowlist(tmp_path, capsys):
    """Строки nofp для --e2-banks — allowlist (e2banks_rows_error): папка кернела строк (id = ссылке) — BANKS её run.py
    (prepare_kaggle_e2rows.py --banks) = кернел банков; папки нет — слаг *-ob; иначе отказ уже при сборке."""
    import prepare_kaggle_e2rows as K2
    common = ["--e006-src", str(SRC), "--shards", "3", "--no-pseudo", "--no-fp", "--merge-only"]
    K2.main(["--user", "kratosyan", "--root", str(tmp_path), "--prefix", "rows-ob", "--banks", "casmi-e2banks", "--folds",
             "0", "--data-kernel", "casmi-pvfp-data-ob"] + common)                    # merge на наших банках
    K2.main(["--user", "kratosyan", "--root", str(tmp_path), "--prefix", "rows-plain-ob"] + common)   # без --banks
    err = pk.e2banks_rows_error
    assert err("kratosyan/rows-ob", BANKS_REF, tmp_path) is None
    assert "на банках kratosyan/casmi-e2banks" in err("kratosyan/rows-ob", "kartu72/casmi-e2banks", tmp_path)
    assert "без --banks" in err("kratosyan/rows-plain-ob", BANKS_REF, tmp_path)   # слаг *-ob не спасает: папка есть
    assert err("kartu72/rows-plain-ob", BANKS_REF, tmp_path) is None              # папка — чужой id: по слагу
    assert "слаг не *-ob" in err("kartu72/rows-plain", BANKS_REF, tmp_path)
    assert "слаг не *-ob" in err("kratosyan/casmi-e2rows-dev", BANKS_REF, tmp_path)
    assert err("kratosyan/casmi-e2rows-ob", BANKS_REF, tmp_path) is None          # нет папки, слаг *-ob
    (tmp_path / "broken-ob").mkdir()
    (tmp_path / "broken-ob" / "kernel-metadata.json").write_text(json.dumps({"id": "kratosyan/broken-ob"}))
    (tmp_path / "broken-ob" / "run.py").write_text("BANKS = (\n")
    assert "не разобрать" in err("kratosyan/broken-ob", BANKS_REF, tmp_path)
    real = config.artifacts_dir() / "kaggle" / "casmi-e2rows-dev"                 # настоящая dev-папка (банки prvsiyan)
    if (real / "run.py").is_file():
        assert err("kratosyan/casmi-e2rows-dev", BANKS_REF) is not None


def _e2banks_inputs(root, case="ok"):
    """/kaggle/input для ячейки E2-BANKS: выход кернела банков (notebooks/kratosyan/casmi-e2banks: настоящие заголовки
    .npy, meta, манифест EB.file_record), fp_bits.npy пула v2 (законно), выход кернела строк (e2rows_inputs.json,
    e2rows_banks.json с banks_key, файл строк) и подключённое по case. 'rerun' — строки посчитаны на другом прогоне
    кернела банков с теми же файлами (другие created_utc / даты источников, другой sha256 манифеста); 'rows_other_banks'
    — на банках с другим файлом (другой banks_key); 'rows_old_style' — справка строк прежнего формата (только sha256
    того же манифеста)."""
    from helpers import manifest_file_changed, manifest_rerun
    inp = root / "input"
    bd = inp / "notebooks" / "kratosyan" / "casmi-e2banks"
    bd.mkdir(parents=True)
    nbits = 6000 if case == "width" else 6930
    nbytes = (nbits + 7) // 8
    np.save(bd / "coco_fp.npy", np.zeros((3, nbytes), np.float32 if case == "dtype" else np.uint8))
    np.save(bd / "coco_mass.npy", np.array([100.0, 101.0, 102.0]))
    np.save(bd / "bio_fp.npy", np.zeros((2, nbytes), np.uint8))
    np.save(bd / "bio_mass.npy", np.array([110.0, 111.0]))
    if case != "no_fp_bits":
        np.save(bd / "fp_bits.npy", np.arange(nbits, dtype=np.int64))
    for p, n in (("coco", 3), ("bio", 2)):
        with open(bd / f"{p}_meta.pkl", "wb") as f:
            pickle.dump({"keys": [f"{p.upper()}{i:011d}"[:14] for i in range(n)], "smiles": ["C"] * n, "nbits": 6930}, f)
    man = {"format": EB.FORMAT, "nbits": 6930, "coco": {"rows": 3}, "bio": {"rows": 2},
           "fp_bits": {"rule_used": "legacy"}, "sources": {"coconut": {"release": "r", "url": "u", "sha256": "s", "x": 1}},
           "files": {f: EB.file_record(bd / f) for f in EB.BANK_FILES if (bd / f).exists()},
           "created_utc": "2026-10-23T10:30:00Z"}
    (bd / EB.MANIFEST).write_text(json.dumps(man))
    msha = hashlib.sha256((bd / EB.MANIFEST).read_bytes()).hexdigest()
    rows_man = (manifest_rerun(man) if case == "rerun" else manifest_file_changed(man) if case == "rows_other_banks"
                else man)                               # манифест банков, на которых посчитаны строки
    if case == "sha":
        np.save(bd / "coco_mass.npy", np.array([100.0, 101.0, 103.0]))
    if case == "clash":
        (bd / "pool_meta.parquet").write_bytes(b"x")
    v2 = inp / "datasets" / "ahmedberatozer" / "casmi26-v2-pool"
    v2.mkdir(parents=True)
    np.save(v2 / "fp_bits.npy", np.arange(10, dtype=np.int32))
    third = {"prvsiyan_coco": "prvsiyan/coconut-casmi26-candidates", "sergiomalv": "sergiomalv/casmi-chebi-lmsd-structures",
             "prvsiyan_chebi": "prvsiyan/chebi-lipidmaps-casmi26"}
    if case in third:
        (inp / "datasets" / third[case]).mkdir(parents=True)
    if case == "extra_coco":
        (inp / "x").mkdir()
        (inp / "x" / "coco_fp.npy").write_bytes(b"x")
    rd = inp / "notebooks" / "kratosyan" / "casmi-e2rows-ob"
    rd.mkdir(parents=True)
    (rd / "sim_rank_rows_nofp_ours.npz").write_bytes(b"x")
    if case != "no_rows_banks":
        rb = dict(kernel=BANKS_REF, manifest_sha256=[hashlib.sha256(json.dumps(rows_man).encode()).hexdigest()])
        if case == "rows_old_style":                    # прежний формат: sha256 того же манифеста, banks_key нет
            rb = dict(kernel=BANKS_REF, manifest_sha256=msha)
        else:                                           # no_fp_bits: в манифесте нет файла — ключа нет (отказ раньше)
            rb["banks_key"] = BK.e2banks_key(rows_man) if set(EB.BANK_FILES) <= set(rows_man["files"]) else "x" * 64
        (rd / "e2rows_banks.json").write_text(json.dumps(rb))
    pool = dict(n=10, nbits=6930, unpacked=6930, n_bio=2, bio="/kaggle/input/notebooks/kratosyan/casmi-e2banks")
    if case == "rows_bio_path":
        pool["bio"] = "/kaggle/input/datasets/sergiomalv/casmi-chebi-lmsd-structures"
    if case == "n_bio":
        pool["n_bio"] = 3
    if case == "unpacked":
        pool["unpacked"] = 6000
    (rd / "e2rows_inputs.json").write_text(json.dumps({f"e2rows_s{k}.json": {"pool": pool} for k in range(3)}))
    return dict(inp=inp, bd=bd, rd=rd, msha=msha, man=man, rows_man=rows_man)


def _run_e2banks_cell(nb, t):
    src = _cell(nb, pk.E2BANKS_MARK).replace("/kaggle/input", str(t["inp"]))
    g = {"os": os, "glob": glob, "json": json, "time": time, "T0": time.time(),
         "sha256": lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(),
         "E2_NOFP_OURS_INFO": {"path": str(t["rd"] / "sim_rank_rows_nofp_ours.npz")}}
    exec(compile(src, "e2banks", "exec"), g)
    return g


@needs_src
@pytest.mark.parametrize("case,match", [
    ("ok", None), ("rerun", None), ("prvsiyan_coco", "сторонние"), ("sergiomalv", "сторонние"),
    ("prvsiyan_chebi", "сторонние"), ("extra_coco", "файл во входах"), ("no_fp_bits", "файл"), ("width", "fp_bits|формат"),
    ("dtype", "формат"), ("sha", "sha256"), ("clash", "find"), ("rows_other_banks", "других банках"),
    ("rows_old_style", "без banks_key"), ("rows_bio_path", "пул строк"), ("n_bio", "пул строк"),
    ("unpacked", "пул строк"), ("no_rows_banks", "справки")])
def test_e2_banks_cell(m12, case, match, tmp_path):
    """Ячейка E2-BANKS на поддельном /kaggle/input: наши банки — E2_BANKS_INFO (banks_key; sha256 манифеста — справочно),
    в том числе строки, посчитанные на другом прогоне кернела банков с теми же файлами (rerun: другой sha256 манифеста, тот
    же banks_key); сторонний банк, второй файл банка, чужая ширина / dtype, файл ≠ манифесту, find-имя в выходе банков,
    строки nofp на банках с другим файлом (другой banks_key) или с другим пулом, справка строк прежнего формата (только
    sha256 манифеста, хоть и того же), нет справки строк — громкий assert."""
    from helpers import banks_key_ref
    nb, _ = m12
    t = _e2banks_inputs(tmp_path, case)
    if match is None:
        g = _run_e2banks_cell(nb, t)
        info = g["E2_BANKS_INFO"]
        assert info["kernel"] == BANKS_REF and info["dir"] == str(t["bd"]) and info["manifest_sha256"] == t["msha"]
        assert info["banks_key"] == banks_key_ref(t["man"]) == banks_key_ref(t["rows_man"])
        assert (json.loads((t["rd"] / "e2rows_banks.json").read_text())["manifest_sha256"] != [t["msha"]]) == (
            case == "rerun")
        assert info["rows"] == {"coco": 3, "bio": 2} and info["nbits"] == 6930 and info["fp_bits_rule"] == "legacy"
        assert set(info["sha256"]) == set(pk.E2BANKS_FILES) and info["sources"] == {
            "coconut": {"release": "r", "url": "u", "sha256": "s"}}
    else:
        with pytest.raises(AssertionError, match=match):
            _run_e2banks_cell(nb, t)


def _bank_manifest() -> dict:
    """Манифест банков в раскладке build_e2_banks.main (поля верхнего уровня, источники кернела банков с заголовками
    скачивания, files[*] = file_record); значения синтетические."""
    files = {f: {"sha256": hashlib.sha256(f.encode()).hexdigest(), "bytes": 100 + i}
             for i, f in enumerate(EB.BANK_FILES)}
    for f in ("coco_fp.npy", "bio_fp.npy"):
        files[f].update(shape=[3, 867], dtype="|u1")
    dl = dict(offline=False, last_modified="Tue, 01 Sep 2026 00:00:00 GMT", etag='"abc"', content_length="123",
              final_url="https://example.org/f", downloaded_utc="2026-10-23T10:00:00Z", bytes=123, sha256="a" * 64)
    return {"format": EB.FORMAT, "nbits": 6930, "raw_bits": EB.RAW_BITS, "fp_recipe": EB.FP_RECIPE,
            "fp_bits": {"rule": EB.BITS_RULE, "rule_used": "legacy", "legacy_count": 6930, "nbits": 6930},
            "train": {"rows": 10, "valid_structures": 9}, "coco": {"rows": 3}, "bio": {"rows": 2, "records": {"lmsd": 5}},
            "sources": {"coconut": dict(dl, member="c.csv"), "chebi": dict(dl),
                        "lmsd": dict(dl, last_modified=None, etag=None, content_length=None)},
            "files": files, "versions": {"python": "3.12"}, "builder": {"script": "build_e2_banks.py", "argv": []},
            "licences": EB.LICENCES, "attribution": EB.ATTRIBUTION, "created_utc": "2026-10-23T10:30:00Z"}


@needs_src
def test_banks_key_same_everywhere(m12, tmp_path):
    """banks_key (scripts/e2banks_key.py) — один текст во всех звеньях цепочки E2-BANKS: функция e2banks_key, встроенная в
    run.py кернела pvfp-data-ob (prepare_kaggle_pvfp.py --banks), шарда строк (prepare_kaggle_e2rows.py --banks) и ячейку
    E2-BANKS ноутбука (prepare_kaggle_e006.py --e2-banks), — дословно BK.BANKS_KEY_SRC, самодостаточна и на одних и тех
    же манифестах даёт одни и те же ключи = формуле (sha256 JSON {nbits, files[*].sha256} семи файлов BANK_FILES).
    Изменчивые поля манифеста (created_utc, даты / ETag / URL источников) и порядок ключей ключ не меняют; sha256 любого
    файла банков или nbits — меняют; манифест без sha256 файла — AssertionError во всех копиях."""
    import prepare_kaggle_e2rows as K2
    import prepare_kaggle_pvfp as KP
    from helpers import BANK_KEY_FILES, banks_key_ref, manifest_file_changed, manifest_rerun
    assert BANK_KEY_FILES == EB.BANK_FILES
    KP.main(["--user", "kratosyan", "--stage", "data", "--root", str(tmp_path), "--banks", "casmi-e2banks"])
    K2.main(["--user", "kratosyan", "--root", str(tmp_path), "--e006-src", str(SRC), "--prefix", "rows-ob", "--shards",
             "1", "--no-pseudo", "--banks", "casmi-e2banks", "--no-fp", "--folds", "0", "--data-kernel",
             "casmi-pvfp-data-ob"])
    texts = {"pvfp": (tmp_path / "pvfp_data_ob" / "run.py").read_text(),
             "e2rows": (tmp_path / "rows-ob-s0" / "run.py").read_text(), "e006": _cell(m12[0], pk.E2BANKS_MARK)}
    fns = {}
    for name, text in texts.items():
        defs = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "e2banks_key"]
        assert len(defs) == 1, name
        seg = ast.get_source_segment(text, defs[0])
        assert seg == BK.BANKS_KEY_SRC.strip("\n"), name
        ns = {}
        exec(compile(seg, f"{name}:e2banks_key", "exec"), ns)          # без глобалов кернела: импорты внутри
        fns[name] = ns["e2banks_key"]
    fns["module"] = BK.e2banks_key
    m = _bank_manifest()
    base = banks_key_ref(m)
    shuffled = dict(reversed(list(m.items())), files=dict(reversed(list(m["files"].items()))))
    same = [m, manifest_rerun(m), manifest_rerun(m, "again"), shuffled,
            {k: v for k, v in m.items() if k not in ("created_utc", "sources", "versions", "builder")}]
    other = [manifest_file_changed(m, f) for f in EB.BANK_FILES] + [dict(m, nbits=6929)]
    for name, fn in fns.items():
        assert [fn(x) for x in same] == [base] * len(same), name
        keys = [fn(x) for x in other]
        assert keys == [banks_key_ref(x) for x in other] and base not in keys and len(set(keys)) == len(keys), name
        for bad in ({k: v for k, v in m.items() if k != "nbits"},
                    dict(m, files={f: r for f, r in m["files"].items() if f != "bio_meta.pkl"}),
                    dict(m, files=dict(m["files"], **{"fp_bits.npy": {"bytes": 1}}))):
            with pytest.raises(AssertionError, match="нет nbits или sha256"):
                fn(bad)


@needs_src
@pytest.mark.parametrize("case", ["after_eng", "before_nofp", "dup", "ref", "bio_src", "engine_bio", "runner",
                                  "meta_coco", "meta_kernel"])
def test_check_e2_banks_rejects(m12, case):
    """check_e2_banks ловит: ячейку E2-BANKS после Engine 2, до E2-NOFP-OURS или две; чужой кернел в ячейке; ячейку
    BIO-SRC; Engine 2 без блока BIO или без подмены fp_bits в eng_runner; сторонний банк в датасетах; кернела банков нет
    в kernel_sources."""
    nb, meta = m12
    pk.check_e2_banks(nb, meta, BANKS_REF)
    bad, m = copy.deepcopy(nb), copy.deepcopy(meta)
    i = _code_ix(bad, pk.E2BANKS_MARK)[0]
    ref = BANKS_REF
    if case == "after_eng":
        cell = bad["cells"].pop(i)
        bad["cells"].insert(_code_ix(bad, "ENG_FILES = {")[0] + 1, cell)
    elif case == "before_nofp":
        cell = bad["cells"].pop(i)
        bad["cells"].insert(_code_ix(bad, pk.E2NOFP_OURS_MARK)[0], cell)
    elif case == "dup":
        bad["cells"].insert(i, copy.deepcopy(bad["cells"][i]))
    elif case == "ref":
        ref = "kartu72/casmi-e2banks"
    elif case == "bio_src":
        bad["cells"].insert(i, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                "source": pk.fill(pk.BIO_CHECK_CELL, {"__FIND_NAMES__": repr(pk.BIO_FIND_NAMES)})
                                .splitlines(keepends=True)})
    elif case == "engine_bio":
        pk.patch_literal(bad, "ENG_FILES = {", "def build_pool(", [(pk.BIO_BLOCK_OLD, pk.BIO_BLOCK_NONE)])
    elif case == "runner":
        bad = _swap_literal(bad, "_orig_find('coco_fp.npy')", pk.E2BANKS_RUNNER_ANCHOR, "return _orig_find('fp_bits.npy')")
    elif case == "meta_coco":
        m["dataset_sources"].append("prvsiyan/coconut-casmi26-candidates")
    elif case == "meta_kernel":
        m["kernel_sources"].remove(BANKS_REF)
    with pytest.raises(ValueError, match="--e2-banks"):
        pk.check_e2_banks(bad, m, ref)


@needs_src
def test_allowlist_e2_banks(m12):
    """clean_allowed(e2_banks=True) — без трёх сторонних банков, прежние флаги — как были; check_clean: кернел банков не
    из команды — «не из команды», сторонний банк в датасетах — «allowlist»."""
    for kw in ({}, {"bio_src": "sergiomalv"}, {"e2_nofp_ours": True}, {"pc_ours": True}):
        a0, a1 = pk.clean_allowed("kratosyan", **kw), pk.clean_allowed("kratosyan", e2_banks=True, **kw)
        assert a1 == a0 - set(pk.E2BANKS_DROP) and not a1 & set(pk.E2BANKS_DROP)
    assert set(pk.E2BANKS_DROP) <= pk.clean_allowed("kratosyan")             # без флага — как прежде
    assert BIO_S in pk.clean_allowed("kratosyan", bio_src="sergiomalv") and "prvsiyan/coconut-casmi26-candidates" in \
        pk.clean_allowed("kratosyan", bio_src="sergiomalv", e2_nofp_ours=True)
    nb, meta = m12
    alien = "alien/casmi-e2banks"
    with pytest.raises(ValueError, match="не из команды"):
        _check_clean_m12(nb, dict(meta, kernel_sources=[alien if k == BANKS_REF else k for k in meta["kernel_sources"]]),
                         e2_banks=alien)
    for d in pk.E2BANKS_DROP:
        with pytest.raises(ValueError, match="allowlist"):
            _check_clean_m12(nb, dict(meta, dataset_sources=meta["dataset_sources"] + [d]))
    with pytest.raises(ValueError, match="--e2-banks"):            # check_clean зовёт check_e2_banks
        _check_clean_m12(nb, dict(meta, kernel_sources=[k for k in meta["kernel_sources"] if k != BANKS_REF]))


# ---- --drop-unused: c-линия (--e2-nofp без --clean) без неиспользуемых hengck23 / eveliaveldrine -----------------------
@needs_src
def test_drop_unused():
    """Датасеты UNUSED_DROP снимаются только из списка входов: код ноутбука тот же, первая ячейка называет снятые."""
    nb0, meta0 = _build(C12)
    nb, meta = _build(C12 + ["--drop-unused"])
    assert set(pk.UNUSED_DROP) <= set(meta0["dataset_sources"])
    assert meta["dataset_sources"] == [d for d in meta0["dataset_sources"] if d not in pk.UNUSED_DROP]
    assert meta["kernel_sources"] == meta0["kernel_sources"]
    assert _code(nb) == _code(nb0)
    assert "unused inputs detached" in "".join(nb["cells"][0]["source"])
    code = "\n".join(_code(nb))
    assert "eveliaveldrine" not in code and "_dm_paths = []" in code    # колесо не ищется по имени, хвост DreaMS снят


def test_drop_unused_needs_e2_nofp(capsys):
    with pytest.raises(SystemExit):
        _args(["--drop-unused"])
    assert "--drop-unused — только с --e2-nofp" in capsys.readouterr().err


# ---- N1A / N1-челленджер (--n1a, --n1-joint, --n1-budget; docs/public-notebooks-2026-10-23.md §2, §5 п. 1) ----------
# Вход — скачанный ahmedberatozer/casmi26-v15-n1a ($CASMI_N1_SRC или artifacts/kaggle/n1_src/v15/: локальная копия чужого
# ноутбука, в git не класть); v22 ($CASMI_N1_V22 или artifacts/kaggle/n1_src/v22/) — только для сверки строк челленджера.
# Чужие ноутбуки не исполняются. Код блока N1 — дословно чужой (seyitkaangunes / ahmedberatozer v15: glb_core.py,
# n1_select, n1_run, блок целиком; sha256 — пины), поэтому тесты, которые его исполняют (needs_n1_exec), по умолчанию
# пропускаются: только по явному CASMI_N1_EXEC=1. Без него — статические проверки (AST / текст) и финал E006 на игрушке.
def _n1_src():
    for p in (os.environ.get("CASMI_N1_SRC"), pk.N1A_SRC_DEFAULT):
        if p and pathlib.Path(p).is_file():
            return pathlib.Path(p)
    return None


N1_SRC = _n1_src()
needs_n1 = pytest.mark.skipif(SRC is None or N1_SRC is None,
                              reason="нет скачанного E006 или ahmedberatozer v15 ($CASMI_N1_SRC)")
needs_n1_exec = pytest.mark.skipif(os.environ.get("CASMI_N1_EXEC") != "1",
                                   reason="исполняет дословный чужой код блока N1 (seyitkaangunes / ahmedberatozer v15): "
                                          "только с CASMI_N1_EXEC=1")
N1 = ["--n1a", str(N1_SRC), "--n1-joint"] if N1_SRC else ["--n1a", "--n1-joint"]
C12A = C12 + ["--drop-unused"]                               # e006_c12_kernel как собран
C11A = ["--e2-nofp", "--e2-nofp-ours", "casmi-e2rows-long", "--ours-gap-beta", "1.0", "--e2rank2", "--pc-rel", "150",
        "--bio-src", "sergiomalv", "--robust", "--drop-unused"]          # e006_c11_kernel как собран
M11 = M7 + ["--e2-nofp-ours", "casmi-e2rows-long"]                      # clean_m11_kernel как собран
N1_CONFIG_AT = ("N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', "
                "'cuda', []\n")


def _n1_region(cell):
    """Вставка N1 в ячейке ICE/GLACIER: от шапки N1A до "def gl_of(m):"."""
    return cell[cell.index(pk.N1A_HEADER):cell.index(pk.N1A_AT_GLOF)]


def _n1_pclog():
    return pk.n1a_source(N1_SRC, _e006_cell(pk.N1A_AT_GLOF))[1]


@pytest.fixture(scope="module")
def c12a():
    if SRC is None:
        pytest.skip("нет скачанного E006 ($CASMI_E006_SRC)")
    return _build(C12A)


@pytest.fixture(scope="module")
def c13():
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15 ($CASMI_N1_SRC)")
    return _build(C12A + N1)


@pytest.fixture(scope="module")
def m13():
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15 ($CASMI_N1_SRC)")
    return _build(M12 + N1)


def test_n1_flags_errors(capsys):
    """--n1-joint / --n1-budget — только с --n1a; бюджет 60…3600 с; --n1a несовместим с --pseudo / --bench,
    --zoli-gap-beta / --ours-nogl-beta, --n1-joint — с --msnet-lam; с --ours-gap-beta — только вместе с --n1-joint;
    проверка файла — последней (сочетания проверяются без него)."""
    for flags, match in (
            (["--n1-joint"], "только с --n1a"), (["--n1-budget", "900"], "только с --n1a"),
            (["--n1a", "X", "--n1-budget", "30"], "60…3600"), (["--n1a", "X", "--n1-budget", "4000"], "60…3600"),
            (["--n1a", "X", "--pseudo", "p"], "--pseudo / --bench"),
            (["--n1a", "X"] + MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours"], "--pseudo / --bench"),
            (["--n1a", "X", "--zoli-gap-beta", "1"], "--zoli-gap-beta / --ours-nogl-beta"),
            (["--n1a", "X", "--ours-nogl-beta", "1"], "--zoli-gap-beta / --ours-nogl-beta"),
            (["--n1a", "X", "--n1-joint", "--msnet-lam", "1"], "--n1-joint и --msnet-lam"),
            (["--n1a", "X", "--ours-gap-beta", "1.0"], "требует --n1-joint"),
            (["--n1a", "/nonexistent.ipynb"], "нет скачанного ноутбука"),
            (["--n1a", "/nonexistent.ipynb", "--n1-joint", "--ours-gap-beta", "1.0"], "нет скачанного ноутбука")):
        with pytest.raises(SystemExit):
            _pa(flags)
        assert match in capsys.readouterr().err, flags
    a = _pa([])
    assert (a.n1a, a.n1_joint, a.n1_budget) == (None, False, None)
    if pk.N1A_SRC_DEFAULT.is_file():                     # без значения — скачанная копия по умолчанию
        a = _pa(["--n1a", "--n1-joint", "--ours-gap-beta", "1.0", "--n1-budget", "900"])
        assert (a.n1a, a.n1_joint, a.n1_budget) == (str(pk.N1A_SRC_DEFAULT), True, 900)


@needs_n1
def test_n1a_source_pins(tmp_path, monkeypatch):
    """Блок N1A и лог PubChem — по пинам sha256 (и встроенные glb_core.py / glb_driver.py); подмена байта в блоке и
    ячейка, написанная не под нашу ячейку ICE/GLACIER, — ValueError; копия seyitkaangunes ($CASMI_N1_SEYIT) даёт то же."""
    e006 = _e006_cell(pk.N1A_AT_GLOF)
    blk, pcl = pk.n1a_source(N1_SRC, e006)
    assert hashlib.sha256(blk.encode()).hexdigest() == pk.N1A_BLOCK_SHA256 == \
        "3fb837bc9c30e23f28ffaf2b6e347444c058fce877c1c8180502d923c16aa395"
    assert hashlib.sha256(pcl.encode()).hexdigest() == pk.N1A_PCLOG_SHA256
    assert blk.startswith("# ---- N1A_MCE ") and blk.splitlines()[-1].startswith("# ---- /N1A_MCE ")
    assert blk.count("\n") == 1156 and blk.endswith("\n") and len(blk.encode()) == 71680
    lits = {n.targets[0].id: hashlib.sha256("".join(ast.literal_eval(n.value.args[0])).encode()).hexdigest()
            for n in ast.parse(blk).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in
            pk.N1A_LITERAL_SHA256}
    assert lits == pk.N1A_LITERAL_SHA256
    assert "/kaggle/input" not in blk and "find(" not in blk and blk.count("/kaggle/working") == 2

    def tampered(old, new):
        nb = json.load(open(N1_SRC))
        c = next(c for c in nb["cells"] if c["cell_type"] == "code" and pk.N1A_BLOCK_START in "".join(c["source"]))
        s = "".join(c["source"])
        assert s.count(old) == 1, old
        c["source"] = s.replace(old, new).splitlines(keepends=True)
        p = tmp_path / f"t{len(list(tmp_path.iterdir()))}.ipynb"
        p.write_text(json.dumps(nb))
        return p
    with pytest.raises(ValueError, match="sha256 не совпал"):
        pk.n1a_source(tampered("N1_ARM = 'N1A_D'", "N1_ARM = 'N1A_E'"), e006)
    with pytest.raises(ValueError, match="не ячейка ICE/GLACIER нашего E006"):
        pk.n1a_source(tampered("    del V, E, bank;", "    del E, bank;"), e006)
    bad = tampered("    'PROTON = 1.007276\\n',\n", "    'PROTON = 1.007277\\n',\n")   # байт литерала glb_core.py
    s = next(t for t in ("".join(c["source"]) for c in json.load(open(bad))["cells"]) if pk.N1A_BLOCK_START in t)
    b0 = s[s.index(pk.N1A_BLOCK_START):s.find("\n", s.index(pk.N1A_BLOCK_END)) + 1]
    with pytest.raises(ValueError, match="sha256 не совпал"):
        pk.n1a_source(bad, e006)
    with monkeypatch.context() as mp:                   # пин блока подогнан под подмену — её ловит сверка литералов
        mp.setattr(pk, "N1A_BLOCK_SHA256", hashlib.sha256(b0.encode()).hexdigest())
        with pytest.raises(ValueError, match="glb_core.py / glb_driver.py не совпали"):
            pk.n1a_source(bad, e006)
    seyit = os.environ.get("CASMI_N1_SEYIT")
    if seyit and pathlib.Path(seyit).is_file():
        assert pk.n1a_source(seyit, e006) == (blk, pcl)


def _n1_check_cells(nb0, meta0, nb1, meta1, flags, glc):
    """c12 / m12 → c13 / m13: меняются ровно 4 ячейки кода (описание, ICE/GLACIER, run_manifest, финал) и первая
    ячейка; kernel-metadata тот же; каждая правка — ровно добавленный текст."""
    args = _args(flags)
    assert len(nb0["cells"]) == len(nb1["cells"]) and meta1 == meta0
    want = sorted(_code_ix(nb0, m)[0] for m in (pk.N1A_DOC_AT, pk.N1A_AT_GLOF, pk.PC_OURS_MANIFEST_AT,
                                                  "def _factorial_entry(scope):"))
    changed = [i for i, (a, b) in enumerate(zip(nb0["cells"], nb1["cells"])) if a != b]
    assert changed == [0] + want
    doc, ice, man, fin = (("".join(nb0["cells"][i]["source"]), "".join(nb1["cells"][i]["source"])) for i in want)
    assert doc[1] == doc[0].replace(pk.N1A_DOC_AT, pk.N1A_DOC_AT + pk.n1_doc(args))
    assert man[1] == man[0].replace(pk.PC_OURS_MANIFEST_AT, pk.PC_OURS_MANIFEST_AT + pk.N1A_MANIFEST_ADD)
    rest = ice[1].replace(_n1_region(ice[1]), "", 1)
    assert rest.replace(pk.N1A_AT_ICESTATS + _n1_pclog(), pk.N1A_AT_ICESTATS, 1) == ice[0]
    s = fin[1]
    for old, new in reversed(pk.n1j_pairs(args)):
        assert s.count(new) == 1, new[:60]
        s = s.replace(new, old)
    assert s == fin[0]
    assert (pk.N1J_GLC_NEW in fin[1] and "[{}, gl]," not in fin[1]) if glc else pk.N1J_GL[1] in fin[1]
    h0, h1 = "".join(nb0["cells"][0]["source"]), "".join(nb1["cells"][0]["source"])
    for t in ("N1A proxy GLACIER (seyitkaangunes/casmi26-e006-n1a-cc-by-chebi-lb-0-452", "the N1 challenger of flexonafft",
              "proxy GLACIER scores are kept only for N1 molecules with a finite ICEBERG score", pk.n1_attr(args)):
        assert t in h1 and t not in h0, t[:60]
    assert ("covered-only build: these rows use gl_fuse.rerank_multi([ice, gl])" in h1) == glc
    assert h1.index(pk.n1_attr(args)) + len(pk.n1_attr(args)) == h1.index(pk.ATTRIBUTION_E1_AT)
    att = pk.n1_attr(args)                          # лицензии всех источников N1 — одной формулировкой
    assert "- Licences of the N1 sources: seyitkaangunes, ahmedberatozer (v15, v22) and flexonafft declare no licence" \
        in att and "Their inherited E006\n  credits cell says that the source notebook declares Apache-2.0" in att
    assert "Kaggle publishes public notebooks" not in att and "public notebook declares Apache-2.0\"" not in att
    assert "V16:" not in att and "as cited\n  by ahmedberatozer v22 and dmitriigluzdov" in att
    assert _name_errors(_code(nb1)) == []
    assert json.loads(json.dumps(nb1)) == nb1


@needs_n1
def test_n1_c12_only_intended_cells(c12a, c13):
    """c13 = c12 + --n1a --n1-joint: ровно описание, ячейка ICE/GLACIER, run_manifest, финал и первая ячейка."""
    _n1_check_cells(*c12a, *c13, C12A + N1, glc=False)


@needs_n1
def test_n1_m12_only_intended_cells(m12, m13):
    """m13 = m12 + --n1a --n1-joint: то же; в финале — N1J_GLC_NEW (N1-строки варианта — gl_fuse.rerank_multi, прочие —
    covered-only), ячейка GL-COVERED не меняется; чистая сборка (allowlist, CLEAN_FORBIDDEN, check_e1_own) проходит."""
    _n1_check_cells(*m12, *m13, M12 + N1, glc=True)
    nb1, meta1 = m13
    assert _cell(nb1, "def _rerank_covered(") == _cell(m12[0], "def _rerank_covered(")
    _check_clean_m12(nb1, meta1)
    pk.check_e1_own(nb1)


@needs_n1
def test_n1a_alone_no_ours():
    """Только --n1a (без OURS и челленджера): блок v15 как есть (N1_COMPLEMENT = True, без N1-GAP-GUARD и лога
    покрытия), финал не меняется, атрибуции нет (сборка без неё), заметка есть."""
    nb0, meta0 = _build([])
    nb1, meta1 = _build(["--n1a", str(N1_SRC)])
    c0, c1 = _code(nb0), _code(nb1)
    assert meta1 == meta0 and len(c0) == len(c1)
    diff = [i for i, (a, b) in enumerate(zip(c0, c1)) if a != b]
    assert [c0[i] for i in diff] == [_cell(nb0, m) for m in (pk.N1A_DOC_AT, pk.N1A_AT_GLOF, pk.PC_OURS_MANIFEST_AT)]
    assert _cell(nb1, "def _factorial_entry(scope):") == _cell(nb0, "def _factorial_entry(scope):")
    r = _n1_region(_cell(nb1, pk.N1A_AT_GLOF))
    assert "\nN1_COMPLEMENT = True\n" in r and "N1_CHALLENGER_COVERAGE" not in r and "Challenger route" not in r
    assert "N1_GAP_GUARD, N1_GAP_LEFT" not in r and "def n1_gap_guard" not in r and "if N1_GAP_GUARD:" not in r
    assert r.count(pk.N1G_DRVLOG[0]) == 1 and pk.N1G_DRVLOG[1] not in r     # строка драйвера v15 без правки
    assert "N1-SOFT (kratosyan)" in r and "N1_REPORT = dict(" in r
    head = nb1["cells"][0]["source"]
    assert len(head) == 2 and "N1A proxy GLACIER" in head[1] and "N1 challenger" not in head[1]
    assert _name_errors(c1) == []


@needs_n1
@pytest.mark.parametrize("line", ["c", "m"])
def test_n1_block_verbatim(line, c13, m13):
    """Вставка = шапка + блок v15 с правками n1a_edits (обратные замены дают блок источника побайтно), лог PubChem —
    дословно; встроенные glb_core.py / glb_driver.py после --robust и экранирования — по пинам sha256 (AST)."""
    nb, flags = (c13[0], C12A + N1) if line == "c" else (m13[0], M12 + N1)
    cell = _cell(nb, pk.N1A_AT_GLOF)
    r = _n1_region(cell)
    assert r.startswith(pk.N1A_HEADER) and cell.count(pk.N1A_HEADER) == 1
    s = r[len(pk.N1A_HEADER):]
    for old, new in reversed(pk.n1a_edits(_args(flags))):
        assert s.count(new) == 1, new[:60]
        s = s.replace(new, old)
    blk, pcl = pk.n1a_source(N1_SRC, _e006_cell(pk.N1A_AT_GLOF))
    assert s == blk
    assert cell.count(pk.N1A_AT_ICESTATS + pcl + pk.N1A_AT_GLSTATS) == 1
    lits = {n.targets[0].id: hashlib.sha256("".join(ast.literal_eval(n.value.args[0])).encode()).hexdigest()
            for n in ast.parse(cell).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in
            pk.N1A_LITERAL_SHA256}
    assert lits == pk.N1A_LITERAL_SHA256
    for t in ("N1-SOFT", "N1-JOINT", "N1-GAP-GUARD", "N1-LOG"):
        assert f"{t} (kratosyan)" in r or (t == "N1-JOINT" and "# Challenger route: flexonafft" in r), t


@needs_n1
def test_n1_soft_static(c13):
    """Мягкий сбой по AST: на верхнем уровне вставки и лога PubChem нет raise / assert вне try и функций; у каждого try —
    except Exception без raise; `if not IS_RERUN: raise` v15 убран."""
    cell = _cell(c13[0], pk.N1A_AT_GLOF)
    r = _n1_region(cell)
    assert "if not IS_RERUN:\n        raise" not in r and "raise\n" not in r.split("except Exception as e:\n    for _n1_m")[1]
    for src in (r, _n1_pclog()):
        tree = ast.parse(src)
        tries = 0
        for node in tree.body:
            assert isinstance(node, (ast.Expr, ast.Assign, ast.FunctionDef, ast.Try)), ast.dump(node)[:120]
            if isinstance(node, ast.Expr):
                assert isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "print"
            if isinstance(node, ast.Assign):
                assert not [n for n in ast.walk(node) if isinstance(n, (ast.Raise, ast.Assert))]
            if isinstance(node, ast.Try):
                tries += 1
                hs = [h for h in node.handlers if isinstance(h.type, ast.Name) and h.type.id == "Exception"]
                assert len(node.handlers) == 1 and hs and not node.orelse and not node.finalbody
                assert not [n for h in hs for n in ast.walk(h) if isinstance(n, ast.Raise)]
        assert tries == (3 if src is r else 1)


def _n1_defs(cell, names, g):
    """Функции блока N1 из собранной ячейки (по AST) — в словарь g."""
    tree = ast.parse(_n1_region(cell))
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(f.name for f in fns) == sorted(names)
    exec(compile(ast.Module(fns, []), "n1_defs", "exec"), g)
    return g


def _n1_core(cell):
    """glb_core из литерала N1_CORE_SRC собранной ячейки (sha256 — пин), как модуль (только math / numpy)."""
    import types
    node = next(n for n in ast.parse(_n1_region(cell)).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "N1_CORE_SRC")
    src = "".join(ast.literal_eval(node.value.args[0]))
    assert hashlib.sha256(src.encode()).hexdigest() == pk.N1A_LITERAL_SHA256["N1_CORE_SRC"]
    mod = types.ModuleType("glb_core_n1test")
    exec(compile(src, "glb_core.py", "exec"), mod.__dict__)
    return mod


def _n1_sp(adduct, prec, mz, it=None, mode="positive"):
    return dict(mode=mode, adduct=adduct, prec=prec, mz=list(mz), it=list(it or [1.0] * len(mz)), instrument="timsTOF",
                ce_ev=[20.0], ce_orig="20", ce_units="eV")


@needs_n1
@needs_n1_exec
def test_n1_glb_core_and_select(c13):
    """glb_core из собранного литерала: selftest; прокси NH4 / WL на наших числах; n1_select на пяти молекулах (счётчики
    — по коду v15 вручную); N1-GAP-GUARD — обратное n1_complement, словари те же объекты."""
    cell = _cell(c13[0], pk.N1A_AT_GLOF)
    K = _n1_core(cell)
    assert K.selftest().startswith("glb_core selftest ok")
    nh4 = _n1_sp("[M+NH4]+", 318.033823, [100.0, 299.0, 299.6, 318.0])      # M = 300: срез 299.507276
    p = K.n1_proxy(nh4)
    assert p["mz"] == [100.0, 299.0] and p["it"] == [1.0, 1.0] and abs(p["prec"] - 301.007276) < 1e-9
    assert p["adduct"] == "[M+H]+" and p["n1_src"] == "[M+NH4]+" and p["ce_ev"] == [20.0] and p["instrument"] == "timsTOF"
    wl = _n1_sp("[M-H2O+H]+", 282.996711, [100.0, 281.4, 281.5, 283.0])     # M = 300: срез prec - 1.5 = 281.496711
    p = K.n1_proxy(wl)
    assert p["mz"] == [100.0, 281.4] and abs(p["prec"] - 301.007276) < 1e-9 and p["n1_src"] == "[M-H2O+H]+"
    for bad in (dict(nh4, adduct="[M+Na]+"), dict(nh4, adduct="[M+K]+"), dict(nh4, adduct="[M-2H2O+H]+"),
                dict(nh4, mode="negative"), dict(nh4, mz=[310.0, 315.0], it=[1.0, 1.0]), dict(nh4, mz=[100.0], it=[0.0])):
        assert K.n1_proxy(bad) is None, bad["adduct"]
    g = _n1_defs(cell, ("n1_select", "n1_scores", "n1_ice_finite", "n1_complement", "n1_gap_guard"),
                 {"N1_ARM": "N1A_D", "math": math, "np": np})
    h = _n1_sp("[M+H]+", 301.007276, [100.0, 200.0])
    items = [dict(mid="A", cands=["x", "y"], spectra=[h, nh4]),                       # есть [M+H]+ -> не N1
             dict(mid="B", cands=["x", "y"], spectra=[nh4]),                          # только NH4 -> N1, 1 прокси
             dict(mid="C", cands=["x"], spectra=[_n1_sp("[M+Na]+", 323.0, [100.0])]),  # только Na -> слепая, без прокси
             dict(mid="D", cands=["x"], spectra=[dict(nh4, mz=[310.0, 315.0], it=[1.0, 1.0])]),   # всё выше среза
             dict(mid="E", cands=[], spectra=[nh4])]                                  # нет кандидатов
    out, st = g["n1_select"](items, K)
    assert st == dict(molecules=5, with_H=1, blind=4, blind_nh4_wl=3, n1=1, proxies=1, NH4p=1, WLp=0, proxy_empty=1)
    assert [o["mid"] for o in out] == ["B"] and out[0]["cands"] == ["x", "y"]
    assert [(s["sid"], s["tag"], s["adduct"]) for s in out[0]["spectra"]] == [("0:NH4p", "NH4p", "[M+H]+")]
    scores = {m: {"x": 0.5} for m in ("f", "n", "x", "b", "m", "d")}
    ice = {"f": {"p": 0.5, "q": None}, "n": {"p": None}, "x": {"p": float("nan"), "q": float("inf")}, "b": {"p": "bad"},
           "d": [0.5]}
    kept, left = g["n1_gap_guard"](scores, ice)
    assert set(kept) == {"f"} and kept["f"] is scores["f"] and left == {"n", "x", "b", "m", "d"}
    assert g["n1_gap_guard"](scores, None) == ({}, set(scores))
    assert g["n1_gap_guard"]({}, ice) == ({}, set())
    c_kept, c_drop = g["n1_complement"](scores, ice)                   # guard = ровно обратное complement v15
    assert set(c_kept) == left and c_drop == set(kept)


@needs_n1
@needs_n1_exec
def test_n1_run_timeout_soft(c13, tmp_path, capsys):
    """n1_run никогда не бросает: таймаут подпроцесса (бюджет + 600 с) — читается последний чекпойнт (done из meta);
    нет вывода / битый JSON — done пуст. n1_scores: только done, порядок кандидатов сверяется, скор вне [0, 1] — None."""
    cell = _cell(c13[0], pk.N1A_AT_GLOF)
    K = _n1_core(cell)
    calls = []
    fout = tmp_path / "n1_out.json"

    def fake(kind):
        def run(cmd, **kw):
            calls.append((cmd, kw))
            if kind == "timeout":
                fout.write_text(json.dumps({
                    "m1": {"cands": ["A", "B"], "spec": {"0:NH4p": dict(tag="NH4p", nb=1, mean=[0.1, 0.9],
                                                                        merged=[0.2, 0.8])}},
                    "m2": {"cands": ["A"], "spec": {"0:NH4p": dict(tag="NH4p", nb=1, mean=[0.5], merged=[0.5])}}}))
                pathlib.Path(str(fout) + ".meta.json").write_text(json.dumps(dict(status="budget", done=["m1"])))
            if kind == "corrupt":
                fout.write_text("{bad")
                pathlib.Path(str(fout) + ".meta.json").write_text("{bad")
                return SimpleNamespace(stdout="driver said something")
            raise subprocess.TimeoutExpired(cmd, kw["timeout"], output=b"x")
        return run
    g = {"N1_WORK": str(tmp_path), "GL_PKG": str(tmp_path / "gl"), "ICE_PKG": str(tmp_path / "ice"), "N1_DEVICE": "cpu",
         "N1_SITE": str(tmp_path / "site"), "N1_DRIVER_EXTRA": [], "N1_ARM": "N1A_D", "os": os, "sys": sys, "json": json,
         "time": time, "math": math}
    _n1_defs(cell, ("n1_run", "n1_scores"), g)
    items = [dict(mid="m1", cands=["A", "B"], spectra=[]), dict(mid="m2", cands=["A"], spectra=[])]
    g["subprocess"] = SimpleNamespace(run=fake("timeout"), PIPE=-1, STDOUT=-2, TimeoutExpired=subprocess.TimeoutExpired)
    out, meta, done = g["n1_run"](items, 1200.0)
    assert "TIMEOUT after" in capsys.readouterr().out and done == {"m1"} and meta["status"] == "budget"
    cmd, kw = calls[-1]
    assert kw["timeout"] == 1800.0 and cmd[cmd.index("--budget") + 1] == "1200.0" and cmd[cmd.index("--device") + 1] == "cpu"
    assert json.loads((tmp_path / "n1_in.json").read_text()) == items
    assert g["n1_scores"](out, done, items, K) == {"m1": {"A": 0.2, "B": 0.8}}
    assert g["n1_scores"](out, done, [dict(items[0], cands=["B", "A"])], K) == {}      # порядок кандидатов другой
    assert "candidate order changed" in capsys.readouterr().out
    out["m1"]["spec"]["0:NH4p"]["merged"] = [1.5, 0.7]
    assert g["n1_scores"](out, done, items, K) == {"m1": {"A": None, "B": 0.7}}
    g["subprocess"].run = fake("nothing")
    assert g["n1_run"](items, 600.0) == ({}, {}, set()) and not fout.exists()
    g["subprocess"].run = fake("corrupt")
    assert g["n1_run"](items, 600.0) == ({}, {}, set())
    assert "driver meta unreadable" in capsys.readouterr().out


@needs_n1
@needs_n1_exec
def test_n1_block_soft_on_commit(c13, tmp_path, monkeypatch, capsys):
    """Блок N1 целиком на коммите (IS_RERUN False): GLACIER H1 пуст — N1 FAILED без исключения, GL_SCORES не тронут,
    логи N1A / N1_CHALLENGER_COVERAGE и N1_REPORT есть; GLACIER H1 есть, gl_runner.py нет — модули записаны (sha256 = пины,
    проверка в рантайме прошла), сбой load_gl — тоже только лог."""
    r = _n1_region(_cell(c13[0], pk.N1A_AT_GLOF))
    assert r.count(N1_CONFIG_AT) == 1 and r.count("/kaggle/working") == 2
    work = tmp_path / "n1_work"
    src = r.replace(N1_CONFIG_AT, f"N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = {str(work)!r}, "
                                  f"{str(tmp_path / 'site')!r}, 'cpu', []\n")
    code = compile(src, "n1_block", "exec")
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)

    def run(gl_scores):
        g = dict(IS_RERUN=False, T0=time.time(), time=time, os=os, sys=sys, json=json, hashlib=hashlib,
                 subprocess=subprocess, np=np, pd=pd, sha256=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(),
                 ICE_SCORES={}, te=None, cands={}, ice_fuse=None, GL_PKG=str(tmp_path / "gl"),
                 ICE_PKG=str(tmp_path / "ice"), GL_SCORES=gl_scores)
        try:
            exec(code, g)
        finally:
            for m in ("glb_core", "glb_driver", "gl_runner"):
                sys.modules.pop(m, None)
        return g, capsys.readouterr().out
    g, out = run({})
    assert g["N1_HEALTH"].startswith("N1 FAILED: RuntimeError('H1 GLACIER produced no scores")
    assert g["GL_SCORES"] == {} and g["N1_GL_MIDS"] == set() == g["N1_MIDS"]
    assert g["N1_REPORT"]["health"] == g["N1_HEALTH"] and g["N1_REPORT"]["gap_guard"] is True
    assert g["N1_REPORT"]["verdict"] == "FAILED" and g["N1_REPORT"]["driver_ok"] is False
    assert g["N1_REPORT"]["complement"] is False and json.loads(json.dumps(g["N1_REPORT"])) == g["N1_REPORT"]
    assert "N1A: blind molecules 0" in out and "N1_CHALLENGER_COVERAGE" in out and "[N1] FAILED" in out
    assert "[N1 challenger] configuration: N1_COMPLEMENT=False" in out and not work.exists()
    g, out = run({"m1": {"A": 0.5}})
    assert g["N1_HEALTH"].startswith("N1 FAILED: FileNotFoundError(") and g["GL_SCORES"] == {"m1": {"A": 0.5}}
    assert "glb_core selftest ok" in out and g["N1_GL_MIDS"] == set()
    for fn, key in (("glb_core.py", "N1_CORE_SRC"), ("glb_driver.py", "N1_DRIVER_SRC")):
        assert hashlib.sha256((work / fn).read_bytes()).hexdigest() == pk.N1A_LITERAL_SHA256[key]
    assert g["N1_REPORT"]["health"] == g["N1_HEALTH"] and g["N1_REPORT"]["verdict"] == "FAILED"


def _n1_main_try(r):
    """Главный try блока N1 (верхний уровень вставки, в теле — вызов n1_run) — узел AST."""
    hit = [n for n in ast.parse(r).body if isinstance(n, ast.Try)
           and any(isinstance(x, ast.Name) and x.id == "n1_run" for b in n.body for x in ast.walk(b))]
    assert len(hit) == 1
    return hit[0]


def _n1_names(node):
    return {x.id for x in ast.walk(node) if isinstance(x, ast.Name)}


@needs_n1
@pytest.mark.parametrize("line", ["c", "m"])
def test_n1_gap_guard_static(line, c13, m13):
    """N1-GAP-GUARD без исполнения кода блока (AST): фильтр до драйвера (N1_GAP_LEFT = n1_gap_guard(N1-молекул) раньше
    `_n1_run` и вызова n1_run; в `_n1_run` — только оставленные + синтетика коммита); после драйвера — страховка и
    упражнение коммита на N1X_GL в своём try (except Exception без raise / assert); N1_REPORT — verdict / driver_ok;
    в финале — снятие прокси-GL у N1-строки варианта без конечного ICE в окне (перед `before = list(candidates)`) и
    счётчик gap_window_rows; без --ours-gap-beta окна нет."""
    nb = c13[0] if line == "c" else m13[0]
    r = _n1_region(_cell(nb, pk.N1A_AT_GLOF))
    body = _n1_main_try(r).body

    def at(pred):
        hit = [i for i, n in enumerate(body) if pred(n)]
        assert len(hit) == 1, len(hit)
        return hit[0]
    guards = [i for i, n in enumerate(body) if isinstance(n, ast.If) and isinstance(n.test, ast.Name)
              and n.test.id == "N1_GAP_GUARD"]
    run = at(lambda n: isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_n1_run")
    drv = at(lambda n: isinstance(n, ast.Assign) and "n1_run" in _n1_names(n.value))
    assert len(guards) == 2 and guards[0] < run < drv < guards[1]
    pre, post = body[guards[0]], body[guards[1]]
    assert {"n1_gap_guard", "_n1_items", "ICE_SCORES", "N1_GAP_LEFT", "_n1_gk"} <= _n1_names(pre)
    assert not [x for x in ast.walk(pre) if isinstance(x, (ast.Raise, ast.Assert))]
    assert {"_n1_gk", "_n1_items", "_n1_x_items"} <= _n1_names(body[run].value)
    assert ast.unparse(body[run].value).endswith("+ _n1_x_items") and "_n1_items + _n1_x_items" not in ast.unparse(body[run])
    assert {"_n1_real", "n1_gap_guard", "N1_GAP_LEFT"} <= _n1_names(post)
    ex = [n for n in post.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not IS_RERUN"]
    assert len(ex) == 1 and len(ex[0].body) == 1 and isinstance(ex[0].body[0], ast.Try)
    t = ex[0].body[0]
    assert [ast.unparse(h.type) for h in t.handlers] == ["Exception"] and not t.orelse and not t.finalbody
    assert not [x for x in ast.walk(t) if isinstance(x, (ast.Raise, ast.Assert))]
    assert {"N1X_GL", "n1_gap_guard", "N1X_STATS"} <= _n1_names(t)
    hx = [x for x in ast.walk(t.handlers[0]) if isinstance(x, ast.Assign)]   # сбой упражнения -> N1X_STATS['gap_guard']
    assert len(hx) == 1 and ast.unparse(hx[0].targets[0]) == "N1X_STATS['gap_guard']"
    rep = [n for n in ast.walk(ast.parse(r)) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "N1_REPORT"
           and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "dict"]
    assert {"verdict", "driver_ok", "health", "gap_guard_exercise", "gap_guard_exercise_ok"} <= \
        {k.arg for k in rep[0].value.keywords}
    assert all(any(k.arg == "verdict" for k in n.value.keywords) for n in rep) and len(rep) == 2
    assert "| verdict {N1_REPORT['verdict']} |" in r
    # строка драйвера v15: real — после стража (len(_n1_run) - синтетика), всего N1 — рядом; правка ровно одна
    assert r.count(pk.N1G_DRVLOG[1]) == 1 and pk.N1G_DRVLOG[0] not in r
    drv_log = [n for n in body if isinstance(n, ast.Expr) and "[N1] driver: status" in ast.unparse(n)]
    assert len(drv_log) == 1 and body.index(drv_log[0]) == drv + 1
    assert "len(_n1_run) - len(_n1_x_items)" in ast.unparse(drv_log[0]) and "{len(_n1_items)} N1" in ast.unparse(drv_log[0])
    fin = _cell(nb, "def _factorial_entry(scope):")
    assert fin.count(pk.N1G_WIN + pk.N1G_WIN_AT) == 1
    assert fin.index('        gl = scope["gl_of"](mid)\n') < fin.index(pk.N1G_WIN) < fin.index("        if ice and gl:\n")
    assert '"gap_window_rows": sum(bool(a.get("n1_gap_window")) for a in audits),' in fin
    no_guard = SimpleNamespace(gl_covered_only=None, ours_gap_beta=None)
    assert all(pk.N1G_WIN not in new for _, new in pk.n1j_pairs(no_guard))


def _n1_guard_stub(scores, ice_scores):
    """Своя заглушка n1_gap_guard (не код v15): оставить молекулы, у словаря ICE которых есть конечный float."""
    ice_scores = ice_scores if isinstance(ice_scores, dict) else {}
    fin = {m for m in scores if any(isinstance(v, float) and math.isfinite(v)
                                    for v in (ice_scores.get(str(m)) or {}).values())}
    return {m: v for m, v in scores.items() if m in fin}, set(scores) - fin


def test_n1_gap_guard_snippets(capsys):
    """Наши вставки N1-GAP-GUARD (текст сборщика, не чужой код; n1_gap_guard — заглушка): до драйвера в `_n1_run` — только
    N1-молекулы с конечным ICE и вся синтетика, N1_GAP_LEFT — прочие (флаг выключен — все); после драйвера — страховка
    дополняет N1_GAP_LEFT; упражнение коммита — только лог и N1X_STATS['gap_guard'] (счётчики или error; сбой в нём не
    выходит наружу), на скоринге не исполняется."""
    items = [dict(mid=1, cands=["A"]), dict(mid="2", cands=["B"]), dict(mid=3, cands=["C"])]
    ice = {"1": {"A": 0.5}, "2": {"B": None}, "7": {"A": 1.0}}
    x = [dict(mid="n1x:7")]
    g = dict(N1_GAP_GUARD=True, N1_GAP_LEFT=set(), n1_gap_guard=_n1_guard_stub, ICE_SCORES=ice, _n1_items=items,
             _n1_x_items=x)
    exec(compile(textwrap.dedent(pk.N1G_PRE), "n1g_pre", "exec"), g)
    assert g["_n1_run"] == [items[0]] + x and g["N1_GAP_LEFT"] == {"2", "3"}
    assert "gap guard before the driver: N1 molecules 3 | no finite ICE score -> not sent, left as before " \
           "(OURS-gap / unrescored) 2 | sent 1" in capsys.readouterr().out
    g = dict(N1_GAP_GUARD=False, N1_GAP_LEFT=set(), ICE_SCORES=ice, _n1_items=items, _n1_x_items=x)
    exec(compile(textwrap.dedent(pk.N1G_PRE), "n1g_pre", "exec"), g)
    assert g["_n1_run"] == items + x and g["N1_GAP_LEFT"] == set()

    def post(rerun, xgl):
        g = dict(N1_GAP_GUARD=True, N1_GAP_LEFT={"3"}, n1_gap_guard=_n1_guard_stub, ICE_SCORES=ice, IS_RERUN=rerun,
                 _n1_real={"1": {"A": 0.1}, "5": {"A": 0.2}}, N1X_GL=xgl, N1X_STATS={})
        exec(compile(textwrap.dedent(pk.N1G_FILTER), "n1g_filter", "exec"), g)
        return g, capsys.readouterr().out
    xgl = {"n1x:7": {"A": 0.3}, "n1x:2": {"B": 0.4}, "n1x:9": {"A": 0.5}}
    g, out = post(False, xgl)
    assert set(g["_n1_real"]) == {"1"} and g["N1_GAP_LEFT"] == {"3", "5"}
    assert g["N1X_STATS"]["gap_guard"] == dict(synthetic=3, source_ice_dicts=2, kept=1, left=2)
    assert "gap guard exercise: synthetic N1 molecules with GL 3 | source ICE dicts 2 | finite ICE -> kept 1" in out
    g, out = post(True, xgl)                        # скоринг: упражнения нет
    assert "gap_guard" not in g["N1X_STATS"] and "[N1X]" not in out and set(g["_n1_real"]) == {"1"}
    g, out = post(False, {"bad-key": {}})           # сбой упражнения — только лог и отметка для verdict
    assert "[N1X] gap guard exercise failed (log only): IndexError" in out and set(g["_n1_real"]) == {"1"}
    assert list(g["N1X_STATS"]["gap_guard"]) == ["error"] and g["N1X_STATS"]["gap_guard"]["error"].startswith("IndexError")
    g, out = post(False, {"n1x:2": {"B": 0.4}})     # ICE источника без конечных скоров — kept 0 (verdict DEGRADED)
    assert g["N1X_STATS"]["gap_guard"] == dict(synthetic=1, source_ice_dicts=1, kept=0, left=1)


def test_n1_report_verdict(capsys):
    """N1-LOG (наш текст): verdict OK = «N1 OK», драйвер ok / нечего скорить и упражнение стража коммита (если было)
    оставило > 0; «N1 OK» при сбое / бюджете / kill драйвера или при упражнении с kept 0 / сбоем — DEGRADED; иначе FAILED;
    N1_REPORT (с gap_guard_exercise) — JSON; сбой самой сводки — FAILED и лог."""
    def run(health, drv, xstats=None):
        g = dict(json=json, N1_HEALTH=health, N1_DRV=drv, N1_COMPLEMENT=False, N1_GAP_GUARD=True, N1_GAP_LEFT={"x"},
                 N1_BUDGET=1200.0, N1_STATS={"blind": 2}, N1_MIDS={"a", "b"}, N1_GL_MIDS={"a"}, N1_ICE_DROPPED=set())
        if xstats is not None:
            g["N1X_STATS"] = xstats
        exec(compile(pk.N1A_LOG, "n1_log", "exec"), g)
        return g["N1_REPORT"], capsys.readouterr().out
    ok = "N1 OK: 1 of 2 N1 molecules GL-scored (3 candidates), driver ok, clashes dropped 0"
    for health, drv, verdict, dok in ((ok, {"status": "ok"}, "OK", True), (ok, {"status": "nothing to score"}, "OK", True),
                                      (ok, {"status": "budget"}, "DEGRADED", False), (ok, {"status": "error"}, "DEGRADED", False),
                                      (ok, {"status": "init"}, "DEGRADED", False), (ok, {}, "DEGRADED", False),
                                      ("N1 FAILED: RuntimeError('x')", {}, "FAILED", False)):
        rep, out = run(health, drv)
        assert (rep["verdict"], rep["driver_ok"]) == (verdict, dok), (health, drv)
        assert json.loads(json.dumps(rep)) == rep and f"| verdict {verdict} | {health}" in out
        assert rep["gap_left"] == 1 and rep["eligible"] == 2 and rep["gl_scored"] == 1
        assert rep["gap_guard_exercise"] is None and rep["gap_guard_exercise_ok"] is True
    ex = dict(synthetic=12, source_ice_dicts=12)    # упражнение стража коммита (N1X_STATS['gap_guard'])
    for xstats, drv, verdict, xok, tail in (
            ({}, {"status": "ok"}, "OK", True, "gap guard left 1) | verdict OK"),
            ({"armB_guard": "ok"}, {"status": "ok"}, "OK", True, "gap guard left 1) | verdict OK"),
            ({"gap_guard": dict(ex, kept=5, left=7)}, {"status": "ok"}, "OK", True,
             "gap guard left 1; commit gap guard exercise kept 5 of 12) | verdict OK"),
            ({"gap_guard": dict(ex, kept=0, left=12)}, {"status": "ok"}, "DEGRADED", False,
             "commit gap guard exercise kept 0 of 12) | verdict DEGRADED"),
            ({"gap_guard": dict(ex, source_ice_dicts=0, kept=0, left=12)}, {"status": "ok"}, "DEGRADED", False,
             "kept 0 of 12) | verdict DEGRADED"),
            ({"gap_guard": dict(error="IndexError('x')")}, {"status": "ok"}, "DEGRADED", False,
             "commit gap guard exercise FAILED IndexError('x')) | verdict DEGRADED"),
            ({"gap_guard": dict(ex, kept=5, left=7)}, {"status": "budget"}, "DEGRADED", True, "| verdict DEGRADED")):
        rep, out = run(ok, drv, xstats)
        assert (rep["verdict"], rep["gap_guard_exercise_ok"]) == (verdict, xok), xstats
        assert rep["gap_guard_exercise"] == xstats.get("gap_guard") and json.loads(json.dumps(rep)) == rep
        assert tail in out, out
    rep, _ = run("N1 FAILED: RuntimeError('x')", {}, {"gap_guard": dict(ex, kept=0, left=12)})
    assert rep["verdict"] == "FAILED" and rep["gap_guard_exercise_ok"] is False
    rep, out = run(ok, None)                        # N1_DRV не словарь — сводка падает только в лог
    assert rep["verdict"] == "FAILED" and rep["health"].startswith("N1 report failed") and "[N1] report failed" in out


@needs_n1
@pytest.mark.parametrize("line", ["c", "m"])
def test_n1_joint_toy_final_fusion(line, c12a, c13, m12, m13, tmp_path, monkeypatch):
    """Финал c13 / m13 на игрушечных входах: без N1_GL_MIDS — как c12 / m12; N1-молекула m1 с конечным ICE — в варианте
    совместно ICE + прокси-GL (gl_fuse.rerank_multi([ice, gl])), контроль E004 и прочие строки — прежние; отчёт
    n1_challenger; m-линия: оверлей и контроль covered-only не меняются, у m1 — мимо _rerank_covered."""
    monkeypatch.chdir(tmp_path)
    f0, f1 = (_final_cells(c12a[0]), _final_cells(c13[0])) if line == "c" else (_final_cells(m12[0]), _final_cells(m13[0]))
    g0, g1 = _toy_scope(), _toy_scope()
    r0, r1 = list(_run_final_fusion(f0, g0)), list(_run_final_fusion(f1, g1))
    assert r0 == r1
    rep = g1["FACTORIAL_REPORT"]["n1_challenger"]
    assert rep["joint_rerank_rows"] == 0 == rep["proxy_covered_molecules"] and rep["complement"] is True
    assert {k: v for k, v in g1["FACTORIAL_REPORT"].items() if k != "n1_challenger"} == g0["FACTORIAL_REPORT"]

    def scope():                                    # m1 — N1-молекула с прокси-GL (A, C) и конечным ICE (A, B, C)
        g = _toy_scope()
        g["ICE_SCORES"]["m1"] = {"A": 0.0, "B": 0.0, "C": 1.0}
        g["N1_GL_MIDS"], g["N1_COMPLEMENT"], g["N1_GAP_GUARD"] = {"m1"}, False, True
        return g
    g0, g1 = scope(), scope()
    (ctrl0, sub0), (ctrl1, sub1) = list(_run_final_fusion(f0, g0)), list(_run_final_fusion(f1, g1))
    assert ctrl1 == ctrl0 == r0[0]
    assert {k: v for k, v in sub1.items() if k != "m1"} == {k: v for k, v in sub0.items() if k != "m1"}
    # z(слитый) по A, B, C: 0.877, 0.209, -1.086; z(GL) по A, C: -0.707, +0.707; z(ICE): -0.577, -0.577, 1.155
    assert sub0["m1"] == ("B;A;C;D;E" if line == "c" else "A;B;C;D;E") and sub1["m1"] == "C;B;A;D;E"
    ref = _ref_fuse()["rerank_multi"](["A", "B", "C"], None, [0.4, 1.6 / 5, 1 / 6], ["F1"] * 3,
                                      [g1["ICE_SCORES"]["m1"], g1["gl_of"]("m1")], [1.0, 1.0], top_n=3)
    assert [["A", "B", "C"][i] for i in ref] == ["C", "B", "A"]
    rep = g1["FACTORIAL_REPORT"]["n1_challenger"]
    assert rep == {"complement": False, "proxy_covered_molecules": 1, "joint_rerank_rows": 1, "joint_finite_ice_rows": 1,
                   "joint_finite_both_rows": 1, "gap_guard": True, "gap_window_rows": 0,
                   "n1_rows_by_branch": {"glacier": 1, "ours_gap": 0, "ice_fallback": 0, "unrescored": 0,
                                         "no_engine": 0, "placeholder": 0}}
    if line == "m":
        s0, s1 = g0["GL_COVERED_STATS"], g1["GL_COVERED_STATS"]
        assert s1["control"] == s0["control"] and s1["overlay"] == s0["overlay"] == s0["control"]
        assert s0["final"]["calls"] == 1 and s1.get("final", {}).get("calls", 0) == 0
        assert s1["ice_final"] == s0["ice_final"]

    def scope_w(proxy, guard=True):                 # m1: конечный ICE только вне окна (Z); proxy=False — c12 / m12 без
        g = _toy_scope()                            # прокси-GL у m1
        g["ICE_SCORES"]["m1"] = {"Z": 0.5}
        if proxy:
            g["N1_GL_MIDS"], g["N1_COMPLEMENT"], g["N1_GAP_GUARD"] = {"m1"}, False, guard
        else:
            g["gl_of"] = lambda m: {}
        return g
    gw0, gw1, gw2 = scope_w(False), scope_w(True), scope_w(True, guard=False)
    (_, sw0), (_, sw1), (_, sw2) = (list(_run_final_fusion(f, g)) for f, g in ((f0, gw0), (f1, gw1), (f1, gw2)))
    assert sw1 == sw0                               # N1-GAP-GUARD по окну: финал = сборка без N1 (ветка ours_gap) — при
    #                                                 тех же PREFUSION_LISTS; ранние проходы (список PubChem, слияние
    #                                                 яч. 19) прокси видят, как у v22, и на Kaggle first может отличаться
    rep = gw1["FACTORIAL_REPORT"]["n1_challenger"]
    assert rep["gap_window_rows"] == 1 and rep["joint_rerank_rows"] == 0
    assert rep["n1_rows_by_branch"]["ours_gap"] == 1 == gw0["FACTORIAL_REPORT"]["ours_gap_rows"]
    rep = gw2["FACTORIAL_REPORT"]["n1_challenger"]  # без стража — прокси-GL уводит m1 в glacier (ICE вне окна)
    assert rep["gap_window_rows"] == 0 and rep["joint_rerank_rows"] == 1 and rep["n1_rows_by_branch"]["glacier"] == 1
    assert {k: v for k, v in sw2.items() if k != "m1"} == {k: v for k, v in sw0.items() if k != "m1"}


@needs_n1
def test_n1_budget(c13):
    """--n1-budget 900: ровно строка N1_BUDGET блока и заметка первой ячейки."""
    nb0, meta0 = c13
    nb1, meta1 = _build(C12A + N1 + ["--n1-budget", "900"])
    c0, c1 = _code(nb0), _code(nb1)
    diff = [(a, b) for a, b in zip(c0, c1) if a != b]
    assert len(c0) == len(c1) and len(diff) == 1 and meta1 == meta0
    l0, l1 = diff[0][0].splitlines(), diff[0][1].splitlines()
    dl = [(a, b) for a, b in zip(l0, l1) if a != b]
    assert len(l0) == len(l1) and dl == [("N1_BUDGET = 1200.0 if IS_RERUN else 600.0",
                                          "N1_BUDGET = 900.0 if IS_RERUN else 600.0   # N1-BUDGET (kratosyan): v15 — 1200 с")]
    assert "N1 GLACIER budget 900 s instead of 1200 s" in nb1["cells"][0]["source"][1]
    assert "N1 GLACIER budget" not in nb0["cells"][0]["source"][1]


# собранные папки c- и m-линии (artifacts/kaggle/<out>) = свежая сборка побайтно; c13 / m13 — с --n1a --n1-joint
E006_LINE = {"c11": (C11A, "e006_c11_kernel", "casmi26-e006-c11"), "c12": (C12A, "e006_c12_kernel", "casmi26-e006-c12"),
             "m11": (M11, "clean_m11_kernel", "casmi26-clean-m11"), "m12": (M12, "clean_m12_kernel", "casmi26-clean-m12"),
             "c13": (C12A + N1, "e006_c13_kernel", "casmi26-e006-c13"),
             "m13": (M12 + N1, "clean_m13_kernel", "casmi26-clean-m13"),
             "c14": (C12A + ["--e2-nofp-bal"], "e006_c14_kernel", "casmi26-e006-c14"),
             "m14": (M12 + ["--e2-nofp-bal"], "clean_m14_kernel", "casmi26-clean-m14"),
             "c15": (C12A + ["--e2-nofp-bal"] + N1 + ["--pc-cand-gate"], "e006_c15_kernel", "casmi26-e006-c15"),
             "c16": (C12A + N1 + ["--pc-cand-gate"], "e006_c16_kernel", "casmi26-e006-c16"),
             "c17": (C12A + N1 + ["--pc-cand-gate", "--gl-covered-only", "final"], "e006_c17_kernel", "casmi26-e006-c17"),
             # c16g (25.10, LB) — историческая: casmi-glr bb9e5e79… + чекпойнт casmi26-glacier; сборщик её больше не воспроизводит
             "c16h": (C12A + N1 + ["--pc-cand-gate", "--own-gl"], "e006_c16h_kernel", "casmi26-e006-c16h"),
             # c16i = c16h + --own-ice (WP11, docs/icr-design.md §4.5): свой раннер ICEBERG casmi-icr, колёса site —
             # выход кернела casmi-sim-wheels; + --pin-ahmed-sha (§4.4, T15): пины sha256 всех файлов ahmed
             "c16i": (C12A + N1 + ["--pc-cand-gate", "--own-gl", "--own-ice", "--pin-ahmed-sha"], "e006_c16i_kernel",
                      "casmi26-e006-c16i"),
             # c18 = c16i + --gl-covered-only final (T14, docs/icr-design.md): ячейка covered-only — новый текст
             # GL_COVERED_CELL (c17 пересобрана с ним же); отличия от c16i — test_c18_diff_vs_c16i
             "c18": (C12A + N1 + ["--pc-cand-gate", "--own-gl", "--own-ice", "--pin-ahmed-sha", "--gl-covered-only",
                                  "final"], "e006_c18_kernel", "casmi26-e006-c18")}
# c19 = c18 + --e1-det: аддукт объединённого спектра E1 — первый максимум (casmi.engine пересобран в памяти в ячейке E1);
# отличия от c18 — test_c19_diff_vs_c18
E006_LINE["c19"] = (E006_LINE["c18"][0] + ["--e1-det"], "e006_c19_kernel", "casmi26-e006-c19")
# c20 = c19 + A4R (c12-R шаг 0, docs/c12r-runbook.md §4): голос OURS — модель A4R из выхода нашего кернела
# casmi-train-a4ptrain (15.10, лог есть) вместо локальной A4P; флаг --ours-sha (sha256 models/A4R.json из k0) — после k0.
# Отличия от c19 — test_c20_diff_vs_c19
E006_LINE["c20"] = (E006_LINE["c19"][0] + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain"],
                    "e006_c20_kernel", "casmi26-e006-c20")
# c21 = c19 + --v4b-own (c12-R шаги 5–6, docs/c12r-runbook.md §3.10; база c19 — путь (ii) c20, EXPERIMENTS §50): Engine 1 на
# D' и R1 (и своих ресурсах семейств) из выхода нашего кернела casmi-c12r-v4b (k9); fe_D.pt и ranker_v4b.pkl ahmed не
# открываются. Папка e006_c21_kernel не собирается до карточки c21 (сверка с собранной — пропуск). Отличия от c19 —
# test_c21_diff_vs_c19
E006_LINE["c21"] = (E006_LINE["c19"][0] + ["--v4b-own"], "e006_c21_kernel", "casmi26-e006-c21")
# c21r0 / c21o / c21od — диагностика c21 (EXPERIMENTS §52, --e1-mix; не финалы): c19 с заменой части артефактов Engine 1
# на c12-R. LB-разности: c21r0 − c19 — ранкер R0 на тех же входах (D, ресурсы ahmed); c21o − c19 — свои ресурсы семейств;
# c21od − c21o — D'; c21 − c21od — R1 против v4b (на O, D'). Отличия от c19 — test_e1_mix_diff_vs_c19
E1MIX_LINE = {"c21r0": "ranker=R0", "c21o": "res=O", "c21od": "res=O,d=Dp"}
for _k, _s in E1MIX_LINE.items():
    E006_LINE[_k] = (E006_LINE["c19"][0] + ["--e1-mix", _s], f"e006_{_k}_kernel", f"casmi26-e006-{_k}")
# a0 / b0 — гигиенические базы (EXPERIMENTS §54): a0 = c20, b0 = c21 + A4R, обе с --provenance (только ячейка 0). Папки
# собираются после карточки; отличия — test_a0_diff_vs_c20, test_b0_diff_vs_c21
E006_LINE["a0"] = (E006_LINE["c20"][0] + ["--provenance"], "e006_a0_kernel", "casmi26-e006-a0")
E006_LINE["b0"] = (E006_LINE["c21"][0] + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain", "--provenance"],
                   "e006_b0_kernel", "casmi26-e006-b0")


@needs_src
@pytest.mark.parametrize("name", sorted(E006_LINE))
def test_e006_line_artifacts_match_build(name, tmp_path, monkeypatch):
    """Собранные e006_c11 / c12, clean_m11 / m12 (c13 / m13 с N1, c14 / m14 с --e2-nofp-bal, c15 — c14 + N1 + гейт pc465)
    совпадают со свежей сборкой побайтно: флаги N1 без своих значений сборку не трогают."""
    flags, out, slug = E006_LINE[name]
    ref = config.PROJECT_ROOT / "artifacts" / "kaggle" / out
    if not (ref / f"{slug}.ipynb").is_file():
        pytest.skip(f"нет собранного {out}")
    if "--n1a" in flags and N1_SRC is None:
        pytest.skip("нет скачанного ahmedberatozer v15 ($CASMI_N1_SRC)")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
             "--slug", slug, "--out", "x"] + flags)
    _assert_artifact(tmp_path / "kaggle" / "x", ref, slug, flags)


def _n1_v22():
    for p in (os.environ.get("CASMI_N1_V22"),
              config.PROJECT_ROOT / "artifacts" / "kaggle" / "n1_src" / "v22" / "casmi26-v22-n1-challenger.ipynb"):
        if p and pathlib.Path(p).is_file():
            return pathlib.Path(p)
    return None


@pytest.mark.skipif(_n1_v22() is None, reason="нет скачанного ahmedberatozer v22 ($CASMI_N1_V22)")
def test_n1_joint_texts_in_v22():
    """Строки челленджера сборщика (конфиг, лог покрытия, правки финала c-линии, отчёт без двух наших ключей, печать) —
    дословно строки v22 (яч. 21 / 33; только разбор JSON)."""
    cells = ["".join(c["source"]) for c in json.load(open(_n1_v22()))["cells"] if c["cell_type"] == "code"]
    c21 = next(s for s in cells if pk.N1A_BLOCK_START in s).splitlines()
    c33 = next(s for s in cells if "def _factorial_entry(scope):" in s).splitlines()
    rep = pk.N1J_REP_ADD.splitlines()
    i = next(k for k, ln in enumerate(rep) if "N1-JOINT (kratosyan)" in ln)
    ours = rep[i:-1]
    assert [ln.split(":")[0].strip() for ln in ours if '":' in ln] == ['"gap_guard"', '"gap_window_rows"',
                                                                        '"n1_rows_by_branch"']
    for text, cell in ((pk.N1J_CONFIG[1], c21), (pk.N1J_COVERAGE, c21), (pk.N1J_AUDIT, c33), (pk.N1J_CMT[1], c33),
                       (pk.N1J_GL[1], c33), (pk.N1J_BRANCH, c33), ("\n".join(rep[:i] + rep[-1:]), c33), (pk.N1J_FV, c33)):
        for ln in text.splitlines():
            assert ln in cell, ln
    s21, s33 = "\n".join(c21), "\n".join(c33)
    assert pk.N1J_COVERAGE.rstrip("\n") in s21 and pk.N1J_CONFIG[1].rstrip("\n") in s21
    assert "\n".join(rep[:i]) in s33 and pk.N1J_AUDIT.rstrip("\n") in s33


# ---- --pc-cand-gate: гейт pc465 (sanpier pubchem-neural025-lb-0-466 V2; dmitriigluzdov V26; откат hailonglv) ---------
# Источники — скачанные версии ($CASMI_PC465_SRC или artifacts/kaggle/pc465_src/: sp_v1 / sp_v2 / dm_v25 / dm_v26
# .raw.json, hl_v2.ipynb; локальные копии чужих ноутбуков, в git не класть): только разбор JSON и AST, без исполнения.
# Игрушки исполняют ячейки НАШЕЙ сборки (канал E006 и слияние с портированными строками), как прочие тесты сборщика.
def _pc465(name):
    d = pathlib.Path(os.environ.get("CASMI_PC465_SRC") or config.artifacts_dir() / "kaggle" / "pc465_src")
    return d / name if (d / name).is_file() else None


needs_pc465 = pytest.mark.skipif(_pc465("sp_v2.raw.json") is None or _pc465("dm_v26.raw.json") is None,
                                 reason="нет скачанных sanpier V2 / dmitriigluzdov V26 ($CASMI_PC465_SRC)")
PCG = ["--pc-cand-gate"]


def _src_cells(path):
    return ["".join(c["source"]) for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]


def _src_cell(path, marker):
    hit = [s for s in _src_cells(path) if marker in s]
    assert len(hit) == 1, (path.name, marker, len(hit))
    return hit[0]


def _lit(src, name):
    """Значение строкового литерала присваивания name ячейки (ast, без исполнения)."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return n.value.value
    raise KeyError(name)


def _lines(text):
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _strip_lits(src):
    """Исходник ячейки с длинными строковыми литералами (встроенные модули) → '<LIT>'."""
    segs = [ast.get_source_segment(src, n) for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 2000]
    for seg in segs:
        src = src.replace(seg, "<LIT>")
    return src


def test_pc_cand_gate_flags_errors(capsys):
    """--pc-cand-gate: только канал E006 (c-линия без --clean, --pc-e1); --pc-ours (свой канал, Calibration.apply),
    --clean без --pc-e1 (канал выключен), --join-n, --pseudo / --bench (pseudo_eval переигрывает старый гейт) — отказ."""
    if SRC is None:
        pytest.skip("нет скачанного E006 ($CASMI_E006_SRC)")
    for flags, match in ((MIN1 + PCG, "с --pc-ours"), (CLEAN_MIN + PCG, "PubChem-канал выключен"),
                         (["--join-n", "5"] + PCG, "с --join-n"), (C12A + PSEUDO + PCG, "--pseudo / --bench"),
                         (M7 + BENCH + PCG, "--pseudo / --bench")):
        with pytest.raises(SystemExit):
            _args(flags)
        assert match in capsys.readouterr().err, flags
    for flags in (PCG, C12A + PCG, M3 + PCG, M12 + PCG):
        assert _args(flags).pc_cand_gate


@needs_src
@pytest.mark.parametrize("line", ["e006", "c12", "m3", "m12"])
def test_pc_cand_gate_only_intended_cells(line):
    """Флаг меняет ровно первую ячейку (заметка, атрибуция), ячейку канала (V17_PATCH, RUNNER — строки V2; удаление
    старого pc_lists.json, лог кода выхода) и ячейку слияния (функция, правило, итог, run_manifest); kernel-metadata,
    CORE и прочие ячейки — как без флага. Порог правила — порог старого гейта (E006 250.0, --pc-rel 150)."""
    flags = {"e006": [], "c12": C12A, "m3": M3, "m12": M12}[line]
    args = _args(flags + PCG)
    nb0, meta0 = _build(flags)
    nb1, meta1 = _build(flags + PCG)
    assert meta1 == meta0 and len(nb0["cells"]) == len(nb1["cells"])
    i_pc, i_mg = _code_ix(nb0, pk.PC_RUN_OLD)[0], _code_ix(nb0, pk.PCG_MERGE_MARK)[0]
    assert [i for i, (a, b) in enumerate(zip(nb0["cells"], nb1["cells"])) if a != b] == [0, i_pc, i_mg]
    p0, p1 = ("".join(nb["cells"][i_pc]["source"]) for nb in (nb0, nb1))
    assert _lit(p1, "CORE") == _lit(p0, "CORE")
    for name, pairs in (("V17_PATCH", pk.PCG_PROBE), ("RUNNER", pk.PCG_RUNNER)):
        v = _lit(p1, name)
        for old, new in reversed(pairs):
            assert v.count(new) == 1, new[:60]
            v = v.replace(new, old)
        assert v == _lit(p0, name), name
    rest = _strip_lits(p1).replace(pk.PCG_UNLINK_AT + pk.PCG_UNLINK, pk.PCG_UNLINK_AT)
    assert rest.replace(pk.PCG_RC_AT + pk.PCG_RC, pk.PCG_RC_AT) == _strip_lits(p0)
    m0, m1 = ("".join(nb["cells"][i_mg]["source"]) for nb in (nb0, nb1))
    promo = 250.0 if args.pc_rel is None else args.pc_rel
    tail = pk.PC_REL_OLD if args.pc_rel is None else pk.PC_REL_NEW.format(rel=args.pc_rel)
    gate_new = pk.PCG_GATE_NEW.replace("__REL__", repr(float(promo)))
    stats = pk.fill(pk.PCG_STATS, {"__REL__": repr(float(promo))})
    assert f"candidate_rel > {float(promo)!r})" in m1 and f"or rel > {float(promo)!r})" in m1
    back = (m1.replace(pk.PCG_FN + pk.PCG_FN_AT, pk.PCG_FN_AT)
            .replace(gate_new, pk.fill(pk.PCG_GATE_OLD, {"__TAIL__": tail}))
            .replace(pk.PCG_STATS_AT + stats, pk.PCG_STATS_AT)
            .replace(pk.PC_OURS_MANIFEST_AT + pk.PCG_MANIFEST_ADD, pk.PC_OURS_MANIFEST_AT))
    assert back == m0
    i_slots, i_ev = m1.index("slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE"), m1.index("_ev, _why = candidate_")
    assert i_slots < i_ev                                   # слоты — по rel канала, до доказательств лидера
    h0, h1 = "".join(nb0["cells"][0]["source"]), "".join(nb1["cells"][0]["source"])
    note = "candidate-aware PubChem promotion (the pc465 gate of sanpier/pubchem-neural025-lb-0-466 V2, run 361467701"
    assert note in h1 and note not in h0 and f"or margin > {promo:g})" in h1
    assert (pk.PCG_ATTR in h1) == ("## Attribution" in h0)
    if pk.PCG_ATTR in h1:
        assert h1.index(pk.PCG_ATTR) + len(pk.PCG_ATTR) == h1.index(pk.ATTRIBUTION_E1_AT)
    assert _name_errors(_code(nb1)) == [] and json.loads(json.dumps(nb1)) == nb1


@needs_src
def test_pc_cand_gate_probe_toy():
    """probe_one (CORE + V17_PATCH сборки) на игрушке: promotion_evidence — по ключу каждой строки списка, в порядке
    списка; smiles — представитель ключа в списке, S = pc_fz (S списка), pop — приор строки, raw_fz — сырое f·z; S и
    top_pop канала — доказательства первого ключа; fz_top ≥ всех raw_fz; ключ пула, пустой ключ, нечитаемая молекула — не
    в списке; сам список — как без флага; JSON сохраняет порядок."""
    p0, p1 = (_cell(_build(f)[0], pk.PC_RUN_OLD) for f in ([], PCG))
    smis = ["S0", "S1", "S2", "S3", "S4", "S5", "bad", "S6"]
    keys = {"S0": "k0", "S1": "k1", "S2": "kpool", "S3": "k1", "S4": "k4", "S5": None, "S6": "k6"}
    rng = np.random.default_rng(3)
    bits = np.arange(8)
    fps = {s: rng.integers(0, 2, 16).astype(np.uint8) for s in smis}
    z = rng.normal(0, 1, 8).astype(np.float32)
    ls, lp = rng.uniform(0, 8, len(smis)), rng.uniform(0, 8, len(smis))

    def run(src):
        g = {}
        exec(compile(_lit(src, "CORE") + _lit(src, "V17_PATCH"), "probe_core2", "exec"), g)
        g["_W"].update(chem=SimpleNamespace(score_key=keys.get, raw_fingerprint=lambda s: fps[s]),
                       Chem=SimpleNamespace(MolFromSmiles=lambda s: None if s == "bad" else s),
                       ecfp4=SimpleNamespace(GetFingerprintAsNumPy=lambda m: fps[m]), mass=np.full(len(smis), 100.0),
                       bits=bits, sel_e=np.where(bits < 4096)[0], raw_e=bits, pool_keys={"kpool"}, ls=ls, lp=lp)
        g.update(_window=lambda t: list(smis), _POP_LAM=0.25, _POP_UNION=0)
        return g["probe_one"](("m", 100.0, z))
    mid0, out0, s0, k0, d0 = run(p0)
    mid, out, out_s, out_k, d = run(p1)
    assert (mid, out, out_s, out_k) == (mid0, out0, s0, k0) and "promotion_evidence" not in d0
    assert {k: v for k, v in d.items() if k not in ("promotion_evidence", "secs")} == \
        {k: v for k, v in d0.items() if k != "secs"}
    ev = d["promotion_evidence"]
    assert list(ev) == out_k and set(out_k) == {"k0", "k1", "k4", "k6"}
    raw = {s: float(fps[s][bits].astype(np.float32) @ z) for s in smis if s != "bad"}
    for i, k in enumerate(out_k):
        e = ev[k]
        assert e["smiles"] == out[i] and e["S"] == out_s[i] and e["raw_fz"] == raw[out[i]]
        assert e["pop"] == pytest.approx(float(np.float32(ls[smis.index(out[i])]) + np.float32(lp[smis.index(out[i])])))
    assert ev["k1"]["smiles"] in ("S1", "S3") and d["S"] == ev[out_k[0]]["S"] and d["top_pop"] == ev[out_k[0]]["pop"]
    assert d["fz_top"] == max(raw[s] for s in smis if s != "bad" and keys[s] not in (None, "kpool"))
    assert all(e["raw_fz"] <= d["fz_top"] for e in ev.values())
    assert list(json.loads(json.dumps(ev))) == out_k


@needs_src
def test_pc_cand_gate_channel_cell_failure_tolerant(tmp_path, monkeypatch, capsys):
    """Ячейка канала (subprocess подменён): старый pc_lists.json удаляется до раннера — сбой раннера без файла даёт пустой
    PC и «PUBCHEM CHANNEL FAILED» (без флага прочёлся бы старый файл); ненулевой код выхода с записанным файлом — только
    громкий лог, списки читаются (как у E006); таймаут — пустой PC; ноутбук не падает ни в одном случае."""
    monkeypatch.chdir(tmp_path)
    cells = {f: _cell(_build(fl)[0], pk.PC_RUN_OLD) for f, fl in (("old", []), ("new", PCG))}
    good = {"m1": {"pc": ["A"], "pc_keys": ["kA"], "promotion_evidence": {}}}

    def run_cell(which, rc, write, raise_timeout=False):
        work = tmp_path / f"w_{which}_{rc}_{write}_{raise_timeout}"
        work.mkdir()
        (work / "pc_lists.json").write_text(json.dumps({"stale": {"pc": ["OLD"]}}))

        def fake_run(argv, **kw):
            if raise_timeout:
                raise subprocess.TimeoutExpired(argv, 1)
            if write:
                pathlib.Path(argv[7]).write_text(json.dumps(good))      # <out_json> раннера
            return SimpleNamespace(returncode=rc, stdout="out", stderr="err")
        g = {"os": os, "sys": sys, "json": json, "time": time, "T0": time.time(), "Path": pathlib.Path,
             "subprocess": SimpleNamespace(run=fake_run), "V3CODE": "c", "V3MOD": "m", "POOL_DIR": "p", "PC_DIR": "d",
             "COMP": "comp"}
        exec(compile(cells[which].replace("/kaggle/working", str(work)), "pc_channel", "exec"), g)
        return g["PC"], capsys.readouterr().out
    pc, out = run_cell("new", 1, False)
    assert pc == {} and "PUBCHEM CHANNEL FAILED" in out and "PUBCHEM RUNNER EXIT CODE 1" in out
    assert run_cell("old", 1, False)[0] == {"stale": {"pc": ["OLD"]}}    # E006: старый файл прочёлся бы
    pc, out = run_cell("new", -11, True)
    assert pc == good and "PUBCHEM RUNNER EXIT CODE -11" in out and "PUBCHEM CHANNEL FAILED" not in out
    pc, out = run_cell("new", 0, True)
    assert pc == good and "EXIT CODE" not in out and "FAILED" not in out
    pc, out = run_cell("new", 0, False, raise_timeout=True)
    assert pc == {} and "PUBCHEM CHANNEL FAILED" in out


def _pcg_ev(s, raw, S, pop):
    return dict(smiles=s, raw_fz=raw, S=S, pop=pop)


def _pcg_toy_pc():
    """Списки PubChem после ICE/GL (как их видит слияние): лидер сдвинут / нет, доказательств нет / не тот SMILES /
    нечисловые / без поля; best_pool_fz = NaN."""
    def pc(lead, fz_top, S, pop, best=800.0, **kw):
        k = ["k" + x for x in lead]
        return dict(pc=list(lead), pc_keys=k, pc_fz=[S, 1.0], fz_top=fz_top, S=S, top_pop=pop, best_pool_fz=best,
                    target=300.0, **kw)
    return {
        "m1": pc("BA", 1000.0, 7.0, 6.0, promotion_evidence={"kA": _pcg_ev("A", 1000.0, 7.0, 6.0),
                                                             "kB": _pcg_ev("B", 900.0, 2.0, 0.0)}),   # T → F, сдвиг
        "m2": pc("AB", 1000.0, 7.0, 6.0, promotion_evidence={"kA": _pcg_ev("A", 1000.0, 7.0, 6.0),
                                                             "kB": _pcg_ev("B", 900.0, 2.0, 0.0)}),   # T → T
        "m3": pc("AB", 1000.0, 2.0, 0.0),                                                             # нет: rel 200
        "m4": pc("AB", 900.0, 2.0, 0.0, promotion_evidence={"kA": _pcg_ev("A2", 1000.0, 9.0, 9.0)}),  # не тот SMILES
        "m5": pc("AB", 900.0, 7.0, 6.0, promotion_evidence={"kA": _pcg_ev("A", float("nan"), 7.0, 6.0)}),
        "m6": pc("BA", 900.0, 8.0, 1.0, promotion_evidence={"kA": _pcg_ev("A", 900.0, 8.0, 1.0),
                                                            "kB": _pcg_ev("B", 850.0, 6.5, 5.5)}),    # F → T (pop)
        "m7": pc("AB", 2000.0, 9.0, 9.0),                                                             # lib_max ≥ 0.9
        "m9": pc("AB", 100.0, 1.0, 0.0, best=float("nan"),
                 promotion_evidence={"kA": _pcg_ev("A", 100.0, 1.0, 0.0)}),                           # rel = 1e9
        "m10": pc("AB", 900.0, 2.0, 0.0, promotion_evidence={"kA": dict(smiles="A", raw_fz=1.0, pop=0.0)}),
        "m11": pc("AB", 900.0, 2.0, 0.0, promotion_evidence=None)}


def _run_merge_cell(cell, PC, work, mids=None):
    """Ячейка слияния сборки на игрушке: BASE из трёх строк (m7 — lib_max ≥ LIB_TAU), m8 без PubChem; → (финальные
    списки, глобальные имена)."""
    work.mkdir()
    comp = work / "comp"
    comp.mkdir()
    mids = mids or [f"m{i}" for i in range(1, 12)]
    pd.DataFrame({"molecule_id": mids, "smiles": "CCO"}).to_csv(comp / "sample_submission.csv", index=False)
    base = {m: (["b1", "b2", "b3"], ["kb1", "kb2", "kb3"], 0.95 if m == "m7" else 0.5) for m in mids}
    g = {"np": np, "pd": pd, "os": os, "json": json, "time": time, "T0": time.time(), "COMP": str(comp),
         "te": pd.DataFrame({"molecule_id": mids}), "BASE": base, "PC": copy.deepcopy(PC), "LIB_TAU": 0.9,
         "REL_TH": 600.0, "SLOTS_AGG": [2, 4, 6, 8, 10], "SLOTS_GENTLE": [4, 8, 12, 16, 20], "n_err": 0,
         "CLAW_ICE_HEALTH": "ok", "CLAW_GL_HEALTH": "ok", "MAN": {"families": []}, "E2_BANKS_INFO": {},
         "E2_NOFP_OURS_INFO": {}, "PC_E1_INFO": {}, "dev": "cpu", "torch": None}
    cwd = os.getcwd()
    os.chdir(work)
    try:
        exec(compile(cell, "merge", "exec"), g)
    finally:
        os.chdir(cwd)
    sub = pd.read_csv(work / "submission.csv")
    return {r.molecule_id: r.smiles.split(";") for r in sub.itertuples()}, g


@needs_src
def test_pc_cand_gate_merge_toy(tmp_path, capsys):
    """Ячейка слияния c15-подобной сборки (c12 + гейт) на игрушке: продвижение — по доказательствам лидера после ICE/GL
    (m1: старый гейт продвинул бы B по числам A, новый — нет; m6: наоборот, по pop лидера), слоты — по rel канала;
    без доказательств / не тот SMILES / нечисловые / без поля / None — старый гейт этой молекулы, счёт откатов по
    причинам; PC_CAND_GATE в логе и run_manifest.json, pubchem_promotion_audit.csv (заголовок — и без строк); счёт
    доказательств лидера по всем спискам (untouched тоже); смена лидера считается и у откатов. Без promotion_evidence
    совсем (раннер без патча) — побайтно сабмит старого гейта и предупреждение."""
    nb0, nb1 = _build(C12A)[0], _build(C12A + PCG)[0]
    old, new = _cell(nb0, pk.PCG_MERGE_MARK), _cell(nb1, pk.PCG_MERGE_MARK)
    PC = _pcg_toy_pc()
    f0, g0 = _run_merge_cell(old, PC, tmp_path / "old")
    capsys.readouterr()
    f1, g1 = _run_merge_cell(new, PC, tmp_path / "new")
    out = capsys.readouterr().out
    assert f0["m1"][0] == "B" and f1["m1"][0] == "b1" and f1["m1"][:4] == ["b1", "b2", "b3", "B"]   # мягкие слоты
    assert f0["m6"][0] == "b1" and f1["m6"][0] == "B"
    for m in ("m2", "m3", "m4", "m5", "m7", "m8", "m9", "m10", "m11"):
        assert f1[m] == f0[m], m
    assert f1["m2"][0] == f1["m3"][0] == f1["m5"][0] == f1["m9"][0] == "A" and f1["m4"][0] == f1["m10"][0] == "b1"
    gate = g1["PC_CAND_GATE"]
    assert gate == dict(rel_promo=150.0, lists=10, lists_evidence=4, eligible=9, evidence=4, leader_moved=2,
                        old_promoted=5, new_promoted=5, changed=2, true_to_false=1, false_to_true=1,
                        fallback={"missing": 2, "mismatch": 1, "nonfinite": 1, "error KeyError": 1})
    assert g1["stats"]["promoted"] == 5 and g1["stats"] == g0["stats"]
    assert ("PC-CAND-GATE: lists with leader evidence 4 of 10 (all PubChem lists after ICE/GL, untouched included)"
            in out)
    assert ("PC-CAND-GATE: eligible 9 | leader evidence 4 (leader moved by ICE/GL 2) | fallback to the channel gate 5 "
            "{'missing': 2, 'mismatch': 1, 'nonfinite': 1, 'error KeyError': 1} | promoted old 5 -> new 5 | decisions "
            "changed 2 (True->False 1, False->True 1)") in out and "WARNING" not in out
    man = json.load(open(tmp_path / "new" / "run_manifest.json"))
    assert man["pc_cand_gate"] == json.loads(json.dumps(gate)) and "pc_cand_gate" not in json.load(
        open(tmp_path / "old" / "run_manifest.json"))
    audit = pd.read_csv(tmp_path / "new" / "pubchem_promotion_audit.csv")
    assert list(audit.molecule_id) == ["m1", "m2", "m3", "m4", "m5", "m6", "m9", "m10", "m11"]
    assert list(audit.columns) == ["molecule_id", "leader_key", "leader_smiles", "original_S", "original_pop",
                                   "channel_rel", "candidate_S", "candidate_pop", "candidate_rel", "old_promote",
                                   "new_promote", "changed", "fallback", "leader_moved"]
    r1 = audit.set_index("molecule_id").loc["m1"]
    assert r1.leader_key == "kB" and r1.channel_rel == 200.0 and r1.candidate_rel == 100.0 and bool(r1.leader_moved)
    bare = {m: {k: v for k, v in p.items() if k != "promotion_evidence"} for m, p in PC.items()}
    f2, g2 = _run_merge_cell(new, bare, tmp_path / "bare")
    out = capsys.readouterr().out
    assert f2 == f0
    assert (tmp_path / "bare" / "submission.csv").read_bytes() == (tmp_path / "old" / "submission.csv").read_bytes()
    assert g2["PC_CAND_GATE"]["fallback"] == {"missing": 9} and g2["PC_CAND_GATE"]["changed"] == 0
    assert g2["PC_CAND_GATE"]["lists_evidence"] == 0 and g2["PC_CAND_GATE"]["leader_moved"] == 0
    assert "PC-CAND-GATE WARNING: no leader evidence at all" in out
    untouched = {"m7": {**PC["m7"], "promotion_evidence": {"kA": _pcg_ev("A", 2000.0, 9.0, 9.0)}}}   # коммит: подходящих
    _, g4 = _run_merge_cell(new, untouched, tmp_path / "untouched")          # нет, а доказательства видны
    g4 = g4["PC_CAND_GATE"]
    assert (g4["eligible"], g4["lists"], g4["lists_evidence"]) == (0, 1, 1) and "WARNING" not in capsys.readouterr().out
    _, g5 = _run_merge_cell(new, {"m7": PC["m7"]}, tmp_path / "untouched_bare")
    assert g5["PC_CAND_GATE"]["eligible"] == 0 and "WARNING: no leader evidence at all" in capsys.readouterr().out
    moved = copy.deepcopy(PC)                                              # откат при сдвинутом лидере: сдвиг в счёте
    moved["m4"].update(pc=["B", "A"], pc_keys=["kB", "kA"])
    _, g6 = _run_merge_cell(new, moved, tmp_path / "moved")
    assert g6["PC_CAND_GATE"]["leader_moved"] == 3 and g6["PC_CAND_GATE"]["fallback"]["missing"] == 3
    f3, g3 = _run_merge_cell(new, {}, tmp_path / "empty")                 # канал упал: PC пуст
    assert g3["PC_CAND_GATE"]["eligible"] == 0 and all(v == ["b1", "b2", "b3"] for v in f3.values())
    assert (g3["PC_CAND_GATE"]["lists"], g3["PC_CAND_GATE"]["lists_evidence"]) == (0, 0)
    empty = pd.read_csv(tmp_path / "empty" / "pubchem_promotion_audit.csv")   # заголовок есть и без строк
    assert empty.empty and list(empty.columns) == list(audit.columns)


@needs_src
def test_pc_cand_gate_pc_e1_end_to_end(tmp_path, monkeypatch, capsys):
    """Настоящий pc_runner (свой процесс; канал E006 на нашей игрушечной паре FPNet, сборка m3 + гейт): у каждой молекулы
    promotion_evidence по всем ключам списка в его порядке, SMILES = список, S = pc_fz, S / top_pop канала —
    доказательства первого ключа, raw_fz ≤ fz_top, всё конечно; слияние на этом PC обходится без откатов, а при
    одинаковом лидере (без ICE/GL) доказательства лидера — числа канала (rel лидера ≤ rel канала: fz_top — лучшее сырое
    f·z вне пула)."""
    pytest.importorskip("rdkit")
    nb = _build(M3 + PCG)[0]
    g, pm = _pc_e1_toy_channel(tmp_path, monkeypatch, nb)
    PC, rr = g["PC"], g.get("rr")
    assert sorted(PC) == ["m0", "m1", "m2"], (rr.stdout[-2000:], rr.stderr[-3000:]) if rr else None
    for m, v in PC.items():
        ev = v["promotion_evidence"]
        assert list(ev) == v["pc_keys"] and [ev[k]["smiles"] for k in v["pc_keys"]] == v["pc"], m
        assert [ev[k]["S"] for k in v["pc_keys"]] == v["pc_fz"] and ev[v["pc_keys"][0]]["S"] == v["S"]
        assert ev[v["pc_keys"][0]]["pop"] == v["top_pop"]
        for e in ev.values():
            assert np.isfinite([e["raw_fz"], e["S"], e["pop"]]).all() and e["raw_fz"] <= v["fz_top"], (m, e)
    capsys.readouterr()
    merge = _cell(_build(C12A + PCG)[0], pk.PCG_MERGE_MARK)             # та же ячейка слияния c-линии (порог 150)
    f1, g1 = _run_merge_cell(merge, PC, tmp_path / "merge", mids=sorted(PC))
    gate = g1["PC_CAND_GATE"]
    assert gate["eligible"] == len(PC) == gate["evidence"] and gate["fallback"] == {} and gate["leader_moved"] == 0
    assert gate["lists"] == gate["lists_evidence"] == len(PC)
    for _, r in pd.read_csv(tmp_path / "merge" / "pubchem_promotion_audit.csv").iterrows():
        assert r.candidate_S == r.original_S and r.candidate_pop == r.original_pop and r.candidate_rel <= r.channel_rel


@needs_pc465
def test_pc_cand_gate_sources_verbatim():
    """Строки патча — дословно sanpier V2 (яч. 34 / 43) и dmitriigluzdov V26 (яч. 46 / 55): прежние строки V17_PATCH и
    RUNNER (OLD) есть в V1 / V25 и в скачанном E006, новые — в V2 / V26 (у V26 запись доказательств — одной строкой);
    правило и функция поиска — строки V2 (кроме отката); удаление pc_lists.json и rr.check_returncode() — только у V2.
    Константы гейта у V2 и у нас те же; POP_LAM — разный (V2 0.15, E006 0.25: S считается из своего pop, как и в старом
    гейте). Откат на старый гейт — условие hailonglv. Только JSON и AST, без исполнения."""
    v1, v2 = _pc465("sp_v1.raw.json"), _pc465("sp_v2.raw.json")
    d25, d26 = _pc465("dm_v25.raw.json"), _pc465("dm_v26.raw.json")
    ch = {p: _src_cell(p, "V17_PATCH = ") for p in (v1, v2, d25, d26) if p}
    mg = {p: _src_cell(p, pk.PCG_MERGE_MARK) for p in (v1, v2, d25, d26) if p}
    e006 = _e006_cell(pk.PC_RUN_OLD) if SRC else None
    olds = [p for p in (v1, d25) if p]
    for name, pairs in (("V17_PATCH", pk.PCG_PROBE), ("RUNNER", pk.PCG_RUNNER)):
        for old, new in pairs:
            for p in olds:
                assert _lit(ch[p], name).count(old) == 1, (p.name, old[:60])
            if e006:
                assert _lit(e006, name).count(old) == 1, old[:60]
            added = [ln for ln in new.splitlines(keepends=True) if ln not in old.splitlines(keepends=True)
                     and "PC-CAND-GATE (kratosyan" not in ln]
            assert "".join(added) in _lit(ch[v2], name) and new.replace(
                "    # PC-CAND-GATE (kratosyan; sanpier V2): S, pop и сырое f·z каждого ключа списка — для гейта "
                "продвижения\n", "") in _lit(ch[v2], name), (name, new[:60])
    ev2 = [pk.PCG_PROBE[1][1].splitlines()[1], pk.PCG_PROBE[1][1].splitlines()[2]]
    one = " ".join(" ".join(ev2).split())
    assert any(" ".join(ln.split()) == one for ln in _lit(ch[d26], "V17_PATCH").splitlines())
    for ln in ("    promotion_evidence = {}\n", "    diag['promotion_evidence'] = promotion_evidence\n",
               pk.PCG_RUNNER[0][1]):
        assert ln in (_lit(ch[d26], "V17_PATCH") + _lit(ch[d26], "RUNNER")), ln[:60]
    unlink = "Path('/kaggle/working/pc_lists.json').unlink(missing_ok=True)"
    assert unlink in _lines(ch[v2]) and unlink in _lines(pk.PCG_UNLINK) and unlink not in _lines(ch[d26])
    assert "rr.check_returncode()" in _lines(ch[v2]) and "rr.check_returncode()" not in _lines(ch[d26])
    assert "rr.check_returncode()" in pk.PCG_RC and "rr.check_returncode()" not in _lines(pk.PCG_RC)   # не портирована
    gate = pk.PCG_GATE_NEW.replace("__REL__", "150.0")
    ours = _lines(gate) + _lines(pk.PCG_FN)
    from_v2 = ["old_S = p.get('S'); old_pop = float(p.get('top_pop') or 0.0)",
               "old_promote = bool((old_S is not None and float(old_S) > S_TAU and old_pop >= POP_TAU) or rel > 150.0)",
               "new_promote = bool((S > S_TAU and pop_top >= POP_TAU) or candidate_rel > 150.0)",
               "leader_smiles=p['pc'][0], original_S=old_S, original_pop=old_pop,",
               "channel_rel=rel, candidate_S=S, candidate_pop=pop_top, candidate_rel=candidate_rel,",
               "# Only promotion uses candidate-specific evidence; interleaving slots retain channel rel.",
               "key = p['pc_keys'][0]", "S, pop, raw = (float(evidence[x]) for x in ('S', 'pop', 'raw_fz'))",
               "# Preserve the baseline's no-pool-evidence convention.",
               "rel = raw - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9", "if new_promote:"]
    for ln in from_v2:
        assert ln in ours and ln in _lines(mg[v2]), ln
    for ln in from_v2[:3]:
        assert ln in _lines(mg[d26]), ln
    for p in olds:
        assert "candidate_promotion_evidence" not in mg[p] and "promotion_evidence" not in _lit(ch[p], "V17_PATCH")
    kw = next(n for n in ast.walk(ast.parse(mg[v2])) if isinstance(n, ast.Call) and ast.unparse(n.func) == "dict"
              and any(k.arg == "leader_key" for k in n.keywords))
    ours_kw = next(n for n in ast.walk(ast.parse(textwrap.dedent(gate).replace("if new_promote:", "pass")))
                   if isinstance(n, ast.Call) and ast.unparse(n.func) == "dict" and any(k.arg == "leader_key"
                                                                                       for k in n.keywords))
    assert {k.arg for k in kw.keywords} <= {k.arg for k in ours_kw.keywords}          # аудит V2 ⊂ наш аудит
    setup = {p: next(s for s in _src_cells(p) if "LIB_TAU, REL_TH = " in s) for p in (v2, d26)}
    for p in (v2, d26):
        assert "S_TAU, POP_TAU = 6.0, 5.0" in _lines(mg[p]) and "LIB_TAU, REL_TH = 0.9, 600.0" in _lines(setup[p])
        assert "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]" in _lines(setup[p])
        assert any(ln.startswith("POP_LAM, POP_UNION = 0.15, 200") for ln in _lines(setup[p]))
    if SRC:
        s0 = next(s for s in _src_cells(SRC) if "LIB_TAU, REL_TH = " in s)
        assert "LIB_TAU, REL_TH = 0.9, 600.0" in _lines(s0) and "S_TAU, POP_TAU = 6.0, 5.0" in _lines(
            _e006_cell(pk.PCG_MERGE_MARK))
        assert any(ln.startswith("POP_LAM, POP_UNION = 0.25, 200") for ln in _lines(s0))
    hl = _pc465("hl_v2.ipynb")
    if hl:
        h = _lines(_src_cell(hl, pk.PCG_MERGE_MARK))
        assert "if not ev or ev.get('smiles') != p['pc'][0]:" in h and "if _ev is None:" in h
        assert "if not all(np.isfinite(v) for v in (S, pop, raw)):" in h and \
            "if not all(np.isfinite(v) for v in (S, pop, raw)):" in _lines(pk.PCG_FN)


@needs_src
def test_own_gl_diff_vs_c16(tmp_path, monkeypatch):
    """--own-gl (c16h): от c16 отличаются только яч. 0 (тексты), яч. ICE/GLACIER (три строки подключения → OWN-GL с пинами
    снимка и нашим чекпойнтом, шапка N1A и пин фасада в N1) и одна строка run_manifest; casmi-glr — в датасетах,
    casmi26-glacier — нет, кернел экспорта чекпойнта — в kernel_sources; обёртки нет (check_own_gl)."""
    if N1_SRC is None:
        pytest.skip("нет скачанного ahmedberatozer v15 ($CASMI_N1_SRC)")
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path))
    nbs = {}
    for name, extra in (("a", []), ("b", ["--own-gl"])):
        pk.main(["--user", "kratosyan", "--src", str(SRC), "--src-meta", str(SRC.parent / "kernel-metadata.json"),
                 "--slug", "s", "--out", name] + E006_LINE["c16"][0] + extra)
        nbs[name] = (json.load(open(tmp_path / "kaggle" / name / "s.ipynb")),
                     json.load(open(tmp_path / "kaggle" / name / "kernel-metadata.json")))
    (a, ma), (b, mb) = nbs["a"], nbs["b"]
    src = lambda nb: ["".join(c["source"]) for c in nb["cells"]]  # noqa: E731
    sa, sb = src(a), src(b)
    assert len(sa) == len(sb)
    changed = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    rel = pk.glr_release()
    i_gl = next(i for i, s in enumerate(sa) if pk.OWN_GL_OLD in s)
    i_man = next(i for i, s in enumerate(sa) if pk.PC_OURS_MANIFEST_AT in s)
    assert changed == sorted({0, i_gl, i_man})
    assert sb[i_gl] == (sa[i_gl].replace(pk.OWN_GL_OLD, pk.fill(pk.OWN_GL_NEW, {
        "__MANIFEST__": rel["manifest_sha256"], "__CKPT__": pk.OWN_CKPT_GLOB}))
        .replace(*pk.OWN_GL_HDR).replace(pk.OWN_GL_N1_OLD, pk.OWN_GL_N1_NEW.format(facade=rel["facade_sha256"])))
    assert sb[i_man].count(pk.OWN_GL_MANIFEST_ADD) == 1 and sb[i_man].replace(pk.OWN_GL_MANIFEST_ADD, "") == sa[i_man]
    assert "ahmedberatozer/casmi26-glacier" in ma["dataset_sources"]
    assert mb["dataset_sources"] == [d for d in ma["dataset_sources"] if d != "ahmedberatozer/casmi26-glacier"] + [
        "kratosyan/casmi-glr"]
    assert mb["kernel_sources"] == ma["kernel_sources"] + ["kratosyan/casmi-glacier-ckpt"]
    rest = lambda m: {k: v for k, v in m.items() if k not in ("dataset_sources", "kernel_sources")}  # noqa: E731
    assert rest(mb) == rest(ma)
    pk.check_own_gl(b)
    with pytest.raises(ValueError, match="обёртка casmi26-glacier"):
        pk.check_own_gl(a)


def test_check_own_gl_ast():
    """check_own_gl: код, а не строки — встроенный исходник с import gl_fuse допустим, настоящий импорт — нет."""
    cell = lambda s: {"cell_type": "code", "source": [s]}  # noqa: E731
    ok = pk.fill(pk.OWN_GL_NEW, {"__MANIFEST__": "0" * 64, "__CKPT__": pk.OWN_CKPT_GLOB})
    good = {"cells": [cell("try:\n" + ok + "except Exception:\n    pass\n"),
                      cell("SRC = 'import gl_fuse\\nfind(\"casmi26-glacier/**/gl_runner.py\")'\n")]}
    pk.check_own_gl(good)
    for bad in ("import gl_fuse\n", "sys.path.append(GL_PKG)\n", "x = find('casmi26-glacier/**/gl_runner.py')\n",
                "from gl_fuse import run_gl\n", "gl_fuse = None\n", "y = find('casmi26-glacier/**/ckpt/glacier.pt')\n",
                "z = find('casmi-glacier-ckpt/**/ckpt/glacier.pt')\n"):
        with pytest.raises(ValueError):
            pk.check_own_gl({"cells": good["cells"] + [cell(bad)]})



# ---- --own-ice (WP11, docs/icr-design.md §4): свой раннер ICEBERG casmi-icr ----------------------------------------
C16H = E006_LINE["c16h"][0]
ICE_DS, ICE_DS_NEW = "ahmedberatozer/casmi26-iceberg", "kratosyan/casmi-icr"
ICE_KS_NEW = ["kratosyan/casmi-iceberg-ckpt", "kratosyan/casmi-sim-wheels"]
DESIGN_WHEELS = {                     # docs/icr-design.md §1.2: колёса site (в выходах — с суффиксом .ice)
    "rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl":
        "ed5565d4d6423def7c52eb20a6263afcd979383757086dec92f57e77d7c7f856",
    "pytorch_lightning-2.6.6-py3-none-any.whl": "71f95c7b22f25c4f91cc659e1734bcdc6c69c8b66543f2ed2d78dbe29ce2f167",
    "torchmetrics-1.9.0-py3-none-any.whl": "bfdcbff3dd1d96b3374bb2496eb39f23c4b28b8a845b6a18c313688e0d2d9ca1",
    "lightning_utilities-0.15.3-py3-none-any.whl": "6c55f1bee70084a1cbeaa41ada96e4b3a0fea5909e844dd335bd80f5a73c5f91",
    "einops-0.8.2-py3-none-any.whl": "54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193"}


@pytest.fixture(scope="module")
def c16hi():
    """Сборки c16h, c16i (колёса casmi-sim-wheels) и c16i вариант B (колёса casmi26-iceberg): {имя: (nb, meta)}."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    return {"h": _build(C16H), "i": _build(C16H + ["--own-ice"]),
            "b": _build(C16H + ["--own-ice", "--ice-wheels", "iceberg"]),
            "p": _build(C16H + ["--own-ice", "--pin-ahmed-sha"])}


def _srcs(nb):
    return ["".join(c["source"]) for c in nb["cells"]]


def _ice_cells(sa):
    """Номера ячеек c16h, которые правит --own-ice: настройка (c8:74), try ICE (c25:59-61), run_manifest (c27)."""
    return (next(i for i, s in enumerate(sa) if pk.OWN_ICE_C8_OLD in s), next(i for i, s in enumerate(sa)
            if pk.OWN_ICE_OLD in s), next(i for i, s in enumerate(sa) if pk.OWN_GL_MANIFEST_ADD in s))


def test_own_ice_diff_vs_c16h(c16hi):
    """--own-ice (c16i): от c16h отличаются только яч. 0 (заметка и атрибуция через _subst), яч. 8 (строка _simulator_pkg →
    колёса casmi-sim-wheels с пином снимка), яч. 25 (три строки подключения обёртки → OWN-ICE с пинами casmi-icr) и
    яч. 27 (строка run_manifest.ice_runner после строки OWN-GL); датасеты: −casmi26-iceberg, +casmi-icr; кернелы: +экспорт
    чекпойнтов ICEBERG, +колёса; check_own_ice проходит на c16i и падает на c16h."""
    (a, ma), (b, mb) = c16hi["h"], c16hi["i"]
    sa, sb = _srcs(a), _srcs(b)
    assert len(sa) == len(sb)
    i8, i25, i27 = _ice_cells(sa)
    assert (i8, i25, i27) == (8, 25, 27)
    assert [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y] == [0, 8, 25, 27]
    rel, wrel = pk.icr_release(), pk.simwheels_release()
    assert sb[8] == sa[8].replace(pk.OWN_ICE_C8_OLD, pk.fill(pk.OWN_ICE_C8_NEW["simwheels"], {
        "__WHEELS__": wrel["manifest_sha256"], "__WHEELS_GLOB__": pk.OWN_ICE_WHEELS_GLOB}))
    assert sb[25] == sa[25].replace(pk.OWN_ICE_OLD, pk.fill(pk.OWN_ICE_NEW, {
        "__MANIFEST__": rel["manifest_sha256"], "__ICR_GLOB__": pk.OWN_ICE_MANIFEST_GLOB,
        "__GEN__": pk.OWN_ICE_CKPT_GLOBS[0], "__INTEN__": pk.OWN_ICE_CKPT_GLOBS[1]}))
    assert f"ICR_MANIFEST_SHA256 = '{rel['manifest_sha256']}'" in sb[25]
    assert f"SIM_WHEELS_MANIFEST_SHA256 = '{wrel['manifest_sha256']}'" in sb[8]
    assert sb[27] == sa[27].replace(pk.OWN_GL_MANIFEST_ADD, pk.OWN_GL_MANIFEST_ADD + pk.OWN_ICE_MANIFEST_ADD)
    note = pk.OWN_GL_NOTE + "; "
    assert sb[0] == pk._subst(sa[0].replace(note, note + pk.OWN_ICE_NOTE["simwheels"] + "; "),
                              [pk.OWN_ICE_ATTR["simwheels"], pk.OWN_ICE_ATTR_CKPT])
    assert "being verified" not in sb[0] and "repackaged by ahmedberatozer" not in sb[0]
    assert ICE_DS in ma["dataset_sources"]
    assert mb["dataset_sources"] == [d for d in ma["dataset_sources"] if d != ICE_DS] + [ICE_DS_NEW]
    assert mb["kernel_sources"] == ma["kernel_sources"] + ICE_KS_NEW
    rest = lambda m: {k: v for k, v in m.items() if k not in ("dataset_sources", "kernel_sources")}  # noqa: E731
    assert rest(mb) == rest(ma)
    pk.check_own_ice(b, mb)
    pk.check_own_gl(b)
    with pytest.raises(ValueError, match="--own-ice"):
        pk.check_own_ice(a, ma)


def test_own_ice_variant_b(c16hi):
    """--ice-wheels iceberg (вариант B без PyPI): те же ячейки, колёса — каталог wheels/ casmi26-iceberg (ровно один глоб
    rdkit, пять sha из §1.2); casmi26-iceberg остаётся, кернела колёс нет; атрибуция говорит «attached only for them»."""
    (a, ma), (b, mb) = c16hi["h"], c16hi["b"]
    sa, sb = _srcs(a), _srcs(b)
    assert [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y] == [0, 8, 25, 27]
    assert sb[25] == _srcs(c16hi["i"][0])[25] and sb[27] == _srcs(c16hi["i"][0])[27]
    assert sb[8].count(pk.OWN_ICE_B_GLOB) == 1 and "casmi-sim-wheels" not in sb[8]
    g = {}
    exec(compile(sb[8][sb[8].index("SIM_WHEELS_PINS = {"):sb[8].index("SIM_WHEELS_DIR =")], "pins", "exec"), g)
    assert g["SIM_WHEELS_PINS"] == {f + ".ice": h for f, h in DESIGN_WHEELS.items()}
    assert "attached only for them" in sb[0] and pk.OWN_ICE_NOTE["iceberg"] in sb[0]
    assert mb["dataset_sources"] == ma["dataset_sources"] + [ICE_DS_NEW]
    assert mb["kernel_sources"] == ma["kernel_sources"] + ICE_KS_NEW[:1]
    pk.check_own_ice(b, mb, "iceberg")
    with pytest.raises(ValueError, match="casmi26-iceberg"):
        pk.check_own_ice(b, mb, "simwheels")


def test_own_ice_no_name_errors(c16hi):
    """Новые имена (SIM_WHEELS_DIR, SIM_WHEELS_MANIFEST_SHA256, ICR_INFO, ice_fuse) определены до использования."""
    for k in ("i", "b"):
        assert _name_errors(_code(c16hi[k][0])) == _name_errors(_code(c16hi["h"][0]))


def _own_ice_nb(wheels="simwheels", c25=None):
    """Минимальный ноутбук OWN-ICE: ячейка настройки (блок колёс), try ICE (блок OWN-ICE), строка со встроенным
    исходником обёртки (литерал — не код), и метаданные c16i."""
    cell = lambda s: {"cell_type": "code", "source": [s]}  # noqa: E731
    c8 = pk.fill(pk.OWN_ICE_C8_NEW["simwheels"], {"__WHEELS__": "0" * 64, "__WHEELS_GLOB__": pk.OWN_ICE_WHEELS_GLOB}) \
        if wheels == "simwheels" else pk.own_ice_c8("iceberg")
    new = c25 if c25 is not None else pk.fill(pk.OWN_ICE_NEW, {
        "__MANIFEST__": "0" * 64, "__ICR_GLOB__": pk.OWN_ICE_MANIFEST_GLOB, "__GEN__": pk.OWN_ICE_CKPT_GLOBS[0],
        "__INTEN__": pk.OWN_ICE_CKPT_GLOBS[1]})
    nb = {"cells": [{"cell_type": "markdown", "source": ["import fuse\n"]}, cell(c8),
                    cell("try:\n" + new + "except Exception:\n    pass\n"),
                    cell("SRC = 'import fuse as ice_fuse\\nfind(\"casmi26-iceberg/**/ice_runner.py\")\\n"
                         "import ice_runner'\n")]}
    ds = ["kratosyan/casmi-glr", ICE_DS_NEW] + ([ICE_DS] if wheels == "iceberg" else [])
    meta = {"id": "kratosyan/x", "dataset_sources": ds,
            "kernel_sources": ICE_KS_NEW if wheels == "simwheels" else ICE_KS_NEW[:1]}
    return nb, meta


def test_check_own_ice_ast():
    """check_own_ice: код, а не строки; обёртка не подключается, имена связываются по разу, глобы — по разу, ICE_PKG и
    симлинк wheels — до проверки манифеста casmi-icr (К1-L4 = К2-M6), метаданные c16i."""
    for w in pk.OWN_ICE_WHEELS:
        nb, meta = _own_ice_nb(w)
        pk.check_own_ice(nb, meta, w)
    nb, meta = _own_ice_nb()
    cell = lambda s: {"cell_type": "code", "source": [s]}  # noqa: E731
    for bad in ("import fuse\n", "import fuse as ice_fuse\n", "from fuse import run_ice\n", "import ice_runner\n",
                "from ice_runner import main\n", "sys.path.append(ICE_PKG)\n", "sys.path.insert(0, ICE_PKG)\n",
                "x = find('casmi26-iceberg/**/ice_runner.py')\n",
                "x = glob.glob('/kaggle/input/casmi26-iceberg/*.whl.ice')\n",
                "x = find('casmi26-iceberg/**/wheels/rdkit-2025.3.6-*.whl.ice')\n",
                "ice_fuse = None\n", "_simulator_pkg = '/x'\n", "ICE_PKG = '/x'\n",
                "y = find('casmi-iceberg-ckpt/**/ckpt/gen.pt')\n", "y = find('casmi-iceberg-ckpt/**/ckpt/inten.pt')\n",
                "z = find('casmi-sim-wheels/**/simwheels_manifest.json')\n",
                "z = find('casmi-icr/**/icr_manifest.json')\n"):
        with pytest.raises(ValueError, match="--own-ice"):
            pk.check_own_ice({"cells": nb["cells"] + [cell(bad)]}, meta)
    with pytest.raises(ValueError, match="--own-ice"):               # B: второй глоб casmi26-iceberg
        nb_b, meta_b = _own_ice_nb("iceberg")
        pk.check_own_ice({"cells": nb_b["cells"] + [cell(f"x = find({pk.OWN_ICE_B_GLOB!r})\n")]}, meta_b, "iceberg")
    new = pk.fill(pk.OWN_ICE_NEW, {"__MANIFEST__": "0" * 64, "__ICR_GLOB__": pk.OWN_ICE_MANIFEST_GLOB,
                                   "__GEN__": pk.OWN_ICE_CKPT_GLOBS[0], "__INTEN__": pk.OWN_ICE_CKPT_GLOBS[1]})
    pkg = "    ICE_PKG = '/tmp/icr_pkg'\n"
    link = ("    if not os.path.lexists(os.path.join(ICE_PKG, 'wheels')):\n"
            "        os.symlink(SIM_WHEELS_DIR, os.path.join(ICE_PKG, 'wheels'))\n")
    check = "    ICR_DIR = os.path.dirname(_icr_man)\n"
    assert new.index(pkg) < new.index(link) < new.index("_icr_man = find(") < new.index(check)
    for moved, what in ((pkg, "ICE_PKG не раньше"), (link, "wheels не раньше")):   # перенос после проверки манифеста
        late = new.replace(moved, "").replace(check, check + moved)
        with pytest.raises(ValueError, match=what):
            pk.check_own_ice(*_own_ice_nb(c25=late))
    late = new.replace(pkg, "").replace("    print('OWN-ICE", pkg + "    print('OWN-ICE")
    with pytest.raises(ValueError, match="ICE_PKG не раньше"):
        pk.check_own_ice(*_own_ice_nb(c25=late))
    for key, val, match in (("dataset_sources", ["kratosyan/casmi-glr", ICE_DS_NEW, ICE_DS], "casmi26-iceberg"),
                            ("dataset_sources", ["kratosyan/casmi-glr"], "casmi-icr нет"),
                            ("kernel_sources", ICE_KS_NEW[:1], "casmi-sim-wheels нет"),
                            ("kernel_sources", ICE_KS_NEW[1:], "casmi-iceberg-ckpt нет")):
        with pytest.raises(ValueError, match=match):
            pk.check_own_ice(nb, dict(meta, **{key: val}))
    nb_b, meta_b = _own_ice_nb("iceberg")
    with pytest.raises(ValueError, match="вариант B"):
        pk.check_own_ice(nb_b, dict(meta_b, dataset_sources=meta["dataset_sources"]), "iceberg")
    with pytest.raises(ValueError, match="вариант колёс"):
        pk.check_own_ice(nb, meta, "pypi")


def test_own_ice_flags(capsys):
    """--own-ice требует --own-gl, несовместим с --pseudo / --bench; --ice-wheels — только с --own-ice; по умолчанию
    simwheels."""
    for flags, match in ((["--own-ice"], "требует --own-gl"),
                         (["--own-gl", "--own-ice", "--pseudo", "p"], "--pseudo / --bench"),
                         (["--own-gl", "--own-ice"] + MIN0 + ["--bench", "casmi-bench", "--e2-nofp-ours"],
                          "--pseudo / --bench"),
                         (["--ice-wheels", "iceberg"], "только с --own-ice"),
                         (["--own-gl", "--ice-wheels", "simwheels"], "только с --own-ice"),
                         (["--own-gl", "--own-ice", "--ice-wheels", "pypi"], "invalid choice")):
        with pytest.raises(SystemExit):
            _pa(flags)
        assert match in capsys.readouterr().err, flags
    assert (_pa([]).own_ice, _pa([]).ice_wheels) == (False, None)
    assert _pa(["--own-gl", "--own-ice"]).ice_wheels == "simwheels"
    assert _pa(["--own-gl", "--own-ice", "--ice-wheels", "iceberg"]).ice_wheels == "iceberg"


def test_own_ice_releases(tmp_path, monkeypatch):
    """Пины сборщика: снимки scripts/icr_release.json и scripts/simwheels_release.json (поля sha256; колёса снимка = пять
    пинов §1.2), имя фасада = RUNNER icr/fuse.py; битый или отсутствующий снимок — ValueError."""
    import prepare_kaggle_icr as pki
    import prepare_kaggle_simwheels as psw
    from casmi.icr import fuse as icr_fuse
    assert pk.OWN_ICE_RUNNER == icr_fuse.RUNNER and pk.OWN_ICE_NEW.count(f"'{pk.OWN_ICE_RUNNER}'") == 2
    assert (pk.OWN_ICE_DS, pk.OWN_ICE_CKPT_KERNEL, pk.OWN_ICE_WHEELS_KERNEL) == (pki.SLUG, pki.ICECKPT_KERNEL, psw.SLUG)
    assert pk.OWN_ICE_MANIFEST_GLOB == f"{pki.SLUG}/**/{pki.MANIFEST}" and f"'{pki.FACADE}'" in pk.OWN_ICE_NEW
    assert pk.OWN_ICE_WHEELS_GLOB == f"{psw.SLUG}/**/{psw.MANIFEST}" and pk.OWN_ICE_DROP == [pki.ICEBERG_DS]
    assert pk.ice_wheel_pins() == {f + ".ice": h for f, h in DESIGN_WHEELS.items()}
    rel, wrel = pk.icr_release(), pk.simwheels_release()
    assert re.fullmatch(r"[0-9a-f]{64}", rel["manifest_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", rel["facade_sha256"])
    assert {r: h for r, h in wrel["files"].items() if r.startswith("wheels/")} == {
        f"wheels/{f}": h for f, h in pk.ice_wheel_pins().items()}
    monkeypatch.setattr(pk, "ICR_RELEASE", tmp_path / "none.json")
    with pytest.raises(ValueError, match="нет"):
        pk.icr_release()
    (tmp_path / "bad.json").write_text(json.dumps({"manifest_sha256": "x", "facade_sha256": "0" * 64}))
    monkeypatch.setattr(pk, "ICR_RELEASE", tmp_path / "bad.json")
    with pytest.raises(ValueError, match="manifest_sha256 не sha256"):
        pk.icr_release()
    bad = dict(wrel, files={**wrel["files"], "wheels/einops-0.8.2-py3-none-any.whl.ice": "0" * 64})
    (tmp_path / "w.json").write_text(json.dumps(bad))
    monkeypatch.setattr(pk, "SIMWHEELS_RELEASE", tmp_path / "w.json")
    with pytest.raises(ValueError, match="пинам"):
        pk.simwheels_release()
    monkeypatch.setattr(pk, "SIMWHEELS_RELEASE", tmp_path / "none.json")
    with pytest.raises(ValueError, match="нет"):
        pk.simwheels_release()


def test_own_ice_c8_block_runs(tmp_path):
    """Блок ячейки настройки на фальшивых входах: вариант A — манифест casmi-sim-wheels с пином и его файлы (порча файла
    или манифеста — AssertionError), вариант B — пять колёс casmi26-iceberg по пинам и ни одного лишнего колеса в wheels/
    (лишнее — AssertionError: site ставит все колёса каталога); _simulator_pkg — каталог с wheels/."""
    def world(root, wheels):
        files = {}
        for name in pk.ice_wheel_pins():
            p = root / "wheels" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(name.encode())
            files[f"wheels/{name}"] = {"sha256": _sha(p), "bytes": p.stat().st_size}
        if wheels == "simwheels":
            (root / "simwheels_manifest.json").write_text(json.dumps({"format": 1, "files": files}, indent=1,
                                                                     sort_keys=True))
        return {f"wheels/{n}": f["sha256"] for n, f in ((r[len("wheels/"):], f) for r, f in files.items())}

    def run(src, inp):
        g = {"os": os, "json": json, "glob": glob, "sha256": _sha,
             "find": lambda pat: sorted(glob.glob(f"{inp}/**/{pat}", recursive=True), key=len)[0]}
        exec(compile(src, "c8", "exec"), g)
        return g

    a = tmp_path / "a" / "notebooks" / "kratosyan" / "casmi-sim-wheels"
    world(a, "simwheels")
    man = _sha(a / "simwheels_manifest.json")
    src = pk.fill(pk.OWN_ICE_C8_NEW["simwheels"], {"__WHEELS__": man, "__WHEELS_GLOB__": pk.OWN_ICE_WHEELS_GLOB})
    g = run(src, tmp_path / "a")
    assert (g["_simulator_pkg"], g["SIM_WHEELS_DIR"], g["SIM_WHEELS_MANIFEST_SHA256"]) == (str(a), str(a / "wheels"), man)
    (a / "wheels" / next(iter(pk.ice_wheel_pins()))).write_bytes(b"x")
    with pytest.raises(AssertionError, match="файл casmi-sim-wheels"):
        run(src, tmp_path / "a")
    with pytest.raises(AssertionError, match="не той версии"):
        run(src.replace(man, "0" * 64), tmp_path / "a")
    b = tmp_path / "b" / "datasets" / "ahmedberatozer" / "casmi26-iceberg" / "pkg"
    world(b, "iceberg")
    src_b = pk.own_ice_c8("iceberg")
    pins = {n: _sha(b / "wheels" / n) for n in pk.ice_wheel_pins()}
    src_b = src_b.replace("SIM_WHEELS_PINS = {", f"SIM_WHEELS_PINS = {pins!r}\n_unused = {{")   # фальшивые колёса
    g = run(src_b, tmp_path / "b")
    assert (g["_simulator_pkg"], g["SIM_WHEELS_DIR"], g["SIM_WHEELS_MANIFEST_SHA256"]) == (str(b), str(b / "wheels"), None)
    with pytest.raises(AssertionError, match="колесо casmi26-iceberg"):
        run(pk.own_ice_c8("iceberg"), tmp_path / "b")                                    # настоящие пины ≠ фальшивым
    for extra in ("numpy-2.0.0-py3-none-any.whl", "tqdm-4.0.0-py3-none-any.whl.ice"):   # лишнее колесо новой версии
        (b / "wheels" / extra).write_bytes(b"x")
        with pytest.raises(AssertionError, match="не ровно запиненные колёса"):
            run(src_b, tmp_path / "b")
        (b / "wheels" / extra).unlink()
    gone = next(n for n in pins if not n.startswith("rdkit"))                         # колеса из пинов нет
    (b / "wheels" / gone).unlink()
    with pytest.raises((AssertionError, OSError)):
        run(src_b, tmp_path / "b")
    (b / "wheels" / "README.txt").write_bytes(b"x")                                    # не колесо — site его не ставит
    (b / "wheels" / gone).write_bytes(gone.encode())
    assert run(src_b, tmp_path / "b")["SIM_WHEELS_DIR"] == str(b / "wheels")


def test_own_ice_block_runs(tmp_path):
    """Блок try ICE на фальшивых входах: ICE_PKG и симлинк wheels появляются и при сбое проверки манифеста; при успехе —
    icr_runner.py (копия фасада), симлинки icr / ckpt, модуль icr_fuse в sys.modules = ice_fuse (наш icr/fuse.py)."""
    src_icr = config.PROJECT_ROOT / "src" / "casmi" / "icr"
    root = tmp_path / "in" / "datasets" / "kratosyan" / "casmi-icr" / "casmi_icr"
    (root / "icr").mkdir(parents=True)
    (root / "icr_facade.py").write_bytes((src_icr / "facade.py").read_bytes())
    (root / "icr" / "fuse.py").write_bytes((src_icr / "fuse.py").read_bytes())
    files = {r: {"sha256": _sha(root / r), "bytes": (root / r).stat().st_size} for r in ("icr_facade.py", "icr/fuse.py")}
    (root / "icr_manifest.json").write_text(json.dumps({"format": 1, "files": files}, indent=1, sort_keys=True))
    ck = tmp_path / "in" / "notebooks" / "kratosyan" / "casmi-iceberg-ckpt" / "ckpt"
    ck.mkdir(parents=True)
    for n in ("gen", "inten"):
        (ck / f"{n}.pt").write_bytes(n.encode())
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    pkg = tmp_path / "icr_pkg"
    man = _sha(root / "icr_manifest.json")
    src = pk.fill(pk.OWN_ICE_NEW, {"__MANIFEST__": man, "__ICR_GLOB__": pk.OWN_ICE_MANIFEST_GLOB,
                                   "__GEN__": pk.OWN_ICE_CKPT_GLOBS[0], "__INTEN__": pk.OWN_ICE_CKPT_GLOBS[1]})
    src = src.replace("'/tmp/icr_pkg'", repr(str(pkg)))

    def run(s):
        g = {"os": os, "json": json, "sys": sys, "sha256": _sha, "SIM_WHEELS_DIR": str(wheels),
             "SIM_WHEELS_MANIFEST_SHA256": "w" * 64,
             "find": lambda pat: sorted(glob.glob(f"{tmp_path / 'in'}/**/{pat}", recursive=True), key=len)[0]}
        exec(compile(textwrap.dedent(s), "c25", "exec"), g)
        return g

    saved = sys.modules.pop("icr_fuse", None)
    try:
        with pytest.raises(AssertionError, match="не той версии"):
            run(src.replace(man, "0" * 64))
        assert os.path.realpath(pkg / "wheels") == str(wheels) and not (pkg / "icr_runner.py").exists()
        g = run(src)
        assert (pkg / "icr_runner.py").read_bytes() == (src_icr / "facade.py").read_bytes()
        assert os.path.realpath(pkg / "icr") == str(root / "icr")
        assert {n: os.path.realpath(pkg / "ckpt" / f"{n}.pt") for n in ("gen", "inten")} == {
            n: str(ck / f"{n}.pt") for n in ("gen", "inten")}
        assert sys.modules["icr_fuse"] is g["ice_fuse"] and g["ice_fuse"].RUNNER == pk.OWN_ICE_RUNNER
        assert g["ice_fuse"].loads_audit(str(pkg)) == []
        assert g["ICR_INFO"] == dict(kind="own", manifest_sha256=man, facade_sha256=_sha(src_icr / "facade.py"),
                                     wheels_manifest_sha256="w" * 64)
        (root / "icr" / "fuse.py").write_text("x = 1\n")
        with pytest.raises(AssertionError, match="файл casmi-icr"):
            run(src)
    finally:
        sys.modules.pop("icr_fuse", None)
        if saved is not None:
            sys.modules["icr_fuse"] = saved


def test_own_ice_block_on_icr_dataset(tmp_path):
    """Блок try ICE с пином снимка (own_ice_new) на датасете casmi-icr, собранном из src (prepare_kaggle_icr.py dataset,
    раскладка Kaggle): манифест и все файлы сходятся с scripts/icr_release.json, фасад копируется в icr_runner.py
    (sha = facade_sha256 снимка), icr/fuse.py датасета грузится как icr_fuse."""
    import prepare_kaggle_icr as pki
    top = pki.build_dataset("kratosyan", out=tmp_path / "ds", targets=[])
    inp = tmp_path / "in" / "datasets" / "kratosyan" / "casmi-icr"
    inp.mkdir(parents=True)
    (top / pki.PACK).rename(inp / pki.PACK)
    ck = tmp_path / "in" / "notebooks" / "kratosyan" / "casmi-iceberg-ckpt" / "ckpt"
    ck.mkdir(parents=True)
    for n in ("gen", "inten"):
        (ck / f"{n}.pt").write_bytes(n.encode())
    pkg, rel = tmp_path / "icr_pkg", pk.icr_release()
    src = textwrap.dedent(pk.own_ice_new().replace("'/tmp/icr_pkg'", repr(str(pkg))))
    g = {"os": os, "json": json, "sys": sys, "sha256": _sha, "SIM_WHEELS_DIR": str(tmp_path / "wheels"),
         "SIM_WHEELS_MANIFEST_SHA256": None,
         "find": lambda pat: sorted(glob.glob(f"{tmp_path / 'in'}/**/{pat}", recursive=True), key=len)[0]}
    saved = sys.modules.pop("icr_fuse", None)
    try:
        exec(compile(src, "c25", "exec"), g)
        assert g["ICR_INFO"] == dict(kind="own", manifest_sha256=rel["manifest_sha256"],
                                     facade_sha256=rel["facade_sha256"], wheels_manifest_sha256=None)
        assert sys.modules["icr_fuse"] is g["ice_fuse"] and g["ice_fuse"].RUNNER == pk.OWN_ICE_RUNNER
        assert g["ice_fuse"].__file__ == str(inp / pki.PACK / "icr" / "fuse.py")
        assert (pkg / pk.OWN_ICE_RUNNER).read_bytes() == (inp / pki.PACK / pki.FACADE).read_bytes()
    finally:
        sys.modules.pop("icr_fuse", None)
        if saved is not None:
            sys.modules["icr_fuse"] = saved



# ---- --pin-ahmed-sha (WP11 T15, docs/icr-design.md §4.4; план c-линии §4): пины sha256 всех файлов ahmed ---------------
AHMED_SHA_JSON = config.PROJECT_ROOT / "scripts" / "ahmed_sha.json"


def _json_pins():
    """Пины прямо из scripts/ahmed_sha.json (без функций сборщика): {датасет: {файл: (байт, sha256)}}, sha источника."""
    rel = json.loads(AHMED_SHA_JSON.read_text())
    return ({s: {r: (v["bytes"], v["sha256"]) for r, v in d["files"].items()} for s, d in rel["datasets"].items()},
            rel["source_sha256"])


def _assigned(src, name):
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def _pin_block(src, nb_cell):
    """Ячейка c8 после вставки = ячейка без флага + блок AHMED-SHA сразу после def sha256 (перед POP_LAM)."""
    return nb_cell.replace(pk.AHMED_SHA_AT, pk.AHMED_SHA_AT.replace("POP_LAM", src + "POP_LAM", 1))


def test_pin_ahmed_sha_diff_vs_c16h(c16hi):
    """c16i (--own-ice --pin-ahmed-sha): от c16h по-прежнему только яч. {0, 8, 25, 27}; от c16i без флага — только яч. 0
    (заметка + атрибуция через _subst) и яч. 8 (блок AHMED-SHA сразу после def sha256, до первого find по входам);
    метаданные — как у c16i без флага (dataset_sources не меняются, все пять датасетов ahmed в них); пины ноутбука =
    scripts/ahmed_sha.json; check_pin_ahmed_sha проходит на c16i и падает без флага."""
    (h, mh), (i, mi), (p, mp) = c16hi["h"], c16hi["i"], c16hi["p"]
    sh, si, sp = _srcs(h), _srcs(i), _srcs(p)
    assert len(sh) == len(si) == len(sp)
    assert [k for k, (x, y) in enumerate(zip(sh, sp)) if x != y] == [0, 8, 25, 27]
    assert [k for k, (x, y) in enumerate(zip(si, sp)) if x != y] == [0, 8]
    assert sp[8] == _pin_block(pk.ahmed_sha_block(), si[8])
    note = pk.OWN_ICE_NOTE["simwheels"] + "; "
    assert sp[0] == pk._subst(si[0].replace(note, note + pk.AHMED_SHA_NOTE + "; "), [pk.AHMED_SHA_ATTR])
    assert mp == mi
    pins, src = _json_pins()
    assert _assigned(sp[8], "AHMED_SHA_PINS") == pins and _assigned(sp[8], "AHMED_SHA_PINS_SHA256") == src
    assert set(pins) <= set(mp["dataset_sources"]) and len(pins) == 5
    assert sum(len(f) for f in pins.values()) == json.loads(AHMED_SHA_JSON.read_text())["n_files"]
    c8 = sp[8]
    assert c8.index("def sha256(") < c8.index("# AHMED-SHA") < c8.index("_ahmed_sha_check(AHMED_SHA_PINS)\n") < min(
        c8.index(x) for x in ("find('pc_lsid.npy')", "find('casmi26-v4b-models", "find('pc_smiles.npy')",
                              "find('pool_meta.parquet')", "os.path.join(V4MOD, 'MANIFEST.json')"))
    for x in ("casmi26-training-code", "MIT, published 2026-10-19", "casmi-ahmed-sha", "COCONUT (CC0)"):
        assert x in sp[0], x
    for x in ("tensor equality", "being verified", "COCONUT (CC BY", "fully reproducible"):
        assert x not in sp[0], x
    pk.check_pin_ahmed_sha(p, mp)
    with pytest.raises(ValueError, match="--pin-ahmed-sha"):
        pk.check_pin_ahmed_sha(i, mi)


def test_pin_ahmed_sha_no_name_errors(c16hi):
    """Имена блока AHMED-SHA (os, glob, time, sha256 ячейки настройки) определены до использования."""
    assert _name_errors(_code(c16hi["p"][0])) == _name_errors(_code(c16hi["h"][0]))


def test_pin_ahmed_sha_flags(capsys):
    """--pin-ahmed-sha — только с --own-ice; по умолчанию выключен."""
    with pytest.raises(SystemExit):
        _pa(["--pin-ahmed-sha"])
    assert "только с --own-ice" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _pa(["--own-gl", "--pin-ahmed-sha"])
    assert "только с --own-ice" in capsys.readouterr().err
    assert _pa([]).pin_ahmed_sha is False and _pa(["--own-gl", "--own-ice", "--pin-ahmed-sha"]).pin_ahmed_sha is True


def _fake_ahmed(root, layout):
    """Фальшивые пять датасетов ahmed (с подпапкой у v4b) в раскладке layout: 'datasets' — <root>/datasets/<owner>/<slug>,
    'flat' — <root>/<slug>; только поиск: 'owner' — <root>/ds2/<owner>/<slug>, 'nested' — <root>/x/<slug>. Рядом — приор
    dmitriigluzdov в той же раскладке с вложенной копией casmi26-pubchem-tier/pc_*.npy (как на Kaggle; не пинуется).
    → снимок формы scripts/ahmed_sha.json."""
    from prepare_kaggle_ahmedsha import AHMED_SLUGS, PRIOR_SLUG
    place = lambda owner, name: {"datasets": root / "datasets" / owner / name, "flat": root / name,  # noqa: E731
                                 "owner": root / "ds2" / owner / name, "nested": root / "x" / name}[layout]
    prior = place(*PRIOR_SLUG.split("/")) / "casmi26-pubchem-tier"
    prior.mkdir(parents=True)
    (prior / "pc_smiles.npy").write_bytes(b"dmitrii copy")
    ds = {}
    for k, slug in enumerate(AHMED_SLUGS):
        owner, name = slug.split("/")
        d = place(owner, name)
        files = {"w.bin": bytes(range(k + 3)) * 1000, "code/casmi/engine.py": f"# {name}\n".encode()}
        if k == 4:
            files["MANIFEST.json"] = b"{}"
        out = {}
        for r, b in files.items():
            (d / r).parent.mkdir(parents=True, exist_ok=True)
            (d / r).write_bytes(b)
            out[r] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        ds[slug] = {"files": out, "n_files": len(out), "bytes": sum(v["bytes"] for v in out.values()), "seconds": 0.1}
    return {"kernel": "kratosyan/casmi-ahmed-sha", "kernel_version": 1, "source_sha256": "f" * 64, "datasets": ds}


def _run_pin_block(rel, inp):
    def sha256(path, n=1 << 10):                      # чанками, как sha256 ячейки настройки
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(n), b""):
                h.update(b)
        return h.hexdigest()
    src = pk.ahmed_sha_block(rel)
    assert src.count("AHMED_SHA_INPUT = '/kaggle/input'\n") == 1
    src = src.replace("AHMED_SHA_INPUT = '/kaggle/input'\n", f"AHMED_SHA_INPUT = {str(inp)!r}\n")
    g = {"os": os, "glob": glob, "time": time, "sha256": sha256}
    exec(compile(src, "c8", "exec"), g)
    return g


@pytest.mark.parametrize("layout", ["datasets", "flat", "owner", "nested"])
def test_pin_ahmed_sha_block_runs(tmp_path, capsys, layout):
    """Блок AHMED-SHA на фальшивых деревьях (обе раскладки монтирования Kaggle и поиск; вложенная копия pubchem-tier у
    приора dmitrii — не второй корень): OK-путь печатает
    «AHMED-SHA OK: N files, B bytes, T s (pins <12>)»; лишний файл, недостающий файл, неверный sha256 (тот же размер),
    неверный размер, датасет не смонтирован — RuntimeError со списком."""
    inp = tmp_path / "input"
    rel = _fake_ahmed(inp, layout)
    _run_pin_block(rel, inp)
    n = sum(d["n_files"] for d in rel["datasets"].values())
    b = sum(d["bytes"] for d in rel["datasets"].values())
    out = capsys.readouterr().out
    assert re.search(rf"^AHMED-SHA OK: {n} files, {b} bytes, \d+\.\d s \(pins {'f' * 12}\)$", out, re.M), out
    root = next(p for p in inp.rglob("casmi26-v4b-models") if p.is_dir())
    (root / "code" / "extra.py").write_text("x")                                           # лишний файл
    with pytest.raises(RuntimeError, match=r"code/extra\.py: not pinned"):
        _run_pin_block(rel, inp)
    (root / "code" / "extra.py").unlink()
    data = (root / "MANIFEST.json").read_bytes()
    (root / "MANIFEST.json").unlink()                                                     # недостающий файл
    with pytest.raises(RuntimeError, match=r"MANIFEST\.json: missing"):
        _run_pin_block(rel, inp)
    (root / "MANIFEST.json").write_bytes(b"[]")                                           # тот же размер, другой sha
    with pytest.raises(RuntimeError, match=r"MANIFEST\.json: sha256 differs"):
        _run_pin_block(rel, inp)
    (root / "MANIFEST.json").write_bytes(b"{} ")                                          # другой размер
    with pytest.raises(RuntimeError, match=r"MANIFEST\.json: 3 bytes, pinned 2"):
        _run_pin_block(rel, inp)
    (root / "MANIFEST.json").write_bytes(data)
    _run_pin_block(rel, inp)
    full1 = next(p for p in inp.rglob("casmi26-fpnet-full1") if p.is_dir())
    full1.rename(full1.with_name("unmounted"))                                          # не смонтирован
    with pytest.raises(RuntimeError, match="casmi26-fpnet-full1: 0 dataset roots"):
        _run_pin_block(rel, inp)
    full1.with_name("unmounted").rename(full1)
    if layout in ("owner", "nested"):                                                    # поиск: два равных корня
        (inp / "y" / "casmi26-fpnet-full1").mkdir(parents=True)
        if layout == "owner":
            (inp / "ds3" / "ahmedberatozer" / "casmi26-fpnet-full1").mkdir(parents=True)
        with pytest.raises(RuntimeError, match="casmi26-fpnet-full1: 2 dataset roots"):
            _run_pin_block(rel, inp)
    with pytest.raises(RuntimeError, match="AHMED-SHA"):                                 # настоящие пины ≠ фальшивым
        _run_pin_block(None, inp)


def _pin_nb(before="", after="x = find('casmi26-v4b-models/**/MANIFEST.json')\n", head=None, block=None):
    """Минимальный ноутбук: ячейка 0 с атрибуцией, ячейка настройки (def sha256, [before], блок, after)."""
    cell = lambda s: {"cell_type": "code", "source": [s]}  # noqa: E731
    from prepare_kaggle_ahmedsha import AHMED_SLUGS
    head = pk.AHMED_SHA_ATTR[1] if head is None else head
    block = pk.ahmed_sha_block() if block is None else block
    nb = {"cells": [{"cell_type": "markdown", "source": [head]},
                    cell("def sha256(path):\n    return ''\n" + before + block + after)]}
    return nb, {"dataset_sources": list(AHMED_SLUGS) + ["kratosyan/casmi-icr"]}


def test_check_pin_ahmed_sha_ast():
    """check_pin_ahmed_sha: пины = снимку, одна сверка на верхнем уровне после def sha256 и до первого поиска файлов ahmed,
    датасеты в метаданных, атрибуция в ячейке 0 без сведённых формулировок."""
    pk.check_pin_ahmed_sha(*_pin_nb())
    pk.check_pin_ahmed_sha(*_pin_nb(before="y = find('pc_lsid.npy')\n"))          # dmitriigluzdov — не ahmed
    pk.check_pin_ahmed_sha(*_pin_nb(before="y = glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)\n"))
    pk.check_pin_ahmed_sha(*_pin_nb(before="y = glob.glob(f'/kaggle/input/**/{p}', recursive=True)\n"))  # как def find
    blk = pk.ahmed_sha_block()
    sha0 = _json_pins()[0]["ahmedberatozer/casmi26-fpnet-full1"]["fpnet_full1.pt"][1]
    for kw, match in ((dict(before="y = find('pc_smiles.npy')\n"), "раньше сверки"),
                      (dict(before="y = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))\n"), "раньше сверки"),
                      (dict(before="y = find('stageA.npz')\n"), "раньше сверки"),          # вес под code/
                      (dict(before="y = np.load(find('prior_tables.pkl'))\n"), "раньше сверки"),
                      (dict(before="y = glob.glob('/kaggle/input/**/fpnet_full1*.pt', recursive=True)\n"),
                       "раньше сверки"),                                                    # маска glob
                      (dict(before="y = glob.glob(f'/kaggle/input/**/{d}/*.pkl')\n"), "раньше сверки"),
                      (dict(after="_ahmed_sha_check(AHMED_SHA_PINS)\n"), "вызывается 2 раз"),
                      (dict(block=blk.replace(sha0, "0" * 64)), "литерал AHMED_SHA_PINS"),
                      (dict(block=blk.replace("AHMED_SHA_PINS_SHA256 = '", "AHMED_SHA_PINS_SHA256 = '0")), "source_sha256"),
                      (dict(block=blk.replace("_ahmed_sha_check(AHMED_SHA_PINS)\n", "if True:\n    "
                                              "_ahmed_sha_check(AHMED_SHA_PINS)\n")), "верхнем уровне"),
                      (dict(block=blk.replace("_ahmed_sha_check(AHMED_SHA_PINS)\n", "")), "вызывается 0 раз"),
                      (dict(head=pk.AHMED_SHA_ATTR[1] + "tensor equality ... is being verified"), "being verified"),
                      (dict(head=pk.AHMED_SHA_ATTR[1] + "COCONUT (CC BY 4.0)"), "COCONUT"),
                      (dict(head="Attribution"), "нет атрибуции")):
        with pytest.raises(ValueError, match=match):
            pk.check_pin_ahmed_sha(*_pin_nb(**kw))
    nb, meta = _pin_nb()                                                              # блок до def sha256
    nb["cells"][1]["source"] = [blk + "def sha256(path):\n    return ''\n"]
    with pytest.raises(ValueError, match="после def sha256"):
        pk.check_pin_ahmed_sha(nb, meta)
    nb, meta = _pin_nb()
    with pytest.raises(ValueError, match="casmi26-fpnet-full1"):                     # датасет не подключён
        pk.check_pin_ahmed_sha(nb, dict(meta, dataset_sources=[d for d in meta["dataset_sources"]
                                                               if not d.endswith("casmi26-fpnet-full1")]))


def test_pin_ahmed_sha_release_matches_json():
    """Пины сборщика = scripts/ahmed_sha.json; снимок — кернел casmi-ahmed-sha, пять датасетов, ворота §4.4 (≤ 120 с)."""
    import prepare_kaggle_ahmedsha as pah
    pins, src = _json_pins()
    assert pk.ahmed_sha_pins() == pins and list(pins) == list(pah.AHMED_SLUGS)
    rel = pk.ahmed_sha_release()
    assert rel["source_sha256"] == src and rel["kernel"].endswith("/casmi-ahmed-sha")
    assert rel["seconds_total"] <= pah.GATE_S == 120.0
    assert pk.AHMED_SHA_RELEASE == pah.RELEASE


# ---- c18 = c16i + --gl-covered-only final (T14, docs/icr-design.md): новая ячейка covered-only на линии c16i --------
def test_c18_diff_vs_c16i():
    """c18 против c16i: вставлена ровно одна ячейка — текущий GL_COVERED_CELL — сразу перед оверлеем; в оверлее
    GLC_OVERLAY_OLD → GLC_OVERLAY_NEW; в ячейке _factorial_entry замены GLACIER / ICEBERG финала и печать счётчиков после
    FACTORIAL_CALL; яч. 0 — заметка шага 0; прочие ячейки и метаданные (датасеты, кернелы) — те же. Прежнего текста
    ячейки (sha256 GLC_CELL_OLD_SHA256) в сборке нет."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    (a, ma), (b, mb) = _build(E006_LINE["c16i"][0]), _build(E006_LINE["c18"][0])
    sa, sb = _srcs(a), _srcs(b)
    i_gl = sb.index(pk.GL_COVERED_CELL)
    assert len(sb) == len(sa) + 1 and sb.count(pk.GL_COVERED_CELL) == 1
    assert b["cells"][i_gl]["cell_type"] == "code" and b["cells"][i_gl]["outputs"] == []
    sb_rest = sb[:i_gl] + sb[i_gl + 1:]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb_rest)) if x != y]
    i_ov = next(i for i, s in enumerate(sa) if pk.GLC_OVERLAY_OLD in s)
    i_fac = next(i for i, s in enumerate(sa) if "def _factorial_entry(scope):" in s)
    assert diff == [0, i_ov, i_fac] and i_ov == i_gl
    assert sb_rest[i_ov] == sa[i_ov].replace(pk.GLC_OVERLAY_OLD, pk.GLC_OVERLAY_NEW)
    # _factorial_entry: те же правки covered-only, что c16 → c17 (с N1-JOINT замена GLACIER — N1J_GLC_NEW)
    c16, c17 = _srcs(_build(E006_LINE["c16"][0])[0]), _srcs(_build(E006_LINE["c17"][0])[0])
    j_fac = next(i for i, s in enumerate(c16) if "def _factorial_entry(scope):" in s)
    assert c16[j_fac] == sa[i_fac] and c17[j_fac + 1] == sb_rest[i_fac]
    fac = sb_rest[i_fac]
    assert fac.count(pk.GLC_ICE_NEW) == 1 and fac.count(pk.GLC_STATS_PRINT) == 1 and 'scope["ice_fuse"].rerank(' not in fac
    assert c17.count(pk.GL_COVERED_CELL) == 1
    assert "isomer-combiner step 0 (covered-only)" in sb[0] and "isomer-combiner step 0" not in sa[0]
    assert ma == mb
    old = [s for s in sb if hashlib.sha256(s.encode("utf-8")).hexdigest() == pk.GLC_CELL_OLD_SHA256]
    assert not old
    pk.check_own_ice(b, mb)
    pk.check_own_gl(b)


# ---- c19 = c18 + --e1-det (E1-DET): выбор аддукта объединённого спектра Engine 1 без хеш-сида процесса ядра ----------
def test_c19_diff_vs_c18():
    """c19 против c18: ячеек столько же; отличаются только ячейка 0 (заметка E1DET_NOTE сразу после заметки AHMED-SHA) и
    ячейка Engine 1 (блок e1det_block() сразу после строки E1DET_IMPORT); метаданные те же. Проверки сборки проходят;
    у c18 check_e1_det падает."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    (a, ma), (b, mb) = _build(E006_LINE["c18"][0]), _build(E006_LINE["c19"][0])
    sa, sb = _srcs(a), _srcs(b)
    assert len(sa) == len(sb) and [c["cell_type"] for c in a["cells"]] == [c["cell_type"] for c in b["cells"]]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    i_e1 = next(i for i, s in enumerate(sa) if pk.E1DET_IMPORT in s)
    assert diff == [0, i_e1] and "E = Engine(L, P, tfp, EngineCfg(generate=True), bank)" in sa[i_e1]
    assert sb[i_e1] == sa[i_e1].replace(pk.E1DET_IMPORT, pk.E1DET_IMPORT + pk.e1det_block(), 1)
    assert sb[0] == sa[0].replace(pk.AHMED_SHA_NOTE, pk.AHMED_SHA_NOTE + "; " + pk.E1DET_NOTE, 1)
    assert pk.E1DET_NOTE not in sa[0] and sb[0].count(pk.E1DET_NOTE) == 1
    assert ma == mb and b["cells"][i_e1]["outputs"] == []
    pk.check_e1_det(b)
    pk.check_pin_ahmed_sha(b, mb)
    pk.check_own_ice(b, mb)
    pk.check_own_gl(b)
    with pytest.raises(ValueError, match="--e1-det"):
        pk.check_e1_det(a)
    # блок после создания Engine — check_e1_det падает
    bad = copy.deepcopy(b)
    s = sb[i_e1].replace(pk.e1det_block(), "", 1)
    at = "E = Engine(L, P, tfp, EngineCfg(generate=True), bank)\n"
    bad["cells"][i_e1]["source"] = s.replace(at, at + pk.e1det_block(), 1).splitlines(keepends=True)
    with pytest.raises(ValueError, match="до пересборки"):
        pk.check_e1_det(bad)
    # сверки sha с пином нет — check_e1_det падает
    bad = copy.deepcopy(b)
    pin = next(ln for ln in pk.e1det_block().splitlines(keepends=True) if ln.startswith("assert _e1d_sha == "))
    bad["cells"][i_e1]["source"] = sb[i_e1].replace(pin, "", 1).splitlines(keepends=True)
    with pytest.raises(ValueError, match="pin: 0"):
        pk.check_e1_det(bad)
    # casmi.engine в обход блока до пересборки (в ячейке 20 или в начале ячейки E1) — check_e1_det падает; после — можно
    i_pre = i_e1 - 1
    for alt in ("from casmi import engine as _e\n", "from casmi import chem, engine\n",
                "import importlib\n_e = importlib.import_module('casmi.engine')\n", "_e = __import__('casmi.engine')\n",
                "import casmi\n_E = casmi.engine.Engine\n"):
        for i in (i_pre, i_e1):
            bad = copy.deepcopy(b)
            bad["cells"][i]["source"] = (alt + sb[i]).splitlines(keepends=True)
            with pytest.raises(ValueError, match="в обход блока"):
                pk.check_e1_det(bad)
    ok = copy.deepcopy(b)
    ok["cells"][i_e1]["source"] = (sb[i_e1] + "import casmi\n_E = casmi.engine.Engine\n").splitlines(keepends=True)
    pk.check_e1_det(ok)
    # строковый литерал (исходник подпроцесса), подключающий casmi.engine любым из путей, — check_e1_det падает
    for lit in ("from casmi import engine", "from casmi import fpnet, engine as e", "import casmi.engine as m",
                "importlib.import_module('casmi.engine')", "x = casmi.engine.Engine(L)"):
        bad = copy.deepcopy(b)
        bad["cells"][i_pre]["source"] = (f"_SRC = {lit!r}\n" + sb[i_pre]).splitlines(keepends=True)
        with pytest.raises(ValueError, match="строковые литералы"):
            pk.check_e1_det(bad)


def test_c20_diff_vs_c19():
    """c20 против c19 (c12-R шаг 0): ячеек столько же; отличаются только ячейка 0 (заметки: A4P -> A4R и «the output of
    our training notebook casmi-train-a4ptrain» в кредитах), ячейка OURS (MODEL = 'A4R' в OURS_SRC и блок
    OURS_KERNEL_LINK перед OURS_KERNEL_AT) и ячейка отчёта финала (строка «A4R gap vote»); датасеты те же, кернелы —
    casmi-train-a4ptrain первым плюс кернелы c19; проверки сборки (E1-DET, AHMED-SHA, own ICE / GL) проходят."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    c19, c20 = E006_LINE["c19"][0], E006_LINE["c20"][0]
    assert c20 == c19 + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain"]
    (a, ma), (b, mb) = _build(c19), _build(c20)
    sa, sb = _srcs(a), _srcs(b)
    assert len(sa) == len(sb) and [c["cell_type"] for c in a["cells"]] == [c["cell_type"] for c in b["cells"]]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    i_ours = next(i for i, s in enumerate(sa) if pk.OURS_KERNEL_AT in s)
    i_rep = next(i for i, s in enumerate(sa) if i not in (0, i_ours) and "A4P gap vote" in s)
    assert diff == sorted([0, i_ours, i_rep])
    # ячейка OURS: модель и подключение выхода кернела обучения (только папка models/ с A4R.json)
    link = pk.OURS_KERNEL_LINK.format(kernel="casmi-train-a4ptrain", model="A4R", model_json="A4R.json")
    m_old, m_new = "MODEL = \\'A4P\\'", "MODEL = \\'A4R\\'"
    assert sa[i_ours].count(m_old) == 1 and sb[i_ours].count(m_new) == 1 and sb[i_ours].count(link) == 1
    assert sb[i_ours] == sa[i_ours].replace(m_old, m_new).replace(pk.OURS_KERNEL_AT, link + pk.OURS_KERNEL_AT, 1)
    # заметки и кредиты: только имя модели и вход casmi-train-a4ptrain
    extra = ", and the output of our training notebook casmi-train-a4ptrain"
    assert "A4R" not in sa[0] and sb[0].count(extra) == 1
    assert sb[0].replace(extra, "").replace("A4R", "A4P") == sa[0]
    assert sb[i_rep] == sa[i_rep].replace("A4P gap vote", "A4R gap vote") and sa[i_rep].count("A4P gap vote") == 1
    # метаданные: датасеты те же; кернел обучения — первым (сборщик ставит --ours-kernel первым)
    assert mb["dataset_sources"] == ma["dataset_sources"]
    assert mb["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + ma["kernel_sources"]
    assert {k: v for k, v in mb.items() if k != "kernel_sources"} == {k: v for k, v in ma.items() if k != "kernel_sources"}
    assert b["cells"][i_ours]["outputs"] == []
    pk.check_e1_det(b)
    pk.check_pin_ahmed_sha(b, mb)
    pk.check_own_ice(b, mb)
    pk.check_own_gl(b)
    args = _args(c20)
    assert (args.ours_model, args.ours_kernel, args.e1_det, args.pin_ahmed_sha) == ("A4R", "casmi-train-a4ptrain", True,
                                                                                    True)


def _v4b_pins_file(tmp_path, user="kratosyan"):
    """Подложные пины k9 (release) в отдельном файле: sha256 трёх файлов out/v4b_own/."""
    pins = {"format": 1, "kernels": {f"{user}/{pk.V4B_OWN_KERNEL}": dict(
        version=1, run_id="rid-k9", status="PASS",
        files={f"out/v4b_own/{f}": hashlib.sha256(f.encode()).hexdigest() for f in pk.V4B_OWN_FILES})}}
    p = tmp_path / "c12r_pins.json"
    p.write_text(json.dumps(pins))
    return p


def _assign_literal(src: str, name: str):
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def test_c21_diff_vs_c19(tmp_path, monkeypatch):
    """c21 против c19 (c12-R шаг 5): ячеек столько же; отличаются только ячейка 0 (заметка V4B-OWN после E1-DET, атрибуция
    AHMED-SHA варианта --v4b-own с абзацем c12-R и строкой CC BY DreaMS), ячейка настройки (сторож перед AHMED-SHA,
    литерал AHMED_SHA_PINS без fe_D.pt / ranker_v4b.pkl, AHMED_SHA_UNREAD, строка «not pinned», MANIFEST бандла вместо
    MANIFEST V4B) и ячейка Engine 1 (V1FE на V4B_OWN_FE, R1 бандла, assert на нарушения сторожа). Датасеты те же;
    кернелы — c19 + casmi-c12r-v4b; проверки сборки проходят; ни одного строкового литерала с путём к fe_D.pt /
    ranker_v4b.pkl, кроме двух присваиваний сторожа."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    monkeypatch.setattr(pk, "C12R_PINS", _v4b_pins_file(tmp_path))
    c19, c21 = E006_LINE["c19"][0], E006_LINE["c21"][0]
    assert c21 == c19 + ["--v4b-own"]
    (a, ma), (b, mb) = _build(c19), _build(c21)
    sa, sb = _srcs(a), _srcs(b)
    assert len(sa) == len(sb) and [c["cell_type"] for c in a["cells"]] == [c["cell_type"] for c in b["cells"]]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    i_set = next(i for i, s in enumerate(sa) if pk.AHMED_SHA_MARK in s)
    i_e1 = next(i for i, s in enumerate(sa) if pk.V4B_OWN_V1FE[0] in s)
    assert diff == [0, i_set, i_e1] and (i_set, i_e1) == (8, 21)
    want = (sa[i_set].replace(pk.ahmed_sha_block(), pk.v4b_own_guard("kratosyan") + pk.ahmed_sha_block(v4b_own=True), 1)
            .replace(pk.V4B_OWN_MAN_OLD, pk.v4b_own_man_block("kratosyan"), 1))
    assert sb[i_set] == want and sb[i_set] != sa[i_set]
    assert sb[i_e1] == (sa[i_e1].replace(*pk.V4B_OWN_V1FE).replace(*pk.V4B_OWN_RK)
                        .replace(pk.V4B_OWN_READY_AT, pk.V4B_OWN_READY_AT + pk.V4B_OWN_READY))
    note = pk.V4B_OWN_NOTE.replace("__USER__", "kratosyan")
    assert sb[0] == sa[0].replace(pk.E1DET_NOTE, pk.E1DET_NOTE + "; " + note, 1).replace(*pk.v4b_own_attr("kratosyan"))
    assert '"Weights of pre-trained DreaMS models" (Bushuiev, Roman), Zenodo record 10997887' in sb[0]
    assert "fine-tuned (modified) by kratosyan, 2026" in sb[0] and "kratosyan/casmi-c12r-v4b" in sb[0]
    assert "CPU fp32 logits in the simulation and\n  the D' view on CPU" in sb[0]          # P-CPU of k6 / k7 (as NOTICE)
    # литерал пинов = c19 без двух файлов V4B; сторож — до вызова AHMED-SHA
    pa, pb = _assign_literal(sa[i_set], "AHMED_SHA_PINS"), _assign_literal(sb[i_set], "AHMED_SHA_PINS")
    assert pb == {k: {r: v for r, v in f.items() if not (k == pk.V4B_OWN_DS and r in pk.V4B_OWN_UNREAD)}
                  for k, f in pa.items()}
    assert set(pa[pk.V4B_OWN_DS]) - set(pb[pk.V4B_OWN_DS]) == set(pk.V4B_OWN_UNREAD)
    assert _assign_literal(sb[i_set], "AHMED_SHA_UNREAD") == {pk.V4B_OWN_DS: pk.V4B_OWN_UNREAD}
    assert sb[i_set].index("sys.addaudithook(_v4b_own_guard)") < sb[i_set].index("_ahmed_sha_check(AHMED_SHA_PINS)")
    pins = _assign_literal(sb[i_set], "V4B_OWN_PINS")
    assert pins == {f: hashlib.sha256(f.encode()).hexdigest() for f in pk.V4B_OWN_FILES}
    # метаданные
    assert mb["dataset_sources"] == ma["dataset_sources"]
    assert mb["kernel_sources"] == ma["kernel_sources"] + ["kratosyan/casmi-c12r-v4b"]
    assert {k: v for k, v in mb.items() if k != "kernel_sources"} == {k: v for k, v in ma.items() if k != "kernel_sources"}
    # AST: строки с fe_D.pt / ranker_v4b.pkl — только в V4B_OWN_FORBIDDEN и AHMED_SHA_UNREAD; MANIFEST V4B не читается
    hits = []
    for i, src in enumerate(sb):
        if b["cells"][i]["cell_type"] != "code":
            continue
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and any(x in n.value for x in pk.V4B_OWN_UNREAD):
                hits.append((i, n.lineno, n.value))
    assert sorted(h[2] for h in hits) == sorted(pk.V4B_OWN_UNREAD * 2) and {h[0] for h in hits} == {i_set}
    assert not [s for s in sb if "os.path.join(V4MOD, 'MANIFEST.json')" in s or "os.path.join(V4MOD, MAN[" in s]
    for chk in (lambda: pk.check_e1_det(b), lambda: pk.check_pin_ahmed_sha(b, mb), lambda: pk.check_own_ice(b, mb),
                lambda: pk.check_own_gl(b), lambda: pk.check_v4b_own(b, mb, "kratosyan")):
        chk()
    assert all(b["cells"][i]["outputs"] == [] for i in (i_set, i_e1))
    args = _args(c21)
    assert args.v4b_own and args.pin_ahmed_sha and args.e1_det


@pytest.mark.parametrize("name", ["c19", "c20", "c21"])
def test_provenance_only_cell0(name):
    """--provenance: ячейки 1… (текст, выходы, метаданные) и kernel-metadata побайтно те же; ячейка 0 = прежняя с PROV_FIXES
    плюс раздел входов. Устаревших фраз нет, а в сборке без флага они есть (иначе PROV_FIXES не нужны)."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    flags = E006_LINE[name][0]
    (a, ma), (b, mb) = _build(flags), _build(flags + ["--provenance"])
    assert a["cells"][1:] == b["cells"][1:] and ma == mb
    assert {k: v for k, v in a.items() if k != "cells"} == {k: v for k, v in b.items() if k != "cells"}
    assert {k: v for k, v in a["cells"][0].items() if k != "source"} == {k: v for k, v in b["cells"][0].items() if k != "source"}
    h0, h1 = "".join(a["cells"][0]["source"]), "".join(b["cells"][0]["source"])
    assert h1 == pk._subst(h0, pk.prov_fixes(name == "c21")) + pk.provenance_md(mb, pk.provenance_inputs(), name == "c21")
    for x in ("not yet confirmed", "mounted without versions", "declare no licence", "their credit cells are kept",
              "We have not re-run" if name != "c21" else "patched only for paths"):
        assert x in h0 and x not in h1


def test_a0_diff_vs_c20():
    """a0 = c20 + --provenance: отличается только ячейка 0, метаданные — только именем кернела."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    c20, a0 = E006_LINE["c20"][0], E006_LINE["a0"][0]
    assert a0 == c20 + ["--provenance"]
    (a, ma), (b, mb) = pk.build(_args(c20, slug="casmi26-e006-c20")), pk.build(_args(a0, slug="casmi26-e006-a0"))
    assert a["cells"][1:] == b["cells"][1:]
    names = {"id": "kratosyan/casmi26-e006-a0", "title": "casmi26-e006-a0", "code_file": "casmi26-e006-a0.ipynb"}
    assert mb == dict(ma, **names)
    sec = "".join(b["cells"][0]["source"]).split(pk.PROV_HEAD)[1]
    assert "fe_D (8ae5bee2..." in sec and "casmi-c12r-v4b" not in sec and sec.count("\n- `") == 20


def test_b0_diff_vs_c21(tmp_path, monkeypatch):
    """b0 против c21 (как test_c20_diff_vs_c19): ячеек столько же; отличаются ячейка 0, OURS и отчёт финала. Ячейки OURS и
    отчёта — те же, что у a0; настройка и Engine 1 — те же, что у c21; прочие кодовые ячейки равны у всех трёх. Датасеты те
    же, кернелы — casmi-train-a4ptrain первым плюс кернелы c21; проверки сборки проходят."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    monkeypatch.setattr(pk, "C12R_PINS", _v4b_pins_file(tmp_path))
    c21, b0, a0 = E006_LINE["c21"][0], E006_LINE["b0"][0], E006_LINE["a0"][0]
    assert b0 == c21 + ["--ours-model", "A4R", "--ours-kernel", "casmi-train-a4ptrain", "--provenance"]
    (a, ma), (b, mb), (c, _) = _build(c21), _build(b0), _build(a0)
    sa, sb, sc = _srcs(a), _srcs(b), _srcs(c)
    assert len(sa) == len(sb) == len(sc) and [x["cell_type"] for x in a["cells"]] == [x["cell_type"] for x in b["cells"]]
    i_ours = next(i for i, s in enumerate(sa) if pk.OURS_KERNEL_AT in s)
    i_rep = next(i for i, s in enumerate(sa) if i not in (0, i_ours) and "A4P gap vote" in s)
    assert [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y] == [0, i_ours, i_rep] and (i_ours, i_rep) == (16, 24)
    assert [i for i, (x, y) in enumerate(zip(sc, sb)) if x != y] == [0, 8, 21]              # настройка и Engine 1 — как у c21
    link = pk.OURS_KERNEL_LINK.format(kernel="casmi-train-a4ptrain", model="A4R", model_json="A4R.json")
    m_old, m_new = "MODEL = \\'A4P\\'", "MODEL = \\'A4R\\'"
    assert sb[i_ours] == sa[i_ours].replace(m_old, m_new).replace(pk.OURS_KERNEL_AT, link + pk.OURS_KERNEL_AT, 1)
    assert sb[i_rep] == sa[i_rep].replace("A4P gap vote", "A4R gap vote") and sa[i_rep].count("A4P gap vote") == 1
    assert mb["dataset_sources"] == ma["dataset_sources"]
    assert mb["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"] + ma["kernel_sources"]
    assert {k: v for k, v in mb.items() if k != "kernel_sources"} == {k: v for k, v in ma.items() if k != "kernel_sources"}
    assert all(b["cells"][i]["outputs"] == [] for i in (i_ours, i_rep))
    sec = sb[0].split(pk.PROV_HEAD)[1]
    assert "fe_D (8ae5bee2" not in sec and "his fe_D.pt, ranker_v4b.pkl and family resources are not used" in sec
    assert "`kratosyan/casmi-c12r-v4b` (kernel" in sec and sec.count("\n- `") == 21
    for chk in (lambda: pk.check_e1_det(b), lambda: pk.check_pin_ahmed_sha(b, mb, pk.prov_fixes(True)),
                lambda: pk.check_own_ice(b, mb), lambda: pk.check_own_gl(b),
                lambda: pk.check_v4b_own(b, mb, "kratosyan", pk.prov_fixes(True)),
                lambda: pk.check_provenance(b, mb, pk.provenance_inputs())):
        chk()


def test_provenance_missing_input(tmp_path, monkeypatch):
    """Вход метаданных без записи в JSON: сборка падает и называет его."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    prov = pk.provenance_inputs()
    del prov["inputs"]["kratosyan/casmi-e2banks"]
    p = tmp_path / "prov.json"
    p.write_text(json.dumps(prov))
    monkeypatch.setattr(pk, "PROVENANCE_JSON", p)
    with pytest.raises(ValueError, match="kratosyan/casmi-e2banks"):
        _build(E006_LINE["a0"][0])


def test_provenance_json_schema():
    """scripts/inputs_provenance.json: поля записей, даты, нет незаполненного; sha-префиксы — из наших пинов; даты файлов
    соревнования есть в тексте (ворота kg_provenance сверяют files, ячейка 0 показывает text)."""
    prov = pk.provenance_inputs()
    assert prov["format"] == 1 and re.fullmatch(r"\d{4}-\d\d-\d\d", prov["snapshot_utc"])
    minute = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d")
    ahmed = (config.PROJECT_ROOT / "scripts" / "ahmed_sha.json").read_text()
    for ref, e in prov["inputs"].items():
        assert set(e) <= {"kind", "version", "date_utc", "text", "text_v4b_own", "files"}, ref
        for t in filter(None, (e["text"], e.get("text_v4b_own"))):
            assert t == t.strip() and not t.endswith(".") and "\n" not in t, ref
            assert not [x for x in pk.PROV_FORBIDDEN if x in t] and not re.search(r"\bpublic\b|__", t, re.I), ref
            if ref.startswith("ahmedberatozer/"):
                assert all(h in ahmed for h in re.findall(r"\b([0-9a-f]{8})\.\.\.", t)), ref
        if e["kind"] == "competition":
            assert e["version"] is None and e["date_utc"] is None and e["files"]
            assert all(minute.fullmatch(d) and f"{f} ({d} UTC)" in e["text"] for f, d in e["files"].items()
                       if f.endswith(".parquet"))
        else:
            assert e["kind"] in ("dataset", "kernel") and type(e["version"]) is int and e["version"] >= 1, ref
            assert minute.fullmatch(e["date_utc"]), ref
    assert [r for r, e in prov["inputs"].items() if "text_v4b_own" in e] == [pk.V4B_OWN_DS]
    assert prov["inputs"]["dmitriigluzdov/casmi26-pubchem-popularity-prior"]["version"] == 13
    k9 = pk.v4b_own_pins("kratosyan")[0]
    assert all(k9[f][:8] in prov["inputs"]["kratosyan/casmi-c12r-v4b"]["text"] for f in pk.V4B_OWN_FILES)


def _prov_nb(prov, meta, extra=""):
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": [extra + pk.provenance_md(meta, prov)]}]}


def test_check_provenance_refuses():
    """check_provenance: оставшаяся фраза, чужая или лишняя строка раздела, слово public про наш код, код без оговорки."""
    meta = {"id": "kratosyan/x", "competition_sources": ["c"], "dataset_sources": ["kratosyan/d", "o/e"], "kernel_sources": []}
    ok = {"snapshot_utc": "2026-11-04", "inputs": {
        "c": dict(kind="competition", version=None, date_utc=None, text="data"),
        "kratosyan/d": dict(kind="dataset", version=1, date_utc="2026-10-01 00:00", text=f"{pk.PROV_OUR_CODE}: scripts/x.py"),
        "o/e": dict(kind="dataset", version=2, date_utc="2026-10-02 00:00", text="their weights")}}
    pk.check_provenance(_prov_nb(ok, meta), meta, ok)
    assert "`o/e` (dataset, version 2, 2026-10-02 00:00 UTC): their weights.\n" in _prov_nb(ok, meta)["cells"][0]["source"][0]
    with pytest.raises(ValueError, match="not yet confirmed"):
        pk.check_provenance(_prov_nb(ok, meta, "x (not yet confirmed)\n"), meta, ok)
    with pytest.raises(ValueError, match="наш код назван public"):
        pk.check_provenance(_prov_nb(ok, meta, "our public code\n"), meta, ok)
    pk.check_provenance(_prov_nb(ok, meta, "the public notebooks of others\n"), meta, ok)
    for ref, text, err in (("o/e", "a public table", "слово public"), ("kratosyan/d", "made by scripts/x.py", "код назван не как")):
        bad = copy.deepcopy(ok)
        bad["inputs"][ref]["text"] = text
        with pytest.raises(ValueError, match=err):
            pk.check_provenance(_prov_nb(bad, meta), meta, bad)
    nb = _prov_nb(ok, meta)
    nb["cells"][0]["source"][0] += "- `extra` (dataset): x.\n"
    with pytest.raises(ValueError, match="строк раздела"):
        pk.check_provenance(nb, meta, ok)
    nb = _prov_nb(ok, meta)
    with pytest.raises(ValueError, match="строк входа new"):
        pk.check_provenance(nb, dict(meta, kernel_sources=["new"]), dict(ok, inputs=dict(ok["inputs"], new=ok["inputs"]["o/e"])))


@needs_src
def test_provenance_flag_refusals(capsys):
    """--provenance: только с флагами, чьи тексты правит PROV_FIXES; с диагностикой --e1-mix нельзя (текст v4b-models неверен)."""
    with pytest.raises(SystemExit):
        _args(C12A + ["--provenance"])
    assert "только c-линия" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _args(E006_LINE["c19"][0] + ["--e1-mix", "res=O", "--provenance"])
    assert "--provenance с --e1-mix" in capsys.readouterr().err


def _e1mix_pins_file(tmp_path, user="kratosyan", files=None):
    """Подложные пины k9 и k8a-r (release) в отдельном файле; files — {путь вывода: sha256} вместо подложных."""
    k9 = {f"out/v4b_own/{f}": hashlib.sha256(f.encode()).hexdigest() for f in pk.V4B_OWN_FILES}
    r0 = {pk.E1MIX_R0_FILE: hashlib.sha256(b"R0").hexdigest()}
    for k, v in (files or {}).items():
        (k9 if k.startswith("out/v4b_own/") else r0)[k] = v
    pins = {"format": 1, "kernels": {
        f"{user}/{pk.V4B_OWN_KERNEL}": dict(version=1, run_id="rid-k9", status="PASS", files=k9),
        f"{user}/{pk.E1MIX_R0_KERNEL}": dict(version=1, run_id="rid-k8a-r", status="PASS", files=r0)}}
    p = tmp_path / "c12r_pins.json"
    p.write_text(json.dumps(pins))
    return p


@pytest.mark.parametrize("name", sorted(E1MIX_LINE))
def test_e1_mix_diff_vs_c19(name, tmp_path, monkeypatch):
    """c21r0 / c21o / c21od против c19: ячеек столько же; отличаются только ячейка 0 (заметка E1-MIX после E1-DET; для d=Dp —
    строка CC BY DreaMS), ячейка настройки (блок E1-MIX сразу после сверки MANIFEST V4B; пины AHMED-SHA — все, как в c19) и
    ячейка Engine 1 (V1FE на E1MIX_FE, ранкер из E1MIX_RANKER, строка E1-MIX после «engine ready»). Датасеты те же; кернелы —
    c19 + выходы c12-R варианта; проверки сборки проходят."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    monkeypatch.setattr(pk, "C12R_PINS", _e1mix_pins_file(tmp_path))
    c19, cx = E006_LINE["c19"][0], E006_LINE[name][0]
    spec = pk.parse_e1_mix(E1MIX_LINE[name])
    assert cx == c19 + ["--e1-mix", E1MIX_LINE[name]]
    (a, ma), (b, mb) = _build(c19), _build(cx)
    sa, sb = _srcs(a), _srcs(b)
    assert len(sa) == len(sb) and [c["cell_type"] for c in a["cells"]] == [c["cell_type"] for c in b["cells"]]
    diff = [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    i_set = next(i for i, s in enumerate(sa) if pk.AHMED_SHA_MARK in s)
    i_e1 = next(i for i, s in enumerate(sa) if pk.E1MIX_V1FE[0] in s)
    assert diff == [0, i_set, i_e1] and (i_set, i_e1) == (8, 21)
    blk = pk.e1_mix_block(spec, "kratosyan")
    assert sb[i_set] == sa[i_set].replace(pk.C7_MAN_OLD, pk.C7_MAN_OLD + blk, 1) and sa[i_set].count(pk.C7_MAN_OLD) == 1
    assert sb[i_e1] == (sa[i_e1].replace(*pk.E1MIX_V1FE).replace(*pk.E1MIX_RK)
                        .replace(pk.V4B_OWN_READY_AT, pk.V4B_OWN_READY_AT + pk.E1MIX_READY))
    note = pk.e1_mix_note(spec, "kratosyan")
    assert sb[0] == sa[0].replace(pk.E1DET_NOTE, pk.E1DET_NOTE + "; " + note, 1)
    assert ('"Weights of pre-trained DreaMS models" (Bushuiev, Roman), Zenodo record 10997887' in sb[0]) == (spec["d"] == "Dp")
    # пины ahmed — все (как c19); литералы варианта; пины c12-R — из файла пинов, без None
    assert _assign_literal(sb[i_set], "AHMED_SHA_PINS") == _assign_literal(sa[i_set], "AHMED_SHA_PINS")
    assert _assign_literal(sb[i_set], "E1MIX") == spec
    pins = _assign_literal(sb[i_set], "E1MIX_PINS")
    assert pins == pk.e1_mix_pins(spec, "kratosyan")[0] and None not in pins.values()
    want = {"ranker=R0": {"ranker_R0.pkl"}, "res=O": {"MANIFEST.json"}, "res=O,d=Dp": {"MANIFEST.json", "fe_Dp.pt"}}
    assert set(pins) == want[E1MIX_LINE[name]]
    # метаданные
    ks = pk.e1_mix_kernels(spec, "kratosyan")
    assert ks == (["kratosyan/casmi-c12r-rank-a-r"] if name == "c21r0" else ["kratosyan/casmi-c12r-v4b"])
    assert mb["dataset_sources"] == ma["dataset_sources"]
    assert mb["kernel_sources"] == ma["kernel_sources"] + ks
    assert {k: v for k, v in mb.items() if k != "kernel_sources"} == {k: v for k, v in ma.items() if k != "kernel_sources"}
    for chk in (lambda: pk.check_e1_det(b), lambda: pk.check_pin_ahmed_sha(b, mb), lambda: pk.check_own_ice(b, mb),
                lambda: pk.check_own_gl(b), lambda: pk.check_e1_mix(b, mb, spec, "kratosyan")):
        chk()
    assert all(b["cells"][i]["outputs"] == [] for i in (i_set, i_e1))
    args = _args(cx)
    assert args.e1_mix == spec and args.pin_ahmed_sha and args.e1_det and not args.v4b_own


def _e1mix_fake_inputs(tmp_path):
    """Подложный /kaggle/input: V4B (код с fe_v4/res, fe_A / fe_B / fe_D, ranker_v4b), бандл k9 (MANIFEST, fe_Dp, R1,
    res), выход k8a-r (R0). → (корень, MAN V4B, V4MOD, V4CODE, {файл: sha256})."""
    import glob as _glob
    root = tmp_path / "input"
    v4mod = root / "datasets" / "ahmedberatozer" / "casmi26-v4b-models"
    code = v4mod / "code"
    for rel, txt in (("casmi/engine.py", "E"), ("fe_v4/fams/derivation.py", "F"), ("fe_v4/res/fragnet/stageA.npz", "A-res"),
                     ("fe_v4/res/derivation/prior_tables.pkl", "A-prior")):
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(txt)
    for f in ("fe_A.pt", "fe_B.pt", "fe_D.pt", "ranker_v4b.pkl"):
        (v4mod / f).write_text(f)
    fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
    man = dict(families=fams, fe_models=[dict(file=f) for f in ("fe_A.pt", "fe_B.pt", "fe_D.pt")],
               ranker=dict(file="ranker_v4b.pkl"))
    bundle = root / "notebooks" / "kratosyan" / pk.V4B_OWN_KERNEL / "out" / "v4b_own"
    files = {}
    for rel, txt in (("fe_Dp.pt", "Dp"), ("ranker_R1.pkl", "R1"), ("res/fragnet/stageA.npz", "O-res"),
                     ("res/derivation/prior_tables.pkl", "O-prior")):
        (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
        (bundle / rel).write_text(txt)
        files[rel] = hashlib.sha256(txt.encode()).hexdigest()
    (bundle / "MANIFEST.json").write_text(json.dumps(dict(families=fams, files=files)))
    r0 = root / "notebooks" / "kratosyan" / pk.E1MIX_R0_KERNEL / "out" / "ranker_R0.pkl"
    r0.parent.mkdir(parents=True)
    r0.write_text("R0")
    sha = {"out/v4b_own/MANIFEST.json": hashlib.sha256((bundle / "MANIFEST.json").read_bytes()).hexdigest(),
           "out/v4b_own/fe_Dp.pt": files["fe_Dp.pt"], "out/v4b_own/ranker_R1.pkl": files["ranker_R1.pkl"],
           pk.E1MIX_R0_FILE: hashlib.sha256(b"R0").hexdigest()}

    def find(pattern):
        hits = sorted(_glob.glob(f"{root}/**/{pattern}", recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(pattern)
        return hits[0]

    def sha256(path):
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    ns = dict(os=os, json=json, MAN=man, V4MOD=str(v4mod), V4CODE=str(code), find=find, sha256=sha256)
    return root, ns, sha, bundle


@pytest.mark.parametrize("s", ["ranker=R0", "res=O", "res=O,d=Dp", "res=O,d=Dp,ranker=R1", "d=Dp"])
def test_e1_mix_block_runtime(s, tmp_path, monkeypatch):
    """Блок E1-MIX на подложном /kaggle/input: fe и ранкер варианта, sha256 по пинам, дерево кода с ресурсами бандла
    (res=O: остальной код — ссылки на V4B, fe_v4/res — бандл); res=A — V4CODE не меняется."""
    root, ns, sha, bundle = _e1mix_fake_inputs(tmp_path)
    monkeypatch.setattr(pk, "C12R_PINS", _e1mix_pins_file(tmp_path, files=sha))
    spec = pk.parse_e1_mix(s)
    code_dir = tmp_path / "e1mix_code"
    blk = pk.e1_mix_block(spec, "kratosyan").replace("'/tmp/e1mix_code'", repr(str(code_dir)))
    v4code0 = ns["V4CODE"]
    exec(compile(blk, "<e1mix>", "exec"), ns)
    fe = [os.path.basename(p) for p in ns["E1MIX_FE"]]
    assert fe == ["fe_A.pt", "fe_B.pt", "fe_Dp.pt" if spec["d"] == "Dp" else "fe_D.pt"]
    assert ns["E1MIX_FE"][:2] == [os.path.join(ns["V4MOD"], f) for f in ("fe_A.pt", "fe_B.pt")]
    rk = {"v4b": os.path.join(ns["V4MOD"], "ranker_v4b.pkl"), "R1": str(bundle / "ranker_R1.pkl"),
          "R0": str(root / "notebooks" / "kratosyan" / pk.E1MIX_R0_KERNEL / "out" / "ranker_R0.pkl")}[spec["ranker"]]
    assert ns["E1MIX_RANKER"] == rk
    if spec["res"] == "O":
        assert ns["V4CODE"] == str(code_dir)
        assert (code_dir / "fe_v4" / "res" / "fragnet" / "stageA.npz").read_text() == "O-res"
        assert (code_dir / "fe_v4" / "res" / "derivation" / "prior_tables.pkl").read_text() == "O-prior"
        assert (code_dir / "casmi" / "engine.py").read_text() == "E" and (code_dir / "fe_v4" / "fams" / "derivation.py").is_symlink()
        assert ns["E1MIX_RES"] == str(bundle / "res")
    else:
        assert ns["V4CODE"] == v4code0 and not code_dir.exists()
        assert ns["E1MIX_RES"] == os.path.join(v4code0, "fe_v4", "res")


def test_e1_mix_block_runtime_rejects(tmp_path, monkeypatch):
    """Блок E1-MIX останавливается: без пинов (DRAFT), на чужом файле бандла, на подменённом R0, на fe_models V4B не в
    порядке [A, B, D]."""
    root, ns0, sha, bundle = _e1mix_fake_inputs(tmp_path)
    code_dir = tmp_path / "e1mix_code"

    def run(s, ns=None):
        blk = pk.e1_mix_block(pk.parse_e1_mix(s), "kratosyan").replace("'/tmp/e1mix_code'", repr(str(code_dir)))
        exec(compile(blk, "<e1mix>", "exec"), dict(ns or ns0))
    monkeypatch.setattr(pk, "C12R_PINS", tmp_path / "absent.json")
    with pytest.raises(AssertionError, match="draft build"):
        run("ranker=R0")
    monkeypatch.setattr(pk, "C12R_PINS", _e1mix_pins_file(tmp_path, files=sha))
    run("res=O,d=Dp")
    (bundle / "res" / "fragnet" / "stageA.npz").write_text("tampered")
    with pytest.raises(AssertionError, match="bundle files differ"):
        run("res=O")
    r0 = root / "notebooks" / "kratosyan" / pk.E1MIX_R0_KERNEL / "out" / "ranker_R0.pkl"
    r0.write_text("R0x")
    with pytest.raises(AssertionError, match="ranker sha256"):
        run("ranker=R0")
    r0.write_text("R0")
    run("ranker=R0")
    swapped = dict(ns0, MAN=dict(ns0["MAN"], fe_models=list(reversed(ns0["MAN"]["fe_models"]))))
    with pytest.raises(AssertionError, match="fe_models of V4B"):
        run("ranker=R0", swapped)


def test_e1_mix_parse_and_args():
    """parse_e1_mix: значения из E1MIX_KEYS, ключ — один раз, хотя бы одна замена; --e1-mix несовместим с --v4b-own и
    требует --pin-ahmed-sha."""
    assert pk.parse_e1_mix("res=O, d=Dp") == {"res": "O", "d": "Dp", "ranker": "v4b"}
    for bad in ("res=X", "res=O,res=O", "", "res=A", "ranker=v4b,d=D", "foo=1"):
        with pytest.raises(ValueError):
            pk.parse_e1_mix(bad)
    if SRC is None:
        return
    c19 = E006_LINE["c19"][0]
    for flags in (c19 + ["--e1-mix", "res=O", "--v4b-own"], c19 + ["--e1-mix", "res=Q"],
                  [f for f in c19 if f not in ("--pin-ahmed-sha", "--e1-det")] + ["--e1-mix", "res=O"]):
        with pytest.raises(SystemExit):
            _args(flags)


def test_e1_mix_checks_reject(tmp_path, monkeypatch):
    """check_e1_mix падает: блок до AHMED-SHA, осталась строка V1FE V4B, E1MIX не тот, кернела нет в kernel_sources, нет
    заметки в ячейке 0."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    monkeypatch.setattr(pk, "C12R_PINS", _e1mix_pins_file(tmp_path))
    spec = pk.parse_e1_mix("res=O,d=Dp")
    b, mb = _build(E006_LINE["c21od"][0])
    sb = _srcs(b)
    i_set = next(i for i, s in enumerate(sb) if pk.AHMED_SHA_MARK in s)
    i_e1 = next(i for i, s in enumerate(sb) if pk.E1MIX_V1FE[1] in s)
    blk = pk.e1_mix_block(spec, "kratosyan")

    def with_cell(nb, i, text):
        nb = copy.deepcopy(nb)
        nb["cells"][i]["source"] = text.splitlines(keepends=True)
        return nb
    pk.check_e1_mix(b, mb, spec, "kratosyan")
    moved = sb[i_set].replace(blk, "", 1)
    moved = blk + moved
    with pytest.raises(ValueError, match="E1-MIX"):
        pk.check_e1_mix(with_cell(b, i_set, moved), mb, spec, "kratosyan")
    back = sb[i_e1].replace(pk.E1MIX_V1FE[1], pk.E1MIX_V1FE[0] + pk.E1MIX_V1FE[1], 1)
    with pytest.raises(ValueError, match="V1FE на fe_models V4B"):
        pk.check_e1_mix(with_cell(b, i_e1, back), mb, spec, "kratosyan")
    with pytest.raises(ValueError, match="нет \\(или не один\\) блок"):
        pk.check_e1_mix(b, mb, dict(spec, ranker="R1"), "kratosyan")
    with pytest.raises(ValueError, match="kernel_sources"):
        pk.check_e1_mix(b, dict(mb, kernel_sources=mb["kernel_sources"][:-1]), spec, "kratosyan")
    head = copy.deepcopy(b)
    head["cells"][0]["source"] = [s.replace("E1-MIX diagnostic build", "E1-MIX build") for s in head["cells"][0]["source"]]
    with pytest.raises(ValueError, match="заметки E1-MIX"):
        pk.check_e1_mix(head, mb, spec, "kratosyan")


def test_v4b_own_checks_reject(tmp_path, monkeypatch):
    """check_pin_ahmed_sha принимает пины без fe_D.pt / ranker_v4b.pkl только со сторожем; check_v4b_own падает на путь к
    fe_D.pt, на сторож после AHMED-SHA, на оставшуюся сверку MANIFEST V4B, на кернел вне kernel_sources."""
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    monkeypatch.setattr(pk, "C12R_PINS", _v4b_pins_file(tmp_path))
    (a, ma), (b, mb) = _build(E006_LINE["c19"][0]), _build(E006_LINE["c21"][0])
    sb = _srcs(b)
    i_set = next(i for i, s in enumerate(sb) if pk.AHMED_SHA_MARK in s)

    def with_cell(nb, i, text):
        nb = copy.deepcopy(nb)
        nb["cells"][i]["source"] = text.splitlines(keepends=True)
        return nb
    # c19 с пинами без двух файлов, но без сторожа
    sa = _srcs(a)
    no_guard = with_cell(a, i_set, sa[i_set].replace(pk.ahmed_sha_block(), pk.ahmed_sha_block(v4b_own=True), 1))
    with pytest.raises(ValueError, match="без сторожа"):
        pk.check_pin_ahmed_sha(no_guard, ma)
    # c21 с полными пинами — литерал не тот
    full = with_cell(b, i_set, sb[i_set].replace(pk.ahmed_sha_block(v4b_own=True),
                                                 pk.ahmed_sha_block().replace(*pk.V4B_OWN_NOTPINNED), 1))
    with pytest.raises(ValueError):
        pk.check_pin_ahmed_sha(full, mb)
    # путь к fe_D.pt в коде
    for extra in ("_x = os.path.join(V4MOD, 'fe_D.pt')\n", "_y = glob.glob('/kaggle/input/**/ranker_v4b.pkl')\n"):
        bad = with_cell(b, 21, extra + sb[21])
        with pytest.raises(ValueError, match="вне сторожа"):
            pk.check_v4b_own(bad, mb, "kratosyan")
    # сторож после AHMED-SHA
    g = pk.v4b_own_guard("kratosyan")
    moved = sb[i_set].replace(g, "", 1).replace("_ahmed_sha_check(AHMED_SHA_PINS)\n",
                                                 "_ahmed_sha_check(AHMED_SHA_PINS)\n" + g, 1)
    with pytest.raises(ValueError, match="сторож не до AHMED-SHA"):
        pk.check_v4b_own(with_cell(b, i_set, moved), mb, "kratosyan")
    # сверка MANIFEST V4B осталась
    back = sb[i_set].replace(pk.v4b_own_man_block("kratosyan"), pk.V4B_OWN_MAN_OLD + pk.v4b_own_man_block("kratosyan"))
    with pytest.raises(ValueError, match="MANIFEST V4B|сверка MANIFEST"):
        pk.check_v4b_own(with_cell(b, i_set, back), mb, "kratosyan")
    with pytest.raises(ValueError, match="kernel_sources"):
        pk.check_v4b_own(b, dict(mb, kernel_sources=mb["kernel_sources"][:-1]), "kratosyan")


def test_v4b_own_draft_pins(tmp_path, monkeypatch):
    """Без пина k9 в scripts/c12r_pins.json сборка — DRAFT: V4B_OWN_PINS из None, ноутбук остановится на первом assert
    блока; с пином — sha256 трёх файлов out/v4b_own и источник (версия, run_id) в комментарии."""
    monkeypatch.setattr(pk, "C12R_PINS", tmp_path / "none.json")
    pins, e = pk.v4b_own_pins("kratosyan")
    assert e is None and pins == {f: None for f in pk.V4B_OWN_FILES}
    blk = pk.v4b_own_man_block("kratosyan")
    assert "DRAFT: no pin of kratosyan/casmi-c12r-v4b" in blk
    ns = {}
    with pytest.raises(AssertionError, match="draft build"):
        exec(compile(blk.split("_v4o_man = find(")[0], "<blk>", "exec"), ns)
    monkeypatch.setattr(pk, "C12R_PINS", _v4b_pins_file(tmp_path))
    pins, e = pk.v4b_own_pins("kratosyan")
    assert e["run_id"] == "rid-k9" and all(len(v) == 64 for v in pins.values())
    blk = pk.v4b_own_man_block("kratosyan")
    assert "kratosyan/casmi-c12r-v4b v1, run_id rid-k9" in blk and repr(pins) in blk
    compile(blk, "<blk>", "exec")


def _guard_ns():
    """Блок сторожа с подложным sys.addaudithook: хук не ставится в процесс pytest, а возвращается для вызова."""
    import types
    got = []
    fake_sys = types.SimpleNamespace(addaudithook=got.append)
    ns = {"os": os, "sys": fake_sys}
    exec(compile(pk.v4b_own_guard("kratosyan"), "<guard>", "exec"), ns)
    assert len(got) == 1 and got[0] is ns["_v4b_own_guard"]
    return ns, got[0]


def test_v4b_own_guard_fake_open(tmp_path, capsys):
    """Сторож на подложных событиях open: путь к fe_D.pt / ranker_v4b.pkl (прямо, через ссылку с другим именем, bytes,
    PathLike) — PermissionError и запись в V4B_OWN_VIOLATIONS; fe_A.pt, fe_Dp.pt, ranker_R1.pkl, дескриптор и прочие
    события — пропускаются; при взведении печатается «V4B-OWN GUARD armed»."""
    ns, hook = _guard_ns()
    assert "V4B-OWN GUARD armed" in capsys.readouterr().out
    ds = tmp_path / "casmi26-v4b-models"
    ds.mkdir()
    for n in ("fe_D.pt", "ranker_v4b.pkl", "fe_A.pt", "fe_Dp.pt", "ranker_R1.pkl"):
        (ds / n).write_bytes(b"x")
    (tmp_path / "alias.bin").symlink_to(ds / "fe_D.pt")
    for p in (str(ds / "fe_D.pt"), ds / "ranker_v4b.pkl", str(tmp_path / "alias.bin").encode(),
              str(ds / ".." / ds.name / "fe_D.pt")):
        with pytest.raises(PermissionError, match="V4B-OWN GUARD"):
            hook("open", (p, "rb", 0))
    assert len(ns["V4B_OWN_VIOLATIONS"]) == 4 and all(v.endswith(pk.V4B_OWN_UNREAD) for v in ns["V4B_OWN_VIOLATIONS"])
    for p in (ds / "fe_A.pt", str(ds / "fe_Dp.pt"), str(ds / "ranker_R1.pkl"), 3):
        hook("open", (p, "rb", 0))
    hook("os.listdir", (str(ds),))
    hook("open", ())
    assert len(ns["V4B_OWN_VIOLATIONS"]) == 4


V4B_OWN_LOADERS = ("open", "io.open", "os.open", "read_bytes", "numpy.load", "torch.load", "pickle.load", "joblib.load")


def test_v4b_own_guard_real_audit_hook(tmp_path):
    """Сторож в отдельном процессе (аудит-хук не снимается): open / io.open / os.open / Path.read_bytes, numpy.load,
    torch.load(weights_only=True), pickle.load и joblib.load на fe_D.pt и ranker_v4b.pkl падают с PermissionError
    сторожа, соседний файл открывается (его разбор падает по-своему: это не чекпойнт); os.walk и os.path.getsize
    (AHMED-SHA) их не открывают. Импорты numpy / torch / joblib после взведения сторожа не задеты."""
    ds = tmp_path / "casmi26-v4b-models"
    ds.mkdir()
    for n in ("fe_D.pt", "ranker_v4b.pkl", "fe_A.pt"):
        (ds / n).write_bytes(b"x" * 8)
    run = ("import io, os, sys, pathlib\n" + pk.v4b_own_guard("kratosyan") + r"""
import pickle
import joblib, numpy, torch
d = sys.argv[1]
res = {}
for name, fn in (('open', lambda p: open(p, 'rb').read()), ('io.open', lambda p: io.open(p, 'rb').read()),
                 ('os.open', lambda p: os.close(os.open(p, os.O_RDONLY))),
                 ('read_bytes', lambda p: pathlib.Path(p).read_bytes()),
                 ('numpy.load', lambda p: numpy.load(p, allow_pickle=False)),
                 ('torch.load', lambda p: torch.load(p, weights_only=True)),
                 ('pickle.load', lambda p: pickle.load(open(p, 'rb'))), ('joblib.load', lambda p: joblib.load(p))):
    for f in ('fe_D.pt', 'ranker_v4b.pkl', 'fe_A.pt'):
        try:
            fn(os.path.join(d, f)); res[f'{name}:{f}'] = 'ok'
        except PermissionError as e:
            res[f'{name}:{f}'] = 'blocked' if 'V4B-OWN GUARD' in str(e) else 'perm'
        except Exception:
            res[f'{name}:{f}'] = 'opened'
walked = sorted(f for _, _, fs in os.walk(d) for f in fs)
sizes = {f: os.path.getsize(os.path.join(d, f)) for f in walked}
print('RESULT', res, walked, sizes, len(V4B_OWN_VIOLATIONS))
""")
    r = subprocess.run([sys.executable, "-c", run, str(ds)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "V4B-OWN GUARD armed" in r.stdout
    out = next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))
    res = ast.literal_eval(out[7:out.index("} [") + 1])
    for name in V4B_OWN_LOADERS:
        assert res[f"{name}:fe_D.pt"] == res[f"{name}:ranker_v4b.pkl"] == "blocked", (name, res)
        assert res[f"{name}:fe_A.pt"] in ("ok", "opened"), (name, res)
    assert {res[f"{n}:fe_A.pt"] for n in ("open", "io.open", "os.open", "read_bytes")} == {"ok"}
    assert "['fe_A.pt', 'fe_D.pt', 'ranker_v4b.pkl']" in out
    assert out.rstrip().endswith(f" {2 * len(V4B_OWN_LOADERS)}")              # every blocked open is recorded


def _guarded_pin_block(rel, inp, v4b_own: bool) -> subprocess.CompletedProcess:
    """Сторож V4B-OWN + блок AHMED-SHA (как в ячейке настройки c21) в отдельном процессе на фальшивом дереве входов."""
    src = pk.ahmed_sha_block(rel, v4b_own=v4b_own)
    assert src.count("AHMED_SHA_INPUT = '/kaggle/input'\n") == 1
    src = src.replace("AHMED_SHA_INPUT = '/kaggle/input'\n", f"AHMED_SHA_INPUT = {str(inp)!r}\n")
    run = ("import glob, hashlib, os, sys, time\n"
           "def sha256(path, n=1 << 10):\n    h = hashlib.sha256()\n    with open(path, 'rb') as f:\n"
           "        for b in iter(lambda: f.read(n), b''):\n            h.update(b)\n    return h.hexdigest()\n"
           + pk.v4b_own_guard("kratosyan") + src + "print('VIOL', V4B_OWN_VIOLATIONS, flush=True)\n")
    return subprocess.run([sys.executable, "-c", run], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("layout", ["datasets", "flat", "owner", "nested"])
def test_v4b_own_pin_block_with_guard(tmp_path, layout):
    """--v4b-own на дереве, где в casmi26-v4b-models ЕСТЬ fe_D.pt и ranker_v4b.pkl (как на Kaggle): сторож взведён, блок
    AHMED-SHA с пинами без двух файлов печатает «AHMED-SHA OK» (все остальные файлы сверены), их не хеширует, не считает
    «not pinned», нарушений нет. Контроль: полный блок (без --v4b-own) под тем же сторожем полез бы их хешировать —
    PermissionError сторожа."""
    inp = tmp_path / "input"
    rel = _fake_ahmed(inp, layout)
    root = next(p for p in inp.rglob("casmi26-v4b-models") if p.is_dir())
    for n in pk.V4B_OWN_UNREAD:
        b = f"ahmed {n}".encode() * 10
        (root / n).write_bytes(b)
        rel["datasets"][pk.V4B_OWN_DS]["files"][n] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    n = sum(len(d["files"]) for d in rel["datasets"].values()) - len(pk.V4B_OWN_UNREAD)
    nb = sum(v["bytes"] for s, d in rel["datasets"].items() for r, v in d["files"].items()
             if not (s == pk.V4B_OWN_DS and r in pk.V4B_OWN_UNREAD))
    r = _guarded_pin_block(rel, inp, v4b_own=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "V4B-OWN GUARD armed" in r.stdout and "VIOL []" in r.stdout
    assert re.search(rf"^AHMED-SHA OK: {n} files, {nb} bytes, ", r.stdout, re.M), r.stdout
    assert "not pinned" not in r.stdout + r.stderr
    r = _guarded_pin_block(rel, inp, v4b_own=False)
    assert r.returncode != 0 and "V4B-OWN GUARD" in r.stderr and "PermissionError" in r.stderr


def test_v4b_own_attr_patch_list_matches_bundle_notice():
    """Перечень правок кода ahmed в атрибуции c21 (ячейка 0) = перечню в NOTICE бандла k9 и в NOTICE кернелов c12-R:
    пути, fp16 на T4, логиты fp32 на CPU (P-CPU: симуляция k6 и вид D' k7), детерминированный выбор аддукта."""
    import prepare_kaggle_c12r as C
    flat = lambda t: " ".join(t.split())                     # noqa: E731
    attr, bundle, notice = flat(pk.V4B_OWN_ATTR_TEXT), flat(C.BUNDLE_NOTICE), flat(C.NOTICE)
    for w in ("paths", "fp16", "T4", "CPU fp32 logits in the simulation and the D' view on CPU",
              "deterministic adduct tie-break"):
        assert w in attr and w in bundle and w in notice, w


def test_v4b_own_args():
    """--v4b-own — только с --pin-ahmed-sha и Engine 1 ahmed (без --no-e1 / --e1-own / --clean), не с --pseudo / --bench."""
    base = ["--user", "kratosyan", "--src", "x.ipynb", "--src-meta", "x.json", "--slug", "s", "--out", "o", "--v4b-own"]
    with pytest.raises(SystemExit):
        pk.parse_args(base)
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    c21 = E006_LINE["c21"][0]
    assert _args(c21).v4b_own
    for extra in (["--pseudo", "kratosyan/casmi-pseudo"], ["--bench", "k"]):
        with pytest.raises(SystemExit):
            _args(c21 + extra)
    with pytest.raises(SystemExit):
        _args([f for f in c21 if f != "--pin-ahmed-sha"])


def test_e1_det_args():
    """--e1-det — только с Engine 1 ahmed (с --no-e1 / --e1-own / --bench — ошибка разбора) и только с --pin-ahmed-sha
    (блок сверяет sha256 пересобираемого engine.py с пином): без него — ошибка разбора."""
    base = ["--user", "kratosyan", "--src", "x.ipynb", "--src-meta", "x.json", "--slug", "s", "--out", "o", "--e1-det"]
    for extra in ([], ["--no-e1", "--clean", "--e2-nofp", "--ours-gap-beta", "1.0"], ["--e1-own"], ["--bench", "k"]):
        with pytest.raises(SystemExit):
            pk.parse_args(base + extra)
    assert not pk.parse_args(base[:-1]).e1_det
    if SRC is None or N1_SRC is None:
        pytest.skip("нет скачанного E006 или ahmedberatozer v15")
    c19 = E006_LINE["c19"][0]
    assert _args(c19).e1_det and _args(c19).pin_ahmed_sha
    with pytest.raises(SystemExit):
        _args([f for f in c19 if f != "--pin-ahmed-sha"])


E1DET_STUB = """\"\"\"Заглушка casmi.engine для теста E1-DET: та же строка выбора аддукта, что в engine.py ahmed.\"\"\"
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from . import chem


@dataclass
class EngineCfg:
    generate: bool = False
    tags: List[str] = field(default_factory=list)


FEATURES: List[str] = ['lib_max', 'fz']


class Engine:
    def __init__(self, cfg: EngineCfg):
        self.cfg = cfg

    def merged_adducts(self, spectra):
        out = []
        for md in (1, -1):
            grp = [s for s in spectra if s['mode'] == md]
            if not grp:
                continue
            adducts = [s['adduct'] for s in grp]
            ad = max(set(adducts), key=adducts.count)
            out.append(chem.adduct_index(ad))
        return out
"""
E1DET_CASES = [[("[M-H]-", -1), ("[M+CH2O2-H]-", -1), ("[M+CH2O2-H]-", -1), ("[M-H]-", -1)],   # m_068354
               [("[M+NH4]+", 1), ("[M+H]+", 1)],                                              # m_517c87
               [("[M+H]+", 1), ("[M+Na]+", 1)],                                               # m_62dd85
               [("[M+CH2O2-H]-", -1), ("[M-H]-", -1), ("[M+Cl]-", -1)],
               [("[M+Na]+", 1), ("[M+K]+", 1), ("[M+H]+", 1), ("[M+K]+", 1), ("[M+Na]+", 1), ("[M+H]+", 1)],
               [("[M+H]+", 1), ("[M+Na]+", 1), ("[M+Na]+", 1), ("[M-H]-", -1), ("[M+Cl]-", -1)]]
E1DET_RUN = """import json, sys
sys.path.insert(0, sys.argv[1])
CASES = [[dict(adduct=a, mode=m) for a, m in c] for c in json.loads(sys.argv[2])]
import casmi.engine as _m0
BEFORE = [_m0.Engine(_m0.EngineCfg()).merged_adducts(c) for c in CASES]
g = {'__name__': '__main__', 'CASES': CASES, 'AHMED_SHA_PINS': json.loads(sys.argv[4])}
exec(compile(sys.argv[3], '<cell>', 'exec'), g)
print('RESULT', json.dumps(dict(before=BEFORE, after=g['AFTER'], hash_seed=sys.flags.hash_randomization)))
"""


def _e1det_stub(root: pathlib.Path, text: str = E1DET_STUB) -> pathlib.Path:
    (root / "casmi").mkdir(parents=True)
    (root / "casmi" / "__init__.py").write_text("")
    (root / "casmi" / "chem.py").write_text("def adduct_index(a):\n    return a\n")
    (root / "casmi" / "engine.py").write_text(text)
    return root / "casmi" / "engine.py"


def _e1det_run(root: pathlib.Path, seed: str, use: str, pin: str | None = None) -> subprocess.CompletedProcess:
    """Ячейка E1 (строка импорта + блок + use) в подпроцессе; AHMED_SHA_PINS ячейки настройки — с пином pin для
    engine.py (по умолчанию — sha256 заглушки)."""
    cell = pk.E1DET_IMPORT + pk.e1det_block() + use
    pin = pin or hashlib.sha256((root / "casmi" / "engine.py").read_bytes()).hexdigest()
    pins = {pk.E1DET_PIN[0]: {pk.E1DET_PIN[1]: [0, pin]}}
    env = dict(os.environ, PYTHONHASHSEED=seed)
    return subprocess.run([sys.executable, "-c", E1DET_RUN, str(root), json.dumps(E1DET_CASES), cell, json.dumps(pins)],
                          capture_output=True, text=True, env=env, timeout=120)


def test_e1_det_patch_first_max_any_hash_seed(tmp_path):
    """Блок E1-DET (как в ячейке E1: строка импорта + e1det_block()) на заглушке casmi.engine с той же строкой, в
    подпроцессах с разными PYTHONHASHSEED: до патча выбор при равенстве зависит от сида (у разных сидов — разные
    ответы), после — всегда первый максимум в порядке строк; строка лога — с sha256 файла; файл не меняется; повторно
    импортированные Engine / EngineCfg / FEATURES — из пересобранного модуля (dataclass с default_factory, относительный
    импорт работают)."""
    eng = _e1det_stub(tmp_path / "stub")
    raw = eng.read_bytes()
    want = [[max([a for a, m in c if m == md], key=[a for a, m in c if m == md].count)
             for md in (1, -1) if any(m == md for _, m in c)] for c in E1DET_CASES]
    assert want[:3] == [["[M-H]-"], ["[M+NH4]+"], ["[M+H]+"]]
    use = ("AFTER = [Engine(EngineCfg(generate=True)).merged_adducts(c) for c in CASES]\n"
           "assert FEATURES == ['lib_max', 'fz'] and EngineCfg().tags == []\n")
    before, seeds = set(), ["0", "1", "2", "3", "7", "42", "123", "2026", "random"]
    for seed in seeds:
        r = _e1det_run(tmp_path / "stub", seed, use)
        assert r.returncode == 0, r.stderr[-2000:]
        out = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])
        assert out["after"] == want, (seed, out)
        before.add(json.dumps(out["before"]))
        log = [ln for ln in r.stdout.splitlines() if ln.startswith("E1-DET:")]
        assert log == [pk.E1DET_LOG + hashlib.sha256(raw).hexdigest()[:12] + ")"]
        assert log[0].startswith("E1-DET: adduct tie-break = first max in row order (casmi.engine patched in memory; "
                                 "file sha ")
    assert len(before) > 1, "заглушка не воспроизводит зависимость от хеш-сида"
    assert eng.read_bytes() == raw


@pytest.mark.parametrize("n", [0, 2])
def test_e1_det_patch_requires_single_line(tmp_path, n):
    """Строки выбора аддукта нет или их две — assert блока E1-DET, Engine не создаётся."""
    text = E1DET_STUB.replace(pk.E1DET_OLD, "ad = adducts[0]") if n == 0 else E1DET_STUB.replace(
        "        return out\n", "        " + pk.E1DET_OLD + "\n        return out\n")
    assert text.count(pk.E1DET_OLD) == n
    _e1det_stub(tmp_path / "stub", text)
    r = _e1det_run(tmp_path / "stub", "0", "AFTER = 1\n")
    assert r.returncode != 0 and "AssertionError" in r.stderr and "E1-DET: tie-break line count" in r.stderr
    assert "E1-DET: adduct" not in r.stdout


def test_e1_det_patch_requires_pinned_file(tmp_path):
    """sha256 файла casmi.engine ≠ пину AHMED_SHA_PINS — assert блока E1-DET до exec, лога нет; пин ahmed engine.py —
    в снимке scripts/ahmed_sha.json."""
    assert pk.E1DET_PIN[1] in pk.ahmed_sha_pins()[pk.E1DET_PIN[0]]
    eng = _e1det_stub(tmp_path / "stub")
    r = _e1det_run(tmp_path / "stub", "0", "AFTER = 1\n", pin=pk.ahmed_sha_pins()[pk.E1DET_PIN[0]][pk.E1DET_PIN[1]][1])
    assert r.returncode != 0 and "AssertionError" in r.stderr and "E1-DET: casmi.engine is not the pinned file" in r.stderr
    assert str(eng) in r.stderr and "E1-DET: adduct" not in r.stdout


def _v4b_engine() -> pathlib.Path | None:
    p = os.environ.get("CASMI_V4B_ENGINE")       # скачанный casmi26-v4b-models code/casmi/engine.py (только читать)
    return pathlib.Path(p) if p and pathlib.Path(p).is_file() else None


@pytest.mark.parametrize("which", ["port", "v4b"])
def test_e1_det_replacement_on_real_engine(which):
    """Замена E1-DET на настоящем тексте: наш порт src/casmi/e1/engine.py (та же строка дословно) и, если задан
    $CASMI_V4B_ENGINE, скачанный engine.py ahmed (sha256 = пин scripts/ahmed_sha.json): строка ровно одна, после замены
    файл компилируется, номера строк те же, других max(set(…)) нет."""
    if which == "port":
        p = config.PROJECT_ROOT / "src" / "casmi" / "e1" / "engine.py"
    else:
        p = _v4b_engine()
        if p is None:
            pytest.skip("нет скачанного engine.py v4b ($CASMI_V4B_ENGINE)")
        pins = pk.ahmed_sha_pins()["ahmedberatozer/casmi26-v4b-models"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == pins["code/casmi/engine.py"][1]
    src = p.read_text(encoding="utf-8")
    assert src.count(pk.E1DET_OLD) == 1 and src.count("max(set(") == 1
    new = src.replace(pk.E1DET_OLD, pk.E1DET_NEW)
    compile(new, str(p), "exec")
    assert len(new.splitlines()) == len(src.splitlines()) and "max(set(" not in new
    if which == "port":                          # пересборка в __dict__ настоящего модуля (как в ячейке E1) — подпроцесс
        code = ("import casmi.e1.engine as m\n"
                "old, F, C0 = m.Engine, list(m.FEATURES), m.EngineCfg\n"
                f"exec(compile(open(m.__file__, encoding='utf-8').read().replace({pk.E1DET_OLD!r}, {pk.E1DET_NEW!r}), "
                "m.__file__, 'exec'), m.__dict__)\n"
                "from casmi.e1.engine import Engine, EngineCfg, FEATURES\n"
                "assert Engine is m.Engine and Engine is not old and EngineCfg is not C0 and FEATURES == F\n"
                "c = EngineCfg(generate=True); assert c.generate and c.search is not EngineCfg().search\n"
                "print('PORT-OK', Engine.__module__, Engine.run.__code__.co_filename == m.__file__)\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, PYTHONHASHSEED="0"))
        assert r.returncode == 0 and "PORT-OK casmi.e1.engine True" in r.stdout, r.stderr[-2000:]
