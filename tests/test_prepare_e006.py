"""Сборщик форка E006 (scripts/prepare_kaggle_e006.py): allowlist чистой сборки, сочетания флагов, ячейки без Engine 1
и Engine 2 без FP, побайтная неизменность прежних сборок — на скачанном ноутбуке E006
(canqiang/casmi26-e006-window-40-ice-fallback-true, `kaggle kernels pull -m`). Путь к .ipynb — $CASMI_E006_SRC или
artifacts/kaggle/e006_src/ (kernel-metadata.json рядом); нет файла — пропуск. artifacts/kaggle/e006_src/ — локальная
копия чужого ноутбука только как вход тестов и сборки (artifacts/ в .gitignore; в git не класть)."""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import pathlib
import symtable
import sys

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
