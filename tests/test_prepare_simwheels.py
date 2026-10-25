"""scripts/prepare_kaggle_simwheels.py: кернел casmi-sim-wheels (пять колёс site с PyPI под пинами sha256), его код на
фальшивом PyPI (file://, крошечные колёса с настоящими именами файлов), цели find() ноутбука c16h, сборка и выпуск.
Всё offline."""
import ast
import builtins
import email.message
import hashlib
import io
import json
import re
import symtable
import sys
import urllib.error
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_glr  # noqa: E402
import prepare_kaggle_simwheels as pkg  # noqa: E402

needs_nb = pytest.mark.skipif(not pkg.C16H_NB.exists(), reason="нет собранного ноутбука c16h (artifacts)")

# docs/icr-design.md §1.2 = direct_url.json pip нашего выхода c16h (ice_site/*.dist-info, archive_info.hashes.sha256)
DESIGN_PINS = {
    "rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl":
        "ed5565d4d6423def7c52eb20a6263afcd979383757086dec92f57e77d7c7f856",
    "pytorch_lightning-2.6.6-py3-none-any.whl": "71f95c7b22f25c4f91cc659e1734bcdc6c69c8b66543f2ed2d78dbe29ce2f167",
    "torchmetrics-1.9.0-py3-none-any.whl": "bfdcbff3dd1d96b3374bb2496eb39f23c4b28b8a845b6a18c313688e0d2d9ca1",
    "lightning_utilities-0.15.3-py3-none-any.whl": "6c55f1bee70084a1cbeaa41ada96e4b3a0fea5909e844dd335bd80f5a73c5f91",
    "einops-0.8.2-py3-none-any.whl": "54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193",
}


def free_globals(src: str) -> set[tuple[str, str]]:
    """Имена, которые код читает как глобальные, но которых нет ни среди определений верхнего уровня, ни в builtins."""
    top = symtable.symtable(src, "run.py", "exec")
    defined = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    bad = {("<module>", s.get_name()) for s in top.get_symbols()
           if s.is_referenced() and s.get_name() not in defined and not hasattr(builtins, s.get_name())}

    def walk(t):
        for s in t.get_symbols():
            if s.is_global() and s.get_name() not in defined and not hasattr(builtins, s.get_name()):
                bad.add((t.get_name(), s.get_name()))
        for ch in t.get_children():
            walk(ch)

    for ch in top.get_children():
        walk(ch)
    return bad


@pytest.fixture(scope="module")
def cfg():
    return pkg.kernel_cfg("someone") if pkg.C16H_NB.exists() else pkg.kernel_cfg("someone", targets=["rdkit-*.whl"])


# ---------------- пины ----------------

def test_pins_match_design():
    assert {f: h for _, _, f, h in pkg.PINS} == DESIGN_PINS
    assert [f for _, _, f, _ in pkg.PINS] == list(DESIGN_PINS)          # порядок таблицы §1.2
    # таблица колёс docs/icr-design.md §1.2 — те же пары «файл → sha256»
    text = (ROOT / "docs" / "icr-design.md").read_text()
    sec = text[text.index("### 1.2"):text.index("### 1.3")]
    rows = dict(re.findall(r"^\| `([^`]+\.whl)` \| `([0-9a-f]{64})` \|", sec, re.M))
    assert rows == DESIGN_PINS
    pins = pkg.pin_dicts()
    assert [(p["project"], p["version"], p["dist"]) for p in pins] == [
        ("rdkit", "2025.3.6", "rdkit"), ("pytorch-lightning", "2.6.6", "pytorch_lightning"),
        ("torchmetrics", "1.9.0", "torchmetrics"), ("lightning-utilities", "0.15.3", "lightning_utilities"),
        ("einops", "0.8.2", "einops")]
    assert all(p["filename"].startswith(f"{p['dist']}-{p['version']}-") for p in pins)
    assert set(pkg.UPSTREAM) == {p["dist"] for p in pins}
    with pytest.raises(ValueError):
        pkg.pin_dicts(sha={"other-1.0-py3-none-any.whl": "0" * 64})


# ---------------- код кернела ----------------

def test_run_source_compiles_stdlib_only(cfg):
    src = pkg.run_source(cfg)
    compile(src, "run.py", "exec")
    assert "__CONFIG__" not in src and not free_globals(src), free_globals(src)
    tree = ast.parse(src)
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods and mods <= set(sys.stdlib_module_names), mods - set(sys.stdlib_module_names)
    # ни распаковки, ни импорта скачанного: zip только читается; нет exec/eval/subprocess/pip
    assert "extractall" not in src and ".extract(" not in src and "subprocess" not in src
    assert not re.search(r"\b(exec|eval|__import__)\(", src) and "importlib" not in src
    ns = pkg._ns(cfg)
    assert ns["PINS"] == pkg.pin_dicts() and ns["MAX_FILE_BYTES"] == 80 << 20
    assert ns["INDEX"] == pkg.PYPI_INDEX == "https://pypi.org/pypi"
    assert ns["FILES_BASE"] == pkg.PYPI_FILES == "https://files.pythonhosted.org/"
    assert ns["WORK"] == "/tmp/simwheels" and ns["OUT"] == "/kaggle/working" and ns["MIRROR"] == ""
    assert ns["FORBIDDEN"] == sorted(prepare_kaggle_glr.FORBIDDEN)
    assert ns["CFG"]["kernel"] == "someone/casmi-sim-wheels" and ns["FETCH_DEADLINE"] == 900
    assert pkg.run_source(cfg) == src                                  # без дат: сборка детерминирована


def test_file_url_rules(cfg):
    f = pkg._ns(cfg)["file_url"]
    fn = "einops-0.8.2-py3-none-any.whl"
    good = f"https://files.pythonhosted.org/packages/ab/cd/ef/{fn}"
    assert f(good, fn, "") == good
    assert f(good, fn, "file:///m/") == f"file:///m/packages/ab/cd/ef/{fn}"
    for bad in (f"http://files.pythonhosted.org/packages/ab/{fn}", f"https://evil.example/packages/ab/{fn}",
                f"https://files.pythonhosted.org.evil.example/packages/ab/{fn}",
                f"https://user@files.pythonhosted.org/packages/ab/{fn}",
                f"https://files.pythonhosted.org:8443/packages/ab/{fn}",
                f"https://files.pythonhosted.org/packages/ab/{fn}?x=1", f"https://files.pythonhosted.org/simple/{fn}",
                f"https://files.pythonhosted.org/packages/../x/{fn}",
                "https://files.pythonhosted.org/packages/ab/x.whl", None):
        with pytest.raises(Exception, match="ссылка"):
            f(bad, fn, "")


def test_name_and_version_normalisation(cfg):
    ns = pkg._ns(cfg)
    assert ns["vnorm"]("2025.03.6") == ns["vnorm"]("2025.3.6") == "2025.3.6" and ns["vnorm"]("0.15.3") == "0.15.3"
    assert ns["vnorm"]("2.6.6") != ns["vnorm"]("2.6.7")
    assert ns["canon"]("Lightning_Utilities") == ns["canon"]("lightning-utilities") == "lightning-utilities"


def test_clean_rel(cfg):
    c = pkg._ns(cfg)["clean_rel"]
    assert c("LICENSE") == "LICENSE" and c("licenses/sub/COPYING.txt") == "licenses/sub/COPYING.txt"
    for bad in ("../x", "licenses/../../x", "licenses\\..\\x", "/abs", "a//b", "a/./b", ".hidden", "a b", "",
                "x" * 201, "licenses/a\nb", "licenses/ä"):
        assert c(bad) is None, bad


class _Resp(io.BytesIO):
    def __init__(self, data, url, length=None):
        super().__init__(data)
        self.url = url
        self.headers = email.message.Message()
        if length is not None:
            self.headers["Content-Length"] = str(length)

    def geturl(self):
        return self.url


class _Opener:
    def __init__(self, data, url=None, length=None):
        self.data, self.url, self.length, self.calls = data, url, length, 0

    def open(self, req, timeout=None):
        self.calls += 1
        return _Resp(self.data, self.url or req.full_url, self.length)


def test_fetch_stream_cap_without_content_length(cfg, tmp_path):
    """Ответ без Content-Length: чтение прерывается, как только набралось больше предела; .part удалён, не
    повторяется."""
    ns = pkg._ns(cfg)
    ns["CHUNK"] = 100
    url = "https://files.pythonhosted.org/packages/a/x.whl"
    ns["OPENER"] = op = _Opener(b"\0" * 1000)
    dest = str(tmp_path / "x.whl")
    with pytest.raises(ns["Refused"], match="прервано"):
        ns["fetch"](url, 500, "https://files.pythonhosted.org/", dest)
    assert op.calls == 1 and not list(tmp_path.iterdir())
    ns["OPENER"] = _Opener(b"\0" * 1000, length=10 ** 9)                  # Content-Length больше предела
    with pytest.raises(ns["Refused"], match="Content-Length"):
        ns["fetch"](url, 500, "https://files.pythonhosted.org/", dest)
    ns["OPENER"] = _Opener(b"{}", url="https://evil.example/x")           # итоговый адрес вне base
    with pytest.raises(ns["Refused"], match="вне"):
        ns["fetch"](url, 500, "https://files.pythonhosted.org/")
    ns["OPENER"] = _Opener(b"\1" * 400)
    assert ns["fetch"](url, 500, "https://files.pythonhosted.org/", dest) == (None, 400, url)
    assert Path(dest).read_bytes() == b"\1" * 400 and not Path(dest + ".part").exists()


def test_redirect_to_other_host_refused(cfg):
    import urllib.request

    ns = pkg._ns(cfg)
    h = ns["_SameOrigin"]()
    req = urllib.request.Request("https://pypi.org/pypi/rdkit/2025.3.6/json")
    with pytest.raises(ns["Refused"], match="другой хост"):
        h.redirect_request(req, None, 302, "Found", {}, "https://evil.example/json")
    assert h.redirect_request(req, None, 301, "Moved", {}, "/pypi/rdkit/2025.3.6/json/").full_url.startswith(
        "https://pypi.org/")


class _ErrOpener:
    def __init__(self, code):
        self.code, self.calls = code, 0

    def open(self, req, timeout=None):
        self.calls += 1
        raise urllib.error.HTTPError(req.full_url, self.code, "x", email.message.Message(), None)


@pytest.mark.parametrize("code,calls,why", [(404, 1, "HTTP 404"), (403, 1, "HTTP 403"), (503, 3, "сеть, 3 попыток"),
                                            (429, 3, "сеть, 3 попыток")])
def test_fetch_http_errors_retry_only_5xx_429(cfg, code, calls, why):
    ns = pkg._ns(cfg)
    ns["RETRY_SLEEP"] = 0
    ns["OPENER"] = op = _ErrOpener(code)
    with pytest.raises(ns["Refused"], match=why):
        ns["fetch"]("https://pypi.org/pypi/einops/0.8.2/json", 500, "https://pypi.org/pypi/")
    assert op.calls == calls


def test_fetch_deadline(cfg, tmp_path):
    """Предел времени на весь fetch: чтение прерывается (.part удалён), повтор после сбоя не начинается."""
    ns = pkg._ns(cfg)
    url = "https://files.pythonhosted.org/packages/a/x.whl"
    dest = str(tmp_path / "x.whl")
    ns["FETCH_DEADLINE"] = -1
    ns["OPENER"] = op = _Opener(b"\1" * 400)
    with pytest.raises(ns["Refused"], match="дольше -1 с"):
        ns["fetch"](url, 500, "https://files.pythonhosted.org/", dest)
    assert op.calls == 1 and not list(tmp_path.iterdir())
    ns["FETCH_DEADLINE"], ns["RETRY_SLEEP"] = 0, 5
    ns["OPENER"] = op = _ErrOpener(503)
    with pytest.raises(ns["Refused"], match="после попытки 1"):
        ns["fetch"](url, 500, "https://files.pythonhosted.org/", dest)
    assert op.calls == 1


# ---------------- цели find() ноутбука c16h ----------------

# c16h: поиск внутри папки одного входа (SCOPED_DIRS): pkg — колёса ICEBERG (яч. 8, 25), _rd — строки E2-NOFP-OURS,
# V3MOD — модели pc_runner.py, INPUT — find() ours_runner.py (OURS_SRC: только ours_input)
C16H_SCOPED = [
    "*.json", "*.whl", "*.whl.ice", "*_f0.pt", "<var>", "A4P.json", "A4P.txt", "coconut.parquet",
    "coconut_priors.parquet", "e2rows_banks.json", "e2rows_inputs.json", "fp_keys.parquet", "fpnet_*.pt", "fpnet_f0.pt",
    "gen_merge.json", "gen_merge.txt", "gen_rank.txt", "gl_runner.py", "ice_runner.py", "lit.parquet", "morgan2048.npy",
    "morgan2048_taut.npy", "piece_lib.parquet", "pipeline.py", "pmid_by_ik14.parquet", "popprior.parquet",
    "rdkit-*.whl", "rdkit-2025.3.6-*.whl*", "sim_rank_rows_nofp_ours.npz", "structures.parquet", "tier_len.npy"]


@needs_nb
def test_find_targets_scan():
    ft = pkg.find_targets()
    g, scoped = set(ft["global"]), ft["scoped"]
    # find('…'), глобы от /kaggle/input, os.path.join('/kaggle/input', '**', имя из цикла), кортежи *_FIND_NAMES
    assert {"rdkit-*.whl", "rdkit-2025.3.6-*.whl", "test.parquet", "pc_lsid.npy", "pool_meta.parquet", "ice_runner.py",
            "MANIFEST.json", "glr_manifest.json", "glacier.pt", "fpnet_full1.pt", "sim_rank_rows_nofp.npz",
            "e2banks_manifest.json", "coco_fp.npy", "gl_runner.py", "fp_merged_m1.pt", "train.parquet",
            "sample_submission.csv"} <= g, sorted(g)
    # яч. 15: свой find() eng_runner.py (ENG_FILES, код в строке) по всему /kaggle/input
    assert {"fp_bits.npy", "coco_fp.npy", "bio_fp.npy", "bio_mass.npy", "bio_meta.pkl"} <= g
    assert not any(re.fullmatch(r"[*?]*", t) for t in g) and not ft["unresolved"], ft["unresolved"]
    assert scoped == C16H_SCOPED and ft["own"] == []
    assert {"<_rd>/**/*", "<_bd>/**/*", "<INPUT>/**/*", "/kaggle/input/**/*"} <= set(ft["walks"])
    import fnmatch

    names = [p["filename"] + pkg.SUFFIX for p in pkg.pin_dicts()]
    assert all(fnmatch.fnmatchcase(n, "*.whl.ice") and not fnmatch.fnmatchcase(n, "*.whl") for n in names)
    assert [n for n in names if fnmatch.fnmatchcase(n, "rdkit-2025.3.6-*.whl*")] == [names[0]]
    assert not any(fnmatch.fnmatchcase(n, t) for n in names for t in g)
    cfg = pkg.kernel_cfg("someone")
    assert cfg["find_targets"] == ft["global"] and cfg["find_scan"] == {
        "notebook": pkg.C16H_NB.name, "scoped": ft["scoped"], "own": [], "walks": ft["walks"]}


# код модуля, который ноутбук пишет в файл и запускает (свой find() по /kaggle/input)
EMB_GLOBAL = ("import glob, os\nROOTS = ['/kaggle/input']\ndef find(name):\n    for root in ROOTS:\n"
              "        hits = glob.glob(os.path.join(root, '**', name), recursive=True)\n        if hits:\n"
              "            return hits[0]\nfor _n in ('emb_a.npy', 'emb_b.npy'):\n    find(_n)\n" + "#" * 120 + "\n")
# то же, но find() ищет только в INPUT (SCOPED_DIRS: так устроен OURS_SRC c16h)
EMB_SCOPED = ("import glob, os\nINPUT = os.environ.get('CASMI_KAGGLE_INPUT', '/kaggle/input')\ndef find(name):\n"
              "    return glob.glob(f'{INPUT}/**/{name}', recursive=True)\nfind('inner.json'); find(unknown)\n"
              + "#" * 150 + "\n")
SYNTH_CELLS = [
    "!pip list\n%time x = 1\ndef find(p):\n    return sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True))[0]\n"
    "A, ROWS = 'k', ('rows.npz', 3)\n_name, _w = ROWS\nFILES = ('a.npy', 'b.npy')\n"
    "X_FIND_NAMES = ('fx.json', 'fy.pt')\n",
    # with … as _f — другая привязка _f: цикл всё равно разрешён (_loop_env)
    "find('ds/**/one.py'); find_all('two-*.whl')\n'abc'.find('notatarget')\n"
    "for _f in FILES + ('man.json',):\n    glob.glob(os.path.join('/kaggle/input', '**', _f), recursive=True)\n"
    "with open('x') as _f:\n    pass\n"
    "glob.glob(os.path.join(pkg, 'wheels', 'w-*.whl*')); glob.glob(os.path.join(_rd, '**', _name))\n"
    "for pat in ('/kaggle/input/{s}', '/kaggle/input/*/{s}'):\n    glob.glob(pat.format(s=slug))\n"
    "Path('/kaggle/working/x').rglob('local.txt'); glob.glob(os.path.join(_rd, '**', '*'), recursive=True)\n"
    "glob.glob(os.path.join(_rd, unknown_var))\n",
    # получатель Path / имя, root_dir=, неразрешённый префикс, += и append, свой слаг
    "Path('/kaggle/input').rglob('evil_a.txt')\nB = Path('/kaggle/input'); B.glob('**/evil_f.txt')\n"
    "glob.glob(os.path.join(os.environ.get('X', '/kaggle/input'), '**', 'evil_b.txt'))\n"
    "glob.glob('**/evil_c.txt', root_dir='/kaggle/input')\nimport glob as _g\n_g.iglob('/kaggle/*/evil_g.txt')\n"
    "glob.glob('../input/**/evil_j.txt', recursive=True)\n"
    "NAMES = ('n1.npy',)\nNAMES += ('evil_d.npy',)\nL = ['l1.npy']\nL.append('evil_e.npy')\n"
    "for n in NAMES + tuple(L):\n    find(n)\nS = 'evil'\nS += '_h.npy'\nfind(S)\n"
    "find('casmi-sim-wheels/**/simwheels_manifest.json')\nPath(d).rglob('evil_i.txt')\n",
    # код в строках: константы и список строк файла; проза не разбирается
    f"ENG = {{'eng.py': {EMB_GLOBAL!r}, 'ours.py': {EMB_SCOPED!r}}}\n"
    + f"LINES = {['import glob' + chr(10), "glob.glob('/kaggle/input/**/emb_d.txt', recursive=True)" + chr(10),
                  '#' * 200 + chr(10)]!r}\n"
    + f"DOC = {'This is prose, find(' + repr('prose.txt') + ') is not code here.' + chr(10) * 5 + 'x' * 200!r}\n",
]


def _nb(tmp_path, cells):
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "markdown", "source": ["find('md.txt')"]}]
                              + [{"cell_type": "code", "source": c} for c in cells]}))
    return nb


def test_find_targets_synthetic(tmp_path):
    """Скан на синтетическом ноутбуке: f-строки, join, format, распаковка кортежей, переменная цикла, *_FIND_NAMES,
    str.find не считается, магии IPython не ломают разбор; получатель .glob/.rglob и root_dir=, относительный шаблон,
    неразрешённая папка — unresolved, NAMES += …, L.append(…), s += '…', свой слаг — own, код в строках."""
    ft = pkg.find_targets(_nb(tmp_path, SYNTH_CELLS))
    assert ft["global"] == ["a.npy", "b.npy", "emb_a.npy", "emb_b.npy", "emb_d.txt", "evil", "evil_a.txt",
                            "evil_c.txt", "evil_d.npy", "evil_e.npy", "evil_f.txt", "evil_g.txt", "evil_j.txt",
                            "fx.json", "fy.pt", "l1.npy", "man.json", "n1.npy", "one.py", "two-*.whl"]
    assert ft["scoped"] == ["<var>", "inner.json", "local.txt", "rows.npz", "w-*.whl*"]
    assert ft["own"] == ["casmi-sim-wheels/**/simwheels_manifest.json"]
    assert {"/kaggle/input/**/*", "/kaggle/input/*/*", "<_rd>/**/*", "/kaggle/input/**/<var>",
            "<INPUT>/**/*"} <= set(ft["walks"])
    assert ft["unresolved"] == ["Path(d).rglob('evil_i.txt')", "find(S)", "glob.glob(os.path.join(_rd, unknown_var))",
                                "glob.glob(os.path.join(os.environ.get('X', '/kaggle/input'), '**', 'evil_b.txt'))"]


def test_kernel_cfg_stops_on_unresolved(tmp_path):
    with pytest.raises(SystemExit, match="evil_b.txt"):
        pkg.kernel_cfg("someone", nb=_nb(tmp_path, SYNTH_CELLS))
    cfg = pkg.kernel_cfg("someone", nb=_nb(tmp_path, SYNTH_CELLS[:1] + ["find('x.npy')\n"]))
    assert cfg["find_targets"] == ["fx.json", "fy.pt", "x.npy"] and cfg["find_scan"]["notebook"] == "nb.ipynb"
    assert pkg.kernel_cfg("someone", targets=["a"])["find_scan"] is None


@needs_nb
def test_name_check_catches_planted_and_passes_plan(cfg):
    names = pkg.planned_names(cfg["pins"])
    assert "wheels/rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl.ice" in names
    pkg.check_plan(cfg)                                             # реальный план — чистый
    check = pkg._ns(cfg)["name_problems"]
    assert check(names) == []
    for planted in ("rdkit-x.whl", "wheels/rdkit-x.whl", "licenses/rdkit/rdkit-x.whl", "licenses/rdkit/test.parquet",
                    "licenses/x/MANIFEST.json", "licenses/x/manifest.JSON", "pc_lsid.npy", "licenses/a/pool_fp.npy",
                    "licenses/einops/ice_runner.py", "licenses/a/foo.whl.txt", "wheels/other-1.0-py3-none-any.whl.ice",
                    "x/RDKIT-2025.3.6-cp39-none-any.WHL", "licenses/a/gl_runner.py", "NOTICE.md/engine.py",
                    "licenses/a/bio_fp.npy"):
        assert check(names + [planted]), planted
        with pytest.raises(SystemExit, match="цел|FORBIDDEN"):
            pkg.check_plan(cfg, names + [planted])
    # rdkit-*.whl по всем входам ловит голое колесо; суффикс .ice — нет
    bad = check(["rdkit-x.whl"])
    assert any("rdkit-*.whl" in b for b in bad) and any("голое" in b for b in bad)


# ---------------- лицензии из zip, JSON PyPI ----------------

EINOPS = pkg.pin_dicts()[-1]
META = "Metadata-Version: 2.1\nName: einops\nVersion: 0.8.2\n"


def _zip(path: Path, members: dict) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


@pytest.mark.parametrize("caps,members,rejected", [
    ({"MAX_LICENCE_BYTES": 10}, {"LICENSE": "x" * 11, "NOTICE": "y" * 10}, {"LICENSE": "размер"}),
    ({"MAX_LICENCE_TOTAL": 15}, {"LICENSE": "x" * 10, "NOTICE": "y" * 10}, {"NOTICE": "размер"}),
    ({"MAX_LICENCE_FILES": 2}, {"AUTHORS": "a", "LICENSE": "b", "NOTICE": "c"}, {"NOTICE": "больше MAX_LICENCE_FILES"}),
])
def test_licence_caps(cfg, tmp_path, caps, members, rejected):
    ns = pkg._ns(cfg)
    ns.update(caps)
    di = "einops-0.8.2.dist-info"
    w = _zip(tmp_path / EINOPS["filename"], {f"{di}/METADATA": META + "License: MIT\n",
                                              **{f"{di}/{k}": v for k, v in members.items()}})
    files, texts, rec = ns["licence_material"](str(w), EINOPS)
    assert {x["member"]: x["reason"] for x in rec["rejected"]} == {f"{di}/{k}": v for k, v in rejected.items()}
    assert sorted(files) == sorted(set(members) - set(rejected)) and "METADATA.license.txt" in texts


@pytest.mark.parametrize("members,why", [
    ({"einops-0.8.2.dist-info/METADATA": META, "einops-0.8.2.dist-info/LICENSE": "MIT",
      "other-1.0.dist-info/METADATA": META}, "каталогов \\*.dist-info 2"),
    ({"einops-0.8.2.dist-info/METADATA": META.replace("Name: einops", "Name: other"),
      "einops-0.8.2.dist-info/LICENSE": "MIT"}, "METADATA other 0.8.2"),
    ({"einops-0.8.2.dist-info/METADATA": META.replace("0.8.2", "0.8.3"),
      "einops-0.8.2.dist-info/LICENSE": "MIT"}, "METADATA einops 0.8.3"),
    ({"einops-0.8.2.dist-info/METADATA": META + "License: UNKNOWN\nLicense-File: LICENSE\n"}, "ни файлов лицензий"),
    ({"einops-0.8.2.dist-info/METADATA": META, "LICENSE": "вне dist-info"}, "ни файлов лицензий"),
])
def test_licence_material_refused(cfg, tmp_path, members, why):
    ns = pkg._ns(cfg)
    with pytest.raises(ns["Refused"], match=why):
        ns["licence_material"](str(_zip(tmp_path / EINOPS["filename"], members)), EINOPS)


def test_licence_fields_without_files_pass(cfg, tmp_path):
    ns = pkg._ns(cfg)
    w = _zip(tmp_path / EINOPS["filename"], {"einops-0.8.2.dist-info/METADATA": META + "License-Expression: MIT\n"})
    files, texts, rec = ns["licence_material"](str(w), EINOPS)
    assert files == {} and rec["licence_fields"] == ["License-Expression: MIT"]


@pytest.mark.parametrize("change,why", [
    ("name", "JSON PyPI: other 0.8.2"), ("version", "JSON PyPI: einops 0.8.3"),
    ("dup", "2 записей файла"), ("json_cap", "Content-Length .* больше предела 100")])
def test_check_one_json_rules(cfg, tmp_path, change, why):
    fx = pkg.make_fixture(tmp_path / "fx")
    j = tmp_path / "fx" / "pypi" / "einops" / "0.8.2" / "json"
    doc = json.loads(j.read_text())
    if change == "name":
        doc["info"]["name"] = "other"
    elif change == "version":
        doc["info"]["version"] = "0.8.3"
    elif change == "dup":
        doc["urls"].append(next(u for u in doc["urls"] if u["filename"] == EINOPS["filename"]))
    j.write_text(json.dumps(doc))
    ns = pkg._ns(cfg)
    if change == "json_cap":
        ns["MAX_JSON_BYTES"] = 100
    pin, rec = dict(EINOPS, sha256=fx["pins"][EINOPS["filename"]]), {}
    with pytest.raises(ns["Refused"], match=why):
        ns["check_one"](pin, rec, str(tmp_path / "w"), fx["index"], fx["mirror"])
    assert not rec.get("downloaded")


# ---------------- самопроверка: фальшивый PyPI ----------------

@needs_nb
def test_builder_selftest(capsys):
    pkg.selftest()
    out = capsys.readouterr().out
    assert pkg._last(out) == "SELFTEST OK" and "FAIL при file_sha" in out and "отвергнуты" in out
    assert "без файлов лицензий" in out


def test_end_to_end_pass_and_determinism(tmp_path, cfg):
    fx = pkg.make_fixture(tmp_path / "fx")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r1", pkg._ns(cfg))
    out = tmp_path / "r1" / "out"
    assert res["verdict"] == "PASS", json.dumps(res, default=str)[:2000]
    man_raw = (out / pkg.MANIFEST).read_bytes()
    assert pkg._last(log) == f"SIMWHEELS VERDICT: PASS n_ok=5/5 manifest={hashlib.sha256(man_raw).hexdigest()}"
    files = pkg.out_files(out)
    assert files == pkg.expected_outputs()
    assert sorted(f for f in files if f.startswith("wheels/")) == sorted(
        f"wheels/{fn}.ice" for fn in DESIGN_PINS) and not any(f.endswith(".whl") for f in files)
    man = json.loads(man_raw)
    assert man_raw.decode() == json.dumps(man, indent=1, sort_keys=True) + "\n"
    assert set(man) == {"format", "files"} and "2026" not in man_raw.decode() and "UTC" not in man_raw.decode()
    rep = json.loads((out / pkg.REPORT).read_text())
    assert rep["verdict"] == "PASS" and rep["manifest_sha256"] == hashlib.sha256(man_raw).hexdigest()
    assert rep["find_targets"] == len(cfg["find_targets"]) and rep["find_scan"] == cfg["find_scan"]
    assert rep["index"] == fx["index"] and rep["files_base"] == fx["mirror"]
    for fn, r in rep["files"].items():
        assert {"upload_time", "size", "requires_python", "info", "pypi_sha256", "url"} <= set(r)
        assert r["info"]["license_expression"] and r["info"]["license_classifiers"]
        assert r["licence_material"]["licence_fields"]
    # второй прогон — тот же манифест; второй фальшивый PyPI (колёса детерминированы) — тоже
    (ns, res2), _ = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r2", pkg._ns(cfg))
    fx3 = pkg.make_fixture(tmp_path / "fx3")
    (ns, res3), _ = pkg._quiet(pkg.run_fixture, fx3, tmp_path / "r3", pkg._ns(cfg))
    assert res["manifest_sha256"] == res2["manifest_sha256"] == res3["manifest_sha256"]
    assert (tmp_path / "r3" / "out" / pkg.MANIFEST).read_bytes() == man_raw


@pytest.mark.parametrize("mutate,dist,why", [
    ("json_sha", "torchmetrics", "дайджест PyPI"), ("file_sha", "einops", "sha256 скачанного"),
    ("host", "rdkit", "не https://files.pythonhosted.org"), ("http", "lightning_utilities", "не https://"),
    ("missing", "pytorch_lightning", "нет файла"), ("size_lie", "rdkit", "в JSON size 2000")])
def test_fail_leaves_only_report(tmp_path, cfg, mutate, dist, why):
    fx = pkg.make_fixture(tmp_path / "fx", mutate)
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    fn = next(p["filename"] for p in pkg.pin_dicts() if p["dist"] == dist)
    assert res["verdict"] == "FAIL" and res["n_ok"] == 4 and why in res["files"][fn]["error"], res["files"][fn]
    assert pkg._last(log) == "SIMWHEELS VERDICT: FAIL n_ok=4/5 manifest=-"
    assert pkg.out_files(tmp_path / "r" / "out") == [pkg.REPORT] and not (tmp_path / "r" / "work").exists()
    assert json.loads((tmp_path / "r" / "out" / pkg.REPORT).read_text())["verdict"] == "FAIL"


def test_wheel_without_licence_fails(tmp_path, cfg):
    fx = pkg.make_fixture(tmp_path / "fx", "no_licence")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    assert res["verdict"] == "FAIL" and res["n_ok"] == 5 and "einops" in res["error"]
    assert "ни файлов лицензий" in res["error"] and pkg._last(log) == "SIMWHEELS VERDICT: FAIL n_ok=5/5 manifest=-"
    assert pkg.out_files(tmp_path / "r" / "out") == [pkg.REPORT]


def test_old_outputs_removed_and_foreign_file_fails(tmp_path, cfg):
    fx = pkg.make_fixture(tmp_path / "fx")
    out = tmp_path / "r" / "out"
    (out / "wheels").mkdir(parents=True)
    (out / "wheels" / "stale.whl.ice").write_bytes(b"old")
    (out / pkg.MANIFEST).write_text("{}")
    (ns, res), _ = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    assert res["verdict"] == "PASS" and pkg.out_files(out) == pkg.expected_outputs()
    (out / "__results__.html").write_text("kaggle")                     # служебный файл Kaggle — терпим, вне манифеста
    (ns, res), _ = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    assert res["verdict"] == "PASS" and "__results__.html" not in json.loads((out / pkg.MANIFEST).read_text())["files"]
    (out / "foreign.txt").write_text("?")                               # чужой файл в выходе — FAIL, в выходе отчёт
    (ns, res), _ = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    assert res["verdict"] == "FAIL" and "чужой файл" in res["error"]
    assert pkg.out_files(out) == sorted(["__results__.html", "foreign.txt", pkg.REPORT])


def test_overlapping_dirs(tmp_path, cfg):
    fx = pkg.make_fixture(tmp_path / "fx")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path, pkg._ns(cfg), work=str(tmp_path / "o" / "w"),
                                out=str(tmp_path / "o"))
    assert res["verdict"] == "FAIL" and "пересекаются" in res["error"]
    assert pkg._last(log) == "SIMWHEELS VERDICT: FAIL n_ok=0/5 manifest=-"
    assert not (tmp_path / "o").exists()                                # пересечение — отчёт не пишется (исключение)


def test_report_written_when_prepare_fails(tmp_path, cfg):
    """WORK не создать (родитель — файл): подготовка папок падает, отчёт всё равно пишется, старые выходы убраны."""
    fx = pkg.make_fixture(tmp_path / "fx")
    (tmp_path / "file").write_text("x")
    out = tmp_path / "out"
    (out / "wheels").mkdir(parents=True)
    (out / "wheels" / "stale.whl.ice").write_bytes(b"old")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path, pkg._ns(cfg), work=str(tmp_path / "file" / "w"),
                                out=str(out))
    assert res["verdict"] == "FAIL" and res["n_ok"] == 0 and res["error"]
    assert pkg._last(log) == "SIMWHEELS VERDICT: FAIL n_ok=0/5 manifest=-"
    assert pkg.out_files(out) == [pkg.REPORT] and json.loads((out / pkg.REPORT).read_text())["verdict"] == "FAIL"


# ---------------- сборка ----------------

@needs_nb
def test_build_kernel(tmp_path):
    d = pkg.main(["--user", "someone", "--out", str(tmp_path / "k")])
    assert sorted(p.name for p in d.iterdir()) == ["kernel-metadata.json", "run.py"]
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta == {"id": "someone/casmi-sim-wheels", "title": "casmi-sim-wheels", "code_file": "run.py",
                    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
                    "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
                    "kernel_sources": [], "model_sources": [], "docker_image": prepare_kaggle_glr.GOOD_IMAGE}
    src = (d / "run.py").read_text()
    assert src == pkg.run_source(pkg.kernel_cfg("someone"))
    assert "casmi26-iceberg" not in src and "ahmedberatozer" not in src
    assert all(h in src for h in DESIGN_PINS.values())


def test_cli_requires_user():
    with pytest.raises(SystemExit):
        pkg.main([])


# ---------------- выпуск ----------------

def _release(out, fx, cfg, dest=None, **kw):
    return pkg.release(out, dest=dest, pins=fx["pins"], cfg=cfg, index=fx["index"], files_base=fx["mirror"], **kw)


def test_release_deterministic(tmp_path, cfg):
    fx = pkg.make_fixture(tmp_path / "fx")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r1", pkg._ns(cfg))
    out = tmp_path / "r1" / "out"
    (out / "casmi-sim-wheels.log").write_text(json.dumps([{"stream_name": "stdout", "data": log}]))
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    rel = _release(out, fx, cfg, dest=a)
    _release(out, fx, cfg, dest=b)
    assert a.read_bytes() == b.read_bytes() and a.read_text() == json.dumps(rel, indent=1, sort_keys=True) + "\n"
    assert set(rel) == {"manifest_sha256", "files"} and rel["manifest_sha256"] == res["manifest_sha256"]
    man = json.loads((out / pkg.MANIFEST).read_text())
    assert rel["files"] == {r: h["sha256"] for r, h in man["files"].items()}
    assert all(rel["files"][f"wheels/{fn}.ice"] == h for fn, h in fx["pins"].items())
    # второй прогон кернела на другом фальшивом PyPI с теми же колёсами — тот же выпуск
    fx2 = pkg.make_fixture(tmp_path / "fx2")
    (ns, _), _ = pkg._quiet(pkg.run_fixture, fx2, tmp_path / "r2", pkg._ns(cfg))
    c = tmp_path / "c.json"
    _release(tmp_path / "r2" / "out", fx2, cfg, dest=c)
    assert c.read_bytes() == a.read_bytes()
    # настоящие пины против фальшивых колёс — выпуска нет
    with pytest.raises(SystemExit, match="sha256 ≠ пину|пины другие"):
        pkg.release(out, dest=None, cfg=cfg, index=fx["index"], files_base=fx["mirror"])
    # выход фальшивого PyPI против настоящего (по умолчанию) — выпуска нет: источник в отчёте не PyPI
    with pytest.raises(SystemExit, match="источник"):
        pkg.release(out, dest=None, pins=fx["pins"], cfg=cfg)


@pytest.mark.parametrize("damage,why", [
    ("licence_byte", "≠ манифесту"), ("bare_whl", "голое"), ("find_target", "нет в манифесте"),
    ("fail_report", "verdict FAIL"), ("log_mismatch", "в логе"), ("pypi_sha", "sha256 PyPI 000"),
    ("file_not_ok", "ok False"), ("url", "ссылка 'https://evil.example"), ("index", "источник"),
    ("kernel", "кернел"), ("report_list", "не объект JSON"), ("report_bad_json", "simwheels_report.json"),
    ("manifest_bad_json", "не JSON"), ("manifest_entry", "не манифест формата 1")])
def test_release_rejects_damaged_output(tmp_path, cfg, damage, why):
    fx = pkg.make_fixture(tmp_path / "fx")
    (ns, res), log = pkg._quiet(pkg.run_fixture, fx, tmp_path / "r", pkg._ns(cfg))
    out = tmp_path / "r" / "out"
    rep = json.loads((out / pkg.REPORT).read_text())
    fn = EINOPS["filename"]
    if damage == "licence_byte":
        p = out / "licenses" / "einops" / "licenses" / "LICENSE"
        p.write_bytes(p.read_bytes() + b" ")
    elif damage == "bare_whl":
        (out / "einops-0.8.2-py3-none-any.whl").write_bytes(b"x")
    elif damage == "find_target":
        (out / "licenses" / "test.parquet").write_bytes(b"x")
    elif damage == "log_mismatch":
        (out / "casmi-sim-wheels.log").write_text("SIMWHEELS VERDICT: PASS n_ok=5/5 manifest=" + "0" * 64)
    elif damage == "report_list":
        (out / pkg.REPORT).write_text("[]")
    elif damage == "report_bad_json":
        (out / pkg.REPORT).write_text("{")
    elif damage == "manifest_bad_json":
        (out / pkg.MANIFEST).write_text("{")
    elif damage == "manifest_entry":
        man = json.loads((out / pkg.MANIFEST).read_text())
        man["files"][f"wheels/{fn}.ice"] = "sha"
        (out / pkg.MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    else:
        if damage == "fail_report":
            rep["verdict"] = "FAIL"
        elif damage == "pypi_sha":
            rep["files"][fn]["pypi_sha256"] = "0" * 64
        elif damage == "file_not_ok":
            rep["files"][fn]["ok"] = False
        elif damage == "url":
            rep["files"][fn]["url"] = f"https://evil.example/packages/x/{fn}"
        elif damage == "index":
            rep["index"] = "https://mirror.example/pypi"
        elif damage == "kernel":
            rep["kernel"] = "other/casmi-sim-wheels"
        (out / pkg.REPORT).write_text(json.dumps(rep))
    dest = tmp_path / "rel.json"
    with pytest.raises(SystemExit, match="не годится") as e:
        _release(out, fx, cfg, dest=dest)
    assert re.search(why, str(e.value)), str(e.value)
    assert not dest.exists()
