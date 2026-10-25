"""Чистая комната GLACIER (WP11 / R9, EXPERIMENTS §40): модули casmi.glft.runner и casmi.glft.spectra (производны от
обёртки casmi26-glacier без лицензии, n-gram аудит 2026-10-25) удалены и не возвращаются — ни в дерево пакета, ни в
импорты, ни в копии пакета, которые сборщики датасетов (casmi-code, casmi-train-code, …) кладут на Kaggle."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "casmi"
DERIVED = ("glft/runner.py", "glft/spectra.py")
# шаблоны собраны по частям, чтобы этот файл сам под них не попадал
_NAMES = r"(runner|spectra)\b"
REF = re.compile(r"casmi\.glft\." + _NAMES + r"|from\s+casmi\.glft\s+import\s+[^\n]*\b" + _NAMES)
REF_REL = re.compile(r"from\s+\." + _NAMES + r"|from\s+\.\s+import\s+[^\n]*\b" + _NAMES)   # внутри casmi/glft
# сборщик копирует пакет целиком: copytree(config.PROJECT_ROOT / "src" / "casmi", …)
COPY_ALL = re.compile(r'copytree\(\s*config\.PROJECT_ROOT\s*/\s*"src"\s*/\s*"casmi"\s*,(?P<rest>[^\n]*\n[^\n]*)')
IGNORE = 'ignore_patterns("__pycache__", "*.pyc"'


def _derived_in(tree: Path) -> list[str]:
    stems = {Path(rel).stem for rel in DERIVED}
    hits = [rel for rel in DERIVED if (tree / rel).exists()]
    cache = tree / "glft" / "__pycache__"
    if cache.is_dir():
        hits += [str(p.relative_to(tree)) for p in cache.iterdir() if p.name.split(".")[0] in stems]
    return hits


def test_derived_modules_are_gone():
    assert [rel for rel in DERIVED if (PKG / rel).exists()] == []
    assert (PKG / "glft" / "score.py").exists() and (PKG / "glr" / "core.py").exists()


def test_no_code_imports_derived_modules():
    me = Path(__file__).resolve()
    bad = []
    for top in ("src", "scripts", "tests", "notebooks"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.suffix not in (".py", ".ipynb") or p.resolve() == me or "vendor" in p.parts:
                continue
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if REF.search(line) or (p.parent.name == "glft" and REF_REL.search(line)):
                    bad.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
    assert bad == []


def test_dataset_builders_copy_no_derived_code(tmp_path):
    builders = {}
    for p in sorted((ROOT / "scripts").glob("*.py")):
        src = p.read_text()
        for m in COPY_ALL.finditer(src):
            builders.setdefault(p.name, []).append(m.group("rest"))
    # сборщики casmi-code (prepare_kaggle.py, его подключает и prepare_kaggle_e006.py) и casmi-train-code — в их числе
    assert {"prepare_kaggle.py", "prepare_kaggle_train.py"} <= set(builders), sorted(builders)
    for name, calls in builders.items():
        src = (ROOT / "scripts" / name).read_text()
        # каждая копия пакета — с ignore (без __pycache__ / *.pyc: в кэше байткода мог остаться скомпилированный модуль)
        assert all("ignore=" in rest for rest in calls), name
        assert IGNORE in src, name
    out = tmp_path / "code" / "casmi"
    shutil.copytree(PKG, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert _derived_in(out) == []
    assert (out / "glft" / "score.py").exists() and (out / "glr" / "api.py").exists()


def test_derived_check_sees_planted_files(tmp_path):
    (tmp_path / "glft" / "__pycache__").mkdir(parents=True)
    (tmp_path / "glft" / "runner.py").write_text("")
    (tmp_path / "glft" / "__pycache__" / "spectra.cpython-312.pyc").write_bytes(b"")
    assert sorted(_derived_in(tmp_path)) == ["glft/__pycache__/spectra.cpython-312.pyc", "glft/runner.py"]
    assert REF.search("from casmi.glft import msp, " + "runner") and REF.search("python -m casmi.glft." + "spectra")
    assert not REF.search("from casmi.glft import score") and not REF.search("gl_" + "runner.py")
    assert REF_REL.search("from ." + "runner import run") and not REF_REL.search("from .score import run")
