"""Охранный скан чистой комнаты (WP11; docs/icr-design.md §5.7, К2-H2): весь репозиторий против обеих обёрток ahmed —
casmi26-glacier и casmi26-iceberg.

Скан — n-gram метод грязной стороны (затравки K = 20; нарушение — общий с обёрткой прогон ≥ 40 токенов вне белого
списка). Сканируются src, scripts, tests, notebooks: файлы .py, кодовые ячейки .ipynb и код внутри строковых литералов
(ячейки ноутбука и эталоны живут в строках сборщиков и тестов). Каталоги vendor и MIT-корпус не сканируются. Белый
список дизайна §5.7 (src/casmi/e1/*, glr/kernels.py, CLI glr/api.py:344-359, pip-контракт prepare_kaggle_bcsim.py) —
внутри скрипта скана.

Скрипт скана и обёртки лежат вне репозитория, на грязной стороне. Поэтому тест работает, только если заданы переменные
окружения CASMI_SCAN_SCRIPT (путь к ngram_audit.py), CASMI_GL_AH и CASMI_ICE_AH (каталоги обёрток GL и ICE); иначе skip.
Скрипт запускается подпроцессом `python3 -I` в режиме --scan-repo и читает обёртки только как текст. В этом файле нет ни
строки обёрток: только пути, номера строк и длины прогонов.

Задача T14 (docs/icr-design.md) выполнена: ячейка GL_COVERED_CELL сборщика написана заново чистой стороной по
поведенческой спецификации (арифметика casmi.glr.fuse), эталонные тексты GL_FUSE_REF и ICE_RERANK_REF удалены из
tests/test_prepare_e006.py (оракулы — casmi.glr.fuse / casmi.icr.fuse и записанные векторы tests/fixtures/t14). Известных
находок больше нет: любая находка — падение, xfail и --expect не используются. Блок GL_COVERED_CELL ищется по AST; его
границы в тесте — только номера строк узла, текст не печатается.
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV = ("CASMI_SCAN_SCRIPT", "CASMI_GL_AH", "CASMI_ICE_AH")
# T14 выполнена: эталонных присваиваний в тестах нет, ячейка covered-only сборщика — новая (прежний текст — только хэш)
T14_GONE = {"tests/test_prepare_e006.py": ("GL_FUSE_REF", "ICE_RERANK_REF")}
T14_CELL = ("scripts/prepare_kaggle_e006.py", "GL_COVERED_CELL")
N_ICE_AH = 8                # файлов обёртки ICE: два модуля верхнего уровня и 6 файлов shim


def assign_span(rel: str, names: tuple[str, ...]) -> tuple[int, int] | None:
    """(первая строка, последняя строка) присваиваний names в файле rel по AST; None — их нет."""
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    spans = [(n.lineno, n.end_lineno) for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    return (min(a for a, _ in spans), max(b for _, b in spans)) if spans else None


needs_scan = pytest.mark.skipif(not all(os.environ.get(k) for k in ENV),
                                reason="скан чистой комнаты: нужны переменные окружения " + ", ".join(ENV))


def _where(v: dict) -> str:
    cell = f"#cell{v['cell']}" if v.get("cell") is not None else ""
    return f"{v['file']}{cell}:{v['lines'][0]}-{v['lines'][1]} (прогон {v['run_len']} ток.)"


def test_t14_blocks_replaced():
    """После T14: присваиваний GL_FUSE_REF / ICE_RERANK_REF нет, и ни один тест не импортирует эти имена; ячейка
    GL_COVERED_CELL есть, и это не прежний текст (сравнение по sha256 из сборщика)."""
    import hashlib
    for rel, names in T14_GONE.items():
        assert assign_span(rel, names) is None, rel
    for f in sorted((ROOT / "tests").glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert not imported & {"GL_FUSE_REF", "ICE_RERANK_REF"}, f.name
    rel, name = T14_CELL
    assert assign_span(rel, (name,)) is not None
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    vals = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and t.id in (name, "GLC_CELL_OLD_SHA256")}
    assert hashlib.sha256(vals[name].encode("utf-8")).hexdigest() != vals["GLC_CELL_OLD_SHA256"]


@pytest.fixture(scope="module")
def scan(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("cleanroom_scan") / "scan.json"
    py = shutil.which("python3") or sys.executable
    cmd = [py, "-I", os.environ["CASMI_SCAN_SCRIPT"], "--repo", str(ROOT), "--scan-repo",
           "--gl-ahmed", os.environ["CASMI_GL_AH"], "--ice-ahmed", os.environ["CASMI_ICE_AH"],
           "--json", str(out)]
    # cwd — временный каталог: не корень репозитория и не каталог обёртки
    proc = subprocess.run(cmd, cwd=out.parent, capture_output=True, text=True, timeout=900)
    assert proc.returncode in (0, 1) and out.exists(), (proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:])
    rep = json.loads(out.read_text(encoding="utf-8"))
    rep["returncode"] = proc.returncode
    return rep


@needs_scan
def test_scan_is_complete(scan):
    """Скан прошёл по репозиторию целиком: обе обёртки, все файлы разобраны, контроль кода в строках сработал."""
    assert len(scan["wrappers"]["ice"]) == N_ICE_AH
    assert len(scan["wrappers"]["gl"]) >= 3
    assert scan["files_scanned"] >= 100 and scan["tokens_scanned"] > 100_000
    assert scan["lex_errors"] == []
    assert scan["min_run"] == 40 and scan["k"] == 20


@needs_scan
def test_no_violations(scan):
    """Общих с обёртками прогонов ≥ 40 токенов нет нигде (белый список — внутри скрипта скана)."""
    assert not scan["violations"], "нарушения чистой комнаты: " + "; ".join(_where(v) for v in scan["violations"])
    assert scan["returncode"] == 0


@needs_scan
def test_t14_cell_clean(scan):
    """Ячейка covered-only сборщика (T14) — без находок: ни одна находка не задевает строки присваивания
    GL_COVERED_CELL."""
    rel, name = T14_CELL
    a, b = assign_span(rel, (name,))
    hit = [v for v in scan["violations"] if v["file"] == rel and v.get("cell") is None
           and v["lines"][0] <= b and a <= v["lines"][1]]
    assert not hit, "T14: " + "; ".join(_where(v) for v in hit)
