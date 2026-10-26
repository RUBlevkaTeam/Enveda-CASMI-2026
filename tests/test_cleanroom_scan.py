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

До задачи T14 (замена эталонов GL_COVERED_CELL, GL_FUSE_REF и ICE_RERANK_REF) известные находки лежат в диапазонах
KNOWN_T14. Они помечаются xfail (strict=False) с номером задачи. Любая другая находка — падение.

Диапазоны KNOWN_T14 не записаны номерами строк: правка выше блока сдвигает его (строка CLEAN_ALLOWED сдвинула
GL_COVERED_CELL с 2097–2157 на 2098–2158). Они берутся из AST: от первой строки присваивания эталона до его последней
строки плюс хвост (3 строки у сборщика, 7 у тестов — как в исходных 2097–2160 и 874–1000 на fae82f6). Текст эталонов
тест не читает и не печатает: только номера строк узлов AST. Проверка диапазонов работает и без переменных окружения.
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
# известные находки до T14 (дизайн §5.2, §5.7): ячейка GL_COVERED_CELL сборщика и эталоны перестановки E006 в тестах;
# файл → (имена присваиваний, хвост строк после последнего)
T14_ANCHORS = {"scripts/prepare_kaggle_e006.py": (("GL_COVERED_CELL",), 3),
               "tests/test_prepare_e006.py": (("GL_FUSE_REF", "ICE_RERANK_REF"), 7)}
N_ICE_AH = 8                # файлов обёртки ICE: два модуля верхнего уровня и 6 файлов shim


def t14_span(rel: str, names: tuple[str, ...], tail: int) -> tuple[int, int] | None:
    """(первая строка, последняя строка + tail) присваиваний names в файле rel по AST; None — их уже нет (после T14)."""
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    spans = [(n.lineno, n.end_lineno) for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    return (min(a for a, _ in spans), max(b for _, b in spans) + tail) if spans else None


KNOWN_T14 = {rel: span for rel, (names, tail) in T14_ANCHORS.items() if (span := t14_span(rel, names, tail))}

needs_scan = pytest.mark.skipif(not all(os.environ.get(k) for k in ENV),
                                reason="скан чистой комнаты: нужны переменные окружения " + ", ".join(ENV))


def _in_t14(v: dict) -> bool:
    """Находка целиком внутри известного диапазона T14 (ячейки ноутбуков туда не входят)."""
    rng = KNOWN_T14.get(v["file"])
    return v.get("cell") is None and rng is not None and rng[0] <= v["lines"][0] and v["lines"][1] <= rng[1]


def _where(v: dict) -> str:
    cell = f"#cell{v['cell']}" if v.get("cell") is not None else ""
    return f"{v['file']}{cell}:{v['lines'][0]}-{v['lines'][1]} (прогон {v['run_len']} ток.)"


def test_known_t14_ranges_follow_the_blocks():
    """Диапазоны KNOWN_T14 — по AST: присваивание и его хвост целиком внутри файла, по одному на каждое имя-якорь; пока
    T14 не выполнена, оба файла в KNOWN_T14 (после T14 — пустой словарь и xfail-находок нет)."""
    assert set(KNOWN_T14) == set(T14_ANCHORS), "T14 выполнена? тогда убрать якоря и xfail"
    for rel, (a, b) in KNOWN_T14.items():
        names, tail = T14_ANCHORS[rel]
        n_lines = len((ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert 1 <= a < b <= n_lines and b - tail - a >= 30, (rel, a, b)
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        starts = sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))
        assert len(starts) == len(names) and starts[0] == a, (rel, starts)


@pytest.fixture(scope="module")
def scan(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("cleanroom_scan") / "scan.json"
    py = shutil.which("python3") or sys.executable
    expect = [f"{f}:{a}-{b}" for f, (a, b) in KNOWN_T14.items()]
    cmd = [py, "-I", os.environ["CASMI_SCAN_SCRIPT"], "--repo", str(ROOT), "--scan-repo",
           "--gl-ahmed", os.environ["CASMI_GL_AH"], "--ice-ahmed", os.environ["CASMI_ICE_AH"],
           "--json", str(out), "--expect", *expect]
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
def test_no_new_violations(scan):
    """Вне известных диапазонов T14 общих с обёртками прогонов ≥ 40 токенов нет."""
    new = [v for v in scan["violations"] if not _in_t14(v)]
    assert not new, "новые нарушения чистой комнаты: " + "; ".join(_where(v) for v in new)
    assert scan["returncode"] == 0


@needs_scan
def test_known_t14_findings(scan, request):
    """Известные находки до T14 — xfail с номером задачи; после T14 их нет, и тест проходит."""
    t14 = [v for v in scan["violations"] if _in_t14(v)]
    if t14:
        request.applymarker(pytest.mark.xfail(
            reason="T14: эталоны GL/ICE в строках ещё не заменены: " + "; ".join(_where(v) for v in t14),
            strict=False))
    assert not t14, "T14: " + "; ".join(_where(v) for v in t14)
