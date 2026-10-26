"""Охранные тесты чистой комнаты раннера ICEBERG (WP11; docs/icr-design.md §1.2, §5.5, §5.7).

- В дереве пакета src/casmi/icr (симлинки _glr и vendor — по их именам, как они лягут в датасет casmi-icr) нет файла
  ice_runner.py (имя раннера обёртки; наш — icr_runner.py, дизайн §1.3), нет fuse.py под каталогом shim, нет имён из
  FORBIDDEN сборщика scripts/prepare_kaggle_glr.py (цели find() ноутбука) и нет колёс .whl; то же для байткода в
  __pycache__.
- Тесты icr и код пакета не ссылаются на два эталонных текста из tests/test_prepare_e006.py (дизайн §5.2: их читать
  нельзя) и не импортируют этот модуль. Имена констант здесь собраны по частям, чтобы файл сам под проверку не попадал.
- n-gram аудит (§5.5) — только если заданы ICR_AUDIT_SCRIPT (скрипт аудита грязной стороны) и ICR_AUDIT_AH (каталог
  обёртки ICE): подпроцесс `python3 -I` с cwd во временном каталоге, ожидается код 0 (PASS). Иначе skip. Скрипт и
  обёртка лежат вне репозитория; этот файл их не читает.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / "src" / "casmi" / "icr"
GLR_BUILDER = ROOT / "scripts" / "prepare_kaggle_glr.py"
RUNNER_AH = "ice_" + "runner.py"                      # раннер обёртки
SHIM_DIR, SHIM_FUSE = "shim", "fuse.py"               # модуль fuse под shim обёртки
REF_NAMES = ("GL_" + "FUSE_REF", "ICE_" + "RERANK_REF")    # эталонные тексты tests/test_prepare_e006.py
E006_TESTS = "test_prepare_" + "e006"
AUDIT_ENV = ("ICR_AUDIT_SCRIPT", "ICR_AUDIT_AH")


def forbidden_names() -> set[str]:
    """FORBIDDEN сборщика casmi-glr — литерал множества, берётся из AST (модуль сборщика не исполняется)."""
    tree = ast.parse(GLR_BUILDER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FORBIDDEN" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise AssertionError(f"нет FORBIDDEN в {GLR_BUILDER}")


def tree_names(top: Path) -> list[str]:
    """Все файлы под top (относительные пути posix), включая симлинки на файлы и содержимое каталогов-симлинков."""
    out = []
    for cur, dirs, files in os.walk(top, followlinks=True):
        dirs.sort()
        out += sorted(Path(cur, f).relative_to(top).as_posix() for f in files)
    return out


def name_violations(top: Path, forbidden: set[str]) -> list[str]:
    """Имена, которых в дереве icr (и в датасете casmi-icr) быть не должно; байткод — по имени модуля."""
    bad = []
    for rel in tree_names(top):
        parts = rel.split("/")
        name = parts[-1]
        if "__pycache__" in parts[:-1]:
            name = name.split(".")[0] + ".py"          # fuse.cpython-312.pyc → fuse.py
        if name == RUNNER_AH:
            bad.append(f"{rel}: раннер обёртки")
        elif name == SHIM_FUSE and SHIM_DIR in parts[:-1]:
            bad.append(f"{rel}: fuse под {SHIM_DIR}")
        elif name in forbidden:
            bad.append(f"{rel}: имя из FORBIDDEN")
        elif ".whl" in parts[-1]:
            bad.append(f"{rel}: колесо")
    return bad


def text_violations(paths) -> list[str]:
    """Упоминания эталонных текстов e006 и импорт модуля этих тестов."""
    imp = re.compile(r"^\s*(from\s+(tests\.)?" + E006_TESTS + r"\b|import\s+[^\n]*\b" + E006_TESTS + r"\b)", re.M)
    bad = []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        where = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
        bad += [f"{where}: {name}" for name in REF_NAMES if name in text]
        if imp.search(text):
            bad.append(f"{where}: импорт {E006_TESTS}")
    return bad


def icr_sources() -> list[Path]:
    tests = sorted((ROOT / "tests").glob("test_icr_*.py")) + sorted((ROOT / "tests").glob("test_prepare_icr*.py"))
    code = sorted(p for p in ICR.rglob("*.py") if "vendor" not in p.relative_to(ICR).parts)
    return tests + code


# ------------------------------------------------------------------------------------------------- проверки ----
def test_forbidden_list_is_read():
    names = forbidden_names()
    assert RUNNER_AH in names and len(names) >= 5


def test_icr_tree_names():
    names = tree_names(ICR)
    assert "facade.py" in names and "core.py" in names and "_glr/api.py" in names
    assert any(n.startswith("vendor/ms_pred/") for n in names)                 # симлинки вендора видны
    assert name_violations(ICR, forbidden_names()) == []


def test_icr_tests_do_not_use_e006_reference_texts():
    files = icr_sources()
    me = Path(__file__).resolve()
    assert me in [p.resolve() for p in files] and len(files) >= 12
    assert text_violations(files) == []


def test_checks_see_planted_names_and_texts(tmp_path):
    for rel in ("a/" + RUNNER_AH, f"x/{SHIM_DIR}/{SHIM_FUSE}", "fuse.py", "vendor/MANIFEST.json",
                "__pycache__/" + RUNNER_AH.replace(".py", ".cpython-312.pyc"), "w/rdkit-1.whl.ice"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")
    bad = name_violations(tmp_path, {"MANIFEST.json"})
    assert sorted(b.split(":")[0] for b in bad) == sorted(
        ["a/" + RUNNER_AH, f"x/{SHIM_DIR}/{SHIM_FUSE}", "vendor/MANIFEST.json",
         "__pycache__/" + RUNNER_AH.replace(".py", ".cpython-312.pyc"), "w/rdkit-1.whl.ice"])
    probe = tmp_path / "probe.py"
    probe.write_text(f"x = {REF_NAMES[1]}\nfrom {E006_TESTS} import y\n", encoding="utf-8")
    assert len(text_violations([probe])) == 2
    probe.write_text(f"import os, {E006_TESTS} as t\n", encoding="utf-8")
    assert len(text_violations([probe])) == 1


@pytest.mark.skipif(not all(os.environ.get(k) for k in AUDIT_ENV),
                    reason="n-gram аудит icr: нужны переменные окружения " + ", ".join(AUDIT_ENV))
def test_ngram_audit_passes(tmp_path):
    """n-gram аудит грязной стороны (K = 20, серия ≥ 40 токенов): пакет icr и _glr против обёртки ICE — PASS."""
    py = shutil.which("python3") or sys.executable
    out_md, out_json = tmp_path / "r.md", tmp_path / "r.json"
    cmd = [py, "-I", os.environ["ICR_AUDIT_SCRIPT"], "--repo", str(ROOT), "--ahmed", os.environ["ICR_AUDIT_AH"],
           "--out", str(out_md), "--json", str(out_json)]
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, (proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:])
