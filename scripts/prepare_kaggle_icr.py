"""Свой раннер ICEBERG (WP11, docs/icr-design.md §1.2, §1.3, §6, §7): приватный датасет кода <user>/casmi-icr и
replay-кернел <user>/casmi-icr-replay.

Публикация — приватная (datasets create без --public, kernels push с is_private); сделать публичным — только по согласию.

  dataset — artifacts/kaggle/casmi_icr/: папка casmi_icr/ и рядом dataset-metadata.json (приватный, id <user>/casmi-icr).
            В casmi_icr/: icr_facade.py (= src/casmi/icr/facade.py; ноутбук копирует его в <ICE_PKG>/icr_runner.py),
            icr/ (пакет src/casmi/icr без facade.py: симлинки _glr/* и vendor/** разыменованы, без __pycache__ / *.pyc и
            тестов), LICENSE (MIT, команда — тот же текст, что у casmi-glr), NOTICE.md (происхождение: чистая комната;
            вендор ms-pred 708148c2 под MIT с таблицей sha256; _glr — наши MIT-модули casmi-glr и MIT-ядра
            ahmedberatozer), icr_manifest.json {"format": 1, "files": {rel: {"sha256", "bytes"}}} (sort_keys, без дат).
            Одна папка: --dir-mode zip упаковывает её в casmi_icr.zip, Kaggle распаковывает плоско (как casmi-glr), пути
            манифеста — от его папки.
            check_names: ни одного имени из FORBIDDEN (prepare_kaggle_glr.py), ни одного .whl, ни одного компонента пути,
            который ноутбук c16h ищет find()/find_all()/glob по всем входам (AST-скан
            prepare_kaggle_simwheels.find_targets — тот же, без копии; сравнение fnmatch без учёта регистра).
            --release пишет снимок в scripts/icr_release.json {manifest_sha256, facade_sha256, n_files, bytes} (пины
            сборщика e006 --own-ice, без дат); tests/test_prepare_icr.py сверяет его со свежей сборкой.
  replay  — artifacts/kaggle/icr_replay/: script-кернел <user>/casmi-icr-replay — T4, образ GOOD_IMAGE, без интернета;
            стадии S0–S7 и D дизайна §7 (что сравнивает каждая — в докстринге run.py ниже). Входы: датасеты
            <user>/casmi-icr, <user>/casmi-glr, соревнование; кернелы <user>/casmi-iceberg-ckpt, <user>/casmi-sim-wheels,
            <user>/casmi-glacier-ckpt (чекпойнт GLACIER для S4), эталонные коммиты шести классов ICE (c16h, c13, c14,
            m11, m12, m14), c15 и m13 для N1, bench-m7h и pseudo (m6) для S5/S6. casmi26-iceberg — только с --s7 (S7:
            эталонный раннер чёрным ящиком). Сборщик встраивает в run.py: цели find() ноутбука c16h, glb_core.py /
            glb_driver.py из c16h (sha как в ноутбуке), код сборки n1_in из ноутбуков c16h / c13 / c15 / m13 (AST-срез
            ячейки N1: функции n1_* и операторы от _n1_items_all до _n1_run), пины выпусков casmi-icr / casmi-glr /
            casmi-sim-wheels и чекпойнтов.

  python scripts/prepare_kaggle_icr.py dataset --user kratosyan [--release]
  kaggle datasets create -p artifacts/kaggle/casmi_icr --dir-mode zip      # далее: datasets version -m ... --dir-mode zip
  python scripts/prepare_kaggle_icr.py replay --user kratosyan [--s7] [--s6 auto|synthetic] [--s5 SLUG ...]
  kaggle kernels push -p artifacts/kaggle/icr_replay                       # публикация — по согласию пользователя
"""
from __future__ import annotations

import argparse
import ast
import builtins
import fnmatch
import hashlib
import json
import pprint
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_kaggle_glr import CKPT_KERNEL as GLCKPT_KERNEL  # noqa: E402
from prepare_kaggle_glr import FORBIDDEN, GOOD_IMAGE, LICENSE, n1_sources, sha256  # noqa: E402
from prepare_kaggle_glr import RELEASE as GLR_RELEASE  # noqa: E402
from prepare_kaggle_glr import SLUG as GLR_SLUG  # noqa: E402
from prepare_kaggle_simwheels import C16H_NB, _cell_sources, find_targets  # noqa: E402
from prepare_kaggle_simwheels import RELEASE as SIMWHEELS_RELEASE  # noqa: E402
from prepare_kaggle_simwheels import SERVICE as _SIMWHEELS_SERVICE  # noqa: E402,F401
from prepare_kaggle_simwheels import SLUG as SIMWHEELS_SLUG  # noqa: E402

SRC = ROOT / "src" / "casmi" / "icr"
GLR_SRC = ROOT / "src" / "casmi" / "glr"
KAGGLE = ROOT / "artifacts" / "kaggle"
RELEASE = ROOT / "scripts" / "icr_release.json"
SLUG = "casmi-icr"
PACK = "casmi_icr"                  # единственная папка датасета (zip → плоская распаковка на Kaggle)
TOP = KAGGLE / "casmi_icr"          # artifacts/kaggle/casmi_icr/{casmi_icr/, dataset-metadata.json}
MANIFEST = "icr_manifest.json"
FACADE = "icr_facade.py"
REPLAY_SLUG = "casmi-icr-replay"
REPLAY_DIR = KAGGLE / "icr_replay"
ICECKPT_KERNEL = "casmi-iceberg-ckpt"          # = SLUG scripts/prepare_kaggle_iceckpt.py (наш экспорт ICEBERG)
ICEBERG_DS = "ahmedberatozer/casmi26-iceberg"            # только --s7: эталонный раннер чёрным ящиком
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
OWNER = "kratosyan"         # владелец кернелов чекпойнта и колёс в NOTICE.md (не от --user, как у casmi-glr)
SKIP = {"__pycache__", ".pytest_cache", "tests", "conftest.py"}
MS_PRED_COMMIT = "708148c2a8eb0c32120644436fefd2fe90cd2214"
# эталонные коммиты: класс → (слаг кернела, папка сборки в artifacts/kaggle); E006_LINE tests/test_prepare_e006.py
REF_KERNELS = {
    "c16h": ("casmi26-e006-c16h", "e006_c16h_kernel"),
    "c13": ("casmi26-e006-c13", "e006_c13_kernel"),
    "c14": ("casmi26-e006-c14", "e006_c14_kernel"),
    "m11": ("casmi26-clean-m11", "clean_m11_kernel"),
    "m12": ("casmi26-clean-m12", "clean_m12_kernel"),
    "m14": ("casmi26-clean-m14", "clean_m14_kernel"),
    "c15": ("casmi26-e006-c15", "e006_c15_kernel"),
    "m13": ("casmi26-clean-m13", "clean_m13_kernel"),
}
ICE_CLASSES = ("c16h", "c13", "c14", "m11", "m12", "m14")     # шесть классов ICE (спец. §0, §9.1)
N1_CLASSES = ("c16h", "c13", "c15", "m13")                    # = N1_REFS prepare_kaggle_glr.py (c16 → c16h)
S2_CLASSES = ICE_CLASSES + ("c15", "m13")                     # у всех восьми есть ice_in / gl_in
# S5 (и кандидаты входа S6): выходы прогонов на всём наборе (IS_RERUN — тест подменён), если в них есть ice_work
S5_KERNELS = {"bench-m7h": "casmi26-bench-m7h", "clean-m6-pseudo": "casmi26-clean-m6-pseudo"}
# файлы c16h из «Цели» дизайна (полные sha — выход кернела c16h, сверено с префиксами дизайна)
EXPECT_C16H = {
    "ice_work/ice_in.json": "7821a2954bd8e16c0a4683976926a27b143ef3809d771b19132736997b2b3bb1",
    "ice_work/ice_out.json": "8120233fe36dbc2f67a2cd539c9d7421423dee1dcc77ad54d0a2022c9bb83324",
    "gl_work/gl_in.json": "cc0d37dccb765bcc7dd8e5f3c7214398eafcaa2bea6835e52b0f964a67b2ed63",
    "gl_work/gl_out.json": "d0d5d6a5b9f30781ce902a7fcbac6b1eb735d894240a5d206c8e677b92417fd5",
    "n1_work/n1_in.json": "81308f3d3b2208b700f6035b33cdb43d78b29a84c896e94dfe814725228df6f8",
    "n1_work/n1_out.json": "2c9f6d5d49d64394cfcdd02651ffa5189c80d622459db71800e1438ec82ed2ae",
}
# окружение эталона (дизайн §7 S0; meta c16h): RDKit из site, numba и torch образа, процессор
REF_ENV = {"rdkit": "2025.03.6", "numba": "0.60.0", "torch": "2.10.0+cu128", "cpu": "@ 2.00GHz", "capability": "AVX512"}
VISIBLE_SIG = "654e030e4173780e945252b4a5adf70b"            # md5 отсортированных spectrum_id видимого теста (яч. 11:5)
REF_RUNNER_PREFIX = "dc0d5d1e"          # sha256 раннера эталона c16h (дизайн §7 S5), только префикс
# код N1 ноутбука (яч. 25 c16h): AST-срез для S2 — функции, константы и операторы try от N1_FROM до N1_TO включительно
N1_FUNCS = ("n1_ice_finite", "n1_complement", "n1_gap_guard", "n1_select", "n1_synthetic_te", "n1_check_proxies")
N1_CONSTS = ("N1_ARM", "N1_COMPLEMENT", "N1_GAP_GUARD")
N1_FROM, N1_TO = "_n1_items_all", "_n1_run"
N1_FREE = {"ice_fuse", "te", "cands", "IS_RERUN", "N1K", "ICE_SCORES", "np", "pd", "math"}   # имена из run.py


def _ns_literals(path: Path) -> dict:
    """Модуль из одних литералов (icr/pins.py) → {имя: значение} без импорта пакета."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


# ---------------- датасет casmi-icr ----------------

def _literal(path: Path, name: str):
    """Значение литерального присваивания name уровня модуля (без импорта модуля)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{path}: нет литерала {name}")


def pip_preseed() -> list[str]:
    """Флаги pip site ноутбука (_claw_preseed_site): PIP_INSTALL glr.api (спец. §2.1) и -q после install — PIP_INSTALL
    по своему комментарию = эти флаги без -q; на установленные файлы -q не влияет."""
    flags = list(_literal(GLR_SRC / "api.py", "PIP_INSTALL"))
    return flags[:1] + ["-q"] + flags[1:]


def _skip(p: Path) -> bool:
    n = p.name
    return (n in SKIP or p.suffix in (".pyc", ".pyo") or (n.startswith("test_") and n.endswith(".py"))
            or n.endswith("_test.py"))


def _copy_tree(src: Path, dst: Path) -> None:
    """Разыменованная копия (симлинки _glr/* и vendor/** → обычные файлы), без кэшей, .pyc и тестов."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if _skip(p):
            continue
        q = dst / p.name
        if p.is_dir():
            _copy_tree(p.resolve(), q)
        else:
            shutil.copyfile(p.resolve(), q)


def dataset_files(d: Path) -> dict[str, dict]:
    files = {}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d).as_posix()
        if p.is_file() and rel not in (MANIFEST, "dataset-metadata.json"):
            files[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    return files


def scan_targets(nb: Path = C16H_NB) -> list[str]:
    """Базовые имена (шаблоны fnmatch), которые ноутбук c16h ищет по всем входам: AST-скан
    prepare_kaggle_simwheels.find_targets; нет ноутбука или скан неполон — SystemExit."""
    if not Path(nb).exists():
        raise SystemExit(f"нет ноутбука {nb}: цели find() не построить (сначала собрать e006 c16h)")
    ft = find_targets(nb)
    if ft["unresolved"]:
        raise SystemExit(f"{nb}: скан не разрешил имя или папку поиска — цели find() неполны:\n  "
                         + "\n  ".join(ft["unresolved"]))
    return ft["global"]


def name_problems(rels, targets) -> list[str]:
    """Имена, которые ноутбук мог бы подобрать сам: каждый компонент пути (без учёта регистра) — не цель
    find()/glob() ноутбука (fnmatch), не FORBIDDEN; нигде нет .whl. → список проблем (пусто — чисто)."""
    low_t = [t.lower() for t in targets]
    low_f = {f.lower() for f in FORBIDDEN}
    bad = []
    for rel in sorted(set(rels)):
        for c in rel.split("/"):
            lc = c.lower()
            hit = [t for t in low_t if fnmatch.fnmatchcase(lc, t)]
            if hit:
                bad.append(f"{rel}: '{c}' — цель find()/glob() ноутбука c16h {hit[:3]}")
            if lc in low_f:
                bad.append(f"{rel}: '{c}' — FORBIDDEN")
            if ".whl" in lc:
                bad.append(f"{rel}: '{c}' — колесо (.whl)")
    return bad


def check_names(files, targets) -> None:
    bad = name_problems(list(files), targets)
    if bad:
        raise SystemExit("casmi-icr: имена из целей find() ноутбука / FORBIDDEN / колёса:\n  " + "\n  ".join(bad))


def _table(files: dict, prefix: str, skip=()) -> list[str]:
    rows = ["| file | sha256 | bytes |", "|---|---|---|"]
    for rel in sorted(r for r in files if r.startswith(prefix) and r[len(prefix):] not in skip):
        rows.append(f"| `{rel[len(prefix):]}` | `{files[rel]['sha256']}` | {files[rel]['bytes']} |")
    return rows


def _vendor_notice_rows(path: Path) -> dict[str, tuple[str, int]]:
    """Таблица icr/vendor/NOTICE.md: путь → (sha256, байт)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0].startswith("`") and len(cells[1].strip("`")) == 64 and cells[2].isdigit():
            out[cells[0].strip("`")] = (cells[1].strip("`"), int(cells[2]))
    return out


def notice_text(files: dict, pins: dict) -> str:
    glr = sorted(r[len("icr/_glr/"):] for r in files if r.startswith("icr/_glr/"))
    lines = [
        "# casmi-icr — notices",
        "",
        "Own ICEBERG runner of team RUBlevka (CASMI 2026): a clean-room re-implementation of the runner interface used by",
        "our submission notebooks. It was written from a behavioural specification (docs/icr-spec.md, docs/icr-design.md",
        "in our repository), the official ms-pred code and the notebook cells that call the runner; the wrapper code of",
        "the ahmedberatozer/casmi26-iceberg dataset is neither copied nor included. Our code: MIT (LICENSE).",
        "",
        f"Layout: {FACADE} (the notebook copies it to <ICE_PKG>/icr_runner.py), icr/ (the package, loaded by path under",
        f"a private name), {MANIFEST} (sha256 and size of every other file).",
        "",
        "Third-party code included:",
        "- icr/vendor/ms_pred — the ICEBERG inference closure of coleygroup/ms-pred, commit",
        f"  {MS_PRED_COMMIT}, MIT (icr/vendor/LICENSE-ms-pred, Copyright (c) 2023 Samuel",
        "  Goldman); files unchanged, sha256 below and in icr/vendor/NOTICE.md.",
        "- icr/_glr — unchanged modules of our casmi-glr runner (MIT, team RUBlevka):",
        "  " + ", ".join(glr) + ".",
        "  icr/_glr/kernels.py — spectral kernels copied from the casmi package of Ahmed Berat Özer, MIT licence",
        "  (icr/_glr/LICENSE-MIT-ahmedberatozer.txt).",
        "",
        "Not included: model weights and site wheels. ckpt/gen.pt and ckpt/inten.pt come from our kernel",
        f"{OWNER}/{ICECKPT_KERNEL} (export of the official ms-pred MassSpecGym msg_all ICEBERG checkpoints, tensors and",
        "hyper-parameters unchanged), pinned in icr/pins.py:",
        f"gen {pins['ICR_GEN_SHA256']},",
        f"inten {pins['ICR_INTEN_SHA256']}.",
        "The site wheels (rdkit 2025.3.6 BSD-3-Clause; pytorch_lightning, torchmetrics, lightning_utilities Apache-2.0;",
        f"einops MIT) come unchanged from PyPI via our kernel {OWNER}/{SIMWHEELS_SLUG}.",
        "",
        f"## icr/vendor — ms-pred {MS_PRED_COMMIT[:8]} (MIT)",
        "",
        *_table(files, "icr/vendor/", skip=("NOTICE.md",)),
        "",
        "## icr/_glr — casmi-glr modules (MIT)",
        "",
        *_table(files, "icr/_glr/"),
        "",
    ]
    return "\n".join(lines)


def build_dataset(user: str, out: Path | None = None, release: bool = False, targets: list[str] | None = None,
                  src: Path = SRC) -> Path:
    """→ папка датасета (top): top/casmi_icr/** и top/dataset-metadata.json. targets=None — скан ноутбука c16h."""
    targets = scan_targets() if targets is None else list(targets)
    top = Path(out) if out else TOP
    shutil.rmtree(top, ignore_errors=True)
    d = top / PACK
    (d / "icr").mkdir(parents=True)
    for p in sorted(Path(src).iterdir()):
        if _skip(p) or p.name == "facade.py":
            continue
        if p.is_dir():
            _copy_tree(p.resolve(), d / "icr" / p.name)
        else:
            shutil.copyfile(p.resolve(), d / "icr" / p.name)
    for need in ("api.py", "core.py", "fuse.py", "selfcheck.py", "pins.py", "_glr/api.py", "_glr/kernels.py",
                 "_glr/LICENSE-MIT-ahmedberatozer.txt", "vendor/LICENSE-ms-pred", "vendor/NOTICE.md",
                 "vendor/ms_pred/iceberg/joint_model.py"):
        if not (d / "icr" / need).is_file():
            raise SystemExit(f"casmi-icr: нет icr/{need} (симлинки src/casmi/icr/_glr и vendor?)")
    shutil.copyfile(Path(src) / "facade.py", d / FACADE)
    (d / "LICENSE").write_text(LICENSE)
    files = dataset_files(d)
    # таблица вендора NOTICE.md пакета = файлы датасета (иначе датасет и его описание расходятся)
    rows = _vendor_notice_rows(d / "icr" / "vendor" / "NOTICE.md")
    got = {r[len("icr/vendor/"):]: (h["sha256"], h["bytes"]) for r, h in files.items()
           if r.startswith("icr/vendor/") and r != "icr/vendor/NOTICE.md"}
    if rows != got:
        raise SystemExit(f"casmi-icr: таблица icr/vendor/NOTICE.md не совпадает с файлами вендора: "
                         f"{sorted(set(rows.items()) ^ set(got.items()))[:5]}")
    (d / "NOTICE.md").write_text(notice_text(files, _ns_literals(Path(src) / "pins.py")))
    files = dataset_files(d)
    check_names(files, targets)
    man = {"format": 1, "files": files}
    (d / MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    meta = {"title": SLUG, "id": f"{user}/{SLUG}", "isPrivate": True, "licenses": [{"name": "other"}],
            "description": "CASMI 2026 (team RUBlevka): own ICEBERG runner — clean-room implementation of the runner "
                           "interface of our submission notebooks (MIT, see LICENSE and NOTICE.md); bundles the ms-pred "
                           "ICEBERG inference code (MIT) and MIT spectral kernels of Ahmed Berat Özer. No model "
                           "weights, no wheels."}
    (top / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    if release:
        RELEASE.write_text(json.dumps(release_info(d), indent=1) + "\n")
    return top


def release_info(d: Path) -> dict:
    """Снимок выпуска по папке датасета: {manifest_sha256, facade_sha256, n_files, bytes} (без дат)."""
    files = json.loads((d / MANIFEST).read_text())["files"]
    return {"manifest_sha256": sha256(d / MANIFEST), "facade_sha256": files[FACADE]["sha256"], "n_files": len(files),
            "bytes": sum(f["bytes"] for f in files.values())}


# ---------------- код N1 ноутбуков (для S2) ----------------

def _assigned(node: ast.AST) -> set[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
    return {x.id for t in targets if t is not None for x in ast.walk(t) if isinstance(x, ast.Name)}


def _free_names(tree: ast.Module) -> set[str]:
    """Имена, которые программа читает, но нигде не связывает (с запасом: любое связывание в любой области)."""
    bound, loads = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (loads if isinstance(n.ctx, ast.Load) else bound).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return loads - bound - set(dir(builtins))


def n1_program(nb: Path) -> str:
    """Код сборки n1_in ноутбука nb (коммит, IS_RERUN = False) → текст программы для exec в run.py.

    Ячейка с def n1_select; из неё: присваивания N1_CONSTS, функции N1_FUNCS и операторы того try, где присваивается
    _n1_items_all, от этого присваивания до присваивания _n1_run включительно (n1_select, синтетика n1x с проверками
    коммита, страж gap до драйвера). Свободные имена — только N1_FREE (их даёт run.py). Ячейки с блоком GL covered
    не разбираются и не печатаются."""
    cells = [s for s in _cell_sources(nb) if "def n1_select" in s]
    if len(cells) != 1:
        raise SystemExit(f"{nb.name}: ячеек с def n1_select — {len(cells)}, нужна одна")
    if "_gc_z" in cells[0]:
        raise SystemExit(f"{nb.name}: в ячейке N1 есть блок GL covered — срез не строится")
    tree = ast.parse(cells[0])
    consts = [n for n in tree.body if isinstance(n, ast.Assign) and _assigned(n) & set(N1_CONSTS)]
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in N1_FUNCS}
    lost = sorted((set(N1_FUNCS) - set(defs)) | (set(N1_CONSTS) - set().union(*map(_assigned, consts))))
    tries = [n for n in tree.body if isinstance(n, ast.Try)
             and any(isinstance(s, ast.Assign) and N1_FROM in _assigned(s) for s in n.body)]
    if lost or len(tries) != 1:
        raise SystemExit(f"{nb.name}: срез N1 не построен (нет {lost}, try с {N1_FROM}: {len(tries)})")
    body = tries[0].body
    i = next(k for k, s in enumerate(body) if isinstance(s, ast.Assign) and N1_FROM in _assigned(s))
    j = next((k for k in range(i, len(body)) if isinstance(body[k], ast.Assign) and N1_TO in _assigned(body[k])), None)
    if j is None:
        raise SystemExit(f"{nb.name}: нет присваивания {N1_TO} после {N1_FROM}")
    prog = ast.Module(body=consts + [defs[f] for f in N1_FUNCS] + body[i:j + 1], type_ignores=[])
    text = ast.unparse(prog) + "\n"
    free = _free_names(ast.parse(text)) - N1_FREE
    if free:
        raise SystemExit(f"{nb.name}: срез N1 читает имена, которых run.py не даёт: {sorted(free)}")
    compile(text, f"n1_{nb.stem}", "exec")
    return text


def n1_programs(classes=N1_CLASSES) -> tuple[dict[str, str], dict[str, str]]:
    """→ ({sha256 программы: текст}, {класс: sha256}); класс без собранного ноутбука пропускается (S2 — NODATA)."""
    progs, of = {}, {}
    for cls in classes:
        nb = KAGGLE / REF_KERNELS[cls][1] / f"{REF_KERNELS[cls][0]}.ipynb"
        if not nb.exists():
            continue
        text = n1_program(nb)
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        progs[h], of[cls] = text, h
    return progs, of


# ---------------- replay-кернел ----------------

# Код кернела (без .format: фигурные скобки как есть; __CONFIG__ — словарь сборки). Уровень модуля — только stdlib;
# pandas / numpy — внутри S2 / S6. Наш раннер и glr — подпроцессами через fuse.run_ice / fuse.run_gl датасетов.
REPLAY = r'''"""casmi-icr replay (scripts/prepare_kaggle_icr.py; docs/icr-design.md §7, шаг V3): наш раннер ICEBERG
casmi-icr на входах эталонных прогонов ноутбука, сравнение побайтно.

Каждая стадия изолирована: исключение → стадия FAIL с короткой причиной, остальные идут дальше. Отчёт —
/kaggle/working/icr_replay_report.json (переписывается после каждой стадии), последняя строка лога —
«ICR REPLAY VERDICT: PASS|FAIL S0=… S1=… S2=… S3=… S4=… S5=… S6=… S7=…» (не запущенная стадия — SKIP или NODATA;
S5 без подтверждённого раннера эталона — INCONCLUSIVE).
Всё рабочее — в /tmp (site, пакеты, прогоны, трассы); в выходе кернела только отчёт.

  S0  окружение и инвентарь: casmi-icr / casmi-glr — все файлы по манифестам, версии = выпускам сборщика; чекпойнты
      ICEBERG = пинам icr; колёса casmi-sim-wheels = манифесту и пинам; раскладка ICE_PKG (/tmp/icr_pkg: icr_runner.py,
      icr, ckpt/gen.pt, ckpt/inten.pt, wheels) и GL_PKG (/tmp/glr_pkg) как в ноутбуке; site — как _claw_preseed_site
      (яч. 25:26-55); sha эталонных файлов (c16h — против пинов «Цели» дизайна); версии rdkit (site) / numba / torch,
      cpu_model, torch_cpu_capability, GPU; icr.selfcheck('cuda') подпроцессом; имена файлов всех входов против
      целей find() ноутбука c16h, FORBIDDEN и голых *.whl (ворота — новые входы c16i: casmi-icr, casmi-iceberg-ckpt,
      casmi-sim-wheels); есть ли ice_work в выходах bench / pseudo и записан ли там sha раннера.
  S1  наш run_ice (icr/fuse.py датасета) на ice_in шести классов (c16h, c13, c14, m11, m12, m14) в окружении ноутбука
      (PYTHONHASHSEED=0 — яч. 2:5, NUMBA_CACHE_DIR — яч. 8:16, budget 300 — яч. 11:16, --any-rdkit), режимы PL:
      настоящий (по умолчанию) и --icr-stub-pl. Ворота: ice_out.json побайтно, meta = эталону по ключам
      status…device, n_unsupported = 0, max_mem_gb ≤ 1.10 × эталон, pred_per_s ≥ 0.95 × эталон.
  S2  (CPU) входы заново: дымовое подмножество теста (первые 12 molecule_id, как коммит, яч. 11), кандидаты из ice_in
      каждого класса → наш build_ice_input → ice_in побайтно; gl_items (яч. 25:142-143) → gl_in побайтно; n1_in —
      встроенный код N1 ноутбука класса (n1_select, синтетика n1x, страж gap по эталонному ice_out) на нашем
      build_ice_input(covered_only=False) и glb_core (sha как в ноутбуке).
  S3  повтор c16h в свежем процессе (тёплый маркер site): ice_out побайтно (= эталон и = S1), маркер не переписан.
  S4  glr run_gl на gl_in c16h и драйвер N1 (glb_driver.py) на n1_in c16h / c13 / c15 / m13 на НАШЕМ site (колёса
      casmi-sim-wheels): gl_out = эталону (d0d5d6a5…), n1_out побайтно.
  S5  только если S0 нашёл ice_work в выходах bench-m7h / pseudo (и эталон там status ok): наш раннер на их ice_in;
      проверки: ice_out побайтно, n_pred_fail и n_bad_smiles как у эталона, n_unsupported = 0, pred/s ≥ 0.95 × эталон
      (между сессиями; при провале скорости — один повтор, если хватает времени). В ворота входят только источники с
      записанным sha раннера эталона c16h (provenance 'match', дизайн §7: «и sha раннера тот же»). Обычно он не записан
      (provenance 'unknown'): тогда результат остаётся в отчёте, стадия — INCONCLUSIVE, и вердикт от неё не зависит.
  S6  масштаб, budget 5400: весь видимый тест. Готового ice_in видимого теста нет ни в одном выходе (коммит считает 12
      молекул, полный ice_in пишет только скрытый прогон), поэтому порядок: (1) смонтированный ice_in ровно с
      molecule_id видимого теста; (2) самый большой полный ice_in из выходов (bench / pseudo; если S5 его уже
      посчитал — его прогон); (3) синтетика: все 400 молекул видимого теста (наш build_ice_input, covered_only) и до
      s6_cands структур train [M+H]+ с ближайшей нейтральной массой. Ворота: status ok, n_unsupported = 0,
      n_pred_fail = 0, прогноз на 400 молекул ≤ 1.05 × оценка эталона (4100 с). Прогноз — по НАШЕМУ времени на этом
      входе (t_load + остальное × 400 / n_mols); отношение скоростей к эталону — только если эталон считал тот же вход
      тем же раннером (источник S5 с provenance 'match'); отношение к pred/s коммита c16h — для сведения.
  S7  только --s7: эталонный раннер (casmi26-iceberg, смонтирован только для этого) и наш — чёрными ящиками,
      подпроцессами с argv ноутбука (спец. §1.1) на входе S6; site эталона — как _claw_preseed_site из его колёс.
      Ворота: ice_out побайтно, pred/s наш ≥ 0.95 × эталон в этой сессии. Вывод эталона не печатается и не
      сохраняется (только код возврата и длина); при расхождении — только ключи (molecule_id | SMILES) и счётчики.
  D   только при FAIL S1 / S3 / S5 / S7: повтор с --icr-vendor-ggc и --icr-stub-pl, трасса батчей (размеры по условиям,
      max_memory_allocated на батч) и карта расхождений по батчам.
"""
import fnmatch, glob, hashlib, importlib.util, json, math, os, platform, re, shutil, subprocess, sys, time, traceback

CFG = __CONFIG__
INPUT = os.environ.get("ICR_REPLAY_INPUT", "/kaggle/input")
OUT = os.environ.get("ICR_REPLAY_OUT", "/kaggle/working")
WORK = os.environ.get("ICR_REPLAY_WORK", "/tmp/icr_replay")
ICE_PKG = os.environ.get("ICR_REPLAY_ICE_PKG", "/tmp/icr_pkg")   # = ICE_PKG c16i (дизайн §1.3)
GL_PKG = os.environ.get("ICR_REPLAY_GL_PKG", "/tmp/glr_pkg")     # = GL_PKG c16h (яч. 25:127)
SITE = os.path.join(WORK, "ice_site")             # ноутбук: /kaggle/working/ice_site (путь на биты не влияет)
SITE_REF = os.path.join(WORK, "ice_site_ref")                     # S7: site эталона из его колёс
NUMBA_CACHE = os.path.join(OUT, "numba_cache")    # = NUMBA_CACHE_DIR ноутбука (яч. 8:15-16); удаляется в конце
REPORT = "icr_replay_report.json"
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")
META_EQ = ("status", "n_mols", "n_mols_scored", "n_mols_covered", "n_cands", "n_scored", "errors", "rdkit", "torch",
           "device")
META_SHOW = META_EQ + ("t_load", "n_pred", "n_pred_fail", "t_pred", "n_bad_smiles", "pred_per_s", "max_mem_gb",
                       "seconds")
PROV = ("runner", "gen_sha256", "inten_sha256", "numba", "llvmlite", "cpu_model", "torch_cpu_capability", "pl", "ggc",
        "dgl", "torch_scatter", "n_unsupported")
REF_FILES = ("ice_work/ice_in.json", "ice_work/ice_out.json", "ice_work/ice_out.json.meta.json", "gl_work/gl_in.json",
             "gl_work/gl_out.json", "gl_work/gl_out.json.meta.json", "n1_work/n1_in.json", "n1_work/n1_out.json",
             "n1_work/n1_out.json.meta.json")
PROTON = 1.007276
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823, "[M+K]+": 38.963158,
                "[M-H]-": -PROTON, "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402}
T0 = time.time()
CTX = {}                    # окружение S0: пакеты, модули fuse, эталоны, входы S5 / S6
RES = {"cfg": {k: v for k, v in CFG.items() if k not in ("n1_src", "n1_prog")}, "stages": {}}


class Skip(Exception):
    """Стадия не выполнялась: status — SKIP или NODATA."""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def cut(x, n=300):
    s = str(x)
    return s if len(s) <= n else s[:n] + "…"


def left():
    return CFG["max_hours"] * 3600.0 - (time.time() - T0)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_report():
    try:
        os.makedirs(OUT, exist_ok=True)
        tmp = os.path.join(OUT, REPORT + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, os.path.join(OUT, REPORT))
    except Exception as e:
        log("отчёт не записан:", repr(e))


# ---------- поиск по входам ----------

_INDEX = []


def walk(top, depth=40):
    """Обход с переходом по симлинкам каталогов (как '**' у glob) → (каталог, подкаталоги, файлы), имена по порядку.
    Защита от петель: каталог, чей настоящий путь уже есть среди предков, не обходится."""
    def rec(cur, anc, left):
        try:
            entries = sorted(os.scandir(cur), key=lambda e: e.name)
        except OSError:
            return
        subs = [e for e in entries if e.is_dir()]
        yield cur, [e.name for e in subs], [e.name for e in entries if not e.is_dir()]
        if left <= 0:
            return
        for e in subs:
            real = os.path.realpath(e.path)
            if real not in anc:
                yield from rec(e.path, anc | {real}, left - 1)
    yield from rec(top, {os.path.realpath(top)}, depth)


def index(refresh=False):
    """Все файлы под INPUT (пути относительно INPUT, '/'); строится один раз."""
    if refresh or not _INDEX:
        _INDEX.clear()
        for cur, dirs, names in walk(INPUT):
            rel = os.path.relpath(cur, INPUT).replace(os.sep, "/")
            _INDEX.extend(n if rel == "." else f"{rel}/{n}" for n in sorted(names))
    return _INDEX


def glob_rx(pattern):
    """Шаблон find() ноутбука (glob('/kaggle/input/**/<pattern>', recursive=True)) → regex по путям индекса."""
    out = "(?:.*/)?"
    parts = pattern.split("/")
    for k, p in enumerate(parts):
        if p == "**":
            out += "(?:[^/]+/)*"
            continue
        out += "".join("[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch) for ch in p)
        if k < len(parts) - 1:
            out += "/"
    return re.compile(out + r"\Z")


def find_all(pattern):
    rx = glob_rx(pattern)
    return [os.path.join(INPUT, p) for p in sorted((p for p in index() if rx.match(p)), key=lambda p: (len(p), p))]


def find(pattern):
    hits = find_all(pattern)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def mount_roots():
    """Слаг входа → его каталог (компонент пути с именем слага на глубине ≤ 4; соревнование — без учёта регистра)."""
    want = {s.lower(): s for s in CFG["all_slugs"]}
    roots = {}
    for p in index():
        comps = p.split("/")[:-1]
        for k, c in enumerate(comps[:4]):
            s = want.get(c.lower())
            if s and s not in roots:
                roots[s] = os.path.join(INPUT, *comps[:k + 1])
    return roots


def name_hits(root):
    """Имена под root, которые ноутбук c16h мог бы подобрать (цели find() — fnmatch без учёта регистра), FORBIDDEN и
    голые *.whl → список 'путь: причина'."""
    targets = [t.lower() for t in CFG["find_targets"]]
    forb = {f.lower() for f in CFG["forbidden"]}
    hits = set()
    for cur, dirs, names in walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(cur, n), root).replace(os.sep, "/")
            for c in rel.split("/"):
                lc = c.lower()
                why = [t for t in targets if fnmatch.fnmatchcase(lc, t)]
                if why:
                    hits.add(f"{rel}: цель find() {why[:2]}")
                if lc in forb:
                    hits.add(f"{rel}: FORBIDDEN")
                if lc.endswith(".whl"):
                    hits.add(f"{rel}: голое .whl")
    return sorted(hits)


def ref_dirs(slug):
    """Выход кернела slug → {'ice' | 'gl' | 'n1': каталог с *_in.json}."""
    got = {}
    for kind, f in (("ice", "ice_work/ice_in.json"), ("gl", "gl_work/gl_in.json"), ("n1", "n1_work/n1_in.json")):
        hits = find_all(f"{slug}/**/{f}")
        if hits:
            got[kind] = os.path.dirname(hits[0])
    return got


def test_parquet(name="test.parquet"):
    """Файл соревнования (не копия из выхода какого-нибудь кернела)."""
    hits = find_all(name)
    comp = [h for h in hits if CFG["competition"].lower() in h.lower()]
    if not (comp or hits):
        raise FileNotFoundError(name)
    return (comp or hits)[0]


def load_by_path(name, path, pkg_dir=None):
    kw = {"submodule_search_locations": [pkg_dir]} if pkg_dir else {}
    spec = importlib.util.spec_from_file_location(name, path, **kw)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ---------- окружение (S0) ----------

def check_manifest(man):
    d = os.path.dirname(man)
    files = read_json(man)["files"]
    bad = [r for r, h in sorted(files.items())
           if not os.path.isfile(os.path.join(d, r)) or sha256(os.path.join(d, r)) != h["sha256"]]
    return d, files, bad


def relink(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def simulator_rdkit_wheel(pkg):
    """= simulator_rdkit_wheel ноутбука (яч. 8:59-72): RDKit 2025.3.6 под этот интерпретатор, сначала из пакета."""
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*")))
    external = sorted(find_all("rdkit-2025.3.6-*.whl"))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix(".ice")
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == "2025.3.6" and compatible.intersection(tags):
            return path
    raise FileNotFoundError(f"RDKit 2025.3.6 под этот интерпретатор: {bundled + external}")


def preseed_site(pkg, site):
    """Site с тем же результатом, что у _claw_preseed_site ноутбука (спец. §2.1): установлены колёса <pkg>/wheels без
    rdkit и RDKit 2025.3.6 под этот интерпретатор (simulator_rdkit_wheel), флаги pip — CFG['pip_preseed']; маркер
    .ice_site_ok — базовые имена ВСЕХ колёс <pkg>/wheels (по полному пути, суффикс .ice сохранён) через '\n' без
    завершающего перевода строки — так раннер видит site готовым. Каталог site пересоздаётся."""
    wheel_dir = os.path.join(pkg, "wheels")
    listing = sorted(p for pat in ("*.whl.ice", "*.whl") for p in glob.glob(os.path.join(wheel_dir, pat)))
    rdkit_whl = simulator_rdkit_wheel(pkg)
    chosen = [p for p in listing if not os.path.basename(p).lower().startswith("rdkit")]
    chosen.append(rdkit_whl)
    staging = os.path.join(site, ".wheels")
    staged = [os.path.join(staging, os.path.basename(p).removesuffix(".ice")) for p in chosen]
    shutil.rmtree(site, ignore_errors=True)
    os.makedirs(staging)
    for src, dst in zip(chosen, staged):
        shutil.copyfile(src, dst)
    proc = subprocess.run([sys.executable, "-m", "pip", *CFG["pip_preseed"], "--target", site, *staged], text=True,
                          stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"site: pip rc {proc.returncode}: " + (proc.stdout or "")[-600:])
    shutil.rmtree(staging, ignore_errors=True)
    names = [os.path.basename(p) for p in listing]
    with open(os.path.join(site, ".ice_site_ok"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(names))
    return {"site": site, "wheels": names, "rdkit_wheel": os.path.basename(rdkit_whl)}


def setup(st):
    """Пакеты по манифестам и пинам, раскладка ICE_PKG / GL_PKG, site, модули fuse ноутбука."""
    man = find(f"{CFG['icr_slug']}/**/icr_manifest.json")
    d, files, bad = check_manifest(man)
    if bad:
        raise RuntimeError(f"casmi-icr: файлы не совпадают с манифестом: {bad[:5]}")
    icr = {"dir": d, "manifest_sha256": sha256(man), "n_files": len(files),
           "facade_sha256": files["icr_facade.py"]["sha256"], "bytes": sum(h["bytes"] for h in files.values())}
    rel = CFG.get("icr_release") or {}
    icr["release_match"] = {k: icr[k] == rel[k] for k in ("manifest_sha256", "facade_sha256", "n_files", "bytes")
                            if k in rel}
    st["icr"] = icr
    if not all(icr["release_match"].values()):
        raise RuntimeError(f"casmi-icr не той версии: {icr['manifest_sha256']} ≠ выпуск {rel.get('manifest_sha256')}")
    CTX["ice_fuse"] = load_by_path("icr_fuse", os.path.join(d, "icr", "fuse.py"))     # S2 нужен только он
    CTX["icr_dir"] = d
    ck = {}
    for name in ("gen", "inten"):
        p = find(f"{CFG['ckpt_slug']}/**/ckpt/{name}.pt")
        ck[name] = {"path": p, "sha256": sha256(p), "bytes": os.path.getsize(p)}
        if ck[name]["sha256"] != CFG["ckpt_sha256"][name]:
            raise RuntimeError(f"чекпойнт {name}: sha256 {ck[name]['sha256']} ≠ пин icr")
    st["ckpt"] = ck
    wman = find(f"{CFG['wheels_slug']}/**/simwheels_manifest.json")
    wd_root, wfiles, wbad = check_manifest(wman)
    whl = {r: h["sha256"] for r, h in wfiles.items() if r.startswith("wheels/")}
    st["wheels"] = {"manifest_sha256": sha256(wman), "wheels": sorted(whl), "bad": wbad}
    if wbad or (CFG.get("wheels_manifest_sha256") and st["wheels"]["manifest_sha256"] != CFG["wheels_manifest_sha256"]):
        raise RuntimeError(f"casmi-sim-wheels: манифест или файлы не те: {wbad[:5]}")
    pins = CFG.get("wheels_pins") or {}
    if pins and {r: h for r, h in whl.items()} != {r: h for r, h in pins.items() if r.startswith("wheels/")}:
        raise RuntimeError("casmi-sim-wheels: колёса не равны пинам simwheels_release.json")
    shutil.rmtree(ICE_PKG, ignore_errors=True)
    os.makedirs(os.path.join(ICE_PKG, "ckpt"))
    shutil.copyfile(os.path.join(d, "icr_facade.py"), os.path.join(ICE_PKG, "icr_runner.py"))
    relink(os.path.join(d, "icr"), os.path.join(ICE_PKG, "icr"))
    for name in ("gen", "inten"):
        relink(ck[name]["path"], os.path.join(ICE_PKG, "ckpt", f"{name}.pt"))
    relink(os.path.join(wd_root, "wheels"), os.path.join(ICE_PKG, "wheels"))
    gman = find(f"{CFG['glr_slug']}/**/glr_manifest.json")
    gd, gfiles, gbad = check_manifest(gman)
    st["glr"] = {"dir": gd, "manifest_sha256": sha256(gman), "n_files": len(gfiles)}
    if gbad or (CFG.get("glr_manifest_sha256") and st["glr"]["manifest_sha256"] != CFG["glr_manifest_sha256"]):
        raise RuntimeError(f"casmi-glr не той версии или файлы не те: {gbad[:5]}")
    gck = find(f"{CFG['glckpt_slug']}/**/ckpt/glacier.pt")
    shutil.rmtree(GL_PKG, ignore_errors=True)
    os.makedirs(os.path.join(GL_PKG, "ckpt"))
    shutil.copyfile(os.path.join(gd, "glr_facade.py"), os.path.join(GL_PKG, "gl_runner.py"))
    relink(os.path.join(gd, "glr"), os.path.join(GL_PKG, "glr"))
    relink(gck, os.path.join(GL_PKG, "ckpt", "glacier.pt"))
    st["site"] = preseed_site(ICE_PKG, SITE)
    CTX["gl_fuse"] = load_by_path("glr_fuse", os.path.join(gd, "glr", "fuse.py"))
    CTX.update(glr_dir=gd, ready=True)


def env_info():
    code = ("import json\n"
            "def v(m):\n"
            "    try:\n"
            "        mod = __import__(m); return getattr(mod, '__version__', '?')\n"
            "    except Exception as e:\n"
            "        return 'absent: ' + type(e).__name__\n"
            "print(json.dumps({m: v(m) for m in ('numpy', 'numba', 'llvmlite', 'torch', 'rdkit', 'pytorch_lightning', "
            "'torchmetrics', 'einops', 'pandas', 'pyarrow', 'scipy')}))\n")
    def run(env=None):
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, timeout=600)
        return json.loads(r.stdout.strip() or "{}")
    base = run()
    with_site = run(dict(os.environ, PYTHONPATH=SITE))
    cap = subprocess.run([sys.executable, "-B", "-c", "import torch; print(torch.backends.cpu.get_cpu_capability())"],
                         capture_output=True, text=True, timeout=600).stdout.strip()
    cpu = ""
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        gpu = repr(e)
    ref = CFG["ref_env"]
    info = {"python": platform.python_version(), "base": base, "site": with_site, "cpu_model": cpu,
            "torch_cpu_capability": cap, "gpu": gpu}
    info["checks"] = {"rdkit_site": with_site.get("rdkit") == ref["rdkit"], "numba": base.get("numba") == ref["numba"],
                      "torch": base.get("torch") == ref["torch"]}
    info["isa_match"] = ref["cpu"] in cpu and cap == ref["capability"]
    return info


def run_selfcheck():
    icr_dir = os.path.join(ICE_PKG, "icr")
    code = ("import importlib.util, json, sys\n"
            f"d = {icr_dir!r}\n"
            "spec = importlib.util.spec_from_file_location('_icr_pkg', d + '/__init__.py',\n"
            "                                              submodule_search_locations=[d])\n"
            "sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(sys.modules['_icr_pkg'])\n"
            "from _icr_pkg.selfcheck import selfcheck\n"
            f"print('ICR-SELFCHECK ' + json.dumps(selfcheck('cuda', site={SITE!r}), ensure_ascii=False))\n")
    r = subprocess.run([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       errors="replace", timeout=3600)
    line = [l for l in (r.stdout or "").splitlines() if l.startswith("ICR-SELFCHECK ")]
    if not line:
        return {"ok": False, "rc": r.returncode, "tail": (r.stdout or "")[-1500:]}
    res = json.loads(line[-1][len("ICR-SELFCHECK "):])
    res["rc"] = r.returncode
    return res


def provenance(root):
    """Записан ли в выходе кернела sha раннера эталона (префикс дизайна): 'match' или 'unknown'."""
    rx = re.compile(CFG["ref_runner_prefix"] + "[0-9a-f]{56}")
    for cur, dirs, names in walk(root):
        for n in names:
            p = os.path.join(cur, n)
            if not n.endswith((".json", ".log", ".txt", ".md")) or n.endswith(("_in.json", "_out.json")):
                continue
            try:
                if os.path.getsize(p) <= 5 << 20 and rx.search(open(p, encoding="utf-8", errors="replace").read()):
                    return "match"
            except OSError:
                pass
    return "unknown"


def home_cache():
    root = os.path.expanduser("~/.cache")
    out = set()
    for cur, dirs, names in os.walk(root):
        out.update(os.path.join(cur, n) for n in names)
    return out


def stage_s0(st):
    fails = []

    def part(name, fn, gate=True):
        try:
            st[name] = fn()
            return st[name]
        except Exception as e:
            st[name] = {"error": cut(f"{type(e).__name__}: {e}"), "traceback": traceback.format_exc()[-1500:]}
            if gate:
                fails.append(name)
            return None

    roots = part("roots", mount_roots, gate=False) or {}
    CTX["home_cache"] = home_cache()
    sub = {}
    try:
        setup(sub)
    except Exception as e:
        fails.append("setup")
        sub["error"] = cut(f"{type(e).__name__}: {e}")
        sub["traceback"] = traceback.format_exc()[-1500:]
    st["setup"] = sub

    def inventory():
        inv, refs, bad = {}, {}, []
        for cls, slug in CFG["ref_kernels"].items():
            refs[cls] = ref_dirs(slug)
            rec = {}
            for rel in REF_FILES:
                kind = rel.split("_", 1)[0]
                d = refs[cls].get(kind)
                p = os.path.join(d, os.path.basename(rel)) if d else None
                if p and os.path.isfile(p):
                    rec[rel] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
            inv[cls] = rec
        for rel, h in CFG["expect"].get("c16h", {}).items():
            if inv.get("c16h", {}).get(rel, {}).get("sha256") != h:
                bad.append(rel)
        CTX["refs"] = refs
        CTX["ice_inputs"] = sorted(set(find_all("ice_work/ice_in.json")))
        if bad:
            raise RuntimeError(f"эталон c16h не той версии (или не смонтирован): {bad}")
        return {"files": inv, "c16h_expect": "ok", "ice_inputs": [os.path.relpath(p, INPUT) for p in CTX["ice_inputs"]]}

    part("inventory", inventory)
    env = part("env", env_info)
    if env:
        CTX["isa_match"] = env["isa_match"]
        if not all(env["checks"].values()):
            fails.append("env")
    if CTX.get("ready"):
        sc = part("selfcheck", run_selfcheck)
        if not (sc or {}).get("ok"):
            fails.append("selfcheck")
            if sc:
                st["selfcheck_failed"] = sorted(k for k, v in (sc.get("checks") or {}).items() if not v.get("ok"))

    def names():
        out = {"gate": {}, "info": {}}
        for slug, root in sorted(roots.items()):
            hits = name_hits(root)
            grp = "gate" if slug in CFG["gate_inputs"] else "info"
            out[grp][slug] = {"n_hits": len(hits), "hits": hits[:10]}
        missing = [s for s in CFG["gate_inputs"] if s not in roots]
        out["gate_missing"] = missing
        if missing or any(v["n_hits"] for v in out["gate"].values()):
            hits = [(s, v["hits"][:3]) for s, v in out["gate"].items() if v["n_hits"]]
            raise RuntimeError(f"имена входов c16i: {hits}; не смонтированы: {missing}")
        return out

    part("names", names)

    def s5_data():
        found = {}
        for name, slug in sorted(CFG["s5_kernels"].items()):
            rec = {"slug": slug, "mounted": slug in roots}
            d = ref_dirs(slug).get("ice") if rec["mounted"] else None
            if d and all(os.path.isfile(os.path.join(d, f)) for f in ("ice_in.json", "ice_out.json",
                                                                     "ice_out.json.meta.json")):
                items = read_json(os.path.join(d, "ice_in.json"))
                meta = read_json(os.path.join(d, "ice_out.json.meta.json"))
                rec.update(ice_dir=d, n_mols=len(items), n_cands=sum(len(it.get("cands") or []) for it in items),
                           meta={k: meta.get(k) for k in META_SHOW}, runner=provenance(roots[slug]))
                del items
            found[name] = rec
        CTX["s5"] = found
        return found

    part("s5_data", s5_data, gate=False)
    if CFG["s7"]:
        def ref_runner():
            p = find(f"{CFG['iceberg_slug']}/**/ice_runner.py")
            h = sha256(p)
            CTX["ref_runner"] = p
            return {"sha256": h, "is_c16h_runner": h.startswith(CFG["ref_runner_prefix"])}
        part("ref_runner", ref_runner, gate=False)
    if fails:
        return "FAIL", f"не прошли: {fails}"
    return "PASS", "окружение, инвентарь, selfcheck, имена"


# ---------- запуск нашего раннера ----------

def runner_log(x):
    if isinstance(x, str):
        log("   runner:", x[-600:].replace("\n", "\n            "))
    else:
        log("   meta:", x)


def need_ready():
    if not CTX.get("ready"):
        raise RuntimeError("нет окружения: S0 setup не прошёл")


def run_ours(tag, fin_src, extra, budget, trace=None):
    """Наш раннер на копии fin_src: через fuse.run_ice датасета (argv ноутбука) или, при trace, через трассировщик
    (то же argv, фасад по пути) → {wd, fin, fout, in_sha, out_sha, meta, seconds}."""
    wd = os.path.join(WORK, tag)
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    t = time.time()
    fin, fout = os.path.join(wd, "ice_in.json"), os.path.join(wd, "ice_out.json")
    if trace is None:
        items = read_json(fin_src)
        CTX["ice_fuse"].run_ice(ICE_PKG, items, workdir=wd, device="cuda", budget_s=budget, site=SITE,
                                extra_args=list(extra), log=runner_log)
        del items
    else:
        shutil.copyfile(fin_src, fin)
        cmd = [sys.executable, trace_script(), ICE_PKG, fin, fout, "--device", "cuda", "--budget", str(float(budget)),
               "--site", SITE] + list(extra)
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                           timeout=budget + 600 if budget > 0 else None, env=dict(os.environ, ICR_TRACE=trace))
        log("   traced runner:", (r.stdout or "")[-400:])
    meta = read_json(fout + ".meta.json") if os.path.isfile(fout + ".meta.json") else {}
    return {"tag": tag, "wd": wd, "fin": fin, "fout": fout, "in_sha": sha256(fin) if os.path.isfile(fin) else None,
            "out_sha": sha256(fout) if os.path.isfile(fout) else None, "meta": meta,
            "seconds": round(time.time() - t, 1)}


def pairs(d):
    return [(k, pairs(v) if isinstance(v, dict) else v) for k, v in d.items()]


def ice_diff(ours, ref, limit=20):
    """out.json против эталона: счётчики и до limit ключей 'molecule_id|SMILES' (значения не выводятся); limit=None —
    все ключи (для карты по батчам)."""
    n = n_diff = nulls = 0
    maxd, keys = 0.0, []
    for m, d in ref.items():
        o = ours.get(m) if isinstance(ours, dict) else None
        o = o if isinstance(o, dict) else {}
        for s, v in d.items():
            n += 1
            w = o.get(s, "<absent>")
            if w == v:
                continue
            n_diff += 1
            if (v is None) != (w is None):
                nulls += 1
            elif isinstance(v, (int, float)) and isinstance(w, (int, float)):
                maxd = max(maxd, abs(w - v))
            if limit is None or len(keys) < limit:
                keys.append(f"{m}|{s}")
    extra = [m for m in (ours or {}) if m not in ref]
    return {"n": n, "n_diff": n_diff, "nulls_mismatch": nulls, "max_abs": maxd, "extra_mols": len(extra),
            "order_equal": pairs(ours or {}) == pairs(ref), "keys": keys}


def judge_ice(r, ref_dir, speed=True, ratio_mem=None, ratio_speed=None):
    """Наш прогон r против эталона в ref_dir (ice_in.json, ice_out.json, его meta) — ворота S1 / S3 / S5."""
    ref_meta = read_json(os.path.join(ref_dir, "ice_out.json.meta.json"))
    ref_out = os.path.join(ref_dir, "ice_out.json")
    m = r["meta"]
    c = {"byte_equal": r["out_sha"] is not None and r["out_sha"] == sha256(ref_out),
         "in_equal": r["in_sha"] == sha256(os.path.join(ref_dir, "ice_in.json")), "out_sha": r["out_sha"],
         "meta_equal": {k: m.get(k) == ref_meta.get(k) for k in META_EQ if k in ref_meta},
         "n_unsupported": m.get("n_unsupported"), "seconds": r["seconds"]}
    mem, rmem = m.get("max_mem_gb"), ref_meta.get("max_mem_gb")
    sp, rsp = m.get("pred_per_s"), ref_meta.get("pred_per_s")
    c["mem_ratio"] = round(mem / rmem, 3) if mem is not None and rmem else None
    c["speed_ratio"] = round(sp / rsp, 3) if sp is not None and rsp else None
    c["mem_ok"] = c["mem_ratio"] is not None and c["mem_ratio"] <= (ratio_mem or CFG["mem_ratio"])
    c["speed_ok"] = c["speed_ratio"] is not None and c["speed_ratio"] >= (ratio_speed or CFG["speed_ratio"])
    c["meta"] = {k: m.get(k) for k in META_SHOW + PROV}
    c["ref_meta"] = {k: ref_meta.get(k) for k in META_SHOW}
    if not c["byte_equal"]:
        c["diff"] = ice_diff(read_json(r["fout"]) if os.path.isfile(r["fout"]) else {}, read_json(ref_out))
    c["pass"] = bool(c["byte_equal"] and c["in_equal"] and all(c["meta_equal"].values()) and c["n_unsupported"] == 0
                     and c["mem_ok"] and (c["speed_ok"] or not speed))
    return c


def short(c):
    return {k: c.get(k) for k in ("pass", "byte_equal", "in_equal", "n_unsupported", "mem_ratio", "speed_ratio")} | {
        "meta_diff": [k for k, v in (c.get("meta_equal") or {}).items() if not v],
        "n_diff": (c.get("diff") or {}).get("n_diff")}


# ---------- S1–S4 ----------

def stage_s1(st):
    need_ready()
    if left() < 1800:
        raise Skip("SKIP", "мало времени")
    rows, sha = {}, {}
    for cls in CFG["ice_classes"]:
        d = CTX["refs"].get(cls, {}).get("ice")
        for mode in CFG["pl_modes"]:
            key = f"{cls}/{mode}"
            if not d:
                rows[key] = {"pass": False, "status": "NODATA"}
                continue
            extra = ["--any-rdkit"] + (["--icr-stub-pl"] if mode == "stub" else [])
            r = run_ours(f"s1_{cls}_{mode}", os.path.join(d, "ice_in.json"), extra, CFG["s1_budget"])
            rows[key] = c = judge_ice(r, d)
            sha[key] = r["out_sha"]
            log("S1", key, short(c))
            st["rows"] = rows
            save_report()
    CTX["s1_sha"] = sha
    st["rows"] = rows
    bad = [k for k, c in rows.items() if not c.get("pass")]
    if bad:
        why = f"не прошли {bad}"
        if not CTX.get("isa_match", True):
            why += " (ISA не как у эталона — неубедительно, повтор на AVX512)"
        return "FAIL", why
    return "PASS", f"{len(rows)} прогонов: ice_out побайтно, meta, память, скорость"


def smoke_te(st):
    import pandas as pd
    comp = test_parquet()
    ids = pd.read_parquet(comp, columns=["molecule_id", "spectrum_id"])
    sig = hashlib.md5(",".join(sorted(ids.spectrum_id.astype(str))).encode()).hexdigest()
    full = pd.read_parquet(comp)
    keep = sorted(full.molecule_id.unique())[:CFG["smoke_n"]]
    sm = os.path.join(WORK, "smoke_comp")
    os.makedirs(sm, exist_ok=True)
    full[full.molecule_id.isin(keep)].to_parquet(os.path.join(sm, "test.parquet"))
    te = pd.read_parquet(os.path.join(sm, "test.parquet"))
    st.update(test=os.path.relpath(comp, INPUT), sig=sig, sig_visible=sig == CFG["visible_sig"],
              smoke_mids=[str(x) for x in keep])
    CTX["test_mids"] = sorted(str(x) for x in full.molecule_id.unique())
    return te


def n1_core():
    """glb_core.py / glb_driver.py ноутбука (sha как в ноутбуке) → WORK/n1; модуль glb_core."""
    d = os.path.join(WORK, "n1")
    os.makedirs(d, exist_ok=True)
    for fn, src in CFG["n1_src"].items():
        if hashlib.sha256(src.encode("utf-8")).hexdigest() != CFG["n1_sha"][fn]:
            raise RuntimeError(f"{fn}: sha не совпадает с ноутбуком")
        with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
            f.write(src)
    if "glb_core" not in CTX:
        CTX["glb_core"] = load_by_path("glb_core", os.path.join(d, "glb_core.py"))
    return d


def stage_s2(st):
    if "ice_fuse" not in CTX or "refs" not in CTX:      # CPU: нужны только fuse датасета casmi-icr и эталоны
        raise RuntimeError("нет casmi-icr или инвентаря эталонов (S0)")
    import numpy as np
    import pandas as pd
    te = smoke_te(st)
    fuse = CTX["ice_fuse"]
    n1_core()
    rows, bad = {}, []
    for cls in CFG["s2_classes"]:
        refd = CTX["refs"].get(cls, {})
        row = rows[cls] = {}
        if "ice" not in refd:
            row["ice_in"] = "NODATA"
            if cls in CFG["ice_classes"]:
                bad.append(f"{cls}/ice_in")
            continue
        with open(os.path.join(refd["ice"], "ice_in.json"), "rb") as f:
            raw = f.read()
        ref_items = json.loads(raw)
        cands = {it["mid"]: it["cands"] for it in ref_items}
        items = fuse.build_ice_input(te, cands)
        row["ice_in"] = json.dumps(items).encode() == raw
        if not row["ice_in"]:
            row["ice_in_diff"] = [it["mid"] for it, rf in zip(items, ref_items) if it != rf][:12]
            bad.append(f"{cls}/ice_in")
        if "gl" in refd:
            gl_items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == "[M+H]+"]) for it in items]
            gl_items = [it for it in gl_items if it["spectra"]]
            with open(os.path.join(refd["gl"], "gl_in.json"), "rb") as f:
                row["gl_in"] = json.dumps(gl_items).encode() == f.read()
            if not row["gl_in"]:
                bad.append(f"{cls}/gl_in")
        if cls in CFG["n1_classes"]:
            prog = CFG["n1_prog"].get(CFG["n1_prog_of"].get(cls, ""))
            if prog is None or "n1" not in refd:
                row["n1_in"] = "NODATA"
                bad.append(f"{cls}/n1_in")
                continue
            ns = {"__name__": f"n1_{cls}", "ice_fuse": fuse, "te": te, "cands": cands, "IS_RERUN": False,
                  "N1K": CTX["glb_core"], "ICE_SCORES": read_json(os.path.join(refd["ice"], "ice_out.json")),
                  "np": np, "pd": pd, "math": math, "print": lambda *a, **k: None}
            try:
                exec(compile(prog, f"n1_{cls}", "exec"), ns)
                with open(os.path.join(refd["n1"], "n1_in.json"), "rb") as f:
                    row["n1_in"] = json.dumps(ns["_n1_run"]).encode() == f.read()
            except Exception as e:                    # проверки коммита в коде N1 (assert) и прочие сбои
                row["n1_in"] = False
                row["n1_error"] = cut(f"{type(e).__name__}: {e}")
            row["n1_stats"] = {"N1": ns.get("N1_STATS"), "N1X": {k: v for k, v in (ns.get("N1X_STATS") or {}).items()}}
            if not row["n1_in"]:
                bad.append(f"{cls}/n1_in")
        log("S2", cls, {k: v for k, v in row.items() if k in ("ice_in", "gl_in", "n1_in")})
    st["rows"] = rows
    if not st.get("sig_visible"):
        bad.append("тест не видимый (sig)")
    return ("FAIL", f"не совпали: {bad}") if bad else ("PASS", "ice_in / gl_in / n1_in побайтно")


def stage_s3(st):
    need_ready()
    d = CTX["refs"].get("c16h", {}).get("ice")
    if not d:
        raise Skip("NODATA", "нет эталона c16h")
    marker = os.path.join(SITE, ".ice_site_ok")
    before = (os.stat(marker).st_mtime_ns, open(marker).read())
    r = run_ours("s3_c16h_repeat", os.path.join(d, "ice_in.json"), ["--any-rdkit"], CFG["s1_budget"])
    c = judge_ice(r, d)
    c["equal_s1"] = r["out_sha"] == (CTX.get("s1_sha") or {}).get("c16h/real")
    c["marker_unchanged"] = (os.stat(marker).st_mtime_ns, open(marker).read()) == before
    new = sorted(home_cache() - CTX.get("home_cache", set()))
    c["home_cache_new"] = {"n": len(new), "first": new[:5]}
    st["row"] = c
    ok = c["pass"] and c["equal_s1"] and c["marker_unchanged"]
    return ("PASS", "повтор c16h побайтно") if ok else ("FAIL", f"повтор c16h: {short(c)}, = S1 {c['equal_s1']}, "
                                                                f"маркер не тронут {c['marker_unchanged']}")


def stage_s4(st):
    need_ready()
    bad = []
    d = CTX["refs"].get("c16h", {}).get("gl")
    if not d:
        bad.append("нет gl_in c16h")
    else:
        wd = os.path.join(WORK, "s4_gl")
        t = time.time()
        CTX["gl_fuse"].run_gl(GL_PKG, read_json(os.path.join(d, "gl_in.json")), workdir=wd, device="cuda",
                              budget_s=CFG["gl_budget"], site=SITE, wheels=os.path.join(ICE_PKG, "wheels"),
                              extra_args=["--any-rdkit"], log=runner_log)
        fout = os.path.join(wd, "gl_out.json")
        meta = read_json(fout + ".meta.json") if os.path.isfile(fout + ".meta.json") else {}
        g = {"in_equal": sha256(os.path.join(wd, "gl_in.json")) == sha256(os.path.join(d, "gl_in.json")),
             "out_sha": sha256(fout) if os.path.isfile(fout) else None, "seconds": round(time.time() - t, 1),
             "meta": {k: meta.get(k) for k in ("status", "n_mols", "n_scored", "n_pred", "n_pred_fail", "rdkit",
                                               "pred_per_s", "seconds", "ckpt_sha256")}}
        g["equal_ref"] = g["out_sha"] == sha256(os.path.join(d, "gl_out.json"))
        g["equal_pin"] = g["out_sha"] == CFG["expect"]["c16h"]["gl_work/gl_out.json"]
        if not (g["equal_ref"] and g["equal_pin"] and g["in_equal"]):
            bad.append("gl_out c16h")
            if os.path.isfile(fout):
                g["diff"] = ice_diff(read_json(fout), read_json(os.path.join(d, "gl_out.json")))
        st["gl"] = g
        log("S4 GL", {k: g[k] for k in ("in_equal", "equal_ref", "equal_pin", "seconds")})
        save_report()
    ndir = n1_core()
    n1 = {}
    for cls in CFG["n1_classes"]:
        d = CTX["refs"].get(cls, {}).get("n1")
        if not d or not os.path.isfile(os.path.join(d, "n1_out.json")):
            n1[cls] = {"status": "NODATA"}
            bad.append(f"n1 {cls}: нет эталона")
            continue
        wd = os.path.join(WORK, f"s4_n1_{cls}")
        shutil.rmtree(wd, ignore_errors=True)
        os.makedirs(wd)
        fin, fout = os.path.join(wd, "n1_in.json"), os.path.join(wd, "n1_out.json")
        shutil.copyfile(os.path.join(d, "n1_in.json"), fin)
        cmd = [sys.executable, os.path.join(ndir, "glb_driver.py"), GL_PKG, fin, fout, "--device", "cuda", "--budget",
               str(float(CFG["n1_budget"])), "--site", SITE, "--wheels", os.path.join(ICE_PKG, "wheels")]
        t = time.time()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                           timeout=CFG["n1_budget"] + 600)
        meta = read_json(fout + ".meta.json") if os.path.isfile(fout + ".meta.json") else {}
        c = {"rc": r.returncode, "out_sha": sha256(fout) if os.path.isfile(fout) else None,
             "seconds": round(time.time() - t, 1),
             "meta": {k: meta.get(k) for k in ("status", "n_mols", "n_mols_done", "n_spec", "n_spec_merged", "n_pred",
                                               "n_pred_fail", "rdkit", "pred_per_s", "gl_runner_sha256")}}
        c["equal"] = c["out_sha"] == sha256(os.path.join(d, "n1_out.json"))
        if cls == "c16h":
            c["equal_pin"] = c["out_sha"] == CFG["expect"]["c16h"]["n1_work/n1_out.json"]
        if not c["equal"] or c.get("equal_pin") is False:
            bad.append(f"n1 {cls}")
            c["tail"] = (r.stdout or "")[-800:]
        n1[cls] = c
        log("S4 N1", cls, {k: c.get(k) for k in ("equal", "equal_pin", "seconds", "rc")})
        st["n1"] = n1
        save_report()
    st["n1"] = n1
    return ("FAIL", f"не совпали: {bad}") if bad else ("PASS", "gl_out c16h и n1_out побайтно")


# ---------- S5–S7 ----------

def stage_s5(st):
    data = {k: v for k, v in (CTX.get("s5") or {}).items() if v.get("ice_dir")}
    st["sources"] = {k: {kk: v.get(kk) for kk in ("slug", "mounted", "n_mols", "n_cands", "runner")}
                     for k, v in (CTX.get("s5") or {}).items()}
    if not data:
        raise Skip("NODATA", "в выходах bench / pseudo нет ice_work")
    need_ready()
    rows, ran = {}, 0
    for name, rec in sorted(data.items()):
        ref_status = (rec.get("meta") or {}).get("status")
        if ref_status != "ok":
            rows[name] = {"status": "NODATA", "reason": f"эталон status {ref_status}"}
            continue
        est = float((rec.get("meta") or {}).get("seconds") or 3600) * 1.3 + 300
        if left() < est + 1800:
            rows[name] = {"status": "SKIP", "reason": f"мало времени (нужно ~{est:.0f} с)"}
            continue
        fin = os.path.join(rec["ice_dir"], "ice_in.json")
        r = run_ours(f"s5_{name}", fin, ["--any-rdkit"], CFG["s5_budget"])
        c = judge_ice(r, rec["ice_dir"], speed=True)
        rm = c["ref_meta"]
        c["fail_equal"] = (c["meta"].get("n_pred_fail"), c["meta"].get("n_bad_smiles")) == (rm.get("n_pred_fail"),
                                                                                            rm.get("n_bad_smiles"))
        if c["byte_equal"] and not c["speed_ok"] and left() > est + 1800:
            r2 = run_ours(f"s5_{name}_again", fin, ["--any-rdkit"], CFG["s5_budget"])
            c2 = judge_ice(r2, rec["ice_dir"])
            c["speed_ratio_repeat"] = c2["speed_ratio"]
            c["speed_ok"] = c2["speed_ok"]
        c["pass"] = bool(c["byte_equal"] and c["fail_equal"] and c["n_unsupported"] == 0 and c["speed_ok"])
        c["runner_provenance"] = rec.get("runner")
        rows[name] = c
        CTX.setdefault("s5_runs", {})[fin] = (r, c)
        ran += 1
        log("S5", name, short(c))
        st["rows"] = rows
        save_report()
    st["rows"] = rows
    if not ran:
        raise Skip("NODATA" if all(v.get("status") == "NODATA" for v in rows.values()) else "SKIP",
                   cut({k: v.get("reason") for k, v in rows.items()}))
    # в ворота входят только источники, посчитанные тем же раннером, что эталон c16h (дизайн §7 S5: «и sha раннера тот
    # же»); без записанного sha результат остаётся в отчёте, но вердикт от него не зависит: старая версия
    # casmi26-iceberg (датасет смонтирован без версии) дала бы ложный FAIL
    gated = {k: c for k, c in rows.items() if "pass" in c and c.get("runner_provenance") == "match"}
    loose = {k: c for k, c in rows.items() if "pass" in c and k not in gated}
    for c in loose.values():
        c["gate"] = False
    st["gated"], st["ungated"] = sorted(gated), sorted(loose)
    bad = [k for k, c in gated.items() if not c["pass"]]
    if bad:
        return "FAIL", f"не прошли {bad} (sha раннера эталона = c16h)"
    if gated:
        return "PASS", f"{len(gated)} источник(а) побайтно (sha раннера эталона = c16h)" + (
            f"; вне ворот (provenance unknown): {sorted(loose)}" if loose else "")
    raise Skip("INCONCLUSIVE", cut("sha раннера эталона в выходах не записан (provenance unknown), в ворота не входит; "
                                   + ", ".join(f"{k}: побайтно {c.get('byte_equal')}, pass {c.get('pass')}"
                                               for k, c in sorted(loose.items()))))


def synthetic_input(st):
    """Весь видимый тест: build_ice_input (covered_only, как яч. 25:102) и до s6_cands структур train [M+H]+ с ближайшей
    нейтральной массой на молекулу (кандидаты — для масштаба и скорости, не для качества)."""
    import numpy as np
    import pandas as pd
    te = pd.read_parquet(test_parquet())
    tr = pd.read_parquet(test_parquet("train.parquet"), columns=["normalized_smiles", "adduct", "precursor_mz"])
    tr = tr[tr.adduct == "[M+H]+"]
    smi = tr.normalized_smiles.astype(str).to_numpy()
    mass = tr.precursor_mz.to_numpy(np.float64) - PROTON
    del tr
    _, first = np.unique(smi, return_index=True)
    first.sort()
    smi, mass = smi[first], mass[first]
    order = np.argsort(mass, kind="stable")
    smi, mass = smi[order], mass[order]
    k, tol = CFG["s6_cands"], CFG["s6_tol_da"]
    cands = {}
    for mid, sub in te.groupby("molecule_id", sort=True):
        m0 = next((float(p) - ADDUCT_SHIFT[a] for a, p in zip(sub.adduct, sub.precursor_mz) if a in ADDUCT_SHIFT), None)
        if m0 is None:
            continue
        lo, hi = np.searchsorted(mass, m0 - tol), np.searchsorted(mass, m0 + tol)
        sel = sorted(range(lo, hi), key=lambda i: (abs(mass[i] - m0), smi[i]))[:k]
        if sel:
            cands[str(mid)] = [str(smi[i]) for i in sel]
    items = CTX["ice_fuse"].build_ice_input(te, cands)
    p = os.path.join(WORK, "s6_synthetic_ice_in.json")
    with open(p, "w") as f:
        json.dump(items, f)
    st["synthetic"] = {"n_mols": len(items), "n_cands": sum(len(it["cands"]) for it in items),
                       "n_spectra": sum(len(it["spectra"]) for it in items), "cands_per_mol": k, "tol_da": tol}
    return p


def same_input_ref_speed(pick):
    """pred/s эталона на ЭТОМ же входе: источник S5 с тем же ice_in и тем же раннером, что c16h (provenance 'match');
    иначе None (скорость эталона на другом входе с прогнозом не сравнима: состав батчей зависит от входа)."""
    for rec in (CTX.get("s5") or {}).values():
        if (rec.get("ice_dir") and os.path.join(rec["ice_dir"], "ice_in.json") == pick
                and rec.get("runner") == "match"):
            return (rec.get("meta") or {}).get("pred_per_s")
    return None


def s6_forecast(m, wall_s, n_mols, ref_sp=None):
    """Прогноз времени нашего раннера на 400 молекул (дизайн §7 S6) → поля отчёта и forecast_ok.

    Основа ворот — наше собственное время на этом входе: t_load + (seconds − t_load) × 400 / n_mols (seconds и t_load из
    meta; без seconds — время прогона с запуском процесса). Только при эталоне на том же входе (ref_sp) — его оценка
    ref_est_400_s, перенесённая отношением скоростей. Отношение к pred/s коммита c16h (ref_pred_per_s, 12 молекул) — для
    сведения: pred/s зависит от состава входа. Порог — forecast_ratio × ref_est_400_s (бюджет ICE 5400 с с запасом)."""
    sp = m.get("pred_per_s")
    total = m.get("seconds") if m.get("seconds") is not None else wall_s
    load = m.get("t_load") or 0.0
    own = load + (float(total) - load) * 400.0 / n_mols if total is not None and n_mols else None
    same = CFG["ref_est_400_s"] * ref_sp / sp if ref_sp and sp else None
    info = CFG["ref_est_400_s"] * CFG["ref_pred_per_s"] / sp if sp else None
    forecast, basis = (same, "same_input_ref") if same is not None else (own, "own_timing")
    limit = CFG["forecast_ratio"] * CFG["ref_est_400_s"]

    def r1(x):
        return None if x is None else round(x, 1)
    return {"forecast_basis": basis, "forecast_400_s": r1(forecast), "forecast_limit_s": r1(limit),
            "forecast_own_400_s": r1(own), "forecast_same_input_400_s": r1(same), "ref_pred_per_s_same_input": ref_sp,
            "info_vs_commit_speed_400_s": r1(info), "info_commit_pred_per_s": CFG["ref_pred_per_s"],
            "forecast_ok": forecast is not None and forecast <= limit}


def stage_s6(st):
    need_ready()
    if left() < 2400:
        raise Skip("SKIP", "мало времени")
    vis = set(CTX.get("test_mids") or [])
    pick, kind = None, None
    if CFG["s6_mode"] == "auto":
        sizes = []
        for p in CTX.get("ice_inputs") or []:
            try:
                mids = [str(it.get("mid")) for it in read_json(p)]
            except Exception:
                continue
            sizes.append((len(mids), p, set(mids)))
        exact = [p for n, p, mids in sizes if vis and mids == vis]
        full = sorted(((n, p) for n, p, _ in sizes if n > CFG["smoke_n"]), reverse=True)
        if exact:
            pick, kind = exact[0], "visible_test"
        elif full:
            pick, kind = full[0][1], "largest_full_mode"
        st["candidates"] = [(n, os.path.relpath(p, INPUT)) for n, p, _ in sorted(sizes, reverse=True)][:12]
    if pick is None:
        if not vis:
            import pandas as pd
            CTX["test_mids"] = sorted(str(x) for x in pd.read_parquet(test_parquet(), columns=["molecule_id"])
                                      .molecule_id.unique())
        pick, kind = synthetic_input(st), "synthetic_visible_test"
    st["input"] = {"kind": kind, "path": os.path.relpath(pick, INPUT) if pick.startswith(INPUT) else pick}
    log("S6 вход:", st["input"])
    CTX["s6_input"] = pick
    if pick in (CTX.get("s5_runs") or {}):
        r, _ = CTX["s5_runs"][pick]
        st["reused_s5"] = True
    else:
        r = run_ours("s6", pick, ["--any-rdkit"], CFG["s6_budget"])
    CTX["s6_run"] = r
    m = r["meta"]
    items = read_json(pick)
    st["n_mols"], st["n_cands"] = len(items), sum(len(it.get("cands") or []) for it in items)
    del items
    est = s6_forecast(m, r["seconds"], st["n_mols"], same_input_ref_speed(pick))
    c = {"meta": {k: m.get(k) for k in META_SHOW + PROV}, "seconds": r["seconds"], **est}
    c["gates"] = {"status_ok": m.get("status") == "ok", "n_unsupported_0": m.get("n_unsupported") == 0,
                  "n_pred_fail_0": m.get("n_pred_fail") == 0, "forecast": est["forecast_ok"]}
    if m.get("n_pred_fail"):
        out = read_json(r["fout"]) if os.path.isfile(r["fout"]) else {}
        c["null_keys"] = [f"{mm}|{s}" for mm, d in out.items() for s, v in d.items() if v is None][:50]
    st["row"] = c
    bad = [k for k, v in c["gates"].items() if not v]
    return ("FAIL", f"ворота {bad} ({kind})") if bad else ("PASS", f"{kind}: {st['n_mols']} молекул, прогноз 400 — "
                                                                   f"{c['forecast_400_s']} с")


def stage_s7(st):
    if not CFG["s7"]:
        raise Skip("SKIP", "без --s7")
    need_ready()
    pick = CTX.get("s6_input")
    if not pick:
        raise Skip("NODATA", "нет входа S6")
    if left() < 3600:
        raise Skip("SKIP", "мало времени")
    ref_runner = CTX.get("ref_runner") or find(f"{CFG['iceberg_slug']}/**/ice_runner.py")
    ref_pkg = os.path.dirname(ref_runner)
    st["ref_runner_sha256"] = sha256(ref_runner)
    st["ref_runner_is_c16h"] = st["ref_runner_sha256"].startswith(CFG["ref_runner_prefix"])
    st["ref_site"] = preseed_site(ref_pkg, SITE_REF)
    ours = CTX.get("s6_run")
    if not ours or not ours.get("out_sha"):
        ours = run_ours("s7_ours", pick, ["--any-rdkit"], CFG["s6_budget"])
    wd = os.path.join(WORK, "s7_ref")
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    fin, fout = os.path.join(wd, "ice_in.json"), os.path.join(wd, "ice_out.json")
    shutil.copyfile(ours["fin"], fin)
    argv = [sys.executable, ref_runner, ref_pkg, fin, fout, "--device", "cuda", "--budget",
            str(float(CFG["s6_budget"])), "--site", SITE_REF, "--any-rdkit"]
    t = time.time()
    try:
        p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=wd,
                           timeout=CFG["s6_budget"] + 300)
        rc, n_out = p.returncode, len(p.stdout or b"")
    except subprocess.TimeoutExpired:
        rc, n_out = "timeout", 0
    # вывод эталона не печатается и не хранится: только код возврата и длина
    st["ref_run"] = {"rc": rc, "output_bytes": n_out, "seconds": round(time.time() - t, 1)}
    ref_meta = read_json(fout + ".meta.json") if os.path.isfile(fout + ".meta.json") else {}
    m = ours["meta"]
    c = {"in_equal": sha256(fin) == ours["in_sha"],
         "byte_equal": os.path.isfile(fout) and ours["out_sha"] == sha256(fout),
         "meta_equal": {k: m.get(k) == ref_meta.get(k) for k in META_EQ if k in ref_meta},
         "pred_per_s": m.get("pred_per_s"), "ref_pred_per_s": ref_meta.get("pred_per_s"),
         "ref_status": ref_meta.get("status")}
    c["speed_ratio"] = round(c["pred_per_s"] / c["ref_pred_per_s"], 3) if c["pred_per_s"] and c["ref_pred_per_s"] \
        else None
    c["speed_ok"] = c["speed_ratio"] is not None and c["speed_ratio"] >= CFG["speed_ratio"]
    if not c["byte_equal"] and os.path.isfile(fout):
        c["diff"] = ice_diff(read_json(ours["fout"]) if os.path.isfile(ours["fout"]) else {}, read_json(fout))
    CTX["s7_ref_out"] = fout
    st["row"] = c
    ok = c["in_equal"] and c["byte_equal"] and c["speed_ok"]
    return ("PASS", f"побайтно, скорость {c['speed_ratio']}") if ok else (
        "FAIL", f"побайтно {c['byte_equal']}, скорость {c['speed_ratio']}, расхождений "
                f"{(c.get('diff') or {}).get('n_diff')}")


# ---------- D ----------

TRACE = r"""
# Трассировка батчей нашего раннера (replay, стадия D): фасад icr_runner.py по пути; IcePredictor._forward обёрнут —
# на каждый вызов модели пишется (условие, SMILES, ok, max_memory_allocated) в $ICR_TRACE (jsonl). Вычисления те же.
import importlib.util, json, os, sys
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('icr_runner_traced', os.path.join(sys.argv[1], 'icr_runner.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
core = sys.modules['_icr_pkg.core']
orig = core.IcePredictor._forward
path = os.environ['ICR_TRACE']


def traced(self, cond, smis):
    import torch
    cuda = str(self.dev).startswith('cuda') and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    ok = False
    try:
        res = orig(self, cond, smis)
        ok = True
        return res
    finally:
        mem = torch.cuda.max_memory_allocated() / float(1 << 30) if cuda else None
        with open(path, 'a') as f:
            f.write(json.dumps({'cond': [str(x) for x in cond], 'smis': list(smis), 'ok': ok, 'mem_gb': mem}) + '\n')


core.IcePredictor._forward = traced
sys.exit(mod.main(sys.argv[1:]))
"""


def trace_script():
    p = os.path.join(WORK, "icr_trace.py")
    if not os.path.isfile(p):
        with open(p, "w") as f:
            f.write(TRACE)
    return p


def trace_summary(trace_path, bad_smis):
    by_cond, batches = {}, []
    with open(trace_path) as f:
        for i, line in enumerate(f):
            t = json.loads(line)
            cond = "|".join(t["cond"])
            by_cond.setdefault(cond, []).append(len(t["smis"]))
            nm = sum(1 for s in t["smis"] if s in bad_smis)
            batches.append({"i": i, "cond": cond, "n": len(t["smis"]), "ok": t["ok"], "n_mismatch": nm,
                            "mem_gb": None if t["mem_gb"] is None else round(t["mem_gb"], 3)})
    mm = [b for b in batches if b["n_mismatch"]]
    mems = [b["mem_gb"] for b in batches if b["mem_gb"] is not None]
    return {"n_batches": len(batches), "by_cond": by_cond, "failed_batches": [b for b in batches if not b["ok"]][:20],
            "max_mem_gb": max(mems) if mems else None, "mem_gb": [b["mem_gb"] for b in batches][:400],
            "mismatch_batches": mm[:100], "n_mismatch_batches": len(mm),
            "whole_batches": bool(mm) and all(b["n_mismatch"] == b["n"] for b in mm)}


def stage_d(st):
    need_ready()
    todo = []                                         # (метка, вход, эталонный out.json, оценка секунд)
    for key, c in (RES["stages"].get("S1", {}).get("rows") or {}).items():
        cls = key.split("/")[0]
        if not c.get("pass") and CTX["refs"].get(cls, {}).get("ice"):
            d = CTX["refs"][cls]["ice"]
            todo.append((cls, os.path.join(d, "ice_in.json"), os.path.join(d, "ice_out.json"), 120))
    if RES["stages"].get("S3", {}).get("status") == "FAIL" and CTX["refs"].get("c16h", {}).get("ice"):
        d = CTX["refs"]["c16h"]["ice"]
        todo.append(("c16h", os.path.join(d, "ice_in.json"), os.path.join(d, "ice_out.json"), 120))
    for name, c in (RES["stages"].get("S5", {}).get("rows") or {}).items():
        rec = (CTX.get("s5") or {}).get(name) or {}
        if c.get("pass") is False and not c.get("byte_equal") and rec.get("ice_dir"):
            d = rec["ice_dir"]
            todo.append((name, os.path.join(d, "ice_in.json"), os.path.join(d, "ice_out.json"),
                         float((rec.get("meta") or {}).get("seconds") or 3600)))
    s7 = RES["stages"].get("S7", {})
    if s7.get("status") == "FAIL" and CTX.get("s7_ref_out") and os.path.isfile(CTX["s7_ref_out"]):
        todo.append(("s7", CTX["s6_input"], CTX["s7_ref_out"], float((CTX.get("s6_run") or {}).get("seconds") or 3600)))
    seen, rows = set(), {}
    for tag, fin, ref_out, est in todo:
        if tag in seen or len(seen) >= CFG["d_max"]:
            continue
        seen.add(tag)
        if left() < 3 * est + 600:
            rows[tag] = {"status": "SKIP", "reason": "мало времени"}
            continue
        ref = read_json(ref_out)
        ref_sha = sha256(ref_out)
        rec = {}
        for label, extra in (("vendor_ggc", ["--any-rdkit", "--icr-vendor-ggc"]), ("stub_pl", ["--any-rdkit",
                                                                                              "--icr-stub-pl"])):
            r = run_ours(f"d_{tag}_{label}", fin, extra, CFG["s6_budget"] if est > 300 else CFG["s1_budget"])
            rec[label] = {"byte_equal": r["out_sha"] == ref_sha, "status": r["meta"].get("status"),
                          "n_diff": None if r["out_sha"] == ref_sha else
                          ice_diff(read_json(r["fout"]) if os.path.isfile(r["fout"]) else {}, ref)["n_diff"]}
        tp = os.path.join(WORK, f"d_{tag}_trace.jsonl")
        if os.path.exists(tp):
            os.remove(tp)
        r = run_ours(f"d_{tag}_trace", fin, ["--any-rdkit"], CFG["s6_budget"] if est > 300 else CFG["s1_budget"],
                     trace=tp)
        diff = ice_diff(read_json(r["fout"]) if os.path.isfile(r["fout"]) else {}, ref, limit=None)
        bad_smis = {k.split("|", 1)[1] for k in diff["keys"]}
        rec["trace"] = trace_summary(tp, bad_smis) if os.path.isfile(tp) else {"error": "нет трассы"}
        rec["traced_byte_equal"] = r["out_sha"] == ref_sha
        rec["n_diff"], rec["keys"] = diff["n_diff"], diff["keys"][:20]
        rows[tag] = rec
        st["rows"] = rows
        save_report()
        log("D", tag, {k: rec[k] for k in ("traced_byte_equal", "n_diff")},
            {k: rec[k]["byte_equal"] for k in ("vendor_ggc", "stub_pl")})
    st["rows"] = rows
    if not rows:
        raise Skip("SKIP", "нечего разбирать")
    return "PASS", f"диагностика {sorted(rows)}"


# ---------- прогон ----------

def run_stage(name, fn):
    st = RES["stages"].setdefault(name, {})
    t = time.time()
    log(f"===== {name}")
    try:
        status, reason = fn(st)
    except Skip as e:
        status, reason = e.status, e.reason
    except Exception as e:
        status, reason = "FAIL", cut(f"{type(e).__name__}: {e}")
        st["traceback"] = traceback.format_exc()[-2000:]
    st.update(status=status, reason=reason, seconds=round(time.time() - t, 1))
    log(name, status, reason)
    save_report()
    return status


def verdict():
    s = {k: RES["stages"].get(k, {}).get("status", "SKIP") for k in STAGES}
    ok = all(s[k] == "PASS" for k in ("S0", "S1", "S2", "S3", "S4", "S6"))
    # S5 INCONCLUSIVE — прогон был, но sha раннера эталона не подтверждён: в ворота не входит (дизайн §7 S5)
    ok = ok and s["S5"] in ("PASS", "NODATA", "INCONCLUSIVE")
    ok = ok and (s["S7"] == "PASS" if CFG["s7"] else s["S7"] == "SKIP")
    return ("PASS" if ok else "FAIL"), s


def finish():
    shutil.rmtree(NUMBA_CACHE, ignore_errors=True)
    try:
        RES["out_name_hits"] = name_hits(OUT)
        RES["out_files"] = sorted(os.listdir(OUT))[:50]
    except Exception as e:
        RES["out_name_hits"] = [repr(e)]


def main():
    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)                                    # подпроцессы не пишут в /kaggle/working
    os.environ["PYTHONHASHSEED"] = "0"                # яч. 2:5
    os.makedirs(NUMBA_CACHE, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = NUMBA_CACHE       # яч. 8:15-16
    RES["started"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    try:
        for name, fn in (("S0", stage_s0), ("S1", stage_s1), ("S2", stage_s2), ("S3", stage_s3), ("S4", stage_s4),
                         ("S5", stage_s5), ("S6", stage_s6), ("S7", stage_s7)):
            run_stage(name, fn)
        fails = [k for k in ("S1", "S3", "S5", "S7") if RES["stages"].get(k, {}).get("status") == "FAIL"]
        if fails and CTX.get("ready"):
            run_stage("D", stage_d)
    finally:
        finish()
        v, s = verdict()
        RES["verdict"] = v
        RES["seconds"] = round(time.time() - T0)
        save_report()
        log(f"ICR REPLAY VERDICT: {v} " + " ".join(f"{k}={s[k]}" for k in STAGES))


if __name__ == "__main__":
    main()
'''


def replay_source(cfg: dict) -> str:
    src = REPLAY.replace("__CONFIG__", pprint.pformat(cfg, width=120, sort_dicts=True))
    compile(src, "run.py", "exec")
    return src


def replay_ns(cfg: dict) -> dict:
    """Код кернела как модуль (без запуска main) — для тестов."""
    ns = {"__name__": "icr_replay_run"}
    exec(compile(replay_source(cfg), "icr_replay_run.py", "exec"), ns)
    return ns


def current_release() -> dict:
    """Снимок свежей сборки (во временной папке) — для сверки scripts/icr_release.json."""
    with tempfile.TemporaryDirectory(prefix="icr_ds_") as t:
        return release_info(build_dataset("someone", out=Path(t) / "ds") / PACK)


def replay_cfg(user: str, s7: bool = False, s6: str = "auto", s5: list[str] | None = None,
               check_release: bool = True, targets: list[str] | None = None) -> dict:
    """Словарь сборки run.py. check_release — scripts/icr_release.json обязан совпадать со свежей сборкой датасета
    (replay проверяет на Kaggle ровно выпущенную версию)."""
    rel = json.loads(RELEASE.read_text()) if RELEASE.exists() else None
    if check_release:
        if rel is None:
            raise SystemExit(f"нет {RELEASE}: сначала dataset --release")
        if rel != current_release():
            raise SystemExit(f"{RELEASE} не соответствует src/casmi/icr: выпустить заново (dataset --release)")
    glr_rel = json.loads(GLR_RELEASE.read_text()) if GLR_RELEASE.exists() else {}
    sw = json.loads(SIMWHEELS_RELEASE.read_text()) if SIMWHEELS_RELEASE.exists() else {}
    pins = _ns_literals(SRC / "pins.py")
    progs, of = n1_programs()
    src = n1_sources(C16H_NB)
    s5k = (dict(S5_KERNELS) if s5 is None                 # --s5 без слагов — S5 без источников (NODATA)
           else {s.split("/")[-1].replace("casmi26-", ""): s.split("/")[-1] for s in s5})
    refs = {cls: REF_KERNELS[cls][0] for cls in REF_KERNELS}
    all_slugs = sorted({SLUG, GLR_SLUG, ICECKPT_KERNEL, SIMWHEELS_SLUG, GLCKPT_KERNEL, COMPETITION, *refs.values(),
                        *s5k.values()} | ({ICEBERG_DS.split("/")[1]} if s7 else set()))
    return {
        "user": user, "s7": bool(s7), "s6_mode": s6,
        "icr_slug": SLUG, "glr_slug": GLR_SLUG, "ckpt_slug": ICECKPT_KERNEL, "wheels_slug": SIMWHEELS_SLUG,
        "glckpt_slug": GLCKPT_KERNEL, "iceberg_slug": ICEBERG_DS.split("/")[1], "competition": COMPETITION,
        "all_slugs": all_slugs, "gate_inputs": [SLUG, ICECKPT_KERNEL, SIMWHEELS_SLUG],
        "icr_release": rel, "glr_manifest_sha256": glr_rel.get("manifest_sha256"),
        "wheels_manifest_sha256": sw.get("manifest_sha256"), "wheels_pins": sw.get("files") or {},
        "ckpt_sha256": {"gen": pins["ICR_GEN_SHA256"], "inten": pins["ICR_INTEN_SHA256"]},
        "ref_kernels": refs, "ice_classes": list(ICE_CLASSES), "n1_classes": list(N1_CLASSES),
        "s2_classes": list(S2_CLASSES), "s5_kernels": s5k, "expect": {"c16h": dict(EXPECT_C16H)},
        "ref_env": dict(REF_ENV), "ref_runner_prefix": REF_RUNNER_PREFIX, "visible_sig": VISIBLE_SIG,
        "find_targets": sorted(scan_targets() if targets is None else targets), "forbidden": sorted(FORBIDDEN),
        "n1_src": src, "n1_sha": {fn: hashlib.sha256(t.encode("utf-8")).hexdigest() for fn, t in src.items()},
        "n1_prog": progs, "n1_prog_of": of, "pip_preseed": pip_preseed(),
        "pl_modes": ["real", "stub"], "smoke_n": 12, "s1_budget": 300.0, "s5_budget": 5400.0, "s6_budget": 5400.0,
        "gl_budget": 4000.0, "n1_budget": 1200.0, "s6_cands": 64, "s6_tol_da": 0.01,
        "mem_ratio": 1.10, "speed_ratio": 0.95, "forecast_ratio": 1.05, "ref_est_400_s": 4100.0,
        "ref_pred_per_s": 41.26, "d_max": 3, "max_hours": 11.5,
    }


def kernel_metadata(user: str, cfg: dict) -> dict:
    ds = sorted([f"{user}/{SLUG}", f"{user}/{GLR_SLUG}"] + ([ICEBERG_DS] if cfg["s7"] else []))
    ks = sorted({f"{user}/{s}" for s in [ICECKPT_KERNEL, SIMWHEELS_SLUG, GLCKPT_KERNEL, *cfg["ref_kernels"].values(),
                                          *cfg["s5_kernels"].values()]})
    return {"id": f"{user}/{REPLAY_SLUG}", "title": REPLAY_SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": ds, "competition_sources": [COMPETITION],
            "kernel_sources": ks, "model_sources": [], "machine_shape": "NvidiaTeslaT4", "docker_image": GOOD_IMAGE}


def build_replay(user: str, s7: bool = False, s6: str = "auto", s5: list[str] | None = None, out: Path | None = None,
                 check_release: bool = True, targets: list[str] | None = None) -> Path:
    cfg = replay_cfg(user, s7=s7, s6=s6, s5=s5, check_release=check_release, targets=targets)
    d = Path(out) if out else REPLAY_DIR
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(replay_source(cfg))
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(user, cfg), indent=1) + "\n")
    return d


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("dataset")
    a1.add_argument("--user", required=True)
    a1.add_argument("--release", action="store_true", help="записать снимок в scripts/icr_release.json")
    a2 = sub.add_parser("replay")
    a2.add_argument("--user", required=True)
    a2.add_argument("--s7", action="store_true", help="S7: эталонный раннер чёрным ящиком (монтирует casmi26-iceberg)")
    a2.add_argument("--s6", choices=("auto", "synthetic"), default="auto",
                    help="вход S6: auto — смонтированный полный ice_in, иначе синтетика; synthetic — сразу синтетика")
    a2.add_argument("--s5", nargs="*", default=None, metavar="SLUG",
                    help=f"кернелы для S5 (по умолчанию {sorted(S5_KERNELS.values())})")
    a2.add_argument("--no-release-check", action="store_true", help="не сверять scripts/icr_release.json со сборкой")
    a = ap.parse_args(argv)
    if a.cmd == "dataset":
        d = build_dataset(a.user, release=a.release)
    else:
        d = build_replay(a.user, s7=a.s7, s6=a.s6, s5=a.s5, check_release=not a.no_release_check)
    print(f"{a.cmd}: {d}")
    return d


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
