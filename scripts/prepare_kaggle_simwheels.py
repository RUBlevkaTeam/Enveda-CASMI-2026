"""Колёса site симулятора (WP11, docs/icr-design.md §1.2, §4.2, §7 шаг V1) с PyPI вместо wheels/*.whl.ice датасета
ahmedberatozer/casmi26-iceberg: в том датасете есть обёрточный код без лицензии, а своему раннеру ICEBERG (casmi-icr,
чистая комната) нужны только пять сторонних колёс. Скачивание с PyPI кернелом разрешено пользователем 2026-10-26.

  artifacts/kaggle/simwheels_kernel/ — script-кернел <user>/casmi-sim-wheels: CPU, интернет включён, образ GOOD_IMAGE
                                       (prepare_kaggle_glr.py), ни датасетов, ни кернелов, ни данных соревнования.
  По каждому из PINS (имя файла и sha256 — из нашего выхода c16h: ice_site/*.dist-info/direct_url.json pip; та же
  таблица — docs/icr-design.md §1.2): JSON PyPI https://pypi.org/pypi/<проект>/<версия>/json (urllib, тайм-аут, предел
  MAX_JSON_BYTES, редиректы только в пределах хоста), запись 'urls' ровно с этим именем файла, её digests.sha256 = пину,
  ссылка — https://files.pythonhosted.org/packages/…/<имя> (без порта, логина, query), скачивание потоком с пределом
  MAX_FILE_BYTES (80 МБ; Content-Length больше предела — отказ до чтения тела) и FETCH_DEADLINE (900 с на файл) в
  /tmp/simwheels, байт = size из JSON, sha256 файла = пину. upload_time, size, requires_python, лицензионные поля
  JSON — в провенанс.
  Только если прошли все 5 — выходы в /kaggle/working:
    wheels/<имя>.whl.ice   — файлы PyPI байт в байт; суффикс .ice, чтобы ни Kaggle, ни ноутбук (глобы rdkit-*.whl по
                             всем входам) не взяли их как голые колёса; голых *.whl в выходе нет;
    licenses/<dist>/**     — из zip колеса без распаковки и без импорта: файлы LICENSE*/LICENCE*/COPYING*/NOTICE*/
                             AUTHORS*/licenses/** из *.dist-info (имена чистятся: компоненты [A-Za-z0-9._+-], без '..',
                             '\\', абсолютных; иначе член отвергается и попадает в отчёт; пределы размеров),
                             METADATA.license.txt (поля License / License-Expression / License-File и классификаторы
                             License :: из METADATA), для rdkit — rdkit.libs.txt (только имена библиотек rdkit.libs/);
    NOTICE.md              — что это за файлы, проекты и лицензии, пины (англ. + рус., без дат);
    simwheels_manifest.json — {"format": 1, "files": {rel: {"sha256", "bytes"}}} по всем выходам, кроме самого
                             манифеста и отчёта (indent=1, sort_keys, без дат: два прогона — один sha).
  simwheels_report.json — всегда (провенанс, даты), кроме случая, когда WORK и OUT пересекаются или OUT не создать.
  При FAIL в выходе только он. Колесо без файлов лицензий и без лицензионных полей METADATA — FAIL. Последняя строка
  лога: «SIMWHEELS VERDICT: PASS|FAIL n_ok=<k>/5 manifest=<sha256 simwheels_manifest.json или ->».
  Имена выхода не совпадают ни с одной целью find()/glob() ноутбука c16h по всем входам (AST-скан вызовов
  find/find_all/glob/iglob/rglob во всех ячейках кода и в коде Python в строках ноутбука — модулях, которые он пишет в
  файлы и запускает: шаблоны fnmatch, получатель Path(…).glob, root_dir=, кортежи *_FIND_NAMES; поиск от папки одного
  входа — только по проверенному списку SCOPED_DIRS; любой неразрешённый вызов останавливает сборку), ни с FORBIDDEN
  prepare_kaggle_glr.py: план имён проверяет сборка, фактический выход — сам кернел, самопроверка и --release
  (он же требует в отчёте настоящий PyPI и по каждому файлу sha256 PyPI = скачанного = пину).

  python scripts/prepare_kaggle_simwheels.py --selftest                # фальшивый PyPI file:// с крошечными колёсами
  python scripts/prepare_kaggle_simwheels.py --user kratosyan          # → artifacts/kaggle/simwheels_kernel
  kaggle kernels push -p artifacts/kaggle/simwheels_kernel             # публикация — по согласию пользователя
  kaggle kernels output kratosyan/casmi-sim-wheels -p <папка>
  python scripts/prepare_kaggle_simwheels.py --release <папка>         # проверка → scripts/simwheels_release.json
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import posixpath
import pprint
import re
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_kaggle_glr import FORBIDDEN, GOOD_IMAGE, sha256  # noqa: E402

SLUG = "casmi-sim-wheels"
C16H_NB = ROOT / "artifacts" / "kaggle" / "e006_c16h_kernel" / "casmi26-e006-c16h.ipynb"
RELEASE = ROOT / "scripts" / "simwheels_release.json"
PYPI_INDEX = "https://pypi.org/pypi"                 # = INDEX и FILES_BASE кода кернела без подмены (проверяет тест)
PYPI_FILES = "https://files.pythonhosted.org/"
KERNEL_DIR = ROOT / "artifacts" / "kaggle" / "simwheels_kernel"
MANIFEST, REPORT = "simwheels_manifest.json", "simwheels_report.json"
SUFFIX = ".ice"
# (проект PyPI — каноничное имя для JSON API, версия, файл, sha256): docs/icr-design.md §1.2 = direct_url.json pip
# нашего выхода c16h (ice_site/<dist>-<версия>.dist-info/direct_url.json, archive_info.hashes.sha256)
PINS = (
    ("rdkit", "2025.3.6", "rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl",
     "ed5565d4d6423def7c52eb20a6263afcd979383757086dec92f57e77d7c7f856"),
    ("pytorch-lightning", "2.6.6", "pytorch_lightning-2.6.6-py3-none-any.whl",
     "71f95c7b22f25c4f91cc659e1734bcdc6c69c8b66543f2ed2d78dbe29ce2f167"),
    ("torchmetrics", "1.9.0", "torchmetrics-1.9.0-py3-none-any.whl",
     "bfdcbff3dd1d96b3374bb2496eb39f23c4b28b8a845b6a18c313688e0d2d9ca1"),
    ("lightning-utilities", "0.15.3", "lightning_utilities-0.15.3-py3-none-any.whl",
     "6c55f1bee70084a1cbeaa41ada96e4b3a0fea5909e844dd335bd80f5a73c5f91"),
    ("einops", "0.8.2", "einops-0.8.2-py3-none-any.whl",
     "54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193"),
)
# лицензии и репозитории проектов (docs/icr-design.md §4.2, OWN_ICE_ATTR) — справочно, для NOTICE.md; что заявляет само
# колесо, кернел берёт из его METADATA
UPSTREAM = {
    "rdkit": {"licence": "BSD-3-Clause", "url": "https://github.com/rdkit/rdkit"},
    "pytorch_lightning": {"licence": "Apache-2.0", "url": "https://github.com/Lightning-AI/pytorch-lightning"},
    "torchmetrics": {"licence": "Apache-2.0", "url": "https://github.com/Lightning-AI/torchmetrics"},
    "lightning_utilities": {"licence": "Apache-2.0", "url": "https://github.com/Lightning-AI/utilities"},
    "einops": {"licence": "MIT", "url": "https://github.com/arogozhnikov/einops"},
}
# служебные файлы выхода кернела Kaggle (не наши; в манифест не входят, имена всё равно проверяются)
SERVICE = (f"{SLUG}.log", "__results__.html", "__notebook__.ipynb", "__script__.py", "__output__.json", "custom.css")
# типичные имена файлов лицензий в *.dist-info: для проверки плана имён на сборке (фактические — проверяет кернел)
TYPICAL_LICENCE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING", "NOTICE", "NOTICE.txt",
                         "AUTHORS", "AUTHORS.md", "licenses/LICENSE", "licenses/LICENSE.txt", "licenses/NOTICE")


def _dist(filename: str) -> str:
    return filename.split("-", 1)[0]


def pin_dicts(pins=PINS, sha: dict | None = None) -> list[dict]:
    """PINS → [{project, version, filename, dist, sha256}]; sha — подмена sha256 по имени файла (тесты)."""
    sha = sha or {}
    unknown = set(sha) - {p[2] for p in pins}
    if unknown:
        raise ValueError(f"подмена sha256 для незакреплённых файлов: {sorted(unknown)}")
    return [{"project": p, "version": v, "filename": f, "dist": _dist(f), "sha256": sha.get(f, h)}
            for p, v, f, h in pins]


# ---------------- цели find() ноутбука c16h (AST) ----------------

FIND_HELPERS = ("find", "find_all")      # помощники ноутбука: glob('/kaggle/input/**/<шаблон>') по всем входам
GLOB_FUNCS = ("glob", "iglob", "rglob")  # glob.glob / glob.iglob / Path.glob / Path.rglob
PATH_TYPES = ("Path", "PurePath", "PosixPath", "PurePosixPath")
INPUT_ROOT = "/kaggle/input"
CWD = "/kaggle/working"                  # текущая папка ноутбука на Kaggle: от неё — относительные шаблоны
# Имена (переменные, параметры) ноутбука c16h и его кода в строках, в которых путь папки ОДНОГО входа, — проверено по
# ноутбуку вручную. Поиск от них — внутри этой папки ('scoped'); поиск от любого другого префикса, который скан не
# разрешил, — 'unresolved', и сборка останавливается (новое имя — сюда, только после такой же проверки).
SCOPED_DIRS = {
    "pkg": "папка пакета ICEBERG: яч. 8 simulator_rdkit_wheel и яч. 25 _claw_preseed_site получают "
           "os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))",
    "_rd": "папка выхода кернела E2-NOFP-OURS (яч. 13 _e2nofp_input — ровно один каталог со слагом; яч. 14 — dirname "
           "найденного в ней файла)",
    "_bd": "папка выхода кернела E2-BANKS (яч. 14 _e2banks_input — ровно один каталог со слагом)",
    "V3MOD": "pc_runner.py (RUNNER, яч. 18): sys.argv[2] = V3MOD ноутбука = os.path.dirname(find("
             "'casmi26-v3-models/**/ranker_0.pkl')) (яч. 8)",
    "INPUT": "ours_runner.py (OURS_SRC, яч. 16) запускается с CASMI_KAGGLE_INPUT=/kaggle/working/ours_input — симлинки "
             "ровно на casmi-code, casmi-artifacts, casmi-static, rdkit-wheel",
}
EMBED_MIN = 200                          # строковые константы с кодом Python (ENG_FILES, OURS_SRC, …): не короче
EMBED_DEPTH = 3                          # код в строке внутри кода в строке — до этой глубины
_VAR = "\x00"                            # неразрешённая часть шаблона (переменная, вызов)
_DIR = "\x01"                            # '\x01pkg\x01' — путь папки одного входа (SCOPED_DIRS)
_LEAD = "\x02"                           # неразрешённая подстановка в начале f-строки (до разбора)
_ALTS_MAX = 512
_UNK = ast.Name(id=_VAR, ctx=ast.Load())  # элемент, который скан не разрешил
_ADD_ONE = {"append": 0, "add": 0, "insert": 1, "appendleft": 0}   # метод коллекции → индекс аргумента-элемента
_ADD_MANY = ("extend", "update", "extendleft")


def _cell_sources(nb: Path) -> list[str]:
    """Код ячеек ноутбука; строки магий IPython (%…, !…) → pass."""
    out = []
    for c in json.loads(Path(nb).read_text())["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        out.append("\n".join(re.sub(r"^(\s*)[%!].*$", r"\1pass", s) for s in src.splitlines()))
    return out


def _embedded(tree: ast.AST) -> list[str]:
    """Код Python в строках: константы (не короче EMBED_MIN, с переводом строки) и списки/кортежи строк (строки файла
    по одной — склеиваются), которые разбирает ast.parse (как есть или после textwrap.dedent). Так ноутбук пишет в
    файлы и запускает подпроцессами свои модули (ENG_FILES → eng_runner.py, OURS_SRC, CORE, RUNNER); проза не
    разбирается и отсеивается."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            text = n.value
        elif isinstance(n, (ast.List, ast.Tuple)) and n.elts and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in n.elts):
            text = "".join(e.value for e in n.elts)
        else:
            continue
        if len(text) < EMBED_MIN or "\n" not in text:
            continue
        for t in (text, textwrap.dedent(text)):
            try:
                ast.parse(t)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            out.append(t)
            break
    return out


def _env(trees: list[ast.AST]) -> dict[str, list[tuple]]:
    """Имя → откуда берётся значение (по всем ячейкам и областям видимости сразу — с запасом): ('value', выражение),
    ('elem', итерируемое) — переменная цикла или генератора, ('unpack', выражение, i) — i-й элемент распаковки,
    ('aug', выражение, сложение?) — x += … / x |= … (и прочие x op= …), ('import', модуль) — import, ('var',) —
    значение не отследить (параметр функции, with/except … as, распаковка со * или вложенная, цикл с распаковкой,
    x[…] = …). Добавление в коллекцию (x.append / add / insert / extend / update) — ещё одно ('value', …) с этими
    элементами."""
    env: dict[str, list[tuple]] = {}

    def put(name, *how):
        env.setdefault(name, []).append(how)

    def unknown(t):
        for x in ast.walk(t):
            if isinstance(x, ast.Name):
                put(x.id, "var")

    def bind(t, value, elem=False):
        if isinstance(t, ast.Name):
            put(t.id, "elem" if elem else "value", value)
        elif not elem and isinstance(t, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in t.elts):
            for i, e in enumerate(t.elts):
                put(e.id, "unpack", value, i)
        elif isinstance(t, ast.Subscript):              # x[…] = … — коллекция x меняется
            base = t.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                put(base.id, "var")
        elif not isinstance(t, ast.Attribute):          # атрибуты скан не разрешает вовсе
            unknown(t)

    for tree in trees:
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    bind(t, n.value)
            elif isinstance(n, ast.AugAssign):
                if isinstance(n.target, ast.Name):
                    put(n.target.id, "aug", n.value, isinstance(n.op, (ast.Add, ast.BitOr)))
                else:
                    bind(n.target, n.value)
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)):
                if n.value is not None:
                    bind(n.target, n.value)
            elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                bind(n.target, n.iter, elem=True)
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                unknown(n.optional_vars)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                put(n.name, "var")
            elif isinstance(n, ast.arg):
                put(n.arg, "var")
            elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
                put(n.name, "var")
            elif isinstance(n, ast.MatchMapping) and n.rest:
                put(n.rest, "var")
            elif isinstance(n, ast.Import):
                for a in n.names:
                    put(a.asname or a.name.split(".")[0], "import", a.name if a.asname else a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    put(a.asname or a.name, "import", f"{n.module or ''}.{a.name}")
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and isinstance(n.func.value, ast.Name)):
                name, attr = n.func.value.id, n.func.attr
                if attr in _ADD_ONE:
                    k = _ADD_ONE[attr]
                    if len(n.args) > k:
                        put(name, "value", ast.Tuple(elts=[n.args[k]], ctx=ast.Load()))
                    else:
                        put(name, "var")
                elif attr in _ADD_MANY:
                    for a in n.args:
                        put(name, "value", a)
                    if n.keywords or not n.args:
                        put(name, "var")
    return env


def _qual(name: str, env: dict) -> str | None:
    """Имя из import → модуль или 'модуль.имя' (import glob as _g → 'glob'; from glob import glob → 'glob.glob')."""
    return next((v[1] for v in env.get(name, ()) if v[0] == "import"), None)


def _cap(xs: list[str]) -> list[str]:
    """Без повторов, не больше _ALTS_MAX; хвост сверх предела — _VAR (скан не потеряет цели молча)."""
    xs = list(dict.fromkeys(xs))
    return xs if len(xs) <= _ALTS_MAX else xs[:_ALTS_MAX - 1] + [_VAR]


def _join(parts: list[list[str]]) -> list[str]:
    """os.path.join / Path / по альтернативам частей; абсолютная часть (и папка SCOPED_DIRS) начинает путь заново."""
    out = [""]
    for alts in parts:
        out = _cap([y if (not x or y.startswith(("/", _DIR))) else x.rstrip("/") + "/" + y
                    for x in out for y in alts or [_VAR]])
    return out


def _element(node: ast.AST, i: int, env: dict, depth: int) -> list[ast.AST]:
    if isinstance(node, (ast.Tuple, ast.List)):
        if any(isinstance(e, ast.Starred) for e in node.elts):
            return [_UNK]
        return [node.elts[i]] if i < len(node.elts) else []
    if isinstance(node, ast.Name) and depth < 8:
        out = []
        for v in env.get(node.id, ()):
            if v[0] == "value":
                out += _element(v[1], i, env, depth + 1)
            elif v[0] == "unpack":       # A, ROWS = 'x', (…) → _name, … = ROWS
                out += [x for e in _element(v[1], v[2], env, depth + 1) for x in _element(e, i, env, depth + 1)]
            else:
                out.append(_UNK)
        return out
    return [_UNK]


def _is_seq(node: ast.AST, env: dict, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
        return _is_seq(node.left, env, depth + 1) or _is_seq(node.right, env, depth + 1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple", "sorted",
                                                                                             "set"):
        return True
    if isinstance(node, ast.Name):
        for v in env.get(node.id, ()):
            if v[0] in ("value", "aug") and _is_seq(v[1], env, depth + 1):
                return True
            if v[0] == "unpack" and any(_is_seq(e, env, depth + 1) for e in _element(v[1], v[2], env, depth + 1)):
                return True
    return False


def _is_path_type(f: ast.AST, env: dict) -> bool:
    if isinstance(f, ast.Name):
        return f.id in PATH_TYPES or (_qual(f.id, env) or "").startswith("pathlib.")
    return isinstance(f, ast.Attribute) and f.attr in PATH_TYPES


def _is_os_path(v: ast.AST, env: dict) -> bool:
    if isinstance(v, ast.Attribute):
        return v.attr == "path"
    return isinstance(v, ast.Name) and _qual(v.id, env) in ("os.path", "posixpath")


def _alts(node: ast.AST, env: dict, depth: int = 0) -> list[str]:
    """Возможные строковые значения выражения-шаблона: константа, f-строка (подстановка — её значения, если скан их
    разрешил, иначе '*'; неразрешённая подстановка в начале пути — неизвестная папка, _VAR), a + b, кортеж (каждый
    элемент), a if c else b и a or b (обе ветви), '…'.format(…) и '…' % … (поля → '*'), os.path.join(…), Path(…) и
    p / 'x', str/list/sorted(x), имя (по _env; имя из SCOPED_DIRS — папка одного входа). Неразрешимое — _VAR."""
    if depth > 8:
        return [_VAR]
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, ast.JoinedStr):
        out = [""]
        for k, v in enumerate(node.values):
            if isinstance(v, ast.Constant):
                parts = [v.value] if isinstance(v.value, str) else ["*"]
            else:
                sub = (_alts(v.value, env, depth + 1) if isinstance(v, ast.FormattedValue) and v.conversion == -1
                       and v.format_spec is None else [_VAR])
                parts = sub if sub and all(_VAR not in x for x in sub) else [_LEAD if k == 0 else "*"]
            out = _cap([a + b for a in out for b in parts])
        return [(_VAR + s[s.index("/"):] if "/" in s else "*" + s[1:]) if s.startswith(_LEAD) else s for s in out]
    if isinstance(node, ast.IfExp):
        return _cap(_alts(node.body, env, depth + 1) + _alts(node.orelse, env, depth + 1))
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return _cap([s for v in node.values for s in _alts(v, env, depth + 1)])
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return _cap([s for e in node.elts for s in _alts(e, env, depth + 1)])
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
        a, b = _alts(node.left, env, depth + 1), _alts(node.right, env, depth + 1)
        if _is_seq(node.left, env) or _is_seq(node.right, env):
            return _cap(a + b)
        return _cap([x + y for x in a for y in b]) if isinstance(node.op, ast.Add) else [_VAR]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):              # Path(…) / 'x'
        return _join([_alts(node.left, env, depth + 1), _alts(node.right, env, depth + 1)])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):              # '…%s…' % x
        return _cap([re.sub(r"%[-#0 +]*\d*(?:\.\d+)?[sdirfx]", "*", s) for s in _alts(node.left, env, depth + 1)])
    if isinstance(node, ast.Name):
        if node.id in SCOPED_DIRS:
            return [_DIR + node.id + _DIR]
        out = []
        for v in env.get(node.id, ()):
            if v[0] in ("value", "elem"):
                out += _alts(v[1], env, depth + 1)
            elif v[0] == "unpack":
                out += [s for e in _element(v[1], v[2], env, depth + 1) for s in _alts(e, env, depth + 1)] or [_VAR]
            elif v[0] == "aug" and v[2] and _is_seq(v[1], env, depth + 1):          # NAMES += ('x',)
                out += _alts(v[1], env, depth + 1)
            else:                                                                    # 'var', 'import', s += '…'
                out.append(_VAR)
        return _cap(out) or [_VAR]
    if isinstance(node, ast.Call):
        f = node.func
        if _is_path_type(f, env):
            return _join([_alts(a, env, depth + 1) for a in node.args]) if node.args else ["."]
        if isinstance(f, ast.Name) and f.id in ("str", "list", "tuple", "sorted", "set") and len(node.args) == 1:
            return _alts(node.args[0], env, depth + 1)
        if isinstance(f, ast.Attribute) and f.attr == "join" and _is_os_path(f.value, env):
            return _join([_alts(a, env, depth + 1) for a in node.args])
        if isinstance(f, ast.Name) and _qual(f.id, env) in ("os.path.join", "posixpath.join"):
            return _join([_alts(a, env, depth + 1) for a in node.args])
        if isinstance(f, ast.Attribute) and f.attr == "format":
            return _cap([re.sub(r"\{[^{}]*\}", "*", s) for s in _alts(f.value, env, depth + 1)])
    return [_VAR]


def _kw(n: ast.Call, *names: str) -> ast.AST | None:
    return next((k.value for k in n.keywords if k.arg in names), None)


def _search(n: ast.Call, env: dict) -> tuple[str | None, list[str]]:
    """Вызов поиска файлов → ('helper', шаблоны find()/find_all() — от /kaggle/input/**/) или ('glob', полные шаблоны:
    glob.glob/iglob (root_dir= — префикс), Path(…).glob/rglob и x.glob/rglob (префикс — получатель, rglob — '**/')),
    иначе (None, [])."""
    f = n.func
    if isinstance(f, ast.Name):
        if f.id in FIND_HELPERS:
            kind = "helper"
        elif f.id in GLOB_FUNCS or _qual(f.id, env) in ("glob.glob", "glob.iglob"):
            kind = "module"
        else:
            return None, []
    elif isinstance(f, ast.Attribute) and f.attr in GLOB_FUNCS:
        r = f.value
        kind = "module" if isinstance(r, ast.Name) and (r.id == "glob" or _qual(r.id, env) == "glob") else "path"
    else:
        return None, []
    arg = n.args[0] if n.args else _kw(n, "pattern", "pathname")
    if arg is None:
        return None, []
    pats = _alts(arg, env)
    if kind == "helper":
        return "helper", pats
    if kind == "module":
        root = _kw(n, "root_dir")
        return "glob", (pats if root is None else _join([_alts(root, env), pats]))
    sub = "**/" if f.attr == "rglob" else ""
    return "glob", _join([_alts(f.value, env), [sub + s for s in pats]])


def _may_cover_input(s: str) -> bool:
    """Литеральный шаблон (относительный — от CWD) может найти файл внутри /kaggle/input: каталоги шаблона до имени
    покрывают /kaggle/input ('**' — да; иначе fnmatch по компонентам)."""
    prefix = posixpath.normpath(s if s.startswith("/") else f"{CWD}/{s}").split("/")[1:-1]
    for i, want in enumerate(INPUT_ROOT.split("/")[1:]):
        if i >= len(prefix):
            return False
        if "**" in prefix[i]:
            return True
        if not fnmatch.fnmatchcase(want, prefix[i]):
            return False
    return True


def _scope(s: str) -> str:
    """Где ищет полный шаблон s (по каталогам до имени): 'input' — может найти файл внутри /kaggle/input; 'scoped' —
    внутри папки одного входа (начинается с папки SCOPED_DIRS, без '..') или вне /kaggle/input; 'unknown' — папку скан
    не разрешил."""
    comps = s.split("/")
    if _DIR in s:
        head = comps[0]
        ok = (len(head) > 2 and head[0] == head[-1] == _DIR and _DIR not in head[1:-1] + "/".join(comps[1:])
              and _VAR not in s and ".." not in comps)
        return "scoped" if ok else "unknown"
    if _VAR in "/".join(comps[:-1]):
        return "unknown"
    return "input" if _may_cover_input(s) else "scoped"


def _classify(s: str, scope: str) -> str:
    """Полный шаблон s и где он ищет (_scope; у find() — область помощника) → категория find_targets."""
    comps = s.split("/")
    base, prefix = comps[-1], comps[:-1]
    if any(c.lower() == SLUG for c in prefix):       # поиск внутри нашего же выхода (find('casmi-sim-wheels/**/…'))
        return "own"
    if not base or _DIR in base or re.fullmatch(r"[*?]*", base):
        return "walks"
    if scope == "scoped":
        return "scoped"
    if _VAR in base or scope == "unknown":
        return "unresolved"
    return "global"


def _show(s: str) -> str:
    return re.sub(f"{_DIR}(\\w+){_DIR}", r"<\1>", s).replace(_VAR, "<var>")


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(ch): n for n in ast.walk(tree) for ch in ast.iter_child_nodes(n)}


def _loop_env(n: ast.AST, par: dict, env: dict) -> dict:
    """Переменные циклов вокруг узла n: в теле for (если тело её не переприсваивает) и в comprehension её значение —
    элемент итерируемого этого цикла, а не всё, что _env собрал по ноутбуку (например, with open(…) as _f в другой
    ячейке). Граница функции/lambda — стоп (позднее связывание замыканий)."""
    over: dict[str, list[tuple]] = {}
    child, cur = n, par.get(id(n))
    while cur is not None and not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        if (isinstance(cur, (ast.For, ast.AsyncFor)) and isinstance(cur.target, ast.Name)
                and any(child is b for b in cur.body) and cur.target.id not in over
                and cur.target.id not in _env([ast.Module(body=cur.body, type_ignores=[])])):
            over[cur.target.id] = [("elem", cur.iter)]
        elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = cur.generators
            k = next((i for i, g in enumerate(gens) if child is g), len(gens))   # видны цели генераторов до k
            for g in gens[:k]:
                if isinstance(g.target, ast.Name) and g.target.id not in over:
                    over[g.target.id] = [("elem", g.iter)]
        child, cur = cur, par.get(id(cur))
    return {**env, **over} if over else env


def find_targets(nb: Path = C16H_NB) -> dict[str, list[str]]:
    """AST-скан ячеек кода ноутбука и кода Python в его строках (_embedded; у каждого такого модуля свои имена и свой
    помощник find): шаблоны вызовов find/find_all (помощники — поиск по всем входам, если сам помощник не ищет только
    в папке SCOPED_DIRS) и glob/iglob/rglob (с получателем и root_dir=).
    → {'global': базовые имена (шаблоны fnmatch), которые ноутбук может найти по всем входам (find(), глобы, чей префикс
    покрывает /kaggle/input, кортежи *_FIND_NAMES) — в выходе их быть не должно; 'scoped': базовые имена поиска внутри
    папки одного входа (SCOPED_DIRS) или вне /kaggle/input — справочно: так ноутбук находит наши колёса
    (os.path.join(pkg, 'wheels', '*.whl.ice')); 'own': шаблоны поиска внутри папки с нашим слагом
    (find('casmi-sim-wheels/**/…')) — наш выход их и должен находить; 'walks': обходы деревьев ('*', '**/') и сам
    помощник find; 'unresolved': вызовы, где имя или папку поиска скан не разрешил (переменная, вызов) — цели неполны,
    kernel_cfg тогда останавливает сборку}."""
    groups, seen = [], set()

    def add(srcs: list[str], where: str, depth: int) -> None:
        trees = [ast.parse(s) for s in srcs]
        groups.append((where, list(zip(trees, srcs)), _env(trees)))
        if depth < EMBED_DEPTH:
            for t in trees:
                for e in _embedded(t):
                    if e not in seen:
                        seen.add(e)
                        add([e], "[код в строке] ", depth + 1)

    add(_cell_sources(nb), "", 0)
    found = {"global": set(), "scoped": set(), "own": set(), "walks": set(), "unresolved": set()}
    for where, items, env in groups:
        calls = []                                       # (вызов, исходник, внутри помощника find?, окружение)
        for tree, src in items:
            par = _parents(tree)
            inside = {id(x) for d in ast.walk(tree) if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and d.name in FIND_HELPERS for x in ast.walk(d)}
            for n in ast.walk(tree):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        els = t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]
                        for i, e in enumerate(els):
                            if isinstance(e, ast.Name) and e.id.endswith("_FIND_NAMES"):
                                vals = [n.value] if els == [t] else _element(n.value, i, env, 0)
                                for s in (x for v in vals for x in _alts(v, env)):
                                    if _VAR in s:
                                        found["unresolved"].add(where + (ast.get_source_segment(src, n) or e.id))
                                    else:
                                        found["global"].add(s.rsplit("/", 1)[-1])
                if isinstance(n, ast.Call):
                    calls.append((n, src, id(n) in inside, _loop_env(n, par, env)))
        # область помощника find этого модуля: 'scoped', только если все его глобы ищут в папке одного входа
        own_globs = [s for n, _, ins, e in calls if ins for s in _search(n, e)[1] if _search(n, e)[0] == "glob"]
        helper_scope = "scoped" if own_globs and all(_scope(s) == "scoped" for s in own_globs) else "input"
        for n, src, ins, e in calls:
            kind, pats = _search(n, e)
            for s in pats:
                cat = _classify(s, helper_scope if kind == "helper" else _scope(s))
                if cat == "unresolved" and ins:          # сам помощник find(): его вызовы сканируются как поиск
                    cat = "walks"
                if cat == "unresolved":
                    found[cat].add(where + (ast.get_source_segment(src, n) or _show(s)))
                elif cat in ("global", "scoped"):
                    found[cat].add(_show(s.rsplit("/", 1)[-1]))
                else:
                    found[cat].add(_show(s))
    return {k: sorted(v) for k, v in found.items()}


# ---------------- код кернела ----------------

# Код кернела (без .format: фигурные скобки как есть; __CONFIG__ — словарь сборки). Только stdlib. Из скачанного ничего
# не импортируется и не исполняется: колёса читаются только как zip (имена членов и тексты лицензий).
RUN = r'''"""casmi-sim-wheels (scripts/prepare_kaggle_simwheels.py): пять сторонних колёс site с PyPI под
закреплёнными sha256.

Колёса RDKit 2025.3.6 (cp312), pytorch_lightning, torchmetrics, lightning_utilities и einops — те же файлы, что ноутбук
сабмита ставит в site симулятора (пины sha256 — из direct_url.json pip нашего прогона c16h). По каждому: JSON PyPI этой
версии, запись 'urls' с тем же именем файла, дайджест PyPI = пину, ссылка https://files.pythonhosted.org, скачивание
потоком с пределом размера и времени в /tmp/simwheels, sha256 = пину. Только если прошли все пять —
/kaggle/working/wheels/<имя>.ice (файлы PyPI байт в байт; суффикс .ice, чтобы их не взяли как голые *.whl),
licenses/<dist>/** (лицензии из *.dist-info, лицензионные поля METADATA, для rdkit — имена библиотек rdkit.libs; всё
читается из zip без распаковки, код колёс не импортируется и не исполняется), NOTICE.md и simwheels_manifest.json (без
дат). simwheels_report.json — всегда, кроме случая, когда WORK и OUT пересекаются или OUT не создать.
"""
import email.parser, fnmatch, hashlib, http.client, json, os, platform, re, shutil, sys, time, traceback
import urllib.error, urllib.parse, urllib.request, zipfile

CFG = __CONFIG__
PINS = CFG["pins"]                  # [{project, version, filename, dist, sha256}], порядок docs/icr-design.md §1.2
FIND_TARGETS = CFG["find_targets"]  # базовые имена (fnmatch), которые ноутбук c16h ищет по всем входам
FORBIDDEN = CFG["forbidden"]        # FORBIDDEN scripts/prepare_kaggle_glr.py
UPSTREAM = CFG["upstream"]          # dist → {licence, url}: справочно, для NOTICE.md
SERVICE = CFG["service"]            # служебные файлы Kaggle в корне выхода (не наши: вне манифеста, имена проверяются)
# подмена источника (тесты) пишется в отчёт (index, files_base); --release принимает только настоящий PyPI
INDEX = os.environ.get("SIMWHEELS_INDEX", "https://pypi.org/pypi")
FILES_HOST = "files.pythonhosted.org"
FILES_BASE = f"https://{FILES_HOST}/"
MIRROR = os.environ.get("SIMWHEELS_FILES_MIRROR", "")   # тесты: file://<папка>/ вместо https://files.pythonhosted.org/
WORK = os.environ.get("SIMWHEELS_WORK", "/tmp/simwheels")
OUT = os.environ.get("SIMWHEELS_OUT", "/kaggle/working")
MANIFEST, REPORT, NOTICE = "simwheels_manifest.json", "simwheels_report.json", "NOTICE.md"
SUFFIX = ".ice"
UA = "casmi-sim-wheels/1 (Kaggle kernel; python-urllib)"
TIMEOUT = 60                        # секунд на операцию сокета
FETCH_DEADLINE = 900                # секунд на один fetch со всеми попытками (медленная отдача не тянет кернел)
TRIES = 3                           # попыток на сетевой сбой (отказы проверок не повторяются)
RETRY_SLEEP = 5
CHUNK = 1 << 20
MAX_JSON_BYTES = 8 << 20            # JSON версии проекта (в info — README целиком)
MAX_FILE_BYTES = 80 << 20           # одно колесо (RDKit cp312 manylinux — около 35 МБ)
MAX_METADATA_BYTES = 4 << 20
MAX_LICENCE_BYTES = 1 << 20         # один файл лицензии
MAX_LICENCE_TOTAL = 8 << 20         # все файлы лицензий одного колеса
MAX_LICENCE_FILES = 64
MAX_LIB_NAMES = 4000
LICENCE_HEADS = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")   # первый компонент пути внутри *.dist-info
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")


def log(*a):
    print(*a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(name):
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def vnorm(v):
    """Версия без незначащих нулей числовых компонент ('2025.03.6' → '2025.3.6'), как в именах файлов колёс."""
    return ".".join(str(int(x)) if x.isdigit() else x for x in str(v).strip().lower().lstrip("v").split("."))


def _short(x, n=2000):
    return x[:n] + "…" if isinstance(x, str) and len(x) > n else x


class Refused(Exception):
    """Проверка не прошла: повторять бессмысленно."""


# ---------- сеть ----------

class _SameOrigin(urllib.request.HTTPRedirectHandler):
    """Редирект — только в пределах той же схемы и хоста."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        a, b = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if (a.scheme, a.netloc) != (b.scheme, b.netloc):
            raise Refused(f"редирект {req.full_url} → {newurl}: другой хост")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(_SameOrigin)


def fetch(url, cap, base, dest=None):
    """GET url потоком, не больше cap байт: Content-Length больше cap — отказ до чтения тела, иначе чтение
    прерывается, как только набралось больше cap. Весь вызов со всеми попытками — не дольше FETCH_DEADLINE секунд
    (проверка перед каждым чтением; read1 — не больше одной операции сокета, то есть не дольше TIMEOUT), иначе отказ.
    Итоговый адрес (после редиректов) обязан начинаться с base. dest — файл (пишется через .part), иначе — bytes в
    памяти. Сетевые сбои (HTTP 5xx/429, URLError, тайм-аут) — до TRIES попыток; Refused не повторяется.
    → (данные или None, байт, итоговый адрес)."""
    last = None
    part = dest + ".part" if dest else None
    deadline = time.monotonic() + FETCH_DEADLINE
    for attempt in range(1, TRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with OPENER.open(req, timeout=TIMEOUT) as r:
                final = r.geturl()
                if not final.startswith(base):
                    raise Refused(f"{url}: итоговый адрес {final} вне {base}")
                declared = r.headers.get("Content-Length")
                if declared is not None and declared.strip().isdigit() and int(declared) > cap:
                    raise Refused(f"{url}: Content-Length {declared.strip()} больше предела {cap} байт")
                read = getattr(r, "read1", r.read)
                buf, n = bytearray(), 0
                f = open(part, "wb") if part else None
                try:
                    while True:
                        if time.monotonic() > deadline:
                            raise Refused(f"{url}: дольше {FETCH_DEADLINE} с — скачивание прервано")
                        b = read(CHUNK)
                        if not b:
                            break
                        n += len(b)
                        if n > cap:
                            raise Refused(f"{url}: больше предела {cap} байт — скачивание прервано")
                        if f:
                            f.write(b)
                        else:
                            buf += b
                finally:
                    if f:
                        f.close()
            if part:
                os.replace(part, dest)
            return (None if part else bytes(buf)), n, final
        except Refused:
            if part and os.path.exists(part):
                os.remove(part)
            raise
        except urllib.error.HTTPError as e:
            last = e
            if e.code < 500 and e.code != 429:
                raise Refused(f"{url}: HTTP {e.code} {e.reason}") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            last = e
        if part and os.path.exists(part):
            os.remove(part)
        log(f"   попытка {attempt}/{TRIES} {url}: {last!r}")
        if attempt < TRIES:
            if time.monotonic() + RETRY_SLEEP * attempt > deadline:
                raise Refused(f"{url}: дольше {FETCH_DEADLINE} с — после попытки {attempt}: {last!r}")
            time.sleep(RETRY_SLEEP * attempt)
    raise Refused(f"{url}: сеть, {TRIES} попыток: {last!r}")


def file_url(url, fn, mirror):
    """Ссылка из JSON PyPI: только https://files.pythonhosted.org/packages/…/<fn> (без логина, порта, query, '..').
    → адрес скачивания (с зеркалом тестов — mirror + путь)."""
    if not isinstance(url, str):
        raise Refused(f"ссылка {url!r}: не строка")
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or p.netloc != FILES_HOST:
        raise Refused(f"ссылка {url}: не https://{FILES_HOST}")
    segs = p.path.split("/")
    if (p.query or p.fragment or not p.path.startswith("/packages/") or ".." in segs
            or urllib.parse.unquote(segs[-1]) != fn):
        raise Refused(f"ссылка {url}: не /packages/…/{fn}")
    return mirror + p.path[1:] if mirror else url


def check_one(pin, rec, work, index, mirror):
    """Один закреплённый файл: JSON PyPI → запись 'urls' с этим именем → дайджест, ссылка, размер → скачивание →
    sha256. → путь к скачанному (в work/dl); любая неудача — исключение (причина — в отчёт)."""
    fn, want = pin["filename"], pin["sha256"].lower()
    url = f"{index}/{urllib.parse.quote(pin['project'])}/{urllib.parse.quote(pin['version'])}/json"
    rec.update(json_url=url, downloaded=False)
    raw, n, _ = fetch(url, MAX_JSON_BYTES, index + "/")
    rec.update(json_bytes=n, json_sha256=hashlib.sha256(raw).hexdigest())
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("info"), dict) or not isinstance(doc.get("urls"), list):
        raise Refused("JSON PyPI: нет info или urls")
    info = doc["info"]
    rec["info"] = {k: _short(info.get(k)) for k in ("name", "version", "license", "license_expression",
                                                    "license_files", "requires_python")}
    rec["info"]["license_classifiers"] = [c for c in info.get("classifiers") or ()
                                          if isinstance(c, str) and c.startswith("License ::")]
    if canon(info.get("name")) != canon(pin["project"]) or vnorm(info.get("version")) != vnorm(pin["version"]):
        raise Refused(f"JSON PyPI: {info.get('name')} {info.get('version')} ≠ {pin['project']} {pin['version']}")
    entries = [u for u in doc["urls"] if isinstance(u, dict)]
    rec["n_urls"] = len(entries)
    hits = [u for u in entries if u.get("filename") == fn]
    if len(hits) != 1:
        raise Refused(f"в urls JSON PyPI {'нет файла' if not hits else f'{len(hits)} записей файла'} {fn}")
    u = hits[0]
    dig = (u.get("digests") or {}).get("sha256")
    rec.update({k: u.get(k) for k in ("url", "size", "upload_time", "upload_time_iso_8601", "requires_python",
                                      "packagetype", "python_version", "yanked", "yanked_reason")})
    rec["pypi_sha256"] = dig
    if not isinstance(dig, str) or dig.lower() != want:
        raise Refused(f"дайджест PyPI {dig} ≠ пину {want}")
    src = file_url(u.get("url"), fn, mirror)
    size = u.get("size")
    if type(size) is not int or size <= 0 or size > MAX_FILE_BYTES:
        raise Refused(f"size в JSON {size!r}: не целое > 0 или больше предела {MAX_FILE_BYTES}")
    dest = os.path.join(work, "dl", fn)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    _, n, final = fetch(src, MAX_FILE_BYTES, mirror or FILES_BASE, dest)
    got = sha256(dest)
    rec.update(downloaded=True, bytes=n, sha256=got)
    if n != size:
        raise Refused(f"скачано {n} байт, в JSON size {size}")
    if got != want:
        raise Refused(f"sha256 скачанного {got} ≠ пину {want}")
    if not zipfile.is_zipfile(dest):
        raise Refused("не zip")
    return dest


# ---------- лицензии из zip (без распаковки) ----------

def clean_rel(rel):
    """Путь члена zip внутри *.dist-info → безопасный относительный ('a/b': компоненты SAFE, без '.', '..', пустых,
    '\\', абсолютных, длина ≤ 200) или None."""
    if not isinstance(rel, str) or not rel or len(rel) > 200 or "\\" in rel or rel.startswith("/"):
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") or not SAFE.fullmatch(p) for p in parts):
        return None
    return "/".join(parts)


def _read(z, info, cap):
    """Член zip, не больше cap байт (по заголовку и по факту — читается cap + 1). → bytes или None."""
    if info.file_size > cap:
        return None
    with z.open(info) as f:
        data = f.read(cap + 1)
    return None if len(data) > cap else data


def meta_licence(lines):
    """Короткая строка лицензии по полям METADATA (License-Expression, иначе короткий License, иначе классификатор)."""
    get = lambda k: [s.split(": ", 1)[1] for s in lines if s.startswith(k + ": ")]
    for v in get("License-Expression") + [x for x in get("License") if "\n" not in x and len(x) <= 60]:
        if v.strip():
            return v.strip()
    cls = [c.rsplit(" :: ", 1)[-1] for c in get("Classifier")]
    return "; ".join(cls) if cls else "see licenses/"


def licence_material(path, pin):
    """Лицензионные материалы колеса из zip: файлы LICENSE*/LICENCE*/COPYING*/NOTICE*/AUTHORS*/licenses/** из
    единственного *.dist-info (имена — clean_rel, иначе член отвергается), поля METADATA, имена библиотек каталогов
    *.libs/ (у rdkit — rdkit.libs). Ничего не распаковывается на диск и не импортируется.
    → ({rel: bytes} файлов, {rel: bytes} сгенерированных текстов, запись для отчёта)."""
    rec = {"files": [], "rejected": [], "metadata": [], "libs": {}}
    files, texts, total = {}, {}, 0
    with zipfile.ZipFile(path) as z:
        infos = sorted(z.infolist(), key=lambda i: i.filename)
        tops = sorted({i.filename.split("/", 1)[0] for i in infos
                       if "/" in i.filename and i.filename.split("/", 1)[0].endswith(".dist-info")})
        if len(tops) != 1:
            raise Refused(f"{pin['filename']}: каталогов *.dist-info {len(tops)}: {tops[:5]}")
        di = tops[0]
        rec.update(dist_info=di, dist_info_as_expected=di == f"{pin['dist']}-{pin['version']}.dist-info")
        for i in infos:
            name = i.filename
            if i.is_dir() or not name.startswith(di + "/"):
                continue
            rel = name[len(di) + 1:]
            if not rel.split("/", 1)[0].upper().startswith(LICENCE_HEADS):
                continue
            clean, why, data = clean_rel(rel), None, None
            if clean is None:
                why = "имя"
            elif clean in files:
                why = "повтор"
            elif len(files) >= MAX_LICENCE_FILES:
                why = "больше MAX_LICENCE_FILES"
            else:
                data = _read(z, i, MAX_LICENCE_BYTES)
                if data is None or total + len(data) > MAX_LICENCE_TOTAL:
                    why = "размер"
            if why:
                rec["rejected"].append({"member": name, "reason": why})
                log(f"   {pin['dist']}: член {name!r} отвергнут ({why})")
                continue
            total += len(data)
            files[clean] = data
        try:
            mi = z.getinfo(di + "/METADATA")
        except KeyError:
            raise Refused(f"{pin['filename']}: нет {di}/METADATA") from None
        raw = _read(z, mi, MAX_METADATA_BYTES)
        if raw is None:
            raise Refused(f"{pin['filename']}: METADATA больше {MAX_METADATA_BYTES} байт")
        msg = email.parser.HeaderParser().parsestr(raw.decode("utf-8", errors="replace"))
        if canon(msg.get("Name")) != canon(pin["project"]) or vnorm(msg.get("Version")) != vnorm(pin["version"]):
            raise Refused(f"{pin['filename']}: METADATA {msg.get('Name')} {msg.get('Version')}")
        lines = [f"{k}: {v}" for k in ("Name", "Version", "License", "License-Expression", "License-File")
                 for v in msg.get_all(k) or ()]
        lines += [f"Classifier: {v}" for v in msg.get_all("Classifier") or () if str(v).startswith("License ::")]
        rec["metadata"] = lines
        # сами лицензионные поля (не Name/Version, не License-File — это лишь ссылка на файл), непустые и не UNKNOWN
        rec["licence_fields"] = [s for s in lines if s.split(": ", 1)[0] in ("License", "License-Expression",
                                                                             "Classifier")
                                 and s.split(": ", 1)[1].strip().upper() not in ("", "UNKNOWN")]
        texts["METADATA.license.txt"] = (
            f"# {pin['filename']}: licence fields of {di}/METADATA, verbatim / лицензионные поля METADATA без "
            "изменений\n" + "".join(s + "\n" for s in lines)).encode("utf-8")
        libs = {}
        for i in infos:
            top, _, rest = i.filename.partition("/")
            if top.endswith(".libs") and rest.strip("/"):
                libs.setdefault(top, set()).add(rest.split("/", 1)[0])
        for top, names in sorted(libs.items()):
            good = sorted(n for n in names if SAFE.fullmatch(n))
            rec["rejected"] += [{"member": f"{top}/{n}", "reason": "имя библиотеки"} for n in sorted(names - set(good))]
            if not SAFE.fullmatch(top) or len(good) > MAX_LIB_NAMES:
                rec["rejected"].append({"member": top, "reason": "каталог библиотек"})
                continue
            rec["libs"][top] = good
            texts[f"{top}.txt"] = (
                f"# {pin['filename']}: shared libraries bundled under {top}/ (names only; they carry their own "
                f"licences) / разделяемые библиотеки в {top}/ (только имена)\n" + "".join(n + "\n" for n in good)
            ).encode("utf-8")
    if set(files) & set(texts):
        raise Refused(f"{pin['filename']}: имена лицензий совпали со сгенерированными: "
                      f"{sorted(set(files) & set(texts))}")
    if not files and not rec["licence_fields"]:
        raise Refused(f"{pin['filename']}: ни файлов лицензий в {di}, ни лицензионных полей METADATA "
                      "(License / License-Expression / классификаторов License ::)")
    rec["files"] = sorted(files)
    rec["generated"] = sorted(texts)
    if pin["dist"] == "rdkit" and not rec["libs"]:
        log(f"   {pin['dist']}: каталога rdkit.libs нет (справочно)")
    return files, texts, rec


def write_licences(out, pin, files, texts):
    base = os.path.join(out, "licenses", pin["dist"])
    real = os.path.realpath(base)
    for rel, data in sorted({**files, **texts}.items()):
        dest = os.path.join(base, *rel.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.realpath(dest).startswith(real + os.sep):
            raise Refused(f"{rel}: путь вне {base}")
        with open(dest, "xb") as f:
            f.write(data)


# ---------- выходы ----------

def name_problems(rels, pins=None, targets=None, forbidden=None):
    """Имена выхода, которые ноутбук мог бы подобрать сам. Каждый компонент пути (без учёта регистра) — не цель
    find()/glob() ноутбука c16h по всем входам (fnmatch) и не FORBIDDEN; нигде нет голого *.whl; '.whl' — только в
    wheels/, и там ровно <файл пина>.whl.ice. → список проблем (пусто — чисто)."""
    pins = PINS if pins is None else pins
    targets = FIND_TARGETS if targets is None else targets
    forbidden = FORBIDDEN if forbidden is None else forbidden
    want = {f"wheels/{p['filename']}{SUFFIX}" for p in pins}
    low_forbidden = {f.lower() for f in forbidden}
    bad = []
    for rel in sorted(set(rels)):
        parts = rel.split("/")
        for c in parts:
            lc = c.lower()
            hit = [t for t in targets if fnmatch.fnmatchcase(lc, t.lower())]
            if hit:
                bad.append(f"{rel}: '{c}' — цель find()/glob() ноутбука {hit[:3]}")
            if lc in low_forbidden:
                bad.append(f"{rel}: '{c}' — FORBIDDEN")
            if lc.endswith(".whl"):
                bad.append(f"{rel}: голое *.whl")
        if parts[0] == "wheels" and rel not in want:
            bad.append(f"{rel}: в wheels/ не файл пина")
        if parts[0] != "wheels" and ".whl" in rel.lower():
            bad.append(f"{rel}: '.whl' вне wheels/")
    return bad


def output_files(out):
    rels = []
    for d, dirs, names in os.walk(out):
        dirs.sort()
        for n in sorted(names):
            rels.append(os.path.relpath(os.path.join(d, n), out).replace(os.sep, "/"))
    return sorted(rels)


def is_service(rel):
    return "/" not in rel and any(fnmatch.fnmatchcase(rel, s) for s in SERVICE)


def manifest(out):
    """{"format": 1, "files": {rel: {sha256, bytes}}} по всем файлам out, кроме манифеста, отчёта и служебных файлов
    Kaggle (SERVICE, только в корне)."""
    files = {}
    for rel in output_files(out):
        if rel not in (MANIFEST, REPORT) and not is_service(rel):
            p = os.path.join(out, *rel.split("/"))
            files[rel] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    return {"format": 1, "files": files}


def notice(res, pins):
    """NOTICE.md: без дат и без данных JSON PyPI — зависит только от пинов и содержимого колёс."""
    rows = []
    for p in pins:
        lic = res["files"][p["filename"]]["licence_material"]
        up = UPSTREAM.get(p["dist"], {})
        cell = f"{up.get('licence', '?')} (METADATA: {meta_licence(lic['metadata'])})".replace("|", "\\|")
        rows.append(f"| `wheels/{p['filename']}{SUFFIX}` | [{p['project']} {p['version']}]"
                    f"(https://pypi.org/project/{p['project']}/{p['version']}/) | {up.get('url', '?')} | {cell} | "
                    f"`{p['sha256']}` |")
    nl = "\n"
    return f"""# casmi-sim-wheels — third-party wheels / сторонние колёса

**English.** `wheels/` holds five third-party Python wheels that the CASMI 2026 submission notebook of team RUBlevka
installs into the site of the spectrum simulator. Each file is an unmodified artifact downloaded from PyPI by the
Kaggle kernel `{CFG['kernel']}`; its sha256 equals both the digest published by PyPI and our pin. The only change is
the file name: the suffix `.ice` is appended (`<name>.whl.ice`) so that neither Kaggle nor our notebook picks the files
up as bare `*.whl` wheels; the notebook strips the suffix before `pip install --no-index --no-deps`. The wheels are not
repackaged, and this kernel did not import or run any code from them. Each wheel stays under its own licence (table
below). The licence files shipped in each wheel's `*.dist-info`, the licence fields of its METADATA and, for RDKit, the
names of the shared libraries bundled under `rdkit.libs/` (which carry their own licences) are copied to
`licenses/<dist>/`.

**Русский.** В `wheels/` — пять сторонних колёс Python, которые ноутбук сабмита команды RUBlevka (CASMI 2026) ставит в
site симулятора спектров. Каждый файл — неизменённый артефакт PyPI, скачанный кернелом Kaggle `{CFG['kernel']}`; его
sha256 равен и дайджесту, опубликованному PyPI, и нашему пину. Изменено только имя: добавлен суффикс `.ice`
(`<имя>.whl.ice`), чтобы ни Kaggle, ни наш ноутбук не подхватили файлы как голые `*.whl`; ноутбук снимает суффикс перед
`pip install --no-index --no-deps`. Колёса не перепакованы, их код этим кернелом не импортировался и не запускался.
Каждое колесо — под своей лицензией (таблица ниже). Файлы лицензий из `*.dist-info` колеса, лицензионные поля его
METADATA и для RDKit — имена разделяемых библиотек из `rdkit.libs/` (у них свои лицензии) лежат в `licenses/<dist>/`.

| file | PyPI | upstream | licence | sha256 (PyPI digest = pin) |
|---|---|---|---|---|
{nl.join(rows)}

Pins / пины: docs/icr-design.md §1.2 of our repository (sha256 recorded by pip in `direct_url.json` of our submission
run). Provenance (PyPI JSON, upload times, sizes) / провенанс: `{REPORT}`.
Files with sha256 / файлы с sha256: `{MANIFEST}`.
"""


def clear_outputs(out):
    for d in ("wheels", "licenses"):
        shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    for n in (NOTICE, MANIFEST):
        p = os.path.join(out, n)
        if os.path.isfile(p):
            os.remove(p)


def check_dirs(work, out):
    w, o = os.path.realpath(work), os.path.realpath(out)
    if w == o or w.startswith(o.rstrip(os.sep) + os.sep) or o.startswith(w.rstrip(os.sep) + os.sep):
        raise ValueError(f"WORK {work} и OUT {out} пересекаются: скачанное не должно попасть в выходы кернела")


def prepare_dirs(work, out):
    """WORK — свежая папка вне OUT (скачанное живёт только там); из OUT убираются старые выходы кернела."""
    check_dirs(work, out)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.makedirs(out, exist_ok=True)
    clear_outputs(out)
    if os.path.isfile(os.path.join(out, REPORT)):
        os.remove(os.path.join(out, REPORT))


def publish(res, out, got, pins):
    """Все файлы прошли: лицензии (из zip в WORK), колёса с суффиксом .ice (sha256 копии = пину), NOTICE.md,
    проверка имён и состава выхода, манифест. → sha256 манифеста."""
    wd = os.path.join(out, "wheels")
    os.makedirs(wd)
    for p in pins:
        fn = p["filename"]
        files, texts, lic = licence_material(got[fn], p)
        res["files"][fn]["licence_material"] = lic
        dst = os.path.join(wd, fn + SUFFIX)
        shutil.copyfile(got[fn], dst)
        if sha256(dst) != p["sha256"]:
            raise Refused(f"{dst}: sha256 копии ≠ пину")
        write_licences(out, p, files, texts)
        log(f"   {fn}{SUFFIX}; licenses/{p['dist']}: {len(files)} файлов лицензий, {len(lic['metadata'])} полей "
            f"METADATA, библиотеки {[(k, len(v)) for k, v in lic['libs'].items()]}, отвергнуто {len(lic['rejected'])}")
    with open(os.path.join(out, NOTICE), "w", encoding="utf-8") as f:
        f.write(notice(res, pins))
    man = manifest(out)
    rels = sorted(man["files"])
    extra = [r for r in rels if r != NOTICE and r.split("/")[0] not in ("wheels", "licenses")]
    bad = name_problems(output_files(out) + [MANIFEST, REPORT], pins) + [f"{r}: чужой файл в выходе" for r in extra]
    res["checks"]["names"] = {"ok": not bad, "n_files": len(rels), "problems": bad[:50]}
    if bad:
        raise Refused(f"имена выхода: {bad[:5]}")
    text = json.dumps(man, indent=1, sort_keys=True) + "\n"
    with open(os.path.join(out, MANIFEST), "w", encoding="utf-8") as f:
        f.write(text)
    res["n_files"] = len(rels)
    res["bytes"] = sum(v["bytes"] for v in man["files"].values())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(work=None, out=None, index=None, mirror=None, pins=None):
    """pins — подмена sha256 {имя файла: sha256} (тесты); index / mirror — фальшивый PyPI (тесты)."""
    work, out = work or WORK, out or OUT
    index = (index or INDEX).rstrip("/")
    mirror = MIRROR if mirror is None else mirror
    pins = [dict(p, sha256=(pins or {}).get(p["filename"], p["sha256"])) for p in PINS]
    t0 = time.time()
    res = {"verdict": "FAIL", "n_ok": 0, "n_pins": len(pins), "manifest_sha256": None,
           "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "python": sys.version.split()[0],
           "platform": platform.platform(), "kernel": CFG["kernel"], "index": index, "files_base": mirror or FILES_BASE,
           "limits": {"json": MAX_JSON_BYTES, "file": MAX_FILE_BYTES, "licence": MAX_LICENCE_BYTES,
                      "licence_total": MAX_LICENCE_TOTAL, "fetch_seconds": FETCH_DEADLINE},
           "pins": {p["filename"]: p["sha256"] for p in pins},
           "files": {p["filename"]: {"project": p["project"], "version": p["version"], "ok": False} for p in pins},
           "find_targets": len(FIND_TARGETS), "find_scan": CFG.get("find_scan"), "checks": {}}
    log("python", res["python"], "| index:", index, "| files:", res["files_base"], "| work:", work, "| out:", out)
    # dirs_ok — WORK и OUT не пересекаются: тогда отчёт пишется всегда (и при сбое подготовки папок), WORK убирается
    error, dirs_ok, man_sha, got = None, False, None, {}
    try:
        check_dirs(work, out)
        dirs_ok = True
        prepare_dirs(work, out)
        for p in pins:
            rec = res["files"][p["filename"]]
            log(f"== {p['filename']}")
            try:
                got[p["filename"]] = check_one(p, rec, work, index, mirror)
                rec["ok"] = True
                log(f"   ok: {rec['bytes']} байт, sha256 {rec['sha256']} (= PyPI = пин), загружен на PyPI "
                    f"{rec.get('upload_time')}, requires_python {rec.get('requires_python')!r}")
            except Exception as e:
                rec["error"] = str(e) if isinstance(e, Refused) else repr(e)
                log(f"   ОШИБКА: {rec['error']}")
        res["n_ok"] = len(got)
        if len(got) == len(pins):
            man_sha = publish(res, out, got, pins)
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        error = res["error"] = str(e) if isinstance(e, Refused) else repr(e)
        res["traceback"] = traceback.format_exc()
        man_sha = None
    finally:
        if dirs_ok:
            shutil.rmtree(work, ignore_errors=True)
            res["work_removed"] = not os.path.exists(work)
    ok = error is None and man_sha is not None
    res.update(verdict="PASS" if ok else "FAIL", manifest_sha256=man_sha if ok else None,
               seconds=round(time.time() - t0, 1))
    if dirs_ok:
        try:
            os.makedirs(out, exist_ok=True)
            if not ok:
                clear_outputs(out)          # без PASS в выходе только отчёт
            with open(os.path.join(out, REPORT), "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=1, default=str)
        except Exception as e:
            traceback.print_exc(file=sys.stdout)
            res.update(verdict="FAIL", manifest_sha256=None, error=repr(e))
            clear_outputs(out)
    log("\n" + "=" * 40 + " ИТОГ " + "=" * 40)
    for p in pins:
        r = res["files"][p["filename"]]
        log(f"  {'PASS' if r['ok'] else 'FAIL'}  {p['filename']}" + ("" if r["ok"] else f": {r.get('error')}"))
    if res.get("error"):
        log(f"  FAIL  {res['error']}")
    log(f"SIMWHEELS VERDICT: {res['verdict']} n_ok={res['n_ok']}/{len(pins)} "
        f"manifest={res['manifest_sha256'] or '-'}")
    return res


if __name__ == "__main__":
    main()
'''


def kernel_cfg(user: str = "kratosyan", nb: Path = C16H_NB, targets: list[str] | None = None) -> dict:
    """Словарь сборки для run.py; targets=None — скан ноутбука c16h (нет ноутбука или скан неполон — SystemExit),
    остальное из скана (scoped, own, walks) — в find_scan, справочно (кернел пишет его в отчёт)."""
    scan = None
    if targets is None:
        if not Path(nb).exists():
            raise SystemExit(f"нет ноутбука {nb}: цели find() не построить (сначала собрать e006 c16h)")
        ft = find_targets(nb)
        if ft["unresolved"]:
            raise SystemExit(f"{nb}: скан не разрешил имя или папку поиска — цели find() неполны (разобрать вручную; "
                             "папка одного входа — в SCOPED_DIRS):\n  " + "\n  ".join(ft["unresolved"]))
        targets = ft["global"]
        scan = {"notebook": Path(nb).name, "scoped": ft["scoped"], "own": ft["own"], "walks": ft["walks"]}
    return {"kernel": f"{user}/{SLUG}", "pins": pin_dicts(), "find_targets": sorted(targets), "find_scan": scan,
            "forbidden": sorted(FORBIDDEN), "upstream": UPSTREAM, "service": list(SERVICE)}


def run_source(cfg: dict) -> str:
    src = RUN.replace("__CONFIG__", pprint.pformat(cfg, width=110, sort_dicts=True))
    compile(src, "run.py", "exec")
    return src


def _ns(cfg: dict | None = None) -> dict:
    """Код кернела как модуль (без запуска main) — для самопроверки, проверки имён и тестов."""
    ns = {"__name__": "simwheels_run"}
    exec(compile(run_source(cfg or kernel_cfg()), "simwheels_run.py", "exec"), ns)
    return ns


def planned_names(pins: list[dict] | None = None) -> list[str]:
    """Имена выхода, известные до запуска: колёса, служебные файлы кернела и Kaggle, сгенерированные тексты лицензий,
    типичные имена файлов лицензий *.dist-info."""
    pins = pins or pin_dicts()
    names = [f"wheels/{p['filename']}{SUFFIX}" for p in pins] + ["NOTICE.md", MANIFEST, REPORT] + list(SERVICE)
    for p in pins:
        names += [f"licenses/{p['dist']}/{n}" for n in ("METADATA.license.txt",) + TYPICAL_LICENCE_FILES]
    names.append("licenses/rdkit/rdkit.libs.txt")
    return sorted(set(names))


def check_plan(cfg: dict, names: list[str] | None = None) -> None:
    bad = _ns(cfg)["name_problems"](names if names is not None else planned_names(cfg["pins"]))
    if bad:
        raise SystemExit("casmi-sim-wheels: имена выхода совпадают с целями find() ноутбука c16h / FORBIDDEN:\n  "
                         + "\n  ".join(bad))


# ---------------- самопроверка: фальшивый PyPI (file://) ----------------

ZIP_TIME = (2020, 1, 1, 0, 0, 0)
CODE_MARKER = "SIMWHEELS-FIXTURE-CODE-EXECUTED"


def _wheel(path: Path, pin: dict, evil: bool = False, bare: bool = False) -> None:
    """Крошечное «колесо» с именем и dist-info настоящего (байты не зависят от папки фикстуры): код пакета при импорте
    печатает CODE_MARKER (кернел его не импортирует), METADATA с лицензионными полями (и строкой 'License:' в теле
    описания — не поле), файлы лицензий в разных раскладках, у rdkit — rdkit.libs/ (несжатые псевдослучайные байты:
    колесо больше 3000 байт). evil — члены '…dist-info/licenses/../../../x' и '…dist-info/licenses\\..\\..\\y';
    bare — ни файлов лицензий, ни лицензионных полей METADATA (License: UNKNOWN не в счёт)."""
    import zipfile

    dist, ver = pin["dist"], pin["version"]
    di = f"{dist}-{ver}.dist-info"
    lic = UPSTREAM[dist]["licence"]
    fields = ("License: UNKNOWN\n" if bare else f"License-Expression: {lic}\nLicense-File: LICENSE\n"
              f"Classifier: License :: OSI Approved :: {lic} (fake)\n")
    members = {
        f"{dist}/__init__.py": f"print({CODE_MARKER!r}, {dist!r}, flush=True)\n",
        f"{di}/METADATA": (f"Metadata-Version: 2.4\nName: {pin['project']}\nVersion: {ver}\nSummary: fake {dist}\n"
                           + fields + "Classifier: Programming Language :: Python :: 3\nRequires-Python: >=3.9\n\n"
                           f"Long description of {dist}.\nLicense: not-a-header (body)\n"),
        f"{di}/WHEEL": "Wheel-Version: 1.0\nGenerator: fake\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{di}/RECORD": f"{dist}/__init__.py,,\n",
        f"{di}/top_level.txt": f"{dist}\n",
    }
    if dist == "einops":
        members[f"{di}/licenses/LICENSE"] = f"MIT License (fake) for {dist}\n"
    elif dist == "rdkit":
        members[f"{di}/LICENSE"] = "BSD 3-Clause License (fake) for rdkit\n"
        members["LICENSE"] = "top-level licence outside dist-info: not copied\n"
    else:
        members[f"{di}/LICENSE"] = f"Apache License 2.0 (fake) for {dist}\n"
        members[f"{di}/NOTICE"] = f"NOTICE (fake) for {dist}\n"
        if dist == "torchmetrics":
            members[f"{di}/AUTHORS.md"] = "fake authors\n"
            members[f"{di}/licenses/sub/COPYING.txt"] = "nested licence file\n"
    if bare:
        members = {k: v for k, v in members.items() if not k.startswith((f"{di}/LICENSE", f"{di}/licenses/"))}
    if evil:
        members[f"{di}/licenses/../../../x"] = "evil: must not leave licenses/\n"
        members[f"{di}/licenses\\..\\..\\y"] = "evil: backslashes\n"
    with zipfile.ZipFile(path, "w") as z:
        for name, text in sorted(members.items()):
            z.writestr(zipfile.ZipInfo(name, ZIP_TIME), text, compress_type=zipfile.ZIP_DEFLATED)
        if dist == "rdkit":
            for lib in ("libRDKitRDGeneral-0a1b2c3d.so.1.2025.03.6", "libboost_serialization-4e5f6a7b.so.1.85.0"):
                blob = b"".join(hashlib.sha256(f"{lib}{i}".encode()).digest() for i in range(64))
                z.writestr(zipfile.ZipInfo(f"rdkit.libs/{lib}", ZIP_TIME), blob, compress_type=zipfile.ZIP_STORED)


def make_fixture(root: Path, mutate: str | None = None) -> dict:
    """Фальшивый PyPI под root: pypi/<проект>/<версия>/json (как JSON API: info + urls, с записями-приманками других
    файлов того же проекта) и files/packages/…/<файл> (зеркало https://files.pythonhosted.org/). Колёса — _wheel с
    настоящими именами файлов пинов; их sha256 — пины для main(pins=…).
    mutate: 'json_sha' — дайджест torchmetrics в JSON ≠ файлу; 'file_sha' — файл einops на зеркале подменён (тот же
    размер); 'host' — ссылка rdkit на чужой хост; 'http' — ссылка lightning_utilities по http; 'missing' — записи
    колеса pytorch_lightning в urls нет (sdist есть); 'size_lie' — size rdkit в JSON 2000 при файле больше;
    'evil_member' — в einops члены с '..' и '\\' в именах лицензий; 'no_licence' — einops без файлов лицензий и без
    лицензионных полей METADATA."""
    root = Path(root)
    pins = pin_dicts()
    fx = {"root": str(root), "index": "file://" + str(root / "pypi"), "mirror": "file://" + str(root / "files") + "/",
          "pins": {}, "wheels": {}}
    for k, p in enumerate(pins):
        fn = p["filename"]
        tmp = root / "build" / fn
        tmp.parent.mkdir(parents=True, exist_ok=True)
        _wheel(tmp, p, evil=mutate == "evil_member" and p["dist"] == "einops",
               bare=mutate == "no_licence" and p["dist"] == "einops")
        data = tmp.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rel = f"packages/{sha[:2]}/{sha[2:4]}/{sha[4:]}/{fn}"
        dest = root / "files" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        fx["pins"][fn], fx["wheels"][fn] = sha, str(dest)
        entry = {"filename": fn, "url": "https://files.pythonhosted.org/" + rel, "size": len(data),
                 "digests": {"sha256": sha, "md5": hashlib.md5(data).hexdigest(),
                             "blake2b_256": hashlib.blake2b(data, digest_size=32).hexdigest()},
                 "upload_time": f"2025-0{k + 1}-1{k}T10:00:00",
                 "upload_time_iso_8601": f"2025-0{k + 1}-1{k}T10:00:00.1Z", "requires_python": ">=3.9",
                 "packagetype": "bdist_wheel", "python_version": "py3", "yanked": False, "yanked_reason": None}
        sdist = p["filename"].split("-py3-")[0].split("-cp312-")[0] + ".tar.gz"
        decoy = dict(entry, filename=sdist, url=f"https://files.pythonhosted.org/packages/00/00/decoy/{sdist}",
                     packagetype="sdist", digests={"sha256": "0" * 64}, size=123)
        urls = [decoy, entry]
        if p["dist"] == "rdkit":
            other = fn.replace("cp312-cp312", "cp311-cp311")
            urls.insert(0, dict(entry, filename=other, url=f"https://files.pythonhosted.org/packages/11/11/x/{other}",
                                digests={"sha256": "1" * 64}))
        if mutate == "json_sha" and p["dist"] == "torchmetrics":
            entry["digests"] = dict(entry["digests"], sha256="f" * 64)
        if mutate == "file_sha" and p["dist"] == "einops":
            bad = bytearray(data)
            bad[len(bad) // 2] ^= 1
            dest.write_bytes(bytes(bad))
        if mutate == "host" and p["dist"] == "rdkit":
            entry["url"] = "https://files.pythonhosted.org.evil.example/" + rel
        if mutate == "http" and p["dist"] == "lightning_utilities":
            entry["url"] = "http://files.pythonhosted.org/" + rel
        if mutate == "missing" and p["dist"] == "pytorch_lightning":
            urls.remove(entry)
        if mutate == "size_lie" and p["dist"] == "rdkit":
            entry["size"] = 2000
        info = {"name": p["project"], "version": p["version"], "license": None,
                "license_expression": UPSTREAM[p["dist"]]["licence"], "requires_python": ">=3.9",
                "classifiers": [f"License :: OSI Approved :: {UPSTREAM[p['dist']]['licence']} (fake)",
                                "Programming Language :: Python :: 3"],
                "description": f"README of {p['dist']} " * 20}
        j = root / "pypi" / p["project"] / p["version"] / "json"
        j.parent.mkdir(parents=True, exist_ok=True)
        j.write_text(json.dumps({"info": info, "urls": urls, "vulnerabilities": []}, indent=1))
    shutil.rmtree(root / "build")
    return fx


def run_fixture(fx: dict, tmp: Path, ns: dict | None = None, **kw) -> tuple[dict, dict]:
    """main() кернела (свежее пространство имён, без пауз между попытками) на фальшивом PyPI → (ns, result)."""
    ns = ns or _ns()
    ns["RETRY_SLEEP"] = 0
    args = dict(work=str(Path(tmp) / "work"), out=str(Path(tmp) / "out"), index=fx["index"], mirror=fx["mirror"],
                pins=fx["pins"])
    args.update(kw)
    return ns, ns["main"](**args)


def out_files(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in Path(out).rglob("*") if p.is_file())


# ожидаемые файлы лицензий фальшивых колёс (кроме сгенерированного METADATA.license.txt)
FIXTURE_LICENCES = {
    "rdkit": ["LICENSE", "METADATA.license.txt", "rdkit.libs.txt"],
    "pytorch_lightning": ["LICENSE", "METADATA.license.txt", "NOTICE"],
    "torchmetrics": ["AUTHORS.md", "LICENSE", "METADATA.license.txt", "NOTICE", "licenses/sub/COPYING.txt"],
    "lightning_utilities": ["LICENSE", "METADATA.license.txt", "NOTICE"],
    "einops": ["METADATA.license.txt", "licenses/LICENSE"],
}


def expected_outputs(pins: list[dict] | None = None) -> list[str]:
    pins = pins or pin_dicts()
    rels = [f"wheels/{p['filename']}{SUFFIX}" for p in pins] + ["NOTICE.md", MANIFEST, REPORT]
    rels += [f"licenses/{d}/{n}" for d, ns in FIXTURE_LICENCES.items() for n in ns]
    return sorted(rels)


def _quiet(fn, *a, **kw):
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **kw)
    return r, buf.getvalue()


def _last(text: str) -> str:
    return text.rstrip("\n").splitlines()[-1]


def selftest() -> None:
    """Код кернела на фальшивом PyPI (file://): PASS (выходы, манифест, лицензии, имена против целей find() c16h,
    код колёс не исполнен), детерминизм манифеста (два прогона — один sha), FAIL при чужом дайджесте JSON, подменённом
    файле, чужом хосте и http, отсутствии файла в urls, превышении предела размера (по JSON и по Content-Length),
    отвергнутые члены с '..' и '\\' в именах лицензий (PASS, ничего вне licenses/<dist>)."""
    import tempfile

    pins = pin_dicts()
    cfg = kernel_cfg()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        fx = make_fixture(tmp / "fx")
        (ns, res), log = _quiet(run_fixture, fx, tmp / "r1", _ns(cfg))
        out = tmp / "r1" / "out"
        assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
        man_sha = hashlib.sha256((out / MANIFEST).read_bytes()).hexdigest()
        assert _last(log) == f"SIMWHEELS VERDICT: PASS n_ok=5/5 manifest={man_sha}", _last(log)
        assert res["manifest_sha256"] == man_sha and res["work_removed"] and not (tmp / "r1" / "work").exists()
        assert out_files(out) == expected_outputs(pins), out_files(out)
        for p in pins:
            w = out / "wheels" / (p["filename"] + SUFFIX)
            assert w.read_bytes() == Path(fx["wheels"][p["filename"]]).read_bytes()
            r = res["files"][p["filename"]]
            assert r["ok"] and r["sha256"] == r["pypi_sha256"] == fx["pins"][p["filename"]] and r["upload_time"]
            assert r["licence_material"]["dist_info_as_expected"] and not r["licence_material"]["rejected"]
        man = json.loads((out / MANIFEST).read_text())
        assert man["format"] == 1 and sorted(man["files"]) == sorted(set(expected_outputs(pins)) - {MANIFEST, REPORT})
        assert all(hashlib.sha256((out / r).read_bytes()).hexdigest() == h["sha256"] for r, h in man["files"].items())
        assert not any(n.lower().endswith(".whl") for n in out_files(out))
        assert ns["name_problems"](out_files(out)) == [], ns["name_problems"](out_files(out))
        assert CODE_MARKER not in log                                                   # код колёс не исполнялся
        meta = (out / "licenses" / "einops" / "METADATA.license.txt").read_text()
        assert "License-Expression: MIT" in meta and "not-a-header" not in meta and "Programming" not in meta
        libs = (out / "licenses" / "rdkit" / "rdkit.libs.txt").read_text().splitlines()[1:]
        assert libs == ["libRDKitRDGeneral-0a1b2c3d.so.1.2025.03.6", "libboost_serialization-4e5f6a7b.so.1.85.0"]
        notice = (out / "NOTICE.md").read_text()
        assert all(p["sha256"] not in notice and fx["pins"][p["filename"]] in notice for p in pins)
        assert "BSD-3-Clause" in notice and "Apache-2.0" in notice and ".whl.ice" in notice and "Русский" in notice
        print("PASS: 5 колёс .whl.ice, лицензии, NOTICE.md, манифест; имена чистые, код колёс не исполнялся: ok")

        (ns, res2), log2 = _quiet(run_fixture, fx, tmp / "r2", _ns(cfg))
        assert res2["manifest_sha256"] == man_sha and _last(log2) == _last(log)
        assert (tmp / "r2" / "out" / MANIFEST).read_bytes() == (out / MANIFEST).read_bytes()
        assert (tmp / "r2" / "out" / "NOTICE.md").read_bytes() == (out / "NOTICE.md").read_bytes()
        fx3 = make_fixture(tmp / "fx3")                     # колёса фикстуры не зависят от её папки
        (ns, res3), _ = _quiet(run_fixture, fx3, tmp / "r3", _ns(cfg))
        assert fx3["pins"] == fx["pins"] and res3["manifest_sha256"] == man_sha
        print(f"детерминизм: три прогона (два фальшивых PyPI) — манифест {man_sha[:12]}…: ok")

        fails = [("json_sha", "torchmetrics", "дайджест PyPI", False),
                 ("file_sha", "einops", "sha256 скачанного", True),
                 ("host", "rdkit", "не https://files.pythonhosted.org", False),
                 ("http", "lightning_utilities", "не https://files.pythonhosted.org", False),
                 ("missing", "pytorch_lightning", "нет файла", False)]
        for mutate, dist, why, downloaded in fails:
            f2 = make_fixture(tmp / f"fx_{mutate}", mutate)
            (ns, r), lg = _quiet(run_fixture, f2, tmp / f"r_{mutate}", _ns(cfg))
            fn = next(p["filename"] for p in pins if p["dist"] == dist)
            rec = r["files"][fn]
            assert r["verdict"] == "FAIL" and r["n_ok"] == 4 and not rec["ok"] and why in rec["error"], rec
            assert rec["downloaded"] is downloaded, rec
            assert _last(lg) == "SIMWHEELS VERDICT: FAIL n_ok=4/5 manifest=-", _last(lg)
            assert out_files(tmp / f"r_{mutate}" / "out") == [REPORT]
            print(f"FAIL при {mutate} ({dist}: {why}): ok")

        # настоящие пины против фальшивых колёс
        (ns, r), lg = _quiet(run_fixture, fx, tmp / "r_pins", _ns(cfg), pins={})
        assert r["verdict"] == "FAIL" and r["n_ok"] == 0
        assert all("дайджест PyPI" in f["error"] for f in r["files"].values())
        assert out_files(tmp / "r_pins" / "out") == [REPORT]
        print("FAIL: настоящие пины против фальшивых колёс (5/5 дайджестов ≠ пину): ok")

        ns = _ns(cfg)
        ns["MAX_FILE_BYTES"] = 3000
        (ns, r), lg = _quiet(run_fixture, fx, tmp / "r_big", ns)
        rec = r["files"][pins[0]["filename"]]
        assert r["verdict"] == "FAIL" and "больше предела" in rec["error"] and not rec["downloaded"], rec
        f2 = make_fixture(tmp / "fx_size", "size_lie")
        ns = _ns(cfg)
        ns["MAX_FILE_BYTES"] = 3000
        (ns, r), lg = _quiet(run_fixture, f2, tmp / "r_lie", ns)
        rec = r["files"][pins[0]["filename"]]
        assert r["verdict"] == "FAIL" and "Content-Length" in rec["error"] and not rec["downloaded"], rec
        assert out_files(tmp / "r_lie" / "out") == [REPORT] and not (tmp / "r_lie" / "work").exists()
        (ns, r), lg = _quiet(run_fixture, f2, tmp / "r_lie2", _ns(cfg))      # предел с запасом: байт ≠ size из JSON
        assert r["verdict"] == "FAIL" and "в JSON size 2000" in r["files"][pins[0]["filename"]]["error"]
        print("FAIL при размере больше предела (по JSON и по Content-Length) и при size ≠ скачанному: ok")

        f2 = make_fixture(tmp / "fx_evil", "evil_member")
        (ns, r), lg = _quiet(run_fixture, f2, tmp / "r_evil", _ns(cfg))
        assert r["verdict"] == "PASS", r.get("error")
        rej = r["files"]["einops-0.8.2-py3-none-any.whl"]["licence_material"]["rejected"]
        assert sorted(x["member"] for x in rej) == ["einops-0.8.2.dist-info/licenses/../../../x",
                                                    "einops-0.8.2.dist-info/licenses\\..\\..\\y"], rej
        assert all(x["reason"] == "имя" for x in rej)
        assert out_files(tmp / "r_evil" / "out") == expected_outputs(pins)
        assert not [p for p in tmp.rglob("*") if p.name in ("x", "y") or "\\" in p.name]
        print("члены '../x' и '\\..\\y' в лицензиях отвергнуты, вне licenses/ ничего: ok")

        f2 = make_fixture(tmp / "fx_bare", "no_licence")
        (ns, r), lg = _quiet(run_fixture, f2, tmp / "r_bare", _ns(cfg))
        assert r["verdict"] == "FAIL" and r["n_ok"] == 5 and "ни файлов лицензий" in r["error"], r.get("error")
        assert _last(lg) == "SIMWHEELS VERDICT: FAIL n_ok=5/5 manifest=-", _last(lg)
        assert out_files(tmp / "r_bare" / "out") == [REPORT]
        print("FAIL: колесо без файлов лицензий и без лицензионных полей METADATA: ok")
    print("SELFTEST OK")


# ---------------- выпуск: проверка скачанного выхода ----------------

def _report_problems(rep: dict, want_pins: dict, man_sha: str, kernel: str, index: str, files_base: str) -> list[str]:
    """Отчёт кернела против выпуска: PASS, n_ok, sha манифеста, пины, кернел; источник — настоящий PyPI (index,
    files_base; подмена SIMWHEELS_INDEX / SIMWHEELS_FILES_MIRROR не пройдёт); по каждому пину — ok, sha256 PyPI =
    скачанного = пину, ссылка https://files.pythonhosted.org/packages/…/<файл>."""
    bad = []
    if (rep.get("verdict") != "PASS" or rep.get("n_ok") != len(want_pins) or rep.get("manifest_sha256") != man_sha
            or rep.get("pins") != want_pins):
        bad.append(f"отчёт: verdict {rep.get('verdict')}, n_ok {rep.get('n_ok')}, manifest "
                   f"{rep.get('manifest_sha256')} (файл {man_sha}), пины "
                   f"{'совпали' if rep.get('pins') == want_pins else 'другие'}")
    if rep.get("kernel") != kernel:
        bad.append(f"отчёт: кернел {rep.get('kernel')!r} ≠ {kernel!r}")
    if rep.get("index") != index or rep.get("files_base") != files_base:
        bad.append(f"отчёт: источник {rep.get('index')!r}, {rep.get('files_base')!r} ≠ {index!r}, {files_base!r}")
    recs = rep.get("files") if isinstance(rep.get("files"), dict) else {}
    for fn, h in sorted(want_pins.items()):
        r = recs.get(fn) if isinstance(recs.get(fn), dict) else {}
        if not (r.get("ok") is True and str(r.get("pypi_sha256")).lower() == h and r.get("sha256") == h):
            bad.append(f"отчёт, {fn}: ok {r.get('ok')!r}, sha256 PyPI {r.get('pypi_sha256')}, скачанного "
                       f"{r.get('sha256')} — не = пину {h}")
        url = r.get("url")
        if not (isinstance(url, str) and url.startswith(PYPI_FILES + "packages/") and url.endswith("/" + fn)):
            bad.append(f"отчёт, {fn}: ссылка {url!r} не {PYPI_FILES}packages/…/{fn}")
    return bad


def release(d: Path, dest: Path | None = RELEASE, pins: dict | None = None, cfg: dict | None = None,
            index: str = PYPI_INDEX, files_base: str = PYPI_FILES) -> dict:
    """Выход кернела (kaggle kernels output … -p d) → проверки → {"manifest_sha256", "files": {rel: sha256}} в dest
    (sort_keys, без дат). Проверки: ровно один simwheels_manifest.json, канонический, формата 1; отчёт — объект JSON
    (_report_problems: PASS, n_ok = 5, тот же sha манифеста, те же пины и кернел, источник — настоящий PyPI, по каждому
    файлу sha256 PyPI = скачанного = пину); файлы манифеста = файлы на диске (кроме манифеста, отчёта и служебных
    файлов Kaggle), sha256 и байты совпадают; в wheels/ ровно 5 <файл>.whl.ice с sha256 пинов; имена всех файлов —
    name_problems (цели find() c16h, FORBIDDEN, голые *.whl); лог Kaggle (если скачан) кончается тем же вердиктом.
    pins — подмена sha256, index / files_base — фальшивый PyPI (тесты). Ошибки — SystemExit со списком."""
    d = Path(d)
    cfg = cfg or kernel_cfg()
    pl = pin_dicts(sha=pins)
    want_pins = {p["filename"]: p["sha256"] for p in pl}
    head = "casmi-sim-wheels: выход не годится для выпуска:\n  "
    mans = sorted(d.rglob(MANIFEST))
    if len(mans) != 1:
        raise SystemExit(f"{head}{d}: {MANIFEST} — {len(mans)} шт.")
    top = mans[0].parent
    raw = mans[0].read_bytes()
    man_sha = hashlib.sha256(raw).hexdigest()
    try:
        man = json.loads(raw)
    except ValueError as e:                              # JSONDecodeError, UnicodeDecodeError
        raise SystemExit(f"{head}{mans[0]}: не JSON ({e})") from None
    files = man.get("files") if isinstance(man, dict) else None
    if (not isinstance(files, dict) or man.get("format") != 1
            or not all(isinstance(h, dict) and isinstance(h.get("sha256"), str) and type(h.get("bytes")) is int
                       for h in files.values())):
        raise SystemExit(f"{head}{mans[0]}: не манифест формата 1")
    problems = []
    if raw != (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("utf-8"):
        problems.append("манифест не в канонической записи (indent=1, sort_keys)")
    try:
        rep = json.loads((top / REPORT).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        rep = None
        problems.append(f"{REPORT}: {e!r}")
    if rep is not None and not isinstance(rep, dict):
        problems.append(f"{REPORT}: не объект JSON ({type(rep).__name__})")
    elif rep is not None:
        problems += _report_problems(rep, want_pins, man_sha, cfg["kernel"], index, files_base)
    on_disk = out_files(top)
    service = [r for r in on_disk if r not in files and r not in (MANIFEST, REPORT) and "/" not in r
               and any(fnmatch.fnmatchcase(r, s) for s in SERVICE)]
    extra = sorted(set(on_disk) - set(files) - {MANIFEST, REPORT} - set(service))
    missing = sorted(set(files) - set(on_disk))
    problems += [f"{r}: нет в манифесте" for r in extra] + [f"{r}: нет на диске" for r in missing]
    for rel, h in sorted(files.items()):
        p = top / rel
        if p.is_file() and (sha256(p) != h["sha256"] or p.stat().st_size != h["bytes"]):
            problems.append(f"{rel}: sha256/байты ≠ манифесту")
    wheels = sorted(r for r in files if r.startswith("wheels/"))
    want = {f"wheels/{fn}{SUFFIX}": h for fn, h in want_pins.items()}
    if wheels != sorted(want):
        problems.append(f"wheels/: {wheels} ≠ {sorted(want)}")
    problems += [f"{r}: sha256 ≠ пину" for r, h in sorted(want.items()) if r in files and files[r]["sha256"] != h]
    problems += _ns(cfg)["name_problems"](on_disk, pl)
    line = f"SIMWHEELS VERDICT: PASS n_ok={len(pl)}/{len(pl)} manifest={man_sha}"
    logs = sorted(p for p in d.rglob("*.log") if p.is_file())
    if logs and not any(line in p.read_text(errors="replace") for p in logs):
        problems.append(f"в логе {[p.name for p in logs]} нет строки «{line}»")
    if problems:
        raise SystemExit(head + "\n  ".join(problems))
    rel = {"manifest_sha256": man_sha, "files": {r: files[r]["sha256"] for r in sorted(files)}}
    if dest is not None:
        Path(dest).write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n")
    return rel


# ---------------- CLI ----------------

def build(user: str, out: Path | None = None, nb: Path = C16H_NB) -> Path:
    cfg = kernel_cfg(user, nb)
    check_plan(cfg)
    d = Path(out) if out else KERNEL_DIR
    src = run_source(cfg)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(src)
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": [], "docker_image": GOOD_IMAGE}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return d


def main(argv: list[str] | None = None) -> Path | None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернела на Kaggle")
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/simwheels_kernel)")
    ap.add_argument("--selftest", action="store_true", help="самопроверка кода кернела на фальшивом PyPI (file://)")
    ap.add_argument("--release", type=Path, default=None, metavar="DIR",
                    help="проверить скачанный выход кернела и записать scripts/simwheels_release.json")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
    if a.release is not None:
        rel = release(a.release)
        print(f"выпуск: {RELEASE} (manifest_sha256 {rel['manifest_sha256']}, файлов {len(rel['files'])})")
        return RELEASE
    if not a.user:
        if not a.selftest:
            ap.error("нужен --user (или --selftest, --release)")
        return None
    d = build(a.user, a.out)
    print(f"готово: {d} (kaggle kernels push -p {d}; выход — wheels/*.whl.ice, licenses/, NOTICE.md, {MANIFEST}, "
          f"{REPORT})")
    return d


if __name__ == "__main__":
    main()
