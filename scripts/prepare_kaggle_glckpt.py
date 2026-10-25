"""Свой экспорт официального чекпойнта GLACIER (ms-pred, MassSpecGym, MIT) вместо ckpt/glacier.pt датасета
ahmedberatozer/casmi26-glacier: в том датасете есть обёрточный код без лицензии, а раннер casmi.glr берёт из него только
веса. После экспорта раннер монтирует выход этого кернела, датасет ahmed не нужен.

  artifacts/kaggle/glckpt_kernel/ — script-кернел <user>/casmi-glacier-ckpt: CPU, интернет включён, образ GOOD_IMAGE
                                    (prepare_kaggle_glr.py: torch 2.10, как у сабмита), данных соревнования нет;
                                    датасет — только ahmedberatozer/casmi26-glacier как цель сравнения: из него читается
                                    один ckpt/glacier.pt через torch.load(weights_only=True), код не импортируется и не
                                    исполняется.
  Кернел скачивает папку GLACIER_checkpoint (ссылка Dropbox из README ms-pred, SOURCES['glacier'] кернела
  casmi-mspcheck) и ищет best.ckpt по закреплённому sha256 5a47cecc…db11. Если sha не совпал, будет FAIL, а файл не
  распаковывается pickle. Совпавший файл грузит load_official: распаковщик pickle со списком разрешённых глобалов
  (ALLOWED_GLOBALS: контейнеры, восстановление тензоров torch, dtype и скаляры numpy); любой другой глобал (классы
  Lightning и ms-pred, builtins, os, ...) не импортируется и не вызывается, вместо него — заглушка _Stub casmi-mspcheck.
  Пин sha256 остаётся главной защитой: новый OFFICIAL_SHA — только после отдельной проверки нового файла офлайн.
  Чекпойнт пересохраняется как {hyper_parameters: простая копия, state_dict: те же тензоры}. Варианты VARIANTS (с
  _metadata официального state_dict или без него — это версии модулей, которые nn.Module.state_dict() кладёт атрибутом
  OrderedDict; ключи hp на '_' есть или нет; OrderedDict или dict; порядок ключей) сохраняются в файл с именем
  glacier.pt, потому что имя папки внутри zip torch.save берёт из имени файла, и сравниваются по sha256 с пином раннера
  9192e4c2….
  Совпавший вариант становится экспортом, и пин менять не надо. Если не совпал ни один, экспорт — full_od_meta (самая
  полная простая копия: все ключи hp, OrderedDict с _metadata; без _metadata в официальном файле — full_od).
  PASS: sha256 best.ckpt; экспорт читается weights_only=True; state_dict побитово равен официальному и файлу ahmed
  (ключи, порядок, dtype, форма, биты; NaN равны), _metadata — как у варианта; hp экспорта = официальным; hp без '_' =
  hp ahmed без '_' (с типами); sha256 файла ahmed = пину раннера. Байтовое совпадение и детерминизм torch.save —
  справочно.
  Выходы — только /kaggle/working: ckpt/glacier.pt, NOTICE.md и LICENSE-ms-pred (только при PASS; лицензия ms-pred —
  дословно из src/casmi/glft/vendor), glacier_ckpt_export.json (всегда). Скачанное и распакованное — в /tmp/glckpt, в
  конце удаляется; ни один файл не больше MAX_FILE_BYTES (RLIMIT_FSIZE на время скачивания и распаковки), сумма
  заявленных в zip размеров (с вложенными zip) — не больше MAX_UNPACKED_BYTES, иначе распаковки нет. Последняя строка
  лога: «GLCKPT VERDICT: PASS|FAIL export_sha=… bytes=… byte_identical=… variant=…».
  Функции скачивания, распаковки, заглушка класса и побитовое сравнение не дублируются: их определения берутся по
  имени (ast) из prepare_kaggle_mspcheck.RUN. Если нужного имени там нет, сборка падает. Загрузчик load_ckpt
  casmi-mspcheck не берётся: он резолвит любой существующий глобал и отдаёт state_dict без _metadata.

  python scripts/prepare_kaggle_glckpt.py --selftest             # крошечные фальшивые чекпойнты, file://
  python scripts/prepare_kaggle_glckpt.py --user kratosyan       # → artifacts/kaggle/glckpt_kernel
  kaggle kernels push -p artifacts/kaggle/glckpt_kernel          # публикация — по согласию пользователя
  kaggle kernels output kratosyan/casmi-glacier-ckpt -p <папка>  # ckpt/glacier.pt, NOTICE.md, LICENSE-ms-pred, json
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_mspcheck as msp  # noqa: E402
from prepare_kaggle_glr import GOOD_IMAGE  # noqa: E402

GLACIER_DS = "ahmedberatozer/casmi26-glacier"     # только цель сравнения: ckpt/glacier.pt, weights_only=True

from casmi import config  # noqa: E402

SLUG = "casmi-glacier-ckpt"
MS_PRED_LICENSE_FILE = ROOT / "src" / "casmi" / "glft" / "vendor" / "LICENSE-ms-pred"
# определения кернела casmi-mspcheck, которые входят в run.py дословно (порядок — как в mspcheck). Загрузчик load_ckpt
# (и его _StubUnpickler/PICKLE) не входит: официальный файл грузит load_official со списком разрешённых глобалов.
SHARED = ("SOURCES", "TRIES", "log", "sha256", "url_variants", "_safe_name", "download", "is_torch_zip", "unpack",
          "_Stub", "STUBBED", "_STUB_TYPES", "_tensor_sig", "_bits_equal", "_plain")

HEADER = r'''"""casmi-glacier-ckpt (scripts/prepare_kaggle_glckpt.py): свой экспорт официального чекпойнта GLACIER.

Источник — папка GLACIER_checkpoint из README ms-pred (github.com/coleygroup/ms-pred, MIT; модель обучена на
MassSpecGym). best.ckpt (sha256 закреплён) пересохраняется как {hyper_parameters, state_dict} в
/kaggle/working/ckpt/glacier.pt и сверяется с ckpt/glacier.pt датасета ahmedberatozer/casmi26-glacier. Файл ahmed —
только цель сравнения: он читается через torch.load(weights_only=True), ничего из него в экспорт не попадает, код
датасета не читается и не исполняется.
Скачивание, распаковка, заглушка недостающих классов и побитовое сравнение тензоров — функции кернела casmi-mspcheck
(scripts/prepare_kaggle_mspcheck.py), вставлены без изменений. Официальный best.ckpt грузит load_official: после
проверки sha256 и только с разрешёнными глобалами pickle (ALLOWED_GLOBALS), всё прочее — инертные заглушки.
"""
import collections, contextlib, glob, hashlib, json, math, os, pickle, platform, re, shutil, sys, time, traceback
import types, urllib.parse, urllib.request, zipfile

import torch
'''

# Новый код кернела (без .format: фигурные скобки как есть). Официальный best.ckpt распаковывается pickle только после
# совпадения sha256 с закреплённым и только через load_official (разрешённые глобалы); файл ahmed — weights_only=True.
BODY = r'''
OFFICIAL_SHA = "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11"   # GLACIER_checkpoint/best.ckpt (WP2)
AHMED_SHA = "9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12"      # пин раннера: ckpt/glacier.pt ahmed
AHMED_GLOB = "casmi26-glacier/**/ckpt/glacier.pt"
EXPORT_NAME = "glacier.pt"          # torch.save называет папку внутри zip по имени файла: все сохранения — под ним
OUT_FILES = ("ckpt/glacier.pt", "glacier_ckpt_export.json", "NOTICE.md", "LICENSE-ms-pred")
# Пределы скачанного: один файл (архив, член архива) — RLIMIT_FSIZE на время скачивания и распаковки; сумма размеров,
# заявленных в каталогах zip (с вложенными), — до распаковки. Официальная папка — около 60 МБ.
MAX_FILE_BYTES = 2 << 30
MAX_UNPACKED_BYTES = 4 << 30
HS, SH = ("hyper_parameters", "state_dict"), ("state_dict", "hyper_parameters")
# Варианты экспорта: (имя, оставить ключи hyper_parameters на '_', state_dict, порядок ключей верхнего уровня).
# state_dict: «OrderedDict+_metadata» — OrderedDict с копией _metadata официального state_dict (версии модулей, их
# кладёт nn.Module.state_dict(); так сохраняет ck['state_dict'] как есть), «OrderedDict» — без _metadata, «dict».
# Экспорт — первый вариант, байт в байт равный файлу ahmed (sha256 = AHMED_SHA); если такого нет — первый собранный из
# DEFAULT_VARIANTS (самая полная простая копия: все ключи hp, OrderedDict с _metadata, если он есть в официальном
# файле).
VARIANTS = (
    ("full_od_meta", True, "OrderedDict+_metadata", HS),
    ("public_od_meta", False, "OrderedDict+_metadata", HS),
    ("full_od_meta_sd_first", True, "OrderedDict+_metadata", SH),
    ("public_od_meta_sd_first", False, "OrderedDict+_metadata", SH),
    ("full_od", True, "OrderedDict", HS),
    ("full_dict", True, "dict", HS),
    ("public_od", False, "OrderedDict", HS),
    ("public_dict", False, "dict", HS),
    ("full_od_sd_first", True, "OrderedDict", SH),
    ("full_dict_sd_first", True, "dict", SH),
    ("public_od_sd_first", False, "OrderedDict", SH),
    ("public_dict_sd_first", False, "dict", SH),
)
DEFAULT_VARIANTS = ("full_od_meta", "full_od")
# проверки, обязательные для PASS (determinism и byte_identical — справочно)
REQUIRED = ("official_sha", "ahmed_sha", "export_weights_only", "export_vs_official", "export_hp_vs_official",
            "state_dict_vs_ahmed", "hp_vs_ahmed")
MS_PRED_COPYRIGHT = next(s for s in MS_PRED_LICENSE.splitlines() if s.startswith("Copyright"))
LICENCE = {
    "weights": "official MassSpecGym-trained GLACIER checkpoint (GLACIER_checkpoint/best.ckpt) linked from the README "
               "of https://github.com/coleygroup/ms-pred",
    "ms_pred": f"MIT licence, {MS_PRED_COPYRIGHT}; coleygroup/ms-pred, commit "
               "708148c2a8eb0c32120644436fefd2fe90cd2214; full text: LICENSE-ms-pred",
    "model": "GLACIER: Wang, Wang, Coley 2026, arXiv:2606.29161",
    "training_data": "MassSpecGym",
    "comparison_only": "ahmedberatozer/casmi26-glacier: only ckpt/glacier.pt, read with "
                       "torch.load(weights_only=True) as a comparison target; nothing from it is copied into the "
                       "export, no code from it is read or run",
}
SMALL_RECORDS = ("version", ".format_version", ".storage_alignment", "byteorder")
_LEAF = (type(None), bool, int, float, str)
INPUT = os.environ.get("GLCKPT_INPUT", "/kaggle/input")
WORK = os.environ.get("GLCKPT_WORK", "/tmp/glckpt")
OUT = os.environ.get("GLCKPT_OUT", "/kaggle/working")
SOURCE = os.environ.get("GLCKPT_SOURCE", "")        # тесты: file://<zip> вместо папки Dropbox
# Глобалы pickle, которые при загрузке официального best.ckpt берутся настоящими: контейнеры, восстановление тензоров
# torch, dtype/device/Size, dtype и скаляры numpy (по смыслу — круг torch.load(weights_only=True)). Хранилища torch
# (*Storage) обрабатывает сам torch.load до find_class. Любой другой глобал не импортируется и не вызывается.
ALLOWED_GLOBALS = frozenset(
    ["collections.OrderedDict", "builtins.set", "builtins.frozenset", "builtins.slice", "builtins.complex",
     "builtins.bytearray", "_codecs.encode", "torch.Size", "torch.device", "torch.Tensor",
     "torch.nn.parameter.Parameter", "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2",
     "torch._utils._rebuild_parameter", "torch._utils._rebuild_parameter_with_state",
     "torch._tensor._rebuild_from_type_v2", "numpy.dtype", "numpy.core.multiarray.scalar",
     "numpy._core.multiarray.scalar"]
    + [f"torch.{n}" for n, v in vars(torch).items() if isinstance(v, torch.dtype)])


# ---------- официальный чекпойнт: пределы и загрузка ----------

@contextlib.contextmanager
def file_size_cap(cap):
    """Пока открыт контекст, ни один файл процесса не растёт больше cap байт (RLIMIT_FSIZE; SIGXFSZ игнорируется, и
    запись сверх предела — OSError EFBIG, а не смерть процесса). Без модуля resource или не в главном потоке — без
    предела (в лог)."""
    try:
        import resource
        import signal
        old_sig = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    except (ImportError, AttributeError, ValueError) as e:
        log(f"   предел размера файла не поставлен: {e!r}")
        yield None
        return
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    soft = min(x for x in (cap, old[0], old[1]) if x != resource.RLIM_INFINITY)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, old[1]))
        yield soft
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old)
        signal.signal(signal.SIGXFSZ, old_sig)


def _zip_budget(z, depth, total):
    for info in z.infolist():
        if info.is_dir() or _safe_name(info.filename) is None:
            continue
        if info.file_size > MAX_FILE_BYTES:
            raise ValueError(f"член архива {info.filename}: {info.file_size} байт > MAX_FILE_BYTES {MAX_FILE_BYTES}")
        total += info.file_size
        if total > MAX_UNPACKED_BYTES:
            raise ValueError(f"распакованное > MAX_UNPACKED_BYTES {MAX_UNPACKED_BYTES} (на {info.filename})")
        if info.filename.lower().endswith(".zip") and depth + 1 <= 4:
            with z.open(info) as f:
                if zipfile.is_zipfile(f):
                    with zipfile.ZipFile(f) as inner:
                        if not any(n == "data.pkl" or n.endswith("/data.pkl") for n in inner.namelist()):
                            total = _zip_budget(inner, depth + 1, total)
    return total


def archive_budget(path):
    """Сумма размеров, заявленных в каталогах zip, которые распакует unpack casmi-mspcheck (вложенные *.zip, кроме
    чекпойнтов torch, глубина до 4) → байт. Член больше MAX_FILE_BYTES или сумма больше MAX_UNPACKED_BYTES — ValueError
    до распаковки. Больше заявленного zipfile не отдаёт (data[:_left], затем проверка CRC), так что это предел и для
    диска. Не zip или чекпойнт torch — 0 (unpack оставит файл как есть)."""
    if not zipfile.is_zipfile(path) or is_torch_zip(path):
        return 0
    with zipfile.ZipFile(path) as z:
        return _zip_budget(z, 0, 0)


class _AllowUnpickler(pickle.Unpickler):
    """Распаковщик официального best.ckpt: глобал из ALLOWED_GLOBALS — настоящий, любой другой (классы Lightning и
    ms-pred, builtins.eval, os.system, ...) не импортируется и не вызывается — вместо него заглушка _Stub casmi-mspcheck
    (имя → STUBBED). Вызвать через REDUCE можно только функции из списка; вызов заглушки лишь запоминает аргументы."""

    def find_class(self, module, name):
        module = "builtins" if module == "__builtin__" else module      # protocol 2 пишет имена Python 2
        key = f"{module}.{name}"
        if key in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        STUBBED.add(key)
        if key not in _STUB_TYPES:
            _STUB_TYPES[key] = type(str(name), (_Stub,), {"_orig": key, "__module__": "glckpt_stub"})
        return _STUB_TYPES[key]


ALLOW_PICKLE = types.ModuleType("glckpt_pickle")
ALLOW_PICKLE.Unpickler = _AllowUnpickler
ALLOW_PICKLE.load = lambda f, **kw: _AllowUnpickler(f, **kw).load()


def load_official(path, expected_sha):
    """Официальный best.ckpt → (state_dict как в файле — OrderedDict с _metadata, hyper_parameters, мета). sha256 файла
    сверяется ещё раз прямо перед распаковкой; pickle — только _AllowUnpickler."""
    got = sha256(path)
    if got != expected_sha:
        raise ValueError(f"{path}: sha256 {got} ≠ {expected_sha} — не распаковывается")
    obj = torch.load(path, map_location="cpu", weights_only=False, pickle_module=ALLOW_PICKLE)
    if not (isinstance(obj, dict) and "state_dict" in obj):
        raise ValueError(f"неизвестный формат чекпойнта: {type(obj).__name__}")
    meta = {"top_keys": sorted(str(k) for k in obj)[:40]}
    for k in ("epoch", "global_step", "pytorch-lightning_version", "hparams_name", "callbacks"):
        if k in obj:
            meta[k] = _plain(obj[k])
    return obj["state_dict"], obj.get("hyper_parameters"), meta


# ---------- hyper_parameters ----------

def plain_hp(x, converted=None, path="hp"):
    """Копия hyper_parameters из типов, которые читает torch.load(weights_only=True). Словари: dict и OrderedDict как
    есть, прочие подклассы dict (AttributeDict Lightning, заглушки mspcheck) → dict, если у объекта нет своего
    состояния.
    Списки, кортежи, None/bool/int/float/str и тензоры — как есть; скаляр numpy → Python (путь в converted). Прочее —
    ValueError с путём."""
    converted = [] if converted is None else converted
    if isinstance(x, dict):
        if type(x) not in (dict, collections.OrderedDict) and getattr(x, "__dict__", None):
            raise ValueError(f"{path}: {type(x).__name__} с состоянием {sorted(map(str, vars(x)))} — простой копии нет")
        out = collections.OrderedDict() if type(x) is collections.OrderedDict else {}
        for k, v in x.items():
            if type(k) not in _LEAF:
                raise ValueError(f"{path}: ключ типа {type(k).__name__}")
            out[k] = plain_hp(v, converted, f"{path}/{k}")
        return out
    if type(x) in (list, tuple):
        return type(x)(plain_hp(v, converted, f"{path}[{i}]") for i, v in enumerate(x))
    if type(x) in _LEAF or type(x) is torch.Tensor:
        return x
    if type(x).__module__ == "numpy" and getattr(x, "shape", None) == ():
        converted.append(f"{path}: {type(x).__name__} → {type(x.item()).__name__}")
        return x.item()
    raise ValueError(f"{path}: тип {type(x).__module__}.{type(x).__name__} не читается weights_only=True")


def typed_diff(a, b, path="hp", la="a", lb="b", out=None):
    """Различия двух структур с учётом типов (int ≠ float ≠ bool, tuple ≠ list, dict ≠ OrderedDict); float равны по
    значению и знаку нуля, NaN = NaN; тензоры — _bits_equal; порядок ключей словаря не важен."""
    out = [] if out is None else out
    if type(a) is not type(b):
        out.append(f"{path}: тип {type(a).__name__} ({la}) ≠ {type(b).__name__} ({lb})")
    elif isinstance(a, dict):
        out += [f"{path}/{k}: только {la}" for k in a if k not in b]
        out += [f"{path}/{k}: только {lb}" for k in b if k not in a]
        for k in a:
            if k in b:
                typed_diff(a[k], b[k], f"{path}/{k}", la, lb, out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: длина {len(a)} ({la}) ≠ {len(b)} ({lb})")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                typed_diff(x, y, f"{path}[{i}]", la, lb, out)
    elif torch.is_tensor(a):
        if not _bits_equal(a, b):
            out.append(f"{path}: тензоры различаются")
    elif isinstance(a, float):
        if not ((a != a and b != b) or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))):
            out.append(f"{path}: {a!r} ({la}) ≠ {b!r} ({lb})")
    elif a != b:
        out.append(f"{path}: {a!r} ({la}) ≠ {b!r} ({lb})"[:300])
    return out


# ---------- state_dict и файлы ----------

def sd_bitwise(a, b, limit=20):
    """state_dict a против эталона b: те же ключи в том же порядке, у каждого тензора тот же dtype, форма и биты
    (_bits_equal casmi-mspcheck: NaN на тех же местах равны, -0.0 ≠ 0.0). ok — всё совпало и b не пуст."""
    mism, n_bits, numel = [], 0, 0
    for k in a:
        if k not in b:
            continue
        x, y = a[k], b[k]
        if torch.is_tensor(x) and torch.is_tensor(y) and _bits_equal(x, y):
            n_bits += 1
            numel += y.numel()
            continue
        d = {"key": str(k)}
        if not (torch.is_tensor(x) and torch.is_tensor(y)):
            d.update(reason="non-tensor", a=type(x).__name__, b=type(y).__name__)
        elif x.dtype != y.dtype:
            d.update(reason="dtype", a=str(x.dtype), b=str(y.dtype))
        elif tuple(x.shape) != tuple(y.shape):
            d.update(reason="shape", a=list(x.shape), b=list(y.shape))
        else:
            d["reason"] = "values"
            try:
                d["n_diff"] = int((x != y).sum())
                if x.is_floating_point():
                    d["max_abs_diff"] = float((x.double() - y.double()).abs().nan_to_num(0.0).max())
            except (RuntimeError, TypeError):
                pass
        mism.append(d)
    missing, extra = [str(k) for k in b if k not in a], [str(k) for k in a if k not in b]
    same_order = [str(k) for k in a] == [str(k) for k in b]
    return {"n": len(a), "n_ref": len(b), "n_bitwise": n_bits, "numel": numel, "same_order": same_order,
            "n_missing": len(missing), "missing": missing[:limit], "n_extra": len(extra), "extra": extra[:limit],
            "n_mismatched": len(mism), "mismatched": mism[:limit],
            "ok": bool(b) and same_order and not mism and n_bits == len(b)}


def zip_records(path):
    """Записи zip torch.save → (папка верхнего уровня, [(имя без папки, crc32, размер)],
    {мелкая служебная запись: текст})."""
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        recs = [(i.filename.split("/", 1)[-1], i.CRC, i.file_size) for i in infos]
        small = {n: z.read(i).decode("ascii", "replace").strip()
                 for i, (n, _, s) in zip(infos, recs) if n in SMALL_RECORDS and s <= 64}
    return (infos[0].filename.split("/", 1)[0] if infos else ""), recs, small


def zip_diff(export, ahmed, limit=20):
    """Почему файлы torch.save различаются: папка в zip, состав и порядок записей, записи с другим crc32 или размером
    (data.pkl — структура pickle, data/N — байты хранилищ, version и др. — версия torch). Только чтение каталога zip."""
    ta, ra, sa = zip_records(export)
    tb, rb, sb = zip_records(ahmed)
    da, db = {n: (c, s) for n, c, s in ra}, {n: (c, s) for n, c, s in rb}
    differ = [n for n in da if n in db and da[n] != db[n]]
    return {"top": [ta, tb], "n_records": [len(ra), len(rb)],
            "same_record_order": [n for n, _, _ in ra] == [n for n, _, _ in rb],
            "only_export": [n for n in da if n not in db][:limit], "only_ahmed": [n for n in db if n not in da][:limit],
            "n_differ": len(differ), "differ": differ[:limit], "small_export": sa, "small_ahmed": sb,
            "records_equal": ra == rb}


def build_obj(variant, hp_full, sd, sd_meta=None):
    """Объект экспорта варианта: новые контейнеры, тензоры официального state_dict без копирования; у
    «OrderedDict+_metadata» — атрибут _metadata = sd_meta (простая копия _metadata официального state_dict)."""
    _, private, sd_type, order = variant
    hp = dict(hp_full) if private else {k: v for k, v in hp_full.items() if not str(k).startswith("_")}
    if sd_type == "dict":
        st = dict(sd)
    else:
        st = collections.OrderedDict(sd.items())
        if sd_type == "OrderedDict+_metadata":
            if sd_meta is None:
                raise ValueError(f"вариант {variant[0]}: нет _metadata официального state_dict")
            st._metadata = sd_meta
    parts = {"hyper_parameters": hp, "state_dict": st}
    return {k: parts[k] for k in order}


def prepare_dirs(work, out):
    """WORK — свежая папка вне OUT (скачанное и распакованное живёт только там); из OUT убираются старые выходы
    кернела."""
    w, o = os.path.realpath(work), os.path.realpath(out)
    if w == o or w.startswith(o.rstrip(os.sep) + os.sep) or o.startswith(w.rstrip(os.sep) + os.sep):
        raise ValueError(f"WORK {work} и OUT {out} пересекаются: скачанное не должно попасть в выходы кернела")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.makedirs(out, exist_ok=True)
    clear_outputs(out)


def clear_outputs(out):
    for rel in OUT_FILES:
        p = os.path.join(out, rel)
        if os.path.isfile(p):
            os.remove(p)
    d = os.path.join(out, "ckpt")
    if os.path.isdir(d) and not os.listdir(d):
        os.rmdir(d)


def find_ahmed(input_root):
    return sorted(glob.glob(os.path.join(input_root, "**", AHMED_GLOB), recursive=True), key=len)


def load_ahmed(input_root, ahmed_sha, res):
    """ckpt/glacier.pt ahmed (цель сравнения) → (путь, hp, state_dict) или None; только
    torch.load(weights_only=True)."""
    hits = find_ahmed(input_root)
    ah = res["ahmed"] = {"glob": AHMED_GLOB, "hits": hits[:5], "pinned_sha256": ahmed_sha}
    if not hits:
        res["checks"]["ahmed_sha"] = {"ok": False, "required": True, "note": f"{AHMED_GLOB} не найден под {input_root}"}
        log("ОШИБКА:", res["checks"]["ahmed_sha"]["note"])
        return None
    p = hits[0]
    ah.update(path=p, sha256=sha256(p), bytes=os.path.getsize(p))
    obj = torch.load(p, map_location="cpu", weights_only=True)
    hp, sd = obj["hyper_parameters"], obj["state_dict"]
    ah.update(top_keys=[str(k) for k in obj], hp_type=type(hp).__name__, state_dict_type=type(sd).__name__,
              state_dict_metadata=getattr(sd, "_metadata", None) is not None, n_tensors=len(sd),
              hp_private_keys=[str(k) for k in hp if str(k).startswith("_")])
    res["checks"]["ahmed_sha"] = {"ok": ah["sha256"] == ahmed_sha, "required": True, "expected": ahmed_sha,
                                  "got": ah["sha256"]}
    log(f"   ahmed {p}: sha256 {ah['sha256']} ({'= пин' if ah['sha256'] == ahmed_sha else 'НЕ равен пину'}), "
        f"{ah['bytes']} байт, ключи {ah['top_keys']}, state_dict {ah['state_dict_type']} ({len(sd)}, _metadata "
        f"{'есть' if ah['state_dict_metadata'] else 'нет'}), hp {ah['hp_type']}, ключи hp на '_': "
        f"{ah['hp_private_keys']}")
    return p, hp, sd


# ---------- кернел ----------

def run(res, input_root, work, out, url, official_sha, ahmed_sha):
    chk = res["checks"]
    # a. папка GLACIER_checkpoint: скачать, распаковать, найти best.ckpt по закреплённому sha256
    src = res["source"]
    log(f"== скачиваю {url}")
    xdir = os.path.join(work, "x")
    with file_size_cap(MAX_FILE_BYTES) as cap:
        src["file_size_cap"] = cap
        arc, used = download(url, os.path.join(work, "dl"))
        src.update(used_url=used, archive=os.path.basename(arc), archive_bytes=os.path.getsize(arc),
                   archive_sha256=sha256(arc))
        log(f"   {src['archive']}: {src['archive_bytes']} байт, sha256 {src['archive_sha256']}")
        src["unpacked_bytes_declared"] = archive_budget(arc)
        files = unpack(arc, xdir)
    src["files"], best = [], None
    for p in sorted(files):
        rel = os.path.relpath(p, xdir) if p != arc else os.path.basename(p)
        h = sha256(p)
        src["files"].append({"path": rel, "bytes": os.path.getsize(p), "sha256": h})
        log(f"   {h}  {os.path.getsize(p):>11}  {rel}")
        if h == official_sha and best is None:
            best = (p, rel)
    off = res["official"] = {"expected_sha256": official_sha, "path": best[1] if best else None}
    chk["official_sha"] = {"ok": best is not None, "required": True, "expected": official_sha,
                           "best_ckpt": {f["path"]: f["sha256"] for f in src["files"]
                                         if os.path.basename(f["path"]) == "best.ckpt"}}
    if best is None:
        log("ОШИБКА: ни один скачанный файл не совпал с закреплённым sha256 best.ckpt — чекпойнт не загружается")
        return

    # b. официальный чекпойнт — только load_official (разрешённые глобалы); файл ahmed — weights_only=True
    sd_off, hp_off, meta = load_official(best[0], official_sha)
    off.update(sha256=official_sha, bytes=os.path.getsize(best[0]), meta=meta, stubbed=sorted(STUBBED))
    if not isinstance(hp_off, dict):
        raise ValueError(f"hyper_parameters официального чекпойнта: {type(hp_off).__name__}, а не словарь")
    if type(sd_off) not in (dict, collections.OrderedDict):
        raise ValueError(f"state_dict официального чекпойнта: {type(sd_off).__module__}.{type(sd_off).__name__}")
    bad = [str(k) for k, v in sd_off.items() if not torch.is_tensor(v)]
    if not sd_off or bad:
        raise ValueError(f"state_dict официального чекпойнта пуст или не из тензоров: {bad[:5]}")
    meta_raw = getattr(sd_off, "_metadata", None)
    off.update(hp_type=f"{type(hp_off).__module__}.{type(hp_off).__name__}", hp_keys=[str(k) for k in hp_off],
               state_dict_type=type(sd_off).__name__,
               state_dict_attrs=sorted(map(str, getattr(sd_off, "__dict__", {}))),
               n_metadata=None if meta_raw is None else len(meta_raw),
               n_tensors=len(sd_off), n_params=int(sum(v.numel() for v in sd_off.values())))
    log(f"   официальный {best[1]}: {len(sd_off)} тензоров, {off['n_params']} параметров, state_dict "
        f"{off['state_dict_type']} (атрибуты {off['state_dict_attrs']}), hp {off['hp_type']} ({len(hp_off)} ключей), "
        f"заглушки {off['stubbed']}")
    ahmed = load_ahmed(input_root, ahmed_sha, res)

    # c. простые копии hyper_parameters (все ключи, порядок как в чекпойнте) и _metadata state_dict
    converted = []
    hp_full = dict(plain_hp(hp_off, converted))
    res["hp"] = {"n_keys": len(hp_full), "private_keys": [str(k) for k in hp_full if str(k).startswith("_")],
                 "converted": converted}
    log(f"   hp: {len(hp_full)} ключей, на '_': {res['hp']['private_keys']}, преобразовано: {converted}")
    sd_meta, meta_note = None, "в официальном state_dict нет _metadata"
    if meta_raw is not None:
        try:
            sd_meta = plain_hp(meta_raw, [], "state_dict._metadata")
        except ValueError as e:
            meta_note = f"_metadata официального state_dict не копируется: {e}"
    if sd_meta is None:
        log(f"   {meta_note}: варианты с _metadata пропущены")

    # d. варианты: sha256 каждого (файл glacier.pt в своей папке), выбор, экспорт и повторное сохранение
    tried = res["variants"] = []
    for v in VARIANTS:
        r = {"name": v[0], "private_hp": v[1], "state_dict": v[2], "order": list(v[3])}
        tried.append(r)
        if v[2] == "OrderedDict+_metadata" and sd_meta is None:
            r["skipped"] = meta_note
            continue
        d = os.path.join(work, "variants", v[0])
        os.makedirs(d)
        p = os.path.join(d, EXPORT_NAME)
        torch.save(build_obj(v, hp_full, sd_off, sd_meta), p)
        r.update(sha256=sha256(p), bytes=os.path.getsize(p))
        r["byte_identical"] = r["sha256"] == ahmed_sha
        if ahmed:
            zd = zip_diff(p, ahmed[0])
            r["zip_vs_ahmed"] = {k: zd[k] for k in ("top", "n_differ", "differ", "only_export", "only_ahmed")}
        os.remove(p)
        log(f"   вариант {v[0]:<24} sha256 {r['sha256']} {r['bytes']:>11} байт"
            + ("  = ahmed" if r["byte_identical"] else ""))
    same = [r["name"] for r in tried if r.get("byte_identical")]
    built = [r["name"] for r in tried if "skipped" not in r]
    name = same[0] if same else next(n for n in DEFAULT_VARIANTS if n in built)
    res["variant"] = {"name": name, "byte_identical_variants": same,
                      "reason": "байт в байт равен ckpt/glacier.pt ahmed (пин раннера)" if same else
                                "ни один вариант не совпал побайтно: самая полная простая копия (все ключи hp, "
                                + ("OrderedDict с _metadata официального state_dict)" if name.endswith("_meta") else
                                   "OrderedDict; _metadata в официальном state_dict нет)")}
    var = next(v for v in VARIANTS if v[0] == name)
    obj = build_obj(var, hp_full, sd_off, sd_meta)
    export = os.path.join(out, "ckpt", EXPORT_NAME)
    os.makedirs(os.path.dirname(export), exist_ok=True)
    torch.save(obj, export)
    again = os.path.join(work, "det", EXPORT_NAME)
    os.makedirs(os.path.dirname(again))
    torch.save(obj, again)
    e_sha, a_sha = sha256(export), sha256(again)
    v_sha = next(r["sha256"] for r in tried if r["name"] == name)
    det = res["determinism"] = {"variant_sha256": v_sha, "export_sha256": e_sha, "resave_sha256": a_sha,
                                "equal": e_sha == a_sha == v_sha}
    chk["determinism"] = {"ok": det["equal"], "required": False}
    res["export"] = {"path": "ckpt/" + EXPORT_NAME, "sha256": e_sha, "bytes": os.path.getsize(export),
                     "byte_identical": e_sha == ahmed_sha}
    chk["byte_identical"] = {"ok": e_sha == ahmed_sha, "required": False, "expected": ahmed_sha, "got": e_sha}
    log(f"   экспорт: вариант {name}, sha256 {e_sha}, {res['export']['bytes']} байт; повторное сохранение "
        f"{'совпало' if det['equal'] else 'НЕ совпало'}")

    # e. проверки экспорта, прочитанного так же, как раннер (weights_only=True)
    try:
        ex = torch.load(export, map_location="cpu", weights_only=True)
    except Exception as e:
        chk["export_weights_only"] = {"ok": False, "required": True, "error": repr(e)}
        return
    good = isinstance(ex, dict) and sorted(map(str, ex)) == ["hyper_parameters", "state_dict"]
    chk["export_weights_only"] = {"ok": good, "required": True,
                                  "top_keys": [str(k) for k in ex] if isinstance(ex, dict) else type(ex).__name__}
    if not good:
        return
    e_hp, e_sd = ex["hyper_parameters"], ex["state_dict"]
    c = chk["export_vs_official"] = dict(sd_bitwise(e_sd, sd_off), required=True)
    keep = var[2] == "OrderedDict+_metadata"
    md = typed_diff(getattr(e_sd, "_metadata", None), meta_raw if keep else None, "state_dict._metadata", "экспорт",
                    "официальный" if keep else "ожидалось")
    c["metadata"] = {"kept": keep, "n_diff": len(md), "diffs": md[:10]}
    c["ok"] = c["ok"] and not md
    want = {k: v for k, v in hp_off.items() if var[1] or not str(k).startswith("_")}
    rt = typed_diff(e_hp, obj["hyper_parameters"], "hp", "экспорт", "собранный")
    plain_eq = _plain(e_hp) == _plain(want)
    chk["export_hp_vs_official"] = {"ok": not rt and plain_eq, "required": True, "roundtrip_diffs": rt[:30],
                                    "plain_equal": plain_eq,
                                    "same_key_order": [str(k) for k in e_hp] == [str(k) for k in want]}
    if ahmed:
        ap, a_hp, a_sd = ahmed
        chk["state_dict_vs_ahmed"] = dict(sd_bitwise(e_sd, a_sd), required=True)
        pa = {k: v for k, v in e_hp.items() if not str(k).startswith("_")}
        pb = {k: v for k, v in a_hp.items() if not str(k).startswith("_")}
        diffs = typed_diff(pa, pb, "hp", "экспорт", "ahmed")
        chk["hp_vs_ahmed"] = {"ok": not diffs, "required": True, "n_diff": len(diffs), "diffs": diffs[:30],
                              "same_key_order": list(pa) == list(pb)}
        ma, mb = getattr(e_sd, "_metadata", None), getattr(a_sd, "_metadata", None)
        res["metadata_vs_ahmed"] = {"export": ma is not None, "ahmed": mb is not None,
                                    "diffs": typed_diff(ma, mb, "state_dict._metadata", "экспорт", "ahmed")[:10]}
        res["zip_vs_ahmed"] = zip_diff(export, ap)


def notice(res):
    e, o, v, s = res["export"], res["official"], res["variant"], res["source"]
    var = next(x for x in VARIANTS if x[0] == v["name"])
    kept = "kept" if var[1] else "dropped"
    meta = ("the `_metadata` record of the official state_dict (module versions used by `load_state_dict`) is kept"
            if var[2] == "OrderedDict+_metadata" else "the official state_dict's `_metadata` record is not included")
    return f"""# casmi-glacier-ckpt — GLACIER checkpoint export

`ckpt/glacier.pt` is a re-serialisation of the official MassSpecGym-trained GLACIER checkpoint of ms-pred
(`GLACIER_checkpoint/best.ckpt`, linked from the README of https://github.com/coleygroup/ms-pred), made by this kernel:
`{{"hyper_parameters": <plain copy of the Lightning hyper_parameters>, "state_dict": <{var[2].split("+")[0]} of the
checkpoint's tensors>}}`, saved with torch.save (torch {res['torch']}) and loadable with
`torch.load(weights_only=True)`. The tensors are unchanged (checked bit for bit); {meta}; hyper_parameter keys starting
with '_' are {kept}; optimizer state and other Lightning entries are not included.

- source: {s.get('used_url')} ({s.get('archive')}, {s.get('archive_bytes')} bytes, sha256 {s.get('archive_sha256')})
- best.ckpt sha256: {o.get('sha256')}
- export sha256: {e['sha256']} ({e['bytes']} bytes), variant `{v['name']}`
- ms-pred: MIT licence, {MS_PRED_COPYRIGHT}; coleygroup/ms-pred commit 708148c2a8eb0c32120644436fefd2fe90cd2214.
  The full licence text (copyright and permission notice) is in LICENSE-ms-pred next to this file and must accompany
  copies of the checkpoint.
- GLACIER: Wang, Wang, Coley 2026, arXiv:2606.29161; trained on MassSpecGym
- ahmedberatozer/casmi26-glacier was mounted only as a comparison target (ckpt/glacier.pt,
  torch.load(weights_only=True)); nothing from it is in this export, and no code from it was read or run.

Provenance and all checks: glacier_ckpt_export.json.
"""


def main(input_root=None, work=None, out=None, source=None, official_sha=None, ahmed_sha=None):
    input_root, work, out = input_root or INPUT, work or WORK, out or OUT
    url = source or SOURCE or SOURCES["glacier"]
    official_sha, ahmed_sha = official_sha or OFFICIAL_SHA, ahmed_sha or AHMED_SHA
    t0 = time.time()
    res = {"verdict": "FAIL", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "torch": torch.__version__, "python": sys.version.split()[0], "platform": platform.platform(),
           "licence": LICENCE, "source": {"url": url}, "checks": {}}
    log("torch", torch.__version__, "| python", res["python"], "| input:", input_root, "| work:", work, "| out:", out)
    error, ready = None, False
    try:
        prepare_dirs(work, out)
        ready = True
        run(res, input_root, work, out, url, official_sha, ahmed_sha)
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        error = res["error"] = repr(e)
        res["traceback"] = traceback.format_exc()
    finally:
        if ready:
            shutil.rmtree(work, ignore_errors=True)
            res["work_removed"] = not os.path.exists(work)
    chk = res["checks"]
    ok = error is None and all(k in chk and chk[k]["ok"] for k in REQUIRED)
    res["verdict"] = "PASS" if ok else "FAIL"
    res["seconds"] = round(time.time() - t0, 1)
    if ready:
        try:
            if ok:
                with open(os.path.join(out, "NOTICE.md"), "w") as f:
                    f.write(notice(res))
                with open(os.path.join(out, "LICENSE-ms-pred"), "w") as f:
                    f.write(MS_PRED_LICENSE)
            else:
                clear_outputs(out)          # без PASS экспорта в выходах нет
            with open(os.path.join(out, "glacier_ckpt_export.json"), "w") as f:
                json.dump(res, f, ensure_ascii=False, indent=1, default=str)
        except Exception as e:
            traceback.print_exc(file=sys.stdout)
            error, res["verdict"] = repr(e), "FAIL"
            clear_outputs(out)
    log("\n" + "=" * 40 + " ИТОГ " + "=" * 40)
    for k, c in chk.items():
        log(f"  {'PASS' if c['ok'] else 'FAIL'}  {k}" + ("" if c["required"] else " (справочно)"))
    for k in REQUIRED:
        if k not in chk:
            log(f"  FAIL  {k} (не выполнена)")
    exp = res.get("export") or {}
    if error is not None:
        log("GLCKPT VERDICT: FAIL (exception)")
    else:
        log(f"GLCKPT VERDICT: {res['verdict']} export_sha={exp.get('sha256', '-')} bytes={exp.get('bytes', 0)} "
            f"byte_identical={bool(exp.get('byte_identical'))} variant={(res.get('variant') or {}).get('name', '-')}")
    return res


if __name__ == "__main__":
    main()
'''


# ---------------- сборка run.py ----------------

def _defined(node: ast.stmt) -> set[str]:
    """Имена верхнего уровня, которые определяет оператор (def, class, присваивание; PICKLE.x = … → PICKLE)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return set()


def shared_source(names: tuple[str, ...] = SHARED, src: str | None = None) -> str:
    """Определения names из кода кернела casmi-mspcheck — дословно, в порядке исходника: подряд идущие операторы
    верхнего уровня берутся одним куском строк (с комментариями между ними). Нет какого-то имени — SystemExit."""
    src = msp.RUN if src is None else src
    lines = src.splitlines()
    body = ast.parse(src).body
    want, found, spans, last = set(names), set(), [], None
    for i, node in enumerate(body):
        got = _defined(node)
        if not got & want:
            continue
        shared = {n.lineno for n in body if n is not node} | {n.end_lineno for n in body if n is not node}
        if getattr(node, "decorator_list", None) or node.col_offset or shared & {node.lineno, node.end_lineno}:
            raise SystemExit(f"prepare_kaggle_mspcheck.RUN: {sorted(got)} — декораторы или несколько операторов "
                             "в строке не поддерживаются")
        found |= got
        if last == i - 1:
            spans[-1][1] = node.end_lineno
        else:
            spans.append([node.lineno, node.end_lineno])
        last = i
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"prepare_kaggle_mspcheck.RUN: нет определений {missing} — run.py не собран")
    return "\n\n\n".join("\n".join(lines[a - 1:b]) for a, b in spans)


def _literal(src: str, name: str):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"нет {name}")


def licence_source(path: Path = MS_PRED_LICENSE_FILE) -> str:
    """MS_PRED_LICENSE = дословный текст лицензии MIT ms-pred (уходит в выход кернела как LICENSE-ms-pred)."""
    text = path.read_text()
    if not text.startswith("MIT License") or "\nCopyright (c) " not in text \
            or "The above copyright notice and this permission notice shall be included" not in text:
        raise SystemExit(f"{path}: не текст лицензии MIT с копирайтом")
    if '"""' in text or "\\" in text:
        raise SystemExit(f"{path}: текст не вставляется в строку \"\"\"…\"\"\" как есть")
    return f'# {path.relative_to(ROOT).as_posix()}, дословно\nMS_PRED_LICENSE = """{text}"""\n'


def run_source() -> str:
    """run.py = HEADER + определения SHARED из mspcheck + текст лицензии ms-pred + BODY. Проверки сборки: BODY не
    переопределяет SHARED и MS_PRED_LICENSE, sha best.ckpt совпадает с EXPECTED_SHA['glacier'] mspcheck, в SOURCES есть
    'glacier'."""
    own = {n for node in ast.parse(BODY).body for n in _defined(node)} & (set(SHARED) | {"MS_PRED_LICENSE"})
    if own:
        raise SystemExit(f"BODY переопределяет общие имена mspcheck: {sorted(own)}")
    if _literal(BODY, "OFFICIAL_SHA") != _literal(msp.RUN, "EXPECTED_SHA")["glacier"]:
        raise SystemExit("OFFICIAL_SHA ≠ EXPECTED_SHA['glacier'] кернела casmi-mspcheck")
    if "glacier" not in _literal(msp.RUN, "SOURCES"):
        raise SystemExit("в SOURCES casmi-mspcheck нет 'glacier'")
    src = (HEADER + "\n\n# ---------- из кернела casmi-mspcheck (scripts/prepare_kaggle_mspcheck.py), без изменений "
           "----------\n\n" + shared_source() + "\n\n\n# ---------- лицензия ms-pred ----------\n\n" + licence_source()
           + "\n\n# ---------- экспорт ----------\n" + BODY)
    compile(src, "run.py", "exec")
    return src


def _ns() -> dict:
    """Код кернела как модуль (без запуска main) — для самопроверки и тестов."""
    ns = {"__name__": "glckpt_run"}
    exec(compile(run_source(), "glckpt_run.py", "exec"), ns)
    return ns


# ---------------- самопроверка ----------------

# hp фальшивого «официального» чекпойнта: ключ на '_' (как служебные ключи Lightning), кортеж, список, None, float, bool
FAKE_HP = {"hidden_size": 8, "layers": 2, "dropout": 0.1, "embed_adduct": True, "node_feats": [5, 3],
           "loss_fn": "cosine", "bins": (0, 1500), "extra": None,
           "_instantiator": "lightning.pytorch.cli.instantiate_module"}


def tiny_model(hidden_size, layers, dropout, embed_adduct, node_feats, loss_fn, bins, extra):
    """Крошечная модель: аргументы — ровно ключи FAKE_HP без '_' (как JointModel(**hp) в раннере)."""
    import torch

    m = torch.nn.Module()
    m.enc = torch.nn.Linear(node_feats[0], hidden_size)
    m.blocks = torch.nn.ModuleList(torch.nn.Linear(hidden_size, hidden_size) for _ in range(layers))
    m.norm = torch.nn.BatchNorm1d(hidden_size)
    if embed_adduct:
        m.adduct_embedder = torch.nn.Embedding(node_feats[1], hidden_size)
    m.drop = torch.nn.Dropout(dropout)
    return m


def runner_load(path, factory):
    """Контракт раннера (casmi.glr.api.load_model без пина и вендора): torch.load(map_location='cpu',
    weights_only=True), hp без ключей на '_', factory(**hp), строгий load_state_dict → (модель, hp)."""
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=True)
    hp = {k: v for k, v in obj["hyper_parameters"].items() if not str(k).startswith("_")}
    m = factory(**hp)
    m.load_state_dict(obj["state_dict"], strict=True)
    return m, hp


class Payload:
    """Объект, распаковка которого настоящим pickle вызывает print(text) (REDUCE на builtins.print): проверка, что
    load_official не исполняет глобалы не из списка."""

    def __init__(self, text: str):
        self.text = text

    def __reduce__(self):
        return print, (self.text,)


def make_fixture(root: Path, hp: dict | None = None, state_dict=None, ahmed_private: bool = False,
                 ahmed_renamed: bool = False, mutate: bool = False, ahmed_meta: bool = True,
                 payload: str | None = None) -> dict:
    """Фальшивые входы кернела под root.

    «Официальный» best.ckpt — чекпойнт Lightning: hyper_parameters — AttributeDict модуля, которого после сохранения нет
    (weights_only=True его не читает, нужен загрузчик с заглушками), state_dict — m.state_dict() крошечной модели как
    есть (OrderedDict с _metadata, NaN и int64-буфер), плюс optimizer_states и callbacks. Он лежит в zip «папки Dropbox»
    → GLACIER_checkpoint.zip → best.ckpt, источник — file://. «ahmed» — input/casmi26-glacier/ckpt/glacier.pt, самое
    естественное пересохранение: ck = torch.load(best.ckpt) → {hyper_parameters: dict(ck['hyper_parameters']) (без
    ключей на '_', если не ahmed_private), state_dict: ck['state_dict'] (с _metadata; без него — если не ahmed_meta)}.
    ahmed_renamed — сохранён под другим именем и переименован (другая папка в zip: ни один вариант не совпадёт
    побайтно); mutate — один элемент сдвинут на 1 ulp; payload — в hyper_parameters и optimizer_states официального
    файла лежит Payload(payload) (тогда ahmed собирается из копий, best.ckpt настоящим pickle не читается)."""
    import collections
    import copy
    import hashlib
    import os
    import types
    import zipfile

    import torch

    hp = dict(FAKE_HP if hp is None else hp)
    if state_dict is None:
        torch.manual_seed(0)
        m = tiny_model(**{k: v for k, v in hp.items() if not k.startswith("_")})
        with torch.no_grad():
            m.norm.running_mean[0] = float("nan")
            m.norm.num_batches_tracked += 3
        state_dict = m.state_dict()
    sd = state_dict if isinstance(state_dict, collections.OrderedDict) else collections.OrderedDict(state_dict)
    off = root / "official"
    off.mkdir(parents=True)
    mod = types.ModuleType("fake_pl_parsing")

    class AttributeDict(dict):
        pass

    AttributeDict.__module__ = mod.__name__
    AttributeDict.__qualname__ = "AttributeDict"
    mod.AttributeDict = AttributeDict
    ck_hp = AttributeDict(hp)
    opt = [{"state": {0: {"exp_avg": torch.ones(3)}}, "param_groups": [{"lr": 1e-3}]}]
    if payload is not None:
        ck_hp["evil"] = Payload(payload)
        opt[0]["param_groups"][0]["evil"] = Payload(payload)
    ckpt = {"epoch": 41, "global_step": 4200, "pytorch-lightning_version": "2.1.0", "state_dict": sd, "loops": {},
            "callbacks": {"ModelCheckpoint{'monitor': 'val_loss'}":
                          {"best_model_path": "results/glacier_msg/best.ckpt"}},
            "optimizer_states": opt, "lr_schedulers": [], "hparams_name": "kwargs", "hyper_parameters": ck_hp}
    sys.modules[mod.__name__] = mod
    try:
        torch.save(ckpt, off / "best.ckpt")
        if payload is None:     # ahmed: ck = torch.load(best.ckpt) обычным pickle, класс AttributeDict есть
            ck = torch.load(off / "best.ckpt", map_location="cpu", weights_only=False)
            a_sd, a_hp = ck["state_dict"], dict(ck["hyper_parameters"])
        else:
            a_sd, a_hp = copy.deepcopy(sd), dict(hp)
    finally:
        del sys.modules[mod.__name__]
    with zipfile.ZipFile(off / "GLACIER_checkpoint.zip", "w") as z:
        z.write(off / "best.ckpt", "best.ckpt")
        z.writestr("hparams.yaml", "hidden_size: 8\n")
    with zipfile.ZipFile(off / "dropbox_folder.zip", "w") as z:
        z.writestr("/", "")
        z.write(off / "GLACIER_checkpoint.zip", "GLACIER_checkpoint.zip")
    if not ahmed_meta:
        a_sd = collections.OrderedDict(a_sd.items())
    if mutate:
        k = next(k for k, v in a_sd.items() if v.is_floating_point() and v.numel() > 1)
        flat = a_sd[k].view(-1)
        flat[1] = torch.nextafter(flat[1], torch.tensor(1e9, dtype=flat.dtype))
    a_hp = {k: v for k, v in a_hp.items() if ahmed_private or not str(k).startswith("_")}
    target = root / "input" / "casmi26-glacier" / "ckpt" / "glacier.pt"
    target.parent.mkdir(parents=True)
    tmp = target.with_name("renamed.pt") if ahmed_renamed else target
    torch.save({"hyper_parameters": a_hp, "state_dict": a_sd}, tmp)
    if ahmed_renamed:
        os.replace(tmp, target)

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    return {"input": str(root / "input"), "source": "file://" + str(off / "dropbox_folder.zip"),
            "best": str(off / "best.ckpt"), "official_sha": sha(off / "best.ckpt"), "ahmed": str(target),
            "ahmed_sha": sha(target), "hp": hp, "sd": sd}


def run_fixture(fx: dict, tmp: Path, **kw) -> tuple[dict, dict]:
    """main() кернела (свежее пространство имён) на входах make_fixture → (пространство имён, result)."""
    ns = _ns()
    args = dict(work=str(tmp / "work"), out=str(tmp / "out"), source=fx["source"], official_sha=fx["official_sha"],
                ahmed_sha=fx["ahmed_sha"])
    args.update(kw)
    return ns, ns["main"](fx["input"], **args)


def selftest() -> None:
    """Сквозной прогон кода кернела на фальшивых чекпойнтах: PASS (байтовое совпадение с _metadata и без него, вариант
    по умолчанию), FAIL при сдвинутом тензоре, при чужом sha best.ckpt и при полезной нагрузке pickle (она не
    исполняется)."""
    import contextlib
    import io
    import tempfile

    import torch

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        fx = make_fixture(tmp / "fx")
        ns, res = run_fixture(fx, tmp / "r1")
        out = tmp / "r1" / "out"
        assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
        assert res["variant"]["name"] == "public_od_meta" and res["export"]["byte_identical"], res["variant"]
        assert res["export"]["sha256"] == fx["ahmed_sha"] and res["determinism"]["equal"]
        assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == sorted(ns["OUT_FILES"])
        assert (out / "LICENSE-ms-pred").read_text() == MS_PRED_LICENSE_FILE.read_text()
        assert res["work_removed"] and not (tmp / "r1" / "work").exists()
        m, hp = runner_load(out / "ckpt" / "glacier.pt", tiny_model)
        assert set(hp) == {k for k in FAKE_HP if not k.startswith("_")} and hp["bins"] == (0, 1500)
        assert all(ns["_bits_equal"](v, fx["sd"][k]) for k, v in m.state_dict().items())
        print("PASS, байтовое совпадение с ck['state_dict'] как есть (public_od_meta): ok")

        fx = make_fixture(tmp / "fx1", ahmed_meta=False)
        ns, res = run_fixture(fx, tmp / "r1b")
        assert res["verdict"] == "PASS" and res["variant"]["byte_identical_variants"] == ["public_od"], res["variant"]
        print("PASS, байтовое совпадение без _metadata (public_od): ok")

        fx = make_fixture(tmp / "fx2", ahmed_renamed=True)
        ns, res = run_fixture(fx, tmp / "r2")
        assert res["verdict"] == "PASS" and res["variant"]["name"] == "full_od_meta", res.get("variant")
        assert not res["export"]["byte_identical"] and res["zip_vs_ahmed"]["top"] == ["glacier", "renamed"]
        obj = torch.load(tmp / "r2" / "out" / "ckpt" / "glacier.pt", map_location="cpu", weights_only=True)
        assert list(obj["hyper_parameters"]) == list(FAKE_HP) and type(obj["state_dict"]).__name__ == "OrderedDict"
        assert obj["state_dict"]._metadata == fx["sd"]._metadata
        runner_load(tmp / "r2" / "out" / "ckpt" / "glacier.pt", tiny_model)
        print("PASS без байтового совпадения (full_od_meta, ключи на '_' сохранены, раннер их отбрасывает): ok")

        fx = make_fixture(tmp / "fx3", mutate=True)
        ns, res = run_fixture(fx, tmp / "r3")
        c = res["checks"]["state_dict_vs_ahmed"]
        assert res["verdict"] == "FAIL" and not c["ok"] and c["n_mismatched"] == 1, c
        assert c["mismatched"][0]["reason"] == "values" and res["checks"]["export_vs_official"]["ok"]
        assert not (tmp / "r3" / "out" / "ckpt").exists() and (tmp / "r3" / "out" / "glacier_ckpt_export.json").exists()
        print("FAIL при сдвинутом тензоре ahmed: ok")

        ns, res = run_fixture(fx, tmp / "r4", official_sha="0" * 64)
        assert res["verdict"] == "FAIL" and not res["checks"]["official_sha"]["ok"] and not ns["STUBBED"]
        assert "export" not in res and not (tmp / "r4" / "work").exists()
        print("FAIL при чужом sha best.ckpt (pickle не распаковывается): ok")

        marker = "GLCKPT-SELFTEST-PAYLOAD-EXECUTED"
        fx = make_fixture(tmp / "fx5", payload=marker)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns, res = run_fixture(fx, tmp / "r5")
        assert marker not in buf.getvalue() and "builtins.print" in ns["STUBBED"], sorted(ns["STUBBED"])
        assert res["verdict"] == "FAIL" and "hp/evil" in res["error"] and "export" not in res, res.get("error")
        print("FAIL при полезной нагрузке pickle в best.ckpt (builtins.print не вызван): ok")
    print("SELFTEST OK")


# ---------------- CLI ----------------

def build(user: str, out: Path | None = None) -> Path:
    d = Path(out) if out else config.artifacts_dir() / "kaggle" / "glckpt_kernel"
    src = run_source()
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(src)
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [GLACIER_DS], "competition_sources": [],
            "kernel_sources": [], "model_sources": [], "docker_image": GOOD_IMAGE}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return d


def main(argv: list[str] | None = None) -> Path | None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернела на Kaggle")
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/glckpt_kernel)")
    ap.add_argument("--selftest", action="store_true", help="самопроверка кода кернела локально (torch CPU)")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
    if not a.user:
        if not a.selftest:
            ap.error("нужен --user (или --selftest)")
        return None
    d = build(a.user, a.out)
    print(f"готово: {d} (kaggle kernels push -p {d}; выход — ckpt/glacier.pt, NOTICE.md, LICENSE-ms-pred, "
          "glacier_ckpt_export.json)")
    return d


if __name__ == "__main__":
    main()
