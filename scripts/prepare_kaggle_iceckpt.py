"""Свой экспорт официальных чекпойнтов ICEBERG (ms-pred, ICEBERG 2.1, обучен на MassSpecGym «msg_all», MIT) вместо
ckpt/gen.pt и ckpt/inten.pt датасета ahmedberatozer/casmi26-iceberg: в том датасете есть обёрточный код без лицензии,
а будущему своему раннеру ICEBERG (чистая комната, как casmi.glr) нужны только веса. Брат-близнец casmi-glacier-ckpt.

  artifacts/kaggle/iceckpt_kernel/ — script-кернел <user>/casmi-iceberg-ckpt: CPU, интернет включён, образ GOOD_IMAGE
                                     (prepare_kaggle_glr.py: torch 2.10, как у сабмита), данных соревнования нет;
                                     датасет — только ahmedberatozer/casmi26-iceberg как цель сравнения: из него
                                     читаются два файла, ckpt/gen.pt и ckpt/inten.pt; код, колёса и прочее не
                                     открываются.
  Кернел скачивает папку msg_all (ссылка Dropbox из README ms-pred, SOURCES['iceberg'] кернела casmi-mspcheck), с
  пределами размеров распаковывает её (вложенные zip тоже; член, чьё имя после нормализации _safe_name становится или
  перестаёт быть *.zip, — 'inner.zip/.', 'inner.zip\\' — FAIL до распаковки: unpack решает о вложенном zip по
  нормализованному имени, archive_budget — по сырому, и такой архив распаковался бы мимо MAX_UNPACKED_BYTES) и ищет оба
  best.ckpt по закреплённым sha256: gen/best.ckpt
  77d78adf…f16a, inten_contr/best.ckpt d2785ff3…a7fa (KNOWN_SHA casmi-mspcheck, замер 2026-10-15). Если хоть один sha не
  найден — FAIL, и ни один файл не распаковывается pickle. Каждый файл папки (hparams.yaml и т.п.) попадает в провенанс
  с размером и sha256, мелкие текстовые — ещё и текстом (YAML не разбирается). Совпавшие файлы грузит load_official
  casmi-glacier-ckpt (распаковщик pickle со списком разрешённых глобалов ALLOWED_GLOBALS; прочие глобалы — инертные
  заглушки _Stub, не импортируются и не вызываются).
  По каждой модели (gen, inten): экспорт {hyper_parameters: простая копия, state_dict: OrderedDict официального файла с
  _metadata} в файл с именем gen.pt / inten.pt (имя папки внутри zip torch.save берёт из имени файла). Экспорт — всегда
  первый собранный из DEFAULT_VARIANTS (full_od_meta: все ключи hp, OrderedDict с _metadata; без _metadata в официальном
  файле — full_od), то есть зависит только от официального best.ckpt, а не от содержимого датасета ahmed. Варианты
  VARIANTS casmi-glacier-ckpt сохраняются ради байтового совпадения с файлом ahmed — только отчёт (byte_identical_variants
  в провенансе); повторное сохранение (детерминизм, справочно).
  Файл ahmed читается torch.load(weights_only=True), а если так не читается (pickle.UnpicklingError) — тем же
  распаковщиком с разрешёнными глобалами; обычного pickle для файлов датасета нет. Пинов sha256 у файлов ahmed нет:
  sha записывается в провенанс.
  PASS: оба sha256 официальных файлов; по каждой модели файл ahmed найден и прочитан; экспорт читается
  weights_only=True; state_dict побитово равен официальному (ключи, порядок, dtype, форма, биты, _metadata как у
  варианта) и файлу ahmed (ключи, порядок, dtype, форма, биты); hp экспорта = официальным; hp без '_' = hp ahmed без
  '_' с типами. Если hp ahmed отличаются только «законно» (ключ отброшен или добавлен, тот же смысл другим типом:
  tuple/list, int/float, скаляр numpy), проверка hp_vs_ahmed — справочная, различия перечислены; конфликт значения
  общего ключа или hp ahmed не из простых типов — FAIL.
  Выходы — только /kaggle/working: ckpt/gen.pt, ckpt/inten.pt, NOTICE.md и LICENSE-ms-pred (только при PASS; лицензия
  ms-pred — дословно из src/casmi/glft/vendor), iceberg_ckpt_export.json (всегда). Скачанное — в /tmp/iceckpt, в конце
  удаляется. Последняя строка лога: «ICECKPT VERDICT: PASS|FAIL gen_sha=… inten_sha=… byte_identical=gen:…,inten:…»
  (byte_identical — sha256 экспорта = sha256 файла ahmed).
  Код не дублируется: определения скачивания, распаковки, заглушки и побитового сравнения берутся по имени (ast) из
  prepare_kaggle_mspcheck.RUN (тот же набор, что у casmi-glacier-ckpt), пределы, загрузчик официального файла, простые
  копии hp, сравнения и варианты — по имени из prepare_kaggle_glckpt.BODY. Нет имени — сборка падает. Сборщик
  casmi-glacier-ckpt не меняется (его run.py закреплён тестом по sha256).

  python scripts/prepare_kaggle_iceckpt.py --selftest              # крошечные фальшивые чекпойнты, file://
  python scripts/prepare_kaggle_iceckpt.py --user kratosyan        # → artifacts/kaggle/iceckpt_kernel
  kaggle kernels push -p artifacts/kaggle/iceckpt_kernel           # публикация — по согласию пользователя
  kaggle kernels output kratosyan/casmi-iceberg-ckpt -p <папка>    # ckpt/*.pt, NOTICE.md, LICENSE-ms-pred, json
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

import prepare_kaggle_glckpt as gl  # noqa: E402
import prepare_kaggle_mspcheck as msp  # noqa: E402
from prepare_kaggle_glr import GOOD_IMAGE  # noqa: E402

ICEBERG_DS = "ahmedberatozer/casmi26-iceberg"     # только цель сравнения: ckpt/gen.pt и ckpt/inten.pt

from casmi import config  # noqa: E402

SLUG = "casmi-iceberg-ckpt"
# определения кернела casmi-glacier-ckpt, которые входят в run.py дословно (каждое отдельно, без комментариев между
# ними; порядок — как в glckpt). Константы GLACIER (OFFICIAL_SHA, AHMED_*, OUT_FILES, пределы, LICENCE), его load_ahmed,
# run, notice и main не входят: у ICEBERG свои.
GL_SHARED = ("HS", "VARIANTS", "DEFAULT_VARIANTS", "SMALL_RECORDS", "_LEAF", "ALLOWED_GLOBALS", "file_size_cap",
             "_zip_budget", "archive_budget", "_AllowUnpickler", "ALLOW_PICKLE", "load_official", "plain_hp",
             "typed_diff", "sd_bitwise", "zip_records", "zip_diff", "build_obj", "prepare_dirs", "clear_outputs")

HEADER = r'''"""casmi-iceberg-ckpt (scripts/prepare_kaggle_iceckpt.py): свой экспорт официальных чекпойнтов ICEBERG.

Источник — папка msg_all из README ms-pred (github.com/coleygroup/ms-pred, MIT; ICEBERG 2.1, обучен на MassSpecGym):
gen/best.ckpt (генератор фрагментов) и inten_contr/best.ckpt (модель интенсивностей). Оба файла ищутся по закреплённым
sha256 и пересохраняются как {hyper_parameters, state_dict} в /kaggle/working/ckpt/gen.pt и ckpt/inten.pt, затем
сверяются с ckpt/gen.pt и ckpt/inten.pt датасета ahmedberatozer/casmi26-iceberg. Файлы ahmed — только цель сравнения:
torch.load(weights_only=True), а если так не читаются — тот же распаковщик с разрешёнными глобалами, что и у
официальных; ничего из них в экспорт не попадает, код и колёса датасета не читаются и не исполняются.
Скачивание, распаковка, заглушка недостающих классов и побитовое сравнение тензоров — функции кернела casmi-mspcheck
(scripts/prepare_kaggle_mspcheck.py); пределы размеров, загрузчик официального чекпойнта (load_official,
ALLOWED_GLOBALS), простые копии hp, сравнения и варианты экспорта — функции кернела casmi-glacier-ckpt
(scripts/prepare_kaggle_glckpt.py). И те и другие вставлены без изменений.
"""
import collections, contextlib, glob, hashlib, json, math, os, pickle, platform, re, shutil, sys, time, traceback
import types, urllib.parse, urllib.request, zipfile

import torch
'''

# Новый код кернела (без .format: фигурные скобки как есть). Официальный best.ckpt распаковывается pickle только после
# совпадения sha256 с закреплённым и только через load_official (разрешённые глобалы); файлы ahmed — weights_only=True,
# а если так не читаются — тот же распаковщик с разрешёнными глобалами.
BODY = r'''
# sha256 официальных файлов папки msg_all (KNOWN_SHA кернела casmi-mspcheck, замер 2026-10-15): gen/best.ckpt,
# inten_contr/best.ckpt
OFFICIAL_SHA = {"gen": "77d78adf7b60e2fdf68b45db39346c7bde2a1a2dbf57c5e7fc2b05223d43f16a",
                "inten": "d2785ff38beb52a1a22200832ed07b9817709470aa03d45bf6af75905bdaa7fa"}
MODELS = ("gen", "inten")
# где файл лежит в папке msg_all (справочно: официальный файл ищется по sha256, путь только записывается)
OFFICIAL_REL = {"gen": "gen/best.ckpt", "inten": "inten_contr/best.ckpt"}
ARCHIVE_BYTES_2026_10_15 = 82168276     # msg_all.zip 15.10 (справочно: zip папки Dropbox собирается при скачивании)
AHMED_GLOB = {m: f"casmi26-iceberg/**/ckpt/{m}.pt" for m in MODELS}
# torch.save называет папку внутри zip по имени файла: все сохранения модели — под этим именем
EXPORT_NAME = {m: f"{m}.pt" for m in MODELS}
OUT_FILES = ("ckpt/gen.pt", "ckpt/inten.pt", "iceberg_ckpt_export.json", "NOTICE.md", "LICENSE-ms-pred")
# Пределы скачанного (как у casmi-glacier-ckpt): один файл (архив, член архива) — RLIMIT_FSIZE на время скачивания и
# распаковки; сумма размеров, заявленных в каталогах zip (с вложенными), — до распаковки. msg_all.zip — около 82 МБ.
MAX_FILE_BYTES = 2 << 30
MAX_UNPACKED_BYTES = 4 << 30
# мелкие текстовые файлы папки (hparams.yaml и т.п.) попадают в провенанс текстом; YAML не разбирается
TEXT_EXT = (".yaml", ".yml", ".json", ".txt", ".md", ".csv", ".tsv", ".log")
TEXT_MAX = 64 << 10
# проверки модели, обязательные для PASS (determinism, byte_identical и ahmed_matches_variant — справочно; hp_vs_ahmed
# — справочно, если hp ahmed отличаются от наших только законно, см. hp_vs_ahmed)
PER_MODEL = ("ahmed_loaded", "export_weights_only", "export_vs_official", "export_hp_vs_official",
             "state_dict_vs_ahmed", "hp_vs_ahmed")
REQUIRED = ("official_sha",) + tuple(f"{m}.{k}" for m in MODELS for k in PER_MODEL)
MS_PRED_COPYRIGHT = next(s for s in MS_PRED_LICENSE.splitlines() if s.startswith("Copyright"))
LICENCE = {
    "weights": "official MassSpecGym-trained ICEBERG checkpoints (folder msg_all: gen/best.ckpt, "
               "inten_contr/best.ckpt) linked from the README of https://github.com/coleygroup/ms-pred",
    "ms_pred": f"MIT licence, {MS_PRED_COPYRIGHT}; coleygroup/ms-pred, commit "
               "708148c2a8eb0c32120644436fefd2fe90cd2214; full text: LICENSE-ms-pred",
    "model": "ICEBERG: Goldman et al., Anal. Chem. 2024; Wang et al. 2025, bioRxiv, doi:10.1101/2025.05.28.656653",
    "training_data": "MassSpecGym: Bushuiev et al., NeurIPS 2024 Datasets and Benchmarks",
    "comparison_only": "ahmedberatozer/casmi26-iceberg: only ckpt/gen.pt and ckpt/inten.pt, read with "
                       "torch.load(weights_only=True) or, where that fails, with the same allow-list unpickler as the "
                       "official files (unknown globals become inert stubs), as comparison targets; nothing from them "
                       "is copied into the export, no code, wheel or other file of that dataset is read or run",
}
INPUT = os.environ.get("ICECKPT_INPUT", "/kaggle/input")
WORK = os.environ.get("ICECKPT_WORK", "/tmp/iceckpt")
OUT = os.environ.get("ICECKPT_OUT", "/kaggle/working")
SOURCE = os.environ.get("ICECKPT_SOURCE", "")        # тесты: file://<zip> вместо папки Dropbox


# ---------- папка msg_all ----------

def _zip_names(z, depth):
    for info in z.infolist():
        name = _safe_name(info.filename)
        if info.is_dir() or name is None:
            continue
        if name.lower().endswith(".zip") != info.filename.lower().endswith(".zip"):
            raise ValueError(f"член архива {info.filename!r}: после нормализации — {name!r}; вложенный zip "
                             "распаковался бы мимо MAX_UNPACKED_BYTES — не распаковывается")
        if name.lower().endswith(".zip") and depth + 1 <= 4:
            with z.open(info) as f:
                if zipfile.is_zipfile(f):
                    with zipfile.ZipFile(f) as inner:
                        if not any(n == "data.pkl" or n.endswith("/data.pkl") for n in inner.namelist()):
                            _zip_names(inner, depth + 1)


def zip_names_check(path):
    """Имена членов zip (и вложенных zip, которые распакует unpack casmi-mspcheck) до распаковки: unpack решает, что
    член — вложенный архив, по нормализованному имени (_safe_name), archive_budget casmi-glacier-ckpt — по сырому. Член,
    у которого ответ «*.zip?» различается ('inner.zip/.', 'inner.zip\\'), распаковался бы без учёта в
    MAX_UNPACKED_BYTES → ValueError. Вызывается после archive_budget: всё, что открывается здесь, тот уже проверил по
    размерам (член со странным именем не открывается)."""
    if zipfile.is_zipfile(path) and not is_torch_zip(path):
        with zipfile.ZipFile(path) as z:
            _zip_names(z, 0)


@contextlib.contextmanager
def own_stubs(rec):
    """Глобалы, которые распаковщик заменил заглушками за время контекста, → rec['stubbed']; общий STUBBED после
    контекста — объединение всех загрузок."""
    saved = set(STUBBED)
    STUBBED.clear()
    try:
        yield
    finally:
        rec["stubbed"] = sorted(STUBBED)
        STUBBED.update(saved)


def _tail(rel, tail):
    return rel == tail or rel.endswith("/" + tail)


def folder_files(files, arc, xdir):
    """Файлы распакованной папки → ([{path, bytes, sha256, text?}], {path: путь на диске}). Мелкие текстовые файлы
    (TEXT_EXT, до TEXT_MAX байт) читаются как текст и не разбираются."""
    recs, paths = [], {}
    for p in sorted(files):
        rel = os.path.relpath(p, xdir) if p != arc else os.path.basename(p)
        r = {"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p)}
        log(f"   {r['sha256']}  {r['bytes']:>11}  {rel}")
        if rel.lower().endswith(TEXT_EXT) and r["bytes"] <= TEXT_MAX:
            with open(p, encoding="utf-8", errors="replace") as f:
                r["text"] = f.read()
            for s in r["text"].splitlines()[:40]:
                log("        " + s)
        recs.append(r)
        paths[rel] = p
    return recs, paths


def expanded_archives(xdir, files):
    """Вложенные zip, которые unpack распаковал (в списке файлов их нет): путь, размер, sha256."""
    listed, out = set(files), []
    for d, _, names in os.walk(xdir):
        for n in names:
            p = os.path.join(d, n)
            if p not in listed:
                out.append({"path": os.path.relpath(p, xdir), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    return sorted(out, key=lambda r: r["path"])


# ---------- файлы ahmed (цель сравнения) ----------

def find_ahmed(input_root, m):
    return sorted(glob.glob(os.path.join(input_root, "**", AHMED_GLOB[m]), recursive=True), key=len)


def load_ahmed(input_root, m, res):
    """ckpt/<m>.pt ahmed → (путь, hp, state_dict) или None (проверка <m>.ahmed_loaded). Сначала
    torch.load(weights_only=True); если так файл не читается (pickle.UnpicklingError: глобал вне списка torch) — тот
    же _AllowUnpickler, что и у официального best.ckpt: разрешённые глобалы настоящие, прочие — инертные заглушки,
    ничего не исполняется. Обычного pickle для файлов датасета нет; другие его файлы не открываются."""
    chk, key = res["checks"], f"{m}.ahmed_loaded"
    hits = find_ahmed(input_root, m)
    ah = res["models"][m]["ahmed"] = {"glob": AHMED_GLOB[m], "hits": hits[:5]}
    if not hits:
        chk[key] = {"ok": False, "required": True, "note": f"{AHMED_GLOB[m]} не найден под {input_root}"}
        log("ОШИБКА:", chk[key]["note"])
        return None
    p = hits[0]
    ah.update(path=p, sha256=sha256(p), bytes=os.path.getsize(p))
    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
        ah["loader"] = "weights_only=True"
    except pickle.UnpicklingError as e:
        lines = [s.strip() for s in str(e).splitlines() if "Unsupported" in s or "WeightsUnpickler" in s]
        ah.update(loader="allow-list", weights_only_error=(lines or [str(e)[:300]])[:3])
        log(f"   ahmed {m}: weights_only=True не читает ({ah['weights_only_error'][0][:200]}) — распаковщик с "
            "разрешёнными глобалами")
        try:
            with own_stubs(ah):
                obj = torch.load(p, map_location="cpu", weights_only=False, pickle_module=ALLOW_PICKLE)
        except Exception as e2:
            chk[key] = {"ok": False, "required": True, "loader": ah["loader"], "error": repr(e2)[:500]}
            log(f"ОШИБКА: ahmed {m} не читается и распаковщиком с разрешёнными глобалами: {e2!r}")
            return None
    except Exception as e:             # битый файл и т.п.: распаковщиком с заглушками не пробуем
        ah["loader"] = "weights_only=True"
        chk[key] = {"ok": False, "required": True, "loader": ah["loader"], "error": repr(e)[:500]}
        log(f"ОШИБКА: ahmed {m} не читается: {e!r}")
        return None
    hp = obj.get("hyper_parameters") if isinstance(obj, dict) else None
    sd = obj.get("state_dict") if isinstance(obj, dict) else None
    good = isinstance(hp, dict) and isinstance(sd, dict) and bool(sd) and all(torch.is_tensor(v) for v in sd.values())
    ah.update(top_keys=[str(k) for k in obj] if isinstance(obj, dict) else type(obj).__name__,
              hp_type=f"{type(hp).__module__}.{type(hp).__name__}", state_dict_type=type(sd).__name__,
              state_dict_metadata=getattr(sd, "_metadata", None) is not None,
              n_tensors=len(sd) if isinstance(sd, dict) else None)
    if isinstance(obj, dict):
        ah["extra_top"] = {str(k): json.dumps(_plain(v), ensure_ascii=False, default=str)[:300]
                           for k, v in obj.items() if k not in ("hyper_parameters", "state_dict")}
    if isinstance(hp, dict):
        ah["hp_private_keys"] = [str(k) for k in hp if str(k).startswith("_")]
    chk[key] = {"ok": good, "required": True, "loader": ah["loader"]}
    if not good:
        chk[key]["note"] = "не {hyper_parameters: dict, state_dict: непустой словарь тензоров}"
    log(f"   ahmed {m} {p}: sha256 {ah['sha256']}, {ah['bytes']} байт, загрузчик {ah['loader']}, ключи "
        f"{ah['top_keys']}, state_dict {ah['state_dict_type']} ({ah['n_tensors']}, _metadata "
        f"{'есть' if ah['state_dict_metadata'] else 'нет'}), hp {ah['hp_type']}, заглушки {ah.get('stubbed', [])}")
    return (p, hp, sd) if good else None


def hp_vs_ahmed(e_hp, a_hp):
    """hp экспорта против hp ahmed, ключи без '_'. hp ahmed сначала сводятся plain_hp к простым типам (заглушки без
    состояния → dict, скаляр numpy → Python; что преобразовано — в ahmed_converted); не сводятся (заглушка с
    состоянием, чужой объект) — обязательная проверка провалена.
    Строго равны (typed_diff: типы и значения; ничего не преобразовано) — проверка обязательная и пройдена. Конфликт
    значения общего ключа (_plain различается) — обязательная, FAIL. Только законные различия (ahmed отбросил или
    добавил ключ, тот же смысл другим типом: tuple/list, int/float, скаляр numpy) — справочно: экспорт сверен с
    официальным файлом (export_hp_vs_official), тензоры — с официальным файлом и с ahmed."""
    pa = {k: v for k, v in e_hp.items() if not str(k).startswith("_")}
    conv = []
    try:
        pb = plain_hp({k: v for k, v in a_hp.items() if not str(k).startswith("_")}, conv, "hp(ahmed)")
    except ValueError as e:
        return {"ok": False, "required": True, "mode": "ahmed_not_plain", "error": str(e)[:500]}
    diffs = typed_diff(pa, pb, "hp", "экспорт", "ahmed")
    common = [k for k in pa if k in pb]
    conflicts = [str(k) for k in common if _plain(pa[k]) != _plain(pb[k])]
    typed_only = [str(k) for k in common if str(k) not in conflicts and typed_diff(pa[k], pb[k])]
    strict = not diffs and not conv
    return {"ok": strict, "required": strict or bool(conflicts),
            "mode": "equal" if strict else "value_conflict" if conflicts else "legit_diff",
            "n_diff": len(diffs), "diffs": diffs[:30], "only_export": [str(k) for k in pa if k not in pb][:30],
            "only_ahmed": [str(k) for k in pb if k not in pa][:30], "value_conflicts": conflicts[:30],
            "type_only": typed_only[:30], "ahmed_converted": conv[:30],
            "same_key_order": [str(k) for k in pa] == [str(k) for k in pb]}


# ---------- экспорт одной модели ----------

def export_model(res, m, best, input_root, work, out):
    chk, rec = res["checks"], res["models"][m]
    off = rec["official"]
    # b. официальный best.ckpt — только load_official (sha256 ещё раз, разрешённые глобалы)
    with own_stubs(off):
        sd_off, hp_off, meta = load_official(best, off["expected_sha256"])
    off.update(sha256=off["expected_sha256"], bytes=os.path.getsize(best), meta=meta)
    if not isinstance(hp_off, dict):
        raise ValueError(f"{m}: hyper_parameters официального чекпойнта: {type(hp_off).__name__}, а не словарь")
    if type(sd_off) not in (dict, collections.OrderedDict):
        raise ValueError(f"{m}: state_dict официального чекпойнта: {type(sd_off).__module__}.{type(sd_off).__name__}")
    bad = [str(k) for k, v in sd_off.items() if not torch.is_tensor(v)]
    if not sd_off or bad:
        raise ValueError(f"{m}: state_dict официального чекпойнта пуст или не из тензоров: {bad[:5]}")
    meta_raw = getattr(sd_off, "_metadata", None)
    off.update(hp_type=f"{type(hp_off).__module__}.{type(hp_off).__name__}", hp_keys=[str(k) for k in hp_off],
               state_dict_type=type(sd_off).__name__,
               state_dict_attrs=sorted(map(str, getattr(sd_off, "__dict__", {}))),
               n_metadata=None if meta_raw is None else len(meta_raw),
               n_tensors=len(sd_off), n_params=int(sum(v.numel() for v in sd_off.values())))
    log(f"   официальный {m} {off['path']}: {len(sd_off)} тензоров, {off['n_params']} параметров, state_dict "
        f"{off['state_dict_type']} (атрибуты {off['state_dict_attrs']}), hp {off['hp_type']} ({len(hp_off)} ключей), "
        f"заглушки {off['stubbed']}, Lightning {meta.get('pytorch-lightning_version')}, эпоха {meta.get('epoch')}, "
        f"шаг {meta.get('global_step')}")
    ahmed = load_ahmed(input_root, m, res)
    a_sha = rec["ahmed"].get("sha256")
    a_path = rec["ahmed"].get("path")
    a_zip = bool(a_path) and zipfile.is_zipfile(a_path)

    # c. простые копии hyper_parameters (все ключи, порядок как в чекпойнте) и _metadata state_dict
    converted = []
    hp_full = dict(plain_hp(hp_off, converted, f"{m}.hp"))
    rec["hp"] = {"n_keys": len(hp_full), "private_keys": [str(k) for k in hp_full if str(k).startswith("_")],
                 "converted": converted}
    log(f"   hp {m}: {len(hp_full)} ключей, на '_': {rec['hp']['private_keys']}, преобразовано: {converted}")
    sd_meta, meta_note = None, "в официальном state_dict нет _metadata"
    if meta_raw is not None:
        try:
            sd_meta = plain_hp(meta_raw, [], "state_dict._metadata")
        except ValueError as e:
            meta_note = f"_metadata официального state_dict не копируется: {e}"
    if sd_meta is None:
        log(f"   {m}: {meta_note}: варианты с _metadata пропущены")

    # d. варианты: sha256 каждого (файл <m>.pt в своей папке), выбор, экспорт и повторное сохранение
    tried = rec["variants"] = []
    for v in VARIANTS:
        r = {"name": v[0], "private_hp": v[1], "state_dict": v[2], "order": list(v[3])}
        tried.append(r)
        if v[2] == "OrderedDict+_metadata" and sd_meta is None:
            r["skipped"] = meta_note
            continue
        d = os.path.join(work, "variants", m, v[0])
        os.makedirs(d)
        p = os.path.join(d, EXPORT_NAME[m])
        torch.save(build_obj(v, hp_full, sd_off, sd_meta), p)
        r.update(sha256=sha256(p), bytes=os.path.getsize(p))
        r["byte_identical"] = r["sha256"] == a_sha
        if a_zip:
            zd = zip_diff(p, a_path)
            r["zip_vs_ahmed"] = {k: zd[k] for k in ("top", "n_differ", "differ", "only_export", "only_ahmed")}
        os.remove(p)
        log(f"   {m} вариант {v[0]:<24} sha256 {r['sha256']} {r['bytes']:>11} байт"
            + ("  = ahmed" if r["byte_identical"] else ""))
    same = [r["name"] for r in tried if r.get("byte_identical")]
    built = [r["name"] for r in tried if "skipped" not in r]
    # экспорт — всегда самая полная простая копия официального файла: формат и sha256 не зависят от того, как ahmed
    # пересохранил свои файлы (у ICEBERG нет пина раннера, под который надо подстраиваться); совпадения — отчёт
    name = next(n for n in DEFAULT_VARIANTS if n in built)
    rec["variant"] = {"name": name, "byte_identical_variants": same, "ahmed_matches_variant": bool(same),
                      "reason": "самая полная простая копия официального файла (все ключи hp, "
                                + ("OrderedDict с _metadata официального state_dict)" if name.endswith("_meta") else
                                   "OrderedDict; _metadata в официальном state_dict нет)")
                                + "; байтовое совпадение вариантов с ckpt/" + EXPORT_NAME[m] + " ahmed — справочно"}
    chk[f"{m}.ahmed_matches_variant"] = {"ok": bool(same), "required": False, "variants": same}
    var = next(v for v in VARIANTS if v[0] == name)
    obj = build_obj(var, hp_full, sd_off, sd_meta)
    export = os.path.join(out, "ckpt", EXPORT_NAME[m])
    os.makedirs(os.path.dirname(export), exist_ok=True)
    torch.save(obj, export)
    again = os.path.join(work, "det", m, EXPORT_NAME[m])
    os.makedirs(os.path.dirname(again))
    torch.save(obj, again)
    e_sha, r_sha = sha256(export), sha256(again)
    v_sha = next(r["sha256"] for r in tried if r["name"] == name)
    det = rec["determinism"] = {"variant_sha256": v_sha, "export_sha256": e_sha, "resave_sha256": r_sha,
                                "equal": e_sha == r_sha == v_sha}
    chk[f"{m}.determinism"] = {"ok": det["equal"], "required": False}
    rec["export"] = {"path": "ckpt/" + EXPORT_NAME[m], "sha256": e_sha, "bytes": os.path.getsize(export),
                     "byte_identical": e_sha == a_sha}
    chk[f"{m}.byte_identical"] = {"ok": e_sha == a_sha, "required": False, "ahmed": a_sha, "got": e_sha}
    log(f"   экспорт {m}: вариант {name}, sha256 {e_sha}, {rec['export']['bytes']} байт; повторное сохранение "
        f"{'совпало' if det['equal'] else 'НЕ совпало'}")

    # e. проверки экспорта, прочитанного так же, как будущий раннер (weights_only=True)
    try:
        ex = torch.load(export, map_location="cpu", weights_only=True)
    except Exception as e:
        chk[f"{m}.export_weights_only"] = {"ok": False, "required": True, "error": repr(e)}
        return
    good = isinstance(ex, dict) and sorted(map(str, ex)) == ["hyper_parameters", "state_dict"]
    chk[f"{m}.export_weights_only"] = {"ok": good, "required": True,
                                       "top_keys": [str(k) for k in ex] if isinstance(ex, dict) else type(ex).__name__}
    if not good:
        return
    e_hp, e_sd = ex["hyper_parameters"], ex["state_dict"]
    c = chk[f"{m}.export_vs_official"] = dict(sd_bitwise(e_sd, sd_off), required=True)
    keep = var[2] == "OrderedDict+_metadata"
    md = typed_diff(getattr(e_sd, "_metadata", None), meta_raw if keep else None, "state_dict._metadata", "экспорт",
                    "официальный" if keep else "ожидалось")
    c["metadata"] = {"kept": keep, "n_diff": len(md), "diffs": md[:10]}
    c["ok"] = c["ok"] and not md
    want = {k: v for k, v in hp_off.items() if var[1] or not str(k).startswith("_")}
    rt = typed_diff(e_hp, obj["hyper_parameters"], "hp", "экспорт", "собранный")
    plain_eq = _plain(e_hp) == _plain(want)
    chk[f"{m}.export_hp_vs_official"] = {"ok": not rt and plain_eq, "required": True, "roundtrip_diffs": rt[:30],
                                         "plain_equal": plain_eq,
                                         "same_key_order": [str(k) for k in e_hp] == [str(k) for k in want]}
    if ahmed:
        ap, a_hp, a_sd = ahmed
        chk[f"{m}.state_dict_vs_ahmed"] = dict(sd_bitwise(e_sd, a_sd), required=True)
        h = chk[f"{m}.hp_vs_ahmed"] = hp_vs_ahmed(e_hp, a_hp)
        if h["mode"] != "equal":
            log(f"   hp {m} против ahmed: {h['mode']}" + ("" if h["required"] else " (справочно)") + ": "
                + json.dumps({k: h[k] for k in h if k not in ("ok", "required", "mode")}, ensure_ascii=False)[:2000])
        ma, mb = getattr(e_sd, "_metadata", None), getattr(a_sd, "_metadata", None)
        rec["metadata_vs_ahmed"] = {"export": ma is not None, "ahmed": mb is not None,
                                    "diffs": typed_diff(ma, mb, "state_dict._metadata", "экспорт", "ahmed")[:10]}
        if a_zip:
            rec["zip_vs_ahmed"] = zip_diff(export, ap)


# ---------- кернел ----------

def run(res, input_root, work, out, url, official_sha):
    chk, src = res["checks"], res["source"]
    # a. папка msg_all: скачать, распаковать (с пределами), найти оба best.ckpt по закреплённым sha256
    log(f"== скачиваю {url}")
    xdir = os.path.join(work, "x")
    with file_size_cap(MAX_FILE_BYTES) as cap:
        src["file_size_cap"] = cap
        arc, used = download(url, os.path.join(work, "dl"))
        src.update(used_url=used, archive=os.path.basename(arc), archive_bytes=os.path.getsize(arc),
                   archive_sha256=sha256(arc))
        log(f"   {src['archive']}: {src['archive_bytes']} байт, sha256 {src['archive_sha256']}")
        src["unpacked_bytes_declared"] = archive_budget(arc)
        zip_names_check(arc)
        files = unpack(arc, xdir)
    chk["archive_bytes_2026_10_15"] = {"ok": src["archive_bytes"] == ARCHIVE_BYTES_2026_10_15, "required": False,
                                       "expected": ARCHIVE_BYTES_2026_10_15, "got": src["archive_bytes"]}
    src["files"], paths = folder_files(files, arc, xdir)
    src["expanded_archives"] = expanded_archives(xdir, files)
    best = {}
    for m in MODELS:
        off = res["models"][m]["official"]
        hit = next((f["path"] for f in src["files"] if f["sha256"] == official_sha[m]), None)
        off.update(path=hit, path_as_expected=hit is not None and _tail(hit, OFFICIAL_REL[m]),
                   by_name={f["path"]: f["sha256"] for f in src["files"] if _tail(f["path"], OFFICIAL_REL[m])})
        if hit is not None:
            best[m] = paths[hit]
    chk["official_sha"] = {"ok": len(best) == len(MODELS), "required": True, "expected": dict(official_sha),
                           "found": {m: res["models"][m]["official"]["path"] for m in MODELS},
                           "by_name": {m: res["models"][m]["official"]["by_name"] for m in MODELS}}
    if len(best) != len(MODELS):
        log("ОШИБКА: не найдены файлы с закреплёнными sha256 "
            f"{[m for m in MODELS if m not in best]} — ни один чекпойнт не распаковывается")
        return
    # b–e. по модели: загрузка, файл ahmed, варианты, экспорт, проверки
    for m in MODELS:
        log(f"== {m}: {res['models'][m]['official']['path']}")
        export_model(res, m, best[m], input_root, work, out)


def notice(res):
    s = res["source"]
    rows, notes = [], []
    for m in MODELS:
        r = res["models"][m]
        e, o, v = r["export"], r["official"], r["variant"]
        var = next(x for x in VARIANTS if x[0] == v["name"])
        rows.append(f"| `ckpt/{EXPORT_NAME[m]}` | `{o['path']}` | {o['sha256']} | {e['sha256']} | {e['bytes']} | "
                    f"`{v['name']}` |")
        meta = ("kept (module versions used by `load_state_dict`)" if var[2] == "OrderedDict+_metadata" else
                "not included")
        notes.append(f"- `ckpt/{EXPORT_NAME[m]}`: state_dict type `{var[2].split('+')[0]}`; the official state_dict's "
                     f"`_metadata` record is {meta}; hyper_parameter keys starting with '_' are "
                     f"{'kept' if var[1] else 'dropped'}")
    nl = "\n"
    return f"""# casmi-iceberg-ckpt — ICEBERG checkpoint export

`ckpt/gen.pt` and `ckpt/inten.pt` are re-serialisations of the official MassSpecGym-trained ICEBERG checkpoints of
ms-pred (folder `msg_all`, linked from the README of https://github.com/coleygroup/ms-pred): `gen/best.ckpt` (fragment
generator) and `inten_contr/best.ckpt` (intensity model), made by this kernel. Each file is
`{{"hyper_parameters": <plain copy of the Lightning hyper_parameters>, "state_dict": <the checkpoint's tensors>}}`,
saved with torch.save (torch {res['torch']}) and loadable with `torch.load(weights_only=True)`. The tensors are
unchanged (checked bit for bit); optimizer state and other Lightning entries are not included.

| file | official file in msg_all | best.ckpt sha256 | export sha256 | bytes | variant |
|---|---|---|---|---|---|
{nl.join(rows)}

{nl.join(notes)}

- source: {s.get('used_url')} ({s.get('archive')}, {s.get('archive_bytes')} bytes, sha256 {s.get('archive_sha256')})
- ms-pred: MIT licence, {MS_PRED_COPYRIGHT}; coleygroup/ms-pred commit 708148c2a8eb0c32120644436fefd2fe90cd2214.
  The full licence text (copyright and permission notice) is in LICENSE-ms-pred next to this file and must accompany
  copies of the checkpoints.
- ICEBERG: Goldman et al., Anal. Chem. 2024; Wang et al. 2025, bioRxiv, doi:10.1101/2025.05.28.656653
- training data: MassSpecGym (Bushuiev et al., NeurIPS 2024 Datasets and Benchmarks)
- ahmedberatozer/casmi26-iceberg was mounted only as a comparison target (ckpt/gen.pt and ckpt/inten.pt); nothing from
  it is in this export, and no code, wheel or other file of that dataset was read or run.

Provenance and all checks: iceberg_ckpt_export.json.
"""


def main(input_root=None, work=None, out=None, source=None, official_sha=None):
    input_root, work, out = input_root or INPUT, work or WORK, out or OUT
    url = source or SOURCE or SOURCES["iceberg"]
    official_sha = dict(official_sha or OFFICIAL_SHA)
    t0 = time.time()
    res = {"verdict": "FAIL", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "torch": torch.__version__, "python": sys.version.split()[0], "platform": platform.platform(),
           "licence": LICENCE, "source": {"url": url},
           "models": {m: {"official": {"expected_sha256": official_sha[m], "expected_path": OFFICIAL_REL[m]}}
                      for m in MODELS},
           "checks": {}}
    log("torch", torch.__version__, "| python", res["python"], "| input:", input_root, "| work:", work, "| out:", out)
    error, ready = None, False
    try:
        prepare_dirs(work, out)
        ready = True
        run(res, input_root, work, out, url, official_sha)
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
    ok = (error is None and all(k in chk for k in REQUIRED)
          and all(c["ok"] for c in chk.values() if c["required"]))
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
            with open(os.path.join(out, "iceberg_ckpt_export.json"), "w") as f:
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
    exp = {m: res["models"][m].get("export") or {} for m in MODELS}
    if error is not None:
        log("ICECKPT VERDICT: FAIL (exception)")
    else:
        log(f"ICECKPT VERDICT: {res['verdict']} gen_sha={exp['gen'].get('sha256', '-')} "
            f"inten_sha={exp['inten'].get('sha256', '-')} byte_identical=gen:{bool(exp['gen'].get('byte_identical'))},"
            f"inten:{bool(exp['inten'].get('byte_identical'))}")
    return res


if __name__ == "__main__":
    main()
'''


# ---------------- сборка run.py ----------------

def gl_source(names: tuple[str, ...] = GL_SHARED, src: str | None = None) -> str:
    """Определения names из кода кернела casmi-glacier-ckpt (BODY) — дословно, в порядке исходника: каждое своим куском
    строк (с декораторами; без комментариев между операторами), подряд идущие операторы одного имени (ALLOW_PICKLE.x =
    …) — одним куском. Нет какого-то имени — SystemExit."""
    src = gl.BODY if src is None else src
    lines = src.splitlines()
    body = ast.parse(src).body
    want = set(names)
    missing = [n for n in names if not any(n in gl._defined(node) for node in body)]
    if missing:
        raise SystemExit(f"prepare_kaggle_glckpt.BODY: нет определений {missing} — run.py не собран")
    spans = []
    for i, node in enumerate(body):
        got = gl._defined(node)
        if not got & want:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        others = {n.lineno for n in body if n is not node} | {n.end_lineno for n in body if n is not node}
        if node.col_offset or others & {start, node.end_lineno}:
            raise SystemExit(f"prepare_kaggle_glckpt.BODY: {sorted(got)} — несколько операторов в строке не "
                             "поддерживаются")
        if spans and spans[-1][2] == i - 1 and spans[-1][3] == got:
            spans[-1][1:3] = [node.end_lineno, i]
        else:
            spans.append([start, node.end_lineno, i, got])
    return "\n\n\n".join("\n".join(lines[a - 1:b]) for a, b, _, _ in spans)


def gl_names() -> set[str]:
    """Все имена, которые определяют операторы GL_SHARED (HS → HS и SH)."""
    return {n for node in ast.parse(gl.BODY).body if gl._defined(node) & set(GL_SHARED) for n in gl._defined(node)}


def run_source() -> str:
    """run.py = HEADER + определения SHARED из mspcheck (как у casmi-glacier-ckpt) + текст лицензии ms-pred +
    определения GL_SHARED из casmi-glacier-ckpt + BODY. Проверки сборки: BODY не переопределяет общие имена и
    MS_PRED_LICENSE, sha best.ckpt совпадают с KNOWN_SHA mspcheck, в SOURCES есть 'iceberg'."""
    own = {n for node in ast.parse(BODY).body for n in gl._defined(node)} & (
        set(gl.SHARED) | gl_names() | {"MS_PRED_LICENSE"})
    if own:
        raise SystemExit(f"BODY переопределяет общие имена mspcheck/glckpt: {sorted(own)}")
    known = gl._literal(msp.RUN, "KNOWN_SHA")
    if gl._literal(BODY, "OFFICIAL_SHA") != {"gen": known["gen/best.ckpt"], "inten": known["inten_contr/best.ckpt"]}:
        raise SystemExit("OFFICIAL_SHA ≠ KNOWN_SHA кернела casmi-mspcheck")
    if "iceberg" not in gl._literal(msp.RUN, "SOURCES"):
        raise SystemExit("в SOURCES casmi-mspcheck нет 'iceberg'")
    src = (HEADER + "\n\n# ---------- из кернела casmi-mspcheck (scripts/prepare_kaggle_mspcheck.py), без изменений "
           "----------\n\n" + gl.shared_source() + "\n\n\n# ---------- лицензия ms-pred ----------\n\n"
           + gl.licence_source() + "\n\n# ---------- из кернела casmi-glacier-ckpt (scripts/prepare_kaggle_glckpt.py), "
           "без изменений ----------\n\n" + gl_source() + "\n\n\n# ---------- экспорт ICEBERG ----------\n" + BODY)
    compile(src, "run.py", "exec")
    return src


def _ns() -> dict:
    """Код кернела как модуль (без запуска main) — для самопроверки и тестов."""
    ns = {"__name__": "iceckpt_run"}
    exec(compile(run_source(), "iceckpt_run.py", "exec"), ns)
    return ns


# ---------------- самопроверка ----------------

# hp фальшивых «официальных» чекпойнтов: ключ на '_' (служебный ключ Lightning), кортеж, None, float, bool, строка
FAKE_HP = {
    "gen": {"hidden_size": 8, "layers": 2, "dropout": 0.1, "node_feats": 5, "embed_adduct": True, "root_encode": "gnn",
            "bins": (0, 1500), "extra": None, "loss_fn": "bce",
            "_instantiator": "lightning.pytorch.cli.instantiate_module"},
    "inten": {"hidden_size": 6, "layers": 1, "dropout": 0.0, "node_feats": 5, "embed_adduct": False,
              "contr_weight": 1.0, "binned_targs": True, "ppm_tol": 20.0},
}
OFFICIAL_DIR = {"gen": "gen", "inten": "inten_contr"}


def tiny_net(hidden_size, layers, dropout, node_feats, embed_adduct, **_):
    """Крошечная модель по hp (лишние ключи — как у настоящих моделей, которые принимают **kwargs)."""
    import torch

    m = torch.nn.Module()
    m.enc = torch.nn.Linear(node_feats, hidden_size)
    m.blocks = torch.nn.ModuleList(torch.nn.Linear(hidden_size, hidden_size) for _ in range(layers))
    m.norm = torch.nn.BatchNorm1d(hidden_size)
    if embed_adduct:
        m.adduct_embedder = torch.nn.Embedding(4, hidden_size)
    m.drop = torch.nn.Dropout(dropout)
    return m


def make_fixture(root: Path, layout: str = "nested", ahmed_restricted: bool = False, ahmed_source: bool = False,
                 ahmed_private: bool = False, mutate: str | None = None, ahmed_hp: dict | None = None,
                 ahmed_drop: dict | None = None, payload: str | None = None, ahmed_payload: str | None = None,
                 decoy: str = "ICECKPT-DECOY-PAYLOAD") -> dict:
    """Фальшивые входы кернела под root.

    «Официальные» gen/best.ckpt и inten_contr/best.ckpt — чекпойнты Lightning: hyper_parameters — AttributeDict модуля,
    которого после сохранения нет (weights_only=True их не читает, нужен загрузчик с заглушками), state_dict —
    m.state_dict() крошечной модели как есть (OrderedDict с _metadata, NaN и int64-буфер), плюс optimizer_states и
    callbacks. Папка msg_all (gen/, inten_contr/ с hparams.yaml, README.txt и приманка archive/gen/best.ckpt с полезной
    нагрузкой pickle, у которой чужой sha) упакована в msg_all.zip; layout 'nested' — он ещё и внутри zip «папки
    Dropbox», 'flat' — источник сам msg_all.zip.
    «ahmed» — input/casmi26-iceberg/ckpt/{gen,inten}.pt, самое естественное пересохранение: ck = torch.load(best.ckpt)
    → {hyper_parameters: dict(ck['hyper_parameters']) без ключей на '_' (с ними — ahmed_private), state_dict:
    ck['state_dict']}. Рядом — «обёрточный код» (wrapper.py, shim/, колесо), который при импорте пишет файл-маркер.
    ahmed_restricted — hp оставлены AttributeDict (weights_only=True не читает), ahmed_source — лишний ключ верхнего
    уровня 'source', mutate — у этой модели один элемент сдвинут на 1 ulp, ahmed_hp / ahmed_drop — {модель: правки hp
    / ключи, которые выбросить}, payload — Payload(payload) в hp официального gen (тогда ahmed собирается из копий),
    ahmed_payload — Payload в hp ahmed gen (нужен загрузчик с заглушками)."""
    import collections
    import copy
    import hashlib
    import os
    import types
    import zipfile

    import torch

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    off = root / "official"
    folder = off / "msg_all"
    folder.mkdir(parents=True)
    mod = types.ModuleType("fake_pl_parsing")

    class AttributeDict(dict):
        pass

    AttributeDict.__module__ = mod.__name__
    AttributeDict.__qualname__ = "AttributeDict"
    mod.AttributeDict = AttributeDict
    fx = {"input": str(root / "input"), "official_sha": {}, "best": {}, "ahmed": {}, "ahmed_sha": {}, "sd": {},
          "hp": {}, "markers": []}
    ds = root / "input" / "casmi26-iceberg"
    (ds / "ckpt").mkdir(parents=True)
    sys.modules[mod.__name__] = mod
    try:
        for i, m in enumerate(("gen", "inten")):
            hp = dict(FAKE_HP[m])
            torch.manual_seed(i)
            net = tiny_net(**hp)
            with torch.no_grad():
                net.norm.running_mean[0] = float("nan")
                net.norm.num_batches_tracked += 3 + i
            sd = net.state_dict()
            ck_hp = AttributeDict(hp)
            opt = [{"state": {0: {"exp_avg": torch.ones(3)}}, "param_groups": [{"lr": 1e-3}]}]
            if payload is not None and m == "gen":
                ck_hp["evil"] = gl.Payload(payload)
                opt[0]["param_groups"][0]["evil"] = gl.Payload(payload)
            ckpt = {"epoch": 7 + i, "global_step": 1000 + i, "pytorch-lightning_version": "1.6.5", "state_dict": sd,
                    "loops": {}, "callbacks": {"ModelCheckpoint{'monitor': 'val_loss'}":
                                               {"best_model_path": f"results/msg_all/{OFFICIAL_DIR[m]}/best.ckpt"}},
                    "optimizer_states": opt, "lr_schedulers": [], "hparams_name": "kwargs", "hyper_parameters": ck_hp}
            d = folder / OFFICIAL_DIR[m]
            d.mkdir()
            torch.save(ckpt, d / "best.ckpt")
            (d / "hparams.yaml").write_text("".join(f"{k}: {v}\n" for k, v in hp.items()))
            if payload is None:     # ahmed: ck = torch.load(best.ckpt) обычным pickle, класс AttributeDict есть
                ck = torch.load(d / "best.ckpt", map_location="cpu", weights_only=False)
                a_sd, a_hp = ck["state_dict"], ck["hyper_parameters"]
            else:
                a_sd, a_hp = copy.deepcopy(sd), AttributeDict(hp)
            a_hp = {k: v for k, v in a_hp.items() if ahmed_private or not str(k).startswith("_")}
            a_hp.update((ahmed_hp or {}).get(m, {}))
            for k in (ahmed_drop or {}).get(m, ()):
                del a_hp[k]
            if ahmed_payload is not None and m == "gen":
                a_hp["evil"] = gl.Payload(ahmed_payload)
            if ahmed_restricted:
                a_hp = AttributeDict(a_hp)
            if mutate == m:
                k = next(k for k, v in a_sd.items() if v.is_floating_point() and v.numel() > 1)
                flat = a_sd[k].view(-1)
                flat[1] = torch.nextafter(flat[1], torch.tensor(1e9, dtype=flat.dtype))
            obj = {"hyper_parameters": a_hp, "state_dict": a_sd}
            if ahmed_source:
                obj["source"] = f"ms-pred msg_all/{OFFICIAL_DIR[m]}/best.ckpt"
            torch.save(obj, ds / "ckpt" / f"{m}.pt")
            fx["best"][m], fx["official_sha"][m] = str(d / "best.ckpt"), sha(d / "best.ckpt")
            fx["ahmed"][m], fx["ahmed_sha"][m] = str(ds / "ckpt" / f"{m}.pt"), sha(ds / "ckpt" / f"{m}.pt")
            fx["sd"][m], fx["hp"][m] = sd, hp
    finally:
        del sys.modules[mod.__name__]
    # приманка: тот же хвост пути gen/best.ckpt, чужой sha, полезная нагрузка pickle — распаковываться не должна
    (folder / "archive" / "gen").mkdir(parents=True)
    torch.save({"state_dict": collections.OrderedDict(w=torch.zeros(1)), "hyper_parameters": {"x": gl.Payload(decoy)}},
               folder / "archive" / "gen" / "best.ckpt")
    (folder / "README.txt").write_text("ICEBERG msg_all checkpoints\n")
    fx["decoy_sha"] = sha(folder / "archive" / "gen" / "best.ckpt")
    with zipfile.ZipFile(off / "msg_all.zip", "w") as z:
        z.writestr("/", "")
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())
    if layout == "nested":
        with zipfile.ZipFile(off / "dropbox_folder.zip", "w") as z:
            z.writestr("/", "")
            z.write(off / "msg_all.zip", "msg_all.zip")
        fx["source"], fx["prefix"] = "file://" + str(off / "dropbox_folder.zip"), "msg_all/"
    else:
        fx["source"], fx["prefix"] = "file://" + str(off / "msg_all.zip"), ""
    # «обёрточный код» датасета ahmed: при импорте или запуске пишет маркер — кернел его не трогает
    for rel in ("wrapper.py", "shim/dgl/__init__.py", "sitecustomize.py"):
        marker = root / f"executed-{rel.replace('/', '_')}"
        (ds / rel).parent.mkdir(parents=True, exist_ok=True)
        (ds / rel).write_text(f"open({str(marker)!r}, 'w').write('x')\n")
        fx["markers"].append(str(marker))
    (ds / "wheels").mkdir()
    with zipfile.ZipFile(ds / "wheels" / "fake-0.0-py3-none-any.whl", "w") as z:
        z.writestr("fake/__init__.py", f"open({str(root / 'executed-wheel')!r}, 'w').write('x')\n")
    fx["markers"].append(str(root / "executed-wheel"))
    other = root / "input" / "other-ds" / "ckpt"         # чужой датасет с файлом того же имени — не цель сравнения
    other.mkdir(parents=True)
    (other / "gen.pt").write_bytes(b"not a checkpoint")
    return fx


def run_fixture(fx: dict, tmp: Path, **kw) -> tuple[dict, dict]:
    """main() кернела (свежее пространство имён) на входах make_fixture → (пространство имён, result)."""
    ns = _ns()
    args = dict(work=str(tmp / "work"), out=str(tmp / "out"), source=fx["source"], official_sha=fx["official_sha"])
    args.update(kw)
    return ns, ns["main"](fx["input"], **args)


def selftest() -> None:
    """Сквозной прогон кода кернела на фальшивых чекпойнтах: PASS (экспорт full_od_meta, байтовое совпадение — справочно;
    файлы ahmed, которые читает только загрузчик с заглушками), FAIL при сдвинутом тензоре, при чужом sha best.ckpt и
    при полезной нагрузке pickle (она не исполняется)."""
    import contextlib
    import io
    import os
    import tempfile

    import torch

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        fx = make_fixture(tmp / "fx")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns, res = run_fixture(fx, tmp / "r1")
        out = tmp / "r1" / "out"
        assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
        assert "ICECKPT-DECOY-PAYLOAD" not in buf.getvalue() and not any(os.path.exists(p) for p in fx["markers"])
        # экспорт — всегда full_od_meta; ahmed отбросил ключ hp gen на '_' (совпадает public_od_meta), у inten таких
        # ключей нет (full_od_meta = public_od_meta, экспорт байт в байт равен файлу ahmed)
        for m, same in (("gen", ["public_od_meta"]), ("inten", ["full_od_meta", "public_od_meta"])):
            r = res["models"][m]
            assert r["variant"]["name"] == "full_od_meta" and r["variant"]["byte_identical_variants"] == same, r
            assert r["export"]["byte_identical"] is (m == "inten") and r["determinism"]["equal"]
            assert r["ahmed"]["loader"] == "weights_only=True"
            obj = torch.load(out / "ckpt" / f"{m}.pt", map_location="cpu", weights_only=True)
            assert list(obj["hyper_parameters"]) == list(FAKE_HP[m]) and obj["state_dict"]._metadata == fx["sd"][
                m]._metadata
            mod, hp = gl.runner_load(out / "ckpt" / f"{m}.pt", tiny_net)
            assert hp == {k: v for k, v in FAKE_HP[m].items() if not k.startswith("_")}
            assert all(ns["_bits_equal"](v, fx["sd"][m][k]) for k, v in mod.state_dict().items())
        assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == sorted(ns["OUT_FILES"])
        assert (out / "LICENSE-ms-pred").read_text() == gl.MS_PRED_LICENSE_FILE.read_text()
        assert res["work_removed"] and not (tmp / "r1" / "work").exists()
        print("PASS, экспорт full_od_meta (inten байт в байт = ahmed), приманка и обёрточный код не тронуты: ok")

        fx = make_fixture(tmp / "fx2", ahmed_restricted=True, ahmed_source=True, layout="flat")
        ns, res = run_fixture(fx, tmp / "r2")
        assert res["verdict"] == "PASS", json.dumps(res["checks"], default=str)[:3000]
        for m in ("gen", "inten"):
            r = res["models"][m]
            assert r["ahmed"]["loader"] == "allow-list" and r["ahmed"]["stubbed"] == ["fake_pl_parsing.AttributeDict"]
            assert r["variant"]["name"] == "full_od_meta" and not r["export"]["byte_identical"]
            assert res["checks"][f"{m}.hp_vs_ahmed"]["mode"] == "equal" and "source" in r["ahmed"]["extra_top"]
        print("PASS, файлы ahmed только через загрузчик с заглушками, лишний ключ 'source' (full_od_meta): ok")

        fx = make_fixture(tmp / "fx3", mutate="inten")
        ns, res = run_fixture(fx, tmp / "r3")
        c = res["checks"]["inten.state_dict_vs_ahmed"]
        assert res["verdict"] == "FAIL" and not c["ok"] and c["n_mismatched"] == 1, c
        assert res["checks"]["gen.state_dict_vs_ahmed"]["ok"] and res["checks"]["inten.export_vs_official"]["ok"]
        assert not (tmp / "r3" / "out" / "ckpt").exists()
        print("FAIL при сдвинутом тензоре ahmed: ok")

        ns, res = run_fixture(fx, tmp / "r4", official_sha={**fx["official_sha"], "gen": "0" * 64})
        assert res["verdict"] == "FAIL" and not res["checks"]["official_sha"]["ok"] and not ns["STUBBED"]
        assert all("export" not in r and "ahmed" not in r for r in res["models"].values())
        print("FAIL при чужом sha best.ckpt (ни один pickle не распакован): ok")

        marker = "ICECKPT-SELFTEST-PAYLOAD-EXECUTED"
        fx = make_fixture(tmp / "fx5", payload=marker)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns, res = run_fixture(fx, tmp / "r5")
        assert marker not in buf.getvalue() and "builtins.print" in ns["STUBBED"], sorted(ns["STUBBED"])
        assert res["verdict"] == "FAIL" and "gen.hp/evil" in res["error"], res.get("error")
        fx = make_fixture(tmp / "fx6", ahmed_payload=marker)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns, res = run_fixture(fx, tmp / "r6")
        h = res["checks"]["gen.hp_vs_ahmed"]
        assert marker not in buf.getvalue() and res["verdict"] == "FAIL" and h["mode"] == "ahmed_not_plain", h
        obj = torch.load(fx["ahmed"]["inten"], map_location="cpu", weights_only=True)
        assert list(obj) == ["hyper_parameters", "state_dict"]
        print("FAIL при полезной нагрузке pickle в best.ckpt и в файле ahmed (builtins.print не вызван): ok")
    print("SELFTEST OK")


# ---------------- CLI ----------------

def build(user: str, out: Path | None = None) -> Path:
    d = Path(out) if out else config.artifacts_dir() / "kaggle" / "iceckpt_kernel"
    src = run_source()
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(src)
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [ICEBERG_DS], "competition_sources": [],
            "kernel_sources": [], "model_sources": [], "docker_image": GOOD_IMAGE}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return d


def main(argv: list[str] | None = None) -> Path | None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернела на Kaggle")
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/iceckpt_kernel)")
    ap.add_argument("--selftest", action="store_true", help="самопроверка кода кернела локально (torch CPU)")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
    if not a.user:
        if not a.selftest:
            ap.error("нужен --user (или --selftest)")
        return None
    d = build(a.user, a.out)
    print(f"готово: {d} (kaggle kernels push -p {d}; выход — ckpt/gen.pt, ckpt/inten.pt, NOTICE.md, LICENSE-ms-pred, "
          "iceberg_ckpt_export.json)")
    return d


if __name__ == "__main__":
    main()
