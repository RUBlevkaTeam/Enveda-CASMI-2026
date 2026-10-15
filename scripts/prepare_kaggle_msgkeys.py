"""S0a/S0b комбинатора изомеров (docs/isomer-combiner-plan.md §2.2, §5): ключи метрики структур MassSpecGym (MSG).

  artifacts/kaggle/msgkeys_kernel/  — script-кернел <user>/casmi-msgkeys: CPU, интернет включён, образ Python 3.12
                                      (prepare_kaggle_train.IMAGE); датасеты <user>/casmi-code (casmi.metric и
                                      casmi.chem) и <user>/rdkit-wheel (RDKit 2026.3.3, как в prepare_kaggle_train.RUN).
  artifacts/kaggle/msgkeys_dataset/ — dataset-metadata.json датасета <user>/casmi-msg-keys (файлы — выход кернела).

S0a. Кернел качает TSV MassSpecGym с Hugging Face (huggingface.co/datasets/roman-bushuiev/MassSpecGym, MIT; коммит
закреплён в REV, запасные пути — ветка main, конвертация в parquet, MGF из data/auxiliary): v1 (MassSpecGym.tsv, на нём
обучены ICEBERG/GLACIER msg_all) и по умолчанию v1.5 (MassSpecGym1.5.tsv, те же спектры, SMILES пересчитаны RDKit).
Целостность: sha256 скачанного сверяется с LFS-хэшем файла при REV (на URL с REV расхождение — вариант отбрасывается),
у вариантов без совпавшего хэша строк должно быть ≥ MIN_ROWS; число строк ≠ EXPECTED_ROWS — в лог и result.json.
Основной источник — всегда v1: не скачался v1 — FAIL (n_spectra, фолды и спектры S0b считаются только по v1).
Уникальные SMILES → ключ метрики casmi.metric.metric_ik14 (RemoveStereochemistry → TautomerEnumerator().Canonicalize →
InChIKey[:14], RDKit 2026.3.3) в 4 spawn-процесса (ProcessPoolExecutor над casmi.chem._chunk_keys: упавший воркер —
BrokenProcessPool и пересчёт в один процесс, а не вечное ожидание). Модули ключа (_official_metric.py, metric.py,
chem.py) встраиваются в run.py на момент сборки поверх пакета из casmi-code (ключи не зависят от того, обновлён ли
датасет кода; sha256 обеих версий — в result.json), до скачивания ключи KEY_CASES сверяются с посчитанными локально.
Выход в /kaggle/working (и копия в art/external/ — для kaggle_art.assemble, если выход подключён как kernel_sources):
  msg_keys.parquet    — key, n_spectra (спектров v1), n_spectra_v15, n_train/n_val/n_test (фолды MSG v1), n_smiles,
                        smiles (представитель), ik14_msg (InChIKey14 из MSG — диагностика), instruments, adducts;
                        ключи — объединение v1 ∪ v1.5;
  msg_spectra.parquet — спектры v1: identifier, key, precursor_mz, adduct, instrument_type, collision_energy, fold,
                        n_peaks, mz1..mz5 (топ-5 по интенсивности, без иона прекурсора: m/z ≤ прекурсор − 0.5),
                        it1..it5 (их интенсивность / максимум этих пиков);
  result.json         — источники (url, байты, sha256, сверка), статистика, итог (MSGKEYS VERDICT OK|PARTIAL|FAIL);
                        пишется и по ходу работы (verdict RUNNING + stage — видно, где кернел умер).
S0b (--spec, по желанию; подключает данные соревнования): какие строки train — тот же спектр, что в MSG (IN-SPEC,
вес 0), а не просто та же структура (IN-STRUCT, вес 0.25). Кандидат (префильтр): тот же ключ метрики, |Δ прекурсора| ≤
max(0.01 Да, 20 ppm) и не меньше min(3, пиков сторон) из топ-5 пиков спектра MSG нашлись среди топ-10 пиков строки
(допуск 0.01 Да; ион прекурсора и выше не учитываются). Тождество in_spec: найдены все топ-5 пиков MSG (full),
косинус интенсивностей ≥ 0.95 (int_cos: пики MSG против своих пиков строки плюс непокрытые пики топ-5 строки), прибор
строки не timsTOF / ion trap / QqQ (в MSG только Orbitrap и QTOF; неизвестный прибор не вето), ingest_lib не enveda-*.
Выход msg_spec_rows.parquet — только кандидаты: row_id (номер строки train.parquet), key, ingest_lib, in_spec и всё
для другого порога без перезапуска (full, int_cos, int_maxdiff, best_overlap, need, nq, nr, n_match, n_full, msg_id,
d_prec, прибор и его семейство, CE и аддукты обеих сторон). Строки вне файла — не IN-SPEC. В статистике — «почти
совпавшие» по прекурсору (тождество есть, 0.01 < |Δ| ≤ 0.05).
Оценка: S0a ~10–20 мин (скачивание ~520 МБ, ~60 тыс. канонизаций), S0b ещё ~30–60 мин (2.5 млн строк по row group),
память < 8 ГБ. Кернел падает (код 1), если ключи KEY_CASES не сошлись или не разобран v1.

  python scripts/prepare_kaggle_msgkeys.py --selftest                  # run.py отдельным процессом на фальшивых входах
  python scripts/prepare_kaggle_msgkeys.py --user kratosyan [--spec] [--no-v15]   # → artifacts/kaggle/msgkeys_kernel
  kaggle kernels push -p artifacts/kaggle/msgkeys_kernel
  kaggle kernels output kratosyan/casmi-msgkeys -p artifacts/kaggle/msgkeys_output
  cp artifacts/kaggle/msgkeys_output/{msg_*.parquet,result.json} artifacts/kaggle/msgkeys_dataset/   # без лога и art/
  kaggle datasets create -p artifacts/kaggle/msgkeys_dataset           # <user>/casmi-msg-keys (по согласию)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from prepare_kaggle_train import IMAGE  # CPU-образ Python 3.12: колесо RDKit 2026.3.3 из rdkit-wheel — cp312

from casmi import config

SLUG = "casmi-msgkeys"
DATASET_SLUG = "casmi-msg-keys"
CODE_SLUG = "casmi-code"
WHEEL_SLUG = "rdkit-wheel"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RDKIT_VERSION = "2026.03.3"          # rdkit.__version__ версии решения (ключи KEY_CASES считаются только ею)
# модули ключа метрики, встраиваемые в run.py (chem.metric_keys — пул процессов над metric.metric_ik14)
METRIC_FILES = ("_official_metric.py", "metric.py", "chem.py")
V1_FIRST = "CC(=O)N[C@@H](CC1=CC=CC=C1)C2=CC(=CC(=O)O2)OC"     # SMILES первой строки MassSpecGym.tsv (v1) при REV
A_STEREO = "COc1cc([C@H](Cc2ccccc2)NC(C)=O)oc(=O)c1"            # она же в MassSpecGym1.5.tsv
A_FLAT = "COc1cc(C(Cc2ccccc2)NC(C)=O)oc(=O)c1"                   # без стереоцентра
# сверка среды кернела: ключи этих SMILES считаются локально при сборке и проверяются в кернеле до скачивания
KEY_SMILES = ["CCO", "O=c1cccc[nH]1", "Oc1ccccn1", "CC(=O)N", "CC(O)=N", "C[C@H](N)C(=O)O", "CC(N)C(=O)O",
              "C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1",   # стереоцентр у енона (метрика 2026-10)
              V1_FIRST, A_STEREO, "C[N+](C)(C)CC(=O)[O-]", "not_a_smiles"]

# Код кернела: плейсхолдеры __CONFIG__, __METRIC_SRC__, __KEY_CASES__ заменяются литералами (kernel_source).
# Из скачанного ничего не исполняется: TSV/parquet/MGF только разбираются.
RUN = r'''"""S0a/S0b комбинатора изомеров: ключи метрики структур MassSpecGym (scripts/prepare_kaggle_msgkeys.py).

Источник: huggingface.co/datasets/roman-bushuiev/MassSpecGym (MIT). Ключ — casmi.metric.metric_ik14 (RDKit 2026.3.3).
Выход: msg_keys.parquet, msg_spectra.parquet[, msg_spec_rows.parquet], result.json (+ копия в art/external/).
"""
import concurrent.futures, glob, hashlib, importlib, json, multiprocessing, os, shutil, subprocess, sys, time
import urllib.parse, urllib.request
from collections import Counter
from importlib import metadata

import numpy as np
import pandas as pd

CFG = __CONFIG__
METRIC_SRC = __METRIC_SRC__        # {файл пакета casmi: текст} на момент сборки
KEY_CASES = __KEY_CASES__          # {SMILES: ключ}, посчитанные локально RDKit 2026.3.3 при сборке
INPUT = os.environ.get("MSGKEYS_INPUT", "/kaggle/input")
WORK = os.environ.get("MSGKEYS_WORK", "/tmp/msgkeys")
OUT = os.environ.get("MSGKEYS_OUT", "/kaggle/working")

HF = "https://huggingface.co"
REPO = "roman-bushuiev/MassSpecGym"
REV = "d2e86d0c3bd905a6d578c0dd6053ed2bd41f9c2a"     # коммит репозитория HF на 2026-10-16 (lastModified 2026-08-07)
# источник → варианты (формат, url) по порядку; первый разобранный выигрывает
SOURCES = {
    "v1": [("tsv", f"{HF}/datasets/{REPO}/resolve/{REV}/data/MassSpecGym.tsv"),
           ("tsv", f"{HF}/datasets/{REPO}/resolve/main/data/MassSpecGym.tsv"),
           ("mgf", f"{HF}/datasets/{REPO}/resolve/{REV}/data/auxiliary/MassSpecGym.mgf")],
    "v15": [("tsv", f"{HF}/datasets/{REPO}/resolve/{REV}/data/MassSpecGym1.5.tsv"),
            ("tsv", f"{HF}/datasets/{REPO}/resolve/main/data/MassSpecGym1.5.tsv"),
            ("parquet", f"{HF}/api/datasets/{REPO}/parquet/main/val/0.parquet"),   # конфиг main = MassSpecGym1.5.tsv
            ("mgf", f"{HF}/datasets/{REPO}/resolve/{REV}/data/auxiliary/MassSpecGym1.5.mgf")],
}
PRIMARY = "v1"                     # основной источник: n_spectra, фолды, спектры S0b (на нём обучены ICEBERG/GLACIER)
# LFS sha256 файлов при REV (api/datasets/<repo>/tree/<REV>/data): на URL с REV расхождение — вариант отбрасывается,
# на ветке main — только пометка sha_matches_rev
EXPECTED_SHA256 = {"MassSpecGym.tsv": "0c9cc50450def3f0d4fe2dc09dea1105fc15e635db8c6656bc3e3be37a3bcd95",
                   "MassSpecGym1.5.tsv": "50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a",
                   "MassSpecGym.mgf": "3c3aabf929df79ad54bb5bd4ed542d139e6aad9d78ebf6198ed47d94fa72af2e",
                   "MassSpecGym1.5.mgf": "4ddd2c12bb7e43cc08695ee6ff5051be250279d98a62bbdb0693b5345f568b7b"}
EXPECTED_BYTES = {"MassSpecGym.tsv": 262334768, "MassSpecGym1.5.tsv": 261197365,
                  "MassSpecGym.mgf": 309138720, "MassSpecGym1.5.mgf": 308001317}
EXPECTED_ROWS = 231104             # спектров MSG (datasets-server /size); другое число — запись в лог и result.json
MIN_ROWS = 230000                  # вариант без совпавшего sha256: меньше строк — битый или недокачанный
KEEP = ["identifier", "smiles", "inchikey", "precursor_mz", "adduct", "instrument_type", "collision_energy", "fold",
        "mzs", "intensities"]
FOLDS = ("train", "val", "test")
TRIES = 3
RDKIT = "2026.3.3"
KEY_CHUNK = 2000                   # SMILES на задачу пула ключей
TOP = 5                            # S0b: топ пиков спектра MSG по интенсивности
QTOP = 10                          # S0b: топ пиков строки train, где ищутся топ-5 MSG (перестановки 5/6 места)
PREC_TOL = 0.01                    # S0b: допуск прекурсора, Да …
PREC_PPM = 20.0                    # … или ppm, что больше (ключ уже закрепил структуру, прекурсор лишь сверяет аддукт)
PREC_WIDE = 0.05                   # S0b: окно поиска; 0.01 < |Δ| ≤ 0.05 при тождестве — «почти совпал» (диагностика)
PEAK_TOL = 0.01                    # S0b: допуск пика, Да
PREC_GAP = 0.5                     # S0b: пики с m/z > прекурсор − 0.5 Да (ион прекурсора и выше) не входят в топы
                                   # обеих сторон: в MSG его могли срезать, а в копии train — нет (сбиты бы доли)
MIN_OVERLAP = 3                    # S0b, префильтр: пиков топ-5 MSG, найденных в топ-10 строки (≤ пиков сторон)
INT_COS_MIN = 0.95                 # S0b, тождество: косинус интенсивностей топ-пиков
NOT_MSG_FAMILIES = ("timstof", "iontrap", "qqq")   # приборов нет в MSG (там Orbitrap и QTOF)
NOT_MSG_LIBS = ("enveda",)         # префиксы ingest_lib собственных спектров Enveda (timsTOF, в MSG их нет)
MAX_PAIRS = 1 << 19                # S0b: пар (строка, спектр MSG) за один шаг сравнения (~0.3 ГБ промежуточных)
BATCH_ROWS = 131072                # S0b: строк train за чтение (row group)
TRAIN = dict(pmz="precursor_mz", mz="ms2_mzs", it="ms2_normalized_intensities", smiles="normalized_smiles",
             lib="ingest_lib", instr="instrument_type", adduct="adduct", ce="collision_energy_orig",
             ce_ev="collision_energy_ev")
TRAIN_OPTIONAL = ("instr", "adduct", "ce", "ce_ev")   # нет в схеме — пусто (прибор неизвестен — не вето)
# MSGKEYS_OVERRIDES (JSON) подменяет эти константы — только для локальной проверки отрендеренного run.py
OVERRIDABLE = ("SOURCES", "MIN_ROWS", "TRIES", "BATCH_ROWS", "KEY_CHUNK", "EXPECTED_SHA256", "EXPECTED_ROWS")
T0 = time.time()


def _apply_overrides():
    raw = os.environ.get("MSGKEYS_OVERRIDES")
    if not raw:
        return {}
    ov = json.loads(raw)
    bad = sorted(set(ov) - set(OVERRIDABLE))
    if bad:
        raise ValueError(f"MSGKEYS_OVERRIDES: эти константы не подменяются: {bad}")
    for k, v in ov.items():
        globals()[k] = {n: [tuple(x) for x in lst] for n, lst in v.items()} if k == "SOURCES" else v
    return ov


OVERRIDES = _apply_overrides()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ---------- среда: RDKit и пакет casmi ----------

def ensure_rdkit(input_root):
    """RDKit 2026.3.3 (ключи решения посчитаны этой версией): колесо из rdkit-wheel, если в образе другой или нет."""
    try:
        have = metadata.version("rdkit")
    except metadata.PackageNotFoundError:
        have = None
    if have != RDKIT:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whl = [w for w in glob.glob(os.path.join(input_root, "**", f"rdkit-{RDKIT}-*.whl"), recursive=True) if tag in w]
        if not whl:
            raise RuntimeError(f"нет колеса RDKit {RDKIT} под {tag} (в образе {have})")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
        importlib.invalidate_caches()
    return {"before": have, "after": metadata.version("rdkit")}


def setup_code(input_root, work, slug):
    """Пакет casmi: ссылки на файлы из casmi-code + встроенные модули ключа метрики → (папка для sys.path, сводка).

    Пакета нет — работают одни встроенные модули (им нужен только casmi._official_metric)."""
    hits = sorted(glob.glob(os.path.join(input_root, "**", "_official_metric.py"), recursive=True), key=len)
    pkgs = [os.path.dirname(h) for h in hits if os.path.exists(os.path.join(os.path.dirname(h), "metric.py"))]
    own = [p for p in pkgs if slug and slug in p]
    pkg = (own or pkgs or [None])[0]
    code = os.path.join(work, "code")
    shutil.rmtree(code, ignore_errors=True)
    dst = os.path.join(code, "casmi")
    os.makedirs(dst)
    if pkg:
        for f in sorted(os.listdir(pkg)):
            if f != "__pycache__":
                os.symlink(os.path.join(pkg, f), os.path.join(dst, f))
    files = {}
    for name, text in METRIC_SRC.items():
        p = os.path.join(dst, name)
        old = sha256_file(p) if os.path.exists(p) else None
        if os.path.lexists(p):
            os.unlink(p)
        with open(p, "w") as f:
            f.write(text)
        files[name] = {"dataset_sha256": old, "embedded_sha256": sha256_text(text), "same": old == sha256_text(text)}
    init = os.path.join(dst, "__init__.py")
    if not os.path.exists(init):
        with open(init, "w") as f:
            f.write('"""casmi: встроенные модули ключа метрики (scripts/prepare_kaggle_msgkeys.py)."""\n')
    if code not in sys.path:
        sys.path.insert(0, code)
    return code, {"package": pkg, "files": files}


def check_keys(metric):
    """Ключи KEY_CASES в этой среде = посчитанным при сборке; версия RDKit = версии решения."""
    import rdkit
    got = {s: metric.metric_ik14(s) for s in KEY_CASES}
    bad = {s: {"expected": k, "got": got[s]} for s, k in KEY_CASES.items() if got[s] != k}
    want = "2026.03.3"
    ok = not bad and rdkit.__version__ == want and len(KEY_CASES) > 0
    return {"ok": ok, "rdkit": rdkit.__version__, "rdkit_expected": want, "n": len(KEY_CASES), "bad": bad}


# ---------- скачивание и разбор ----------

def download(url, dest_dir, tries=None, timeout=300):
    """Качает url в dest_dir → путь. HTML вместо файла и недокачка — ошибка; повторы с паузой."""
    tries = tries or TRIES
    os.makedirs(dest_dir, exist_ok=True)
    name = os.path.basename(urllib.parse.urlsplit(url).path) or "download.bin"
    path = os.path.join(dest_dir, name)
    errors = []
    for attempt in range(tries):
        part = path + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (casmi msgkeys)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                total, n, mark = r.headers.get("Content-Length"), 0, 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
                    if n - mark >= 100 << 20:
                        mark = n
                        log(f"  {n / 1e6:.0f} / {int(total) / 1e6 if total else float('nan'):.0f} МБ")
            with open(part, "rb") as f:
                head = f.read(256).lstrip().lower()
            if head.startswith(b"<"):
                raise ValueError(f"вместо файла пришла HTML-страница ({n} байт)")
            if total and n != int(total):
                raise ValueError(f"скачано {n} байт из {total}")
            os.replace(part, path)
            return path
        except Exception as e:
            errors.append(f"[{attempt + 1}] {e!r}")
            log("  ошибка:", url, errors[-1])
            if os.path.exists(part):
                os.remove(part)
            if attempt + 1 < tries:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("не скачалось: " + " | ".join(errors))


def _norm(df):
    """Колонки KEEP (нет — None), текстовые — str или None, SMILES без пробелов по краям, precursor_mz — число."""
    out = pd.DataFrame({c: (df[c] if c in df.columns else None) for c in KEEP})
    for c in KEEP:
        if c != "precursor_mz":
            v = out[c].astype(object)
            out[c] = [str(x) if x is not None else None for x in v.where(v.notna(), None)]
    out["smiles"] = [s.strip() if isinstance(s, str) and s.strip() else None for s in out["smiles"]]
    out["precursor_mz"] = pd.to_numeric(out["precursor_mz"], errors="coerce").astype(float)
    return out.reset_index(drop=True)


def read_tsv(path):
    df = pd.read_csv(path, sep="\t", usecols=lambda c: c in KEEP, dtype=str, keep_default_na=False, na_values=[""])
    if "smiles" not in df.columns:
        raise ValueError(f"в TSV нет колонки smiles: {list(df.columns)[:20]}")
    return _norm(df)


def read_parquet(path):
    import pyarrow.parquet as pq
    names = pq.read_schema(path).names
    if "smiles" not in names:
        raise ValueError(f"в parquet нет колонки smiles: {names[:20]}")
    return _norm(pd.read_parquet(path, columns=[c for c in KEEP if c in names]))


MGF_KEYS = {"IDENTIFIER": "identifier", "SPECTRUM_ID": "identifier", "TITLE": "identifier", "SMILES": "smiles",
            "INCHIKEY": "inchikey", "PRECURSOR_MZ": "precursor_mz", "PEPMASS": "precursor_mz", "ADDUCT": "adduct",
            "INSTRUMENT_TYPE": "instrument_type", "COLLISION_ENERGY": "collision_energy", "FOLD": "fold"}


def read_mgf(path):
    """MGF (BEGIN IONS … END IONS): поля KEY=VALUE без учёта регистра, пики «m/z интенсивность»."""
    rows, cur, mz, it = [], None, [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            u = s.upper()
            if u == "BEGIN IONS":
                cur, mz, it = {}, [], []
            elif u == "END IONS":
                if cur is not None:
                    cur["mzs"] = ",".join(mz)
                    cur["intensities"] = ",".join(it)
                    rows.append(cur)
                cur = None
            elif cur is not None:
                if "=" in s and not s[0].isdigit():
                    k, v = s.split("=", 1)
                    col = MGF_KEYS.get(k.strip().upper())
                    if col and (col not in cur or k.strip().upper() in ("IDENTIFIER", "PRECURSOR_MZ")):
                        cur[col] = v.strip().split()[0] if col == "precursor_mz" and v.strip() else v.strip()
                else:
                    p = s.replace("\t", " ").split()
                    if len(p) >= 2:
                        mz.append(p[0])
                        it.append(p[1])
    if not rows:
        raise ValueError("в MGF нет спектров")
    return _norm(pd.DataFrame(rows))


READERS = {"tsv": read_tsv, "parquet": read_parquet, "mgf": read_mgf}


def verify_sha(att, url):
    """sha256 скачанного против LFS-хэша при REV → совпал ли. На URL с REV расхождение — ошибка (вариант отбрасывается),
    на других (ветка main) — пометка sha_matches_rev; для файлов без хэша (parquet-конвертация) — None."""
    exp = EXPECTED_SHA256.get(att["file"])
    att["expected_sha256"] = exp
    if exp is None:
        return None
    same = att["sha256"] == exp
    if f"/{REV}/" in url and not same:
        raise ValueError(f"sha256 {att['file']} при REV не совпал: {att['sha256']} ≠ {exp}")
    att["sha_matches_rev"] = same
    return same


def fetch_source(name, variants, work):
    """Первый скачанный, сверенный и разобранный вариант источника → (кадр | None, запись для result.json)."""
    rec = {"ok": False, "attempts": []}
    for fmt, url in variants:
        d = os.path.join(work, "dl", name)
        shutil.rmtree(d, ignore_errors=True)
        att = {"format": fmt, "url": url}
        rec["attempts"].append(att)
        try:
            log(f"== {name}: {fmt} {url}")
            p = download(url, d)
            att.update(bytes=os.path.getsize(p), sha256=sha256_file(p), file=os.path.basename(p))
            att["expected_bytes"] = EXPECTED_BYTES.get(att["file"])
            log(f"   {att['file']}: {att['bytes']} байт (ожидалось {att['expected_bytes']}), sha256 {att['sha256']}")
            att["sha_verified"] = verify_sha(att, url) is True
            df = READERS[fmt](p)
            att.update(rows=len(df), rows_expected=EXPECTED_ROWS, rows_match=len(df) == EXPECTED_ROWS)
            if not att["sha_verified"] and len(df) < MIN_ROWS:
                raise ValueError(f"строк {len(df)} < {MIN_ROWS} (sha256 не сверен)")
            if not att["rows_match"]:
                log(f"   ВНИМАНИЕ: строк {len(df)}, ожидалось {EXPECTED_ROWS}")
            rec.update(ok=True, format=fmt, url=url, rows=len(df), bytes=att["bytes"], sha256=att["sha256"],
                       sha_verified=att["sha_verified"], rows_match=att["rows_match"])
            log(f"   разобрано строк: {len(df)}, sha256 сверен: {att['sha_verified']}")
            return df, rec
        except Exception as e:
            att["error"] = repr(e)
            log(f"   не вышло: {e!r}")
        finally:
            shutil.rmtree(d, ignore_errors=True)
    return None, rec


# ---------- спектры ----------

def parse_peak_strings(mzs, its):
    """Строки «m1,m2,…» / «i1,i2,…» → (offsets, mz, it); битая пара строк — пустой спектр."""
    lens, xs, ys = [], [], []
    for a, b in zip(mzs, its):
        try:
            x = np.array(a.split(","), float) if isinstance(a, str) and a.strip() else np.zeros(0)
            y = np.array(b.split(","), float) if isinstance(b, str) and b.strip() else np.zeros(0)
        except ValueError:
            x = y = np.zeros(0)
        if len(x) != len(y):
            x = y = np.zeros(0)
        lens.append(len(x))
        xs.append(x)
        ys.append(y)
    offs = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)]).astype(np.int64)
    cat = lambda v: np.concatenate(v).astype(float) if v else np.zeros(0)
    return offs, cat(xs), cat(ys)


def top_peaks(offsets, mz, it, k=TOP, max_mz=None):
    """Топ-k пиков каждого спектра по убыванию интенсивности (равные — по m/z) → (m/z (n, k), интенсивность / максимум
    оставшихся пиков (n, k)); пустые места NaN; пики с NaN и с m/z > max_mz спектра (если он конечен) не участвуют."""
    offsets = np.asarray(offsets, np.int64)
    n = len(offsets) - 1
    out, rel = np.full((n, k), np.nan), np.full((n, k), np.nan)
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    assert len(mz) == len(it) == offsets[-1], (len(mz), len(it), offsets[-1])
    if n <= 0 or len(mz) == 0:
        return out, rel
    rid = np.repeat(np.arange(n), np.diff(offsets))
    good = np.isfinite(mz) & np.isfinite(it)
    if max_mz is not None:
        good &= ~(mz > np.asarray(max_mz, float)[rid])     # NaN-порог — сравнение ложно, пик остаётся
    rid, mz, it = rid[good], mz[good], it[good]
    order = np.lexsort((mz, -it, rid))
    rid, mz, it = rid[order], mz[order], it[order]
    first = np.searchsorted(rid, rid, "left")
    rank = np.arange(len(rid)) - first
    keep = rank < k
    top = it[first][keep]                              # максимум спектра — первый после сортировки
    out[rid[keep], rank[keep]] = mz[keep]
    rel[rid[keep], rank[keep]] = np.where(top > 0, it[keep] / np.where(top > 0, top, 1.0), 0.0)
    return out, rel


PAIR_FIELDS = ("qi", "ri", "overlap", "need", "nq", "nr", "full", "int_cos", "int_maxdiff", "d_prec")
PAIR_DTYPES = dict(qi=np.int64, ri=np.int64, overlap=np.int16, need=np.int16, nq=np.int16, nr=np.int16, full=bool,
                   int_cos=float, int_maxdiff=float, d_prec=float)


def match_pairs(q_prec, q_top, q_it, r_prec, r_top, r_it, prec_tol=PREC_TOL, peak_tol=PEAK_TOL,
                min_overlap=MIN_OVERLAP, max_pairs=None):
    """Пары (запрос i, референс j) с |Δ прекурсора| ≤ prec_tol и перекрытием топ-пиков ≥ need + меры тождества.

    Запрос — топ пиков строки (m/z q_top и интенсивность / максимум q_it, по убыванию), референс — топ пиков MSG.
    overlap — пиков референса, у которых в топе запроса есть пик в пределах peak_tol; nq, nr — пиков в топах;
    need = min(min_overlap, nq, nr) ≥ 1 (префильтр: overlap ≥ need); full — найдены все: overlap ≥ min(nq, nr).
    int_cos — косинус векторов интенсивности: пик референса против сильнейшего пика запроса в допуске (нет — 0) плюс
    непокрытые пики топ-TOP запроса (против 0); int_maxdiff — наибольшая разность интенсивностей в том же наборе.
    → {поле PAIR_FIELDS: массив}, d_prec = prec_q − prec_r."""
    max_pairs = max_pairs or MAX_PAIRS
    q_prec, r_prec = np.asarray(q_prec, float), np.asarray(r_prec, float)
    q_top, r_top = np.asarray(q_top, float), np.asarray(r_top, float)
    q_it, r_it = np.asarray(q_it, float), np.asarray(r_it, float)
    order = np.argsort(r_prec, kind="stable")
    order = order[np.isfinite(r_prec[order])]
    rp = r_prec[order]
    ok = np.isfinite(q_prec)
    eps = 1e-9
    lo = np.searchsorted(rp, np.where(ok, q_prec - prec_tol - eps, np.inf), "left")
    hi = np.searchsorted(rp, np.where(ok, q_prec + prec_tol + eps, -np.inf), "right")
    cnt = np.maximum(hi - lo, 0)
    nq_all, nr_all = np.isfinite(q_top).sum(1), np.isfinite(r_top).sum(1)
    k_own = min(TOP, q_top.shape[1])
    cum = np.cumsum(cnt)
    res = {f: [] for f in PAIR_FIELDS}
    start = 0
    while start < len(cnt):
        base = cum[start - 1] if start else 0
        end = min(max(int(np.searchsorted(cum, base + max_pairs, "right")), start + 1), len(cnt))
        c = cnt[start:end]
        tot = int(c.sum())
        if tot:
            qi = np.repeat(np.arange(start, end), c)
            within_i = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
            ri = order[np.repeat(lo[start:end], c) + within_i]
            near = np.abs(q_top[qi][:, :, None] - r_top[ri][:, None, :]) <= peak_tol + eps    # (P, Q, R); NaN — нет
            ov = near.any(axis=1).sum(1)
            nq, nr = nq_all[qi], nr_all[ri]
            need = np.minimum(min_overlap, np.minimum(nq, nr))
            keep = (need >= 1) & (ov >= need)
            if keep.any():
                qi, ri, ov, nq, nr, need, near = (v[keep] for v in (qi, ri, ov, nq, nr, need, near))
                qit, a = np.nan_to_num(q_it[qi]), np.nan_to_num(r_it[ri])
                b = np.where(near, qit[:, :, None], 0.0).max(axis=1)                         # (P, R)
                own = np.isfinite(q_top[qi][:, :k_own]) & ~near[:, :k_own, :].any(axis=2)      # непокрытые топ-TOP
                e = np.where(own, qit[:, :k_own], 0.0)
                den = np.sqrt((a * a).sum(1)) * np.sqrt((b * b).sum(1) + (e * e).sum(1))
                cos = np.clip(np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1.0), 0.0), 0.0, 1.0)
                diff = np.where(np.isfinite(r_top[ri]), np.abs(a - b), 0.0).max(1)
                if k_own:
                    diff = np.maximum(diff, e.max(1))
                vals = dict(qi=qi, ri=ri, overlap=ov, need=need, nq=nq, nr=nr, full=ov >= np.minimum(nq, nr),
                            int_cos=cos, int_maxdiff=diff, d_prec=q_prec[qi] - r_prec[ri])
                for f in PAIR_FIELDS:
                    res[f].append(vals[f])
        start = end
    return {f: (np.concatenate(res[f]) if res[f] else np.zeros(0)).astype(PAIR_DTYPES[f]) for f in PAIR_FIELDS}


def instr_family(s):
    """Семейство прибора по строке instrument_type (правила casmi.e1.build.instr_family / fpnet.instrument_code)."""
    if not isinstance(s, str) or not s.strip():
        return "unknown"
    t = s.lower()
    if "tims" in t:
        return "timstof"
    if any(x in t for x in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr", "lumos")):
        return "orbitrap"
    if "tof" in t:
        return "qtof"
    if "qq" in t or "quattro" in t or "triple" in t:
        return "qqq"
    if any(x in t for x in ("trap", "qit", "ltq", "lit")) or t.split("-")[-1].strip().startswith("it"):
        return "iontrap"
    return "unknown"


def _ce_ev(v):
    """collision_energy_ev (список энергий или число) → средняя, NaN — нет."""
    if isinstance(v, (list, tuple, np.ndarray)):
        x = np.array([y for y in v if y is not None], float)
        x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ---------- S0a: ключи ----------

def metric_keys(chem, smiles, jobs, info=None):
    """Ключи метрики: spawn-пул ProcessPoolExecutor над chem._chunk_keys (упавший воркер — BrokenProcessPool, а не
    вечное ожидание, как у Pool.imap в chem.metric_keys); пул упал — заново в один процесс."""
    smiles = list(smiles)
    info = {} if info is None else info
    if not smiles:
        return []
    if jobs > 1:
        parts = [smiles[i:i + KEY_CHUNK] for i in range(0, len(smiles), KEY_CHUNK)]
        try:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(min(jobs, len(parts)), mp_context=ctx) as ex:
                keys = [k for part in ex.map(chem._chunk_keys, parts) for k in part]
            info["pool"] = f"process x{min(jobs, len(parts))}"
            return keys
        except Exception as e:
            info["pool"] = f"fallback: {e!r}"
            log(f"   пул из {jobs} процессов упал ({e!r}) — считаю в один")
    else:
        info["pool"] = "single"
    return chem.metric_keys(smiles, n_jobs=1)


def _joined(s):
    return "|".join(sorted({str(x) for x in s if isinstance(x, str) and x}))


def build_keys(tables, chem, jobs, primary=None):
    """tables: {источник: кадр _norm}; primary (PRIMARY) — источник n_spectra, фолдов и спектров
    → (msg_keys, msg_spectra основного, статистика)."""
    primary = primary or PRIMARY
    if primary not in tables:
        raise ValueError(f"нет основного источника {primary}: {list(tables)}")
    t0 = time.time()
    uniq = list(dict.fromkeys(s for df in tables.values() for s in df["smiles"] if isinstance(s, str)))
    log(f"ключи метрики: {len(uniq)} уникальных SMILES, процессов {jobs}")
    info = {}
    kmap = dict(zip(uniq, metric_keys(chem, uniq, jobs, info)))
    stats = {"n_smiles_unique": len(uniq), "n_smiles_bad": sum(k is None for k in kmap.values()),
             "key_seconds": round(time.time() - t0, 1), "key_pool": info.get("pool"), "sources": {}}
    parts = []
    for name in [primary] + [n for n in tables if n != primary]:      # основной первым: представитель — его SMILES
        df = tables[name]
        df["key"] = [kmap.get(s) if isinstance(s, str) else None for s in df["smiles"]]
        good = df[df["key"].notna()]
        ik = good["inchikey"].astype(object)
        differs = int(sum(isinstance(a, str) and a[:14] != b for a, b in zip(ik, good["key"])))
        stats["sources"][name] = {"rows": len(df), "rows_bad_smiles": int(df["key"].isna().sum()),
                                  "n_keys": int(good["key"].nunique()), "rows_ik14_differs": differs}
        parts.append(good.assign(_src=name))
    allrows = pd.concat(parts, ignore_index=True)
    keys = sorted(allrows["key"].unique())
    out = pd.DataFrame({"key": keys})
    prim = allrows[allrows["_src"] == primary]

    def count(d):
        return out["key"].map(d.groupby("key").size()).fillna(0).astype(np.int32).to_numpy()

    out["n_spectra"] = count(prim)
    for name in tables:
        if name != primary:
            out[f"n_spectra_{name}"] = count(allrows[allrows["_src"] == name])
    for fold in FOLDS:
        out[f"n_{fold}"] = count(prim[prim["fold"] == fold])
    g = allrows.groupby("key")
    out["n_smiles"] = out["key"].map(g["smiles"].nunique()).astype(np.int32).to_numpy()
    rep = allrows.drop_duplicates("key", keep="first").set_index("key")
    out["smiles"] = out["key"].map(rep["smiles"]).astype(object).to_numpy()
    out["ik14_msg"] = [v[:14] if isinstance(v, str) else None for v in out["key"].map(rep["inchikey"])]
    out["instruments"] = out["key"].map(g["instrument_type"].agg(_joined)).astype(object).to_numpy()
    out["adducts"] = out["key"].map(g["adduct"].agg(_joined)).astype(object).to_numpy()
    stats.update(primary=primary, n_keys=len(out), n_keys_primary=int((out["n_spectra"] > 0).sum()),
                 n_spectra_primary=int(out["n_spectra"].sum()))
    # спектры основного источника: топ-5 пиков и их интенсивности — вход S0b
    p = tables[primary]
    p = p[p["key"].notna()].reset_index(drop=True)
    offs, mz, it = parse_peak_strings(p["mzs"], p["intensities"])
    top, rel = top_peaks(offs, mz, it, TOP, p["precursor_mz"].to_numpy(float) - PREC_GAP)
    spectra = pd.DataFrame({c: p[c].astype(object).to_numpy() for c in ("identifier", "key")})
    spectra["precursor_mz"] = p["precursor_mz"].to_numpy(float)
    for c in ("adduct", "instrument_type", "collision_energy", "fold"):
        spectra[c] = p[c].astype(object).to_numpy()
    spectra["n_peaks"] = np.diff(offs).astype(np.int32)
    for i in range(TOP):
        spectra[f"mz{i + 1}"] = top[:, i]
    for i in range(TOP):
        spectra[f"it{i + 1}"] = rel[:, i]
    stats["n_spectra_empty"] = int((spectra["n_peaks"] == 0).sum())
    return out, spectra, stats


# ---------- S0b: строки train, чей спектр есть в MSG ----------

def _list_parts(col):
    import pyarrow as pa
    import pyarrow.compute as pc
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    lens = pc.fill_null(pc.list_value_length(col), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    vals = col.flatten().to_numpy(zero_copy_only=False).astype(float)
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    assert offs[-1] == len(vals), (offs[-1], len(vals))
    return offs, vals


def prec_tolerance(r_prec):
    """Допуск прекурсора S0b: max(PREC_TOL Да, PREC_PPM ppm от прекурсора MSG)."""
    return np.maximum(PREC_TOL, PREC_PPM * 1e-6 * np.asarray(r_prec, float))


def _quantiles(x):
    x = np.asarray(x, float)
    if not len(x):
        return {}
    return {k: round(float(v), 5) for k, v in zip(("p50", "p90", "p99", "max"), np.quantile(x, [0.5, 0.9, 0.99, 1]))}


def scan_train(train_path, spectra, chem, jobs, batch_rows=None):
    """train.parquet по батчам → строки-кандидаты (тот же ключ, прекурсор, префильтр по топ-пикам) с флагом in_spec
    (тождество спектра) и мерами для другого порога + статистика (см. match_pairs и docstring сборщика)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    sp = spectra[spectra["key"].notna() & np.isfinite(spectra["precursor_mz"].to_numpy(float))].reset_index(drop=True)
    r_prec = sp["precursor_mz"].to_numpy(float)
    r_top = sp[[f"mz{i + 1}" for i in range(TOP)]].to_numpy(float)
    r_it = sp[[f"it{i + 1}" for i in range(TOP)]].to_numpy(float)
    r_col = {c: (sp[c].astype(object).to_numpy() if c in sp.columns else np.full(len(sp), None, object))
             for c in ("key", "identifier", "instrument_type", "adduct", "collision_energy")}
    pf = pq.ParquetFile(train_path)
    have = set(pf.schema_arrow.names)
    extra = [f for f in TRAIN_OPTIONAL if TRAIN[f] in have]
    fields = ["pmz", "mz", "it", "smiles", "lib"] + extra
    acc = {f: [] for f in PAIR_FIELDS}
    meta = {}                                         # row_id → smiles, lib, instr, adduct, ce, ce_ev
    scanned, off = Counter(), 0
    for batch in pf.iter_batches(batch_size=batch_rows or BATCH_ROWS, columns=[TRAIN[f] for f in fields]):
        col = lambda f: batch.column(batch.schema.get_field_index(TRAIN[f]))
        n = batch.num_rows
        pmz = np.asarray(col("pmz").to_numpy(zero_copy_only=False), float)
        offs, mz = _list_parts(col("mz"))
        offs_i, it = _list_parts(col("it"))
        if not np.array_equal(offs, offs_i):           # длины m/z и интенсивностей разошлись — строка без пиков
            bad = np.flatnonzero(np.diff(offs) != np.diff(offs_i))
            log(f"   строк с разной длиной m/z и интенсивностей: {len(bad)} — пропущены")
            keep = np.ones(len(mz), bool)
            keep_i = np.ones(len(it), bool)
            for b in bad:
                keep[offs[b]:offs[b + 1]] = False
                keep_i[offs_i[b]:offs_i[b + 1]] = False
            lens = np.diff(offs)
            lens[bad] = 0
            offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            mz, it = mz[keep], it[keep_i]
        lib = np.asarray(col("lib").to_pylist(), object)
        scanned.update(str(x) for x in lib)
        q_top, q_it = top_peaks(offs, mz, it, QTOP, pmz - PREC_GAP)
        m = match_pairs(pmz, q_top, q_it, r_prec, r_top, r_it, prec_tol=PREC_WIDE)
        if len(m["qi"]):
            uq = np.unique(m["qi"])
            idx = pa.array(uq)
            vals = {f: col(f).take(idx).to_pylist() for f in ["smiles"] + extra}
            for j, i in enumerate(uq):
                meta[off + int(i)] = {"lib": str(lib[i]), **{f: vals[f][j] for f in vals}}
            m["qi"] = m["qi"] + off
            for f in PAIR_FIELDS:
                acc[f].append(m[f])
        off += n
        log(f"   S0b: {off} строк, строк со спектральными парами {len(meta)}")
    uniq = list(dict.fromkeys(v["smiles"] for v in meta.values() if isinstance(v["smiles"], str)))
    info = {}
    kmap = dict(zip(uniq, metric_keys(chem, uniq, jobs, info)))
    P = {f: (np.concatenate(acc[f]) if acc[f] else np.zeros(0)).astype(PAIR_DTYPES[f]) for f in PAIR_FIELDS}
    rk = np.array([kmap.get(meta[int(r)]["smiles"]) for r in P["qi"]], dtype=object)
    same = np.array([a is not None and a == b for a, b in zip(rk, r_col["key"][P["ri"]])], dtype=bool)
    prec_ok = np.abs(P["d_prec"]) <= prec_tolerance(r_prec[P["ri"]]) + 1e-9
    ident = P["full"] & (P["int_cos"] >= INT_COS_MIN)
    cand = same & prec_ok
    pairs = pd.DataFrame({f: P[f][cand] for f in PAIR_FIELDS}).rename(columns={"qi": "row_id"})
    pairs["_ident"] = ident[cand]
    pairs["_ad"] = np.abs(pairs["d_prec"].to_numpy(float))
    pairs = pairs.sort_values(["row_id", "full", "int_cos", "_ad", "ri"], ascending=[True, False, False, True, True])
    g = pairs.groupby("row_id")
    n_match, n_full = g.size(), g["_ident"].sum()
    best = pairs.drop_duplicates("row_id", keep="first").reset_index(drop=True)
    rid, ri = best["row_id"].to_numpy(np.int64), best["ri"].to_numpy(np.int64)
    mrow = [meta[int(r)] for r in rid]
    lib_row = [v["lib"] for v in mrow]
    instr_row = [v.get("instr") for v in mrow]
    fam = [instr_family(x) for x in instr_row]
    instr_ok = np.array([f not in NOT_MSG_FAMILIES for f in fam], bool)
    lib_ok = np.array([not any(x.startswith(p) for p in NOT_MSG_LIBS) for x in lib_row], bool)
    ident_best = best["_ident"].to_numpy(bool)
    in_spec = ident_best & instr_ok & lib_ok
    s = lambda v: None if v is None else str(v)
    out = pd.DataFrame({"row_id": rid, "key": r_col["key"][ri], "ingest_lib": np.array(lib_row, object),
                        "in_spec": in_spec,
                        "full": best["full"].to_numpy(bool),
                        "int_cos": best["int_cos"].to_numpy(np.float32),
                        "int_maxdiff": best["int_maxdiff"].to_numpy(np.float32),
                        "best_overlap": best["overlap"].to_numpy(np.int8),
                        "need": best["need"].to_numpy(np.int8),
                        "nq": best["nq"].to_numpy(np.int8),
                        "nr": best["nr"].to_numpy(np.int8),
                        "n_match": best["row_id"].map(n_match).to_numpy(np.int32),
                        "n_full": best["row_id"].map(n_full).to_numpy(np.int32),
                        "msg_id": r_col["identifier"][ri],
                        "d_prec": best["d_prec"].to_numpy(np.float32),
                        "instr_row": np.array([s(x) for x in instr_row], object),
                        "instr_family": np.array(fam, object),
                        "instr_msg": r_col["instrument_type"][ri],
                        "adduct_row": np.array([s(v.get("adduct")) for v in mrow], object),
                        "adduct_msg": r_col["adduct"][ri],
                        "ce_row": np.array([s(v.get("ce")) for v in mrow], object),
                        "ce_ev_row": np.array([_ce_ev(v.get("ce_ev")) for v in mrow], np.float32),
                        "ce_msg": r_col["collision_energy"][ri]})
    # «почти совпавшие»: тождество спектра при Δ прекурсора за допуском (≤ PREC_WIDE), а в допуске тождества нет
    spec_rows = set(rid[in_spec].tolist())
    near_rows = set(P["qi"][same & ~prec_ok & ident].tolist()) - set(rid[ident_best].tolist())
    near_lib = Counter(meta[r]["lib"] for r in near_rows)
    near_dp = np.abs(P["d_prec"][same & ~prec_ok & ident])
    cand_lib, spec_lib = Counter(lib_row), Counter(meta[r]["lib"] for r in spec_rows)
    stats = {"rows_scanned": off, "pairs_spectral": int(len(P["qi"])), "rows_spectral": len(meta),
             "smiles_keyed": len(uniq), "key_pool": info.get("pool"), "pairs_same_key": int(cand.sum()),
             "rows_candidates": len(out), "rows_in_spec": int(in_spec.sum()),
             "rows_identity_vetoed": {"instr": int((ident_best & ~instr_ok).sum()),
                                      "lib": int((ident_best & ~lib_ok).sum())},
             "rows_near_miss_prec": len(near_rows), "abs_d_prec_near_miss": _quantiles(near_dp),
             "abs_d_prec_in_spec": _quantiles(np.abs(out["d_prec"].to_numpy(float)[in_spec])),
             "in_spec_by_family": dict(Counter(np.array(fam, object)[in_spec].tolist())),
             "by_lib": {k: {"rows": int(v), "candidates": int(cand_lib.get(k, 0)), "in_spec": int(spec_lib.get(k, 0)),
                            "near_miss_prec": int(near_lib.get(k, 0))} for k, v in sorted(scanned.items())},
             "train_optional_columns": extra,
             "params": {"top": TOP, "qtop": QTOP, "prec_tol": PREC_TOL, "prec_ppm": PREC_PPM, "prec_wide": PREC_WIDE,
                        "peak_tol": PEAK_TOL, "prec_gap": PREC_GAP, "min_overlap": MIN_OVERLAP,
                        "int_cos_min": INT_COS_MIN,
                        "not_msg_families": list(NOT_MSG_FAMILIES), "not_msg_libs": list(NOT_MSG_LIBS),
                        "in_spec": "full & int_cos >= int_cos_min & instr_family not in not_msg_families & "
                                   "not ingest_lib.startswith(not_msg_libs)"},
             "seconds": round(time.time() - t0, 1)}
    return out, stats


# ---------- кернел ----------

def _write(df, name, out):
    p = os.path.join(out, name)
    df.to_parquet(p, index=False)
    art = os.path.join(out, "art", "external")
    os.makedirs(art, exist_ok=True)
    shutil.copy(p, os.path.join(art, name))
    log(f"записано {name}: {len(df)} строк, {os.path.getsize(p)} байт")
    return p


def save_result(res, out, t0=None):
    """result.json: итог и промежуточные состояния (кернел убит — видно stage)."""
    if t0 is not None:
        res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)


def main(input_root=INPUT, work=WORK, out=OUT, sources=None, cfg=None):
    cfg = dict(CFG if cfg is None else cfg)
    t0 = time.time()
    res = {"verdict": "RUNNING", "stage": "start", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "python": sys.version.split()[0], "config": cfg, "hf_repo": REPO, "hf_rev": REV, "primary": PRIMARY,
           "overrides": sorted(OVERRIDES), "sources": {}}
    if OVERRIDES:
        log("ВНИМАНИЕ: константы подменены MSGKEYS_OVERRIDES:", sorted(OVERRIDES))
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    try:
        save_result(res, out, t0)
        res["rdkit_install"] = ensure_rdkit(input_root)
        code, res["code"] = setup_code(input_root, work, cfg.get("code_slug"))
        from casmi import chem, metric
        res["code"]["metric_file"] = getattr(metric, "__file__", None)
        res["code"]["chem_file"] = getattr(chem, "__file__", None)
        log("код:", res["code"])
        res["key_check"] = check_keys(metric)
        log("сверка ключей:", res["key_check"])
        if not res["key_check"]["ok"]:
            raise RuntimeError("ключи метрики в кернеле не совпали с посчитанными при сборке")
        variants = SOURCES if sources is None else sources
        names = [PRIMARY] + [n for n in cfg["sources"] if n != PRIMARY]
        tables = {}
        for name in names:
            res["stage"] = f"source {name}"
            df, res["sources"][name] = fetch_source(name, variants[name], work)
            save_result(res, out, t0)
            if df is None and name == PRIMARY:
                raise RuntimeError(f"основной источник {PRIMARY} (MassSpecGym.tsv) не разобран: без него нет "
                                   "n_spectra, фолдов и спектров S0b")
            if df is not None:
                tables[name] = df
        res["stage"] = "keys"
        save_result(res, out, t0)
        keys, spectra, res["keys"] = build_keys(tables, chem, int(cfg["jobs"]), PRIMARY)
        del tables
        log("ключи:", json.dumps(res["keys"], ensure_ascii=False))
        res["files"] = {"msg_keys": _write(keys, "msg_keys.parquet", out),
                        "msg_spectra": _write(spectra, "msg_spectra.parquet", out)}
        partial = [n for n in names if not res["sources"][n]["ok"]]
        if cfg.get("spec"):
            res["stage"] = "spec"
            save_result(res, out, t0)
            try:
                train = sorted(glob.glob(os.path.join(input_root, "**", "train.parquet"), recursive=True), key=len)
                if not train:
                    raise RuntimeError("нет train.parquet (данные соревнования не подключены)")
                log("S0b:", train[0])
                rows, res["spec"] = scan_train(train[0], spectra, chem, int(cfg["jobs"]))
                log("S0b:", json.dumps(res["spec"], ensure_ascii=False))
                res["files"]["msg_spec_rows"] = _write(rows, "msg_spec_rows.parquet", out)
            except Exception as e:
                res["spec_error"] = repr(e)
                log("ОШИБКА S0b:", repr(e))
                partial.append("spec")
        res["partial"] = partial
        res["stage"] = "done"
        res["verdict"] = "PARTIAL" if partial else "OK"
    except Exception as e:
        res["error"] = repr(e)
        res["verdict"] = "FAIL"
        log("ОШИБКА:", repr(e))
    finally:
        if res["verdict"] == "RUNNING":                # BaseException (KeyboardInterrupt и т.п.)
            res["verdict"] = "FAIL"
        save_result(res, out, t0)
    log(f"MSGKEYS VERDICT: {res['verdict']} ({res['seconds']} с) → {os.path.join(out, 'result.json')}")
    return res


if __name__ == "__main__":
    sys.exit(0 if main()["verdict"] in ("OK", "PARTIAL") else 1)
'''


def metric_sources() -> dict[str, str]:
    """Тексты модулей ключа метрики из src/casmi на момент сборки."""
    pkg = config.PROJECT_ROOT / "src" / "casmi"
    return {name: (pkg / name).read_text() for name in METRIC_FILES}


def key_cases(smiles: list[str] | None = None) -> dict[str, str | None]:
    """Ключи метрики контрольных SMILES, посчитанные здесь — эталон для кернела. Только RDKit версии решения:
    сборка в другом окружении записала бы чужие ключи, и кернел упал бы уже на Kaggle."""
    import rdkit

    from casmi import metric
    if rdkit.__version__ != RDKIT_VERSION:
        raise RuntimeError(f"RDKit {rdkit.__version__} ≠ {RDKIT_VERSION}: собирать кернел из .venv проекта")
    return {s: metric.metric_ik14(s) for s in (KEY_SMILES if smiles is None else smiles)}


def kernel_config(spec: bool = False, v15: bool = True, jobs: int = 4, code_slug: str = CODE_SLUG) -> dict:
    return {"spec": bool(spec), "sources": ["v1", "v15"] if v15 else ["v1"], "jobs": int(jobs), "code_slug": code_slug,
            "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def kernel_source(cfg: dict, cases: dict | None = None, sources: dict | None = None) -> str:
    """run.py кернела: RUN с литералами конфигурации, модулей ключа и контрольных ключей."""
    src = (RUN.replace("__CONFIG__", repr(cfg))
              .replace("__METRIC_SRC__", repr(metric_sources() if sources is None else sources))
              .replace("__KEY_CASES__", repr(key_cases() if cases is None else cases)))
    compile(src, "run.py", "exec")
    return src


def kernel_ns(cfg: dict | None = None, cases: dict | None = None) -> dict:
    """Код кернела как модуль (без запуска main) — для тестов и самопроверки."""
    ns = {"__name__": "msgkeys_run"}
    exec(compile(kernel_source(cfg or kernel_config(jobs=1), cases), "msgkeys_run.py", "exec"), ns)
    return ns


def kernel_metadata(user: str, slug: str = SLUG, spec: bool = False, code_slug: str = CODE_SLUG,
                    image: str = IMAGE) -> dict:
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{user}/{code_slug}", f"{user}/{WHEEL_SLUG}"],
            "competition_sources": [COMPETITION] if spec else [], "kernel_sources": [], "model_sources": []}
    if image:
        meta["docker_image"] = image
    return meta


def dataset_metadata(user: str, slug: str = DATASET_SLUG) -> dict:
    return {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}],
            "description": "Ключи метрики CASMI (RDKit 2026.3.3: RemoveStereochemistry → TautomerEnumerator → "
                           "InChIKey14) структур MassSpecGym (huggingface.co/datasets/roman-bushuiev/MassSpecGym, "
                           "MIT, Bushuiev et al. 2024); выход кернела casmi-msgkeys "
                           "(scripts/prepare_kaggle_msgkeys.py)."}


# ---------- фальшивые входы: самопроверка и тесты ----------

MSG_COLUMNS = ["identifier", "mzs", "intensities", "smiles", "inchikey", "formula", "precursor_formula", "parent_mass",
               "precursor_mz", "adduct", "instrument_type", "collision_energy", "fold", "simulation_challenge"]
S1 = ([91.0542, 125.0233, 154.0499, 155.0577, 185.0961, 200.107, 229.0859, 246.1125],
      [0.25, 1.0, 0.08, 0.36, 0.35, 0.05, 0.14, 0.6])        # топ-5: 125.0233 246.1125 155.0577 185.0961 91.0542
S2 = ([91.0542, 125.0233, 155.0577, 185.0961, 229.0859, 246.1125], [0.10, 0.28, 0.04, 0.07, 0.07, 1.0])
S3 = ([39.0229, 51.0229, 67.0178, 68.0495, 78.0338, 96.0444], [0.1, 0.2, 0.5, 1.0, 0.3, 0.05])
S6 = ([43.0178, 44.0495], [1.0, 0.4])


def _msg_row(ident, smiles, ik, prec, peaks, fold, instr="Orbitrap", adduct="[M+H]+", ce=30.0):
    return {"identifier": ident, "mzs": ",".join(map(str, peaks[0])), "intensities": ",".join(map(str, peaks[1])),
            "smiles": smiles, "inchikey": ik, "formula": "", "precursor_formula": "", "parent_mass": prec - 1.007276,
            "precursor_mz": prec, "adduct": adduct, "instrument_type": instr, "collision_energy": ce, "fold": fold,
            "simulation_challenge": "True"}


def fake_msg_rows(version: str = "v1") -> list[dict]:
    """Строки как в MassSpecGym.tsv: 2 спектра одной структуры (запись v1 и без стереоцентра), таутомеры пиридона,
    битый SMILES, ацетамид; v1.5 — SMILES структуры A как в MassSpecGym1.5.tsv, пиридон и этанол (только в v1.5)."""
    if version == "v15":
        return [_msg_row("MassSpecGymID0000001", A_STEREO, "VFMQMACUYWGDOJ", 288.1225, S1, "train"),
                _msg_row("MassSpecGymID0000003", "O=c1cccc[nH]1", "UBQKCCHYAOITMY", 96.0444, S3, "val", "QTOF"),
                _msg_row("MassSpecGymID0000007", "CCO", "LFQSCWFLJHTTHZ", 47.0491, ([29.0386], [1.0]), "train")]
    return [_msg_row("MassSpecGymID0000001", V1_FIRST, "VFMQMACUYWGDOJ", 288.1225, S1, "train"),
            _msg_row("MassSpecGymID0000002", A_FLAT, "VFMQMACUYWGDOJ", 288.1225, S2, "train", ce=20.0),
            _msg_row("MassSpecGymID0000003", "O=c1cccc[nH]1", "UBQKCCHYAOITMY", 96.0444, S3, "val", "QTOF"),
            _msg_row("MassSpecGymID0000004", "Oc1ccccn1", "UBQKCCHYAOITMY", 96.0444, ([68.0495, 78.0338], [1.0, 0.5]),
                     "test", "QTOF"),
            _msg_row("MassSpecGymID0000005", "not_a_smiles", "XXXXXXXXXXXXXX", 100.0, ([50.0], [1.0]), "train"),
            _msg_row("MassSpecGymID0000006", "CC(=O)N", "DLFVBJFMPXGRIB", 60.0444, S6, "test", "QTOF")]


def write_tsv(path: Path, rows: list[dict]) -> Path:
    import pandas as pd
    pd.DataFrame(rows, columns=MSG_COLUMNS).to_csv(path, sep="\t", index=False)
    return path


def write_mgf(path: Path, rows: list[dict]) -> Path:
    """Те же строки в MGF (поля как у MassSpecGym.mgf: IDENTIFIER, SMILES, PRECURSOR_MZ, …)."""
    out = []
    for r in rows:
        out += ["BEGIN IONS", f"PEPMASS={r['precursor_mz']}", f"IDENTIFIER={r['identifier']}", f"SMILES={r['smiles']}",
                f"INCHIKEY={r['inchikey']}", f"PRECURSOR_MZ={r['precursor_mz']}", f"ADDUCT={r['adduct']}",
                f"INSTRUMENT_TYPE={r['instrument_type']}", f"COLLISION_ENERGY={r['collision_energy']}",
                f"FOLD={r['fold']}"]
        out += [f"{m} {i}" for m, i in zip(r["mzs"].split(","), r["intensities"].split(","))]
        out += ["END IONS", ""]
    path.write_text("\n".join(out))
    return path


def fake_train_rows() -> list[dict]:
    """Строки train.parquet для S0b; ожидаемые кандидаты и in_spec — FAKE_TRAIN_MATCHES."""
    shuf = lambda p, d=0.0, s=1.0: (list(reversed([m + d for m in p[0]])), list(reversed([i * s for i in p[1]])))
    s1x = (S1[0] + [50.0, 60.0], S1[1] + [0.01, 0.02])
    # те же m/z, что у S1, но другие интенсивности (топ-5 — тот же набор пиков в другом порядке)
    s1_other = (S1[0], [0.8, 0.3, 0.01, 0.9, 0.2, 0.01, 0.01, 1.0])
    row = lambda smiles, lib, pmz, peaks, instr="Orbitrap", adduct="[M+H]+", ce="30 eV", ev=(30.0,): dict(
        smiles=smiles, lib=lib, pmz=pmz, peaks=peaks, instr=instr, adduct=adduct, ce=ce, ev=list(ev))
    return [
        row("CCCCCCO", "enveda-180", 103.1117, ([85.1, 57.07], [1.0, 0.5]), "timsTOF"),          # 0 мимо
        row(A_FLAT, "MoNA", 288.1229, shuf(s1x), "LC-ESI-QFT"),       # 1 = S1 (тождество) и S2 (full, косинус мал)
        row(A_FLAT, "MoNA", 288.1525, s1x),                           # 2 тождество S1, прекурсор +0.03 — «почти»
        row(A_FLAT, "MoNA", 288.1225, ([m + 1.0 for m in S1[0]], S1[1])),                      # 3 пики чужие
        row("CCCCO", "GNPS", 288.1225, s1x),                          # 4 спектр тот, ключ чужой
        row("Oc1ccccn1", "MassBank", 96.0447, shuf(S3, 0.004, 0.5), "LC-ESI-QTOF"),  # 5 таутомер: = S3, S4 не full-cos
        row(A_FLAT, "MoNA", 288.1225, None),                          # 6 нет пиков
        row(A_STEREO, "GNPS", 288.1225,                               # 7 3 из топ-5 S1 — кандидат, не тождество
            ([200.0, 201.0, 125.0233, 246.1125, 155.0577], [1.0, 0.9, 0.8, 0.7, 0.6])),
        row(A_STEREO, "GNPS", 288.1225,                               # 8 2 из топ-5 — не кандидат
            ([210.0, 211.0, 212.0, 125.0233, 246.1125], [1.0, 0.9, 0.85, 0.8, 0.7])),
        row("CC(O)=N", "MassBank", 60.0444, S6, None, ce=None, ev=()),               # 9 = S6, прибор неизвестен
        row(A_FLAT, "GNPS", 288.1225, s1_other),                      # 10 те же пики, другие интенсивности
        row("O=c1cccc[nH]1", "enveda-180", 96.0444, S3, "timsTOF", ev=(20.0, 40.0, 60.0)),  # 11 = S3, но timsTOF
        row("CC(=O)N", "MassBank", 60.0444, S6, "LC-ESI-QQ"),         # 12 = S6, но QqQ
        row("Oc1ccccn1", "GNPS", 96.0444, (S3[0], S3[1][:-1] + [3.0]), "ESI-QTOF"),   # 13 = S3 + сильный ион прекурсора
    ]


# row_id → (msg_id, best_overlap, n_match, in_spec): все кандидаты S0b, остальные строки — не в msg_spec_rows
FAKE_TRAIN_MATCHES = {1: ("MassSpecGymID0000001", 5, 2, True), 5: ("MassSpecGymID0000003", 5, 2, True),
                      7: ("MassSpecGymID0000001", 3, 1, False), 9: ("MassSpecGymID0000006", 2, 1, True),
                      10: ("MassSpecGymID0000001", 5, 2, False), 11: ("MassSpecGymID0000003", 5, 2, False),
                      12: ("MassSpecGymID0000006", 2, 1, False), 13: ("MassSpecGymID0000003", 5, 2, True)}


def write_train(path: Path, rows: list[dict], row_group: int = 4, meta_columns: bool = True) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    lst = pa.list_(pa.float64())
    cols = {"ingest_lib": pa.array([r["lib"] for r in rows]),
            "normalized_smiles": pa.array([r["smiles"] for r in rows]),
            "precursor_mz": pa.array([r["pmz"] for r in rows], pa.float64()),
            "ms2_mzs": pa.array([r["peaks"][0] if r["peaks"] else None for r in rows], lst),
            "ms2_normalized_intensities": pa.array([r["peaks"][1] if r["peaks"] else None for r in rows], lst)}
    if meta_columns:
        cols.update({"instrument_type": pa.array([r.get("instr") for r in rows], pa.string()),
                     "adduct": pa.array([r.get("adduct") for r in rows], pa.string()),
                     "collision_energy_orig": pa.array([r.get("ce") for r in rows], pa.string()),
                     "collision_energy_ev": pa.array([r.get("ev") for r in rows], lst)})
    pq.write_table(pa.table(cols), path, row_group_size=row_group)
    return path


def make_fake_inputs(root: Path, with_package: bool = True) -> dict:
    """Фальшивые /kaggle/input (пакет casmi-code со старым _official_metric.py, train.parquet) и источники file://."""
    root = Path(root).resolve()
    inp = root / "input"
    if with_package:
        pkg = inp / CODE_SLUG
        pkg.mkdir(parents=True)
        src = config.PROJECT_ROOT / "src" / "casmi"
        for name in ("__init__.py", "metric.py", "chem.py", "io.py"):
            shutil.copy(src / name, pkg / name)
        (pkg / "_official_metric.py").write_text("# устаревшая копия: кернел обязан заменить её встроенной\n")
    comp = inp / "competitions" / COMPETITION
    comp.mkdir(parents=True)
    write_train(comp / "train.parquet", fake_train_rows())
    hf = root / "hf"
    hf.mkdir()
    v1 = write_tsv(hf / "MassSpecGym.tsv", fake_msg_rows("v1"))
    v15 = write_tsv(hf / "MassSpecGym1.5.tsv", fake_msg_rows("v15"))
    mgf = write_mgf(hf / "MassSpecGym.mgf", fake_msg_rows("v1"))
    (hf / "page.tsv").write_text("<!DOCTYPE html><html>rate limited</html>\n")
    sources = {"v1": [("tsv", (hf / "missing.tsv").as_uri()), ("tsv", (hf / "page.tsv").as_uri()),
                      ("tsv", v1.as_uri())],
               "v15": [("tsv", v15.as_uri())]}
    return {"input": str(inp), "work": str(root / "work"), "out": str(root / "out"), "sources": sources,
            "mgf": mgf, "v1": v1, "v15": v15}


def crash_chunk_keys(chunk):
    """Воркер пула ключей, который умирает без исключения (как segfault RDKit) — для теста отката пула."""
    os._exit(3)


def run_rendered(root: Path, cfg: dict, cases: dict | None = None,
                 timeout: int = 600) -> tuple[subprocess.CompletedProcess, dict, dict]:
    """Отрендеренный run.py отдельным процессом `python -I` на фальшивых входах (file://, MSGKEYS_OVERRIDES), как на
    Kaggle: casmi импортируется только из WORK/code, пул ключей — настоящий spawn → (процесс, result.json, входы)."""
    root = Path(root).resolve()
    fake = make_fake_inputs(root / "fake")
    run = root / "run.py"
    run.write_text(kernel_source(cfg, cases))
    ov = {"SOURCES": {n: [list(v) for v in lst] for n, lst in fake["sources"].items()}, "MIN_ROWS": 1, "TRIES": 1,
          "BATCH_ROWS": 3, "KEY_CHUNK": 2}
    env = {**os.environ, "MSGKEYS_INPUT": fake["input"], "MSGKEYS_WORK": fake["work"], "MSGKEYS_OUT": fake["out"],
           "MSGKEYS_OVERRIDES": json.dumps(ov)}
    proc = subprocess.run([sys.executable, "-I", str(run)], cwd=root, env=env, capture_output=True, text=True,
                          timeout=timeout)
    path = Path(fake["out"]) / "result.json"
    return proc, (json.loads(path.read_text()) if path.exists() else {}), fake


def spec_matches(rows) -> dict:
    """msg_spec_rows → {row_id: (msg_id, best_overlap, n_match, in_spec)} (формат FAKE_TRAIN_MATCHES)."""
    return {int(r.row_id): (r.msg_id, int(r.best_overlap), int(r.n_match), bool(r.in_spec)) for r in rows.itertuples()}


def selftest() -> None:
    """run.py отдельным процессом на фальшивых входах: S0a (v1 через два битых варианта, v1.5), S0b, пул из 2 spawn."""
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        proc, res, fake = run_rendered(Path(tmp), kernel_config(spec=True, jobs=2))
        assert proc.returncode == 0 and res.get("verdict") == "OK", (proc.returncode, proc.stdout[-3000:],
                                                                     proc.stderr[-3000:])
        work = str(Path(fake["work"]) / "code")
        assert res["code"]["metric_file"].startswith(work) and res["code"]["chem_file"].startswith(work), res["code"]
        assert not res["code"]["files"]["_official_metric.py"]["same"] and res["code"]["files"]["metric.py"]["same"]
        assert res["keys"]["key_pool"] == "process x2" and res["spec"]["key_pool"] == "process x2", res["keys"]
        keys = pd.read_parquet(Path(fake["out"]) / "msg_keys.parquet").set_index("key")
        assert set(keys.index) == {"VFMQMACUYWGDOJ", "UBQKCCHYAOITMY", "DLFVBJFMPXGRIB", "LFQSCWFLJHTTHZ"}, keys
        assert keys.loc["VFMQMACUYWGDOJ", "n_spectra"] == 2 and keys.loc["LFQSCWFLJHTTHZ", "n_spectra"] == 0
        got = spec_matches(pd.read_parquet(Path(fake["out"]) / "msg_spec_rows.parquet"))
        assert got == FAKE_TRAIN_MATCHES, got
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернела и датасета на Kaggle")
    ap.add_argument("--kernel-slug", default=SLUG)
    ap.add_argument("--dataset-slug", default=DATASET_SLUG)
    ap.add_argument("--code-slug", default=CODE_SLUG, help="датасет пакета casmi (casmi-code или casmi-train-code)")
    ap.add_argument("--spec", action="store_true",
                    help="S0b: флаг «спектр строки train есть в MSG» (подключает данные соревнования)")
    ap.add_argument("--no-v15", action="store_true", help="только MassSpecGym.tsv (v1), без MassSpecGym1.5.tsv")
    ap.add_argument("--jobs", type=int, default=4, help="процессов для ключей метрики (CPU-кернел Kaggle — 4 ядра)")
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/msgkeys_kernel)")
    ap.add_argument("--dataset-out", default=None,
                    help="папка датасета (по умолчанию artifacts/kaggle/msgkeys_dataset)")
    ap.add_argument("--docker-image", default=IMAGE, help="'' — образ Kaggle по умолчанию")
    ap.add_argument("--selftest", action="store_true", help="run.py отдельным процессом на фальшивых входах (file://)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if not args.user:
        if not args.selftest:
            ap.error("нужен --user (или --selftest)")
        return
    root = config.artifacts_dir() / "kaggle"
    kernel = Path(args.out) if args.out else root / "msgkeys_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    cfg = kernel_config(args.spec, not args.no_v15, args.jobs, args.code_slug)
    cases = key_cases()
    (kernel / "run.py").write_text(kernel_source(cfg, cases))
    (kernel / "kernel-metadata.json").write_text(json.dumps(
        kernel_metadata(args.user, args.kernel_slug, args.spec, args.code_slug, args.docker_image), indent=1))
    ds = Path(args.dataset_out) if args.dataset_out else root / "msgkeys_dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "dataset-metadata.json").write_text(json.dumps(dataset_metadata(args.user, args.dataset_slug), indent=1,
                                                         ensure_ascii=False))
    got = ds.parent / "msgkeys_output"
    print(f"кернел: {kernel} (S0b: {'да' if args.spec else 'нет'}, источники {cfg['sources']}, "
          f"контрольных ключей {len(cases)})")
    print(f"  kaggle kernels push -p {kernel}")
    print(f"датасет: {ds} — после кернела (лог и art/ в датасет не класть):")
    print(f"  kaggle kernels output {args.user}/{args.kernel_slug} -p {got}")
    print(f"  cp {got}/msg_*.parquet {got}/result.json {ds}/ && kaggle datasets create -p {ds}")


if __name__ == "__main__":
    main()
