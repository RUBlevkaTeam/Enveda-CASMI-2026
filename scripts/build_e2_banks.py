"""Свои банки кандидатов Engine 2 (E2-BANKS, docs/compliance-2026-10-23.md): COCONUT (coco_*), ChEBI + LIPID MAPS (bio_*)
и fp_bits.npy (6 930 бит) — ровно в формате, который читают движок E006 (casmi_engine.build_pool / pool_fps, eng_runner),
scripts/build_pv_fpdata.py (build_pool) и casmi.e2rows (load_pool). Заменяют prvsiyan/coconut-casmi26-candidates и
sergiomalv/casmi-chebi-lmsd-structures: у них нет публичного кода сборки, а решение организаторов 22.10 допускает чужие
промежуточные данные только с публичным кодом, который их порождает. Этот файл — код сборки наших банков (кернел
scripts/prepare_kaggle_banks.py встраивает его в run.py текстом); публичным он становится вместе с кернелом банков
(prepare_kaggle_banks.py --public — решение пользователя), пока кернел приватный — нет (compliance §4).
Зависимости — только numpy, pandas, pyarrow и RDKit.

Рецепты (переписаны здесь, чужой код не импортируется):
  - нормализация COCONUT — build_coconut.norm из cubres/enveda-casmi-2026 reproduction/legacy-v2/public_source
    (Apache-2.0): крупнейший фрагмент, RemoveHs + SanitizeMol, 5–120 тяжёлых атомов, без заряда в брутто-формуле,
    100–1300 Да, ключ InChIKey[:14]; дубли ключа — строка с наибольшим np_likeness (при равенстве — первая в CSV);
  - выбор битов — правило train_fp.SpecData / prepare_legacy_exports.select_fingerprints того же репозитория
    (Apache-2.0): бит берётся, если его частота по уникальным структурам train в [0.005, 0.995] (E2B-BITS-1, select_bits);
  - фингерпринт и масса — fp_and_mass prvsiyan (Apache-2.0; analog-propagation-casmi-2026-baseline, как в
    build_pv_fpdata.py и движке E006): Morgan r2 4096 ‖ Morgan r3 4096 ‖ RDKitFP 2048 maxPath 6 ‖ MACCS 167 → [fp_bits]
    → np.packbits; масса — ExactMolWt того же SMILES.
Источники и лицензии: COCONUT 2026-09, полный CSV (CC0 1.0; Chandrasekhar et al., Nucleic Acids Res. 2025); ChEBI
release 255 (CC BY 4.0, EMBL-EBI); LIPID MAPS Structure Database LMSD (CC BY 4.0; архивов нет — sha256 и дата снимка в
манифесте). Данные соревнования — train.parquet (только ключи и SMILES структур).

Выход (--out, ровно 8 файлов):
  fp_bits.npy                 int64 (6930,), по возрастанию, < 10407
  coco_fp.npy / bio_fp.npy    uint8 (N, 867), строка = np.packbits(полный фингерпринт 10407[fp_bits]), C-порядок
  coco_mass.npy / bio_mass.npy float64 (N,) = ExactMolWt(MolFromSmiles(smiles)), по возрастанию (при равенстве — по ключу)
  coco_meta.pkl               {keys, smiles, nbits, src_id, np_likeness} — списки Python
  bio_meta.pkl                {keys, smiles, nbits, source ('chebi' | 'lmsd'), src_id, star}
  e2banks_manifest.json       рецепт, счётчики, источники (url, sha256, дата), sha256 файлов, версии, лицензии;
                              появляется последним — только после verify_banks (до неё — .tmp)
Оба банка без структур train (действительных ключей inchikey14), bio — ещё и без ключей COCONUT: тогда пул одинаков в
рантайме, в build_pv_fpdata.build_pool и в e2rows.load_pool (структура train — со своим SMILES train), а n_bio шарда
строк = числу строк bio. Ключ — InChIKey14 (то же пространство, что колонка inchikey14 train).

  python build_e2_banks.py --train train.parquet --coconut coconut_csv-09-2026.zip --chebi chebi.sdf.gz \\
      --lmsd LMSD.sdf.zip --out DIR [--jobs N] [--nbits 6930] [--sources-json sources.json]
Время (Kaggle CPU, 4 ядра): фингерпринты train ~3 мин, нормализация COCONUT (~739 тыс.) ~8–10 мин, фингерпринты
COCONUT (~436 тыс.) ~4 мин, ChEBI + LMSD (~250 тыс. записей) ~5–8 мин; ОЗУ < 8 ГБ, выход ~0.45 ГБ.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import itertools
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NBITS, RAW_BITS = 6930, 10407
LOW, HIGH = 0.005, 0.995
BANK_FILES = ("coco_fp.npy", "coco_mass.npy", "coco_meta.pkl", "fp_bits.npy", "bio_fp.npy", "bio_mass.npy", "bio_meta.pkl")
MANIFEST, FORMAT = "e2banks_manifest.json", "casmi-e2banks/1"
THIRD_PARTY = ("prvsiyan/coconut-casmi26-candidates", "prvsiyan/chebi-lipidmaps-casmi26",
               "sergiomalv/casmi-chebi-lmsd-structures")
THIRD_PARTY_DIRS = tuple(d.split("/")[1] for d in THIRD_PARTY)
# справочно (файлы prvsiyan не читаются): sha публичных карточек — для отчёта о паритете
LEGACY_SHA256 = {"fp_bits.npy": "a61e372fc41091bf5c7467e08134081266262665077cb9e2c56d73e4887f3013",
                 "coco_mass.npy": "2b2af92c3185fa8cd52a4a3e3e7fd7eda4d94e8b9402662a3a4c55ffb13c6e5c"}
LEGACY_ROWS = {"coco": 436389}

BITS_RULE = ("E2B-BITS-1: bits whose frequency over the valid unique train.parquet structures (first SMILES per inchikey14 "
             "in file order) is in [0.005, 0.995] (prvsiyan / cubres legacy-v2 rule); if that is not exactly nbits bits, "
             "the nbits bits with the largest min(f, 1 - f), ties to the lower index, ascending")
FP_RECIPE = "Morgan r2 4096 | Morgan r3 4096 | RDKitFP 2048 maxPath 6 | MACCS 167; [fp_bits]; np.packbits big-endian"
LICENCES = {"coconut": "CC0 1.0", "chebi": "CC BY 4.0", "lmsd": "CC BY 4.0"}
ATTRIBUTION = ["COCONUT 2026-09 (CC0; Chandrasekhar et al., Nucleic Acids Res. 2025)",
               "ChEBI release 255 (CC BY 4.0, EMBL-EBI)", "LIPID MAPS Structure Database LMSD (CC BY 4.0)",
               "COCONUT normalisation and bit-selection recipe after cubres/enveda-casmi-2026 legacy-v2 (Apache-2.0)"]
COCO_REASONS = ("parse", "sanitize", "heavy", "charged", "mass", "inchikey")
BIO_REASONS = ("parse", "empty", "dummy", "isotope", "no_carbon", "standardize", "no_inchikey", "reparse", "error")
SDF_PROP = re.compile(r"^>\s*<([^>]+)>")
ISOTOPE = re.compile(r"\[\d")
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def file_record(path) -> dict:
    """sha256 и размер файла; у .npy — ещё форма и dtype (по заголовку)."""
    p = Path(path)
    rec = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    if p.suffix == ".npy":
        a = np.load(p, mmap_mode="r")
        rec.update(shape=[int(x) for x in a.shape], dtype=a.dtype.str)
    return rec


# ---------------------------------------------------------------------------------------------
# фингерпринт: рецепт prvsiyan fp_and_mass (Apache-2.0), байт в байт как build_pv_fpdata.py и движок E006
# ---------------------------------------------------------------------------------------------
_g: dict = {}


def _init(bits_path: str | None = None) -> None:
    """Генераторы фингерпринта (+ fp_bits при bits_path) — в процессе и в каждом процессе пула (spawn)."""
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _g["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    if bits_path is None:
        _g.pop("bits", None)
    else:
        _g["bits"] = np.load(bits_path)


def full_fp(m) -> np.ndarray:
    """Полный фингерпринт молекулы: uint8 (10407,) = Morgan r2 ‖ Morgan r3 ‖ RDKitFP ‖ MACCS (до выбора битов)."""
    from rdkit.Chem import MACCSkeys
    return np.concatenate([_g["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           _g["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           _g["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),
                           np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])


def fp_and_mass(smi):
    """SMILES → (упакованные биты fp_bits, точная масса) или None (как fp_and_mass движка E006)."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        fp = np.concatenate([_g["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[_g["bits"]]
        return np.packbits(fp), float(ExactMolWt(m))
    except Exception:
        return None


def _map(fn, items, jobs, chunksize, initializer=None, initargs=()):
    """map по процессам (spawn + initializer: пулы с тяжёлой инициализацией, CLAUDE.md) или в процессе при jobs ≤ 1;
    порядок сохраняется — выход не зависит от --jobs."""
    items = list(items)
    if jobs <= 1 or len(items) <= 1:
        if initializer:
            initializer(*initargs)
        return [fn(x) for x in items]
    with mp.get_context("spawn").Pool(min(jobs, len(items)), initializer=initializer, initargs=initargs) as p:
        return p.map(fn, items, chunksize=chunksize)


def _imap(fn, items, jobs, chunksize, initializer=None, initargs=()):
    """Ленивый map: входы — итератор, читаются блоками (память ограничена блоком), порядок сохраняется."""
    if jobs <= 1:
        if initializer:
            initializer(*initargs)
        for x in items:
            yield fn(x)
        return
    it = iter(items)
    block = chunksize * jobs * 8
    with mp.get_context("spawn").Pool(jobs, initializer=initializer, initargs=initargs) as p:
        while True:
            buf = list(itertools.islice(it, block))
            if not buf:
                break
            yield from p.map(fn, buf, chunksize=chunksize)


def fingerprint(smiles, bits_path, jobs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SMILES → (fp uint8 (n_ok, ceil(nbits / 8)), масса float64 (n_ok,), ok bool (n,)) — рецепт fp_and_mass."""
    nbytes = (len(np.load(bits_path)) + 7) // 8
    res = _map(fp_and_mass, list(smiles), jobs, 500, _init, (str(bits_path),))
    ok = np.array([r is not None for r in res], bool)
    fp = np.stack([r[0] for r in res if r is not None]) if ok.any() else np.zeros((0, nbytes), np.uint8)
    mass = np.array([r[1] for r in res if r is not None], np.float64)
    return fp, mass, ok


# ---------------------------------------------------------------------------------------------
# A. структуры train и fp_bits (E2B-BITS-1)
# ---------------------------------------------------------------------------------------------
def train_structures(path) -> tuple[pd.DataFrame, int, int]:
    """train.parquet → (структуры: inchikey14, normalized_smiles — первый SMILES ключа в порядке строк файла, после
    dropna; строк в файле; различных непустых inchikey14 в файле — до dropna, т. е. и ключи без SMILES). Та же
    дедупликация, что у build_pool pvfp и движка: DataFrame(ik, smi).dropna().drop_duplicates(ik)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    parts, n, keys = [], 0, set()
    for i in range(pf.num_row_groups):   # по row group: внутри группы — то же «первое вхождение», затем ещё раз по всем
        t = pf.read_row_group(i, columns=["inchikey14", "normalized_smiles"]).to_pandas()
        n += len(t)
        keys.update(t["inchikey14"].dropna().tolist())
        parts.append(t.dropna().drop_duplicates("inchikey14", keep="first"))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("inchikey14", keep="first").reset_index(drop=True)
    return df, n, len(keys)


def _train_chunk(smis) -> tuple[np.ndarray, np.ndarray]:
    """Пачка SMILES → (разобрана ли — ровно условие fp_and_mass ≠ None, суммы полного фингерпринта по разобранным)."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    ok = np.zeros(len(smis), bool)
    sums = np.zeros(RAW_BITS, np.int64)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        try:
            fp = full_fp(m)
            float(ExactMolWt(m))
        except Exception:
            continue
        sums += fp
        ok[i] = True
    return ok, sums


def select_bits(sums, n, nbits: int = NBITS, low: float = LOW, high: float = HIGH) -> tuple[np.ndarray, dict]:
    """E2B-BITS-1: биты с частотой f = sums / n в [low, high] (правило prvsiyan / cubres legacy-v2); если их не ровно
    nbits — nbits битов с наибольшим min(f, 1 − f), при равенстве — меньший индекс; по возрастанию, int64."""
    assert n > 0, "нет ни одной разобранной структуры train"
    f = np.asarray(sums, np.float64) / n
    legacy = np.where((f >= low) & (f <= high))[0]
    if len(legacy) == nbits:
        bits, used = legacy, "legacy"
    else:
        s = np.minimum(f, 1.0 - f)
        order = np.lexsort((np.arange(len(f)), -s))      # s по убыванию, при равенстве — меньший индекс
        bits, used = np.sort(order[:nbits]), "top_score"
    bits = bits.astype(np.int64)
    assert len(bits) == nbits and np.all(np.diff(bits) > 0), (len(bits), nbits)
    return bits, dict(rule_used=used, legacy_count=int(len(legacy)), nbits=int(nbits), low=low, high=high)


# ---------------------------------------------------------------------------------------------
# B. COCONUT: рецепт cubres build_coconut.norm (Apache-2.0)
# ---------------------------------------------------------------------------------------------
def _stream_sha(f) -> tuple[int, str]:
    h, n = hashlib.sha256(), 0
    for b in iter(lambda: f.read(1 << 22), b""):
        h.update(b)
        n += len(b)
    return n, h.hexdigest()


def read_coconut(path, pins: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """CSV COCONUT (или zip с ровно одним *.csv) → (identifier, canonical_smiles, np_likeness; член архива: имя, байты,
    sha256). Закрепы pins (member_bytes, member_sha256) сверяются с членом архива — расхождение: SystemExit."""
    p = Path(path)
    kw = dict(usecols=["identifier", "canonical_smiles", "np_likeness"],
              dtype={"identifier": str, "canonical_smiles": str}, low_memory=False)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            csvs = [x for x in names if x.lower().endswith(".csv")]
            if len(names) != 1 or len(csvs) != 1:
                raise SystemExit(f"{p}: в архиве COCONUT нужен ровно один *.csv, есть {names}")
            with zf.open(csvs[0]) as f:
                nb, sha = _stream_sha(f)
            info = dict(member=csvs[0], member_bytes=nb, member_sha256=sha)
            _check_pins(info, pins)
            with zf.open(csvs[0]) as f:
                df = pd.read_csv(f, **kw)
    else:
        with open(p, "rb") as f:
            nb, sha = _stream_sha(f)
        info = dict(member=p.name, member_bytes=nb, member_sha256=sha)
        _check_pins(info, pins)
        df = pd.read_csv(p, **kw)
    df["np_likeness"] = df["np_likeness"].fillna(0).astype(float)
    return df, info


def _check_pins(info: dict, pins: dict | None) -> None:
    for k in ("member_bytes", "member_sha256"):
        if pins and pins.get(k) is not None and pins[k] != info[k]:
            raise SystemExit(f"COCONUT: {k} {info[k]} ≠ закреплённому {pins[k]} (другой выпуск или битый файл)")


def norm_coconut(task):
    """(SMILES, np_likeness, identifier) → (ik14, SMILES, identifier, np_likeness) или причина отказа — порт cubres
    build_coconut.norm: крупнейший фрагмент (первый из равных), RemoveHs + SanitizeMol, 5–120 тяжёлых атомов, без '+' /
    '−' в брутто-формуле, 100–1300 Да, непустой InChIKey. Исключение на шаге — причина этого шага (у cubres — None)."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    smi, npl, ident = task
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return "parse"
    stage = "sanitize"
    try:
        frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
        if len(frags) > 1:
            m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
        m = Chem.RemoveHs(m)
        Chem.SanitizeMol(m)
        stage = "heavy"
        n = m.GetNumHeavyAtoms()
        if n < 5 or n > 120:
            return "heavy"
        stage = "charged"
        f = CalcMolFormula(m)
        if "+" in f or "-" in f:
            return "charged"
        stage = "mass"
        mw = ExactMolWt(m)
        if mw < 100 or mw > 1300:
            return "mass"
        stage = "inchikey"
        ik = Chem.MolToInchiKey(m)
        if not ik:
            return "inchikey"
        return (ik[:14], Chem.MolToSmiles(m), ident, npl)
    except Exception:
        return stage


def build_coco(path, train_keys: set, bits_path, jobs: int, pins: dict | None = None):
    """COCONUT → (таблица key / smiles / src_id / np_likeness, fp, масса, счётчики, член архива)."""
    df, src = read_coconut(path, pins)
    log(f"COCONUT: строк CSV {len(df):,} ({src['member']}, sha256 {src['member_sha256'][:16]}…)")
    ids = [x if isinstance(x, str) else "" for x in df["identifier"].tolist()]
    tasks = list(zip(df["canonical_smiles"].tolist(), df["np_likeness"].tolist(), ids))
    del df
    res = _map(norm_coconut, tasks, jobs, 400, _init, (None,))
    stats = {"csv_rows": len(tasks), **{r: 0 for r in COCO_REASONS}}
    rows = []
    for r in res:
        if isinstance(r, str):
            stats[r] += 1
        else:
            rows.append(r)
    del res, tasks
    stats["normalized"] = len(rows)
    d = pd.DataFrame(rows, columns=["key", "smiles", "src_id", "np_likeness"])
    d = d.sort_values("np_likeness", ascending=False, kind="mergesort").drop_duplicates("key", keep="first")
    stats["unique_ik14"] = len(d)
    tr = d["key"].isin(train_keys).to_numpy()
    stats["in_train"] = int(tr.sum())
    d = d[~tr].reset_index(drop=True)
    fp, mass, ok = fingerprint(d["smiles"].tolist(), bits_path, jobs)
    stats["fp_fail"] = int((~ok).sum())
    d = d[ok].reset_index(drop=True)
    stats["isotopic_kept"] = int(sum(bool(ISOTOPE.search(s)) for s in d["smiles"]))   # в банке (паритет их не убирает)
    log(f"COCONUT: {json.dumps(stats)}")
    return d, fp, mass, stats, src


# ---------------------------------------------------------------------------------------------
# C. ChEBI + LIPID MAPS (SDF)
# ---------------------------------------------------------------------------------------------
def open_sdf(path):
    """Строки SDF (utf-8, ошибки → замена): .gz, .zip (ровно один *.sdf) или обычный файл."""
    p = Path(path)
    name = p.name.lower()
    zf = None
    if name.endswith(".gz"):
        f = gzip.open(p, "rt", encoding="utf-8", errors="replace")
    elif name.endswith(".zip"):
        zf = zipfile.ZipFile(p)
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        sdf = [x for x in names if x.lower().endswith(".sdf")]
        if len(sdf) != 1:
            zf.close()
            raise SystemExit(f"{p}: в архиве нужен ровно один *.sdf, есть {names}")
        f = io.TextIOWrapper(zf.open(sdf[0]), encoding="utf-8", errors="replace")
    else:
        f = open(p, encoding="utf-8", errors="replace")
    try:
        for line in f:
            yield line.rstrip("\r\n")
    finally:
        f.close()
        if zf is not None:
            zf.close()


def iter_records(lines):
    """Записи SDF (текст без строки «$$$$»; пустые записи пропускаются)."""
    buf = []
    for line in lines:
        if line.rstrip() == "$$$$":
            if any(x.strip() for x in buf):
                yield "\n".join(buf)
            buf = []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        yield "\n".join(buf)


def parse_record(rec: str) -> tuple[str, dict]:
    """Запись SDF → (molblock до строки «M  END» включительно, поля «> <ИМЯ>» → значение до пустой строки)."""
    lines = rec.split("\n")
    end = next((i for i, x in enumerate(lines) if x.rstrip() == "M  END"), None)
    if end is None:                                      # без «M  END»: молблок — всё до первого поля
        end = next((i - 1 for i, x in enumerate(lines) if SDF_PROP.match(x)), len(lines) - 1)
    molblock = "\n".join(lines[:end + 1]) + "\n"
    props, i = {}, end + 1
    while i < len(lines):
        m = SDF_PROP.match(lines[i])
        i += 1
        if not m:
            continue
        vals = []
        while i < len(lines) and lines[i].strip():
            vals.append(lines[i])
            i += 1
        props.setdefault(m.group(1).strip(), "\n".join(vals).strip())
    return molblock, props


def _bio_tools() -> dict:
    if "lfc" not in _g:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _g["lfc"] = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        _g["unc"] = rdMolStandardize.Uncharger()
    return _g


def norm_bio(task):
    """(источник 'chebi' | 'lmsd', запись SDF) → (ik14, SMILES, src_id, star) или причина отказа: молблок (иначе поле
    SMILES), крупнейший органический фрагмент, без * / изотопов / с углеродом, нейтрализация (Uncharger), непустой
    InChIKey, SMILES разбирается заново. star — поле STAR ChEBI (у LMSD −1)."""
    from rdkit import Chem
    source, rec = task
    try:
        molblock, props = parse_record(rec)
        try:
            m = Chem.MolFromMolBlock(molblock, sanitize=True, removeHs=True)
        except Exception:
            m = None
        if m is None:
            s = props.get("SMILES")
            m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if m is None:
            return "parse"
        if m.GetNumAtoms() == 0:
            return "empty"
        t = _bio_tools()
        m = t["lfc"].choose(m)
        if any(a.GetAtomicNum() == 0 for a in m.GetAtoms()):
            return "dummy"
        if any(a.GetIsotope() for a in m.GetAtoms()):
            return "isotope"
        if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
            return "no_carbon"
        try:
            m = t["unc"].uncharge(m)
            Chem.SanitizeMol(m)
        except Exception:
            return "standardize"
        try:
            ik = Chem.MolToInchiKey(m)
        except Exception:
            ik = ""
        if not ik:
            return "no_inchikey"
        smi = Chem.MolToSmiles(m)
        if Chem.MolFromSmiles(smi) is None:
            return "reparse"
        sid = props.get("ChEBI ID") if source == "chebi" else props.get("LM_ID") if source == "lmsd" else None
        if not sid:
            sid = molblock.split("\n", 1)[0].strip()
        star = -1
        if source == "chebi":
            try:
                star = int(props.get("STAR", ""))
            except ValueError:
                star = -1
        return (ik[:14], smi, sid, star)
    except Exception:
        return "error"


def _chebi_num(sid: str) -> int:
    try:
        return int(str(sid).split(":")[-1])
    except ValueError:
        return 1 << 62


def build_bio(chebi, lmsd, coco_keys: set, train_keys: set, bits_path, jobs: int):
    """ChEBI (звёзд ≥ 2) + LMSD → (таблица key / smiles / source / src_id / star, fp, масса, счётчики). Порядок для
    дублей ключа: ChEBI по (−звёзды, номер), затем LMSD по LM_ID; без ключей COCONUT и train."""
    stats = {"records": {"chebi": 0, "lmsd": 0}, "drops": {r: 0 for r in BIO_REASONS + ("star_lt2", "dup")},
             "drops_by_source": {"chebi": {}, "lmsd": {}}}
    order = []                                           # источник i-й задачи (_imap отдаёт результаты по порядку задач)

    def tasks():                                         # записи читаются лениво, по блокам _imap
        for source, path in (("chebi", chebi), ("lmsd", lmsd)):
            for rec in iter_records(open_sdf(path)):
                stats["records"][source] += 1
                order.append(source)
                yield source, rec

    rows, srcs = [], []
    for i, r in enumerate(_imap(norm_bio, tasks(), jobs, 256, _init, (None,))):
        if isinstance(r, str):
            stats["drops"][r] += 1
            ds = stats["drops_by_source"][order[i]]
            ds[r] = ds.get(r, 0) + 1
        else:
            rows.append(r)
            srcs.append(order[i])
    del order
    log(f"bio: записей {stats['records']}, разобрано {len(rows):,}")
    d = pd.DataFrame(rows, columns=["key", "smiles", "src_id", "star"])
    d.insert(0, "source", srcs)
    low = (d["source"] == "chebi") & (d["star"] < 2)
    stats["drops"]["star_lt2"] = int(low.sum())
    d = d[~low]
    ch = d[d["source"] == "chebi"].assign(_ns=lambda x: -x["star"], _nid=lambda x: x["src_id"].map(_chebi_num))
    ch = ch.sort_values(["_ns", "_nid"], kind="mergesort").drop(columns=["_ns", "_nid"])
    lm = d[d["source"] == "lmsd"].sort_values("src_id", kind="mergesort")
    d = pd.concat([ch, lm], ignore_index=True)
    n0 = len(d)
    d = d.drop_duplicates("key", keep="first").reset_index(drop=True)
    stats["drops"]["dup"] = n0 - len(d)
    stats["unique_ik14"] = len(d)
    in_coco = d["key"].isin(coco_keys).to_numpy()
    in_train = ~in_coco & d["key"].isin(train_keys).to_numpy()
    stats["in_coco"], stats["in_train"] = int(in_coco.sum()), int(in_train.sum())
    d = d[~(in_coco | in_train)].reset_index(drop=True)
    fp, mass, ok = fingerprint(d["smiles"].tolist(), bits_path, jobs)
    stats["fp_fail"] = int((~ok).sum())
    d = d[ok].reset_index(drop=True)
    stats["by_source"] = {s: int((d["source"] == s).sum()) for s in ("chebi", "lmsd")}
    stats["chebi_stars"] = {str(k): int(v) for k, v in sorted(d.loc[d["source"] == "chebi", "star"].value_counts().items())}
    log(f"bio: {json.dumps(stats, ensure_ascii=False)}")
    return d, fp, mass, stats


# ---------------------------------------------------------------------------------------------
# E. запись банка, F. манифест, G. проверка
# ---------------------------------------------------------------------------------------------
def write_bank(out, prefix: str, df: pd.DataFrame, fp: np.ndarray, mass: np.ndarray, nbits: int,
               extra: dict[str, list]) -> dict:
    """{prefix}_fp.npy / _mass.npy / _meta.pkl: строки по (масса, ключ); meta — только списки Python (+ nbits)."""
    out = Path(out)
    keys = np.asarray(df["key"].tolist(), dtype=str)
    smiles = df["smiles"].tolist()
    assert len(keys) == len(fp) == len(mass) == len(smiles), (len(keys), fp.shape, mass.shape)
    o = np.lexsort((keys, mass))
    np.save(out / f"{prefix}_fp.npy", np.ascontiguousarray(fp[o]))
    np.save(out / f"{prefix}_mass.npy", mass[o].astype(np.float64))
    meta = {"keys": [str(keys[i]) for i in o], "smiles": [str(smiles[i]) for i in o], "nbits": int(nbits)}
    for k, v in extra.items():
        assert len(v) == len(o), k
        meta[k] = [v[i] for i in o]
    with open(out / f"{prefix}_meta.pkl", "wb") as f:
        pickle.dump(meta, f, protocol=4)
    return {f"{prefix}_{s}": file_record(out / f"{prefix}_{s}") for s in ("fp.npy", "mass.npy", "meta.pkl")}


def verify_banks(out, nbits: int = NBITS, recheck: int = 200, manifest=None) -> dict:
    """Контракт потребителей (движок E006, build_pv_fpdata, e2rows) на выходе out; любое нарушение — AssertionError.
    Пересчёт до recheck строк каждого банка (равномерно): fp_and_mass(SMILES) ≡ строка fp и масса; InChIKey14 SMILES =
    ключ (≥ 98%). manifest — путь манифеста (по умолчанию out/MANIFEST; main проверяет ещё не переименованный .tmp).
    → {банк: {rows, key_recheck}}."""
    out = Path(out)
    mpath = Path(manifest) if manifest is not None else out / MANIFEST
    missing = [f for f in BANK_FILES if not (out / f).is_file()] + ([] if mpath.is_file() else [mpath.name])
    assert not missing, f"нет файлов банков: {missing}"
    bits = np.load(out / "fp_bits.npy")
    assert bits.dtype == np.int64 and bits.shape == (nbits,), ("fp_bits", bits.dtype, bits.shape, nbits)
    assert np.all(np.diff(bits) > 0) and int(bits[0]) >= 0 and int(bits[-1]) < RAW_BITS, "fp_bits: не по возрастанию / вне 0…10406"
    nbytes = (nbits + 7) // 8
    pad = (1 << (8 * nbytes - nbits)) - 1                  # младшие биты последнего байта (packbits, старший бит первым)
    B = {}
    for p in ("coco", "bio"):
        fp = np.load(out / f"{p}_fp.npy")
        mass = np.load(out / f"{p}_mass.npy")
        with open(out / f"{p}_meta.pkl", "rb") as f:
            meta = pickle.load(f)
        n = len(fp)
        assert (fp.dtype == np.uint8 and fp.ndim == 2 and fp.shape == (n, nbytes) and fp.flags.c_contiguous
                and n > 0), (f"{p}_fp", fp.dtype, fp.shape, nbytes)
        assert not pad or not np.any(fp[:, -1] & pad), f"{p}_fp: ненулевые биты выравнивания"
        assert mass.dtype == np.float64 and mass.shape == (n,) and np.isfinite(mass).all(), (f"{p}_mass", mass.dtype,
                                                                                              mass.shape)
        assert np.all(np.diff(mass) >= 0), f"{p}_mass: не по возрастанию"
        assert isinstance(meta, dict) and meta.get("nbits") == nbits, f"{p}_meta: не dict или nbits ≠ {nbits}"
        for k in ("keys", "smiles"):
            v = meta.get(k)
            assert type(v) is list and len(v) == n and all(type(x) is str for x in v), f"{p}_meta.{k}: не список str длины {n}"
        assert len(set(meta["keys"])) == n, f"{p}_meta.keys: ключи повторяются"
        B[p] = (fp, mass, meta)
    both = set(B["coco"][2]["keys"]) & set(B["bio"][2]["keys"])
    assert not both, f"ключи и в coco, и в bio: {sorted(both)[:5]}"
    man = json.loads(mpath.read_text())
    assert man.get("nbits") == nbits, ("манифест nbits", man.get("nbits"), nbits)
    files = man.get("files") or {}
    bad = [f for f in BANK_FILES if (files.get(f) or {}).get("sha256") != sha256_file(out / f)]
    assert not bad, f"sha256 файлов ≠ манифесту: {bad}"
    from rdkit import Chem
    _init(str(out / "fp_bits.npy"))
    res = {}
    for p, (fp, mass, meta) in B.items():
        n = len(fp)
        idx = np.unique(np.linspace(0, n - 1, min(recheck, n)).round().astype(np.int64))
        matched = 0
        for i in idx:
            s = meta["smiles"][i]
            r = fp_and_mass(s)
            assert r is not None and np.array_equal(r[0], fp[i]) and r[1] == mass[i], f"{p}: строка {i} ≠ fp_and_mass({s})"
            m = Chem.MolFromSmiles(s)
            matched += m is not None and Chem.MolToInchiKey(m)[:14] == meta["keys"][i]
        kr = {"checked": int(len(idx)), "matched": int(matched)}
        assert kr["matched"] >= 0.98 * kr["checked"], f"{p}: InChIKey14 SMILES ≠ ключу: {kr}"
        res[p] = {"rows": int(n), "key_recheck": kr}
    return res


def _versions() -> dict:
    import pyarrow
    import rdkit
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__, "rdkit": rdkit.__version__}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True, help="train.parquet соревнования")
    ap.add_argument("--coconut", required=True, help="coconut_csv-09-2026.zip (или .csv)")
    ap.add_argument("--chebi", required=True, help="chebi.sdf.gz (или .sdf)")
    ap.add_argument("--lmsd", required=True, help="LMSD.sdf.zip (или .sdf)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--nbits", type=int, default=NBITS)
    ap.add_argument("--sources-json", default=None, help="справка кернела об источниках (url, sha256, закрепы)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mpath, mtmp = out / MANIFEST, out / (MANIFEST + ".tmp")
    for p in (mpath, mtmp):            # манифест в out ⇔ банки этого прогона прошли verify_banks (старый — не в счёт)
        p.unlink(missing_ok=True)
    sources = json.loads(Path(a.sources_json).read_text()) if a.sources_json else {}
    _init(None)
    log(f"E2-BANKS: jobs {a.jobs}, nbits {a.nbits}, версии {_versions()}")

    # A. структуры train → fp_bits
    tr, n_rows, n_keys = train_structures(a.train)
    smis = tr["normalized_smiles"].tolist()
    res = _map(_train_chunk, [smis[i:i + 2000] for i in range(0, len(smis), 2000)], a.jobs, 1, _init, (None,))
    ok = np.concatenate([r[0] for r in res]) if res else np.zeros(0, bool)
    sums = np.sum([r[1] for r in res], axis=0) if res else np.zeros(RAW_BITS, np.int64)
    n_valid = int(ok.sum())
    train_keys = set(np.asarray(tr["inchikey14"].tolist(), dtype=object)[ok].tolist())
    bits, binfo = select_bits(sums, n_valid, a.nbits)
    bits_path = out / "fp_bits.npy"
    np.save(bits_path, bits)
    bsha = sha256_file(bits_path)
    binfo = dict(rule=BITS_RULE, **binfo, train_structures_valid=n_valid, train_structures_failed=int(len(ok) - n_valid),
                 sha256=bsha, legacy_sha256_match=bsha == LEGACY_SHA256["fp_bits.npy"])
    log(f"train: строк {n_rows:,}, структур {len(tr):,}, разобрано {n_valid:,}; fp_bits {binfo['rule_used']} "
        f"(по правилу {binfo['legacy_count']}), sha256 {bsha[:16]}…, как у prvsiyan: {binfo['legacy_sha256_match']}")

    # B. COCONUT
    co, co_fp, co_mass, co_stats, co_src = build_coco(a.coconut, train_keys, bits_path, a.jobs, sources.get("coconut"))
    files = {"fp_bits.npy": file_record(bits_path)}
    files.update(write_bank(out, "coco", co, co_fp, co_mass, a.nbits,
                            {"src_id": [str(x) for x in co["src_id"]], "np_likeness": [float(x) for x in co["np_likeness"]]}))
    coco_keys = set(co["key"])
    n_coco = len(co)
    del co, co_fp

    # C. ChEBI + LIPID MAPS
    bi, bi_fp, bi_mass, bi_stats = build_bio(a.chebi, a.lmsd, coco_keys, train_keys, bits_path, a.jobs)
    files.update(write_bank(out, "bio", bi, bi_fp, bi_mass, a.nbits,
                            {"source": [str(x) for x in bi["source"]], "src_id": [str(x) for x in bi["src_id"]],
                             "star": [int(x) for x in bi["star"]]}))
    n_bio = len(bi)
    del bi, bi_fp

    # F. манифест
    src = {k: dict(v) for k, v in sources.items()}
    src.setdefault("coconut", {}).update(member=co_src["member"], member_bytes_read=co_src["member_bytes"],
                                         member_sha256_read=co_src["member_sha256"])
    for k in ("chebi", "lmsd"):
        src.setdefault(k, {})
    manifest = {
        "format": FORMAT, "nbits": int(a.nbits), "raw_bits": RAW_BITS, "fp_recipe": FP_RECIPE, "fp_bits": binfo,
        "train": {"file": "train.parquet (competition data)", "rows": int(n_rows), "unique_inchikey14": int(n_keys),
                  "structures_with_smiles": int(len(tr)), "valid_structures": n_valid},
        "coco": {"rows": int(n_coco), "stats": co_stats,
                 "mass_min": float(co_mass.min()) if n_coco else None, "mass_max": float(co_mass.max()) if n_coco else None,
                 "legacy_rows": LEGACY_ROWS["coco"],
                 "legacy_mass_sha256_match": files["coco_mass.npy"]["sha256"] == LEGACY_SHA256["coco_mass.npy"],
                 "key_recheck": {"checked": 0, "matched": 0}},
        "bio": {"rows": int(n_bio), "by_source": bi_stats["by_source"], "chebi_stars": bi_stats["chebi_stars"],
                "records": bi_stats["records"], "drops": bi_stats["drops"], "drops_by_source": bi_stats["drops_by_source"],
                "unique_ik14": bi_stats["unique_ik14"], "in_coco": bi_stats["in_coco"], "in_train": bi_stats["in_train"],
                "fp_fail": bi_stats["fp_fail"], "key_recheck": {"checked": 0, "matched": 0}},
        "sources": src, "files": {f: files[f] for f in BANK_FILES}, "versions": _versions(),
        "builder": {"script": "build_e2_banks.py", "sha256": sha256_file(__file__), "argv": argv},
        "licences": LICENCES, "attribution": ATTRIBUTION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    mtmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

    # G. проверка контракта на записанных файлах; пересчёт ключей — в манифест. До проверки манифест — только .tmp:
    # провал verify_banks оставляет out без e2banks_manifest.json, и банк не примет ни один потребитель (pvfp-data,
    # шарды строк и ячейка E2-BANKS ищут манифест по точному имени), даже если выход упавшего кернела подключат
    ver = verify_banks(out, a.nbits, manifest=mtmp)
    for p in ("coco", "bio"):
        manifest[p]["key_recheck"] = ver[p]["key_recheck"]
    mtmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    os.replace(mtmp, mpath)
    log(f"готово: coco {n_coco:,}, bio {n_bio:,} (chebi {bi_stats['by_source']['chebi']:,}, lmsd "
        f"{bi_stats['by_source']['lmsd']:,}), fp_bits {binfo['rule_used']}; проверка {ver}")
    return manifest


if __name__ == "__main__":
    main()
