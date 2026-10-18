"""Офлайн-бенчмарк timsTOF (BM1, docs/benchmark-plan.md §2–3): молекулы наших сплитов → файлы контракта K1.

Работает внутри CPU-кернела <user>/casmi-bench (scripts/prepare_kaggle_bench.py: run.py находит входы и зовёт main)
и локально на синтетике (tests/test_bench.py). Входы:
  train.parquet, test.parquet соревнования (test — только схема);
  сплиты npx/nph/npo/pcl — casmi-gen-data (splits__<s>.parquet: индекс row_id = номер строки train, molecule_id,
    metric_key, колонки запроса); enveda — выход casmi-train-base (art/splits/enveda.parquet), только при --n-enveda;
  structures.parquet (casmi-static: normalized_smiles → metric_key, inchikey14) — ключ метрики строк train (посчитан до
    версии метрики v14: без снятия стереохимии);
  msg_keys.parquet (casmi-msg-keys: key, ik14_msg) — структуры MassSpecGym (их видели ICEBERG/GLACIER);
  копии COCONUT: coconut.parquet (casmi-static, пул OURS: metric_key, inchikey14, smiles, mass), coco_meta.pkl +
    coco_mass.npy (prvsiyan/coconut-casmi26-candidates, пул Engine 2: keys, smiles), строки src ≠ 0 пула v2
    (ahmedberatozer/casmi26-v2-pool: pool_meta.parquet — key, smiles, mass, src, train_sid, пул Engine 1;
    train_structs.parquet — inchikey14, sid, key: ключ Engine 1 структуры train); bio_meta.pkl + bio_mass.npy
    (sergiomalv/casmi-chebi-lmsd-structures, пул Engine 2); lit.parquet (casmi-static, литслой PubChem OURS: inchikey14,
    smiles, mass); хранилище PubChem (ahmedberatozer/casmi26-pubchem-tier: pc_mass/pc_off/pc_smiles.npy).

Структура — ключ метрики K (structures.parquet); IK14 — inchikey14 строк train с ключом K; v14 — ключи официальной
метрики (casmi._official_metric: снятие стерео → таутомер → InChIKey[:14]) SMILES этих строк; ids(K) = {K} ∪ IK14 ∪ v14.
Метрическая идентичность записи пула (MetricId): окно ±mask_ppm по массе формулы → тот же граф тяжёлых атомов (все связи
одинарные, без зарядов, H и стерео: общий у таутомеров, стереоизомеров и протомеров, ~0.2 мс) → ключ v14 записи
∈ {K} ∪ v14 (дорогой, до ~0.3 с у крупных NP — только при совпадении графа).
Классы (молекула — ровно в одном; цели по умолчанию 60 / 170 / 30 / 40):
  1  — npx: после удаления строк enveda-np-examples структуры (by_lib) у неё остаются спектры других библиотек; MSG
       допустим; запросы — её строки np-examples;
  2  — вне MSG (ids ∩ key/ik14_msg пусто), есть в COCONUT (любая копия) или bio; все строки train удаляются (all).
       Молекула 2 вне всех копий COCONUT (только bio) — ещё и в маске v2: снять со строк пула v2 (Engine 1, исключения
       и best_pool_fz PubChem-канала) — новой структуры без COCONUT в пуле v2 продакшна нет (--no-v2-mask — без неё);
  2b — вне MSG, нет ни в COCONUT, ни в bio (ни по ключу, ни по метрической идентичности), есть в хранилище PubChem; всё
       удаляется + маска c2b (снять из всех пулов, кроме PubChem-производных: хранилище PubChem и lit OURS остаются);
  3  — молекулы сплитов, маска c3 (снять из всех пулов, включая PubChem); всё удаляется.
Из кандидатов сразу выпадают ответы из нескольких фрагментов (соль: ключ метрики с противоионом не угадает ни один
движок — Engine 1 отдаёт родителя; --allow-multi-frag — оставить) и молекулы с общим id с другой молекулой сплитов.
Отбор по классам в порядке 2b, 2, 1, 3 (дефицитные раньше; взятая молекула другим классам не достаётся). Очередь внутри
класса: предпочтённые источники (по умолчанию npx в 2 и 2b — единственный настоящий timsTOF NP), в классе 3 — вне MSG,
затем вне COCONUT/bio, затем вне PubChem/lit (скрытый класс 3 — нигде), у nph/npo/pcl/enveda — с ≥ min_spec спектрами,
затем случайно (хэш seed, класса и ключа: снятая молекула порядок остальных не меняет). Страты аддуктов: ~f_mh молекул с
[M+H]+ и не меньше min_nomhna без [M+H]+ и без [M+Na]+ на весь набор — квоты делятся по классам пропорционально целям,
недобор (или перебор) переносится на следующие классы. Не набрался класс — берётся что есть, недобор пишется в
bench_info.json; меньше min_frac цели — отказ (AssertionError). enveda (--n-enveda, вес w_enveda = 0) — отдельный страт
синтетики вне целей: класс 2, если есть в COCONUT/bio, иначе 2b, если есть в PubChem, иначе 3.
Раунды: отбор → v14 → конфликты; конфликтная молекула снимается (bench_info.json: excluded, причина) и отбор
повторяется, пока снимать нечего: ids — общий id (с v14) у двух отобранных (снимается поздняя по порядку классов);
mask — маска молекулы (c2b / c3 / v2) задевает id или ключ пула v2 молекулы, которую этот уровень не маскирует
(снимается маскируемая); starved — у класса 1 после удаления не осталось строк других библиотек.
Запросы: npx — все строки np-examples структуры (любой аддукт), nph/npo/pcl/enveda — запросы сплита; не больше max_spec
на молекулу (по кругу по аддуктам, внутри аддукта — случайно). instrument_type = 'timsTOF' у всех строк (Engine 2
обуславливается на прибор; настоящий — true_instrument в ответах); у положительных строк enveda-np-examples прекурсор и
все m/z сдвигаются на −ELECTRON (в скрытом тесте исправлены, в train — нет). --shift auto (по умолчанию): сдвиг, если
оценка смещения строк [M+H]+ (electron_check: МНК d = a·M + b, b — масса электрона) говорит «не исправлены» или строк
для оценки мало; «уже исправлены» — без сдвига (двойная поправка хуже никакой). Прочие библиотеки не трогаются.
Проверка PubChem (класс 2b и in_pubchem): окно ±pc_ppm вокруг массы формулы (у заряженной формулы ещё масса ∓ z·H —
PubChem хранит нейтральную форму) → RDKit: тот же состав тяжёлых атомов → тот же граф → InChIKey[:14] ∈ ids(K) или ключ
v14 ∈ {K} ∪ v14 (кето- и енольная форма: InChIKey14 разные). Цена: окно ~10²–10³ SMILES при ±10 ppm, разбор ~0.1 мс на
SMILES, граф и InChIKey — только у совпавших по составу; ≲ 1 с на молекулу (время и окна — bench_info.json:pubchem).

Выход (контракт K1, всё в --out):
  bench_test.parquet          — колонки и типы test.parquet соревнования; molecule_id 'b_' + 8 hex (sha1 seed и
                                ключа K), spectrum_id 's_' + 10 hex; строки по molecule_id, внутри — по row_id;
  bench_sample_submission.csv — molecule_id,smiles = 'CCO';
  bench_answers.csv           — ANSWER_COLS (читать с dtype={'cls': str}: '1', '2', '2b', '3'); metric_key — ключ v14
                                SMILES ответа (как его считает скорер); in_pubchem пуст, если PubChem не проверялся;
  bench_drop.json             — {"all": [IK14], "by_lib": {"enveda-np-examples": [IK14]}}: строка train удаляется, если
                                её inchikey14 ∈ all или (ingest_lib, inchikey14) ∈ by_lib; all — для молекул
                                классов 2/2b/3: IK14 строк train и structures.parquet с их ключом метрики (таутомеры и
                                амиды), IK14 структур train той же метрической идентичности (ключ v14 ∈ {K} ∪ v14:
                                стереоформы с другим ключом structures.parquet; у соли — по крупнейшему фрагменту),
                                IK14 структур train с тем же ключом Engine 1 (train_structs.key: соли, заряженные
                                формы — их спектры Engine 1 связал бы с ответом) и сами ключи K / v14 (строку с таким
                                сырым inchikey14 Engine 2 связал бы с записью пула K); by_lib — то же для класса 1,
                                только строки np-examples;
  bench_mask.json             — {"c2b": [...], "c3": [...], "v2": [...]}: ids молекул уровня + IK14 записей
                                coconut.parquet с их ключом метрики + родные ключи записей пулов той же метрической
                                идентичности (ключ пула v2, keys coco_meta / bio_meta, metric_key и inchikey14
                                coconut.parquet, inchikey14 lit — только c3) + ключи строк пула v2, связанных с IK14
                                через train_sid; v2 — молекулы 2 вне COCONUT, только пул v2 (нет при --no-v2-mask);
  bench_info.json             — счётчики (класс, источник, полярность, аддукты), недоборы, снятые молекулы, страты,
                                покрытие пулов, PubChem, v14, удаление, маски, сдвиг, параметры, sha256 входов, версии.
Проверки контракта (check_drop, check_masks, verify_outputs) падают AssertionError: недобор класса сверх min_frac,
повтор molecule_id / spectrum_id / ключа, оставшаяся после удаления строка молекулы 2/2b/3 (по ключу метрики,
метрической идентичности, ключу Engine 1, сырому IK14 = K / v14) или np-examples класса 1, запись пула той же
метрической идентичности, что молекула уровня, вне маски (записанная маска сверяется с пулами), маска на молекуле,
которую уровень не маскирует, 2b в COCONUT/bio.

  python scripts/build_bench.py --train train.parquet --test test.parquet --split npx=splits__npx.parquet \\
      --split nph=splits__nph.parquet --split npo=splits__npo.parquet --split pcl=splits__pcl.parquet \\
      --structures structures.parquet --msg-keys msg_keys.parquet --coconut coconut.parquet --coco-meta coco_meta.pkl \\
      --bio-meta bio_meta.pkl --v2-pool <папка pool_meta.parquet> --lit lit.parquet --pc-dir <папка pc_*.npy> \\
      --out <папка>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_SRC = Path(__file__).resolve().parents[1] / "src"
if (_SRC / "casmi").is_dir():           # в кернеле пакет casmi лежит рядом (оверлей run.py)
    sys.path.insert(0, str(_SRC))

from casmi import _official_metric as official  # noqa: E402
from casmi.adducts import ELECTRON, MONOISOTOPIC, PROTON, formula_counts, formula_mass  # noqa: E402

LIB_NPX = "enveda-np-examples"
SOURCES = ("npx", "nph", "npo", "pcl", "enveda")    # при повторе ключа в двух сплитах берётся первый
CLASSES = ("1", "2", "2b", "3")
MH, NA = "[M+H]+", "[M+Na]+"
TIMSTOF = "timsTOF"
H_MASS = MONOISOTOPIC["H"]
META_COLS = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "adduct",
             "instrument_type"]
ANSWER_COLS = ["molecule_id", "smiles", "metric_key", "ik14", "cls", "source_split", "true_instrument", "polarity",
               "n_spectra", "in_msg", "in_coconut", "in_bio", "in_pubchem", "weight"]
OUT_FILES = ("bench_test.parquet", "bench_sample_submission.csv", "bench_answers.csv", "bench_drop.json",
             "bench_mask.json", "bench_info.json")
MASK_LEVELS = ("c2b", "c3", "v2")
# пулы сверки по метрической идентичности на уровень маски (c2b: PubChem и lit OURS остаются; v2: только пул v2)
SCAN = {"c2b": ("v2", "coco_e2", "bio", "coconut"), "c3": ("v2", "coco_e2", "bio", "coconut", "lit"), "v2": ("v2",)}
VARIANT_FLAGS = {"v2": "in_coco_v2", "coco_e2": "in_coco_e2", "bio": "in_bio", "coconut": "in_coco_static"}
MID_RE = re.compile(r"b_[0-9a-f]{8}")
HASH_FULL = 1 << 30                 # входы больше — sha256 первых и последних HASH_PART байт (+ размер), partial
HASH_PART = 64 << 20


@dataclass
class BenchCfg:
    seed: int = 0
    targets: dict = field(default_factory=lambda: {"1": 60, "2": 170, "2b": 30, "3": 40})
    sources: dict = field(default_factory=lambda: {"1": ["npx"], "2": ["npx", "nph", "npo", "pcl"],
                                                   "2b": ["npx", "nph", "npo", "pcl"], "3": ["npx", "nph", "npo", "pcl"]})
    prefer: dict = field(default_factory=lambda: {"2": ["npx"], "2b": ["npx", "pcl"]})
    order: tuple = ("2b", "2", "1", "3")
    f_mh: float = 0.85              # доля молекул с [M+H]+
    min_nomhna: int = 30            # молекул без [M+H]+ и без [M+Na]+ на весь набор (если есть)
    min_spec: int = 2               # nph/npo/pcl/enveda: молекулы с ≥ min_spec спектрами — вперёд очереди
    max_spec: int = 16              # спектров на молекулу
    c1_min_other: int = 1           # класс 1: строк других библиотек после удаления
    c3_avoid_msg: bool = True       # класс 3: вне MSG — вперёд очереди
    n_enveda: int = 0
    w_enveda: float = 0.0
    min_frac: float = 0.5           # класс с целью > 0 набран меньше чем на min_frac — отказ
    pc_ppm: float = 10.0            # окно PubChem (in_pubchem, 2b)
    mask_ppm: float = 30.0          # окно сверки пулов по метрической идентичности (маски, флаги COCONUT/bio, проверка)
    pc_all: bool = True             # in_pubchem у всех отобранных (иначе — только у кандидатов 2b)
    shift_libs: tuple = (LIB_NPX,)
    shift: str = "auto"             # сдвиг −ELECTRON: auto (по electron_check), on, off
    shift_min_rows: int = 30        # auto: строк [M+H]+ для оценки меньше — сдвиг, как в K1
    multi_frag: bool = False        # ответ из нескольких фрагментов (соль) допустим
    v2_mask: bool = True            # маска v2: молекулы класса 2 вне COCONUT — без строк пула v2
    # класс 2b из молекул COCONUT/bio: их записи там прячет маска c2b (сверка check_masks по метрической идентичности).
    # Естественных 2b (вне MSG, вне COCONUT/bio, в PubChem) в наших NP-сплитах нет: кернел casmi-bench v1 — 0 пригодных
    c2b_masked: bool = True
    max_rounds: int = 200           # раундов отбора (снятие конфликтных молекул)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _hex(s: str, n: int) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def _seed_of(*parts) -> int:
    return int.from_bytes(hashlib.sha1(":".join(map(str, parts)).encode()).digest()[:8], "little")


def mol_id(key: str, seed: int) -> str:
    return "b_" + _hex(f"bench:{seed}:{key}", 8)


def spec_id(key: str, row_id: int, seed: int) -> str:
    return "s_" + _hex(f"bench:{seed}:{key}:{int(row_id)}", 10)


def cat_isin(s: pd.Series, values) -> np.ndarray:
    """Маска «значение ∈ values» для категориальной колонки (по категориям, без сравнения строк по строкам)."""
    hit = pd.Index(s.cat.categories).isin(list(values))
    codes = s.cat.codes.to_numpy()
    return np.where(codes >= 0, hit[np.maximum(codes, 0)], False)


def cat_at(s: pd.Series, rows) -> np.ndarray:
    """Значения категориальной колонки в строках rows (object, пропуск — None)."""
    codes = s.cat.codes.to_numpy()[np.asarray(rows, np.int64)]
    cats = np.asarray(s.cat.categories, dtype=object)
    return np.where(codes >= 0, cats[np.maximum(codes, 0)], None).astype(object)


def _yes(v) -> bool:
    """Флаг in_pubchem: True / False / None (не проверялся); в object-колонке может оказаться np.bool_."""
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and bool(v)


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = pd.isna(a), pd.isna(b)
    return (na & nb) | (~na & ~nb & (a.astype(object) == b.astype(object)))


def _strs(it) -> set:
    return {x for x in it if isinstance(x, str)}


def file_digest(path) -> dict:
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        if size <= HASH_FULL:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        else:
            h.update(f.read(HASH_PART))
            f.seek(size - HASH_PART)
            h.update(f.read(HASH_PART))
            h.update(str(size).encode())
    return dict(path=str(p), bytes=size, sha256=h.hexdigest(), partial=size > HASH_FULL)


# ------------------------------------------------------------------------------------------------ химия
_RD: dict = {}


def _rdkit():
    if not _RD:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog("rdApp.*")
        _RD.update(Chem=Chem, formula=CalcMolFormula)
    return _RD


def _charge(formula: str) -> int:
    m = re.search(r"\](\d*)([+-])(\d*)$", formula)
    if m:
        n, s = int(m.group(1) or m.group(3) or 1), m.group(2)
    else:
        m = re.search(r"([+-])(\d*)$", formula)
        if not m:
            return 0
        n, s = int(m.group(2) or 1), m.group(1)
    return n if s == "+" else -n


def _heavy(formula: str) -> tuple | None:
    try:
        return tuple(sorted((e, c) for e, c in formula_counts(formula).items() if e != "H"))
    except (ValueError, KeyError):
        return None


def _targets(formula) -> list[float]:
    """Нейтральные массы окна: масса формулы, у заряженной — ещё масса ∓ z·H (пулы хранят и нейтральную форму)."""
    try:
        m, z = formula_mass(formula), _charge(formula)
    except (ValueError, KeyError, TypeError):
        return []
    return [m] + ([m - z * H_MASS] if z else [])


class MetricId:
    """Метрическая идентичность SMILES. key — ключ официальной метрики v14 (casmi._official_metric, RDKit 2026.3.3 —
    та же функция, что у скорера; дорогой); graph — граф тяжёлых атомов (все связи одинарные, без ароматичности,
    зарядов, H, изотопов и стерео; дешёвый): таутомер двигает H и порядки связей, протомер — H и заряд, стерео в граф не
    входит, поэтому у SMILES с одним ключом метрики граф общий и ключ считается только при совпадении графа. Кэш по
    SMILES (граф — по желанию: окна хранилища PubChem в кэш не идут)."""

    def __init__(self):
        self._graph, self._key = {}, {}
        self.n_key, self.sec_key = 0, 0.0

    @staticmethod
    def graph_of(mol) -> str | None:
        Chem = _rdkit()["Chem"]
        try:
            rw = Chem.RWMol(mol)
            for a in rw.GetAtoms():
                a.SetFormalCharge(0)
                a.SetIsAromatic(False)
                a.SetNumExplicitHs(0)
                a.SetNoImplicit(True)
                a.SetIsotope(0)
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            for b in rw.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
                b.SetStereo(Chem.BondStereo.STEREONONE)
            rw.UpdatePropertyCache(strict=False)
            return Chem.MolToSmiles(rw, isomericSmiles=False)
        except Exception:  # noqa: BLE001 — граф не строится: структура ни с чем не совпадает
            return None

    def graph(self, smi, cache: bool = True) -> str | None:
        if not isinstance(smi, str):
            return None
        if smi in self._graph:
            return self._graph[smi]
        mol = _rdkit()["Chem"].MolFromSmiles(smi)
        g = self.graph_of(mol) if mol is not None else None
        if cache:
            self._graph[smi] = g
        return g

    def key(self, smi) -> str | None:
        if not isinstance(smi, str):
            return None
        if smi not in self._key:
            official.install_dependencies()
            t0 = time.time()
            self._key[smi] = official.canonicalize_smiles_to_ik14(smi)
            self.n_key += 1
            self.sec_key += time.time() - t0
        return self._key[smi]

    def stats(self) -> dict:
        return dict(v14_computed=self.n_key, v14_seconds=round(self.sec_key, 1), graphs_cached=len(self._graph))


def tkeys(r, ident: MetricId) -> set:
    """Ключи метрической идентичности молекулы (строка mol / bench): {K} ∪ v14 SMILES её строк train."""
    v = r["v14s"] if "v14s" in r.index and isinstance(r["v14s"], list) else [ident.key(s) for s in r["smis"]]
    return {r["key"]} | _strs(v)


# ------------------------------------------------------------------------------------------------ входы
def read_meta(train, structures) -> tuple[pd.DataFrame, dict]:
    """Строки train без пиков (категориальные колонки; индекс = row_id, номер строки файла) + key — ключ метрики строки
    (structures.parquet по normalized_smiles; SMILES нет в таблице — inchikey14 строки, их число в stats)."""
    t0 = time.time()
    df = pq.read_table(train, columns=META_COLS, read_dictionary=META_COLS).to_pandas()
    for c in META_COLS:
        if not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")
    st = pd.read_parquet(structures, columns=["normalized_smiles", "metric_key"]).drop_duplicates("normalized_smiles")
    km = pd.Series(st["metric_key"].to_numpy(object), index=st["normalized_smiles"].to_numpy(object))
    kc = pd.Series(np.asarray(df["normalized_smiles"].cat.categories, dtype=object)).map(km).to_numpy(object)
    codes = df["normalized_smiles"].cat.codes.to_numpy()
    key = np.where(codes >= 0, kc[np.maximum(codes, 0)], None).astype(object)
    miss = pd.isna(key)
    if miss.any():
        key[miss] = df["inchikey14"].astype(object).to_numpy()[miss]
    df["key"] = pd.Categorical(key)
    df.index = pd.RangeIndex(len(df), name="row_id")
    stats = dict(rows=len(df), structures=int(len(df["key"].cat.categories)), no_metric_key_rows=int(miss.sum()),
                 seconds=round(time.time() - t0, 1))
    log(f"train: {len(df)} строк, ключей {stats['structures']}, без ключа метрики {stats['no_metric_key_rows']} "
        f"({stats['seconds']}s)")
    return df, stats


def read_split(path, name: str) -> pd.DataFrame:
    """Сплит (validation.Split.save): строки запросов row_id, molecule_id, metric_key, adduct; answer — SMILES ответа
    (.answers.json, если есть)."""
    q = pd.read_parquet(path, columns=["molecule_id", "metric_key", "adduct"])
    q = q.reset_index().rename(columns={q.index.name or "index": "row_id"})
    q["row_id"] = q["row_id"].astype(np.int64)
    q["source"] = name
    ap = Path(str(path)[:-len(".parquet")] + ".answers.json")
    ans = json.loads(ap.read_text()) if ap.exists() else {}
    q["answer"] = q["molecule_id"].map(ans)
    return q.astype({"molecule_id": object, "metric_key": object, "adduct": object})


class MassTable:
    """Записи пула по возрастанию нейтральной массы: SMILES, родные ключи (по ним маскируют потребители K1), src
    (пул v2: 0 — часть train). Окна — как Pool.window Engine 1."""

    def __init__(self, name: str, mass, smiles, keys: dict, src=None):
        mass = np.asarray(mass, np.float64)
        o = np.argsort(np.where(np.isfinite(mass), mass, np.inf), kind="stable")
        o = o[np.isfinite(mass[o])]
        self.name, self.mass, self.smiles = name, mass[o], np.asarray(smiles, dtype=object)[o]
        self.keys = {k: np.asarray(v, dtype=object)[o] for k, v in keys.items()}
        self.src = None if src is None else np.asarray(src, np.int64)[o]

    def __len__(self):
        return len(self.mass)

    def window(self, target: float, ppm: float) -> np.ndarray:
        tol = target * ppm * 1e-6
        return np.arange(np.searchsorted(self.mass, target - tol, "left"),
                         np.searchsorted(self.mass, target + tol, "right"))

    def native(self, idx) -> set:
        idx = np.asarray(idx, np.int64)
        return {x for v in self.keys.values() for x in v[idx] if isinstance(x, str)}


def _cols(path, want) -> list:
    have = set(pq.read_schema(path).names)
    return [c for c in want if c in have]


def load_pools(msg_keys=None, coconut=None, coco_meta=None, bio_meta=None, v2_pool=None, lit=None) -> dict:
    """Множества ключей пулов (флаги), таблицы для масок (coconut, v2, v2_ts, связь train_sid) и MassTable для сверки по
    метрической идентичности (tables; нет SMILES или масс — таблицы нет, причина в no_table). Нет входа — пустое
    множество / None."""
    P = dict(msg=set(), coco_static=set(), coco_e2=set(), coco_v2=set(), bio=set(), lit=set(), coconut=None, v2=None,
             v2_ts=None, v2_by_sid={}, ts_sid={}, tables={}, no_table={})
    if msg_keys:
        m = pd.read_parquet(msg_keys, columns=["key", "ik14_msg"])
        P["msg"] = set(m["key"].dropna().astype(str))
        for v in m["ik14_msg"].dropna().astype(str):
            P["msg"].update(x for x in re.split(r"[;,\s]+", v) if x)
    if coconut:
        c = pd.read_parquet(coconut, columns=_cols(coconut, ["metric_key", "inchikey14", "smiles", "mass"]))
        P["coconut"] = c[["metric_key", "inchikey14"]].astype(object)
        P["coco_static"] = _strs(c["metric_key"]) | _strs(c["inchikey14"])
        if {"smiles", "mass"} <= set(c.columns):
            P["tables"]["coconut"] = MassTable("coconut", c["mass"], c["smiles"],
                                               {"metric_key": c["metric_key"], "inchikey14": c["inchikey14"]})
        else:
            P["no_table"]["coconut"] = "нет smiles / mass"
    for name, path in (("coco_e2", coco_meta), ("bio", bio_meta)):
        if not path:
            continue
        with open(path, "rb") as f:
            d = pickle.load(f)
        keys = np.asarray(d["keys"], dtype=object)
        P[name] = {str(k) for k in keys if isinstance(k, str)}
        mp = Path(path).with_name(Path(path).name.replace("_meta.pkl", "_mass.npy"))
        if "smiles" in d and mp.exists() and len(np.load(mp, mmap_mode="r")) == len(keys):
            P["tables"][name] = MassTable(name, np.load(mp), d["smiles"], {"keys": keys})
        else:
            P["no_table"][name] = f"нет smiles или {mp.name} той же длины"
    if v2_pool:
        d = Path(v2_pool)
        pm = pd.read_parquet(d / "pool_meta.parquet",
                             columns=_cols(d / "pool_meta.parquet", ["key", "src", "train_sid", "smiles", "mass"]))
        P["v2"] = pd.DataFrame({"key": pm["key"].astype(object).to_numpy(), "src": pm["src"].to_numpy(np.int64),
                                "train_sid": pm["train_sid"].to_numpy(np.int64)})
        P["coco_v2"] = _strs(P["v2"].loc[P["v2"]["src"] != 0, "key"])
        tr = P["v2"][P["v2"]["train_sid"] >= 0]
        for s, k in zip(tr["train_sid"].to_numpy(), tr["key"].to_numpy(object)):
            if isinstance(k, str):
                P["v2_by_sid"].setdefault(int(s), set()).add(k)
        if {"smiles", "mass"} <= set(pm.columns):
            P["tables"]["v2"] = MassTable("v2", pm["mass"], pm["smiles"], {"key": P["v2"]["key"]}, P["v2"]["src"])
        else:
            P["no_table"]["v2"] = "нет smiles / mass"
        if (d / "train_structs.parquet").exists():
            ts = pd.read_parquet(d / "train_structs.parquet",
                                 columns=_cols(d / "train_structs.parquet", ["inchikey14", "sid", "key"]))
            P["v2_ts"] = ts.astype({c: object for c in ("inchikey14", "key") if c in ts.columns})
            P["ts_sid"] = dict(zip(P["v2_ts"]["inchikey14"], P["v2_ts"]["sid"].astype(np.int64)))
    if lit:
        ld = pd.read_parquet(lit, columns=_cols(lit, ["inchikey14", "smiles", "mass"]))
        P["lit"] = _strs(ld["inchikey14"])
        if {"smiles", "mass"} <= set(ld.columns):
            P["tables"]["lit"] = MassTable("lit", ld["mass"], ld["smiles"], {"inchikey14": ld["inchikey14"]})
        else:
            P["no_table"]["lit"] = "нет smiles / mass"
    log("пулы:", {k: len(P[k]) for k in ("msg", "coco_static", "coco_e2", "coco_v2", "bio", "lit")},
        "| таблицы сверки:", {k: len(t) for k, t in P["tables"].items()}, "| без таблицы:", P["no_table"])
    return P


def v2_linked(P: dict, iks) -> set:
    """Ключи строк пула v2, связанных с IK14 iks через train_sid (train_structs.parquet)."""
    sids = {P["ts_sid"][i] for i in iks if i in P["ts_sid"]}
    return set().union(*(P["v2_by_sid"].get(int(s), set()) for s in sids)) if sids else set()


def identity_hits(ident: MetricId, tables: dict, names, smis, keys, formula, ppm: float,
                  coco_only: bool = False) -> dict:
    """Записи таблиц names той же метрической идентичности, что SMILES smis: окно ±ppm по массе формулы (_targets) →
    тот же граф тяжёлых атомов → ключ v14 записи ∈ keys (множество или функция без аргументов — считается при первом
    совпадении графа). coco_only — у пула v2 только строки COCONUT (src ≠ 0). → {таблица: позиции записей}."""
    tg = {ident.graph(s) for s in smis} - {None}
    masses = _targets(formula) if isinstance(formula, str) else []
    out, tk = {}, None
    if not tg or not masses:
        return out
    for name in names:
        t = tables.get(name)
        if t is None:
            continue
        idx = np.unique(np.concatenate([t.window(m, ppm) for m in masses]))
        if coco_only and t.src is not None:
            idx = idx[t.src[idx] != 0]
        hit = []
        for i in idx:
            if ident.graph(t.smiles[i]) not in tg:
                continue
            if tk is None:
                tk = keys() if callable(keys) else set(keys)
            if ident.key(t.smiles[i]) in tk:
                hit.append(i)
        if hit:
            out[name] = np.asarray(hit, np.int64)
    return out


class PCTier:
    """Хранилище PubChem E006 (как casmi.e1.pcrank.PCStore): pc_mass.npy (нейтральные массы по возрастанию), pc_off.npy
    (n + 1 смещений), pc_smiles.npy (байты SMILES без стереохимии)."""

    def __init__(self, pc_dir):
        d = Path(pc_dir)
        self.mass = np.load(d / "pc_mass.npy", mmap_mode="r")
        self.off = np.load(d / "pc_off.npy", mmap_mode="r")
        self.buf = np.load(d / "pc_smiles.npy", mmap_mode="r")
        assert len(self.off) == len(self.mass) + 1, "pc_off: нужно n + 1 смещений"

    def window(self, target: float, ppm: float) -> list[str]:
        tol = target * ppm * 1e-6
        a = int(np.searchsorted(self.mass, target - tol, "left"))
        b = int(np.searchsorted(self.mass, target + tol, "right"))
        if b <= a:
            return []
        off = np.asarray(self.off[a:b + 1]).astype(np.int64)
        raw = bytes(self.buf[off[0]:off[-1]])
        return [raw[off[i] - off[0]:off[i + 1] - off[0]].decode("ascii") for i in range(b - a)]


def pc_lookup(tier: PCTier, ids: set, formula: str, ppm: float, ident: MetricId | None = None, smis=(),
              keys=None) -> dict:
    """Есть ли структура в хранилище PubChem: окно по массе формулы (у заряженной — и нейтральной формы ∓ z·H) → тот же
    состав тяжёлых атомов → (если есть ident и разбираемые smis) тот же граф → InChIKey[:14] ∈ ids или ключ v14 ∈ keys
    (множество или функция; у кето- и енольной формы InChIKey14 разные, ключ метрики — общий)."""
    out = dict(hit=False, n_window=0, n_gate=0)
    heavy = _heavy(formula)
    if heavy is None:
        return out
    r = _rdkit()
    tg = ({ident.graph(s) for s in smis} - {None}) if ident is not None else set()
    tk = None
    for t in _targets(formula):
        for s in tier.window(t, ppm):
            out["n_window"] += 1
            mol = r["Chem"].MolFromSmiles(s)
            if mol is None or _heavy(r["formula"](mol)) != heavy or (tg and ident.graph_of(mol) not in tg):
                continue
            out["n_gate"] += 1
            try:
                ik = r["Chem"].MolToInchiKey(mol)[:14]
            except Exception:  # noqa: BLE001
                ik = None
            if ik in ids:
                out["hit"] = True
                return out
            if tg:
                tk = tk if tk is not None else (keys() if callable(keys) else set(keys or ()))
                if ident.key(s) in tk:
                    out["hit"] = True
                    return out
    return out


# ------------------------------------------------------------------------------------------------ кандидаты
def cap_rows(rows: np.ndarray, adducts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Не больше n строк: по кругу по аддуктам (сначала частые, при равенстве — по имени), внутри — случайно."""
    if len(rows) <= n:
        return np.sort(rows)
    ad = pd.Series(adducts.astype(str))
    groups = [rng.permutation(rows[(ad == a).to_numpy()]) for a in
              sorted(ad.unique(), key=lambda a: (-int((ad == a).sum()), a))]
    out = []
    for i in range(max(len(g) for g in groups)):
        out += [g[i] for g in groups if i < len(g)]
    return np.sort(np.asarray(out[:n], np.int64))


def _polarity(ion: np.ndarray, adducts: np.ndarray) -> np.ndarray:
    """+1 / −1 по ionization_mode, без неё — по знаку аддукта."""
    s = pd.Series(ion, dtype=object).astype(str).str.lower().to_numpy()
    ad = pd.Series(adducts, dtype=object).astype(str).to_numpy()
    return np.where(s == "positive", 1, np.where(s == "negative", -1,
                                                  np.where(np.char.endswith(ad.astype(str), "+"), 1, -1)))


def candidates(meta: pd.DataFrame, splits: dict, cfg: BenchCfg, stk: pd.DataFrame | None = None
               ) -> tuple[pd.DataFrame, dict]:
    """Строка на ключ метрики сплита: запросы, страты аддуктов, IK14 (строки train и stk — structures.parquet:
    metric_key, inchikey14), SMILES строк, формула, ответ, строки других библиотек. Выпадают: ответ из нескольких
    фрагментов (если не cfg.multi_frag) и молекулы с общим id (IK14 или ключом) с другой молекулой сплитов."""
    q = pd.concat([splits[s] for s in SOURCES if s in splits], ignore_index=True)
    rid = q["row_id"].to_numpy(np.int64)
    assert rid.min() >= 0 and rid.max() < len(meta), "row_id сплита вне train"
    bad_k = int((~_same(cat_at(meta["key"], rid), q["metric_key"].to_numpy(object))).sum())
    bad_a = int((~_same(cat_at(meta["adduct"], rid), q["adduct"].to_numpy(object))).sum())
    assert bad_k == 0 and bad_a == 0, f"сплиты не сходятся с train по row_id: ключ {bad_k}, аддукт {bad_a}"
    first = q.drop_duplicates("metric_key")                       # порядок SOURCES: ключ — первому сплиту
    dup = int(q.groupby("metric_key")["source"].nunique().gt(1).sum())
    keys = sorted(first["metric_key"])
    sub = meta.loc[cat_isin(meta["key"], keys), META_COLS + ["key"]].astype(object)
    sub["row_id"] = sub.index.to_numpy()
    ik14s = {k: _strs(s) for k, s in sub.groupby("key")["inchikey14"]}
    if stk is not None:
        st = stk[stk["metric_key"].isin(keys)]
        for k, ik in zip(st["metric_key"], st["inchikey14"]):
            if isinstance(ik, str):
                ik14s.setdefault(k, set()).add(ik)
    smis = {k: sorted(_strs(s)) for k, s in sub.groupby("key")["normalized_smiles"]}
    formula = {k: next((x for x in s if isinstance(x, str)), None) for k, s in sub.groupby("key")["molecular_formula"]}
    n_other = sub[sub["ingest_lib"] != LIB_NPX].groupby("key").size()
    npx_rows = {k: np.sort(s.to_numpy(np.int64)) for k, s in sub[sub["ingest_lib"] == LIB_NPX].groupby("key")["row_id"]}
    split_rows = {(k, s): np.asarray(g["row_id"], np.int64) for (k, s), g in q.groupby(["metric_key", "source"])}
    recs = []
    for r in first.sort_values("metric_key").itertuples(index=False):
        k, src = r.metric_key, r.source
        rows = npx_rows.get(k) if src == "npx" else split_rows[(k, src)]
        if rows is None or len(rows) == 0:
            continue
        rows = cap_rows(rows, sub.loc[rows, "adduct"].to_numpy(object), cfg.max_spec,
                        np.random.default_rng(_seed_of("cap", cfg.seed, k)))
        s = sub.loc[rows]
        add = set(s["adduct"].astype(str))
        pol = set(_polarity(s["ionization_mode"].to_numpy(), s["adduct"].to_numpy()).tolist())
        a = sub.loc[int(r.row_id)]                                # ответ сплита — SMILES его первой строки
        recs.append(dict(key=k, source=src, split_mid=r.molecule_id, rows=rows, n_spec=len(rows), has_mh=MH in add,
                         has_na=NA in add, polarity="pos" if pol == {1} else "neg" if pol == {-1} else "mixed",
                         true_instrument=";".join(sorted(set(s["instrument_type"].dropna().astype(str)))),
                         smiles=a["normalized_smiles"], ik14=a["inchikey14"],
                         ans_ok=not isinstance(r.answer, str) or r.answer == a["normalized_smiles"],
                         ik14s=sorted(ik14s.get(k, set())), smis=smis.get(k, []), formula=formula.get(k),
                         n_other=int(n_other.get(k, 0))))
    mol = pd.DataFrame(recs).set_index("key", drop=False)
    mol.index.name = None
    mol["nomhna"] = ~mol["has_mh"] & ~mol["has_na"]
    multi = (np.zeros(len(mol), bool) if cfg.multi_frag
             else mol["smiles"].astype(str).str.contains(".", regex=False).to_numpy())
    pid = pd.DataFrame([(i, k) for k, iks in zip(mol["key"], mol["ik14s"]) for i in {k, *iks}], columns=["id", "key"])
    shared = set(pid.loc[pid["id"].duplicated(keep=False), "key"])
    stats = dict(by_source={s: int((mol["source"] == s).sum()) for s in SOURCES if s in splits},
                 split_queries=len(q), dup_keys=dup, answer_mismatch=int((~mol["ans_ok"]).sum()),
                 multi_frag=int(multi.sum()), shared_ids=len(shared))
    mol = mol[~multi & ~mol["key"].isin(shared).to_numpy()]
    log("кандидаты:", stats)
    return mol, stats


def ids_of(mol: pd.DataFrame) -> dict:
    """ids(K) = {K} ∪ IK14 строк train с ключом K (до v14 — флаги пулов кандидатов)."""
    return {k: {k} | set(iks) for k, iks in zip(mol["key"], mol["ik14s"])}


def full_ids(bench: pd.DataFrame) -> dict:
    """ids(K) = {K} ∪ IK14 ∪ v14 (после add_v14)."""
    return {k: {k} | set(iks) | set(v) for k, iks, v in zip(bench["key"], bench["ik14s"], bench["v14s"])}


def flag_pools(mol: pd.DataFrame, P: dict) -> pd.DataFrame:
    ids = ids_of(mol)
    hit = lambda S: [bool(ids[k] & S) for k in mol["key"]]
    mol = mol.copy()
    mol["in_msg"] = hit(P["msg"])
    for c in ("coco_static", "coco_e2", "coco_v2", "bio", "lit"):
        mol[f"in_{c}"] = hit(P[c])
    mol["in_coconut"] = mol["in_coco_static"] | mol["in_coco_e2"] | mol["in_coco_v2"]
    mol["in_pubchem"] = pd.Series([None] * len(mol), index=mol.index, dtype=object)
    return mol


def flag_variants(mol: pd.DataFrame, keys, P: dict, ident: MetricId, cfg: BenchCfg, seen: set | None = None) -> dict:
    """Флаги COCONUT / bio по метрической идентичности (запись пула под другим ключом: таутомер, стерео, протомер) у
    молекул keys (кандидаты 2b, молекулы 2 вне COCONUT); seen — уже проверенные. → {таблица: молекул с новым флагом}."""
    n = Counter()
    for k in keys:
        if seen is not None and k in seen:
            continue
        r = mol.loc[k]
        hits = identity_hits(ident, P["tables"], VARIANT_FLAGS, r["smis"], lambda r=r: tkeys(r, ident), r["formula"],
                             cfg.mask_ppm, coco_only=True)
        for name in hits:
            if not mol.at[k, VARIANT_FLAGS[name]]:
                n[name] += 1
                mol.at[k, VARIANT_FLAGS[name]] = True
        mol.at[k, "in_coconut"] = any(bool(mol.at[k, c]) for c in ("in_coco_static", "in_coco_e2", "in_coco_v2"))
        if seen is not None:
            seen.add(k)
    return dict(n)


def flag_pubchem(mol: pd.DataFrame, keys, tier: PCTier | None, cfg: BenchCfg, acc: dict,
                 ident: MetricId | None = None) -> None:
    """in_pubchem у молекул keys (уже проверенные — мимо); acc — счётчики цены."""
    if tier is None:
        return
    ids = ids_of(mol.loc[list(keys)]) if len(keys) else {}
    for k in keys:
        if not pd.isna(mol.at[k, "in_pubchem"]) or not isinstance(mol.at[k, "formula"], str):
            continue
        t0 = time.time()
        r = mol.loc[k]
        res = pc_lookup(tier, ids[k], r["formula"], cfg.pc_ppm, ident, r["smis"],
                        (lambda r=r: tkeys(r, ident)) if ident is not None else None)
        mol.at[k, "in_pubchem"] = bool(res["hit"])
        acc.setdefault("windows", []).append(res["n_window"])
        acc["n_gate"] = acc.get("n_gate", 0) + res["n_gate"]
        acc["seconds"] = acc.get("seconds", 0.0) + time.time() - t0


def eligible(mol: pd.DataFrame, c: str, cfg: BenchCfg) -> np.ndarray:
    src = mol["source"].isin(cfg.sources.get(c, [])).to_numpy()
    msg, coco, bio = (mol[x].to_numpy(bool) for x in ("in_msg", "in_coconut", "in_bio"))
    pc = np.array([_yes(v) for v in mol["in_pubchem"]], bool)
    if c == "1":
        return src & (mol["source"] == "npx").to_numpy() & (mol["n_other"].to_numpy() >= cfg.c1_min_other)
    if c == "2":
        return src & ~msg & (coco | bio)
    if c == "2b":
        return src & ~msg & pc & ((~coco & ~bio) | cfg.c2b_masked)
    if c == "3":
        return src
    raise ValueError(c)


def queue(cand: pd.DataFrame, c: str, cfg: BenchCfg) -> np.ndarray:
    """Очередь класса (позиции cand): предпочтённые источники; в классе 3 — вне MSG, вне COCONUT/bio, вне PubChem/lit;
    ≥ min_spec спектров; затем случайно — хэш (seed, класс, ключ): снятая молекула порядок остальных не меняет."""
    z = np.zeros(len(cand), bool)
    c3 = c == "3"
    pref = ~cand["source"].isin(cfg.prefer.get(c, [])).to_numpy()
    msg = cand["in_msg"].to_numpy(bool) if (c3 and cfg.c3_avoid_msg) else z
    pool = cand["in_coconut"].to_numpy(bool) | cand["in_bio"].to_numpy(bool) if c3 else z
    lit = cand["in_lit"].to_numpy(bool) if c3 and "in_lit" in cand else z
    pc = np.array([_yes(v) for v in cand["in_pubchem"]], bool) | lit if c3 else z
    if c == "2b":                   # 2b: естественные (вне COCONUT/bio) — вперёд маскированных
        pool = cand["in_coconut"].to_numpy(bool) | cand["in_bio"].to_numpy(bool)
    few = (cand["source"] != "npx").to_numpy() & (cand["n_spec"].to_numpy() < cfg.min_spec)
    rnd = np.array([_seed_of("queue", cfg.seed, c, k) for k in cand.index], np.float64)
    return np.lexsort((rnd, few, pc, pool, msg, pref))


def pick(cand: pd.DataFrame, n: int, q_nomh: int, q_nomhna: int, order: np.ndarray) -> list:
    """n молекул из очереди со стратами: A — без [M+H]+ и [M+Na]+ (до q_nomhna), B — без [M+H]+ с [M+Na]+ (до
    q_nomh − A; не хватает — ещё A), C — с [M+H]+; не хватает C — остаток очереди A/B."""
    idx = cand.index.to_numpy()[order]
    a = cand["nomhna"].to_numpy(bool)[order]
    mh = cand["has_mh"].to_numpy(bool)[order]
    A, B, C = np.flatnonzero(a), np.flatnonzero(~a & ~mh), np.flatnonzero(mh)
    n = min(n, len(idx))
    ta = min(q_nomhna, len(A), n)
    tb = min(max(0, q_nomh - ta), len(B), n - ta)
    ta += min(max(0, q_nomh - ta - tb), len(A) - ta, n - ta - tb)
    take = np.zeros(len(idx), bool)
    take[A[:ta]] = take[B[:tb]] = True
    take[C[:min(n - ta - tb, len(C))]] = True
    rest = np.flatnonzero(~take)
    take[rest[:n - int(take.sum())]] = True
    return list(idx[take])


def select(mol: pd.DataFrame, cfg: BenchCfg, quiet: bool = False) -> tuple[pd.Series, dict]:
    """Классы по cfg.order; квоты страт пропорциональны целям, недобор/перебор переносится дальше."""
    cls = pd.Series([None] * len(mol), index=mol.index, dtype=object)
    main = [c for c in cfg.order if cfg.targets.get(c, 0) > 0]
    N = sum(cfg.targets[c] for c in main) or 1
    carry_h = carry_a = 0.0
    st = {}
    for c in main:
        n = int(cfg.targets[c])
        cand = mol[cls.isna().to_numpy() & eligible(mol, c, cfg)]
        q_a = max(0, int(round(cfg.min_nomhna * n / N + carry_a)))
        q_h = max(q_a, int(round((1 - cfg.f_mh) * n + carry_h)))
        got = pick(cand, n, min(q_h, n), min(q_a, n), queue(cand, c, cfg))
        cls[got] = c
        g = mol.loc[got]
        g_a, g_h = int(g["nomhna"].sum()), int((~g["has_mh"]).sum())
        carry_a, carry_h = q_a - g_a, q_h - g_h
        st[c] = dict(target=n, eligible=int(len(cand)), got=len(got), shortfall=n - len(got), q_nomh=q_h,
                     q_nomhna=q_a, got_nomh=g_h, got_nomhna=g_a,
                     by_source={s: int(v) for s, v in Counter(g["source"]).items()})
        if not quiet:
            log(f"класс {c}: цель {n}, пригодных {len(cand)}, взято {len(got)} (без [M+H]+ {g_h}, "
                f"без [M+H]+/[M+Na]+ {g_a})", st[c]["by_source"])
    return cls, st


def select_enveda(mol: pd.DataFrame, cls: pd.Series, cfg: BenchCfg, tier, acc: dict,
                  ident: MetricId | None = None) -> dict:
    """Страт синтетики enveda (вес w_enveda): n_enveda свободных по хэшу (seed, ключ); класс 2 → 2b → 3 по
    пригодности."""
    free = mol[(mol["source"] == "enveda").to_numpy() & cls.isna().to_numpy()]
    if cfg.n_enveda <= 0 or not len(free):
        return {}
    keys = sorted(free.index, key=lambda k: _seed_of("enveda", cfg.seed, k))[:cfg.n_enveda]
    flag_pubchem(mol, keys, tier, cfg, acc, ident)
    sub = mol.loc[keys]
    anysrc = BenchCfg(**{**asdict(cfg), "sources": {c: list(SOURCES) for c in CLASSES}})
    e2, e2b = eligible(sub, "2", anysrc), eligible(sub, "2b", anysrc)
    for k, a, b in zip(keys, e2, e2b):
        cls[k] = "2" if a else "2b" if b else "3"
    return {c: int(v) for c, v in Counter(cls[keys]).items()}


def add_v14(bench: pd.DataFrame, ident: MetricId) -> None:
    """v14s — ключи v14 SMILES строк train молекулы; v14 — ключ v14 SMILES ответа (bench_answers.csv: metric_key; не
    разбирается — K)."""
    bench["v14s"] = [sorted(_strs(ident.key(s) for s in smis)) for smis in bench["smis"]]
    bench["v14"] = [ident.key(s) or k for s, k in zip(bench["smiles"], bench["key"])]


def id_conflicts(bench: pd.DataFrame, cfg: BenchCfg) -> dict:
    """Общий id (с v14) у двух отобранных молекул: остаётся ранняя по порядку классов (enveda — после), при равенстве —
    по ключу; прочие снимаются (причина ids)."""
    rank = {c: i for i, c in enumerate(cfg.order)}
    ids = full_ids(bench)
    taken, out = set(), {}
    for k in sorted(bench.index, key=lambda k: (bench.at[k, "source"] == "enveda", rank.get(bench.at[k, "cls"], 9), k)):
        if ids[k] & taken:
            out[k] = "ids"
        else:
            taken |= ids[k]
    return out


# ------------------------------------------------------------------------------------------------ маски
def mask_levels(bench: pd.DataFrame, cfg: BenchCfg) -> pd.Series:
    """Уровень маски молекулы: c2b, c3, v2 (класс 2 вне COCONUT, если cfg.v2_mask) или None."""
    lev = ["c2b" if c == "2b" else "c3" if c == "3" else "v2" if c == "2" and not co and cfg.v2_mask else None
           for c, co in zip(bench["cls"], bench["in_coconut"].to_numpy(bool))]
    return pd.Series(lev, index=bench.index, dtype=object)


def mol_mask(r: pd.Series, lev: str, P: dict, ident: MetricId, ppm: float) -> tuple[set, Counter]:
    """Ключи маски молекулы уровня lev: ids (K, IK14, v14) + IK14 записей coconut.parquet с её ключом метрики (не v2) +
    родные ключи записей пулов SCAN[lev] той же метрической идентичности + ключи строк пула v2, связанных со всем этим
    через train_sid. → (ключи, счётчики добавленного по источникам)."""
    tk = {r["key"], *r["v14s"]}
    m = {r["key"], *r["ik14s"], *r["v14s"]}
    st = Counter(ids=len(m))
    co = P.get("coconut")
    if lev != "v2" and co is not None:
        add = _strs(co.loc[co["metric_key"].isin(tk), "inchikey14"]) - m
        st["coconut_ik14"] += len(add)
        m |= add
    for name, idx in identity_hits(ident, P["tables"], SCAN[lev], r["smis"], tk, r["formula"], ppm).items():
        add = P["tables"][name].native(idx) - m
        st[f"scan_{name}"] += len(add)
        m |= add
    add = v2_linked(P, m) - m
    st["v2_sid"] += len(add)
    return m | add, st


def build_masks(bench: pd.DataFrame, P: dict, ident: MetricId, cfg: BenchCfg, cache: dict | None = None
                ) -> tuple[dict, dict, dict]:
    """Маски уровней (c2b, c3 и, если cfg.v2_mask, v2) → (маски, ключи маски по молекулам, счётчики); cache — mol_mask
    по (уровень, ключ) между раундами."""
    cache = {} if cache is None else cache
    lev = mask_levels(bench, cfg)
    out, contrib, st = {}, {}, {}
    for L in MASK_LEVELS:
        if L == "v2" and not cfg.v2_mask:
            continue
        keys = list(bench.index[(lev == L).to_numpy()])
        m, agg = set(), Counter()
        for k in keys:
            if (L, k) not in cache:
                cache[(L, k)] = mol_mask(bench.loc[k], L, P, ident, cfg.mask_ppm)
            contrib[k], c = cache[(L, k)]
            m |= contrib[k]
            agg.update(c)
        out[L] = sorted(_strs(m))
        st[L] = dict(molecules=len(keys), total=len(out[L]), **dict(agg))
    return out, contrib, st


def protected(bench: pd.DataFrame, P: dict, cfg: BenchCfg) -> dict:
    """Чего маска уровня задевать не должна: ids и ключи строк пула v2 (через train_sid) молекул, которых уровень не
    маскирует: c2b — классов 1 и 2; c3 — ещё 2b; v2 — классов 1 и 2 вне маски v2."""
    lev = mask_levels(bench, cfg).to_numpy(object)
    ids = full_ids(bench)
    cls = bench["cls"].to_numpy(object)
    c12 = np.isin(cls, ["1", "2"])

    def u(sel):
        return set().union(*(ids[k] | v2_linked(P, ids[k]) for k in bench.index[sel])) if sel.any() else set()
    return dict(c2b=u(c12), c3=u(c12 | (cls == "2b")), v2=u(c12 & (lev != "v2")))


def mask_conflicts(bench: pd.DataFrame, contrib: dict, P: dict, cfg: BenchCfg) -> dict:
    """Маска молекулы задевает молекулу, которую её уровень не маскирует → снимается маскируемая (причина mask)."""
    prot, lev = protected(bench, P, cfg), mask_levels(bench, cfg)
    return {k: "mask" for k, m in contrib.items() if m & prot[lev[k]]}


def check_masks(bench: pd.DataFrame, mask: dict, P: dict, ident: MetricId, cfg: BenchCfg) -> dict:
    """Контракт масок по данным кернела: (1) маска уровня не задевает ids и ключи пула v2 молекул, которых уровень не
    маскирует (protected); (2) ids молекул уровня (K, IK14, v14) — в маске; (3) записанная маска сверяется с самими
    пулами по метрической идентичности (окно ±mask_ppm): родной ключ каждой записи пулов SCAN[уровень] с ключом v14
    молекулы — в маске (запись под чужим ключом — таутомер, стерео, протомер — ловится, даже если сборка её упустила);
    (4) молекулы 2b — не в COCONUT/bio (при c2b_masked их записи там проверяет (3): маска c2b). Нарушение —
    AssertionError. → записи пулов той же идентичности по уровням и таблицам (сверено)."""
    lev, prot, ids = mask_levels(bench, cfg), protected(bench, P, cfg), full_ids(bench)
    for L, v in mask.items():
        bad = sorted(set(v) & prot[L])
        assert not bad, f"{L}: маска задевает молекулы, которых уровень не маскирует: {bad[:5]}"
    b2 = bench[bench["cls"] == "2b"]
    assert cfg.c2b_masked or not (b2["in_coconut"].any() or b2["in_bio"].any()), "молекула 2b в COCONUT/bio"
    rep = {}
    for L, v in mask.items():
        M = set(v)
        keys = list(bench.index[(lev == L).to_numpy()])
        miss = [k for k in keys if not ids[k] <= M]
        assert not miss, f"{L}: ids молекул не в маске: {miss[:5]}"
        seen, leak = Counter(), Counter()
        for k in keys:
            r = bench.loc[k]
            for name, idx in identity_hits(ident, P["tables"], SCAN[L], r["smis"], {k, *r["v14s"]}, r["formula"],
                                           cfg.mask_ppm).items():
                seen[name] += len(idx)
                leak[name] += len(P["tables"][name].native(idx) - M)
        bad = {n: x for n, x in leak.items() if x}
        assert not bad, f"{L}: записи пулов той же метрической идентичности вне маски: {bad}"
        rep[L] = dict(molecules=len(keys), same_identity=dict(seen),
                      tables=sorted(t for t in SCAN[L] if t in P["tables"]), ppm=cfg.mask_ppm)
    return rep


# ------------------------------------------------------------------------------------------------ удаление
def _largest_fragment(smi: str) -> tuple[str, tuple] | None:
    """Крупнейший (по тяжёлым атомам) фрагмент SMILES из нескольких фрагментов → (его SMILES, состав тяжёлых атомов)."""
    r = _rdkit()
    mol = r["Chem"].MolFromSmiles(smi)
    if mol is None:
        return None
    f = max(r["Chem"].GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
    h = _heavy(r["formula"](f))
    return (r["Chem"].MolToSmiles(f), h) if h is not None else None


def train_index(meta: pd.DataFrame) -> dict:
    """Уникальные пары (SMILES, IK14) строк train по составу тяжёлых атомов формулы: {состав: [(SMILES, IK14)]} — для
    удаления по метрической идентичности (train_identity). Соль (SMILES из нескольких фрагментов) — ещё и под составом
    крупнейшего фрагмента с его SMILES: её спектры — спектры родителя (запас к ключу Engine 1 train_structs.key)."""
    c = {x: meta[x].cat.codes.to_numpy() for x in ("normalized_smiles", "inchikey14", "molecular_formula")}
    u = pd.DataFrame(c).drop_duplicates()
    u = u[(u["normalized_smiles"] >= 0) & (u["inchikey14"] >= 0)]
    cats = {x: np.asarray(meta[x].cat.categories, dtype=object) for x in c}
    heavy = [_heavy(f) if isinstance(f, str) else None for f in cats["molecular_formula"]]
    out = {}
    for s, i, f in zip(u["normalized_smiles"], u["inchikey14"], u["molecular_formula"]):
        smi, ik = cats["normalized_smiles"][s], cats["inchikey14"][i]
        h = heavy[f] if f >= 0 else None
        if h is not None:
            out.setdefault(h, []).append((smi, ik))
        lf = _largest_fragment(smi) if isinstance(smi, str) and "." in smi else None
        if lf is not None:
            out.setdefault(lf[1], []).append((lf[0], ik))
    return out


def train_identity(bench: pd.DataFrame, tix: dict, ident: MetricId, cache: dict | None = None) -> dict:
    """IK14 структур train той же метрической идентичности, что молекула: тот же состав тяжёлых атомов (tix) → тот же
    граф → ключ v14 ∈ {K} ∪ v14 (стереоформы и таутомеры с другим ключом structures.parquet, посчитанным до v14, и
    другим IK14). → {ключ: IK14}; cache — между раундами."""
    cache = {} if cache is None else cache
    for k, smis, v, f in zip(bench["key"], bench["smis"], bench["v14s"], bench["formula"]):
        if k not in cache:
            tg, h = {ident.graph(s) for s in smis} - {None}, _heavy(f) if isinstance(f, str) else None
            tk = {k, *v}
            cache[k] = {i for s, i in tix.get(h, ()) if ident.graph(s) in tg and ident.key(s) in tk} if tg else set()
    return {k: cache[k] for k in bench["key"]}


def drop_groups(meta: pd.DataFrame, bench: pd.DataFrame, ts: pd.DataFrame | None = None,
                stk: pd.DataFrame | None = None, same: dict | None = None) -> dict:
    """Множества удаления двух групп молекул: g — классы 2/2b/3 (all), c1 — класс 1 (by_lib). keys — ключи метрики;
    iks — IK14 строк train и stk (structures.parquet) с этими ключами; ident — IK14 структур train той же метрической
    идентичности (same — train_identity); e1 — IK14 структур train (ts — train_structs.parquet) с ключом Engine 1
    (крупнейший фрагмент без заряда и стерео → таутомер: ключ v14 родителя) из ключей молекулы, её v14 и ключей Engine 1
    её IK14 — соли, заряженные и стереоформы; twins — сами ключи K и v14."""
    ik = meta["inchikey14"]
    e1k = dict(zip(ts["inchikey14"], ts["key"])) if ts is not None and "key" in ts else None
    out = {}
    for g, sel in (("g", bench["cls"] != "1"), ("c1", bench["cls"] == "1")):
        b = bench[sel.to_numpy()]
        keys = set(b["key"])
        idt = set().union(*(same.get(k, set()) for k in keys)) if same and keys else set()
        iks = _strs(ik[cat_isin(meta["key"], keys)].astype(object))
        if stk is not None:
            iks |= _strs(stk.loc[stk["metric_key"].isin(keys), "inchikey14"])
        twins = keys | {v for vs in b["v14s"] for v in vs}
        e1 = set()
        if e1k is not None:
            look = twins | {e1k[i] for i in iks | {i for x in b["ik14s"] for i in x} if i in e1k}
            e1 = _strs(ts.loc[ts["key"].isin(_strs(look)), "inchikey14"])
        out[g] = dict(keys=keys, iks=iks, ident=idt, e1=e1, twins=twins)
    return out


def drop_lists(meta: pd.DataFrame, bench: pd.DataFrame, ts: pd.DataFrame | None = None,
               stk: pd.DataFrame | None = None, same: dict | None = None) -> tuple[dict, dict]:
    """all — IK14 молекул классов 2/2b/3 (drop_groups: по ключу метрики, по метрической идентичности, по ключу
    Engine 1, сами K и v14); by_lib — те же множества класса 1, только IK14 строк enveda-np-examples. → (списки K1,
    счётчики состава all)."""
    G = drop_groups(meta, bench, ts, stk, same)
    g, c1 = G["g"], G["c1"]
    allk = g["iks"] | g["ident"] | g["e1"] | g["twins"] | _strs(bench.loc[bench["cls"] != "1", "ik14"])
    lib = cat_isin(meta["ingest_lib"], [LIB_NPX])
    ik = meta["inchikey14"]
    lib_iks = _strs(ik[lib].astype(object))
    by1 = (_strs(ik[lib & cat_isin(meta["key"], c1["keys"])].astype(object))
           | ((c1["ident"] | c1["e1"] | c1["twins"]) & lib_iks))
    st = dict(n_all=len(allk), all_metric=len(g["iks"]), all_ident=len(g["ident"] - g["iks"]),
              all_e1=len(g["e1"] - g["iks"] - g["ident"]), all_twins=len(g["twins"] - g["iks"] - g["ident"] - g["e1"]),
              e1_keys=ts is not None and "key" in ts, ident_scan=same is not None)
    return {"all": sorted(allk), "by_lib": {LIB_NPX: sorted(by1)} if c1["keys"] else {}}, st


def kept_rows(meta: pd.DataFrame, drop: dict) -> np.ndarray:
    """Правило фильтра train контракта K1 (его повторяет режим --bench сборщика E006)."""
    gone = cat_isin(meta["inchikey14"], drop["all"])
    for lib, iks in drop["by_lib"].items():
        gone |= cat_isin(meta["ingest_lib"], [lib]) & cat_isin(meta["inchikey14"], iks)
    return ~gone


def check_drop(meta: pd.DataFrame, bench: pd.DataFrame, drop: dict, cfg: BenchCfg, ts: pd.DataFrame | None = None,
               stk: pd.DataFrame | None = None, same: dict | None = None) -> tuple[list, dict]:
    """Правило K1 на train: не осталось строк молекул 2/2b/3 (ключ метрики, IK14 из all, метрическая идентичность, ключ
    Engine 1, сырой IK14 = K / v14) и строк np-examples класса 1 (те же множества). → (ключи класса 1, у которых не
    осталось ≥ c1_min_other строк других библиотек — снимаются; счётчики удаления)."""
    G = drop_groups(meta, bench, ts, stk, same)
    g, c1 = G["g"], G["c1"]
    keep = kept_rows(meta, drop)
    key, ik = meta["key"], meta["inchikey14"]
    lib = cat_isin(meta["ingest_lib"], [LIB_NPX])
    left = dict(metric=int((keep & cat_isin(key, g["keys"])).sum()), all=int((keep & cat_isin(ik, drop["all"])).sum()),
                ident=int((keep & cat_isin(ik, g["ident"])).sum()), e1=int((keep & cat_isin(ik, g["e1"])).sum()),
                twins=int((keep & cat_isin(ik, g["twins"])).sum()),
                c1_npx=int((keep & lib & (cat_isin(key, c1["keys"])
                                          | cat_isin(ik, c1["ident"] | c1["e1"] | c1["twins"]))).sum()))
    assert not any(left.values()), f"после удаления остались строки молекул бенчмарка: {left}"
    c1k = sorted(c1["keys"])
    other = ~lib & cat_isin(key, c1k)
    kc = pd.Series(cat_at(key, np.flatnonzero(keep & other))).value_counts() if c1k else pd.Series(dtype=int)
    starved = [k for k in c1k if int(kc.get(k, 0)) < cfg.c1_min_other]
    removed = ~keep
    stats = dict(rows=len(meta), removed=int(removed.sum()),
                 removed_by_lib=int((removed & ~cat_isin(ik, drop["all"])).sum()),
                 collateral=int((removed & ~cat_isin(key, set(bench["key"]))).sum()),
                 c1_other_rows_lost=int((removed & other).sum()),
                 n_by_lib={k: len(v) for k, v in drop["by_lib"].items()})
    return starved, stats


# ------------------------------------------------------------------------------------------------ тест
def read_rows(path, row_ids: np.ndarray, columns: list) -> pd.DataFrame:
    """Строки train по номерам (как casmi.io.read_rows); индекс = row_id."""
    row_ids = np.sort(np.asarray(row_ids, dtype=np.int64))
    pf = pq.ParquetFile(path)
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    parts = []
    for rg in range(pf.num_row_groups):
        sel = row_ids[(row_ids >= starts[rg]) & (row_ids < starts[rg + 1])]
        if len(sel):
            df = pf.read_row_group(rg, columns=columns).take(pa.array(sel - starts[rg])).to_pandas()
            df.index = sel
            parts.append(df)
    out = pd.concat(parts) if parts else pd.DataFrame(columns=columns)
    out.index.name = "row_id"
    return out


def electron_check(df: pd.DataFrame, min_rows: int) -> dict:
    """Исправлены ли уже m/z строк df (кандидаты сдвига): строки [M+H]+ с нейтральной формулой, d = precursor_mz −
    (M + PROTON); МНК d = a·M + b по строкам с |d| < 20 ppm, один отсев остатков > 3σ (MAD). Ошибка калибровки прибора
    пропорциональна массе (ppm) и уходит в a, масса электрона — в b: b > ELECTRON / 2 — m/z не исправлены (сдвиг
    нужен), иначе уже исправлены. uncorrected = None — строк меньше min_rows."""
    f = df["molecular_formula"].astype(str).to_numpy() if "molecular_formula" in df else np.full(len(df), "")
    M = np.full(len(df), np.nan)
    for i in np.flatnonzero((df["adduct"].astype(str) == MH).to_numpy()):
        try:
            M[i] = formula_mass(f[i]) if _charge(f[i]) == 0 else np.nan
        except (ValueError, KeyError):
            pass
    d = df["precursor_mz"].to_numpy(np.float64) - (M + PROTON)
    ok = np.isfinite(d) & (np.abs(d) < 20e-6 * np.where(np.isfinite(M), M, 0))
    x, y = M[ok], d[ok]
    out = dict(rows=int(len(x)), slope_ppm=None, intercept_da=None, uncorrected=None)
    if len(x) < max(min_rows, 3):
        return out
    for _ in range(2):
        A = np.c_[x, np.ones_like(x)]
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ np.array([a, b])
        s = 1.4826 * float(np.median(np.abs(res - np.median(res))))
        keep = np.abs(res) <= 3 * s if s > 0 else np.ones(len(res), bool)
        if keep.all() or keep.sum() < max(min_rows, 3):
            break
        x, y = x[keep], y[keep]
    out.update(rows=int(len(x)), slope_ppm=round(float(a) * 1e6, 3), intercept_da=float(b),
               uncorrected=bool(b > ELECTRON / 2))
    return out


def build_test(train, test_schema: pa.Schema, bench: pd.DataFrame, cfg: BenchCfg) -> tuple[pa.Table, dict]:
    """Строки запросов → таблица со схемой test.parquet: id, instrument_type = timsTOF, сдвиг −ELECTRON у положительных
    строк cfg.shift_libs (cfg.shift: on / off / auto — по electron_check, при нехватке строк — сдвиг)."""
    schema = test_schema.remove_metadata()
    want = [f.name for f in schema if f.name not in ("molecule_id", "spectrum_id")]
    have = set(pq.read_schema(train).names)
    cols = [c for c in want if c in have]
    extra = [c for c in ("ingest_lib", "ionization_mode", "adduct", "molecular_formula") if c in have and c not in cols]
    rid = np.concatenate([np.asarray(r, np.int64) for r in bench["rows"]])
    owner = np.repeat(bench["key"].to_numpy(object), [len(r) for r in bench["rows"]])
    assert len(set(rid.tolist())) == len(rid), "строка train в запросах двух молекул"
    df = read_rows(train, rid, cols + extra).loc[rid]
    pos = _polarity(df["ionization_mode"].to_numpy() if "ionization_mode" in df else np.full(len(df), None),
                    df["adduct"].to_numpy()) > 0
    cand = pos & df["ingest_lib"].astype(str).isin(list(cfg.shift_libs)).to_numpy()
    chk = electron_check(df[cand], cfg.shift_min_rows) if "precursor_mz" in df else dict(uncorrected=None)
    do = {"on": True, "off": False}.get(cfg.shift, True if chk["uncorrected"] is None else chk["uncorrected"])
    sh = cand & do
    log(f"сдвиг −e ({cfg.shift}): оценка {chk} → {'сдвиг' if do else 'без сдвига'}, строк {int(sh.sum())}")
    if "precursor_mz" in df:
        df["precursor_mz"] = df["precursor_mz"].to_numpy(np.float64) - np.where(sh, ELECTRON, 0.0)
    if "ms2_mzs" in df:
        df["ms2_mzs"] = [np.asarray(v, np.float64) - ELECTRON if s else v for v, s in zip(df["ms2_mzs"], sh)]
    if "instrument_type" in df:
        df["instrument_type"] = TIMSTOF
    seed = cfg.seed
    df["molecule_id"] = [mol_id(k, seed) for k in owner]
    df["spectrum_id"] = [spec_id(k, r, seed) for k, r in zip(owner, rid)]
    missing = [c for c in want if c not in df.columns]
    for c in missing:
        df[c] = None
    df["_r"] = rid
    df = df.sort_values(["molecule_id", "_r"], kind="stable")
    t = pa.Table.from_pandas(df[[f.name for f in schema]].reset_index(drop=True), schema=schema, preserve_index=False)
    st = dict(spectra=len(df), shifted=int(sh.sum()), shift_da=ELECTRON, shift_libs=list(cfg.shift_libs),
              shift_check=dict(chk, mode=cfg.shift, applied=bool(do), candidates=int(cand.sum())),
              missing_columns=missing)
    return t, st


# ------------------------------------------------------------------------------------------------ выход
def answers_frame(bench: pd.DataFrame, cfg: BenchCfg) -> pd.DataFrame:
    a = pd.DataFrame({"molecule_id": [mol_id(k, cfg.seed) for k in bench["key"]], "smiles": bench["smiles"].to_numpy(),
                      "metric_key": bench["v14"].to_numpy(), "ik14": bench["ik14"].to_numpy(),
                      "cls": bench["cls"].to_numpy(), "source_split": bench["source"].to_numpy(),
                      "true_instrument": bench["true_instrument"].to_numpy(), "polarity": bench["polarity"].to_numpy(),
                      "n_spectra": bench["n_spec"].to_numpy(np.int64), "in_msg": bench["in_msg"].to_numpy(bool),
                      "in_coconut": bench["in_coconut"].to_numpy(bool), "in_bio": bench["in_bio"].to_numpy(bool),
                      "in_pubchem": bench["in_pubchem"].to_numpy(object),
                      "weight": np.where(bench["source"] == "enveda", cfg.w_enveda, 1.0)})
    return a.sort_values("molecule_id", kind="stable").reset_index(drop=True)[ANSWER_COLS]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def counts(bench: pd.DataFrame, test: pd.DataFrame) -> dict:
    cls_src = {c: {s: int(v) for s, v in Counter(bench.loc[bench["cls"] == c, "source"]).items()} for c in CLASSES}
    test = test.assign(adduct=test["adduct"].astype(str))
    by_mol = [set(g) for _, g in test.groupby("molecule_id")["adduct"]]
    return dict(molecules=len(bench), spectra=len(test), cls={c: int((bench["cls"] == c).sum()) for c in CLASSES},
                source={s: int(v) for s, v in Counter(bench["source"]).items()}, cls_source=cls_src,
                polarity={p: int(v) for p, v in Counter(bench["polarity"]).items()},
                adduct_spectra={a: int(v) for a, v in test["adduct"].value_counts().items()},
                adduct_molecules={a: int(sum(a in t for t in by_mol)) for a in sorted(set(test["adduct"]))},
                true_instrument={i: int(v) for i, v in Counter(bench["true_instrument"]).items()},
                mh_share=round(float(bench["has_mh"].mean()), 4) if len(bench) else None,
                no_mh=int((~bench["has_mh"]).sum()), no_mh_na=int(bench["nomhna"].sum()),
                spectra_per_molecule=dict(mean=round(len(test) / max(1, len(bench)), 3),
                                          max=int(bench["n_spec"].max()) if len(bench) else 0))


def pool_cover(bench: pd.DataFrame, cfg: BenchCfg) -> dict:
    """Покрытие пулов по классам; coco_all — во всех копиях COCONUT (OURS и Engine 2), v2_mask — в маске v2."""
    cols = ["in_msg", "in_coconut", "in_coco_static", "in_coco_e2", "in_coco_v2", "in_bio", "in_lit"]
    lev = mask_levels(bench, cfg)
    out = {}
    for c in CLASSES:
        sel = (bench["cls"] == c).to_numpy()
        b = bench[sel]
        out[c] = {x: int(b[x].sum()) for x in cols}
        out[c]["coco_all"] = int((b["in_coco_static"] & b["in_coco_e2"]).sum())
        out[c]["v2_mask"] = int((lev[sel] == "v2").sum())
        out[c]["in_pubchem"] = int(sum(_yes(v) for v in b["in_pubchem"]))
        out[c]["pubchem_unknown"] = int(sum(pd.isna(v) for v in b["in_pubchem"]))
    return out


def write_outputs(out: Path, test: pa.Table, answers: pd.DataFrame, drop: dict, mask: dict, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(test, out / "bench_test.parquet")
    answers[["molecule_id"]].assign(smiles="CCO").to_csv(out / "bench_sample_submission.csv", index=False)
    answers.to_csv(out / "bench_answers.csv", index=False)
    (out / "bench_drop.json").write_text(json.dumps(drop))
    (out / "bench_mask.json").write_text(json.dumps(mask))
    (out / "bench_info.json").write_text(json.dumps(_jsonable(info), indent=1, ensure_ascii=False))


def verify_outputs(out, test_path=None) -> dict:
    """Контракт K1 по файлам на диске (кернел зовёт после main; тесты — тоже)."""
    out = Path(out)
    miss = [f for f in OUT_FILES if not (out / f).exists()]
    assert not miss, f"нет файлов {miss}"
    t = pq.read_table(out / "bench_test.parquet")
    if test_path is not None:
        ref = pq.read_schema(test_path).remove_metadata()
        assert t.schema.remove_metadata().equals(ref), f"схема bench_test ≠ test.parquet:\n{t.schema}\n---\n{ref}"
    te = t.select(["molecule_id", "spectrum_id"] + (["instrument_type"] if "instrument_type" in t.schema.names
                                                     else [])).to_pandas()
    assert te["spectrum_id"].is_unique, "повтор spectrum_id"
    assert all(MID_RE.fullmatch(str(m)) for m in te["molecule_id"]), "molecule_id не вида b_ + 8 hex"
    if "instrument_type" in te:
        assert (te["instrument_type"] == TIMSTOF).all(), "instrument_type ≠ timsTOF"
    a = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str, "molecule_id": str})
    s = pd.read_csv(out / "bench_sample_submission.csv", dtype=str)
    assert list(a.columns) == ANSWER_COLS, list(a.columns)
    assert a["molecule_id"].is_unique and a["metric_key"].is_unique, "повтор molecule_id / ключа в ответах"
    assert set(a["molecule_id"]) == set(te["molecule_id"]) == set(s["molecule_id"]), "molecule_id файлов не сходятся"
    assert list(s.columns) == ["molecule_id", "smiles"] and (s["smiles"] == "CCO").all()
    assert set(a["cls"]) <= set(CLASSES) and set(a["source_split"]) <= set(SOURCES)
    n = te.groupby("molecule_id").size()
    assert (n.reindex(a["molecule_id"]).to_numpy() == a["n_spectra"].to_numpy()).all(), "n_spectra ≠ числу спектров"
    drop = json.loads((out / "bench_drop.json").read_text())
    mask = json.loads((out / "bench_mask.json").read_text())
    assert set(drop) == {"all", "by_lib"} and isinstance(drop["all"], list) and isinstance(drop["by_lib"], dict)
    assert {"c2b", "c3"} <= set(mask) <= set(MASK_LEVELS), sorted(mask)
    M2b, M3, Mv2 = set(mask["c2b"]), set(mask["c3"]), set(mask.get("v2", ()))
    assert set(a.loc[a["cls"] == "2b", "metric_key"]) <= M2b and set(a.loc[a["cls"] == "3", "metric_key"]) <= M3
    assert not (set(a.loc[a["cls"].isin(["1", "2"]), "metric_key"]) & (M2b | M3)), "ключ класса 1/2 в маске"
    assert not (set(a.loc[a["cls"] == "1", "metric_key"]) & Mv2), "ключ класса 1 в маске v2"
    gone = a.loc[a["cls"] != "1"]
    assert set(gone["ik14"].dropna()) | set(gone["metric_key"]) <= set(drop["all"]), "IK14 / ключ 2/2b/3 не в all"
    info = json.loads((out / "bench_info.json").read_text())
    return dict(molecules=len(a), spectra=len(te), cls=a["cls"].value_counts().to_dict(), seed=info.get("seed"))


# ------------------------------------------------------------------------------------------------ CLI
def versions() -> dict:
    v = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, pyarrow=pa.__version__,
             official_metric_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest())
    try:
        import rdkit
        v["rdkit"] = rdkit.__version__
    except ImportError:
        v["rdkit"] = None
    return v


def input_digests(a, split_paths: dict) -> dict:
    files = {k: getattr(a, k) for k in ("train", "test", "structures", "msg_keys", "coconut", "coco_meta", "bio_meta",
                                        "lit")}
    for k in ("coco_meta", "bio_meta"):
        if getattr(a, k):
            files[k.replace("_meta", "_mass")] = Path(getattr(a, k)).with_name(
                Path(getattr(a, k)).name.replace("_meta.pkl", "_mass.npy"))
    files.update({f"split_{s}": p for s, p in split_paths.items()})
    if a.v2_pool:
        files.update({f"v2_{f}": Path(a.v2_pool) / f for f in ("pool_meta.parquet", "train_structs.parquet")})
    if a.pc_dir:
        files.update({f"pc_{f}": Path(a.pc_dir) / f for f in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy")})
    return {k: file_digest(v) for k, v in files.items() if v and Path(v).exists()}


def cfg_from_args(a) -> BenchCfg:
    cfg = BenchCfg(seed=a.seed, targets={"1": a.n1, "2": a.n2, "2b": a.n2b, "3": a.n3}, f_mh=a.f_mh,
                   min_nomhna=a.min_nomhna, min_spec=a.min_spec, max_spec=a.max_spec, c3_avoid_msg=not a.c3_any_msg,
                   n_enveda=a.n_enveda, w_enveda=a.w_enveda, min_frac=a.min_frac, pc_ppm=a.pc_ppm, mask_ppm=a.mask_ppm,
                   pc_all=not a.no_pc_all, shift=a.shift, shift_min_rows=a.shift_min_rows,
                   multi_frag=a.allow_multi_frag, v2_mask=not a.no_v2_mask, c2b_masked=not a.c2b_natural_only)
    for p in a.prefer or []:
        c, _, srcs = p.partition("=")
        assert c in CLASSES and srcs, f"--prefer: нужно КЛАСС=источник[,источник]: {p}"
        cfg.prefer[c] = [s for s in srcs.split(",") if s and s != "none"]
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True, help="test.parquet соревнования (схема)")
    ap.add_argument("--split", action="append", required=True,
                    help="ИМЯ=путь к parquet сплита (npx, nph, npo, pcl, enveda)")
    ap.add_argument("--structures", required=True)
    ap.add_argument("--msg-keys", required=True)
    ap.add_argument("--coconut", default=None, help="coconut.parquet (casmi-static)")
    ap.add_argument("--coco-meta", default=None, help="coco_meta.pkl (+ coco_mass.npy рядом)")
    ap.add_argument("--bio-meta", default=None, help="bio_meta.pkl (+ bio_mass.npy рядом)")
    ap.add_argument("--v2-pool", default=None, help="папка pool_meta.parquet + train_structs.parquet")
    ap.add_argument("--lit", default=None, help="lit.parquet (casmi-static)")
    ap.add_argument("--pc-dir", default=None, help="папка pc_mass / pc_off / pc_smiles.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n1", type=int, default=60)
    ap.add_argument("--n2", type=int, default=170)
    ap.add_argument("--n2b", type=int, default=30)
    ap.add_argument("--n3", type=int, default=40)
    ap.add_argument("--n-enveda", type=int, default=0)
    ap.add_argument("--w-enveda", type=float, default=0.0)
    ap.add_argument("--f-mh", type=float, default=0.85)
    ap.add_argument("--min-nomhna", type=int, default=30)
    ap.add_argument("--min-spec", type=int, default=2)
    ap.add_argument("--max-spec", type=int, default=16)
    ap.add_argument("--min-frac", type=float, default=0.5)
    ap.add_argument("--pc-ppm", type=float, default=10.0)
    ap.add_argument("--mask-ppm", type=float, default=30.0, help="окно сверки пулов по метрической идентичности")
    ap.add_argument("--no-pc-all", action="store_true", help="PubChem — только у кандидатов 2b")
    ap.add_argument("--c3-any-msg", action="store_true", help="класс 3 без предпочтения молекул вне MSG")
    ap.add_argument("--prefer", action="append", help="КЛАСС=источник[,источник] (none — без предпочтения)")
    ap.add_argument("--shift", choices=["auto", "on", "off"], default="auto",
                    help="сдвиг −e положительных строк np-examples: auto — по оценке смещения (electron_check)")
    ap.add_argument("--shift-min-rows", type=int, default=30)
    ap.add_argument("--allow-multi-frag", action="store_true", help="ответы из нескольких фрагментов (соли) допустимы")
    ap.add_argument("--no-v2-mask", action="store_true", help="без маски v2 у молекул класса 2 вне COCONUT")
    ap.add_argument("--c2b-natural-only", action="store_true",
                    help="класс 2b — только вне COCONUT/bio (без маскированных записей пулов)")
    return ap


def run(argv=None) -> dict:
    """Весь отбор → файлы K1; → info и рабочие таблицы (bench, пулы, маски, MetricId) для проверок."""
    a = build_parser().parse_args(argv)
    cfg = cfg_from_args(a)
    t0 = time.time()
    splits, split_paths = {}, {}
    for s in a.split:
        name, _, path = s.partition("=")
        assert name in SOURCES and path, f"--split: нужно ИМЯ=путь, имя из {SOURCES}: {s}"
        splits[name], split_paths[name] = read_split(path, name), path
    need = sorted({x for c, n in cfg.targets.items() if n > 0 for x in cfg.sources[c]}
                  | ({"enveda"} if cfg.n_enveda > 0 else set()))
    assert set(need) <= set(splits), f"нет сплитов {sorted(set(need) - set(splits))}"
    meta, meta_st = read_meta(a.train, a.structures)
    stk = pd.read_parquet(a.structures, columns=["metric_key", "inchikey14"]).astype(object)
    mol, cand_st = candidates(meta, splits, cfg, stk)
    P = load_pools(a.msg_keys, a.coconut, a.coco_meta, a.bio_meta, a.v2_pool, a.lit)
    mol = flag_pools(mol, P)
    ident = MetricId()
    tier = PCTier(a.pc_dir) if a.pc_dir else None
    acc = {}
    pre = mol.index[mol["source"].isin(cfg.sources["2b"]) & ~mol["in_msg"]
                    & ((~mol["in_coconut"] & ~mol["in_bio"]) | cfg.c2b_masked)]
    flag_pubchem(mol, list(pre), tier, cfg, acc, ident)
    pc_pre = [k for k in pre if _yes(mol.at[k, "in_pubchem"])]
    seen = set()
    var_st = flag_variants(mol, pc_pre, P, ident, cfg, seen)
    log(f"PubChem: кандидатов 2b {len(pre)}, есть в хранилище {len(pc_pre)} ({acc.get('seconds', 0):.0f}s); "
        f"в COCONUT/bio по метрической идентичности {var_st}")
    tix = train_index(meta)
    excluded, cache, same_cache, rounds = {}, {}, {}, 0
    while True:
        rounds += 1
        assert rounds <= cfg.max_rounds, f"отбор не сошёлся за {cfg.max_rounds} раундов: снято {len(excluded)}"
        free = mol[~mol.index.isin(list(excluded))]
        cls, sel_st = select(free, cfg, quiet=rounds > 1)
        env_st = select_enveda(free, cls, cfg, tier, acc, ident)
        bench = free[cls.notna().to_numpy()].copy()
        bench["cls"] = cls[cls.notna()]
        add_v14(bench, ident)
        new = id_conflicts(bench, cfg)
        if not new:
            c2 = list(bench.index[(bench["cls"] == "2").to_numpy() & ~bench["in_coconut"].to_numpy(bool)])
            var = flag_variants(mol, c2, P, ident, cfg, seen)
            if var:
                var_st = dict(Counter(var_st) + Counter(var))
                for c in list(VARIANT_FLAGS.values()) + ["in_coconut"]:
                    bench[c] = mol.loc[bench.index, c]
            mask, contrib, mask_st = build_masks(bench, P, ident, cfg, cache)
            new = mask_conflicts(bench, contrib, P, cfg)
        if not new:
            same = train_identity(bench, tix, ident, same_cache)
            drop, drop_st = drop_lists(meta, bench, P["v2_ts"], stk, same)
            starved, chk_st = check_drop(meta, bench, drop, cfg, P["v2_ts"], stk, same)
            new = {k: "starved" for k in starved}
        if not new:
            break
        log(f"раунд {rounds}: сняты {new}")
        excluded.update({k: dict(reason=r, cls=bench.at[k, "cls"], source=bench.at[k, "source"])
                         for k, r in new.items()})
    drop_st.update(chk_st)
    log(f"отбор: {rounds} раунд(ов), снято {len(excluded)}", dict(Counter(e["reason"] for e in excluded.values())),
        "| классы:", {c: s["got"] for c, s in sel_st.items()}, "| enveda:", env_st)
    for c, s in sel_st.items():
        s["excluded"] = dict(Counter(e["reason"] for e in excluded.values()
                                     if e["cls"] == c and e["source"] != "enveda"))
        assert s["got"] >= cfg.min_frac * s["target"], (
            f"класс {c}: набрано {s['got']} из {s['target']} (< {cfg.min_frac:.0%}); пригодных {s['eligible']}")
    if cfg.pc_all:
        flag_pubchem(mol, list(bench.index), tier, cfg, acc, ident)
        bench["in_pubchem"] = mol.loc[bench.index, "in_pubchem"]
    mids = [mol_id(k, cfg.seed) for k in bench["key"]]
    assert len(set(mids)) == len(mids), "коллизия molecule_id: смени --seed"
    mask_chk = check_masks(bench, mask, P, ident, cfg)
    test_schema = pq.read_schema(a.test)
    test, test_st = build_test(a.train, test_schema, bench, cfg)
    answers = answers_frame(bench, cfg)
    w = acc.get("windows", [])
    v14d = bench[bench["v14"] != bench["key"]]
    info = dict(version=2, seed=cfg.seed, cfg=asdict(cfg),
                counts=counts(bench, test.select(["molecule_id", "adduct"]).to_pandas()),
                selection=sel_st, enveda=env_st, shortfall={c: s["shortfall"] for c, s in sel_st.items()},
                excluded=excluded, rounds=rounds, candidates=cand_st, train=meta_st, pools=pool_cover(bench, cfg),
                pool_tables=dict(tables={k: len(t) for k, t in P["tables"].items()}, missing=P["no_table"]),
                variants=var_st, eligible_all={c: int(eligible(mol, c, cfg).sum()) for c in CLASSES},
                pubchem=dict(checked=len(w), ppm=cfg.pc_ppm, seconds=round(acc.get("seconds", 0.0), 1),
                             window_median=float(np.median(w)) if w else None, window_max=int(max(w)) if w else None,
                             gate_pass=acc.get("n_gate", 0), tier=bool(tier)),
                v14=dict(differ=len(v14d), pairs=dict(zip(v14d["key"], v14d["v14"])), **ident.stats()),
                drop=drop_st, mask=mask_st, mask_check=mask_chk, test=test_st,
                inputs=input_digests(a, split_paths),
                versions=versions(), build_bench_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                seconds=round(time.time() - t0, 1))
    write_outputs(Path(a.out), test, answers, drop, mask, info)
    log(f"бенчмарк: {info['counts']['molecules']} молекул, {info['counts']['spectra']} спектров, классы "
        f"{info['counts']['cls']}, недобор {info['shortfall']} → {a.out} ({info['seconds']}s)")
    return dict(info=info, bench=bench, mol=mol, P=P, mask=mask, drop=drop, ident=ident, cfg=cfg, meta=meta, stk=stk)


def main(argv=None) -> dict:
    return run(argv)["info"]


if __name__ == "__main__":
    main()
