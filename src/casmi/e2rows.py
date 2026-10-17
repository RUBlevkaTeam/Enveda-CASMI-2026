"""Строки ранкеров Engine 2 на наших FPNet (WP8b, docs/compliance-2026-10-15.md): симуляция запросов «как в тесте»
поверх встроенного движка E006 — модули casmi_engine / pv / pv_fp из ячейки ENG_FILES ноутбука
canqiang/casmi26-e006-window-40-ice-fallback-true (код публичных ноутбуков prvsiyan и megayak, Apache-2.0; здесь только
вызывается, не меняется). Свой код: вселенная структур, план запросов, маски исключения, метки, раскладка выходов.

Зачем. В рантайме E006 Engine 2 обучает три ранкера на готовых строках: pv-ранкер (8 HGB) на rank_train.npz prvsiyan,
«наш ранкер» (4 HGB) на sim_rank_rows_nofp.npz megayak и PairTail (2 LGBMRanker) на sim_rank_rows_fppair.npz megayak.
FP-колонки этих строк посчитаны чужими FPNet (E2-2, E2-3 — РИСК). Здесь строки строятся заново: FP-колонки — от наших
holdout-FPNet (fp_single_ours_h<K>.pt / fp_merged_ours_h<K>.pt кернела casmi-pvfp-hold<K>, не видели структур фолда K),
запросы — только структуры фолда K, так что логиты везде OOF (без утечки).

Рецепт симуляции (README megayak/casmi26-simulated-ranker-rows + наш E1-sim, src/casmi/e1/sim.py):
  вселенная — группы ключа метрики (структуры up_train/fp_meta.pkl кернела casmi-pvfp-data с одним metric_key — одна
      структура для метрики); группа берётся, только если КАЖДЫЙ её InChIKey14 отложен holdout-моделями (is_val_f<K> в
      ds/spec.npz) и ни один не из наших валидационных сплитов (val); ключ не из --exclude-keys (псевдотест); есть в пуле;
      шард — blake2b("e2:" + ключ метрики) % n_shards; вес группы --w-np, если у неё есть спектры NP-библиотек.
  запрос — спектры строк train.parquet группы с тестовым аддуктом, нейтральной массой (pv.neutral_mass, как на инференсе)
      в --ppm-consistent ppm от массы структуры в пуле и ≥ --min-peaks пиками после чистки движка (E.clean):
        enveda — спектры enveda-180, каждый с вероятностью --query-frac (как видимый тест: ~65% M-спектров в тесте);
        np     — одна публичная библиотека (из библиотек с timsTOF, если есть; внутри — timsTOF), до --max-q-np спектров;
        при обоих вариантах enveda — с вероятностью --p-enveda; не больше --max-spec спектров, порядок случайный.
      Пики — сырые из train.parquet, как тест в compute_channels (m/z ≤ прекурсор + 2, нормировка на максимум); CE —
      parse_ce движка (нет энергии → 25, как Data.batch при обучении FPNet); target — медиана нейтральных масс.
  классы (как у megayak: каждая молекула дважды, S/M = 0 — класс 1, 1 — класс 2; структура остаётся в пуле):
        1 — «убрана библиотека запроса»: np — все спектры группы в её библиотеке (--np-class1 lib; query — только сами
            запросы), enveda — сами запросы (--enveda-class1 query, по умолчанию: остальные спектры enveda-180 структуры
            остаются, как в видимом тесте, режим (a); lib — все спектры группы в enveda-180, буквально «убрана
            библиотека», для A/B). Чтение «запросы, а не вся enveda-180» — отступление от текста WP8b, ждёт решения.
            Если спектров группы не остаётся, класс 1 не пишется (он совпал бы с классом 2).
        2 — убраны все спектры группы (все её InChIKey14).
      Убранные строки не видит библиотечный канал (поиск по строкам в окне ±10 ppm), а в аналоговом поиске представитель
      структуры (all / pos / neg: timsTOF, затем больше пиков, затем номер строки — как _reps движка) заменяется лучшим
      оставшимся её спектром той же подвыборки или выбывает, если таких нет — как если бы строк в train не было.
      Это проверяется тестом против движка на физически урезанной библиотеке (tests/test_e2_rows.py).
  кандидаты — E.pool_window(target, 10 ppm), пустое окно → 30 ppm; пул — пул кернела casmi-pvfp-data (COCONUT prvsiyan ∪
      структуры train, 6 930 бит по рецепту fp_and_mass) + ChEBI/LIPID MAPS с --bio (как build_pool движка: новые ключи
      bio добавляются все; кернелы шардов по умолчанию подключают sergiomalv/casmi-chebi-lmsd-structures — тот же пул,
      что у Engine 2 сборки m3 с --bio-src sergiomalv). Отличие от рантайма: структура train, которая есть и в bio, здесь
      со SMILES train (рантайм берёт SMILES bio).
  метка Y = 1: официальный ключ метрики v14 (RemoveStereochemistry → TautomerEnumerator → InChIKey[:14]) SMILES кандидата
      в пуле — его и отправляет рантайм — равен ключу метрики группы mk (fp_meta, официальный ключ структуры train).
      Проверяются члены группы (InChIKey14 — один из ключей группы) и кандидаты той же формулы (|Δm| ≤ --label-tol Да) с
      тем же скелетом тяжёлых атомов (таутомерные дубли пула тоже верный ответ). Член группы, чей SMILES пула даёт другой
      v14 (~1.6% структур: InChIKey14 и ключ метрики расходятся), — Y = 0: такой сабмит не засчитали бы; их число — в
      json шарда. Группы без положительного кандидата не пишутся (--keep-nopos — пишутся).
  признаки — ровно функции движка: E.BLOCKS[b](rec, cfp) по записи rec того же вида, что compute_channels + compute_frag
      (lib, lib_mean, libsh, lib_cnt, ana, anapol, zlog = pv_fp.molecule_logits — среднее single по спектрам и merged по
      объединённому спектру — на holdout-моделях, frag*), CFG.N_ANALOG = 200 (как eng_runner.py E006).
Выходы шарда (--out): e2rows_s<k>_p<NNN>.npz (G, Y, S, Q, C и блоки base_fp, base_nofp, mass, libx, anapol, fragx; только
числовые массивы), e2rows_s<k>_p<NNN>.groups.parquet (строка на группу), e2rows_s<k>.json (рецепт, счётчики, время,
диагностика каналов; переписывается после каждой части с partial = true, в конце — partial = false). Часть пишется
атомарно (groups.parquet, затем npz, оба через временный файл): npz есть — часть целая. MetFrag-lite — один пул
процессов на шард с таймаутом пачки (FragPool), а не fork на каждую пачку.
merge собирает шарды в форматы рантайма (отсортированы по G, без object-массивов):
  rank_train_ours.npz       {X float32 (n, 31) = base с FP, Y, M, G}          — pv-ранкер (fit_pv_rankers)
  e2_pair_rows_ours.npz     {X (n, 39) = base с FP ‖ libx, Y, S, G, blocks, Q} — PairTail (fit_lambda_rankers)
  sim_rank_rows_nofp_ours.npz {X (n, 51) = base без FP ‖ libx ‖ anapol ‖ fragx, Y, S, G, blocks, Q} — fit_rankers
(ширины — как у строк prvsiyan / megayak в логе c9: 142 762 × 31, 399 790 × 39, 399 790 × 51). rank_train_ours — не
больше --pv-max-rows строк (по умолчанию 150 000 ≈ prvsiyan: pv-ранкер — 8 HGB × 500 итераций в подпроцессе E2 с
таймаутом 4 ч), целыми запросами (оба класса), выбор по хешу QID; остальные два файла — все строки. Имена с «_ours»:
find() E006 ищет по точному имени файла, чужие файлы не подхватятся (docs/compliance-2026-10-15.md, 3.3 п. 4); ни одно
имя не содержит токенов CLEAN_FORBIDDEN сборщика E006 (поэтому PairTail — e2_pair_rows_ours, а не sim_rank_rows_fppair*;
проверяется тестом). --no-fp: без FP-моделей (только nofp-строки; тогда фолды — --folds, утечки FP нет по построению).

Подключение к рантайму (патч сборщика E006, scripts/prepare_kaggle_e006.py, вне этого пакета; флаг вида --e2-ours вместо
--e2-nofp). Строки eng_runner / движка и что с ними делает --clean (check_clean ищет подстроки CLEAN_FORBIDDEN во всех
ячейках и строковых константах):
  1. fp_models: «… if 'casmi26-fp-models-v2' in p)» (токен CLEAN_FORBIDDEN) — ЗАМЕНИТЬ отбором наших полных моделей
     fp_single_ours.pt / fp_merged_ours.pt из выхода kratosyan/casmi-pvfp-train (assert: ровно single + merged; holdout
     fp_*_h0.pt в рантайм не подключать — glob fp_*.pt подхватил бы их).
  2. «E.find('rank_train.npz'), fp_models,» (токен) → «E.find('rank_train_ours.npz'), fp_models,» — новая строка токена
     не содержит.
  3. main движка: «pvr, nfeat = fit_pv_rankers(pv_rank_path)» — сам токен CLEAN_FORBIDDEN, а строку надо оставить.
     Вариант: патчем заменить на «pvr, nfeat = fit_pv_rankers(_ours_rows(pv_rank_path))», где _ours_rows проверяет
     basename == 'rank_train_ours.npz' (токен исчезает), либо в CLEAN_FORBIDDEN при --e2-ours заменить токен этим
     assert'ом. blend «bl = E.blend_scores(S['pv'], S['ours'], 0.88)» не трогать (E2NOFP_RUNNER его заменяет).
  4. PairTail: в ячейке PAIRTAIL «pair_rank_path=E.find('sim_rank_rows_fppair.npz')» (токен «sim_rank_rows_fppair») →
     «pair_rank_path=E.find('e2_pair_rows_ours.npz')»; запрет «--e2-nofp выключает PairTail» на --e2-ours не
     распространяется.
  5. по желанию: «E.find('sim_rank_rows_nofp.npz')» → «E.find('sim_rank_rows_nofp_ours.npz')» — тогда датасет megayak
     casmi26-simulated-ranker-rows можно отключить (R9).
  6. kernel_sources: + kratosyan/casmi-e2rows, kratosyan/casmi-pvfp-train (check_clean пропускает только <user>/…);
     dataset_sources: − prvsiyan/casmi26-fp-models-v2, − prvsiyan/casmi26-ranker-features (как E2NOFP_DROP).
Пробелы относительно плана (docs/isomer-combiner-plan.md §6.5, §9 п. 6; критерий приёмки WP8b): здесь только строки
ранкеров — структуры валидационных сплитов исключены, поэтому списков ENG для M2 (маскированный драйвер E2 по сплитам и
режимам, GL-вето офлайн) нет; формальный гейт WP8b (ENG MRR псевдотеста ≥ текущего − 0.005, затем LB) — прогон
подключённой сборки E006, а не этого пакета. CV merge сравнивает только ранкеры на новых строках между собой и с f·z /
библиотекой, не с ранкерами на строках prvsiyan / megayak.
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import pickle
import re
import sys
import time
import types
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE_FILES = ("pv.py", "pv_fp.py", "casmi_engine.py")
ENG_MARKER = "ENG_FILES = {"
TEST_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
ENVEDA = "enveda-180"
NP_LIBS = ("riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "masaryk", "enveda-np-examples")
LIBS = ("enveda-180", "pluskal_ms2", "riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "drug_plus",
        "enveda-np-examples", "masaryk")          # код Q (как casmi.e1.build.LIBS); прочие → −1
BLOCK_WIDTH = {"base": 31, "mass": 3, "libx": 8, "anapol": 5, "fragx": 7}
STORED = ("base_fp", "base_nofp", "mass", "libx", "anapol", "fragx")
FP_COLS = tuple(range(15, 21)) + tuple(range(25, 31))   # 12 колонок base от логитов FPNet (mfeat, xfeat)
PV_BLOCKS = ("base",)
PAIR_BLOCKS = ("base", "libx")
NOFP_BLOCKS = ("base", "libx", "anapol", "fragx")
# имена выходов: точные имена для find() рантайма; ни одно не содержит токенов CLEAN_FORBIDDEN prepare_kaggle_e006.py
RANK_TRAIN, FPPAIR, NOFP = "rank_train_ours.npz", "e2_pair_rows_ours.npz", "sim_rank_rows_nofp_ours.npz"
OUTPUT_NAMES = (RANK_TRAIN, FPPAIR, NOFP)
N_ANALOG_RUNTIME = 200                                  # eng_runner.py E006: E.CFG.N_ANALOG = 200
PV_MAX_ROWS = 150_000                                   # rank_train_ours: ≈ строк prvsiyan (142 762)
PAIR_PRIORS = (0.35, 0.55)                              # PairTail (fit_lambda_rankers ячейки PAIRTAIL сборщика E006)
DATA_KEYS = ("spectra", "structures", "val_structures", "pool", "nbits", "cap")   # meta.data чекпойнта ↔ info.json
QID_STRIDE = 1_000_000
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------------------------------- движок E006
def install_numba_stub() -> bool:
    """Без numba (локальные тесты): модуль-заглушка — njit тождественный, prange = range; ядра pv идут чистым Python.
    → True, если заглушка поставлена."""
    try:
        import numba  # noqa: F401
        return False
    except ImportError:
        pass
    m = types.ModuleType("numba")

    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    m.njit, m.prange, m.E2ROWS_STUB = njit, range, True
    m.config = types.SimpleNamespace(NUMBA_NUM_THREADS=1)
    m.set_num_threads = lambda n: None
    sys.modules["numba"] = m
    return True


def engine_sources(nb_path) -> dict[str, str]:
    """Исходники Engine 2 из ячейки ENG_FILES ноутбука E006 (.ipynb) → {имя файла: текст}."""
    nb = json.loads(Path(nb_path).read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and ENG_MARKER in "".join(c["source"])]
    assert len(cells) == 1, f"ячеек с {ENG_MARKER!r}: {len(cells)}"
    for node in ast.parse(cells[0]).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ENG_FILES":
            src = ast.literal_eval(node.value)
            assert tuple(sorted(src)) == tuple(sorted(ENGINE_FILES)), sorted(src)
            return {k: src[k] for k in ENGINE_FILES}
    raise AssertionError("ENG_FILES не найден")


def write_engine(out_dir, sources: dict[str, str]) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    for k in ENGINE_FILES:
        (d / k).write_text(sources[k])
    return d


def import_engine(engine_dir):
    """casmi_engine из каталога engine_dir (pv, pv_fp рядом) → модуль. Повторный импорт из другого каталога — ошибка."""
    d = str(Path(engine_dir).resolve())
    stub = install_numba_stub()
    if "casmi_engine" in sys.modules:
        E = sys.modules["casmi_engine"]
        assert str(Path(E.__file__).resolve().parent) == d, (E.__file__, d)
        return E
    sys.path.insert(0, d)
    import casmi_engine as E  # noqa: E402
    E.E2ROWS_NUMBA_STUB = stub
    return E


# ---------------------------------------------------------------------------------------------------- ключи
_RD: dict = {}


def _rdkit():
    if not _RD:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog("rdApp.*")
        _RD.update(Chem=Chem, taut=rdMolStandardize.TautomerEnumerator())
    return _RD


def key_v14(smiles) -> str | None:
    """Ключ метрики (официальная v14): RemoveStereochemistry → TautomerEnumerator.Canonicalize → InChIKey[:14]."""
    r = _rdkit()
    try:
        m = r["Chem"].MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if m is None:
            return None
        r["Chem"].RemoveStereochemistry(m)
        ik = r["Chem"].MolToInchiKey(r["taut"].Canonicalize(m))
        return ik[:14] if ik else None
    except Exception:  # noqa: BLE001 — неразбираемая структура: ключа нет
        return None


def skeleton(smiles) -> str | None:
    """Граф тяжёлых атомов (все связи одинарные, без зарядов, H и стерео) — у таутомеров общий; дешёвый фильтр перед v14."""
    Chem = _rdkit()["Chem"]
    try:
        m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if m is None:
            return None
        rw = Chem.RWMol(m)
        for a in rw.GetAtoms():
            a.SetFormalCharge(0)
            a.SetIsAromatic(False)
            a.SetNumExplicitHs(0)
            a.SetNoImplicit(True)
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for b in rw.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
            b.SetStereo(Chem.BondStereo.STEREONONE)
        rw.UpdatePropertyCache(strict=False)
        return Chem.MolToSmiles(rw, isomericSmiles=False)
    except Exception:  # noqa: BLE001
        return None


def stable_hash(s: str) -> int:
    """64-битный blake2b (не crc32: шарды должны быть независимы от фолдов crc32(ключ) % 4)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def shard_of(keys, n: int) -> np.ndarray:
    return np.array([stable_hash(f"e2:{k}") % n for k in keys], np.int64)


def load_keys(paths) -> set:
    """Ключи из .parquet/.csv (колонка metric_key или key) или .txt (ключ в строке)."""
    out = set()
    for p in paths or []:
        p = Path(p)
        if p.suffix in (".parquet", ".csv"):
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            col = "metric_key" if "metric_key" in df.columns else "key"
            out |= set(df[col].dropna().astype(str))
        else:
            out |= {s.strip() for s in p.read_text().splitlines() if s.strip()}
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- модели
def model_meta(path) -> dict:
    """meta чекпойнта FPNet (export_checkpoint: args, data, recipe, …) или {}."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return dict(ck.get("meta") or {})


def model_holdout(path) -> int | None:
    """Фолд, отложенный при обучении FPNet (meta.args чекпойнта: «--val_key is_val_f<K>»), или None."""
    m = re.search(r"--val_key\s+is_val_f(\d+)", str(model_meta(path).get("args", "")))
    return int(m.group(1)) if m else None


def data_info(pvfp_dir) -> dict | None:
    """Счётчики данных FPNet (<pvfp>/info.json кернела casmi-pvfp-data) по ключам DATA_KEYS или None (нет файла)."""
    p = Path(pvfp_dir) / "info.json"
    if not p.is_file():
        return None
    info = json.loads(p.read_text())
    return {k: info.get(k) for k in DATA_KEYS}


def data_mismatch(ck_data, pv_data) -> list[str]:
    """Расхождения meta.data чекпойнта и info.json данных: [] — те же данные (по счётчикам DATA_KEYS)."""
    if not ck_data:
        return ["в чекпойнте нет meta.data"]
    if pv_data is None:
        return ["нет info.json в каталоге данных"]
    return [f"{k}: модель {ck_data.get(k)!r}, данные {pv_data.get(k)!r}" for k in DATA_KEYS
            if ck_data.get(k) != pv_data.get(k)]


def load_models(E, paths, device: str, fold: int, assume_fold: int | None, pvfp_dir=None,
                allow_data_mismatch: bool = False) -> tuple[tuple, dict]:
    """Holdout-FPNet → (single, merged, dev) для pv_fp.molecule_logits и справка. Утечка: каждая модель обязана быть
    отложенной на фолде запросов (meta.args) — иначе ошибка; --assume-holdout K — явное утверждение оператора.
    С pvfp_dir ещё сверка данных: meta.data чекпойнта (счётчики info.json данных, на которых модель училась) обязана
    совпасть с <pvfp>/info.json — is_val_f<K> и вселенная запросов берутся оттуда же; иначе (другая версия
    casmi-pvfp-data, нет meta.data или info.json) — ошибка, --allow-data-mismatch — явное разрешение."""
    import torch
    import pv_fp
    info = []
    pv_data = data_info(pvfp_dir) if pvfp_dir is not None else None
    for p in paths:
        meta = model_meta(p)
        m = re.search(r"--val_key\s+is_val_f(\d+)", str(meta.get("args", "")))
        h = int(m.group(1)) if m else None
        src = "meta"
        if h is None and assume_fold is not None:
            h, src = assume_fold, "assumed"
        if h != fold:
            raise SystemExit(f"{p}: модель отложена на фолде {h} (источник {src}), запросы — фолд {fold}: утечка")
        rec = dict(path=str(p), name=Path(p).name, holdout_fold=h, holdout_source=src, sha256=sha256(p),
                   merged="merged" in Path(p).name, data=meta.get("data"))
        if pvfp_dir is not None:
            bad = data_mismatch(meta.get("data"), pv_data)
            rec["data_mismatch"] = bad
            if bad and not allow_data_mismatch:
                raise SystemExit(f"{p}: данные модели ≠ {pvfp_dir}/info.json ({'; '.join(bad)}): is_val_f{fold} и "
                                 "вселенная могут не совпасть с обучением модели (утечка); --allow-data-mismatch — явно")
        info.append(rec)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    single, merged, nbits = pv_fp.load_fp_models([str(p) for p in paths], dev)
    if not single or not merged:
        raise SystemExit(f"нужны single и merged модели (single {len(single)}, merged {len(merged)}): {paths}")
    return (single, merged, dev), dict(models=info, device=dev, nbits=int(nbits), n_single=len(single),
                                       n_merged=len(merged), data_pvfp=pv_data,
                                       data_checked=pvfp_dir is not None,
                                       data_mismatch_allowed=bool(allow_data_mismatch))


# ---------------------------------------------------------------------------------------------------- данные
def load_pool(pvfp_dir, bio_dir=None) -> dict:
    """Пул кернела casmi-pvfp-data (COCONUT ∪ структуры train, строки по массе, ключи уникальны) [+ bio_* новых ключей]
    в формате POOL движка: fp (упакованные биты), mass, keys, smiles, k2i. bio — как build_pool движка: берутся все
    строки bio с ключом не из пула (повторы ключа внутри bio тоже, k2i — первое вхождение), масса конечна."""
    d = Path(pvfp_dir)
    pm = pickle.load(open(d / "pool_meta.pkl", "rb"))
    keys = np.asarray(pm["keys"], dtype=object)
    smiles = np.asarray(pm["smiles"], dtype=object)
    fp = np.load(d / "pool_fp.npy")
    mass = np.load(d / "pool_mass.npy").astype(np.float64)
    n_bio = 0
    if bio_dir is not None:
        b = Path(bio_dir)
        bm = pickle.load(open(b / "bio_meta.pkl", "rb"))
        bk = np.asarray(bm["keys"], dtype=object)
        new = ~pd.Series(bk).isin(set(keys)).to_numpy()
        bf, bmass = np.load(b / "bio_fp.npy"), np.load(b / "bio_mass.npy").astype(np.float64)
        assert bf.shape[1] == fp.shape[1], (bf.shape, fp.shape)
        new &= np.isfinite(bmass)
        keys = np.concatenate([keys, bk[new]])
        smiles = np.concatenate([smiles, np.asarray(bm["smiles"], dtype=object)[new]])
        fp, mass = np.vstack([fp, bf[new]]), np.concatenate([mass, bmass[new]])
        o = np.argsort(mass, kind="mergesort")
        keys, smiles, fp, mass = keys[o], smiles[o], np.ascontiguousarray(fp[o]), mass[o]
        n_bio = int(new.sum())
    assert np.all(np.diff(mass) >= 0), "пул не отсортирован по массе"
    k2i = pd.Series(np.arange(len(keys)), index=keys)
    k2i = k2i[~k2i.index.duplicated()]
    return dict(fp=fp, mass=mass, keys=keys, smiles=smiles, k2i=k2i, nbits=int(pm.get("nbits", fp.shape[1] * 8)),
                n_bio=n_bio)


def load_structs(pvfp_dir) -> dict:
    """Структуры данных FPNet (up_train/fp_meta.pkl) и отложенность по фолдам (ds/spec.npz is_val_f*): по InChIKey14 —
    ключ метрики, фолд, val (наши сплиты), hold[K] = все спектры структуры вне обучения holdout-модели фолда K."""
    d = Path(pvfp_dir)
    fm = pickle.load(open(d / "up_train" / "fp_meta.pkl", "rb"))
    keys = np.asarray(fm["keys"], dtype=object)
    n = len(keys)
    mk = np.asarray(fm.get("metric_keys", keys), dtype=object)
    z = np.load(d / "ds" / "spec.npz")
    six = z["six"].astype(np.int64)
    cnt = np.bincount(six, minlength=n)
    hold = {}
    for k in range(8):
        name = f"is_val_f{k}"
        if name in z.files:
            hold[k] = (np.bincount(six, weights=z[name].astype(np.float64), minlength=n) == cnt) & (cnt > 0)
    return dict(keys=keys, mk=mk, fold=np.asarray(fm["fold"], np.int64), val=np.asarray(fm["val"], bool), hold=hold,
                n_spec=cnt)


def read_meta(train_path) -> dict:
    """Колонки train.parquet для запросов (в порядке строк load_library): коды библиотеки, аддукта, прибора; CE —
    list-колонка, разбирается лениво по строке."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_path)
    cols = ["ingest_lib", "adduct", "instrument_type", "collision_energy_ev"]
    t = pa.concat_tables([pf.read_row_group(i, columns=cols) for i in range(pf.num_row_groups)])
    out = {}
    for c in ("ingest_lib", "adduct", "instrument_type"):
        a = t.column(c).cast(pa.string()).combine_chunks().dictionary_encode()
        out[c] = a.indices.to_numpy(zero_copy_only=False).astype(np.int32)
        out[c + "_vocab"] = np.asarray(a.dictionary.to_pylist() + [None], dtype=object)
        out[c][a.indices.is_null().to_numpy(zero_copy_only=False)] = len(out[c + "_vocab"]) - 1
    out["ce"] = t.column("collision_energy_ev").combine_chunks()
    out["n"] = t.num_rows
    return out


# ---------------------------------------------------------------------------------------------------- настройки
@dataclass
class RowCfg:
    n_queries: int = 1000
    shard: int = 0
    n_shards: int = 1
    seed: int = 0
    folds: tuple = (0,)
    p_enveda: float = 0.5
    w_np: float = 2.0
    query_frac: float = 0.65
    max_spec: int = 16
    max_q_np: int = 6
    min_peaks: int = 3
    ppm_consistent: float = 10.0
    np_class1: str = "lib"
    enveda_class1: str = "query"
    classes: tuple = (1, 2)
    keep_nopos: bool = False
    label_tol: float = 1e-4
    n_analog: int = N_ANALOG_RUNTIME
    batch: int = 16
    part_size: int = 200
    hours: float = 0.0
    workers: int = 0
    frag_timeout: float = 900.0


# ---------------------------------------------------------------------------------------------------- мир
class World:
    """Библиотека движка (E.load_library), пул (E.POOL), индекс (E.build_index), метаданные строк, структуры и фолды."""

    def __init__(self, E, train_path, pvfp_dir, bio_dir=None, n_analog: int = N_ANALOG_RUNTIME, verbose: bool = True):
        self.E, self.pv, self.n_analog = E, E.pv, n_analog
        E.CFG.N_ANALOG = n_analog
        t0 = time.time()
        L = E.load_library(str(train_path))
        P = load_pool(pvfp_dir, bio_dir)
        E.POOL = P
        L["row_p"] = P["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
        del L["ik"], L["smi"]
        self.L, self.P = L, P
        self.n_rows = len(L["prec"])
        self.meta = read_meta(train_path)
        assert self.meta["n"] == self.n_rows, (self.meta["n"], self.n_rows)
        self.I = I = E.build_index(L)
        self.unpacked = min(int(P["fp"].shape[1]) * 8, 6930)     # ширина E.pool_fps
        # строки по индексу пула; позиция представителя структуры в каждой подвыборке индекса
        self.p_order = np.argsort(L["row_p"], kind="stable")
        self.p_sorted = L["row_p"][self.p_order]
        n_pool = len(P["keys"])
        self.rep_ix = {}
        for name in ("all", "pos", "neg"):
            ix = np.full(n_pool, -1, np.int64)
            ix[I[name]["rep_p"]] = np.arange(len(I[name]["rep"]))
            self.rep_ix[name] = ix
        self.npk = np.diff(L["off"])
        self.hide = np.zeros(self.n_rows, bool)
        lv = self.meta["ingest_lib_vocab"]
        self.lib = self.meta["ingest_lib"]
        self.lib_code = {str(v): i for i, v in enumerate(lv) if v is not None}
        self.lib_names = [str(v) for v in lv]
        self.q_code = np.array([LIBS.index(str(v)) if v in LIBS else -1 for v in lv], np.int8)
        av = self.meta["adduct_vocab"]
        self.ad_test = np.array([v in TEST_ADDUCTS for v in av], bool)
        np_codes = np.array([self.lib_code[x] for x in NP_LIBS if x in self.lib_code], np.int64)
        rows_np = np.flatnonzero(np.isin(self.lib, np_codes) & (L["row_p"] >= 0))
        self.np_p = np.zeros(n_pool, bool)
        self.np_p[L["row_p"][rows_np]] = True
        self.S = load_structs(pvfp_dir)
        self._skel, self._v14 = {}, {}
        if verbose:
            log(f"мир: строк {self.n_rows:,}, пул {n_pool:,} (bio {P['n_bio']:,}), представителей "
                f"{len(I['all']['rep']):,}, структур FPNet {len(self.S['keys']):,}, {time.time() - t0:.0f}s")

    # ------------------------------------------------------------------------------------------------ индексы
    def rows_of_p(self, p: int) -> np.ndarray:
        a = np.searchsorted(self.p_sorted, p, "left")
        b = np.searchsorted(self.p_sorted, p, "right")
        return self.p_order[a:b]

    def adducts(self, rows) -> list[str]:
        return [str(x) for x in self.meta["adduct_vocab"][self.meta["adduct"][rows]]]

    def instruments(self, rows) -> list[str]:
        return [str(x) for x in self.meta["instrument_type_vocab"][self.meta["instrument_type"][rows]]]

    def ce(self, r: int) -> float:
        """parse_ce движка; нет энергии (None/NaN) → 25 (Data.batch обучения FPNet подставляет 25)."""
        v = self.meta["ce"][int(r)].as_py()
        x = self.E.parse_ce(v) if v is not None else float("nan")
        return x if np.isfinite(x) else 25.0

    def query_spec(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        """Спектр строки как тест в compute_channels: m/z ≤ прекурсор + 2, интенсивности / максимум (float32)."""
        L = self.L
        a, b = L["off"][r], L["off"][r + 1]
        mz, it = L["mz"][a:b], L["it"][a:b]
        k = mz <= float(L["prec"][r]) + 2.0
        mz, it = mz[k], it[k]
        return mz, (it / it.max() if len(it) and it.max() > 0 else it)

    def eligible(self, rows: np.ndarray, cfg: RowCfg) -> np.ndarray:
        """Спектры-кандидаты запроса: тестовый аддукт, нейтральная масса в ppm_consistent от массы структуры в пуле,
        ≥ min_peaks пиков после чистки движка."""
        L, P = self.L, self.P
        rows = np.asarray(rows, np.int64)
        ok = self.ad_test[self.meta["adduct"][rows]] & (L["row_p"][rows] >= 0)
        nm = self.pv.neutral_mass(L["prec"][rows].astype(np.float64), np.asarray(self.adducts(rows), dtype=object))
        m = P["mass"][np.maximum(L["row_p"][rows], 0)]
        with np.errstate(invalid="ignore"):
            ok &= np.isfinite(nm) & (np.abs(nm - m) <= cfg.ppm_consistent * m * 1e-6)
        for i in np.flatnonzero(ok):
            ok[i] = len(self.E.clean(*self.query_spec(int(rows[i])))[0]) >= cfg.min_peaks
        return ok

    # ------------------------------------------------------------------------------------------------ вселенная
    def groups(self, cfg: RowCfg, fp_fold: int | None, excl: set) -> tuple[list[dict], dict]:
        """Группы ключа метрики, из которых шард строит запросы: (список групп шарда, счётчики отсева)."""
        S, P = self.S, self.P
        if fp_fold is not None:
            assert fp_fold in S["hold"], f"в ds/spec.npz нет is_val_f{fp_fold}"
            ok_m = S["hold"][fp_fold] & ~S["val"]
        else:
            ok_m = np.isin(S["fold"], np.asarray(cfg.folds, np.int64)) & ~S["val"]
        in_pool = P["k2i"].reindex(S["keys"]).notna().to_numpy()
        df = pd.DataFrame({"i": np.arange(len(S["keys"])), "mk": S["mk"].astype(str), "ok": ok_m, "val": S["val"],
                           "pool": in_pool})
        g = df.groupby("mk", sort=True)
        agg = g.agg(ok=("ok", "all"), val=("val", "any"), pool=("pool", "any"), n=("i", "size"))
        stats = dict(structures=int(len(df)), groups=int(len(agg)), val=int(agg["val"].sum()),
                     not_heldout=int((~agg["ok"] & ~agg["val"]).sum()))
        keep = agg["ok"] & ~agg["val"] & agg["pool"]
        stats["not_in_pool"] = int((agg["ok"] & ~agg["val"] & ~agg["pool"]).sum())
        ex = agg.index.isin(list(excl))
        stats["excl_keys"] = int((keep & ex).sum())
        keep &= ~ex
        stats["eligible_all_shards"] = int(keep.sum())
        mks = agg.index[keep.to_numpy()].to_numpy(object)
        mks = mks[shard_of(mks, cfg.n_shards) == cfg.shard]
        members = g.indices                          # ключ метрики → позиции строк df (= индексы структур)
        out = []
        for mk in mks:
            mem = np.asarray(members[mk], np.int64)
            mkeys = [str(k) for k in S["keys"][mem]]
            pt = [int(P["k2i"][k]) for k in mkeys if k in P["k2i"].index]
            out.append(dict(mk=str(mk), member_keys=mkeys, p_true=pt, np=bool(self.np_p[pt].any())))
        stats["shard"] = len(out)
        return out, stats

    def group_rows(self, g: dict) -> np.ndarray:
        return np.sort(np.concatenate([self.rows_of_p(p) for p in g["p_true"]]))

    # ------------------------------------------------------------------------------------------------ запрос
    def make_task(self, g: dict, rng: np.random.Generator, cfg: RowCfg) -> dict | None:
        """Запрос группы: спектры, маски классов 1 и 2 (строки библиотеки), классы к записи."""
        rows_all = self.group_rows(g)
        if not len(rows_all):
            return None
        el = rows_all[self.eligible(rows_all, cfg)]
        if not len(el):
            return None
        env_code = self.lib_code.get(ENVEDA, -2)
        env, other = el[self.lib[el] == env_code], el[self.lib[el] != env_code]
        if len(env) and (len(other) == 0 or rng.random() < cfg.p_enveda):
            sel = rng.random(len(env)) < cfg.query_frac
            if not sel.any():
                sel[rng.integers(len(env))] = True
            q, mode, src = env[sel], "enveda", env_code
        else:
            tims = np.unique(self.lib[other[self.L["tims"][other]]])
            libs = tims if len(tims) else np.unique(self.lib[other])
            src = int(rng.choice(libs))
            cand = other[self.lib[other] == src]
            t = cand[self.L["tims"][cand]]
            cand = t if len(t) else cand
            q, mode = rng.permutation(cand)[:cfg.max_q_np], "np"
        q = rng.permutation(q)[:cfg.max_spec].astype(np.int64)
        how1 = cfg.enveda_class1 if mode == "enveda" else cfg.np_class1
        assert how1 in ("query", "lib"), how1
        hide1 = np.sort(q) if how1 == "query" else rows_all[self.lib[rows_all] == src]
        n_rest1 = int(len(rows_all) - len(np.intersect1d(hide1, rows_all)))
        classes = [c for c in cfg.classes if not (c == 1 and n_rest1 == 0)]
        return dict(g, rows=q, mode=mode, src_lib=int(src), hide={1: np.asarray(hide1, np.int64), 2: rows_all},
                    classes=classes, n_rows_all=int(len(rows_all)), n_rest1=n_rest1)

    def plan(self, groups: list[dict], cfg: RowCfg, excl: set) -> tuple[list[dict], Counter]:
        """Выборка групп без возвращения пропорционально весу (u^(1/w)), запросы; QID = шард·10⁶ + номер. Эталон меток —
        ключ метрики группы mk; v14 SMILES членов в пуле — для счётчика расхождений и исключения псевдотеста."""
        rng = np.random.default_rng([cfg.seed, cfg.shard])
        w = np.array([cfg.w_np if g["np"] else 1.0 for g in groups], np.float64)
        order = np.argsort(-(rng.random(len(groups)) ** (1.0 / np.maximum(w, 1e-9))), kind="stable")
        tasks, skipped = [], Counter()
        for i in order:
            if len(tasks) >= cfg.n_queries:
                break
            g = groups[int(i)]
            mv = [self.v14_of(p) for p in g["p_true"]]
            if g["mk"] in excl or any(v in excl for v in mv if v is not None):
                skipped["excl_v14"] += 1
                continue
            t = self.make_task(g, rng, cfg)
            if t is None:
                skipped["no_query"] += 1
                continue
            if not t["classes"]:
                skipped["no_class"] += 1
                continue
            n_mis = int(sum(v != g["mk"] for v in mv))          # члены, чей SMILES пула не даёт mk (Y = 0)
            p0 = g["p_true"][0]
            t.update(tv14=g["mk"], truth_smiles=str(self.P["smiles"][p0]), mass=float(self.P["mass"][p0]),
                     n_member_v14_mismatch=n_mis, qid=cfg.shard * QID_STRIDE + len(tasks))
            tasks.append(t)
        return tasks, skipped

    # ------------------------------------------------------------------------------------------------ метки
    def v14_of(self, c: int) -> str | None:
        """Официальный ключ метрики SMILES пула c (кэш по индексу пула)."""
        c = int(c)
        if c not in self._v14:
            self._v14[c] = key_v14(self.P["smiles"][c])
        return self._v14[c]

    def skel_of(self, c: int) -> str | None:
        c = int(c)
        if c not in self._skel:
            self._skel[c] = skeleton(self.P["smiles"][c])
        return self._skel[c]

    def labels(self, cand: np.ndarray, t: dict, tol: float) -> np.ndarray:
        """Y = 1 ⇔ ключ v14 SMILES кандидата в пуле (его отправит рантайм) = ключ метрики группы t['mk']; проверяются
        члены группы и кандидаты той же массы с тем же скелетом тяжёлых атомов, что у какого-либо члена."""
        P = self.P
        mk = t["mk"]
        mem = np.isin(P["keys"][cand], np.asarray(t["member_keys"], dtype=object))
        y = np.zeros(len(cand), bool)
        for i in np.flatnonzero(mem):
            y[i] = self.v14_of(cand[i]) == mk
        same = ~mem & (np.abs(P["mass"][cand] - t["mass"]) <= tol)
        if same.any():
            if "skels" not in t:
                t["skels"] = {s for s in (self.skel_of(p) for p in t["p_true"]) if s is not None}
            for i in np.flatnonzero(same):
                if self.skel_of(cand[i]) in t["skels"]:
                    y[i] = self.v14_of(cand[i]) == mk
        return y.astype(np.int8)

    # ------------------------------------------------------------------------------------------------ каналы
    def lib_channel(self, Q, precs, target: float, hide: np.ndarray | None):
        """Библиотечный канал molecule_channels движка (тот же код, Apache-2.0) + маска строк hide."""
        E, pv, L, I, CFG = self.E, self.pv, self.L, self.I, self.E.CFG
        tol = target * CFG.PPM_WIN / 1e6
        lo = np.searchsorted(I["lib_nm"], target - tol, "left")
        hi = np.searchsorted(I["lib_nm"], target + tol, "right")
        crow = I["lib_rows"][lo:hi]
        if hide is not None and len(crow):
            crow = crow[~hide[crow]]
        u, inv = np.unique(L["row_p"][crow], return_inverse=True)
        M = np.zeros((max(len(Q), 1), len(u)), np.float32)
        MS = np.zeros_like(M)
        for j, (qm, qp) in enumerate(Q):
            if len(crow) == 0:
                break
            s = pv.search(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                          CFG.INT_POWER, CFG.ENT_WEIGHT)
            np.maximum.at(M[j], inv, s)
            sh = (precs[j] - L["prec"][crow]).astype(np.float32)
            s2 = pv.search_shift_rows(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR,
                                      CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT, sh)
            np.maximum.at(MS[j], inv, s2)
        cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)
        z = np.zeros(0, np.float32)
        return (u, M.max(0) if len(u) else z, M.mean(0) if len(u) else z, MS.max(0) if len(u) else z, cnt)

    def best_rep(self, p: int, name: str, hide: np.ndarray) -> int:
        """Представитель структуры p в подвыборке name без строк hide — порядок _reps движка (timsTOF, пиков больше,
        номер строки меньше); −1, если строк не осталось."""
        L = self.L
        r = self.rows_of_p(p)
        r = r[np.isfinite(L["nm"][r]) & ~hide[r]]
        if name == "pos":
            r = r[L["pol"][r] == 1]
        elif name == "neg":
            r = r[L["pol"][r] == -1]
        if not len(r):
            return -1
        return int(r[np.lexsort((r, -self.npk[r], -L["tims"][r].astype(np.int64)))[0]])

    def rep_sim(self, row: int, Qs, target: float) -> np.float32:
        """Сходство запросов с представителем row — как search_shift_pre по очищенному спектру (clean_store)."""
        E, pv, L, CFG = self.E, self.pv, self.L, self.E.CFG
        a, b = L["off"][row], L["off"][row + 1]
        cm, cp = pv._clean(L["mz"][a:b], L["it"][a:b], CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
        s = np.float32(0.0)
        if len(cm) == 0:
            return s
        shift = np.float32(target - L["nm"][row])
        for qm, qp in Qs:
            s = max(s, np.float32(pv.entropy_sim_shift(qm, qp, cm, cp, CFG.MZ_TOL, shift)))
        return s

    def analogs_raw(self, Q, pols, target: float) -> dict:
        """Аналоговый поиск движка (E.analog_search) по all / pos / neg один раз на запрос; маски классов — потом."""
        E, CFG = self.E, self.E.CFG
        out = {}
        subsets = {"all": Q}
        for sign, name in ((1, "pos"), (-1, "neg")):
            QQ = [q for q, pl in zip(Q, pols) if pl == sign]
            if QQ:
                subsets[name] = QQ
        for name, QQ in subsets.items():
            R = self.I[name]
            lo = int(np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left"))
            p, s = E.analog_search(R, QQ, target)
            out[name] = (lo, np.asarray(p), np.asarray(s, np.float32), QQ)
        return out

    def analogs_masked(self, raw: dict, name: str, hide: np.ndarray, affected: np.ndarray, target: float):
        """(p, s) подвыборки name без строк hide: представитель задетой структуры заменён лучшим оставшимся её спектром
        (сходство пересчитано) или выбыл."""
        lo, p, s, QQ = raw[name]
        if not len(affected):
            return p, s
        keep = np.ones(len(p), bool)
        s = s.copy()
        R, ix = self.I[name], self.rep_ix[name]
        for pp in affected:
            ri = int(ix[int(pp)])
            if ri < lo or ri >= lo + len(p) or not hide[R["rep"][ri]]:
                continue
            alt = self.best_rep(int(pp), name, hide)
            if alt < 0:
                keep[ri - lo] = False
            else:
                s[ri - lo] = self.rep_sim(alt, QQ, target)
        return p[keep], s[keep]

    def channels(self, Q, precs, pols, raw: dict, target: float, hide_rows: np.ndarray | None):
        """lib, ana, anapol как molecule_channels движка, без строк hide_rows."""
        E = self.E
        if hide_rows is not None and len(hide_rows):
            self.hide[hide_rows] = True
            affected = np.unique(self.L["row_p"][hide_rows])
            affected = affected[affected >= 0]
        else:
            affected = np.zeros(0, np.int64)
        try:
            hide = self.hide
            lib = self.lib_channel(Q, precs, target, hide if len(affected) else None)
            ana = E.top_analogs(*self.analogs_masked(raw, "all", hide, affected, target))
            ps, ss = [], []
            for name in ("pos", "neg"):
                if name in raw:
                    p, s = self.analogs_masked(raw, name, hide, affected, target)
                    ps.append(p)
                    ss.append(s)
            anapol = E.top_analogs(np.concatenate(ps), np.concatenate(ss)) if ps else []
        finally:
            if hide_rows is not None and len(hide_rows):
                self.hide[hide_rows] = False
        return lib, ana, anapol

    def query(self, t: dict, models, cfg: RowCfg) -> dict | None:
        """Запрос → общая часть (спектры, target, кандидаты, zlog, метки) и записи rec классов (без frag)."""
        E, pv, L, CFG = self.E, self.pv, self.L, self.E.CFG
        E.POOL, CFG.N_ANALOG = self.P, self.n_analog       # глобальные движка: пул и число аналогов этого мира
        rows = t["rows"]
        specs = [self.query_spec(int(r)) for r in rows]
        precs = L["prec"][rows].astype(np.float64)
        adducts = self.adducts(rows)
        nms = pv.neutral_mass(precs, np.asarray(adducts, dtype=object))
        nms = nms[np.isfinite(nms)]
        if not len(nms):
            return None
        target = float(np.median(nms))
        modes = L["pol"][rows].astype(np.float64)
        cand = E.pool_window(target, CFG.PPM_WIN)
        if len(cand) == 0:
            cand = E.pool_window(target, CFG.PPM_FALLBACK)
        if len(cand) == 0:
            return dict(t=t, cand=cand, y=np.zeros(0, np.int8), recs={})
        y = self.labels(cand, t, cfg.label_tol)
        if not y.any() and not cfg.keep_nopos:
            return dict(t=t, cand=cand, y=y, recs={})
        zlog = None
        if models is not None:
            import pv_fp
            ces = np.array([self.ce(int(r)) for r in rows], np.float32)
            zlog = pv_fp.molecule_logits(models, specs, precs.astype(np.float32), adducts, self.instruments(rows), ces,
                                         modes)
            zlog = None if zlog is None else zlog.astype(np.float32)
        Q = [E.clean(a, b) for a, b in specs]
        keep = [i for i, (a, _) in enumerate(Q) if len(a)]
        Q = [Q[i] for i in keep]
        qprec, qpol = precs[keep], modes[keep]
        raw = self.analogs_raw(Q, qpol, target)
        recs = {}
        for cls in t["classes"]:
            lib, ana, anapol = self.channels(Q, qprec, qpol, raw, target, t["hide"][cls])
            u, lmax, lmean, lsh, lcnt = lib
            pos = {int(x): i for i, x in enumerate(u)}
            ci = np.array([pos.get(int(c), -1) for c in cand], np.int64)
            has = ci >= 0
            rec = dict(mid=2 * t["qid"] + (cls - 1), cand=cand, target=target, zlog=zlog, mode=float(np.mean(modes)),
                       modes=modes, adducts=adducts, ana=ana, anapol=anapol)
            for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
                v = np.zeros(len(cand), np.float32)
                v[has] = arr[ci[has]]
                rec[nm_] = v
            recs[cls] = rec
        return dict(t=t, cand=cand, y=y, recs=recs, zlog=zlog, specs=specs, modes=modes, adducts=adducts,
                    target=target)

    def features(self, rec: dict) -> dict[str, np.ndarray]:
        """Блоки движка по записи rec: base с FP (как score_molecules use_fp=True) и без (use_fp=False) + прочие."""
        E = self.E
        E.POOL = self.P
        cfp = E.pool_fps(rec["cand"])
        assert cfp.shape[1] == self.unpacked, cfp.shape
        f = {"base_fp": E.BLOCKS["base"](rec, cfp)}
        f["base_nofp"] = E.BLOCKS["base"](dict(rec, zlog=None), cfp) if rec["zlog"] is not None else f["base_fp"]
        for b in ("mass", "libx", "anapol", "fragx"):
            f[b] = E.BLOCKS[b](rec, cfp)
        return {k: np.asarray(v, np.float32) for k, v in f.items()}


def first_hit_rr(score: np.ndarray, y: np.ndarray) -> float:
    """1/место первого положительного в порядке сабмита движка (argsort(−score), mergesort); 0 — нет положительных."""
    if not len(score) or not y.any():
        return 0.0
    o = np.argsort(-np.asarray(score, np.float64), kind="mergesort")
    return 1.0 / (1 + int(np.flatnonzero(np.asarray(y)[o] > 0)[0]))


# ---------------------------------------------------------------------------------------------------- выход шарда
class FragPool:
    """Один пул процессов на шард для E.compute_frag. Движок открывает `with MPool(workers) as mp: mp.map(...)` на каждую
    пачку (≈50 fork за шард в процессе с живыми потоками torch / numba, без таймаута: один зависший fork съел бы
    12-часовую сессию). Здесь compute_frag движка вызывается без изменений, а multiprocessing.Pool на время вызова
    подменяется этим объектом: map — map_async(...).get(timeout), выход из with пул не закрывает; по таймауту пул
    убивается и создаётся заново (TimeoutError — пачка пропускается вызывающим). Пул создаётся до загрузки torch и
    библиотеки (cmd_run), контекст — fork (дети наследуют загруженный движок: pv.frag_masses_safe по ссылке)."""

    def __init__(self, workers: int, timeout: float):
        self.workers, self.timeout = max(1, int(workers)), float(timeout)
        self.n_restarts, self.n_maps = 0, 0
        self._pool = None
        self._start()

    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
        self._pool = ctx.Pool(self.workers)

    def map(self, fn, it, chunksize=None):
        import multiprocessing as mp
        self.n_maps += 1
        try:
            return self._pool.map_async(fn, it, chunksize).get(self.timeout)
        except mp.TimeoutError:
            self._pool.terminate()
            self._pool.join()
            self.n_restarts += 1
            self._start()
            raise TimeoutError(f"MetFrag-lite: пачка дольше {self.timeout:.0f} с — пул пересоздан") from None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def compute_frag(self, E, recs: list[dict]) -> None:
        """E.compute_frag(recs, workers) как есть, но процессы — этого пула."""
        import multiprocessing
        old = multiprocessing.Pool
        multiprocessing.Pool = lambda *a, **k: self
        try:
            E.compute_frag(recs, self.workers)
        finally:
            multiprocessing.Pool = old

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None


def _atomic(path: Path, write) -> None:
    """write(файловый объект) во временный файл рядом, затем os.replace (читатель не видит недописанный файл)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


class PartWriter:
    def __init__(self, out: Path, shard: int, has_fp: bool, part_size: int, on_flush=None):
        self.out, self.shard, self.has_fp, self.part_size = Path(out), shard, has_fp, part_size
        self.part, self.n_rows, self.files = 0, 0, []
        self.on_flush = on_flush
        self._reset()

    def _reset(self):
        self.rows = {k: [] for k in ("G", "Y", "S", "Q", "C", *STORED)}
        self.groups, self.n_q = [], 0

    @staticmethod
    def check(cand, y, feats: dict) -> None:
        """Формы до записи (ValueError, а не assert: часть с массивами разной длины сломала бы merge)."""
        n = len(cand)
        if len(y) != n:
            raise ValueError(f"меток {len(y)} ≠ кандидатов {n}")
        for k in STORED:
            want = (n, BLOCK_WIDTH[k.replace("_fp", "").replace("_nofp", "")])
            if k not in feats or feats[k].shape != want:
                raise ValueError(f"блок {k}: {None if k not in feats else feats[k].shape} ≠ {want}")

    def add_query(self, entries: list[tuple]) -> None:
        """Классы одного запроса [(gid, cls, q, cand, y, feats, grp)]: сначала проверка всех, потом запись всех —
        в части не бывает половины запроса или массивов разной длины."""
        for _, _, _, cand, y, feats, _ in entries:
            self.check(cand, y, feats)
        for gid, cls, q, cand, y, feats, grp in entries:
            n = len(cand)
            self.rows["G"].append(np.full(n, gid, np.int64))
            self.rows["Y"].append(np.asarray(y, np.int8))
            self.rows["S"].append(np.full(n, cls - 1, np.int8))
            self.rows["Q"].append(np.full(n, q, np.int8))
            self.rows["C"].append(np.asarray(cand, np.int32))
            for k in STORED:
                self.rows[k].append(feats[k])
            self.groups.append(grp)
        self.n_q += 1

    def maybe_flush(self) -> bool:
        """Часть набралась (part_size запросов) — записать."""
        return self.flush() if self.n_q >= self.part_size else False

    def flush(self) -> bool:
        if not self.groups:
            return False
        stem = f"e2rows_s{self.shard}_p{self.part:03d}"
        arr = {k: np.concatenate(v) for k, v in self.rows.items()}
        assert len({len(v) for v in arr.values()}) == 1, {k: len(v) for k, v in arr.items()}
        gdf = pd.DataFrame(self.groups)
        _atomic(self.out / f"{stem}.groups.parquet", lambda f: gdf.to_parquet(f, index=False))
        _atomic(self.out / f"{stem}.npz", lambda f: np.savez(f, has_fp=np.bool_(self.has_fp), **arr))
        self.files.append(f"{stem}.npz")
        self.n_rows += len(arr["G"])
        self.part += 1
        self._reset()
        if self.on_flush is not None:
            self.on_flush()
        return True


def run_shard(W: World, tasks: list[dict], models, cfg: RowCfg, out: Path, frag: FragPool | None = None,
              report=None) -> dict:
    """Запросы → строки по частям; frag — пачками (E.compute_frag движка, общая для обоих классов запроса) на пуле
    frag (нет — создаётся здесь). report(итог) — после каждой записанной части (partial = True) и в конце."""
    E = W.E
    own_pool = frag is None
    if own_pool:
        frag = FragPool(cfg.workers or os.cpu_count() or 1, cfg.frag_timeout)
    stats = Counter()
    errors, err_ex = Counter(), []
    diag = {1: [], 2: []}
    t_run = time.time()
    st = dict(stopped=False, done=0)

    def result(partial: bool) -> dict:
        el = time.time() - t_run
        n = st["done"]
        return dict(done=n, n_rows=writer.n_rows, files=list(writer.files), stats=dict(stats), errors=dict(errors),
                    err_examples=list(err_ex), stopped_by_budget=st["stopped"], partial=partial,
                    run_seconds=round(el, 1), sec_per_query=round(el / max(n, 1), 3),
                    queries_per_hour=round(3600 * n / max(el, 1e-9), 1),
                    frag_pool=dict(workers=frag.workers, timeout=frag.timeout, maps=frag.n_maps,
                                   restarts=frag.n_restarts),
                    diag={f"c{c}": channel_diag(v) for c, v in diag.items() if v})

    def err(key: str, msg: str, n: int = 1):
        errors[key] += n
        if len(err_ex) < 10:
            err_ex.append(msg)

    writer = PartWriter(out, cfg.shard, models is not None, cfg.part_size,
                        on_flush=(lambda: report(result(True))) if report is not None else None)

    def over_budget() -> bool:
        return bool(cfg.hours) and time.time() - t_run > cfg.hours * 3600

    try:
        for b0 in range(0, len(tasks), cfg.batch):
            if over_budget():
                st["stopped"] = True
                break
            prepped = []
            for t in tasks[b0:b0 + cfg.batch]:
                if over_budget():                       # бюджет и внутри пачки: медленная пачка не выходит за него
                    st["stopped"] = True
                    break
                t1 = time.time()
                try:
                    qr = W.query(t, models, cfg)
                except Exception as e:  # noqa: BLE001 — запрос с ошибкой пропускается (счётчик и примеры — в json)
                    err(type(e).__name__, f"qid {t['qid']}: {type(e).__name__}: {e}")
                    continue
                if qr is None:
                    stats["no_target"] += 1
                    continue
                if not qr["recs"]:
                    stats["empty_window" if not len(qr["cand"]) else "no_positive"] += 1
                    continue
                qr["sec"] = time.time() - t1
                prepped.append(qr)
            if prepped:
                t2 = time.time()
                fr = [dict(cand=q["cand"], specs=q["specs"], mode=float(np.mean(q["modes"])), modes=q["modes"],
                           adducts=q["adducts"]) for q in prepped]
                try:
                    frag.compute_frag(E, fr)
                except Exception as e:  # noqa: BLE001 — пачка без frag пропускается целиком (таймаут — тоже)
                    err("frag_" + type(e).__name__, f"frag пачки {b0}: {type(e).__name__}: {e}", len(prepped))
                    prepped = []
                sec_frag = (time.time() - t2) / max(len(prepped), 1)
                for q, f in zip(prepped, fr):
                    t = q["t"]
                    try:
                        rr_fp = (first_hit_rr(E.pool_fps(q["cand"]).astype(np.float32) @ q["zlog"], q["y"])
                                 if q["zlog"] is not None else float("nan"))
                        entries = []
                        for cls, rec in q["recs"].items():
                            for k in ("frag", "frag_ad", "frag_mean", "frag_pol"):
                                rec[k] = f[k]
                            feats = W.features(rec)
                            ri = rec["lib"][q["y"] > 0]
                            grp = dict(gid=int(rec["mid"]), qid=int(t["qid"]), cls=int(cls), mode=t["mode"],
                                       src_lib=W.lib_names[t["src_lib"]] if t["src_lib"] >= 0 else "", mk=t["mk"],
                                       tv14=t["tv14"], n_members=len(t["member_keys"]),
                                       n_member_v14_mismatch=int(t.get("n_member_v14_mismatch", 0)),
                                       n_spec=int(len(t["rows"])), n_cand=int(len(q["cand"])),
                                       n_pos=int(q["y"].sum()), target=float(q["target"]),
                                       n_hidden=int(len(t["hide"][cls])), n_rows_all=t["n_rows_all"],
                                       n_rest1=t["n_rest1"], lib_truth=float(ri.max()) if len(ri) else 0.0,
                                       rr_fp=rr_fp, rr_lib=first_hit_rr(rec["lib"], q["y"]),
                                       ana_truth=bool(set(t["p_true"]) & {int(p) for p, _ in rec["ana"]}),
                                       sec=float(q["sec"] + sec_frag))
                            entries.append((grp["gid"], cls, int(W.q_code[t["src_lib"]]), q["cand"], q["y"], feats,
                                            grp))
                        writer.add_query(entries)
                        for *_, grp in entries:
                            diag[grp["cls"]].append(grp)
                            stats[f"groups_c{grp['cls']}"] += 1
                            stats[f"groups_{t['mode']}"] += 1
                        st["done"] += 1
                    except Exception as e:  # noqa: BLE001
                        err(type(e).__name__, f"qid {t['qid']} (признаки): {type(e).__name__}: {e}")
                    writer.maybe_flush()
            el = time.time() - t_run
            log(f"запросов {st['done']}/{len(tasks)} ({min(b0 + cfg.batch, len(tasks))} просмотрено), "
                f"{el / max(st['done'], 1):.2f} с/запрос, ошибок {sum(errors.values())}")
            if st["stopped"]:
                break
        writer.flush()
    finally:
        if own_pool:
            frag.close()
    return result(False)


def channel_diag(groups: list[dict]) -> dict:
    df = pd.DataFrame(groups)
    out = dict(groups=int(len(df)), rows=int(df["n_cand"].sum()), rows_per_group=round(float(df["n_cand"].mean()), 1),
               mrr_lib=round(float(df["rr_lib"].mean()), 4), lib_truth_pos=round(float((df["lib_truth"] > 0).mean()), 4),
               ana_truth=round(float(df["ana_truth"].mean()), 4))
    if df["rr_fp"].notna().any():
        out["mrr_fp"] = round(float(df["rr_fp"].mean()), 4)
        out["mrr_fp_by_mode"] = {m: round(float(v), 4) for m, v in df.groupby("mode")["rr_fp"].mean().items()}
    return out


# ---------------------------------------------------------------------------------------------------- merge
def load_parts(paths: list[str]) -> tuple[dict, pd.DataFrame, bool]:
    files = sorted({p for pat in paths for p in glob.glob(pat, recursive=True)})
    assert files, f"нет частей {paths}"
    parts, groups, has_fp = [], [], set()
    seen = set()
    for f in files:
        name = Path(f).name
        assert name not in seen, f"часть {name} дважды во входах"
        seen.add(name)
        z = np.load(f)
        parts.append({k: z[k] for k in z.files if k != "has_fp"})
        has_fp.add(bool(z["has_fp"]))
        groups.append(pd.read_parquet(f[:-len(".npz")] + ".groups.parquet"))
    assert len(has_fp) == 1, "части с FP и без вперемешку"
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(rows["G"], kind="stable")
    rows = {k: v[o] for k, v in rows.items()}
    g = pd.concat(groups, ignore_index=True).sort_values("gid", kind="stable").reset_index(drop=True)
    return rows, g, has_fp.pop()


def assemble(rows: dict, blocks, fp: bool) -> np.ndarray:
    cols = []
    for b in blocks:
        cols.append(rows[("base_fp" if fp else "base_nofp") if b == "base" else b])
    return np.hstack(cols).astype(np.float32)


def pv_rows_mask(G: np.ndarray, max_rows: int) -> np.ndarray:
    """Строки rank_train_ours: целые запросы (QID = G // 2, оба класса), в порядке хеша QID, пока строк ≤ max_rows
    (0 — все). Детерминировано и не зависит от порядка шардов."""
    if not max_rows or len(G) <= max_rows:
        return np.ones(len(G), bool)
    qid = G // 2
    uq, inv, cnt = np.unique(qid, return_inverse=True, return_counts=True)
    order = np.argsort(np.array([stable_hash(f"pv:{int(q)}") for q in uq], np.uint64), kind="stable")
    take = np.zeros(len(uq), bool)
    take[order[np.cumsum(cnt[order]) <= max_rows]] = True
    return take[inv]


def merge(paths: list[str], out: Path, pair_blocks=PAIR_BLOCKS, nofp_blocks=NOFP_BLOCKS,
          pv_max_rows: int = PV_MAX_ROWS) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, groups, has_fp = load_parts(paths)
    G = rows["G"]
    starts = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    assert len(starts) == len(np.unique(G)), "группы не подряд"
    assert len(groups) == len(starts) and (groups["gid"].to_numpy() == G[starts]).all(), "groups ≠ строки"
    common = dict(Y=rows["Y"], G=G)
    np.savez(out / NOFP, X=assemble(rows, nofp_blocks, False), S=rows["S"], Q=rows["Q"],
             blocks=np.array(list(nofp_blocks)), **common)
    written = [NOFP]
    pv = None
    if has_fp:
        keep = pv_rows_mask(G, pv_max_rows)
        Xpv = assemble(rows, PV_BLOCKS, True)
        np.savez(out / RANK_TRAIN, X=Xpv[keep], Y=rows["Y"][keep], M=rows["S"][keep], G=G[keep])
        np.savez(out / FPPAIR, X=assemble(rows, pair_blocks, True), S=rows["S"], Q=rows["Q"],
                 blocks=np.array(list(pair_blocks)), **common)
        written += [RANK_TRAIN, FPPAIR]
        groups["in_pv"] = np.isin(groups["gid"].to_numpy(), np.unique(G[keep]))
        pv = dict(max_rows=int(pv_max_rows), rows=int(keep.sum()), rows_all=int(len(G)),
                  groups=int(groups["in_pv"].sum()), queries=int(groups.loc[groups["in_pv"], "qid"].nunique()))
    groups.to_parquet(out / "e2rows_groups.parquet", index=False)
    mis = groups.drop_duplicates("qid")["n_member_v14_mismatch"] if "n_member_v14_mismatch" in groups else None
    summ = dict(files=written, has_fp=has_fp, rows=int(len(G)), groups=int(len(starts)),
                queries=int(groups["qid"].nunique()), by_class={f"c{c}": int(v) for c, v in groups["cls"].value_counts()
                                                               .sort_index().items()},
                by_mode={str(k): int(v) for k, v in groups["mode"].value_counts().items()},
                by_src_lib={str(k): int(v) for k, v in groups["src_lib"].value_counts().items()},
                nopos_groups=int((groups["n_pos"] == 0).sum()), pv_rows=pv,
                member_v14_mismatch=None if mis is None else dict(queries=int((mis > 0).sum()),
                                                                  members=int(mis.sum())),
                diag={f"c{c}": channel_diag(groups[groups["cls"] == c].to_dict("records"))
                      for c in sorted(groups["cls"].unique())},
                blocks=dict(pv=list(PV_BLOCKS), fppair=list(pair_blocks), nofp=list(nofp_blocks)))
    return summ


def _block_offset(blocks: list[str], name: str) -> int | None:
    return sum(BLOCK_WIDTH[b] for b in blocks[:blocks.index(name)]) if name in blocks else None


def check_outputs(out: Path) -> dict:
    """Форматы рантайма: без object-массивов (np.load без allow_pickle), ширины блоков, G по возрастанию и подряд,
    метки 0/1, классы 0/1, FP-колонки nofp нулевые; rank_train_ours — целые запросы из строк nofp / fppair с тем же
    base, что в fppair."""
    out = Path(out)
    rep = {}
    z = {}
    for name, keys in ((NOFP, {"X", "Y", "S", "G", "blocks"}), (FPPAIR, {"X", "Y", "S", "G", "blocks"}),
                       (RANK_TRAIN, {"X", "Y", "M", "G"})):
        p = out / name
        if not p.exists():
            continue
        f = np.load(p, allow_pickle=False)
        d = {k: f[k] for k in f.files}
        assert keys <= set(d), (name, sorted(d))
        assert all(v.dtype != object for v in d.values()), name
        X, Y, G = d["X"], d["Y"], d["G"]
        assert X.dtype == np.float32 and X.ndim == 2 and len(X) == len(Y) == len(G), name
        assert np.isfinite(X).all(), f"{name}: не конечные признаки"
        assert set(np.unique(Y)) <= {0, 1} and np.all(np.diff(G) >= 0), name
        cls = d.get("S", d.get("M"))
        assert set(np.unique(cls)) <= {0, 1}, name
        blocks = [str(b) for b in d["blocks"]] if "blocks" in d else list(PV_BLOCKS)
        assert X.shape[1] == sum(BLOCK_WIDTH[b] for b in blocks), (name, X.shape, blocks)
        u, first, cnt = np.unique(G, return_index=True, return_counts=True)
        assert len(np.flatnonzero(np.r_[True, G[1:] != G[:-1]])) == len(u), f"{name}: группы не подряд"
        pos = np.add.reduceat(Y.astype(np.int64), first)
        rep[name] = dict(shape=list(X.shape), groups=int(len(u)), blocks=blocks, groups_without_pos=int((pos == 0).sum()),
                         rows_per_group=round(float(cnt.mean()), 1), pos_frac=round(float(Y.mean()), 5))
        z[name] = d
    assert NOFP in z, f"нет {NOFP}"
    nofp = z[NOFP]
    nb = [str(b) for b in nofp["blocks"]]
    o = _block_offset(nb, "base")
    if o is not None:
        assert not nofp["X"][:, [o + c for c in FP_COLS]].any(), "FP-колонки nofp не нулевые"
    if FPPAIR in z:
        d = z[FPPAIR]
        assert np.array_equal(d["G"], nofp["G"]) and np.array_equal(d["Y"], nofp["Y"]), FPPAIR
        assert np.array_equal(d["S"], nofp["S"]), FPPAIR
    if RANK_TRAIN in z:
        rt = z[RANK_TRAIN]
        sel = np.isin(nofp["G"], np.unique(rt["G"]))
        assert np.array_equal(sel, np.isin(nofp["G"] // 2, np.unique(rt["G"] // 2))), "rank_train: не целые запросы"
        assert np.array_equal(nofp["G"][sel], rt["G"]) and np.array_equal(nofp["Y"][sel], rt["Y"]), RANK_TRAIN
        assert np.array_equal(nofp["S"][sel], rt["M"]), RANK_TRAIN
        if FPPAIR in z:
            o = _block_offset([str(b) for b in z[FPPAIR]["blocks"]], "base")
            if o is not None:
                assert np.array_equal(z[FPPAIR]["X"][sel, o:o + 31], rt["X"]), f"{FPPAIR}: base ≠ rank_train"
        rep[RANK_TRAIN]["queries"] = int(len(np.unique(rt["G"] // 2)))
        rep[RANK_TRAIN]["of_rows"] = int(len(sel))
    return rep


# ---------------------------------------------------------------------------------------------------- CV
def _fold_of_qid(qid: np.ndarray, k: int) -> np.ndarray:
    return ((np.asarray(qid, np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32) % np.uint64(k)).astype(np.int64)


def group_rr(score: np.ndarray, Y: np.ndarray, G: np.ndarray) -> dict[int, float]:
    out = {}
    starts = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    ends = np.r_[starts[1:], len(G)]
    for a, b in zip(starts, ends):
        out[int(G[a])] = first_hit_rr(score[a:b], Y[a:b])
    return out


def _pv_features(out: Path, nofp: dict):
    """base с FP для ВСЕХ строк (из fppair: те же G, что nofp) и маска строк rank_train_ours (обучение pv-ранкера рантайма)
    → (X, mask) или (None, None)."""
    if not (out / RANK_TRAIN).exists() or not (out / FPPAIR).exists():
        return None, None
    fz = np.load(out / FPPAIR)
    o = _block_offset([str(b) for b in fz["blocks"]], "base")
    if o is None:
        return None, None
    assert np.array_equal(fz["G"], nofp["G"])
    rt_g = np.unique(np.load(out / RANK_TRAIN)["G"])
    return fz["X"][:, o:o + 31], np.isin(nofp["G"], rt_g)


def cv_eval(out: Path, E, k: int = 3, max_iter: int = 200, seed: int = 0) -> dict:
    """Грубая проверка пользы строк: CV по запросам (оба класса запроса в одном фолде). pv — HGB как fit_pv_rankers
    (CFG.GBM, приоры CFG.W1_PRIORS), обучение — только на строках rank_train_ours (как в рантайме), оценка — на всех
    группах фолда; ours — как fit_rankers (RANK.GBM, RANK.W_A) на nofp; blend — их смесь blend_scores (вес pv 0.88, как
    eng_runner). Ориентиры: только f·z (колонка raw) и только библиотека. MRR — по классам и по режимам запроса."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        return {"skipped": "нет sklearn"}
    out = Path(out)
    nofp = np.load(out / NOFP)
    nofp = {k_: nofp[k_] for k_ in nofp.files}
    G, Y, S = nofp["G"], nofp["Y"], nofp["S"]
    Xpv, in_pv = _pv_features(out, nofp)
    have_pv = Xpv is not None
    Xo = nofp["X"]
    fold = _fold_of_qid(G // 2, k)
    scores = {n: np.zeros(len(G)) for n in (["pv", "fz", "blend"] if have_pv else []) + ["ours", "lib"]}

    def fit_pred(X, W, gbm, tr, te):
        m = HistGradientBoostingClassifier(random_state=seed, **dict(gbm, max_iter=max_iter))
        m.fit(X[tr], Y[tr], sample_weight=W[tr])
        return m.predict_proba(X[te])[:, 1]

    for f in range(k):
        tr, te = fold != f, fold == f
        if not te.any() or not tr.any() or Y[tr].min() == Y[tr].max():
            continue
        scores["ours"][te] = np.mean([fit_pred(Xo, np.where(S == 0, w, 1.0 - w), E.RANK.GBM, tr, te)
                                      for w in E.RANK.W_A], axis=0)
        scores["lib"][te] = Xo[te, 0]
        if have_pv:
            trp = tr & in_pv
            if trp.any() and Y[trp].min() != Y[trp].max():
                scores["pv"][te] = np.mean([fit_pred(Xpv, np.where(S == 0, w, 1.0 - w), E.CFG.GBM, trp, te)
                                            for w in E.CFG.W1_PRIORS], axis=0)
            scores["fz"][te] = -Xpv[te, 16]              # колонка 16 = _rank_norm(f·z): 0 — лучший кандидат
    if have_pv:
        starts = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
        ends = np.r_[starts[1:], len(G)]
        a = {int(G[s]): scores["pv"][s:e] for s, e in zip(starts, ends)}
        b = {int(G[s]): scores["ours"][s:e] for s, e in zip(starts, ends)}
        bl = E.blend_scores(a, b, 0.88)
        scores["blend"] = np.concatenate([bl[int(G[s])] for s in starts])
    cls = pd.Series({int(g): int(c) for g, c in zip(G, S)})
    gp = out / "e2rows_groups.parquet"
    mode = (pd.read_parquet(gp, columns=["gid", "mode"]).set_index("gid")["mode"] if gp.exists()
            else pd.Series("all", index=cls.index))

    def summary(v: pd.Series) -> dict:
        c = cls.reindex(v.index)
        md = mode.reindex(v.index).fillna("?")
        r = dict(all=round(float(v.mean()), 4), n=int(len(v)))
        for ci, nm in ((0, "c1"), (1, "c2")):
            r[nm] = round(float(v[c == ci].mean()), 4) if (c == ci).any() else None
        r["by_mode"] = {str(m): {nm: (round(float(v[(md == m) & (c == ci)].mean()), 4)
                                      if ((md == m) & (c == ci)).any() else None)
                                 for ci, nm in ((0, "c1"), (1, "c2"))} for m in sorted(md.unique())}
        return r

    rep = {n: summary(pd.Series(group_rr(sc, Y, G))) for n, sc in scores.items()}
    return dict(k=k, max_iter=max_iter, pv_train_rows=int(in_pv.sum()) if have_pv else None, mrr=rep)


def fit_timing(out: Path, E, seed: int = 0) -> dict:
    """Одно обучение каждого ранкера рантайма с его параметрами на полном файле (как в подпроцессе E2): HGB pv
    (CFG.GBM, rank_train_ours), HGB ours (RANK.GBM, nofp), LGBMRanker PairTail (параметры fit_lambda_rankers, fppair) →
    секунды и оценка всего обучения (pv × 8, ours × 4, PairTail × 2)."""
    out = Path(out)
    rep = {}
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        HistGradientBoostingClassifier = None
    jobs = [(NOFP, "ours", "S", E.RANK.GBM, len(E.RANK.W_A) * len(E.RANK.SEEDS)),
            (RANK_TRAIN, "pv", "M", E.CFG.GBM, len(E.CFG.W1_PRIORS) * 4)]      # fit_pv_rankers: seeds (0, 1, 2, 3)
    for name, tag, wkey, gbm, n_fit in jobs:
        if HistGradientBoostingClassifier is None or not (out / name).exists():
            continue
        z = np.load(out / name)
        t = time.time()
        try:
            HistGradientBoostingClassifier(random_state=seed, **gbm).fit(
                z["X"], z["Y"], sample_weight=np.where(z[wkey] == 0, 0.35, 0.65))
        except Exception as e:  # noqa: BLE001 — замер не должен ронять сборку
            rep[tag] = dict(error=f"{type(e).__name__}: {e}")
            continue
        s = time.time() - t
        rep[tag] = dict(rows=int(len(z["Y"])), width=int(z["X"].shape[1]), sec_one=round(s, 1), n_fit=n_fit,
                        sec_total=round(s * n_fit, 1))
    if (out / FPPAIR).exists():
        try:
            import lightgbm as lgb
        except ImportError:
            lgb = None
        if lgb is not None:
            # параметры LGBMRanker fit_lambda_rankers в core-API (LGBMRanker требует scikit-learn): то же обучение
            z = np.load(out / FPPAIR)
            _, group = np.unique(z["G"], return_counts=True)
            params = dict(objective="lambdarank", metric="map", eval_at=[1, 5, 25], lambdarank_truncation_level=25,
                          learning_rate=0.035, num_leaves=31, min_child_samples=80, colsample_bytree=0.85,
                          reg_lambda=1.0, seed=20261003, num_threads=0, verbosity=-1)
            t = time.time()
            try:
                lgb.train(params, lgb.Dataset(z["X"], z["Y"], group=group.astype(np.int32),
                                              weight=np.where(z["S"] == 0, PAIR_PRIORS[0], 1.0 - PAIR_PRIORS[0])),
                          num_boost_round=350)
                s = time.time() - t
                rep["pair"] = dict(rows=int(len(z["Y"])), width=int(z["X"].shape[1]), sec_one=round(s, 1),
                                   n_fit=len(PAIR_PRIORS), sec_total=round(s * len(PAIR_PRIORS), 1))
            except Exception as e:  # noqa: BLE001
                rep["pair"] = dict(error=f"{type(e).__name__}: {e}")
    rep["sec_total"] = round(sum(v.get("sec_total", 0.0) for v in rep.values() if isinstance(v, dict)), 1)
    rep["cpu"] = os.cpu_count()
    return rep


# ---------------------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="e2_rows.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="шард: план → запросы → части строк + json")
    r.add_argument("--train", required=True)
    r.add_argument("--pvfp", required=True, help="выход casmi-pvfp-data (ds/spec.npz, up_train/fp_meta.pkl, pool_*)")
    r.add_argument("--engine-dir", required=True, help="каталог с pv.py, pv_fp.py, casmi_engine.py (ENG_FILES E006)")
    r.add_argument("--out", required=True)
    r.add_argument("--models", nargs="*", default=[], help="holdout-FPNet: fp_single_*_h<K>.pt fp_merged_*_h<K>.pt")
    r.add_argument("--no-fp", action="store_true", help="без FP-моделей: только nofp-строки")
    r.add_argument("--assume-holdout", type=int, default=None, help="фолд моделей без meta.args (явно)")
    r.add_argument("--allow-data-mismatch", action="store_true",
                   help="meta.data моделей ≠ <pvfp>/info.json (или нет одного из них) — продолжить (явно)")
    r.add_argument("--folds", type=int, nargs="+", default=[0], help="--no-fp: фолды структур запросов")
    r.add_argument("--bio", default=None, help="каталог bio_* (ChEBI / LIPID MAPS): добавить в пул")
    r.add_argument("--exclude-keys", nargs="*", default=[], help="ключи метрики, не идущие в запросы (псевдотест)")
    r.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    r.add_argument("--np-class1", default=RowCfg.np_class1, choices=["lib", "query"],
                   help="класс 1 np-запроса: lib — убраны все спектры группы в её библиотеке, query — только запросы")
    r.add_argument("--enveda-class1", default=RowCfg.enveda_class1, choices=["query", "lib"],
                   help="класс 1 enveda-запроса: query — убраны только запросы (режим (a) видимого теста), lib — все "
                        "спектры группы в enveda-180 (A/B)")
    r.add_argument("--classes", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    r.add_argument("--keep-nopos", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="только вселенная и план")
    for name, typ in (("n_queries", int), ("shard", int), ("n_shards", int), ("seed", int), ("p_enveda", float),
                      ("w_np", float), ("query_frac", float), ("max_spec", int), ("max_q_np", int), ("min_peaks", int),
                      ("ppm_consistent", float), ("label_tol", float), ("n_analog", int), ("batch", int),
                      ("part_size", int), ("hours", float), ("workers", int), ("frag_timeout", float)):
        r.add_argument("--" + name.replace("_", "-"), type=typ, default=getattr(RowCfg, name))
    m = sub.add_parser("merge", help="части шардов → форматы рантайма")
    m.add_argument("--parts", nargs="+", required=True, help="glob частей e2rows_s*_p*.npz")
    m.add_argument("--out", required=True)
    m.add_argument("--pair-blocks", nargs="+", default=list(PAIR_BLOCKS))
    m.add_argument("--nofp-blocks", nargs="+", default=list(NOFP_BLOCKS))
    m.add_argument("--pv-max-rows", type=int, default=PV_MAX_ROWS,
                   help="строк rank_train_ours не больше (целыми запросами; 0 — все)")
    m.add_argument("--engine-dir", default=None, help="для --cv / --fit-timing (константы ранкеров движка)")
    m.add_argument("--cv", type=int, default=0, help="фолдов CV по запросам (0 — без)")
    m.add_argument("--cv-iter", type=int, default=200)
    m.add_argument("--fit-timing", action="store_true",
                   help="время одного обучения каждого ранкера рантайма на полных файлах (HGB pv, HGB nofp, "
                        "LGBMRanker PairTail) → оценка обучения в E2")
    c = sub.add_parser("check", help="проверка форматов в каталоге")
    c.add_argument("out")
    return ap


def _versions(E) -> dict:
    import numpy
    vers = dict(numpy=numpy.__version__, pandas=pd.__version__, python=sys.version.split()[0],
                numba_stub=bool(getattr(E, "E2ROWS_NUMBA_STUB", False)))
    for mod in ("rdkit", "torch"):
        try:
            vers[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return vers


def cmd_run(a) -> dict:
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_fp and len(a.models) < 2:
        raise SystemExit("нужны --models (single и merged holdout-FPNet) или --no-fp")
    if a.no_fp and a.models:
        raise SystemExit("--no-fp и --models вместе")
    E = import_engine(a.engine_dir)
    cfg = RowCfg(**{k: getattr(a, k) for k in RowCfg.__dataclass_fields__ if hasattr(a, k)})
    cfg.folds, cfg.classes = tuple(a.folds), tuple(sorted(set(a.classes)))
    # пул MetFrag-lite — до torch и библиотеки: fork маленького процесса без потоков
    frag = None if a.dry_run else FragPool(cfg.workers or os.cpu_count() or 1, cfg.frag_timeout)
    try:
        fp_fold = None
        models, minfo = None, {}
        if not a.no_fp:
            holds = {model_holdout(p) for p in a.models}
            fp_fold = holds.pop() if len(holds) == 1 and None not in holds else a.assume_holdout
            if fp_fold is None:
                raise SystemExit(f"фолд моделей не определён (meta.args): {a.models}; укажите --assume-holdout")
            cfg.folds = (fp_fold,)
            models, minfo = load_models(E, a.models, a.device, fp_fold, a.assume_holdout, pvfp_dir=a.pvfp,
                                        allow_data_mismatch=a.allow_data_mismatch)
        excl = load_keys(a.exclude_keys)
        W = World(E, a.train, a.pvfp, a.bio, n_analog=cfg.n_analog)
        if models is not None:
            assert minfo["nbits"] == W.unpacked, f"биты FPNet {minfo['nbits']} ≠ ширина пула {W.unpacked}"
        groups, ustats = W.groups(cfg, fp_fold, excl)
        log(f"вселенная: {json.dumps(ustats)}")
        tasks, skipped = W.plan(groups, cfg, excl)
        mis = [t["n_member_v14_mismatch"] for t in tasks]
        plan = dict(planned=len(tasks), skipped=dict(skipped),
                    by_mode=dict(Counter(t["mode"] for t in tasks)),
                    by_src_lib=dict(Counter(W.lib_names[t["src_lib"]] for t in tasks)),
                    class1_written=int(sum(1 in t["classes"] for t in tasks)),
                    member_v14_mismatch=dict(groups=int(sum(m > 0 for m in mis)), members=int(sum(mis)),
                                             members_total=int(sum(len(t["p_true"]) for t in tasks))),
                    spectra_per_query=round(float(np.mean([len(t["rows"]) for t in tasks])), 2) if tasks else 0.0)
        log(f"план: {json.dumps(plan, ensure_ascii=False)}")
        summ = dict(cfg=asdict(cfg), fp=not a.no_fp, fp_fold=fp_fold, models=minfo, universe=ustats, plan=plan,
                    pool=dict(n=int(len(W.P["keys"])), nbits=W.P["nbits"], unpacked=W.unpacked, n_bio=W.P["n_bio"],
                              bio=a.bio), data_pvfp=data_info(a.pvfp), n_exclude_keys=len(excl),
                    versions=_versions(E), engine={k: sha256(Path(a.engine_dir) / k)[:16] for k in ENGINE_FILES})
        js = out / f"e2rows_s{cfg.shard}.json"

        def report(res: dict) -> None:
            d = dict(summ, **res, seconds=round(time.time() - t0, 1))
            _atomic(js, lambda f: f.write(json.dumps(d, indent=1, ensure_ascii=False, default=str).encode()))

        if a.dry_run:
            summ["partial"] = False
        else:
            report(dict(partial=True, done=0, n_rows=0, files=[]))
            summ.update(run_shard(W, tasks, models, cfg, out, frag=frag, report=report))
    finally:
        if frag is not None:
            frag.close()
    summ["seconds"] = round(time.time() - t0, 1)
    _atomic(js, lambda f: f.write(json.dumps(summ, indent=1, ensure_ascii=False, default=str).encode()))
    log(f"итог шарда {cfg.shard}: " + json.dumps({k: summ.get(k) for k in ("done", "n_rows", "sec_per_query",
                                                                              "errors", "stats", "diag", "frag_pool")},
                                                   ensure_ascii=False, default=str))
    return summ


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "merge":
        summ = merge(a.parts, Path(a.out), tuple(a.pair_blocks), tuple(a.nofp_blocks), pv_max_rows=a.pv_max_rows)
        summ["check"] = check_outputs(Path(a.out))
        if a.cv or a.fit_timing:
            assert a.engine_dir, "--cv / --fit-timing требуют --engine-dir"
            E = import_engine(a.engine_dir)
            if a.cv:
                summ["cv"] = cv_eval(Path(a.out), E, a.cv, a.cv_iter)
            if a.fit_timing:
                summ["fit_timing"] = fit_timing(Path(a.out), E)
        (Path(a.out) / "e2rows_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
        log("merge: " + json.dumps(summ, ensure_ascii=False, default=str)[:4000])
        return summ
    rep = check_outputs(Path(a.out))
    log("check: " + json.dumps(rep, ensure_ascii=False))
    return rep


if __name__ == "__main__":
    main()
