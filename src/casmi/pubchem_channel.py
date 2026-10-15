"""PubChem-канал на нашем FPNet (WP4, план A, docs/compliance-2026-10-15.md): замена pc_runner форков E006.

pc_runner E006 считает z моделями FPNet A+B ahmedberatozer (casmi26-v3-models), к которым нет кода обучения, — по правилу
хоста (2026-10-13/14) это недопуск. Здесь тот же канал собран только из допустимых входов:
- z — логиты нашего FPNet (fpnet_f0..f3 из kratosyan/casmi-artifacts: Morgan r=2, 2048 бит каноничного таутомера;
  обучение — scripts/train_fpnet.py / casmi.fpnet_train), среднее по спектрам молекулы и моделям фолдов;
- хранилище PubChem (данные): зеркало casmi26-pubchem-tier/ в датасете популярности dmitriigluzdov (чистая сборка
  --pc-ours) или сам ahmedberatozer/casmi26-pubchem-tier — pc_mass.npy (нейтральные массы по возрастанию),
  pc_off.npy (смещения, n + 1), pc_smiles.npy (байты SMILES без стереохимии);
- популярность dmitriigluzdov/casmi26-pubchem-popularity-prior (данные, есть build_pop.py): pc_lsid / pc_lpmid (float16,
  строка в строку с хранилищем), pop = lsid + lpmid; по желанию — добавка delta_pc_* (36 тыс. недавних структур);
- пул v2 ahmedberatozer/casmi26-v2-pool (train ∪ COCONUT, данные): pool_meta.parquet (mass по возрастанию, key, smiles).
Алгоритм списка переписан по образцу pc_runner / probe_core2 + V17-патча популярности E006
(canqiang/casmi26-e006-window-40-ice-fallback-true, Apache-2.0; ядро зонда PubChem — ahmedberatozer, MIT с 2026-10-13):
тот же обход по ключам с пропуском пула и повторов, fz_top по сырому f·z, z-оценка + 0.25·pop, S/top_pop первого
элемента и формат выхода. Модель (наш FPNet), фингерпринт (Morgan-2048 вместо 10 226 бит A+B) и best_pool_fz (по
SMILES пула тем же фингерпринтом) — свои.

На молекулу:
1. Мишень — медиана нейтральных масс спектров (casmi.adducts; как E006 — без поправки timsTOF, она включается cfg).
2. Окно PubChem ±10 ppm. f·z — сумма логитов z по включённым битам Morgan r=2 2048 структуры (без канонизации
   таутомера: внутри PubChem она не улучшает ранжирование FPNet, EXPERIMENTS §9). Так как z = log p − log(1 − p),
   f·z = log P(fp | спектр) − Σ log(1 − p): разность f·z двух структур — логарифм отношения их правдоподобий.
   Оговорка: FPNet обучен на битах каноничного таутомера, SMILES train в пуле уже каноничны, PubChem и COCONUT — нет,
   поэтому rel = fz_top − best_pool_fz смещён против PubChem-структур с таутомерными группами (по-разному от молекулы
   к молекуле; калибровка снимает только среднее). cfg.taut_top = N пересчитывает лучшие N обеих сторон по каноничному
   таутомеру; smoke-кернел гоняет псевдотест в обоих вариантах — выбор умолчания по MRR источника и согласию гейта.
3. Короткий список: 5000 лучших по f·z ∪ 200 самых популярных структур окна; sc = z-оценка f·z внутри списка + 0.25·pop.
4. По убыванию sc: ключ метрики (casmi.metric.metric_ik14), пропуск ключей пула и повторов, первые 25 → pc.
5. fz_top — f·z лучшей по f·z структуры вне пула; best_pool_fz — максимум f·z структур пула в окне ±10 ppm
   (пусто — ±30 ppm), тот же z и тот же фингерпринт.

Выход (интерфейс pc_runner, менять нельзя): json {molecule_id: {pc, pc_fz, pc_keys, fz_top, S, top_pop, best_pool_fz,
target}}:
  pc            — SMILES вне пула (≤ 25, лучший первым);
  pc_fz         — их sc (у V17 поле называется так же и тоже хранит sc, не f·z); ICE/GL переставляют группы формулы
                  по z-оценке pc_fz внутри группы, поэтому сдвиг шкалы на них не влияет;
  pc_keys       — ключи метрики pc (сверяются с ключами базового списка при слиянии);
  fz_top, best_pool_fz — f·z (см. «Шкалы»); гейт ячейки слияния берёт rel = fz_top − best_pool_fz;
  S             — sc первого элемента pc; None — окно пусто, 0.0 — все структуры окна в пуле;
  top_pop       — pop первого элемента; target — мишень.
Молекула без логитов или без мишени в json не попадает (как у pc_runner).

Шкалы и калибровка. Гейт слияния c10 (яч. 24) — константы в единицах f·z банка A+B (10 226 бит, сумма двух моделей):
REL_TH 600 (агрессивные слоты), продвижение при rel > 150 (c10; в E006 — 250) или S > S_TAU 6 и pop ≥ POP_TAU 5.
Наш f·z — 2048 бит, одна усреднённая модель: rel — то же отношение правдоподобий, но в другой шкале. Чтобы константы
ноутбука сохранили смысл, раннер пишет калиброванные значения (Calibration, pc_calib.json):
  best_pool_fz = fz_scale · bp_raw,  fz_top = best_pool_fz + g(fz_top_raw − bp_raw)  ⇒  rel ноутбука = g(rel_raw),
g — монотонная кусочно-линейная функция. fit_calibration подбирает её на псевдотесте против дампа канала A+B
(pdump: pc_meta + lib_max) так, чтобы совпали доли молекул гейта (lib_max < 0.9, непустой pc) с rel > REL_TH
(«агрессивные») и доля продвинутых; узлы (0 → 0, t_pro → 150, t_agg → 600) — ноль сохраняет знак «PubChem лучше
пула». Режим quantiles — сопоставление квантилей rel целиком. S — z-оценка, от масштаба не зависит; s_shift выравнивает
медиану её z-части (S − 0.25·top_pop) с A+B и прибавляется к S и ко всем pc_fz (порядок не меняется).
Сырые значения (без калибровки) раннер кладёт в <out>.diag.json — по ним калибровка подбирается и применяется офлайн:

  python -m casmi.pubchem_channel calibrate --ours pc_pseudo.diag.json --ref pseudo_dump.json --answers answers.csv \\
      --out pc_calib.json
  python -m casmi.pubchem_channel apply --ours pc_pseudo.diag.json --calib pc_calib.json --out pc_pseudo_calib.json
Калибровка помнит настройки прогона, на котором её подобрали (info.fit_cfg: cfg без k, instr, модели и их sha256,
delta); раннер сверяет их со своими и при расхождении предупреждает (--strict-calib — падает). Сквозной эффект канала
на псевдотесте офлайн не считается (scripts/pseudo_eval.py повторяет слияние только со списком A+B из дампа) — только
MRR источника (calibrate --answers) и согласие решений гейта с A+B; сквозной замер — прогон форка --pseudo --pc-ours.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

N_BITS = 2048
OUT_FIELDS = ("pc", "pc_fz", "pc_keys", "fz_top", "S", "top_pop", "best_pool_fz", "target")
# гейт ячейки слияния c10 (яч. 24): LIB_TAU, REL_TH, продвижение rel > 150 (E006: 250), S_TAU, POP_TAU
GATE = dict(lib_tau=0.9, rel_th=600.0, rel_promo=150.0, s_tau=6.0, pop_tau=5.0)
REL_NO_POOL = 1e9          # rel ячейки слияния, когда best_pool_fz не конечен


@dataclass
class ChannelCfg:
    ppm: float = 10.0                       # окно PubChem вокруг мишени
    pool_ppm: tuple = (10.0, 30.0)          # окно пула для best_pool_fz; следующее — если предыдущее пусто
    n1: int = 5000                          # короткий список по f·z
    pop_union: int = 200                    # + самые популярные структуры окна
    pop_lam: float = 0.25                   # вес популярности в sc
    k: int = 25                             # длина списка
    taut_top: int = 0                       # f·z по каноничному таутомеру для N лучших (PubChem и пул); 0 — выкл.
    timstof_ppm: bool = False               # поправка прекурсора timsTOF в мишени (casmi.features); E006 — без неё


# ------------------------------------------------------------------------------------------------ хранилища
class PcStore:
    """Структуры в порядке массы: mass (float64 по возрастанию), off (смещения SMILES, n + 1), buf (uint8),
    популярность lsid + lpmid (или нет). Формат ahmedberatozer/casmi26-pubchem-tier и delta_pc_* dmitriigluzdov."""

    def __init__(self, mass, off, buf, lsid=None, lpmid=None):
        self.mass, self.buf = mass, buf
        if len(off) == len(mass):                   # только начала строк — конец последней = длина буфера
            off = np.concatenate([np.asarray(off, np.int64), [len(buf)]])
        if len(off) != len(mass) + 1:
            raise ValueError(f"смещения SMILES не по хранилищу: off {len(off)}, mass {len(mass)}")
        self.off = off
        if (lsid is None) != (lpmid is None):
            raise ValueError("популярность: нужны оба массива lsid и lpmid")
        if lsid is not None and not len(lsid) == len(lpmid) == len(mass):
            raise ValueError(f"популярность не выровнена с хранилищем: lsid {len(lsid)}, lpmid {len(lpmid)}, "
                             f"mass {len(mass)}")
        self.lsid, self.lpmid = lsid, lpmid

    @property
    def has_pop(self) -> bool:
        return self.lsid is not None

    @classmethod
    def load(cls, d, pop_dir=None, prefix: str = "pc_") -> PcStore:
        d = Path(d)
        ld = lambda p, n: np.load(Path(p) / f"{prefix}{n}.npy", mmap_mode="r")  # noqa: E731
        lsid = lpmid = None
        if pop_dir is not None and (Path(pop_dir) / f"{prefix}lsid.npy").exists():
            lsid, lpmid = ld(pop_dir, "lsid"), ld(pop_dir, "lpmid")
        return cls(ld(d, "mass"), ld(d, "off"), ld(d, "smiles"), lsid, lpmid)

    def window(self, target: float, ppm: float) -> tuple[int, int]:
        tol = target * ppm * 1e-6
        return (int(np.searchsorted(self.mass, target - tol, "left")),
                int(np.searchsorted(self.mass, target + tol, "right")))

    def smiles(self, a: int, b: int) -> list[str]:
        if b <= a:
            return []
        o = np.asarray(self.off[a:b + 1]).astype(np.int64)
        raw = bytes(np.asarray(self.buf[o[0]:o[-1]]))
        o -= o[0]
        return [raw[o[i]:o[i + 1]].decode("ascii", "replace") for i in range(b - a)]

    def pop(self, a: int, b: int) -> np.ndarray:
        if not self.has_pop or b <= a:
            return np.zeros(max(b - a, 0), np.float32)
        return np.asarray(self.lsid[a:b], np.float32) + np.asarray(self.lpmid[a:b], np.float32)


class PoolIndex:
    """Пул кандидатов основного списка (pool_meta.parquet пула v2): массы по возрастанию, SMILES, множество ключей."""

    def __init__(self, mass, smiles, keys):
        self.mass = np.asarray(mass, np.float64)
        if not np.all(np.diff(self.mass) >= 0):
            raise ValueError("пул не отсортирован по массе")
        self.smiles = np.asarray(smiles, dtype=object)
        self.keys = {k for k in keys if isinstance(k, str)}

    @classmethod
    def load(cls, path) -> PoolIndex:
        m = pd.read_parquet(path, columns=["mass", "key", "smiles"])
        return cls(m["mass"].to_numpy(np.float64), m["smiles"].to_numpy(object), m["key"].tolist())

    def window(self, target: float, ppms) -> tuple[list[str], float | None]:
        for ppm in ppms:
            tol = target * ppm * 1e-6
            a = int(np.searchsorted(self.mass, target - tol, "left"))
            b = int(np.searchsorted(self.mass, target + tol, "right"))
            if b > a:
                return [str(s) for s in self.smiles[a:b]], float(ppm)
        return [], None


# ------------------------------------------------------------------------------------------------ химия
_RD: dict = {}


def _rd() -> dict:
    if not _RD:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog("rdApp.*")
        _RD.update(Chem=Chem, gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS),
                   te=rdMolStandardize.TautomerEnumerator())
    return _RD


def fz_scores(smiles: list[str], z: np.ndarray, taut: bool = False) -> np.ndarray:
    """f·z каждой структуры: сумма z по включённым битам Morgan r=2 2048; NaN — SMILES не разобран.
    taut: биты каноничного таутомера (как morgan2048_taut.npy, scripts/build_fingerprints.py --taut)."""
    r = _rd()
    Chem, gen, te = r["Chem"], r["gen"], r["te"]
    z = np.asarray(z, np.float64)
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        if taut:
            try:
                m = te.Canonicalize(m)
            except Exception:  # noqa: BLE001 — редкие сбои канонизации: остаётся исходная молекула
                pass
        out[i] = float(z[list(gen.GetFingerprint(m).GetOnBits())].sum())
    return out


def metric_key(smiles: str) -> str | None:
    """Ключ метрики (официальная канонизация: без стереохимии → таутомер → InChIKey[:14])."""
    from casmi.metric import metric_ik14
    return metric_ik14(smiles)


def _taut_rescore(fz: np.ndarray, smiles: list[str], z: np.ndarray, top: int) -> np.ndarray:
    """f·z лучших top структур — по каноничному таутомеру (остальные без изменений)."""
    ok = np.flatnonzero(np.isfinite(fz))
    if top <= 0 or len(ok) == 0:
        return fz
    sel = ok[np.argsort(-fz[ok], kind="stable")[:top]]
    fz = fz.copy()
    fz[sel] = fz_scores([smiles[i] for i in sel], z, taut=True)
    return fz


def best_pool_fz(z: np.ndarray, target: float, pool: PoolIndex, cfg: ChannelCfg) -> tuple[float, int, float | None]:
    """(max f·z структур пула в окне, размер окна, ppm окна); пустое окно или ничего не разобрано — NaN."""
    smis, ppm = pool.window(target, cfg.pool_ppm)
    if not smis:
        return float("nan"), 0, None
    fz = _taut_rescore(fz_scores(smis, z), smis, z, cfg.taut_top)   # тот же пересчёт, что у PubChem-стороны
    return (float(np.nanmax(fz)) if np.isfinite(fz).any() else float("nan")), len(smis), ppm


# По образцу probe_one из V17_PATCH E006 (canqiang, Apache-2.0; ядро зонда — ahmedberatozer, MIT): кэш ключей, fz_top —
# лучшая по сырому f·z структура вне пула, z-оценка (+1e-9) + pop_lam·pop, устойчивая сортировка, пропуск повторов и
# пула, S/top_pop — у первого элемента списка. Своё: f·z нашего FPNet по Morgan-2048, популярность по частям хранилища.
def run_molecule(z: np.ndarray, target: float, stores: list[PcStore], pool: PoolIndex, cfg: ChannelCfg,
                 key_fn=metric_key) -> tuple[dict, dict]:
    """Список PubChem одной молекулы. → (запись выхода без target, диагностика). Значения сырые (без калибровки)."""
    t0 = time.time()
    if np.shape(z) != (N_BITS,):                    # иной длины z индексировался бы битами Morgan-2048 молча
        raise ValueError(f"логиты длины {np.shape(z)}, нужно ({N_BITS},)")
    smis: list[str] = []
    pops = []
    for st in stores:
        a, b = st.window(float(target), cfg.ppm)
        smis += st.smiles(a, b)
        pops.append(st.pop(a, b))                   # часть без популярности (delta без delta_pc_lsid) — нули
    pop = np.concatenate(pops) if pops else np.zeros(0, np.float32)
    use_pop = any(st.has_pop for st in stores) and cfg.pop_lam > 0
    bp, n_pw, pw_ppm = best_pool_fz(z, float(target), pool, cfg)
    rec = dict(pc=[], pc_fz=[], pc_keys=[], fz_top=None, S=None, top_pop=0.0, best_pool_fz=bp)
    diag = dict(n_window=len(smis), n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0,
                n_pool_window=n_pw, pool_ppm=pw_ppm)

    def done():
        diag["secs"] = round(time.time() - t0, 3)
        return rec, diag

    if not smis:
        return done()
    fz = fz_scores(smis, z)
    cand = np.flatnonzero(np.isfinite(fz))
    n1 = min(cfg.n1, len(cand))
    diag["n_pass1"] = n1
    if n1 == 0:
        return done()
    top = cand[np.argpartition(-fz[cand], n1 - 1)[:n1]] if n1 < len(cand) else cand
    if use_pop and cfg.pop_union > 0:
        ku = min(cfg.pop_union, len(cand))
        top = np.union1d(top, cand[np.argpartition(-pop[cand], ku - 1)[:ku]])
    idx = np.unique(top)                                    # по возрастанию: порядок при равных оценках детерминирован
    f = _taut_rescore(fz[idx], [smis[i] for i in idx], z, cfg.taut_top)
    diag["n_pass2"] = len(idx)
    keys: dict[int, str | None] = {}

    def key(j: int) -> str | None:
        if j not in keys:
            keys[j] = key_fn(smis[idx[j]])
            diag["n_keyed"] += 1
        return keys[j]

    for j in np.argsort(-f, kind="stable"):                 # величина гейта: лучшая по f·z структура вне пула
        k = key(int(j))
        if k is not None and k not in pool.keys:
            rec["fz_top"] = float(f[j])
            break
    p = pop[idx] if use_pop else np.zeros(len(idx), np.float32)
    sc = (f - f.mean()) / (f.std() + 1e-9) + (cfg.pop_lam * p if use_pop else 0.0)
    seen: set = set()
    for j in np.argsort(-sc, kind="stable"):
        k = key(int(j))
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in pool.keys:
            diag["n_in_pool"] += 1
            continue
        rec["pc"].append(smis[idx[j]])
        rec["pc_fz"].append(float(sc[j]))
        rec["pc_keys"].append(k)
        if len(rec["pc"]) == 1:
            rec["top_pop"] = float(p[j])
        if len(rec["pc"]) >= cfg.k:
            break
    diag["n_listed"] = len(rec["pc"])
    rec["S"] = rec["pc_fz"][0] if rec["pc"] else 0.0
    return done()


# ------------------------------------------------------------------------------------------------ все молекулы
_W: dict = {}
SKIP_DEADLINE = "срок"         # причина снятия молекулы по сроку (не ошибка: слияние оставит ей базовый список)


class WorkerInitError(RuntimeError):
    """Процесс-обработчик не смог прочитать входы, хотя главный процесс их прочитал (окружение дочернего процесса)."""


def _init_worker(paths: dict, cfg: dict, code_dir: str | None = None) -> None:
    try:
        if code_dir and code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        _W["cfg"] = ChannelCfg(**{**cfg, "pool_ppm": tuple(cfg["pool_ppm"])})
        _W["stores"] = load_stores(paths)
        _W["pool"] = PoolIndex.load(paths["pool_meta"])
    except Exception as e:  # noqa: BLE001 — ошибку отдаёт первая же задача (исключение здесь ломало бы пул без текста)
        _W["init_error"] = repr(e)


def _safe_molecule(mid, target, z, stores, pool, cfg, key_fn=metric_key):
    """run_molecule с перехватом ошибок: сбой молекулы не роняет канал (её нет в выходе, ошибка — в диагностике)."""
    try:
        return mid, *run_molecule(z, target, stores, pool, cfg, key_fn)
    except Exception as e:  # noqa: BLE001
        return mid, None, dict(error=repr(e))


def _worker_task(task):
    mid, target, z = task
    if "init_error" in _W:
        return mid, None, dict(error=f"init: {_W['init_error']}", init_error=True)
    return _safe_molecule(mid, target, z, _W["stores"], _W["pool"], _W["cfg"])


def load_stores(paths: dict) -> list[PcStore]:
    """Основное хранилище PubChem (+ delta_pc_* из папки популярности, если paths['delta'])."""
    stores = [PcStore.load(paths["pc_dir"], paths.get("pop_dir"))]
    if paths.get("delta"):
        if not paths.get("pop_dir"):
            raise ValueError("--delta: нет папки популярности (delta_pc_* лежат в ней)")
        stores.append(PcStore.load(paths["pop_dir"], paths["pop_dir"], prefix="delta_pc_"))
    return stores


def check_inputs(paths: dict) -> tuple[list[PcStore], PoolIndex, dict]:
    """Входы канала в главном процессе, до запуска обработчиков: нет файла или колонки, популярность не выровнена,
    хранилище или пул не отсортированы — ошибка сразу и с понятным текстом. → (хранилища, пул, сводка входов)."""
    stores = load_stores(paths)
    for st in stores:
        probe = np.asarray(st.mass[::max(1, len(st.mass) // 100_000)])   # выборка: полный проход по 105 млн не нужен
        if not np.all(np.diff(probe) >= 0):
            raise ValueError("хранилище PubChem не отсортировано по массе")
    pool = PoolIndex.load(paths["pool_meta"])
    info = dict(pc_dir=str(paths["pc_dir"]), pop_dir=None if not paths.get("pop_dir") else str(paths["pop_dir"]),
                n_store=[int(len(st.mass)) for st in stores], store_pop=[st.has_pop for st in stores],
                n_pool=int(len(pool.mass)), n_pool_keys=len(pool.keys))
    return stores, pool, info


def _kill_executor(ex) -> None:
    """Остановить ProcessPoolExecutor сразу: зависший процесс держал бы shutdown(wait=True) и выход интерпретатора."""
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001 — процесс уже завершился
            pass
    for p in procs:
        p.join(timeout=10)


def pool_run(fn, items: list, workers: int, initializer=None, initargs=(), start_method: str = "spawn",
             deadline_at: float | None = None, on_result=None, log=print, max_restarts: int = 20) -> tuple[dict, dict]:
    """fn(item) по процессам (ProcessPoolExecutor). → ({индекс: результат}, {индекс: причина потери}).

    - в работе не больше workers задач: гибель процесса (OOM, segfault RDKit) теряет только их. Executor тогда
      пересоздаётся, потерянные задачи («подозреваемые») идут заново по одной; задача, при которой процесс погиб в
      одиночку, снимается с причиной. Перезапусков не больше max_restarts, дальше остаток снимается;
    - deadline_at (time.time()): по сроку задачи в работе и в очереди снимаются (SKIP_DEADLINE), процессы убиваются —
      зависший тоже, готовые результаты остаются;
    - on_result(индекс, результат) — сразу по готовности, в порядке завершения; его исключение останавливает всё;
    - исключение fn — причина потери этой задачи, пул не пересоздаётся."""
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    ctx = mp.get_context(start_method)
    queue, suspects = list(range(len(items))), set()
    out, lost = {}, {}
    restarts = 0

    def take(f, i) -> bool:
        """Результат готовой задачи; False — процесс погиб."""
        e = f.exception()
        if isinstance(e, BrokenProcessPool):
            return False
        suspects.discard(i)
        if e is not None:
            lost[i] = f"{type(e).__name__}: {e}"
        else:
            out[i] = f.result()
            if on_result is not None:
                on_result(i, out[i])
        return True

    while queue:
        ex = ProcessPoolExecutor(workers, mp_context=ctx, initializer=initializer, initargs=initargs)
        live: dict = {}
        clean = False
        try:
            while queue or live:
                while queue and len(live) < workers and not suspects & set(live.values()) \
                        and not (queue[0] in suspects and live):      # подозреваемый — только в одиночку
                    i = queue.pop(0)
                    live[ex.submit(fn, items[i])] = i
                left = None if deadline_at is None else deadline_at - time.time()
                fin = wait(list(live), timeout=left, return_when=FIRST_COMPLETED)[0] \
                    if left is None or left > 0 else set()
                if not fin:                                 # срок вышел (и при зависшем процессе)
                    for f, i in list(live.items()):
                        if not (f.done() and take(f, i)):
                            lost[i] = SKIP_DEADLINE
                    for i in queue:
                        lost[i] = SKIP_DEADLINE
                    log(f"  пул: срок вышел, снято {sum(v == SKIP_DEADLINE for v in lost.values())}")
                    queue, live = [], {}
                    break
                dead = []
                for f in fin:
                    i = live.pop(f)
                    if not take(f, i):
                        dead.append(i)
                if dead:                                   # пул сломан: задачи в работе потеряны вместе с ним
                    wait(list(live), timeout=5)
                    dead += [i for f, i in live.items() if not (f.done() and take(f, i))]
                    live = {}
                    restarts += 1
                    if len(dead) == 1:
                        lost[dead[0]] = "процесс-обработчик погиб на этой задаче"
                        suspects.discard(dead[0])
                        log(f"  пул: процесс погиб на задаче {dead[0]} — снята")
                    else:
                        suspects.update(dead)
                        queue = sorted(dead) + queue
                        log(f"  пул: процесс погиб, задачи {sorted(dead)} — заново по одной")
                    if restarts > max_restarts:
                        for i in queue:
                            lost[i] = "процессы гибнут: перезапусков больше max_restarts"
                        log(f"  пул: перезапусков больше {max_restarts}, снято {len(queue)}")
                        queue = []
                    break
            else:
                clean = True
        finally:
            if clean:
                ex.shutdown(wait=True)
            else:
                _kill_executor(ex)
    return out, lost


def run_channel(tasks: list[tuple[str, float, np.ndarray]], paths: dict, cfg: ChannelCfg, workers: int = 4,
                deadline_s: float | None = None, log=None, start_method: str = "spawn",
                key_fn=metric_key, info: dict | None = None) -> tuple[dict, dict]:
    """tasks: (molecule_id, мишень, z). paths: pc_dir, pop_dir, pool_meta, delta. → ({mid: запись}, {mid: диагностика})
    в порядке tasks; записи без target и без калибровки. Входы проверяются в главном процессе до запуска обработчиков
    (check_inputs; сводка — в info). deadline_s: по сроку оставшиеся молекулы снимаются (диагностика skipped; в выходе
    их нет — слияние оставит им базовый список). Сбой молекулы или гибель процесса на ней — error в диагностике.
    Процессы — spawn: в раннере перед ними работал torch (fork после OpenMP опасен)."""
    t0 = time.time()
    log = log or (lambda *a: print(*a, flush=True))
    bad = [(m, np.shape(z)) for m, _, z in tasks if np.shape(z) != (N_BITS,)]
    if bad:
        raise ValueError(f"логиты не длины {N_BITS} у {len(bad)} молекул, например {bad[0]}")
    stores, pool, inp = check_inputs(paths)
    if info is not None:
        info.update(inp)
    log(f"  pubchem: входы {inp}")
    res, diag = {}, {}
    deadline_at = None if deadline_s is None else t0 + deadline_s

    def put(mid, rec, d):
        diag[mid] = d
        if rec is not None:
            res[mid] = rec
        else:
            log(f"  pubchem: ошибка {mid}: {d.get('error')}")
        if len(diag) % 25 == 0 or len(diag) == len(tasks):
            log(f"  pubchem {len(diag)}/{len(tasks)} {time.time() - t0:.0f}s")

    if workers <= 1:
        for k, (mid, target, z) in enumerate(tasks):
            if deadline_at is not None and time.time() > deadline_at:
                for m, _, _ in tasks[k:]:
                    diag[m] = dict(skipped=SKIP_DEADLINE)
                log(f"  pubchem: срок {deadline_s:.0f}s вышел, пропущено {len(tasks) - k}")
                break
            put(*_safe_molecule(mid, target, z, stores, pool, cfg, key_fn))
    else:
        if key_fn is not metric_key:
            raise ValueError("в процессах — только ключ метрики")
        del stores, pool                            # обработчики читают входы сами
        code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # без resolve: casmi бывает симлинком

        def on_result(i, r):
            mid, rec, d = r
            if d.get("init_error"):
                raise WorkerInitError(f"обработчик PubChem-канала не инициализирован: {d['error']}")
            put(mid, rec, d)

        _, lost = pool_run(_worker_task, tasks, workers, _init_worker, (paths, asdict(cfg), code_dir), start_method,
                           deadline_at, on_result, log)
        for i, why in sorted(lost.items()):
            mid = tasks[i][0]
            diag[mid] = dict(skipped=why) if why == SKIP_DEADLINE else dict(error=why)
            if why != SKIP_DEADLINE:
                log(f"  pubchem: ошибка {mid}: {why}")
        n_skip = sum(why == SKIP_DEADLINE for why in lost.values())
        if n_skip:
            log(f"  pubchem: срок {deadline_s:.0f}s вышел, пропущено {n_skip}")
    pos = {m: i for i, (m, _, _) in enumerate(tasks)}
    by_task = lambda d: {m: d[m] for m in sorted(d, key=pos.__getitem__)}  # noqa: E731
    return by_task(res), by_task(diag)


def molecule_targets(test: pd.DataFrame, timstof: bool = False) -> dict[str, float]:
    """{molecule_id: медиана нейтральных масс спектров} в порядке первого появления; без конечной массы — пропуск."""
    out = {}
    for mid, g in test.groupby("molecule_id", sort=False):
        if timstof:
            from casmi.features import query_neutral_masses
            nm = np.asarray(query_neutral_masses(g), np.float64)
        else:
            from casmi.adducts import neutral_mass
            nm = np.array([neutral_mass(p, a, None) for p, a in zip(g["precursor_mz"], g["adduct"])], np.float64)
        nm = nm[np.isfinite(nm)]
        if len(nm):
            out[str(mid)] = float(np.median(nm))
    return out


def fpnet_logits(test: pd.DataFrame, models_dir, device: str = "auto", name: str = "fpnet",
                 instr: str | None = None) -> tuple[dict[str, np.ndarray], list[int]]:
    """Логиты нашего FPNet по молекулам (среднее по спектрам и моделям <name>_f*.pt). instr — токен прибора для всех
    спектров (CASMI_FPNET_INSTR, H12: на LB ничья); None — как в данных. Длина логитов не N_BITS — ошибка."""
    import torch
    from casmi.fpnet_model import Predictor
    if instr:
        os.environ["CASMI_FPNET_INSTR"] = instr
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    pred = Predictor.load(Path(models_dir), dev, name)
    lg = pred.molecule_logits(test.reset_index(drop=True))
    folds = sorted(pred.models)
    del pred
    if dev == "cuda":                               # память GPU — следующим ячейкам ноутбука (ICE/GL)
        torch.cuda.empty_cache()
    out = {str(m): np.asarray(v, np.float32) for m, v in lg.items()}
    bad = {np.shape(v) for v in out.values()} - {(N_BITS,)}
    if bad:
        raise ValueError(f"модели {name}_f* в {models_dir} дают логиты {sorted(bad)}, канал ждёт ({N_BITS},)")
    return out, folds


def model_hashes(models_dir, name: str = "fpnet", folds=None) -> dict[str, str]:
    """sha256 файлов <name>_f<k>.pt (folds — какие загрузил Predictor; None — все): какими весами посчитан z."""
    import hashlib
    out = {}
    for p in sorted(Path(models_dir).glob(f"{name}_f*.pt")):
        k = p.stem[len(name) + 2:]
        if not k.isdigit() or (folds is not None and int(k) not in set(folds)):
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[p.name] = h.hexdigest()
    return out


# датасеты, которые ищутся первыми при нескольких совпадениях (find() E006 брал самый короткий путь — чужой файл с тем
# же именем подхватился бы молча): модели — наш kratosyan/casmi-artifacts; хранилище — зеркало рядом с популярностью
PREFER = dict(models="casmi-artifacts", pc_dir="popularity-prior", pop_dir="popularity-prior")


def discover(root: str = "/kaggle/input", name: str = "fpnet", prefer: dict | None = None) -> dict:
    """Входы канала в подключённых датасетах: среди совпадений — сначала пути с подстрокой prefer[вход] (PREFER), затем
    самый короткий путь. Нет файла — None."""
    prefer = {**PREFER, **(prefer or {})}

    def find(pat, key=None):
        hits = sorted(glob.glob(f"{root}/**/{pat}", recursive=True), key=len)
        pref = [h for h in hits if key and prefer.get(key) and prefer[key] in h]
        return (pref or hits or [None])[0]
    d = lambda p: os.path.dirname(p) if p else None  # noqa: E731
    return dict(models=d(find(f"{name}_f0.pt", "models")), pool_meta=find("pool_meta.parquet"),
                pc_dir=d(find("pc_smiles.npy", "pc_dir")), pop_dir=d(find("pc_lsid.npy", "pop_dir")))


# ------------------------------------------------------------------------------------------------ калибровка
@dataclass
class Calibration:
    """rel ноутбука = g(rel_raw), g — кусочно-линейная по узлам (rel_x → rel_y) с линейным продолжением крайних
    отрезков; best_pool_fz = fz_scale · bp_raw; S и pc_fz сдвигаются на s_shift. По умолчанию — тождество."""
    rel_x: list = field(default_factory=lambda: [0.0, 1.0])
    rel_y: list = field(default_factory=lambda: [0.0, 1.0])
    fz_scale: float = 1.0
    s_shift: float = 0.0
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        x, y = np.asarray(self.rel_x, float), np.asarray(self.rel_y, float)
        assert len(x) == len(y) >= 2 and np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0), (self.rel_x, self.rel_y)

    def rel(self, r: float) -> float:
        if r is None or not math.isfinite(r):
            return r
        x, y = np.asarray(self.rel_x, float), np.asarray(self.rel_y, float)
        if r <= x[0]:
            return float(y[0] + (r - x[0]) * (y[1] - y[0]) / (x[1] - x[0]))
        if r >= x[-1]:
            return float(y[-1] + (r - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]))
        return float(np.interp(r, x, y))

    def apply(self, rec: dict) -> dict:
        """Сырая запись → запись в шкале A+B (rel ноутбука = g(rel_raw)); target и списки не меняются."""
        out = dict(rec)
        bp, ft = rec.get("best_pool_fz"), rec.get("fz_top")
        bp_ok = bp is not None and math.isfinite(bp)
        out["best_pool_fz"] = self.fz_scale * bp if bp_ok else bp
        if ft is not None:
            out["fz_top"] = out["best_pool_fz"] + self.rel(ft - bp) if bp_ok else self.fz_scale * ft
        out["pc_fz"] = [v + self.s_shift for v in rec.get("pc_fz", [])]
        if rec.get("S") is not None and rec.get("pc"):
            out["S"] = rec["S"] + self.s_shift
        return out

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False, default=float))

    @classmethod
    def load(cls, path) -> Calibration:
        return cls(**json.loads(Path(path).read_text()))


SIG_CFG_SKIP = ("k",)       # длина списка не меняет сырые f·z, S и top_pop


def run_signature(meta: dict) -> dict:
    """Настройки прогона раннера, от которых зависят сырые fz_top / best_pool_fz / S (meta из <out>.diag.json):
    cfg без k, токен прибора, модели (фолды, sha256), delta. Плоский словарь — для сверки калибровки с прогоном."""
    sig = {f"cfg.{k}": v for k, v in (meta.get("cfg") or {}).items() if k not in SIG_CFG_SKIP}
    sig.update(instr=meta.get("instr"), name=meta.get("name"), models=meta.get("models"),
               model_sha256=meta.get("model_sha256"), delta=bool((meta.get("paths") or {}).get("delta")))
    return json.loads(json.dumps(sig, default=float))      # кортежи → списки: сравнение с прочитанным из json


def signature_diff(fit: dict, cur: dict) -> list[str]:
    """Расхождения настроек: прогон, на котором подобрана калибровка (fit), против текущего (cur)."""
    cur = json.loads(json.dumps(cur, default=float))
    return [f"{k}: калибровка {fit.get(k)!r}, прогон {cur.get(k)!r}" for k in sorted(set(fit) | set(cur))
            if fit.get(k) != cur.get(k)]


def gate_rel(p: dict) -> float:
    """rel ячейки слияния c10: (fz_top, а если его нет — pc_fz[0]) − best_pool_fz; не конечный best_pool_fz — 1e9."""
    bp = p.get("best_pool_fz")
    if bp is None or not math.isfinite(bp):
        return REL_NO_POOL
    ft = p["fz_top"] if p.get("fz_top") is not None else (p["pc_fz"][0] if p.get("pc_fz") else float("nan"))
    return ft - bp


def gate_decision(p: dict | None, lib: float | None, gate: dict | None = None) -> tuple[str, bool]:
    """Решение гейта слияния c10 (яч. 24) по одной молекуле: (no_pc | untouched | gentle | aggressive, продвинута ли).
    lib — максимум библиотечного сходства базы (None — гейт пройден)."""
    g = {**GATE, **(gate or {})}
    if p is None or not p.get("pc"):
        return "no_pc", False
    if lib is not None and lib >= g["lib_tau"]:
        return "untouched", False
    rel = gate_rel(p)
    S, pop = p.get("S"), float(p.get("top_pop") or 0.0)
    promo = (S is not None and float(S) > g["s_tau"] and pop >= g["pop_tau"]) or rel > g["rel_promo"]
    return ("aggressive" if rel > g["rel_th"] else "gentle"), bool(promo)


def gate_stats(recs: dict, lib_max: dict | None = None, gate: dict | None = None) -> dict:
    """Решения гейта слияния c10 по молекулам recs (как в яч. 24): no_pc / untouched / gentle / aggressive и promoted.
    lib_max: {mid: максимум библиотечного сходства базы}; None — все молекулы проходят гейт."""
    st = dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0)
    for mid, p in recs.items():
        cat, promo = gate_decision(p, None if lib_max is None else lib_max.get(mid, 0.0), gate)
        st[cat] += 1
        st["promoted"] += promo
    n = st["gentle"] + st["aggressive"]
    st["gated"] = n
    st["share_aggressive"] = st["aggressive"] / n if n else float("nan")
    st["share_promoted"] = st["promoted"] / n if n else float("nan")
    return st


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Ранговая корреляция Спирмена (без поправки на равные значения); < 3 точек — NaN."""
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def gate_agreement(ours: dict, ref: dict, mids, gate: dict | None = None) -> dict:
    """Согласие решений гейта с эталоном по молекулам mids (обе записи прошли гейт): доля совпавших «агрессивных» и
    «продвинутых» решений, ранговая корреляция rel (молекулы с конечным rel у обоих)."""
    da = [gate_decision(ours[m], None, gate) for m in mids]
    dr = [gate_decision(ref[m], None, gate) for m in mids]
    ra = np.array([gate_rel(ours[m]) for m in mids], float)
    rr = np.array([gate_rel(ref[m]) for m in mids], float)
    fin = (ra < 1e8) & (rr < 1e8) & np.isfinite(ra) & np.isfinite(rr)
    n = len(da)
    share = lambda v: sum(v) / n if n else float("nan")  # noqa: E731
    return dict(n=n, agree_aggressive=share((a[0] == "aggressive") == (r[0] == "aggressive") for a, r in zip(da, dr)),
                agree_promoted=share(a[1] == r[1] for a, r in zip(da, dr)),
                both_promoted=sum(a[1] and r[1] for a, r in zip(da, dr)), rel_spearman=_rank_corr(ra[fin], rr[fin]),
                n_rel=int(fin.sum()))


def _gated(recs: dict, lib_max: dict | None, lib_tau: float) -> set:
    return {m for m, p in recs.items() if p and p.get("pc") and (lib_max is None or lib_max.get(m, 0.0) < lib_tau)}


def _share_threshold(v: np.ndarray, share: float) -> float:
    """Порог t: доля v > t ближе всего к share (значения ≥ 1e8 — «пула нет», всегда выше порога)."""
    n = len(v)
    fin = np.sort(v[v < 1e8])[::-1]
    j = int(round(share * n)) - int((v >= 1e8).sum())       # сколько конечных значений должно оказаться выше
    if len(fin) == 0:
        return 0.0
    if j <= 0:
        return float(fin[0])
    if j >= len(fin):
        return float(fin[-1] - abs(fin[-1]) * 0.01 - 1.0)
    return float(0.5 * (fin[j - 1] + fin[j]))


def _promo_threshold(rel: np.ndarray, sfire: np.ndarray, share: float) -> float:
    """Порог rel, при котором доля (sfire | rel > t) ближе всего к share; среди равных — середина интервала."""
    fin = np.unique(rel[rel < 1e8])
    if len(fin) == 0:
        return 0.0
    cands = np.concatenate([[fin[0] - abs(fin[0]) * 0.01 - 1.0], 0.5 * (fin[1:] + fin[:-1]), [fin[-1]]])
    sh = np.array([np.mean(sfire | (rel > t)) for t in cands])
    d = np.abs(sh - share)
    best = np.flatnonzero(d <= d.min() + 1e-12)
    return float(cands[best[len(best) // 2]])


def fit_calibration(ours_raw: dict, ref: dict, lib_max: dict | None = None, gate: dict | None = None,
                    mode: str = "anchors", s_mode: str = "median", pop_lam: float = 0.25) -> Calibration:
    """Калибровка шкалы нашего канала под гейт A+B по общему набору молекул (псевдотест).

    ours_raw / ref: {mid: запись выхода} (у ref нужны fz_top, best_pool_fz, S, top_pop и непустой pc); lib_max —
    у обоих один (база не зависит от PubChem-канала). Берутся молекулы, прошедшие гейт у обоих (lib_max < LIB_TAU,
    непустой pc). mode='anchors': g(0) = 0, g(t_pro) = rel_promo, g(t_agg) = rel_th, где t_agg даёт ту же долю
    «агрессивных», а t_pro (после сдвига S) — ту же долю продвинутых, что у ref; если 0 < t_pro < t_agg не выполнено,
    узел 0 → 0 опускается. mode='quantiles': узлы — квантили 5…95% конечных rel. s_mode='median' — сдвиг S по медиане
    z-части (S − pop_lam·top_pop), 'none' — без сдвига."""
    g = {**GATE, **(gate or {})}
    if not g["rel_promo"] < g["rel_th"]:
        raise ValueError(f"порог продвижения {g['rel_promo']} должен быть ниже REL_TH {g['rel_th']}")
    mids = sorted(_gated(ours_raw, lib_max, g["lib_tau"]) & _gated(ref, lib_max, g["lib_tau"]))
    if len(mids) < 10:
        raise ValueError(f"мало общих молекул для калибровки: {len(mids)}")
    r_ref = np.array([gate_rel(ref[m]) for m in mids])
    r_our = np.array([gate_rel(ours_raw[m]) for m in mids])
    S = lambda d, m: float(d[m]["S"]) if d[m].get("S") is not None else float("nan")  # noqa: E731
    S_ref, S_our = np.array([S(ref, m) for m in mids]), np.array([S(ours_raw, m) for m in mids])
    pop_ref = np.array([float(ref[m].get("top_pop") or 0.0) for m in mids])
    pop_our = np.array([float(ours_raw[m].get("top_pop") or 0.0) for m in mids])
    s_shift = 0.0
    if s_mode == "median":
        zr, zo = S_ref - pop_lam * pop_ref, S_our - pop_lam * pop_our
        if np.isfinite(zr).any() and np.isfinite(zo).any():
            s_shift = float(np.nanmedian(zr) - np.nanmedian(zo))
    elif s_mode != "none":
        raise ValueError(s_mode)
    fire = lambda s, p: (np.nan_to_num(s, nan=-np.inf) > g["s_tau"]) & (p >= g["pop_tau"])  # noqa: E731
    sfire_ref, sfire_our = fire(S_ref, pop_ref), fire(S_our + s_shift, pop_our)
    share_agg = float(np.mean(r_ref > g["rel_th"]))
    share_pro = float(np.mean(sfire_ref | (r_ref > g["rel_promo"])))
    t_agg = _share_threshold(r_our, share_agg)
    t_pro = _promo_threshold(r_our, sfire_our, share_pro)
    note = mode
    if mode == "quantiles":
        q = np.linspace(0.05, 0.95, 19)
        fo, fr = r_our[r_our < 1e8], r_ref[r_ref < 1e8]
        x, y = (np.quantile(fo, q), np.quantile(fr, q)) if len(fo) >= 2 and len(fr) >= 2 else (np.zeros(1),) * 2
        keep = [0]
        for i in range(1, len(x)):
            if x[i] > x[keep[-1]] and y[i] > y[keep[-1]]:
                keep.append(i)
        x, y = list(x[keep]), list(y[keep])
        if len(x) < 2:
            x, y, note = [0.0, 1.0], [0.0, 1.0], "quantiles: вырождено, тождество"
    elif mode == "anchors":
        if 0 < t_pro < t_agg:
            x, y = [0.0, t_pro, t_agg], [0.0, g["rel_promo"], g["rel_th"]]
        elif t_pro < t_agg:
            x, y, note = [t_pro, t_agg], [g["rel_promo"], g["rel_th"]], "anchors без 0 → 0 (t_pro ≤ 0)"
        elif t_agg > 0:
            x, y, note = [0.0, t_agg], [0.0, g["rel_th"]], "anchors: t_pro ≥ t_agg — только масштаб по t_agg"
        else:
            x, y, note = [0.0, 1.0], [0.0, 1.0], "anchors: вырождено, тождество"
    else:
        raise ValueError(mode)
    cal = Calibration(rel_x=[float(v) for v in x], rel_y=[float(v) for v in y],
                      fz_scale=float((y[-1] - y[0]) / (x[-1] - x[0])), s_shift=s_shift)
    after = gate_stats({m: cal.apply(ours_raw[m]) for m in mids}, None, g)
    before = gate_stats({m: ours_raw[m] for m in mids}, None, g)
    refst = gate_stats({m: ref[m] for m in mids}, None, g)
    fin = lambda v: v[v < 1e8]  # noqa: E731
    cal.info = dict(
        mode=note, n=len(mids), gate=g, t_agg=t_agg, t_pro=t_pro, share_aggressive_ref=share_agg,
        share_promoted_ref=share_pro, share_s_clause_ref=float(np.mean(sfire_ref)),
        share_s_clause_ours=float(np.mean(sfire_our)),
        ours_raw=dict(share_aggressive=before["share_aggressive"], share_promoted=before["share_promoted"]),
        ours_calibrated=dict(share_aggressive=after["share_aggressive"], share_promoted=after["share_promoted"]),
        ref_stats=dict(share_aggressive=refst["share_aggressive"], share_promoted=refst["share_promoted"]),
        rel_quantiles_ref=np.percentile(fin(r_ref), [10, 25, 50, 75, 90]).round(2).tolist() if len(fin(r_ref)) else [],
        rel_quantiles_ours_raw=np.percentile(fin(r_our), [10, 25, 50, 75, 90]).round(3).tolist()
        if len(fin(r_our)) else [],
        agreement=gate_agreement({m: cal.apply(ours_raw[m]) for m in mids}, ref, mids, g))
    return cal


# ------------------------------------------------------------------------------------------------ файлы
def diag_path(out) -> Path:
    out = Path(out)
    return out.with_name(out.name[:-5] + ".diag.json" if out.name.endswith(".json") else out.name + ".diag.json")


def write_outputs(out, recs_raw: dict, diag: dict, targets: dict, calib: Calibration, meta: dict) -> dict:
    """Выход интерфейса pc_runner (калиброванный) в out и сырые записи + диагностика в <out>.diag.json."""
    res = {}
    for mid, rec in recs_raw.items():
        r = calib.apply(rec)
        res[mid] = {k: (targets[mid] if k == "target" else r[k]) for k in OUT_FIELDS}
    Path(out).write_text(json.dumps(res))
    errors = {m: d["error"] for m, d in diag.items() if "error" in d}
    skipped = [m for m, d in diag.items() if "skipped" in d]
    full = dict(meta=dict(meta, calib=asdict(calib), errors=errors, skipped=skipped),
                mols={m: dict(raw={**recs_raw[m], "target": targets[m]}, diag=diag.get(m, {})) for m in recs_raw})
    diag_path(out).write_text(json.dumps(full))
    return res


def load_raw(path, with_meta: bool = False):
    """Сырые записи: из <out>.diag.json раннера или из выхода, записанного без калибровки. with_meta → (записи, meta
    прогона или None)."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "mols" in d and "meta" in d:
        recs, meta = {m: v["raw"] for m, v in d["mols"].items()}, d["meta"]
    else:
        recs, meta = d, None
    return (recs, meta) if with_meta else recs


def load_ref(path) -> tuple[dict, dict | None]:
    """Эталон A+B: дамп псевдотеста E006 (pseudo_dump.json: pc_meta, lists.pubchem, lib_max) или выход pc_runner.
    → (записи, lib_max или None)."""
    d = json.loads(Path(path).read_text())
    if "pc_meta" in d:
        lists = d.get("lists", {}).get("pubchem", {})
        recs = {m: dict(pc=list(lists.get(m) or []), pc_fz=[], pc_keys=[], **v) for m, v in d["pc_meta"].items()}
        return recs, d.get("lib_max")
    return d, None


def dump_key_cache(path) -> dict:
    """Ключи SMILES из дампа псевдотеста (smiles[s].key = score_key: таутомер без снятия стереохимии) — только для
    SMILES без стереохимии, где он совпадает с ключом метрики (SMILES хранилища PubChem — без неё)."""
    d = json.loads(Path(path).read_text())
    return {s: v["key"] for s, v in d.get("smiles", {}).items()
            if isinstance(v, dict) and v.get("key") and not any(c in s for c in "@/\\")}


def source_mrr(lists: dict, answers: pd.DataFrame, key_cache: dict | None = None) -> dict:
    """MRR@25 списков-источников по ответам (molecule_id, smiles); маркушевы / неразборчивые ответы — мимо."""
    from casmi.metric import mean_rr, reciprocal_ranks
    ans = {str(m): s for m, s in zip(answers["molecule_id"], answers["smiles"])
           if isinstance(s, str) and "*" not in s and metric_key(s) is not None}
    rr = reciprocal_ranks({m: list(lists.get(m) or [])[:25] for m in ans}, ans, key_cache=key_cache)
    return dict(mrr=mean_rr(rr), n=len(rr), hits=int(sum(v > 0 for v in rr.values())),
                top1=int(sum(v == 1.0 for v in rr.values())))


def _calibrate_cli(args) -> None:
    ours, meta = load_raw(args.ours, with_meta=True)
    ref, lib_max = load_ref(args.ref)
    gate = dict(rel_promo=args.rel_promo)
    cal = fit_calibration(ours, ref, lib_max, gate, mode=args.mode, s_mode=args.s_mode)
    if meta is not None:                            # настройки прогона: раннер сверит их со своими
        cal.info["fit_cfg"] = run_signature(meta)
    else:
        print("ВНИМАНИЕ: --ours без meta (не <out>.diag.json) — настройки прогона в калибровку не попадут")
    print(json.dumps(dict(rel_x=cal.rel_x, rel_y=cal.rel_y, fz_scale=cal.fz_scale, s_shift=cal.s_shift), indent=1))
    print(json.dumps(cal.info, indent=1, ensure_ascii=False, default=float))
    print("гейт (все молекулы): ours raw", gate_stats(ours, lib_max, gate))
    print("гейт (все молекулы): ours calibrated", gate_stats({m: cal.apply(p) for m, p in ours.items()}, lib_max, gate))
    print("гейт (все молекулы): ref", gate_stats(ref, lib_max, gate))
    if args.answers:
        answers = pd.read_csv(args.answers)
        kc = {s: k for p in ours.values() for s, k in zip(p.get("pc", []), p.get("pc_keys", []))}
        mo = source_mrr({m: p.get("pc") for m, p in ours.items()}, answers, kc)
        mr = source_mrr({m: p.get("pc") for m, p in ref.items()}, answers, dump_key_cache(args.ref))
        cal.info["source_mrr_ours"], cal.info["source_mrr_ref"] = mo, mr
        print("MRR источника PubChem: ours", mo, "| ref", mr)
    if args.out:
        cal.save(args.out)
        print("калибровка →", args.out)


def _apply_cli(args) -> None:
    """Калиброванный json формата pc_runner из сырых записей — для разбора гейта (gate_stats) и сверки с A+B офлайн.
    scripts/pseudo_eval.py его не принимает: там слияние повторяется только со списком A+B из дампа."""
    ours = load_raw(args.ours)
    cal = Calibration.load(args.calib)
    res = {m: {k: cal.apply(p)[k] for k in OUT_FIELDS} for m, p in ours.items()}
    Path(args.out).write_text(json.dumps(res))
    print(f"{len(res)} молекул → {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="PubChem-канал на нашем FPNet: калибровка шкалы под гейт A+B")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="подобрать калибровку по прогону псевдотеста")
    c.add_argument("--ours", required=True, help="<out>.diag.json раннера (или выход без калибровки)")
    c.add_argument("--ref", required=True, help="pseudo_dump.json кернела E006 --pseudo (или выход pc_runner A+B)")
    c.add_argument("--answers", default=None, help="answers.csv псевдотеста: MRR источника")
    c.add_argument("--mode", choices=["anchors", "quantiles"], default="anchors")
    c.add_argument("--s-mode", choices=["median", "none"], default="median")
    c.add_argument("--rel-promo", type=float, default=GATE["rel_promo"], help="порог продвижения ноутбука (c10 150, E006 250)")
    c.add_argument("--out", default=None)
    a = sub.add_parser("apply", help="применить калибровку к сырым записям")
    a.add_argument("--ours", required=True)
    a.add_argument("--calib", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"calibrate": _calibrate_cli, "apply": _apply_cli}[args.cmd](args)


if __name__ == "__main__":
    main()
