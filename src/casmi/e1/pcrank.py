"""PubChem-кандидаты через ранкер E1-lite («pcrank»): признаки Engine 1 для структур PubChem-канала, слияние по скору
ранкера и офлайн-оценка на симуляции (план и вердикт — docs/pcrank-plan.md).

Сейчас (E006 / m3+). PubChem-канал (pc_runner + probe_core2 + V17 E006; в m3+ — наши S0+S1) отдаёт ≤ 25 структур вне пула
в порядке sc = z(f·z) + 0.25·pop; ячейка слияния при lib_max < 0.9 вставляет их в BASE Engine 1 слотами 2/4/6/8/10
(rel = fz_top − best_pool_fz > 600) или 4/8/12/16/20, а первую продвигает на 1-е место при rel > 150 или S > 6 и pop ≥ 5.
Идея pcrank: посчитать 94 признака Engine.run для N лучших структур PubChem «как для членов пула» (они входят в группу
кандидатов так же, как сгенерированные, но с is_gen = 0 и pid = −2) и ставить их по скору ранкера E1-lite со сдвигом δ —
или решать по скору ранкера только продвижение. Прошлая попытка того же (PubChem join huseyinemreaksoy поверх E006, j1:
N 50, список с популярностью, ворота lib_max < 0.7, ранкер v4b без строк PubChem) дала на LB 0.440 → 0.398, поэтому всё
решает симуляция с воротами GO / NO-GO, и симуляция обязана повторить знак j1 (ворота G4).

Что здесь:
  PCStore, pc_channel        — PubChem-канал E006 (CORE + V17: проход 1 по блоку ECFP4, ∪ 200 самых популярных, проход 2 —
                               полный f·z, sc = z(f·z) + λ·pop, обход с пропуском ключей пула и повторов; fz_top, S,
                               top_pop) + второй обход по чистому f·z (список для join без популярности) + allow_keys
                               (класс 3 симуляции: истинная убрана из пула — значит, и из множества «в пуле») + поиск
                               истинной в окне (ECFP4-Танимото → ключ v14) и её ранги в обоих обходах;
  molecule_logits, best_pool_fz — z и максимум f·z по окну пула, как pc_runner (с исключением строк истинной);
  make_entry, run_augmented  — группа Engine.run = окно пула ∪ сгенерированные ∪ записи PubChem (pid −2, is_gen 0;
                               фингерпринт и фрагменты — из SMILES, как у сгенерированных); Memo — общий для всех прогонов
                               запроса поиск аналогов и генерация (те же аргументы — тот же результат);
  channel_entries            — записи группы = первые N списка канала (как PC[mid]['pc'][:N] в production) без ключей,
                               которые уже вернул генератор (иначе структура вошла бы в группу дважды);
  poolpop_order, e006_final  — BASE яч. 24 (POOLPOP μ 0.15: пул переставляется по z(score) + μ·pop, сгенерированные —
                               на своих местах) и слияние яч. 22 (ворота, слоты, продвижение; фильтр «уже в BASE» — по
                               всем 60 ключам BASE) — на ключах;
  pol_*                      — политики: base, e006, j1, aug_strip, joint, frozen, promote_rank, reorder, оракулы;
  evaluate, verdict          — корзины 1 / 2 / 3p / 3x, веса смеси LB, перекрёстный подбор δ / θ / N / порога rel по
                               половинам структур, парный бутстреп по корзинам, сценарии весов, точность смен 1-го места,
                               Δ отдельно на «родных» 3x и производных, ворота G0–G6;
  shift_report               — сдвиг признаков строк PubChem против строк пула (SMD, KS, AUC классификатора, калибровка
                               на одинаково отобранных строках — описательно);
  train_ranker               — ранкер E1-lite без cv-фолда F (blake2b("cv:" + ключ) % folds — как casmi.e1.rank):
                               запросы оценки берутся только из фолда F, ранкер их структур не видел;
  run                        — шард симуляции: вселенная, план и маски — casmi.e1.sim (фолд 0 банка H ∩ cv-фолд F),
                               на запрос — базовый прогон, канал и прогоны с PubChem (Memo: только признаки):
                                 a  — первые n_sc (25) списка sc: ровно то, что production может подать (pc_lists.json);
                                 j  — первые 50 списка sc: повтор j1 (EXPERIMENTS §20);
                                 ax — класс 3, истинная среди первых n_sc: первые n_sc списка БЕЗ истинной — точная группа
                                      производной записи 3x («истинной нет и в PubChem»);
                               паритет PubChem ↔ пул — ворота до старта работников; выходы — записи запросов и строки.

Классы запросов — как casmi.e1.sim (1 — убраны запросы / их библиотека, 2 — все спектры истинной, 3 — ещё и истинная из
пула). Новое — корзины класса 3: «3p» — истинная найдена в окне PubChem (её ключ разрешён каналу: так выглядит
«структура только в PubChem»), «3x» — нет («родные»), а также производные копии записей 3p с вычеркнутой истинной PubChem
(«нигде нет»): их группа — прогон ax, то есть признаки посчитаны так, как если бы истинной в PubChem не было.

CLI (scripts/pcrank_eval.py; кернелы — scripts/prepare_kaggle_pcrank.py):
  python -m casmi.e1.pcrank train-ranker --rows '<e1sim>/rows_s*_p*.parquet' --groups '<e1sim>/groups_s*.parquet' \\
      --cv-fold 0 --out ranker_pcrank_cv0.pkl
  python -m casmi.e1.pcrank run --work /tmp/e1sim --train train.parquet --bank H/holdout_H.pt --split e1_split.parquet \\
      --ranker ranker_pcrank_cv0.pkl --cv-fold 0 --pc-dir <pc_smiles.npy> --pop-dir <pc_lsid.npy> --out out --shard 0 \\
      [--n-sc 25 --n-j1 50 --parity-min 0.95]
  python -m casmi.e1.pcrank eval --groups 'out/pcrank_groups_s*.parquet' --out pcrank_report.json --md pcrank_report.md
  python -m casmi.e1.pcrank shift --rows 'out/pcrank_rows_s*_p*.parquet' --out pcrank_shift.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1 import chem

# ---------------------------------------------------------------- слияние E006 (яч. 22 / 24 сборок m3+, docs/compliance §2.2)
LIB_TAU = 0.9                     # ворота: PubChem трогает список только при lib_max < 0.9
REL_TH = 600.0                    # rel > 600 — агрессивные слоты
REL_PROMO = 150.0                 # продвижение по rel (m3+ и c10; E006 — 250)
S_TAU, POP_TAU = 6.0, 5.0         # продвижение по S и популярности первой структуры
SLOTS_AGG = (2, 4, 6, 8, 10)
SLOTS_GENTLE = (4, 8, 12, 16, 20)
POOLPOP_MU = 0.15                 # яч. 24: z(score) + 0.15·pop у пула
TOPN = 60                         # BASE — 60 уникальных ключей
K = 25                            # сабмит и список канала
PC_PID = -2                       # строка PubChem в группе Engine.run (пул — pid ≥ 0, сгенерированные — −1)
N_SC = K                          # записей PubChem в группе (a / ax): первые 25 списка sc — то, что есть в pc_lists.json
J1_N, J1_GATE = 50, 0.7           # j1 (EXPERIMENTS §20): 50 структур списка с популярностью, ворота lib_max < 0.7
LB_J1 = -0.042                    # j1 на LB: 0.440 → 0.398
LB_PROBE_PC = 0.037               # проба «только список канала» (A+B) на LB ≈ f_pc · m_pc
OBSCURE_POP = 2.0                 # «незнаменитая» истинная PubChem: log1p(SID) + log1p(PMID) ≤ 2
DEFAULT_WEIGHTS = {"1": 0.15, "2": 0.25, "3p": 0.07, "3x": 0.53}   # смесь LB (§6 калибровка, §10 пробы; план §2)
BUCKETS = ("1", "2", "3p", "3x")
# ворота GO (docs/pcrank-plan.md §6)
MIN_3P = 30                       # G0: записей 3p не меньше (и G3: сценарий с меньшим числом 3p пропускается)
MIN_3X_NATIVE = 30                # G0: «родных» 3x (истинной нет в окне PubChem) не меньше
GO_MIN_DELTA = 0.002              # G1: Δ ≥ +0.002 и нижняя граница 95% ДИ > 0 против e006_tuned и против base; на одних
                                  #     «родных» записях Δ ≥ +0.002; Δ на корзине 3p > 0
GO_HARM_KNOWN = -0.003            # G2: Δ на классах 1+2 (взвешенно) ≥ −0.003; в каждом режиме (enveda / np) ≥ −0.005;
GO_HARM_MODE = -0.005             #     вклад 3x (вес 3x · среднее Δ) ≥ −0.003 отдельно на родных и на производных
GO_HARM_3X = -0.003
GO_J1_MAX = -0.01                 # G4: j1 − e006 (родные записи) ≤ −0.01 — симуляция повторяет вред j1 не только знаком
GO_PRECISION = 0.6                # G6: точность смен 1-го места (взвешенно) ≥ 0.6
GO_RUNTIME = 1.0                  # G5: прогон с PubChem + подготовка записей ≤ 1.0 × базового прогона (медианы)
SEC_GRID_DELTA = (-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.5)
GRID_THETA = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 1e9)
GRID_REL_PROMO = (50.0, 100.0, 150.0, 250.0, 400.0, 1e9)
GRID_NPC = (5, 10, 25)            # сколько первых структур списка sc (из 25 в группе) остаётся в итоговом порядке
HALF_SALT = "pcrank-half:"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================ PubChem-канал (CORE + V17 E006)
class PCStore:
    """Хранилище PubChem E006: pc_mass.npy (нейтральные массы по возрастанию), pc_off.npy (n + 1 смещений), pc_smiles.npy
    (байты SMILES без стереохимии); популярность — pc_lsid.npy / pc_lpmid.npy (строка в строку; pop = lsid + lpmid)."""

    def __init__(self, pc_dir: str, pop_dir: str | None = None):
        self.mass = np.load(os.path.join(pc_dir, "pc_mass.npy"), mmap_mode="r")
        self.off = np.load(os.path.join(pc_dir, "pc_off.npy"), mmap_mode="r")
        self.buf = np.load(os.path.join(pc_dir, "pc_smiles.npy"), mmap_mode="r")
        self.ls = self.lp = None
        if pop_dir and os.path.exists(os.path.join(pop_dir, "pc_lsid.npy")):
            self.ls = np.load(os.path.join(pop_dir, "pc_lsid.npy"), mmap_mode="r")
            self.lp = np.load(os.path.join(pop_dir, "pc_lpmid.npy"), mmap_mode="r")
            assert len(self.ls) == len(self.mass) == len(self.lp), "популярность не по строкам хранилища"
        assert len(self.off) == len(self.mass) + 1, "pc_off: нужно n + 1 смещений"

    @property
    def has_pop(self) -> bool:
        return self.ls is not None

    def window(self, target: float, ppm: float) -> tuple[int, list[str]]:
        tol = target * ppm * 1e-6
        a = int(np.searchsorted(self.mass, target - tol, "left"))
        b = int(np.searchsorted(self.mass, target + tol, "right"))
        if b <= a:
            return a, []
        off = np.asarray(self.off[a:b + 1]).astype(np.int64)
        raw = bytes(self.buf[off[0]:off[-1]])
        base = off[0]
        return a, [raw[off[i] - base:off[i + 1] - base].decode("ascii") for i in range(b - a)]

    def pop(self, a: int, n: int) -> np.ndarray:
        if not self.has_pop:
            return np.zeros(n, np.float32)
        return np.asarray(self.ls[a:a + n], np.float32) + np.asarray(self.lp[a:a + n], np.float32)


@dataclass
class ChannelCfg:
    ppm: float = 10.0
    n1: int = 5000                # проход 1: лучшие по частичному f·z (блок ECFP4)
    k: int = K                    # список канала (интерфейс pc_lists.json)
    k_deep: int = J1_N            # глубина обоих обходов (sc и чистый f·z) — для join
    pop_lam: float = 0.25
    pop_union: int = 200
    truth_tan: float = 0.5        # поиск истинной: ECFP4-Танимото ≥ порога и та же формула → ключ v14
    truth_max_check: int = 16


_ECFP = {}


def _ecfp4():
    if "gen" not in _ECFP:
        r = chem._rdkit()
        _ECFP["gen"] = r["gen"].GetMorganGenerator(radius=2, fpSize=4096)
        _ECFP["Chem"] = r["Chem"]
    return _ECFP["gen"], _ECFP["Chem"]


def _sel_e(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sel = np.flatnonzero(np.asarray(bits) < 4096)
    return sel, np.asarray(bits)[sel]


def key_v14(smiles):
    from casmi.e1.sim import key_v14 as kv

    return kv(smiles)


def pc_channel(z: np.ndarray, target: float, store: PCStore, bits: np.ndarray, pool_keys, cfg: ChannelCfg = ChannelCfg(),
               allow_keys=frozenset(), truth: tuple[str, str] | None = None) -> dict:
    """Список PubChem как probe_one V17 E006 (тот же порядок операций — те же списки при тех же z и данных) + обход по
    чистому f·z. pool_keys — ключи пула (score_key); allow_keys — ключи, которые каналу НЕ считать «в пуле» (класс 3
    симуляции); truth = (SMILES, v14 истинной) — поиск в окне и метки. Записи обходов: dict(smiles, key, fz, sc, pop, lab)."""
    t0 = time.time()
    gen, Chem = _ecfp4()
    a0, smis = store.window(float(target), cfg.ppm)
    n = len(smis)
    out = dict(n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, fz_top=None, S=None, top_pop=0.0, sc=[], fz=[],
               truth_in_window=None, truth_best_tan=None, truth_pass2=None, truth_rank_sc=-1, truth_rank_fz=-1,
               truth_pop=None)
    if truth is not None:
        out["truth_in_window"] = False
    if n == 0:
        out["sec"] = time.time() - t0
        return out
    sel_e, raw_e = _sel_e(bits)
    z = np.asarray(z, np.float32)
    z_e = z[sel_e]
    E = np.zeros((n, len(raw_e)), np.float32)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]
        ok[i] = True
    pop = store.pop(a0, n) if cfg.pop_lam > 0 else np.zeros(n, np.float32)
    truth_set: set = set()
    if truth is not None:
        tm = Chem.MolFromSmiles(truth[0])
        if tm is not None and ok.any():
            calc = chem._rdkit()["rdMD"].CalcMolFormula
            tf = calc(tm)
            ft = gen.GetFingerprintAsNumPy(tm)[raw_e].astype(np.float32)
            inter = E @ ft
            den = E.sum(1) + ft.sum() - inter
            tan = np.where(ok, inter / np.maximum(den, 1e-9), -1.0)
            cand = np.flatnonzero(tan >= cfg.truth_tan)
            cand = cand[np.argsort(-tan[cand], kind="stable")]
            # ключ v14 (канонизация таутомера — дорого у крупных молекул) — только у той же формулы, не больше max_check
            cand = [int(i) for i in cand if calc(Chem.MolFromSmiles(smis[i])) == tf][:cfg.truth_max_check]
            truth_set = {i for i in cand if key_v14(smis[i]) == truth[1]}
            out["truth_best_tan"] = float(tan.max())
            out["truth_in_window"] = bool(truth_set)
            if truth_set:
                out["truth_pop"] = float(max(pop[i] for i in truth_set))
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(cfg.n1, int(ok.sum()))
    out["n_pass1"] = n1
    if n1 == 0:
        out["sec"] = time.time() - t0
        return out
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    use_pop = store.has_pop and cfg.pop_lam > 0
    if use_pop and cfg.pop_union > 0:
        pp = np.where(ok, pop, -np.inf)
        ku = min(cfg.pop_union, int(ok.sum()))
        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z))
        idx.append(int(i))
    out["n_pass2"] = len(idx)
    if truth is not None:
        out["truth_pass2"] = bool(truth_set & set(idx))
    if not idx:
        out["sec"] = time.time() - t0
        return out
    fz = np.asarray(fz, np.float64)
    idx = np.asarray(idx)
    popw = pop[idx] if use_pop else np.zeros(len(idx), np.float32)
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + cfg.pop_lam * popw
    keyc: dict = {}

    def key(j):
        if j not in keyc:
            keyc[j] = chem.score_key(smis[idx[j]])
            out["n_keyed"] += 1
        return keyc[j]

    def blocked(k):
        return k in pool_keys and k not in allow_keys

    for j in np.argsort(-fz, kind="stable"):          # гейт: fz_top — сырой f·z лучшей структуры вне пула
        k = key(j)
        if k is not None and not blocked(k):
            out["fz_top"] = float(fz[j])
            break

    def walk(order, count_pool):
        res, seen = [], set()
        for j in order:
            k = key(j)
            if k is None or k in seen:
                continue
            seen.add(k)
            if blocked(k):
                if count_pool:
                    out["n_in_pool"] += 1
                continue
            res.append(int(j))
            if len(res) >= cfg.k_deep:
                break
        return res

    def entry(j):
        k = keyc[j]
        return dict(smiles=smis[idx[j]], key=k, fz=float(fz[j]), sc=float(sc[j]), pop=float(popw[j]),
                    lab=int(int(idx[j]) in truth_set or (truth is not None and k == truth[1])))

    out["sc"] = [entry(j) for j in walk(np.argsort(-sc, kind="stable"), True)]
    out["fz"] = [entry(j) for j in walk(np.argsort(-fz, kind="stable"), False)]
    first = out["sc"][:cfg.k]
    out["S"] = float(first[0]["sc"]) if first else 0.0
    out["top_pop"] = float(first[0]["pop"]) if first else 0.0
    for name in ("sc", "fz"):
        r = [i for i, e in enumerate(out[name]) if e["lab"]]
        out[f"truth_rank_{name}"] = r[0] if r else -1
    out["sec"] = time.time() - t0
    return out


def molecule_logits(bank, spectra) -> np.ndarray | None:
    """z как probe_core2.molecule_logits E006: 0.5·(среднее логитов по спектрам + среднее по объединённым спектрам
    полярностей); аддукт объединённого — max(adducts, key=count) (первое вхождение при равенстве)."""
    from casmi.e1 import fpnet
    from casmi.e1.spectra import merge_spectra

    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
        ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
        items_s.append(dict(mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                            ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s["mode"] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
        prec = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md)))
    if not items_s:
        return None
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def best_pool_fz(pool, z: np.ndarray, target: float, drop=(), ppm: float = 10.0, fallback: float = 30.0) -> float:
    """max f·z по окну пула ±ppm (пусто — ±fallback), как pc_runner; строки drop (истинная класса 3) не в пуле."""
    drop = np.asarray(drop, np.int64)

    def win(p):
        w = pool.window(target, p)
        return w[~np.isin(w, drop)] if len(drop) else w

    w = win(ppm)
    if not len(w):
        w = win(fallback)
    if not len(w):
        return float("nan")
    F = pool.fps(w).astype(np.float64)
    return float((F @ np.asarray(z, np.float64)).max())


# ============================================================================ группа Engine.run с записями PubChem
def make_entry(smiles: str, key: str, bits: np.ndarray) -> dict | None:
    """Запись кандидата вне пула в формате Engine.generate (поля smiles, key, formula, mass, n_heavy, fp, frags, sim,
    steps, tan): SMILES — standardize_smiles (как у сгенерированных), фингерпринт — raw_fingerprint по битам пула, фрагменты
    — fragments_for_smiles. None — RDKit не разобрал или осталась заряженной (такую Engine не примет и от генератора)."""
    from casmi.e1 import frag as fragmod

    std = chem.standardize_smiles(smiles)
    if std is None:
        return None
    p = chem.mol_props(std)
    fp = chem.raw_fingerprint(std)
    if p is None or fp is None:
        return None
    return dict(smiles=std, key=key, formula=p[0], mass=float(p[1]), n_heavy=int(p[2]),
                fp=fp[np.asarray(bits)].astype(np.float32), frags=fragmod.fragments_for_smiles(std),
                sim=0.0, steps=0, tan=0.0, parent=-1)


def run_augmented(E, spectra, target, entries: list[dict], **run_kw):
    """Engine.run, в котором группа кандидатов = окно пула ∪ сгенерированные ∪ entries (в конце, pid −2, is_gen 0,
    gen_* 0): все 94 признака, включая групповые (ранги, разрывы, доли формулы), считаются по расширенной группе.
    → (C, X, info, is_pc)."""
    orig = E.candidates
    n_extra = len(entries)

    def candidates(target_, drop_pid=-1, generated=None):
        C = orig(target_, drop_pid, list(generated or []) + list(entries))
        if n_extra:
            pc = slice(len(C.pid) - n_extra, len(C.pid))
            C.is_gen[pc] = 0.0
            C.gen_sim[pc] = 0.0
            C.gen_steps[pc] = 0.0
            C.gen_tan[pc] = 0.0
            C.pid[pc] = PC_PID
        return C

    E.candidates = candidates
    try:
        C, X, info = E.run(spectra, target, **run_kw)
    finally:
        del E.candidates
    return C, X, info, np.asarray(C.pid) == PC_PID


class Memo:
    """Поиск аналогов и генерация — один раз на запрос для двух прогонов Engine.run с теми же аргументами (базового и с
    PubChem): у них одинаковые спектры, мишень, маски и окно пула, значит и результат."""

    def __init__(self, E):
        self.E = E
        self.a = self.g = None

    def __enter__(self):
        E, oa, og = self.E, self.E.analogs, self.E.generate

        def analogs(*args):
            if self.a is None:
                self.a = oa(*args)
            return self.a

        def generate(*args):
            if self.g is None:
                self.g = og(*args)
            return self.g

        E.analogs, E.generate = analogs, generate
        return self

    def __exit__(self, *exc):
        del self.E.analogs
        del self.E.generate
        return False

    def gen_keys(self) -> set:
        """Ключи сгенерированных кандидатов запроса (после базового прогона)."""
        return {g["key"] for g in (self.g or [])}


def channel_entries(lst: list[dict], n: int, gen_keys, bits: np.ndarray, cache: dict) -> tuple[list, dict, Counter]:
    """Записи PubChem для группы Engine.run: первые n структур списка канала lst (в production — PC[mid]['pc'][:n] из
    pc_lists.json). Ключ, который уже вернул генератор Engine 1, пропускается: иначе структура вошла бы в группу дважды
    (pid −1 и −2), равные лучшие f·z дали бы fz_grp_gap = 0 и fz_top = 1 обеим строкам и сдвинули групповые признаки
    всех строк. cache — make_entry по ключу (общий для прогонов запроса). → (записи, {ключ: строка списка}, счётчики
    gen_dup / fail)."""
    ents, info, cnt = [], {}, Counter()
    for e in lst[:n]:
        k = e["key"]
        if k in gen_keys:
            cnt["gen_dup"] += 1
            continue
        if k not in cache:
            cache[k] = make_entry(e["smiles"], k, bits)
        if cache[k] is None:
            cnt["fail"] += 1
            continue
        ents.append(cache[k])
        info[k] = e
    return ents, info, cnt


def ranker_sha(path) -> str:
    """sha256 бустеров ранкера (как Scorer.meta['sha256']) — без lightgbm."""
    with open(path, "rb") as f:
        RK = pickle.load(f)
    return hashlib.sha256("".join(RK["boosters"]).encode()).hexdigest()


class Scorer:
    """Ранкер E1-lite (pickle формата ranker_e1lite.pkl): среднее предсказаний бустеров, как rank_score яч. 18 E006."""

    def __init__(self, path: str, threads: int = 1):
        import lightgbm as lgb

        from casmi.e1.engine import FEATURES

        with open(path, "rb") as f:
            RK = pickle.load(f)
        assert RK.get("kind") == "e1lite" and list(RK["features"]) == list(FEATURES), "не ранкер E1-lite на 94 признаках"
        self.boosters = [lgb.Booster(model_str=s) for s in RK["boosters"]]
        self.threads = threads
        self.meta = {k: RK.get(k) for k in ("rounds", "seeds", "lightgbm", "pcrank")}
        self.meta["sha256"] = hashlib.sha256("".join(RK["boosters"]).encode()).hexdigest()

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        Xs = np.ascontiguousarray(X, dtype=np.float32)
        return np.mean([b.predict(Xs, num_threads=self.threads) for b in self.boosters], axis=0)


# ============================================================================= BASE (яч. 24) и слияние (яч. 22)
def poolpop_order(keys, score, pid, pop, mu: float = POOLPOP_MU, topn: int = TOPN, movable=None) -> np.ndarray:
    """яч. 24 E006: порядок по score (устойчивый), повтор ключа пропускается, первые topn; затем (mu > 0 и > 1 строки)
    z(score) + mu·pop у подвижных строк (по умолчанию pid ≥ 0 — пул), неподвижные (сгенерированные, PubChem) остаются на
    своих местах. → индексы строк в итоговом порядке."""
    score = np.asarray(score, np.float64)
    seen, sel = set(), []
    for i in np.argsort(-score, kind="stable"):
        k = keys[i]
        if k in seen:
            continue
        seen.add(k)
        sel.append(int(i))
        if len(sel) >= topn:
            break
    sel = np.asarray(sel, np.int64)
    if mu > 0 and len(sel) > 1:
        mv = (np.asarray(pid)[sel] >= 0) if movable is None else np.asarray(movable, bool)[sel]
        s_ = score[sel]
        f_ = (s_ - s_.mean()) / (s_.std() + 1e-9) + mu * np.where(mv, np.asarray(pop, np.float64)[sel], 0.0)
        mi = np.flatnonzero(mv)
        o_ = np.empty(len(sel), np.int64)
        o_[~mv] = np.flatnonzero(~mv)
        o_[mv] = mi[np.argsort(-f_[mi], kind="stable")]
        sel = sel[o_]
    return sel


def merge_slots(base, pc, slots, n: int = K) -> list:
    """merge яч. 22: PubChem (без ключей base — всего BASE, до 60) — в слоты, остальное — base по порядку, затем остаток
    PubChem; длина ≤ n."""
    bk = set(base)
    pcs = [k for k in pc if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
        elif bi < len(base):
            out.append(base[bi])
            bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
    return out


def promote_slots(base, pc, slots, n: int = K) -> list:
    """promote яч. 22: первая структура PubChem — на 1-е место, остальное — как merge."""
    usual = merge_slots(base, pc, slots, n)
    if not pc:
        return usual
    top = pc[0]
    return ([top] + [x for x in usual if x != top])[:n]


@dataclass(frozen=True)
class MergeCfg:
    lib_tau: float = LIB_TAU
    rel_th: float = REL_TH
    rel_promo: float = REL_PROMO
    s_tau: float = S_TAU
    pop_tau: float = POP_TAU


def gate_rel(fz_top, pc_fz0, best_pool) -> float:
    """rel яч. 22: (fz_top, иначе sc первой) − best_pool_fz; best_pool_fz не конечен — 1e9."""
    if best_pool is None or not np.isfinite(best_pool):
        return 1e9
    top = fz_top if fz_top is not None and np.isfinite(fz_top) else pc_fz0
    return float(top) - float(best_pool)


def e006_final(base, pc, lib_max, rel, S, top_pop, cfg: MergeCfg = MergeCfg(), promote=None) -> tuple[list, str]:
    """Слияние яч. 22 на ключах. base — весь BASE (до 60 ключей): как в яч. 22, структура PubChem, ключ которой есть в
    BASE (в том числе на местах 26–60), в слоты не идёт; итог — первые 25. promote — своё правило продвижения (bool)
    вместо правила E006 (rel / S и pop). → (итог ≤ 25, решение: no_pc | untouched | gentle | aggressive, + '+promoted')."""
    base = list(base)
    if not len(pc):
        return base[:K], "no_pc"
    if lib_max >= cfg.lib_tau:
        return base[:K], "untouched"
    slots = SLOTS_AGG if rel > cfg.rel_th else SLOTS_GENTLE
    dec = "aggressive" if rel > cfg.rel_th else "gentle"
    if promote is None:
        promote = (S is not None and float(S) > cfg.s_tau and float(top_pop or 0.0) >= cfg.pop_tau) or rel > cfg.rel_promo
    if promote:
        return promote_slots(base, list(pc), slots), dec + "+promoted"
    return merge_slots(base, list(pc), slots), dec


# ======================================================================================== записи запросов и политики
REC_LISTS = {  # список-колонка записи → dtype
    "b_key": object, "b_s": np.float64, "b_pid": np.int64, "b_lab": np.int8, "b_pop": np.float64,
    "a_key": object, "a_s": np.float64, "a_pid": np.int64, "a_lab": np.int8, "a_pop": np.float64,
    "a_rsc": np.int64, "a_rfz": np.int64,
    "ax_key": object, "ax_s": np.float64, "ax_pid": np.int64, "ax_lab": np.int8, "ax_pop": np.float64, "ax_rsc": np.int64,
    "j_key": object, "j_s": np.float64, "j_pid": np.int64, "j_lab": np.int8, "j_pop": np.float64, "j_rsc": np.int64,
    "pc_key": object, "pc_sc": np.float64, "pc_fz": np.float64, "pc_pop": np.float64, "pc_lab": np.int8,
    "pcf_key": object, "pcf_fz": np.float64, "pcf_lab": np.int8,
}
GROUP_COLS = ("key", "s", "pid", "lab", "pop", "rsc")   # группа прогона: a (n_sc), ax (n_sc без истинной), j (50, j1)


def _arr(v, dt):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return np.zeros(0, dt)
    return np.asarray(list(v), dtype=dt)


def as_record(row: dict) -> dict:
    """Строка таблицы записей → запись с numpy-массивами и множеством ключей истинной (метка 1 в любом списке)."""
    r = dict(row)
    for c, dt in REC_LISTS.items():
        r[c] = _arr(r.get(c), dt)
    r["truth_keys"] = set()
    for g in ("b", "a", "ax", "j", "pc", "pcf"):
        r["truth_keys"] |= set(r[f"{g}_key"][r[f"{g}_lab"] > 0])
    return r


def _strip_group(r, g: str, rsc_remap: dict) -> dict:
    """Группа g без строк PubChem с меткой 1; ранги sc строк PubChem — в списке после вычёркивания (приближение)."""
    keep = ~((r[f"{g}_pid"] == PC_PID) & (r[f"{g}_lab"] > 0))
    q = {f"{g}_{c}": r[f"{g}_{c}"][keep] for c in GROUP_COLS}
    q[f"{g}_rsc"] = np.array([rsc_remap.get(int(x), -1) if x >= 0 else -1 for x in q[f"{g}_rsc"]], np.int64)
    return q


def strip_pc_truth(r: dict) -> dict:
    """Копия записи 3p «истинной нет и в PubChem» (корзина 3x): истинная вычеркнута из списков канала, гейт канала
    (fz_top, S, top_pop) пересчитан по оставшимся.
    Группа прогона с PubChem (a_*) — точная, если шард сделал прогон ax (первые n_sc списка без истинной: признаки всех
    строк посчитаны так, как если бы истинной в PubChem не было; derived_exact) или если истинной среди строк PubChem
    группы a не было (ax_exact без прогона). Иначе — приближение «вычеркнуть строки истинной из a» (у оставшихся строк
    PubChem — s1 из группы с истинной: fz_top / fz_gap / fz_softmax / agree_* лучшей ложной занижены), derived_exact
    False; такие записи expand_records по умолчанию не берёт. Группа j (только j1) — всегда приближение."""
    q = dict(r)
    keep_pc = r["pc_lab"] == 0
    remap_sc = {int(o): i for i, o in enumerate(np.flatnonzero(keep_pc))}
    for c in ("pc_key", "pc_sc", "pc_fz", "pc_pop", "pc_lab"):
        q[c] = r[c][keep_pc]
    keep_f = r["pcf_lab"] == 0
    for c in ("pcf_key", "pcf_fz", "pcf_lab"):
        q[c] = r[c][keep_f]
    has_truth_a = bool(((r["a_pid"] == PC_PID) & (r["a_lab"] > 0)).any())
    if r.get("ax_run"):
        for c in GROUP_COLS:
            q[f"a_{c}"] = r[f"ax_{c}"]
        q["a_rfz"] = np.full(len(q["a_key"]), -1, np.int64)
        exact = True
    else:
        exact = bool(r.get("ax_exact")) or not has_truth_a
        q.update(_strip_group(r, "a", remap_sc))
        keep_a = ~((r["a_pid"] == PC_PID) & (r["a_lab"] > 0))
        remap_fz = {int(o): i for i, o in enumerate(np.flatnonzero(keep_f))}
        q["a_rfz"] = np.array([remap_fz.get(int(x), -1) if x >= 0 else -1 for x in r["a_rfz"][keep_a]], np.int64)
    if len(r["j_key"]):
        q.update(_strip_group(r, "j", remap_sc))
    for c in ("ax_key", "ax_s", "ax_pid", "ax_lab", "ax_pop", "ax_rsc"):
        q[c] = r[c][:0]
    q["ax_run"] = False
    q["pc_S"] = float(q["pc_sc"][0]) if len(q["pc_sc"]) else 0.0
    q["pc_top_pop"] = float(q["pc_pop"][0]) if len(q["pc_pop"]) else 0.0
    fz_all = np.concatenate([q["pc_fz"], q["pcf_fz"]])
    q["pc_fz_top"] = float(fz_all.max()) if len(fz_all) else None
    q["truth_keys"] = set(q["b_key"][q["b_lab"] > 0]) | set(q["a_key"][q["a_lab"] > 0])
    q["derived"] = True
    q["derived_exact"] = exact
    q["truth_in_window"] = False
    return q


def rr_of(keys, truth_keys) -> float:
    for i, k in enumerate(list(keys)[:K]):
        if k in truth_keys:
            return 1.0 / (i + 1)
    return 0.0


def _rel(r) -> float:
    pc0 = float(r["pc_sc"][0]) if len(r["pc_sc"]) else 0.0
    return gate_rel(r.get("pc_fz_top"), pc0, r.get("best_pool_fz"))


def base_keys(r, mu: float = POOLPOP_MU) -> list:
    """BASE базового прогона: до 60 ключей (яч. 24)."""
    o = poolpop_order(r["b_key"], r["b_s"], r["b_pid"], r["b_pop"], mu)
    return [r["b_key"][i] for i in o]


def pc_keys(r, order: str = "sc", n: int = K) -> list:
    return list(r["pc_key"][:n] if order == "sc" else r["pcf_key"][:n])


def pol_base(r) -> list:
    return base_keys(r)[:K]


def pol_e006(r, rel_promo: float = REL_PROMO, rel_th: float = REL_TH, base=None, pc=None, promote=None) -> list:
    """Слияние E006 (яч. 22) поверх BASE базового прогона (весь BASE — фильтр «уже в BASE»): production m3+ при
    rel_promo 150."""
    base = base_keys(r) if base is None else base
    pc = pc_keys(r) if pc is None else pc
    cfg = MergeCfg(rel_th=rel_th, rel_promo=rel_promo)
    return e006_final(base, pc, r["lib_max"], _rel(r), r.get("pc_S"), r.get("pc_top_pop"), cfg, promote)[0]


def _ranked(r, rows_keys, s, pid, pop, movable, mu=POOLPOP_MU) -> list:
    o = poolpop_order(rows_keys, s, pid, pop, mu, movable=movable)
    return [rows_keys[i] for i in o]


def _pc_sel(r, n_pc: int, grp: str = "a") -> np.ndarray:
    """Строки PubChem группы grp из первых n_pc списка sc (в группе — первые n_sc; остальные n_sc − n_pc в признаках
    участвуют, в итоговый порядок не идут — так же сделает production)."""
    rk = r[f"{grp}_rsc"]
    return (r[f"{grp}_pid"] == PC_PID) & (rk >= 0) & (rk < n_pc)


def pol_joint(r, n_pc: int = 10, delta: float = 0.0, pc_pop: bool = False, gate: float = LIB_TAU,
              then_e006: bool = False, rel_promo: float = REL_PROMO, grp: str = "a") -> list:
    """pcrank «joint»: порядок прогона с PubChem (группа grp) — строки пула и сгенерированные со скором s1, первые n_pc
    структур списка sc со скором s1 + δ; POOLPOP как в яч. 24 (PubChem — неподвижны, как сгенерированные, или подвижны
    со своей популярностью PubChem при pc_pop). Ворота: lib_max < gate, иначе — e006. then_e006 — потом ещё слоты и
    продвижение яч. 22 (так было в j1)."""
    pid_all = r[f"{grp}_pid"]
    is_pc = pid_all == PC_PID
    if r["lib_max"] >= gate or not is_pc.any():
        return pol_e006(r, rel_promo=rel_promo)
    use = ~is_pc | _pc_sel(r, n_pc, grp)
    keys = r[f"{grp}_key"][use]
    pid = pid_all[use]
    pcm = pid == PC_PID
    s = r[f"{grp}_s"][use] + delta * pcm
    movable = (pid >= 0) | (pcm & pc_pop)
    out = _ranked(r, keys, s, pid, r[f"{grp}_pop"][use], movable)
    if then_e006:
        return pol_e006(r, rel_promo=rel_promo, base=out)
    return out[:K]


def pol_j1(r, rel_promo: float = REL_PROMO) -> list:
    """Повтор j1 (EXPERIMENTS §20, LB −0.042 на E006): 50 структур списка с популярностью в группе (прогон j), ворота
    lib_max < 0.7, δ 0, строки PubChem неподвижны (pid −1 в оригинале), затем слоты и продвижение E006. Без прогона j
    (старые и синтетические записи) — группа a."""
    grp = "j" if len(r["j_key"]) else "a"
    return pol_joint(r, n_pc=J1_N, delta=0.0, pc_pop=False, gate=J1_GATE, then_e006=True, rel_promo=rel_promo, grp=grp)


def pol_aug_strip(r, rel_promo: float = REL_PROMO) -> list:
    """Один прогон с PubChem вместо двух: BASE — порядок прогона с PubChem без строк PubChem, дальше слияние E006 как
    обычно. Разница с e006 на классах 1–2 — цена «загрязнения» групповых признаков строками PubChem."""
    keep = r["a_pid"] != PC_PID
    keys = r["a_key"][keep]
    base = _ranked(r, keys, r["a_s"][keep], r["a_pid"][keep], r["a_pop"][keep], None)
    return pol_e006(r, rel_promo=rel_promo, base=base)


def pol_frozen(r, n_pc: int = 10, delta: float = 0.0, gate: float = LIB_TAU, rel_promo: float = REL_PROMO) -> list:
    """pcrank «frozen»: BASE базового прогона (скоры s0) не меняется; первые n_pc структур списка sc входят со скором
    s1 + δ прогона с PubChem (неподвижны при POOLPOP). Нужны два прогона Engine.run на молекулу."""
    sel = _pc_sel(r, n_pc)
    if r["lib_max"] >= gate or not sel.any():
        return pol_e006(r, rel_promo=rel_promo)
    keys = np.concatenate([r["b_key"], r["a_key"][sel]])
    s = np.concatenate([r["b_s"], r["a_s"][sel] + delta])
    pid = np.concatenate([r["b_pid"], r["a_pid"][sel]])
    pop = np.concatenate([r["b_pop"], r["a_pop"][sel]])
    return _ranked(r, keys, s, pid, pop, pid >= 0)[:K]


def _pc_by_rank(r):
    """Список канала (строки PubChem группы a — первые n_sc списка sc), переупорядоченный по s1 ранкера; и разрыв
    s1(лучшая PubChem) − s1(лучшая не PubChem) прогона с PubChem."""
    sel = _pc_sel(r, K)
    if not sel.any():
        return [], -np.inf
    idx = np.flatnonzero(sel)
    idx = idx[np.argsort(-r["a_s"][idx], kind="stable")]
    rest = r["a_s"][r["a_pid"] != PC_PID]
    margin = float(r["a_s"][idx[0]] - (rest.max() if len(rest) else -np.inf))
    return [r["a_key"][i] for i in idx], margin


def pol_promote_rank(r, theta: float = 0.0, rel_promo: float = REL_PROMO) -> list:
    """Ранкер решает продвижение: список канала переупорядочен по s1, продвижение — при разрыве > θ (вместо правила
    rel / S и pop); слоты и ворота — E006."""
    pc, margin = _pc_by_rank(r)
    if not pc:
        return pol_e006(r, rel_promo=rel_promo)
    return pol_e006(r, rel_promo=rel_promo, pc=pc, promote=bool(margin > theta))


def pol_reorder(r, rel_promo: float = REL_PROMO) -> list:
    """Только порядок внутри списка канала — по s1 ранкера; правило продвижения и слоты E006 прежние."""
    pc, _ = _pc_by_rank(r)
    if not pc:
        return pol_e006(r, rel_promo=rel_promo)
    return pol_e006(r, rel_promo=rel_promo, pc=pc)


def pol_oracle_promote(r) -> list:
    """Оракул продвижения: слоты E006, продвижение — ровно когда первая структура канала верная."""
    pc = pc_keys(r)
    return pol_e006(r, promote=bool(pc and pc[0] in r["truth_keys"]))


def pol_oracle_switch(r) -> list:
    """Оракул переключателя (потолок выбора списка на том, что production может подать): лучший по RR из base, e006,
    списка канала sc и joint без сдвига при каждом N сетки — как если бы ворота знали, где истинная."""
    cands = [pol_e006(r), pol_base(r), pc_keys(r, "sc")] + [pol_joint(r, n_pc=n, delta=0.0) for n in GRID_NPC]
    return max(cands, key=lambda c: rr_of(c, r["truth_keys"]))


# ======================================================================================================= оценка
def bucket_of(r) -> str:
    if r.get("derived"):
        return "3x"
    c = int(r["cls"])
    if c in (1, 2):
        return str(c)
    return "3p" if r.get("truth_in_window") else "3x"


def half_of(key: str) -> int:
    from casmi.e1.sim import stable_hash

    return stable_hash(HALF_SALT + str(key)) % 2


def expand_records(recs: list[dict], derive_3x: bool = True, approx_derived: bool = False) -> list[dict]:
    """Записи + производные 3x из 3p (вычеркнута истинная PubChem); поле bucket. Производная берётся, только если её
    группа точная (прогон ax шарда или истинной не было среди строк PubChem); approx_derived — брать и приближённые
    (старые записи без ax; в отчёте — счётчик derived_approx)."""
    out = []
    for r in recs:
        r = dict(r, bucket=bucket_of(r))
        out.append(r)
        if derive_3x and r["bucket"] == "3p":
            q = strip_pc_truth(r)
            if q["derived_exact"] or approx_derived:
                q["bucket"] = "3x"
                out.append(q)
    return out


def rec_weights(buckets: np.ndarray, weights: dict, mask: np.ndarray | None = None) -> np.ndarray:
    """Вес записи = w_корзины / n_корзины (внутри mask): Σ вес·RR = Σ_b w_b · MRR_b. Пустые корзины — вес 0 (и сумма
    весов меньше 1: смесь нормируется на присутствующие корзины)."""
    mask = np.ones(len(buckets), bool) if mask is None else mask
    w = np.zeros(len(buckets))
    present = [b for b in BUCKETS if (mask & (buckets == b)).any() and weights.get(b, 0) > 0]
    tot = sum(weights[b] for b in present)
    for b in present:
        m = mask & (buckets == b)
        w[m] = weights[b] / tot / m.sum()
    return w


def wmrr(rr: np.ndarray, w: np.ndarray) -> float:
    return float((rr * w).sum())


@dataclass
class Family:
    """Семейство политик с сеткой параметров: параметр выбирается по одной половине структур, оценивается на другой."""
    name: str
    fn: object
    grid: list = field(default_factory=lambda: [{}])


def default_families() -> list[Family]:
    """Сетки семейств. В группе всегда первые n_sc (25) списка sc — то, что production может подать без правки канала;
    n_pc — сколько из них остаётся в итоговом порядке (порядок «чистый f·z» не перебирается: в pc_lists.json его нет)."""
    joint = [dict(n_pc=n, delta=d, pc_pop=p) for n in GRID_NPC for d in SEC_GRID_DELTA for p in (False, True)]
    frozen = [dict(n_pc=n, delta=d) for n in GRID_NPC for d in SEC_GRID_DELTA]
    return [
        Family("e006_tuned", pol_e006, [dict(rel_promo=x) for x in GRID_REL_PROMO]),
        Family("joint", pol_joint, joint),
        Family("frozen", pol_frozen, frozen),
        Family("promote_rank", pol_promote_rank, [dict(theta=t) for t in GRID_THETA]),
    ]


FIXED = {  # политики без подбора (имя → функция)
    "base": pol_base, "e006": pol_e006, "j1": pol_j1, "aug_strip": pol_aug_strip, "reorder": pol_reorder,
    "oracle_promote": pol_oracle_promote, "oracle_switch": pol_oracle_switch,
}
PCRANK_FAMILIES = ("joint", "frozen", "promote_rank")    # кандидаты GO (сравнивается лучший по перекрёстной оценке)


def crossfit(R: np.ndarray, halves: np.ndarray, buckets: np.ndarray, weights: dict) -> tuple[np.ndarray, list[int]]:
    """R (записи × точки сетки) RR. Для половины h точка выбирается по взвешенному MRR другой половины (1 − h); итоговый RR
    записи — в выбранной для её половины точке. → (rr, [точка для h = 0, точка для h = 1])."""
    rr = np.zeros(R.shape[0])
    chosen = []
    for h in (0, 1):
        other = halves != h
        w = rec_weights(buckets, weights, other)
        j = int(np.argmax(w @ R)) if other.any() else 0
        chosen.append(j)
        rr[halves == h] = R[halves == h, j]
    return rr, chosen


def boot_delta(d: np.ndarray, buckets: np.ndarray, weights: dict, n_boot: int, seed: int,
               mask: np.ndarray | None = None) -> dict:
    """Парный бутстреп Δ = Σ_b w_b·mean_b(d) (записи пересэмплируются внутри корзин). → {delta, lo, hi, se}."""
    mask = np.ones(len(d), bool) if mask is None else mask
    w = rec_weights(buckets, weights, mask)
    est = float((w * d).sum())
    rng = np.random.default_rng(seed)
    present = [b for b in BUCKETS if (mask & (buckets == b)).any() and weights.get(b, 0) > 0]
    tot = sum(weights[b] for b in present)
    bs = np.zeros(n_boot)
    for b in present:
        db = d[mask & (buckets == b)]
        means = db[rng.integers(0, len(db), (n_boot, len(db)))].mean(1)
        bs += weights[b] / tot * means
    return dict(delta=est, lo=float(np.quantile(bs, 0.025)) if n_boot else est,
                hi=float(np.quantile(bs, 0.975)) if n_boot else est, se=float(bs.std()) if n_boot else 0.0)


def top1_precision(rr_new, rr_ref, top_new, top_ref, buckets, weights, mask=None) -> dict:
    """Смены 1-го места против ориентира: доля лучше / хуже (взвешенно по корзинам)."""
    mask = np.ones(len(rr_new), bool) if mask is None else mask
    w = rec_weights(buckets, weights, mask)
    ch = np.array([a != b for a, b in zip(top_new, top_ref)]) & mask
    up = ch & (rr_new > rr_ref)
    down = ch & (rr_new < rr_ref)
    good, bad = float(w[up].sum()), float(w[down].sum())
    return dict(changed=float(w[ch].sum()), better=good, worse=bad,
                precision=good / (good + bad) if good + bad > 0 else None, n_changed=int(ch.sum()))


def scenarios(weights: dict, w3p_implied: float | None = None) -> dict:
    """Сценарии смеси: доля 3p 0.03 / 0.07 / 0.12 и доля, следующая из пробы LB 0.037 и MRR списка канала симуляции
    (w3p_implied, если есть; остальные корзины пропорционально), «незнаменитые» 3p (pop истинной ≤ OBSCURE_POP), только
    enveda, только np."""
    out = {"default": (weights, None)}
    rest = {b: v for b, v in weights.items() if b != "3p"}
    rs = sum(rest.values())
    xs = [0.03, 0.12]
    if w3p_implied is not None and np.isfinite(w3p_implied):
        xs.append(round(float(np.clip(w3p_implied, 0.01, 0.3)), 4))
    for i, x in enumerate(xs):
        name = "w3p=implied" if i == 2 else f"w3p={x}"
        out[name] = ({**{b: v / rs * (1 - x) for b, v in rest.items()}, "3p": x}, None)
    out["obscure3p"] = (weights, "obscure")
    out["enveda"] = (weights, "enveda")
    out["np"] = (weights, "np")
    return out


def scenario_mask(recs, kind) -> np.ndarray:
    if kind is None:
        return np.ones(len(recs), bool)
    if kind == "obscure":
        return np.array([r["bucket"] != "3p" or (r.get("truth_pop") is not None and r["truth_pop"] <= OBSCURE_POP)
                         for r in recs])
    return np.array([r.get("mode") == kind for r in recs])


def pc_source_stats(recs, w3p: float | None = None) -> dict:
    """Корзина 3p: где истинная в списках канала (обход sc / чистый f·z, ранг по s1 ранкера среди первых 25 sc).
    Проверка смеси: проба LB «только список канала» 0.037 ≈ f_pc · m_pc; m_pc — MRR@25 списка sc на 3p симуляции →
    f_pc_implied = 0.037 / m_pc; согласие с весом 3p — отношение в [0.5, 2] (оговорки: проба — FPNet A+B, симуляция —
    банк H; истинные 3p симуляции — структуры train). Сценарий w3p=implied — в G3."""
    p = [r for r in recs if r["bucket"] == "3p"]
    if not p:
        return {}
    out = dict(n=len(p))
    for name, col in (("sc", "pc_lab"), ("fz", "pcf_lab")):
        rk = np.array([int(np.flatnonzero(r[col])[0]) + 1 if r[col].any() else 10 ** 6 for r in p])
        out[name] = {f"rec@{k}": float((rk <= k).mean()) for k in (1, 5, 10, 25, 50)}
        out[name]["mrr@25"] = float(np.where(rk <= K, 1.0 / rk, 0.0).mean())
    rr = []
    for r in p:
        pc, _ = _pc_by_rank(r)
        rr.append(rr_of(pc, r["truth_keys"]))
    out["ranker_reorder_mrr@25"] = float(np.mean(rr))
    out["truth_pass2"] = float(np.mean([bool(r.get("truth_pass2")) for r in p]))
    out["truth_generated_too"] = float(np.mean([bool(r.get("truth_pc_gen_dup")) for r in p]))   # строка PubChem не нужна
    pops = np.array([r["truth_pop"] for r in p if r.get("truth_pop") is not None], float)
    out["truth_pop_q"] = {q: float(np.quantile(pops, q)) for q in (0.1, 0.5, 0.9)} if len(pops) else {}
    out["obscure_share"] = float((pops <= OBSCURE_POP).mean()) if len(pops) else None
    m = out["sc"]["mrr@25"]
    f = LB_PROBE_PC / m if m > 0 else None
    ratio = f / w3p if f is not None and w3p else None
    out["w3p_check"] = dict(lb_probe=LB_PROBE_PC, m_pc_sim=m, f_pc_implied=f, w3p=w3p, ratio=ratio,
                            consistent=None if ratio is None else bool(0.5 <= ratio <= 2.0))
    return out


def evaluate(recs: list[dict], weights: dict | None = None, families: list[Family] | None = None, n_boot: int = 1000,
             seed: int = 0, ref_fixed: str = "e006") -> dict:
    """Все политики на записях (после expand_records). → отчёт: MRR по корзинам и взвешенный, перекрёстный подбор семейств,
    Δ против e006 (production), настроенного e006 и base с ДИ — по всем записям и по одним «родным» (без производных 3x),
    Δ на 3x отдельно для родных и производных, сценарии, точность смен 1-го места, источник PubChem, вердикт."""
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    families = default_families() if families is None else families
    n = len(recs)
    buckets = np.array([r["bucket"] for r in recs])
    halves = np.array([half_of(r["key"]) for r in recs])
    derived = np.array([bool(r.get("derived")) for r in recs], bool)
    native = ~derived
    w0 = rec_weights(buckets, weights)
    rep = dict(n=n, weights=weights, counts={b: int((buckets == b).sum()) for b in BUCKETS},
               counts_native={b: int(((buckets == b) & native).sum()) for b in BUCKETS},
               counts_mode={str(k): int(v) for k, v in Counter(r.get("mode") for r in recs).items()},
               derived_3x=int(derived.sum()),
               derived_approx=int(sum(bool(r.get("derived")) and not r.get("derived_exact", True) for r in recs)),
               policies={}, families={})
    finals: dict[str, list] = {}
    rrs: dict[str, np.ndarray] = {}

    def summarize(name, rr):
        d = dict(wmrr=wmrr(rr, w0))
        for b in BUCKETS:
            m = buckets == b
            d[f"mrr_{b}"] = float(rr[m].mean()) if m.any() else None
        return d

    for name, fn in FIXED.items():
        fin = [fn(r) for r in recs]
        finals[name] = fin
        rrs[name] = np.array([rr_of(f, r["truth_keys"]) for f, r in zip(fin, recs)])
        rep["policies"][name] = summarize(name, rrs[name])
    for fam in families:
        R = np.array([[rr_of(fam.fn(r, **p), r["truth_keys"]) for p in fam.grid] for r in recs]).reshape(n, len(fam.grid))
        rr, chosen = crossfit(R, halves, buckets, weights)
        full = int(np.argmax(w0 @ R))
        fin = [fam.fn(r, **fam.grid[chosen[int(h)]]) for r, h in zip(recs, halves)]
        finals[fam.name] = fin
        rrs[fam.name] = rr
        rep["families"][fam.name] = dict(summarize(fam.name, rr), chosen=[fam.grid[j] for j in chosen],
                                         best_full=fam.grid[full], best_full_wmrr=float(w0 @ R[:, full]),
                                         grid_size=len(fam.grid))
    rep["pc_source"] = pc_source_stats(recs, weights.get("3p"))
    w3p_imp = (rep["pc_source"].get("w3p_check") or {}).get("f_pc_implied")
    scen = scenarios(weights, w3p_imp)
    top1 = {k: [f[0] if f else None for f in v] for k, v in finals.items()}
    refs = [x for x in (ref_fixed, "e006_tuned", "base") if x in rrs]
    rep["delta"] = {}
    known = np.isin(buckets, ["1", "2"])
    x_nat, x_der = (buckets == "3x") & native, (buckets == "3x") & derived
    pres = [b for b in BUCKETS if (buckets == b).any() and weights.get(b, 0) > 0]
    share3x = weights.get("3x", 0.0) / sum(weights[b] for b in pres) if "3x" in pres else 0.0
    modes = np.array([r.get("mode") for r in recs])
    for name in list(FIXED) + [f.name for f in families]:
        rep["delta"][name] = {}
        for ref in refs:
            if ref == name:
                continue
            d = rrs[name] - rrs[ref]
            rep["delta"][name][ref] = dict(
                all=boot_delta(d, buckets, weights, n_boot, seed),
                native=boot_delta(d, buckets, weights, n_boot, seed + 2, native),
                known=boot_delta(d, buckets, weights, n_boot, seed + 1, known),
                known_mode={m: boot_delta(d, buckets, weights, 0, seed, known & (modes == m))
                            for m in ("enveda", "np") if (known & (modes == m)).any()},
                by_bucket={b: float(d[buckets == b].mean()) if (buckets == b).any() else None for b in BUCKETS},
                by_3x={"native": float(d[x_nat].mean()) if x_nat.any() else None,
                       "derived": float(d[x_der].mean()) if x_der.any() else None},
                harm_3x={"native": share3x * float(d[x_nat].mean()) if x_nat.any() else None,
                         "derived": share3x * float(d[x_der].mean()) if x_der.any() else None},
                scenarios={s: boot_delta(d, buckets, wt, 0, seed, scenario_mask(recs, kind))["delta"]
                           for s, (wt, kind) in scen.items()},
                top1=top1_precision(rrs[name], rrs[ref], top1[name], top1[ref], buckets, weights))
    rep["scenario_counts"] = {s: {b: int((scenario_mask(recs, kind) & (buckets == b)).sum()) for b in BUCKETS}
                              for s, (_, kind) in scen.items()}      # пустая 3p — сценарий проверяет только вред
    rep["promotion"] = promotion_table(recs, rep["families"].get("promote_rank", {}).get("best_full", {}).get("theta", 0.0))
    rep["runtime"] = runtime_stats(recs)
    rep["verdict"] = verdict(rep)
    return rep


def promotion_table(recs, theta: float) -> dict:
    """Взаимодействие правил продвижения (lib_max < 0.9, непустой канал): правило E006 (rel > 150 или S/pop) против
    разрыва ранкера > θ — согласие и точность каждого (первая структура канала верна)."""
    tab = Counter()
    for r in recs:
        if r["bucket"] == "3x" and r.get("derived"):
            continue
        if not len(r["pc_key"]) or r["lib_max"] >= LIB_TAU:
            continue
        old = (r.get("pc_S") is not None and float(r["pc_S"]) > S_TAU and float(r.get("pc_top_pop") or 0) >= POP_TAU) \
            or _rel(r) > REL_PROMO
        pc, margin = _pc_by_rank(r)
        new = bool(pc) and margin > theta
        tab[(bool(old), new, bool(r["pc_key"][0] in r["truth_keys"]), bool(pc and pc[0] in r["truth_keys"]))] += 1
    out = dict(theta=theta, n=int(sum(tab.values())))
    for name, sel in (("e006", lambda o, n_, a, b: o), ("ranker", lambda o, n_, a, b: n_)):
        fired = sum(v for k, v in tab.items() if sel(*k))
        hit = sum(v for k, v in tab.items() if sel(*k) and (k[2] if name == "e006" else k[3]))
        out[name] = dict(fired=int(fired), precision=hit / fired if fired else None)
    out["both"] = int(sum(v for k, v in tab.items() if k[0] and k[1]))
    return out


def runtime_stats(recs) -> dict:
    """Время по этапам (только родные записи). extra_over_base_p50 — то, что добавит production: записи + один прогон с
    PubChem (a); прогоны j (повтор j1) и ax (производные 3x) — только симуляция, в отчёте отдельно."""
    cols = ("sec_base", "sec_pc", "sec_entries", "sec_aug", "sec_j", "sec_ax", "sec_total")
    real = [r for r in recs if not r.get("derived")]
    out = {}
    for c in cols:
        v = np.array([r.get(c) for r in real if r.get(c) is not None], float)
        v = v[np.isfinite(v)]
        if len(v):
            out[c] = dict(mean=float(v.mean()), p50=float(np.median(v)), p90=float(np.quantile(v, 0.9)))
    if "sec_base" in out and "sec_aug" in out:
        extra = out["sec_aug"]["p50"] + out.get("sec_entries", {}).get("p50", 0.0)
        out["extra_over_base_p50"] = extra / max(out["sec_base"]["p50"], 1e-9)
    return out


def j1_gate(j1: float | None) -> tuple[bool, str]:
    """G4: симуляция должна повторить вред j1 не только знаком: j1 − e006 ≤ GO_J1_MAX (−0.01) на уровне BASE (на LB
    −0.042, и это уже после разбавления ENG / ICE / GL). ≥ 0 — противоречит LB; (−0.01, 0) — неубедительно (недооценка
    в 4+ раза ровно того механизма, от которого зависит оценка вреда pcrank): в обоих случаях NO-GO."""
    if j1 is None or not np.isfinite(j1):
        return False, "нет j1"
    if j1 >= 0:
        return False, "contradicts"
    if j1 > GO_J1_MAX:
        return False, "inconclusive"
    return True, "reproduced"


def verdict(rep: dict) -> dict:
    """Ворота (docs/pcrank-plan.md §6). Кандидат — лучший по перекрёстной оценке из PCRANK_FAMILIES против e006_tuned;
    ориентиры — e006_tuned (порог продвижения rel подобран так же перекрёстно — честный соперник «просто перенастроить
    порог») и base (без PubChem): прирост нужен против лучшего из них."""
    fams = {k: v for k, v in rep["families"].items() if k in PCRANK_FAMILIES}
    if not fams or "e006_tuned" not in rep["families"]:
        return dict(go=False, reason="нет семейств pcrank или e006_tuned")
    best = max(fams, key=lambda k: rep["delta"][k]["e006_tuned"]["all"]["delta"])
    D = rep["delta"][best]["e006_tuned"]
    B = rep["delta"][best].get("base")
    cn = rep.get("counts_native", rep["counts"])
    g = {}
    g["G0_data"] = dict(ok=cn.get("3p", 0) >= MIN_3P and cn.get("3x", 0) >= MIN_3X_NATIVE, n_3p=cn.get("3p", 0),
                        n_3x_native=cn.get("3x", 0), n_3x_derived=rep.get("derived_3x", 0),
                        min_3p=MIN_3P, min_3x_native=MIN_3X_NATIVE)
    d3p = D["by_bucket"].get("3p")
    ok_base = B is None or (B["all"]["delta"] >= GO_MIN_DELTA and B["all"]["lo"] > 0)
    g["G1_gain"] = dict(ok=bool(D["all"]["delta"] >= GO_MIN_DELTA and D["all"]["lo"] > 0
                                and D["native"]["delta"] >= GO_MIN_DELTA and d3p is not None and d3p > 0 and ok_base),
                        delta=D["all"]["delta"], lo=D["all"]["lo"], hi=D["all"]["hi"], native=D["native"]["delta"],
                        native_lo=D["native"]["lo"], delta_3p=d3p,
                        vs_base=None if B is None else dict(delta=B["all"]["delta"], lo=B["all"]["lo"]))
    km = D.get("known_mode", {})
    h3 = D.get("harm_3x", {})
    ok_3x = all(v is None or v >= GO_HARM_3X for v in h3.values())
    g["G2_harm"] = dict(ok=bool(D["known"]["delta"] >= GO_HARM_KNOWN and all(v["delta"] >= GO_HARM_MODE for v in km.values())
                                and ok_3x),
                        known=D["known"]["delta"], by_mode={m: v["delta"] for m, v in km.items()}, harm_3x=h3)
    sc = D["scenarios"]
    cnt = rep.get("scenario_counts", {})
    thin = sorted(k for k in sc if cnt.get(k, {}).get("3p", MIN_3P) < MIN_3P)   # без 3p сценарий меряет только вред
    g["G3_robust"] = dict(ok=all(v > 0 for k, v in sc.items() if k not in thin), scenarios=sc, skipped_thin_3p=thin)
    J = rep["delta"].get("j1", {}).get("e006", {})
    j1 = (J.get("native") or {}).get("delta")
    ok4, st4 = j1_gate(j1)
    g["G4_j1"] = dict(ok=ok4, status=st4, j1_minus_e006_native=j1, need_le=GO_J1_MAX,
                      j1_minus_e006_all=(J.get("all") or {}).get("delta"), by_bucket=J.get("by_bucket"),
                      ratio_to_lb=None if j1 is None else j1 / LB_J1)
    rt = rep.get("runtime", {}).get("extra_over_base_p50")
    g["G5_runtime"] = dict(ok=rt is not None and rt <= GO_RUNTIME, extra_over_base_p50=rt,
                           note="joint в production — один прогон с PubChem; frozen — два")
    pr = D["top1"]["precision"]
    g["G6_precision"] = dict(ok=pr is not None and pr >= GO_PRECISION, precision=pr, changed=D["top1"]["changed"])
    go = all(v["ok"] for v in g.values())
    reason = "все ворота пройдены" if go else "не пройдены: " + ", ".join(k for k, v in g.items() if not v["ok"])
    if not g["G0_data"]["ok"]:
        reason += " (мало записей 3p или родных 3x — вердикт о PubChem по таким данным не выносится)"
    if not ok4:
        reason += {"contradicts": " (симуляция не повторяет знак j1 на LB — ей нельзя верить в этом вопросе)",
                   "inconclusive": " (вред j1 в симуляции < 0.01 — механизм вреда недооценён, оценка вреда pcrank ненадёжна)"
                   }.get(st4, " (нет j1)")
    return dict(go=go, candidate=best, chosen=rep["families"][best]["chosen"], best_full=rep["families"][best]["best_full"],
                gates=g, reason=reason)


def report_md(rep: dict) -> str:
    """Короткая сводка отчёта (Markdown)."""
    L = [f"# pcrank: офлайн-оценка ({rep['n']} записей; корзины {rep['counts']}; родные {rep.get('counts_native')}; "
         f"производных 3x {rep['derived_3x']}, из них приближённых {rep.get('derived_approx', 0)})", "",
         f"Веса смеси: {rep['weights']}", "", "| политика | взв. MRR | 1 | 2 | 3p | 3x |", "|---|---|---|---|---|---|"]
    allp = {**rep["policies"], **{k: v for k, v in rep["families"].items()}}
    for k, v in allp.items():
        cells = [f"{v[f'mrr_{b}']:.4f}" if v.get(f"mrr_{b}") is not None else "—" for b in BUCKETS]
        L.append(f"| {k} | {v['wmrr']:.4f} | " + " | ".join(cells) + " |")

    def f4(x):
        return "—" if x is None else f"{x:+.4f}"

    L += ["", "| политика | Δ к e006_tuned [95% ДИ] | Δ родные | Δ к base | Δ классы 1+2 | Δ 3x родные / произв. | "
          "точность смен 1-го | сценарии (мин) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in rep["delta"].items():
        if "e006_tuned" not in v:
            continue
        a = v["e006_tuned"]
        pr = a["top1"]["precision"]
        vb = v.get("base", {}).get("all", {}).get("delta")
        L.append(f"| {k} | {a['all']['delta']:+.4f} [{a['all']['lo']:+.4f}, {a['all']['hi']:+.4f}] | "
                 f"{a['native']['delta']:+.4f} | {f4(vb)} | {a['known']['delta']:+.4f} | "
                 f"{f4(a['by_3x']['native'])} / {f4(a['by_3x']['derived'])} | {pr if pr is None else round(pr, 3)} | "
                 f"{min(a['scenarios'].values()):+.4f} |")
    vd = rep["verdict"]
    L += ["", f"**Вердикт: {'GO' if vd.get('go') else 'NO-GO'}** — {vd.get('reason')}; кандидат {vd.get('candidate')}, "
          f"параметры по половинам {vd.get('chosen')}, по всем записям {vd.get('best_full')}", ""]
    for k, v in vd.get("gates", {}).items():
        L.append(f"- {k}: {'ok' if v['ok'] else 'НЕТ'} — " + json.dumps({a: b for a, b in v.items() if a != 'ok'},
                                                                         ensure_ascii=False, default=str))
    L += ["", f"Источник PubChem (3p): {json.dumps(rep.get('pc_source'), ensure_ascii=False)}",
          f"Продвижение: {json.dumps(rep.get('promotion'), ensure_ascii=False)}",
          f"Время: {json.dumps(rep.get('runtime'), ensure_ascii=False)}"]
    return "\n".join(L) + "\n"


# ============================================================================================== сдвиг признаков
def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if not len(a) or not len(b):
        return float("nan")
    v = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b)).max())


def _top_pool_rows(rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """Строки пула (pid ≥ 0, не PubChem): первые n по s1 в каждой группе — тот же размер «верхушки», что у строк
    PubChem (≤ n_sc на группу)."""
    pl = rows[(rows["is_pc"] == 0) & (rows["pid"] >= 0)]
    if "s1" not in pl or not len(pl):
        return pl
    return pl.sort_values(["gid", "s1"], ascending=[True, False], kind="stable").groupby("gid", sort=False).head(n)


def shift_report(rows: pd.DataFrame, max_rows: int = 400_000, seed: int = 0, n_top: int = N_SC) -> dict:
    """Строки прогона с PubChem (группа a). ОПИСАТЕЛЬНО: строки PubChem отобраны каналом (sc), строки пула — ранкером
    (s1), отборы и базовые доли разные, поэтому числа — ориентир, а не оценка смещения скора.
    SMD и KS по признаку, AUC классификатора «PubChem или пул» (LightGBM, 3 фолда по группам) и признаки по gain: ложные
    строки PubChem против ложных строк пула из первых n_top по s1 в группе (одинаковый размер верхушки).
    Калибровка «доля истинных при том же s1»: строки PubChem — только из групп, где истинная среди строк PubChem (3p,
    истинная вошла в группу); строки пула — первые n_top по s1 из групп классов 1–2, где истинная среди них. В обоих
    наборах — ровно одна истинная на группу среди ≤ n_top строк; при равной доле по корзинам s1 скор не завышен."""
    from casmi.e1.engine import FEATURES

    pl_top = _top_pool_rows(rows, n_top)
    pc = rows[(rows["is_pc"] == 1) & (rows["label"] == 0)]
    pl = pl_top[pl_top["label"] == 0]
    out = dict(note=f"описательно: PubChem — отбор каналом (≤ {n_top} sc), пул — первые {n_top} по s1; разные отборы",
               n_pc=int(len(pc)), n_pool=int(len(pl)), features={})
    for f in FEATURES:
        a, b = pc[f].to_numpy(float), pl[f].to_numpy(float)
        sd = math.sqrt(0.5 * (a.var() + b.var())) if len(a) and len(b) else float("nan")
        out["features"][f] = dict(mean_pc=float(a.mean()) if len(a) else None, mean_pool=float(b.mean()) if len(b) else None,
                                  smd=float((a.mean() - b.mean()) / sd) if sd and sd > 1e-12 else 0.0, ks=ks_stat(a, b))
    out["top_smd"] = sorted(((k, v["smd"]) for k, v in out["features"].items()), key=lambda x: -abs(x[1]))[:15]
    out["top_ks"] = sorted(((k, v["ks"]) for k, v in out["features"].items() if v["ks"] == v["ks"]), key=lambda x: -x[1])[:15]
    try:
        import lightgbm as lgb

        d = pd.concat([pc.assign(_y=1), pl.assign(_y=0)])
        if len(d) > max_rows:
            d = d.sample(max_rows, random_state=seed)
        if d["_y"].nunique() == 2 and len(d) >= 60:
            X = d[list(FEATURES)].to_numpy(np.float32)
            y = d["_y"].to_numpy()
            fold = d["gid"].to_numpy() % 3
            p = np.zeros(len(y))
            gains = np.zeros(len(FEATURES))
            for f in range(3):
                tr, te = fold != f, fold == f
                if not te.any() or len(np.unique(y[tr])) < 2:
                    continue
                m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, min_data_in_leaf=20, verbose=-1,
                                   num_threads=2, seed=seed), lgb.Dataset(X[tr], y[tr]), 100)
                p[te] = m.predict(X[te])
                gains += m.feature_importance("gain")
            out["adv_auc"] = auc(y, p)
            out["adv_gain_top"] = [(FEATURES[i], float(gains[i])) for i in np.argsort(-gains)[:15]]
    except ImportError:
        out["adv_auc"] = None
    if "s1" in rows and len(rows):
        pc_all = rows[rows["is_pc"] == 1]
        g_pc = pc_all.loc[pc_all["label"] > 0, "gid"].unique()
        pc_c = pc_all[pc_all["gid"].isin(g_pc)]
        cls_ok = pl_top["cls"].isin((1, 2)) if "cls" in pl_top else pd.Series(True, index=pl_top.index)
        pl_k = pl_top[cls_ok]
        g_pl = pl_k.loc[pl_k["label"] > 0, "gid"].unique()
        pl_c = pl_k[pl_k["gid"].isin(g_pl)]
        both = np.concatenate([pc_c["s1"].to_numpy(float), pl_c["s1"].to_numpy(float)])
        out["calibration_sets"] = dict(n_groups_pc=int(len(g_pc)), n_rows_pc=int(len(pc_c)), n_groups_pool=int(len(g_pl)),
                                       n_rows_pool=int(len(pl_c)))
        cal = []
        if len(both):
            q = np.quantile(both, np.linspace(0, 1, 11))
            for b in range(10):
                def part(df):
                    bins = np.clip(np.searchsorted(q, df["s1"].to_numpy(float), "right") - 1, 0, 9)
                    m = bins == b
                    lab = df["label"].to_numpy()[m]
                    return int(m.sum()), (float(lab.mean()) if m.any() else None)
                n_pc, pos_pc = part(pc_c)
                n_pl, pos_pl = part(pl_c)
                cal.append(dict(bin=b, s1_lo=float(q[b]), n_pc=n_pc, pos_pc=pos_pc, n_pool=n_pl, pos_pool=pos_pl))
        out["calibration"] = cal
    return out


def auc(y, p) -> float:
    y = np.asarray(y)
    p = np.asarray(p, float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if not pos or not neg:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


# ===================================================================================== ранкер без cv-фолда оценки
def train_ranker(rows, groups, out, cv_fold: int, folds: int = 4, rounds: int = 500, seeds=(0, 1), params_json=None,
                 threads: int = 0, batches=None) -> dict:
    """Ранкер E1-lite на строках симуляции casmi.e1.sim без групп cv-фолда cv_fold (blake2b("cv:" + ключ) % folds), формат
    ranker_e1lite.pkl + поле pcrank (cv_fold, folds, число групп). Детерминированный LightGBM: шарды обучают одно и то же."""
    from casmi.e1 import rank
    from casmi.e1.engine import FEATURES
    from casmi.e1.ranker import RankerBag

    T0 = time.time()
    rp, gp = rank.expand(rows), rank.expand(groups)
    if batches:
        X, y, gid, ckey, G, _ = rank.load_batches(rp, gp, batches)
    else:
        X, y, gid, ckey, G = rank.load(rp, gp)
    gf = pd.Series(rank.cv_fold_of(G["key"].astype(str), folds), index=G["gid"].to_numpy())
    rf = gf.reindex(gid).to_numpy()
    pos = pd.Series(y).groupby(gid).sum()
    has_pos = pos.reindex(gid).to_numpy() > 0
    m = (rf != cv_fold) & has_pos
    params = rank.make_params(threads, params_json)
    params.update(deterministic=True, force_row_wise=True)
    rb = RankerBag(FEATURES, params, rounds)
    rb.fit(X[m], y[m], gid[m], None, seeds=tuple(seeds))
    info = dict(cv_fold=int(cv_fold), folds=int(folds), n_rows=int(m.sum()), n_groups=int(len(np.unique(gid[m]))),
                n_groups_held=int((gf == cv_fold).sum()), seconds=round(time.time() - T0, 1), batches=batches)
    rank.write_ranker(out, params, rounds, rb.boosters, seeds, None, int(m.sum()), info["n_groups"], rp,
                      extra=dict(pcrank=info))
    log("ранкер pcrank:", json.dumps(info))
    return info


def ranker_fold(path) -> dict | None:
    with open(path, "rb") as f:
        return pickle.load(f).get("pcrank")


# ============================================================================================= шард симуляции
_G: dict = {}


def _init_worker(bank_paths, device, threads, ranker):
    import torch

    torch.set_num_threads(threads)
    try:
        import numba

        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    except Exception:  # noqa: BLE001 — без numba локально
        pass
    from casmi.e1 import fpnet

    _G["E"].bank = fpnet.ModelBank(list(bank_paths), device=device)
    _G["scorer"] = Scorer(ranker, threads)


def _top_unique(keys, s, mask, n) -> list[int]:
    out, seen = [], set()
    for i in np.argsort(-np.asarray(s, np.float64), kind="stable"):
        if not mask[i] or keys[i] in seen:
            continue
        seen.add(keys[i])
        out.append(int(i))
        if len(out) >= n:
            break
    return out


def run_task(task: dict) -> dict:
    """Запрос: базовый прогон (BASE) → канал PubChem (z, best_pool_fz, списки) → прогоны с PubChem (Memo: поиск аналогов
    и генерация — из базового, считаются только признаки): a — первые n_sc списка sc; j — первые n_j1 (повтор j1);
    ax — класс 3 с истинной среди первых n_sc: первые n_sc списка без истинной (точная группа производной 3x) →
    запись и строки группы a."""
    from casmi.e1 import sim

    W, E, raw, store = _G["W"], _G["E"], _G.get("raw"), _G["store"]
    cfg, scorer, ppop = _G["ccfg"], _G["scorer"], _G["pool_pop"]
    n_sc, n_j1 = _G["n_sc"], _G["n_j1"]
    t0 = time.time()
    out = dict(gid=task["gid"], err="")
    pool0, rep0 = E.pool, E.rep
    try:
        spectra = [sim.spectrum(W, int(r), raw) for r in task["rows"]]
        nms = W.meta_nm[task["rows"]]
        nms = nms[np.isfinite(nms)]
        assert len(nms), "нет нейтральной массы"
        target = float(np.median(nms))
        mask = np.zeros(len(W.L.sid), bool)
        mask[task["hide"]] = True
        if task["cls"] == 1 and _G.get("rep_fix", True):
            rp = sim.patched_rep(W, E, task["hide"], _G["rep_pos"], mask)
            if rp is not None:
                E.rep = rp
        if task["cls"] == 3:
            E.pool = sim.DropPool(pool0, task["drop"])
        kw = dict(exclude=mask, exclude_sid=task["exclude_sid"], drop_pid=-1)

        def aug(ents, info):
            C, X, inf, is_pc = run_augmented(E, spectra, target, ents, **kw)
            s = scorer(X)
            y = sim.labels_v14(C.key, C.smiles, task["key"], task["tv14"])
            for i in np.flatnonzero(is_pc):
                y[i] = info[C.key[i]]["lab"]
            return dict(C=C, X=X, info=inf, is_pc=is_pc, s=s, y=y, pe=info)

        with Memo(E) as memo:
            t1 = time.time()
            C0, X0, info0 = E.run(spectra, target, **kw)
            s0 = scorer(X0)
            y0 = sim.labels_v14(C0.key, C0.smiles, task["key"], task["tv14"])
            t2 = time.time()
            z = molecule_logits(E.bank, spectra)
            assert z is not None, "нет логитов"
            bp = best_pool_fz(pool0, z, target, task["drop"])
            allow = frozenset({task["key"], task["tv14"]}) if task["cls"] == 3 else frozenset()
            truth = (W.st_smiles[task["sid"]], task["tv14"]) if task["cls"] == 3 else None
            ch = pc_channel(z, target, store, pool0.bits, _G["pool_keys"], cfg, allow, truth)
            t3 = time.time()
            gen_keys = memo.gen_keys()
            cache: dict = {}
            ents, info_a, cnt_a = channel_entries(ch["sc"], n_sc, gen_keys, pool0.bits, cache)
            t4 = time.time()
            A = aug(ents, info_a)
            t5 = time.time()
            J = None
            if n_j1 > 0:
                ents_j, info_j, _ = channel_entries(ch["sc"], n_j1, gen_keys, pool0.bits, cache)
                J = aug(ents_j, info_j)
            t6 = time.time()
            XA, sc_x = None, None
            if task["cls"] == 3 and any(e["lab"] for e in ch["sc"][:n_sc]):
                sc_x = [e for e in ch["sc"] if not e["lab"]]
                ents_x, info_x, _ = channel_entries(sc_x, n_sc, gen_keys, pool0.bits, cache)
                XA = aug(ents_x, info_x)
            t7 = time.time()
        rsc = {e["key"]: i for i, e in enumerate(ch["sc"])}
        rfz = {e["key"]: i for i, e in enumerate(ch["fz"])}
        k0 = [str(k) for k in C0.key]
        p0 = np.asarray(C0.pid, np.int64)
        bi = _top_unique(k0, s0, np.ones(len(k0), bool), TOPN)

        def pop_of(p, k, pe):
            return float(ppop[p]) if p >= 0 else (pe[k]["pop"] if p == PC_PID else 0.0)

        def pack(g, R, ranks):
            k = [str(x) for x in R["C"].key]
            p = np.asarray(R["C"].pid, np.int64)
            idx = _top_unique(k, R["s"], ~R["is_pc"], TOPN) + [int(i) for i in np.flatnonzero(R["is_pc"])]
            return idx, {f"{g}_key": [k[i] for i in idx], f"{g}_s": [float(R["s"][i]) for i in idx],
                         f"{g}_pid": [int(p[i]) for i in idx], f"{g}_lab": [int(R["y"][i]) for i in idx],
                         f"{g}_pop": [pop_of(int(p[i]), k[i], R["pe"]) for i in idx],
                         f"{g}_rsc": [ranks.get(k[i], -1) if p[i] == PC_PID else -1 for i in idx]}

        ai, grp_a = pack("a", A, rsc)
        k1 = grp_a["a_key"]
        grp_a["a_rfz"] = [rfz.get(k, -1) if p == PC_PID else -1 for k, p in zip(k1, grp_a["a_pid"])]
        grp_j = pack("j", J, rsc)[1] if J is not None else {f"j_{c}": None for c in GROUP_COLS}
        grp_x = (pack("ax", XA, {e["key"]: i for i, e in enumerate(sc_x)})[1] if XA is not None
                 else {f"ax_{c}": None for c in GROUP_COLS})
        rec = dict(
            gid=task["gid"], plan=_G.get("plan", ""), shard=_G.get("shard", 0), cls=task["cls"], cls_req=task["cls_req"],
            sid=task["sid"], key=task["key"], key_v14=task["tv14"], mode=task["mode"], is_np=task["is_np"],
            n_spec=len(task["rows"]), target=target,
            lib_max=float(info0.get("lib_max", 0.0)), lib_max_aug=float(A["info"].get("lib_max", 0.0)),
            n_cand_base=int(len(k0)), n_cand_aug=int(len(A["C"].key)), n_gen=int(info0.get("n_gen", 0)),
            n_pc_rows=int(A["is_pc"].sum()), n_sc=n_sc, n_entries_req=min(n_sc, len(ch["sc"])),
            n_entry_fail=int(cnt_a["fail"]), n_gen_dup=int(cnt_a["gen_dup"]),
            truth_pc_gen_dup=bool(any(e["lab"] and e["key"] in gen_keys for e in ch["sc"][:n_sc])),
            ax_run=XA is not None, ax_exact=True, j_run=J is not None,
            pc_n_window=ch["n_window"], pc_n_pass1=ch["n_pass1"], pc_n_pass2=ch["n_pass2"], pc_n_keyed=ch["n_keyed"],
            pc_n_in_pool=ch["n_in_pool"], pc_fz_top=ch["fz_top"], pc_S=ch["S"], pc_top_pop=ch["top_pop"],
            best_pool_fz=bp, truth_in_window=ch["truth_in_window"], truth_best_tan=ch["truth_best_tan"],
            truth_pass2=ch["truth_pass2"], truth_rank_sc=ch["truth_rank_sc"], truth_rank_fz=ch["truth_rank_fz"],
            truth_pop=ch["truth_pop"], truth_in_base=bool(y0.any()),
            b_key=[k0[i] for i in bi], b_s=[float(s0[i]) for i in bi], b_pid=[int(p0[i]) for i in bi],
            b_lab=[int(y0[i]) for i in bi], b_pop=[pop_of(int(p0[i]), k0[i], {}) for i in bi],
            **grp_a, **grp_j, **grp_x,
            pc_key=[e["key"] for e in ch["sc"]], pc_sc=[e["sc"] for e in ch["sc"]], pc_fz=[e["fz"] for e in ch["sc"]],
            pc_pop=[e["pop"] for e in ch["sc"]], pc_lab=[e["lab"] for e in ch["sc"]],
            pcf_key=[e["key"] for e in ch["fz"]], pcf_fz=[e["fz"] for e in ch["fz"]], pcf_lab=[e["lab"] for e in ch["fz"]],
            sec_base=t2 - t1, sec_pc=t3 - t2, sec_entries=t4 - t3, sec_aug=t5 - t4,
            sec_j=t6 - t5 if J is not None else None, sec_ax=t7 - t6 if XA is not None else None)
        C1, X1, s1, y1, is_pc = A["C"], A["X"], A["s"], A["y"], A["is_pc"]
        kk1 = [str(k) for k in C1.key]
        p1 = np.asarray(C1.pid, np.int64)
        ri = sorted(set(ai) | set(int(i) for i in np.flatnonzero(y1 > 0)))
        out.update(rec=rec, X=X1[ri].astype(np.float32), rows=dict(
            gid=np.full(len(ri), task["gid"], np.int64), ckey=[kk1[i] for i in ri], label=y1[ri].astype(np.int8),
            pid=p1[ri], is_pc=is_pc[ri].astype(np.int8), s1=s1[ri].astype(np.float32),
            rsc=np.array([rsc.get(kk1[i], -1) if p1[i] == PC_PID else -1 for i in ri], np.int64),
            rfz=np.array([rfz.get(kk1[i], -1) if p1[i] == PC_PID else -1 for i in ri], np.int64),
            cls=np.full(len(ri), task["cls"], np.int8)))
    except Exception as e:  # noqa: BLE001 — запрос с ошибкой пропускается, счётчик — в summary
        out["err"] = f"{type(e).__name__}: {e}"
    finally:
        E.pool, E.rep = pool0, rep0
    out["sec"] = time.time() - t0
    if "rec" in out:
        out["rec"]["sec_total"] = out["sec"]
    return out


def parity_check(P, n: int = 200, seed: int = 0) -> dict:
    """Те же ли признаки у структуры, пришедшей из PubChem, что у неё же в пуле: фингерпринт (raw_fingerprint по SMILES
    после standardize_smiles против pool_fp), фрагменты (fragments_for_smiles против pool_frag_*), ключ — на выборке пула,
    отдельно для строк train (src 0) и COCONUT."""
    rng = np.random.default_rng(seed)
    if n <= 0 or not len(P.key):
        return {}
    pids = rng.choice(len(P.key), size=min(n, len(P.key)), replace=False)
    res = {}
    for p in pids:
        grp = "train" if int(P.src[p]) == 0 else "other"
        d = res.setdefault(grp, Counter())
        d["n"] += 1
        e = make_entry(P.smiles[p], P.key[p], P.bits)
        if e is None:
            d["entry_none"] += 1
            continue
        diff = int((e["fp"] != P.fps([p])[0]).sum())
        d["fp_equal"] += diff == 0
        d["fp_bitdiff_sum"] += diff
        fr = np.sort(np.asarray(P.frags(int(p)), float))
        fe = np.sort(np.asarray(e["frags"], float))
        d["frag_equal"] += len(fr) == len(fe) and bool(np.allclose(fr, fe, atol=1e-6))
        d["key_equal"] += chem.score_key(e["smiles"]) == P.key[p]
    return {g: dict(v) for g, v in res.items()}


def parity_gate(par: dict, min_frac: float, min_n: int = 20) -> dict:
    """Ворота паритета до старта работников: у строк train (их SMILES уже канонизированы организаторами) фингерпринт
    и фрагменты записи PubChem должны совпадать с pool_fp / pool_frag_* у ≥ min_frac выборки. Иначе признаки всех строк
    PubChem посчитаны не так, как у пула, и прогон (~15 CPU-ч) дал бы вердикт по неверным признакам. COCONUT — только в
    отчёте (его SMILES не канонизированы, расхождения ожидаемы и для пула)."""
    t = par.get("train") or {}
    n = int(t.get("n", 0))
    if min_frac <= 0 or n < min_n:
        return dict(ok=True, checked=False, n=n, min_n=min_n)
    fp, fr = t.get("fp_equal", 0) / n, t.get("frag_equal", 0) / n
    return dict(ok=bool(fp >= min_frac and fr >= min_frac), checked=True, n=n, fp_equal=fp, frag_equal=fr, min=min_frac)


def write_records(recs: list[dict], path: Path) -> int:
    pd.DataFrame(recs).to_parquet(path, index=False, compression="zstd")
    return len(recs)


def write_rows(res: list[dict], path: Path) -> int:
    from casmi.e1.engine import FEATURES

    X = np.concatenate([r["X"] for r in res]).astype(np.float32)
    df = pd.DataFrame(X, columns=list(FEATURES))
    meta = {c: np.concatenate([np.asarray(r["rows"][c]) for r in res]) for c in res[0]["rows"]}
    for i, (c, v) in enumerate(meta.items()):
        df.insert(i, c, v)
    df.to_parquet(path, index=False, compression="zstd")
    return len(df)


def load_records(paths, allow_mixed: bool = False) -> list[dict]:
    """Записи шардов. Записи разных прогонов (поле plan — хэш рецепта: dev-кернел, другой сид, другой n_sc …) вместе не
    читаются (allow_mixed — разрешить, если gid не пересекаются). Повтор gid допустим только у одного и того же запроса
    (тот же key, cls, plan: файл скачан дважды) — иначе ошибка (gid = shard·10⁶ + номер: у dev-кернела и шарда 0 они
    совпадают при разных запросах)."""
    from casmi.e1 import rank

    files = rank.expand(paths if isinstance(paths, (list, tuple)) else [paths])
    assert files, f"нет записей: {paths}"
    parts = []
    for p in files:
        d = pd.read_parquet(p)
        d["_file"] = str(p)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if "plan" in df:
        plans = sorted(set(df["plan"].fillna("").astype(str)))
        if len(plans) > 1 and not allow_mixed:
            by = df.groupby(df["plan"].fillna("").astype(str))["_file"].agg(lambda x: sorted(set(x)))
            raise ValueError(f"записи разных прогонов (plan {plans}): {by.to_dict()} — оцени их по отдельности")
    ident = [c for c in ("gid", "key", "cls", "plan") if c in df]
    dup = df["gid"].duplicated(keep=False)
    if dup.any():
        u = df.loc[dup, ident].astype(str).drop_duplicates()
        bad = u["gid"][u["gid"].duplicated(keep=False)].unique()
        if len(bad):
            ex = df.loc[df["gid"].astype(str).isin(bad[:3]), ident + ["_file"]].to_dict("records")
            raise ValueError(f"повтор gid у разных запросов ({len(bad)} gid; например {ex}): скачанный dev-кернел рядом "
                             f"с шардами или перезапуск шарда с другим рецептом")
        df = df.drop_duplicates("gid")
    df = df.drop(columns="_file").sort_values("gid").reset_index(drop=True)
    recs = []
    for row in df.to_dict("records"):
        for c in NULLABLE:                      # parquet: None в числовых колонках читается как NaN
            v = row.get(c)
            if v is not None and isinstance(v, float) and math.isnan(v):
                row[c] = None
        recs.append(as_record(row))
    return recs


def plan_tag(cfg, args) -> str:
    """Хэш рецепта прогона без номера шарда: у шардов одного прогона — один, у dev-кернела и других сидов — другой."""
    d = {k: v for k, v in asdict(cfg).items() if k != "shard"}
    d.update(holdout_folds=list(args.holdout_folds), cv_fold=args.cv_fold, cv_folds=args.cv_folds, n_sc=args.n_sc,
             n_j1=args.n_j1, k_deep=args.k_deep)
    return hashlib.blake2b(json.dumps(d, sort_keys=True, default=str).encode(), digest_size=6).hexdigest()


NULLABLE = ("pc_fz_top", "pc_S", "truth_pop", "truth_in_window", "truth_pass2", "truth_best_tan")


def run(args) -> dict:
    from casmi.e1 import rank, sim
    from casmi.e1.engine import Engine, EngineCfg

    T0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = sim.SimCfg(n_queries=args.n_queries, shard=args.shard, n_shards=args.n_shards, seed=args.seed,
                     class_mix=tuple(float(x) for x in args.class_mix.split(",")), w_np=args.w_np, p_enveda=args.p_enveda,
                     query_frac=args.query_frac, max_spec=args.max_spec, max_q_np=args.max_q_np, min_peaks=args.min_peaks,
                     ppm_consistent=args.ppm_consistent, np_class1=args.np_class1, rep_fix=not args.no_rep_fix)
    tag = f"s{cfg.shard}"
    assert 0 < args.n_sc < args.k_deep and args.n_j1 <= args.k_deep, \
        f"n_sc {args.n_sc} < k_deep {args.k_deep} (ax берёт n_sc из списка без истинной), n_j1 {args.n_j1} ≤ k_deep"
    rk = ranker_fold(args.ranker)
    if not args.allow_any_ranker:
        assert rk is not None and rk["cv_fold"] == args.cv_fold and rk["folds"] == args.cv_folds, \
            f"ранкер {args.ranker} обучен не без cv-фолда {args.cv_fold}/{args.cv_folds} ({rk}): утечка структур оценки"
    bank_info = sim.check_bank(args.bank, args.holdout_folds) if not args.no_check_bank else [{"path": p} for p in args.bank]
    excl = sim.load_keys(args.exclude_keys)
    W = sim.World(args.work)
    W.set_eligible(cfg.ppm_consistent, cfg.min_peaks)
    split = pd.read_parquet(args.split) if args.split else None
    U, ustats = sim.universe(W, cfg, split, args.holdout_folds, excl)
    if args.cv_fold >= 0:
        U = U[rank.cv_fold_of(W.st_key[U], args.cv_folds) == args.cv_fold]
    ustats["cv_fold"] = dict(fold=args.cv_fold, folds=args.cv_folds, shard_after=int(len(U)))
    tasks, skipped = sim.plan(W, U, cfg, excl)
    log(f"вселенная {ustats}; план {len(tasks)} запросов, отсев {dict(skipped)}")
    summary = dict(cfg=asdict(cfg), holdout_folds=list(args.holdout_folds), bank=bank_info, universe=ustats,
                   skipped=dict(skipped), planned=len(tasks), planned_cls=dict(Counter(t["cls"] for t in tasks)),
                   planned_mode=dict(Counter(t["mode"] for t in tasks)),
                   ranker=dict(path=str(args.ranker), pcrank=rk, sha256=ranker_sha(args.ranker)),
                   channel=asdict(ChannelCfg(k_deep=args.k_deep)), n_sc=args.n_sc, n_j1=args.n_j1, plan=plan_tag(cfg, args),
                   pc_dir=args.pc_dir, pop_dir=args.pop_dir, versions=sim.versions())
    if args.dry_run:
        (out / f"pcrank_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        return summary
    raw = None
    if args.peaks == "raw":
        assert args.train, "--peaks raw: нужен --train"
        allrows = np.concatenate([t["rows"] for t in tasks]) if tasks else np.zeros(0, np.int64)
        raw = sim.read_raw_peaks(args.train, allrows, W.L.prec)
    store = PCStore(args.pc_dir, args.pop_dir)
    pool_pop = np.zeros(len(W.P.key), np.float64)
    if args.pool_pop_dir:
        pool_pop = (np.load(os.path.join(args.pool_pop_dir, "pool_lsid.npy")).astype(np.float64)
                    + np.load(os.path.join(args.pool_pop_dir, "pool_lpmid.npy")).astype(np.float64))
        assert len(pool_pop) == len(W.P.key), (len(pool_pop), len(W.P.key))
    summary["pool_pop"] = bool(args.pool_pop_dir)
    summary["store"] = dict(n=int(len(store.mass)), pop=store.has_pop)
    summary["parity"] = parity_check(W.P, args.check_parity)
    summary["parity_gate"] = parity_gate(summary["parity"], args.parity_min, args.parity_min_n)
    log("паритет PubChem ↔ пул:", json.dumps(summary["parity"]), "| ворота:", json.dumps(summary["parity_gate"]))
    if not summary["parity_gate"]["ok"]:
        (out / f"pcrank_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        raise AssertionError(f"паритет PubChem ↔ пул ниже {args.parity_min}: {summary['parity_gate']} — признаки строк "
                             f"PubChem считались бы не так, как у пула; прогон остановлен до работников")
    E = Engine(W.L, W.P, W.tfp, EngineCfg(generate=True), None, verbose=True)
    _G.update(W=W, E=E, raw=raw, rep_fix=cfg.rep_fix, rep_pos=sim.rep_positions(E), store=store,
              ccfg=ChannelCfg(k_deep=args.k_deep), pool_keys=set(W.P.key.tolist()), pool_pop=pool_pop,
              n_sc=args.n_sc, n_j1=args.n_j1, plan=summary["plan"], shard=cfg.shard)
    results, buf, part, n_rows, stopped, stalled = {}, [], 0, 0, False, False
    budget = args.hours * 3600 if args.hours > 0 else float("inf")

    def flush():
        nonlocal buf, part, n_rows
        if buf:
            n_rows += write_rows(buf, out / f"pcrank_rows_{tag}_p{part:03d}.parquet")
            part += 1
            buf = []
        recs = [r["rec"] for r in results.values() if not r["err"]]
        if recs:
            write_records(recs, out / f"pcrank_groups_{tag}.parquet")

    def take(res):
        results[res["gid"]] = res
        if not res["err"]:
            buf.append(res)
        if len(buf) >= args.flush_every:
            flush()
        k = len(results)
        if k % args.log_every == 0 or k == len(tasks):
            sec = [r["sec"] for r in results.values()]
            log(f"{k}/{len(tasks)} запросов, ошибок {sum(bool(r['err']) for r in results.values())}, "
                f"{np.mean(sec):.2f} с/запрос (p90 {np.percentile(sec, 90):.2f}), {time.time() - T0:.0f} с")

    init = (args.bank, args.device, args.threads, args.ranker)
    if args.workers <= 1:
        _init_worker(*init)
        for t in tasks:
            take(run_task(t))
            if time.time() - T0 > budget:
                stopped = True
                break
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
            it = pool.imap_unordered(run_task, tasks, chunksize=1)
            for _ in range(len(tasks)):
                try:
                    res = it.next(timeout=args.task_timeout if args.task_timeout > 0 else None)
                except mp.TimeoutError:
                    stalled = True
                    log(f"нет результата {args.task_timeout:.0f} с — останов")
                    pool.terminate()
                    break
                take(res)
                if time.time() - T0 > budget:
                    stopped = True
                    pool.terminate()
                    break
    flush()
    done = [r for r in results.values() if not r["err"]]
    errs = Counter(r["err"].split(":")[0] for r in results.values() if r["err"])
    recs = [r["rec"] for r in done]
    by_cls = {}
    for c in sorted({r["cls"] for r in recs}):
        x = [r for r in recs if r["cls"] == c]
        by_cls[int(c)] = dict(n=len(x), truth_in_base=float(np.mean([r["truth_in_base"] for r in x])),
                              truth_in_window=float(np.mean([bool(r["truth_in_window"]) for r in x])) if c == 3 else None,
                              ax_run=float(np.mean([r["ax_run"] for r in x])) if c == 3 else None,
                              truth_pc_gen_dup=float(np.mean([r["truth_pc_gen_dup"] for r in x])) if c == 3 else None,
                              gen_dup_p50=float(np.median([r["n_gen_dup"] for r in x])),
                              pc_window_p50=float(np.median([r["pc_n_window"] for r in x])),
                              lib_max_lt_tau=float(np.mean([r["lib_max"] < LIB_TAU for r in x])))
    summary.update(done=len(done), errors=dict(errs), err_examples=[r["err"] for r in results.values() if r["err"]][:5],
                   stopped_by_budget=stopped, stalled=stalled, lost=len(tasks) - len(results), n_rows=n_rows, n_parts=part,
                   workers=args.workers, threads=args.threads, by_cls=by_cls, runtime=runtime_stats(recs),
                   lib_max_aug_equal=float(np.mean([abs(r["lib_max"] - r["lib_max_aug"]) < 1e-9 for r in recs])) if recs else None,
                   wall_seconds=round(time.time() - T0, 1),
                   queries_per_hour=round(len(done) / max(time.time() - T0, 1e-9) * 3600, 1))
    (out / f"pcrank_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    log("итог:", json.dumps({k: summary[k] for k in ("planned", "done", "errors", "n_rows", "by_cls", "runtime")},
                            ensure_ascii=False, default=str))
    return summary


# ================================================================================================== CLI
def cmd_eval(args) -> dict:
    recs = expand_records(load_records(args.groups, args.allow_mixed), derive_3x=not args.no_derive,
                          approx_derived=args.approx_derived)
    w = dict(DEFAULT_WEIGHTS)
    if args.weights:
        w.update({k: float(v) for k, v in (x.split(":") for x in args.weights.split(","))})
    rep = evaluate(recs, w, n_boot=args.boot, seed=args.seed)
    Path(args.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    md = report_md(rep)
    if args.md:
        Path(args.md).write_text(md)
    print(md, flush=True)
    return rep


def cmd_shift(args) -> dict:
    from casmi.e1 import rank

    files = rank.expand(args.rows)
    assert files, f"нет строк: {args.rows}"
    rows = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    rep = shift_report(rows)
    Path(args.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    log("сдвиг:", json.dumps({k: rep.get(k) for k in ("n_pc", "n_pool", "adv_auc", "top_smd")}, ensure_ascii=False))
    return rep


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-ranker", help="ранкер E1-lite без cv-фолда оценки")
    t.add_argument("--rows", nargs="+", required=True)
    t.add_argument("--groups", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--cv-fold", type=int, default=0)
    t.add_argument("--cv-folds", type=int, default=4)
    t.add_argument("--rounds", type=int, default=500)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    t.add_argument("--params", default=None, help="JSON поверх DEFAULT_PARAMS RankerBag")
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--batches", nargs="+", default=None, help="имена батчей (как casmi.e1.rank train --batches)")
    r = sub.add_parser("run", help="шард симуляции pcrank")
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--train", default=None)
    r.add_argument("--bank", nargs="+", required=True, help="H/holdout_H.pt (банк, не видевший фолда 0)")
    r.add_argument("--no-check-bank", action="store_true")
    r.add_argument("--split", default=None)
    r.add_argument("--holdout-folds", type=int, nargs="+", default=[0])
    r.add_argument("--exclude-keys", nargs="*", default=[])
    r.add_argument("--ranker", required=True)
    r.add_argument("--allow-any-ranker", action="store_true", help="не проверять, что ранкер обучен без cv-фолда оценки")
    r.add_argument("--cv-fold", type=int, default=0, help="запросы — только структуры cv-фолда (−1 — все: утечка!)")
    r.add_argument("--cv-folds", type=int, default=4)
    r.add_argument("--pc-dir", required=True, help="папка pc_mass / pc_off / pc_smiles.npy")
    r.add_argument("--pop-dir", default=None, help="папка pc_lsid / pc_lpmid.npy")
    r.add_argument("--pool-pop-dir", default=None, help="папка pool_lsid / pool_lpmid.npy (POOLPOP яч. 24)")
    r.add_argument("--n-sc", type=int, default=N_SC,
                   help="записей PubChem в группе a / ax: первые N списка sc (то, что production может подать)")
    r.add_argument("--n-j1", type=int, default=J1_N, help="записей в группе j (повтор j1); 0 — без прогона j")
    r.add_argument("--k-deep", type=int, default=J1_N)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n-shards", type=int, default=1)
    r.add_argument("--n-queries", type=int, default=800)
    r.add_argument("--seed", type=int, default=101)
    r.add_argument("--class-mix", default="0.2,0.2,0.6")
    r.add_argument("--w-np", type=float, default=2.0)
    r.add_argument("--p-enveda", type=float, default=0.5)
    r.add_argument("--query-frac", type=float, default=0.65)
    r.add_argument("--max-spec", type=int, default=16)
    r.add_argument("--max-q-np", type=int, default=6)
    r.add_argument("--min-peaks", type=int, default=3)
    r.add_argument("--ppm-consistent", type=float, default=10.0)
    r.add_argument("--np-class1", choices=["lib", "query"], default="lib")
    r.add_argument("--no-rep-fix", action="store_true")
    r.add_argument("--peaks", choices=["raw", "cache"], default="raw")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--device", default="cpu")
    r.add_argument("--hours", type=float, default=0.0)
    r.add_argument("--flush-every", type=int, default=100)
    r.add_argument("--task-timeout", type=float, default=1800.0)
    r.add_argument("--log-every", type=int, default=25)
    r.add_argument("--check-parity", type=int, default=200)
    r.add_argument("--parity-min", type=float, default=0.95,
                   help="ворота: доля строк train с тем же фингерпринтом и фрагментами (0 — без ворот)")
    r.add_argument("--parity-min-n", type=int, default=20, help="ворота паритета — при ≥ стольких строк train в выборке")
    r.add_argument("--dry-run", action="store_true")
    e = sub.add_parser("eval", help="политики, перекрёстный подбор, вердикт")
    e.add_argument("--groups", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--md", default=None)
    e.add_argument("--weights", default=None, help="например 1:0.15,2:0.25,3p:0.07,3x:0.53")
    e.add_argument("--boot", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--no-derive", action="store_true", help="без производных 3x из 3p")
    e.add_argument("--approx-derived", action="store_true",
                   help="брать и приближённые производные 3x (записи без прогона ax — старые шарды)")
    e.add_argument("--allow-mixed", action="store_true", help="разрешить записи разных прогонов (plan), если gid не пересекаются")
    s = sub.add_parser("shift", help="сдвиг признаков строк PubChem")
    s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "train-ranker":
        train_ranker(args.rows, args.groups, args.out, args.cv_fold, args.cv_folds, args.rounds, args.seeds, args.params,
                     args.threads, args.batches)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        cmd_shift(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
