"""Симуляция строк ранкера Engine 1 (E1-lite, WP7): запросы как в тесте → Engine.run → 94 признака FEATURES + метка.

Документ: docs/compliance-2026-10-15.md, WP7. Движок — перенесённый MIT-код (casmi.e1.engine / speclib / pool,
`Engine(L, P, train_fp_sel, EngineCfg(generate=True), bank)` — как в ячейке 18 E006), банк FPNet — наш H
(H/holdout_H.pt кернела casmi-e1fpnet-hs0: не видел структур фолда 0, наших сплитов и контрольных структур выбора
чекпойнта). Свой код здесь: вселенная структур, план запросов, маски исключения, пул без истинной, метки, шарды, работники.

Подкоманды (`python -m casmi.e1.sim …` или scripts/sim_e1_rows.py):
  prepare — рабочая папка: ссылки на файлы пула (ahmedberatozer/casmi26-v2-pool, тот же набор, что в яч. 17 E006) и кэш
            спектров train.parquet (casmi.e1.build — та же чистка, что у библиотеки Engine 1 в E006).
  run     — шард: план (детерминирован --seed и --shard) → работники (fork, у каждого свой банк FPNet) → Engine.run →
            rows_s<k>_p<NNN>.parquet (gid, label, pid, ckey + 94 FEATURES), groups_s<k>.parquet (строка на запрос),
            sim_s<k>.json (рецепт, счётчики, время на запрос, проверки). --dry-run — только план.

Вселенная структур: фолды --holdout-folds (по умолчанию 0 — отложенный фолд H; фолд из e1_split.parquet, без него —
casmi.fpnet.fold_of(ключ)), не split_holdout (наши сплиты enveda/npx/nph/pcl/npo), не val_* (на них выбирался чекпойнт H),
ключ не из --exclude-keys (псевдотест, любые списки; ключ метрики v14 истинной проверяется при планировании), у структуры
есть спектр-кандидат запроса (тестовый аддукт, масса прекурсора согласована с массой структуры в --ppm-consistent ppm,
≥ --min-peaks чищеных пиков), её ключ есть в пуле. Шард — blake2b("sim:" + ключ) % --n-shards: независим от фолдов
crc32(ключ) % 4, так что шарды фолда 0 непусты (crc32 с префиксом не годится — он линеен). Вес структуры — --w-np,
если у неё есть спектры NP-библиотек (engine.NP_LIBS и enveda-np-examples), иначе 1; выборка без возвращения
пропорционально весу.

Запрос (структура → один запрос; спектры — всей группы ключа: sid с одинаковым ключом — одна структура):
  enveda — спектры enveda-180 с тестовым аддуктом, каждый с вероятностью --query-frac (≥ 1): так устроен видимый тест
           (~65% M-спектров структуры ушли в тест, остальное — в train);
  np     — одна публичная библиотека структуры (из библиотек с timsTOF-спектрами, если такие есть; внутри — timsTOF, если
           есть), до --max-q-np её спектров. Если у структуры есть и то, и другое — enveda с вероятностью --p-enveda.
  Не больше --max-spec (16 = EngineCfg.max_query_spectra), порядок случайный. Пики — сырые из train.parquet (как тест
  в яч. 20 E006; --peaks cache — чищеные из кэша), ce — среднее collision_energy_ev (NaN, если пусто), ce_n — их число
  (1, если пусто), target — медиана нейтральных масс (meta.nm) спектров запроса.
Классы (--class-mix — доли классов 1, 2, 3):
  1 — exclude: сами запросы (enveda; --np-class1 lib — в np все спектры структуры в выбранной библиотеке, как режим (a)
      сплита nph); остальные спектры структуры остаются в библиотеке. Если не остаётся ни одного — класс 2 (cls_req
      хранит заказанный). Представители аналогов (Engine.rep), попавшие под маску, заменяются лучшим (по n_clean)
      оставшимся спектром той же группы (sid, полярность, библиотека) — как если бы запросов в библиотеке не было
      (Engine._reps по библиотеке без них); --no-rep-fix — без замены.
  2 — exclude всех спектров группы ключа + exclude_sid; структура остаётся в пуле;
  3 — как 2 + из пула убраны все строки с ключом истинной и с её ключом v14 (DropPool: Engine берёт окна только через
      pool.window, так что истинная и её дубли пропадают и из кандидатов, и из ключей, запрещённых генерации —
      EngineCfg.generate может вернуть её как сгенерированного кандидата). Пустое после удаления окно ±10 ppm даёт
      запасное ±30 ppm — как у пула без истинной на инференсе.
Метка: 1, если ключ метрики v14 кандидата (RemoveStereochemistry → TautomerEnumerator.Canonicalize → InChIKey[:14],
официальная метрика) равен v14 истинной (её SMILES из train_structs). Ключ пула — score_key от SMILES без стереохимии
(standardize_smiles), т.е. тот же v14; у кандидатов с ключом из {ключ истинной, её v14} v14 пересчитывается по SMILES,
доля строк пула с key ≠ v14 проверяется на выборке (sim_s<k>.json: pool_key_check). gid = shard·10⁶ + номер запроса.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1 import build, chem

TEST_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
# файлы пула, которые ячейка 17 E006 связывает в work/ (Library, Pool, train_fp_sel для аналогов)
POOL_FILES = ["pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy",
              "train_structs.parquet", "train_fp_sel.npy"]
ENVEDA = build.LIB_IX["enveda-180"]
NPX = build.LIB_IX["enveda-np-examples"]
TIMSTOF = build.INSTR.index("timsTOF")
NP_LIBS = (2, 3, 4, 5, 6, 7, 10)            # engine.NP_LIBS: riken gnps massbank mona spectraverse msdial masaryk
GID_STRIDE = 1_000_000
META_COLS = ["gid", "label", "pid", "ckey"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def key_v14(smiles) -> str | None:
    """Ключ метрики (официальная v14): стереохимия снимается до канонизации таутомера, затем InChIKey[:14]."""
    r = chem._rdkit()
    try:
        m = r["Chem"].MolFromSmiles(smiles)
        if m is None:
            return None
        r["Chem"].RemoveStereochemistry(m)
        ik = r["Chem"].MolToInchiKey(r["taut"].Canonicalize(m))
        return ik[:14] if ik else None
    except Exception:
        return None


def stable_hash(s: str) -> int:
    """64-битный blake2b строки. Не crc32: CRC линеен, и crc32(префикс + ключ) % 4 однозначно задаётся crc32(ключ) % 4 —
    все структуры фолда 0 (crc32(ключ) % 4 == 0) попали бы в один шард."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def shard_of(keys, n: int) -> np.ndarray:
    """Шард структуры: blake2b("sim:" + ключ) % n — независим от фолдов crc32(ключ) % 4."""
    return np.array([stable_hash(f"sim:{k}") % n for k in keys], np.int64)


def load_keys(paths) -> set:
    """Ключи из .parquet/.csv (колонка metric_key или key) или .txt (по ключу в строке)."""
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


@dataclass
class SimCfg:
    n_queries: int = 2500
    shard: int = 0
    n_shards: int = 1
    seed: int = 0
    class_mix: tuple = (0.3, 0.35, 0.35)
    w_np: float = 2.0
    p_enveda: float = 0.5
    query_frac: float = 0.65
    max_spec: int = 16
    max_q_np: int = 6
    min_peaks: int = 3
    ppm_consistent: float = 10.0
    np_class1: str = "lib"
    rep_fix: bool = True


class DropPool:
    """Пул без строк drop (класс 3). Engine.run и Engine.candidates берут окна только через pool.window; остальное
    (fps, frags, key, nbits, bits …) — у исходного пула."""

    def __init__(self, pool, drop):
        self._pool = pool
        self.drop = np.unique(np.asarray(drop, np.int64))

    def window(self, target: float, ppm: float) -> np.ndarray:
        w = self._pool.window(target, ppm)
        return w[~np.isin(w, self.drop)] if len(self.drop) else w

    def __getattr__(self, name):
        return getattr(self._pool, name)


class World:
    """Библиотека, пул и индексы для планирования: спектры по sid, группы ключа, строки пула по ключу."""

    def __init__(self, work: str, verbose: bool = True):
        from casmi.e1.speclib import Library
        from casmi.e1.pool import Pool

        self.work = str(work)
        self.L = L = Library(self.work, verbose=verbose)
        self.P = P = Pool(self.work, verbose=verbose)
        self.tfp = np.load(f"{self.work}/train_fp_sel.npy")
        st = pd.read_parquet(f"{self.work}/train_structs.parquet", columns=["sid", "key", "smiles"])
        assert (st["sid"].to_numpy() == np.arange(len(st))).all(), "train_structs.sid ≠ номер строки"
        self.n_st = len(st)
        self.st_key = st["key"].astype(str).to_numpy(object)
        self.st_smiles = st["smiles"].astype(str).to_numpy(object)
        self.meta_adduct = L.meta["adduct"].astype(str).to_numpy(object)
        self.meta_nm = L.meta["nm"].to_numpy(np.float64)
        self.meta_ce = L.meta["ce_mean"].to_numpy(np.float64)
        self.meta_ce_n = L.meta["ce_n"].to_numpy(np.int64)
        # спектры по sid (sid < 0 — спектр без структуры, в план не попадает)
        order = np.argsort(L.sid, kind="stable")
        ss = L.sid[order]
        self.spec_order = order
        self.sid_lo = np.searchsorted(ss, np.arange(self.n_st), "left")
        self.sid_hi = np.searchsorted(ss, np.arange(self.n_st), "right")
        # группы ключа train_structs (таутомерные дубли одной структуры) и строки пула с одним ключом
        sk = pd.Series(self.st_key)
        d = sk[sk.duplicated(keep=False)]
        self.dup_sids = {k: np.asarray(v, np.int64) for k, v in d.groupby(d.values).groups.items()}
        pk = pd.Series(P.key.astype(str))
        d = pk[pk.duplicated(keep=False)]
        self.dup_pids = {k: np.asarray(v, np.int64) for k, v in d.groupby(d.values).groups.items()}
        valid = L.sid >= 0
        npspec = valid & np.isin(L.lib, np.array(NP_LIBS + (NPX,)))
        self.struct_np = np.bincount(L.sid[npspec], minlength=self.n_st)[:self.n_st] > 0
        self.elig = None

    # -------------------------------------------------------------------------------------------- индексы
    def rows_of_sid(self, sid: int) -> np.ndarray:
        return self.spec_order[self.sid_lo[sid]:self.sid_hi[sid]]

    def group_sids(self, sid: int) -> np.ndarray:
        return self.dup_sids.get(self.st_key[sid], np.array([sid], np.int64))

    def group_rows(self, sid: int) -> np.ndarray:
        return np.sort(np.concatenate([self.rows_of_sid(int(s)) for s in self.group_sids(sid)]))

    def pids_of(self, key) -> np.ndarray:
        if key is None:
            return np.zeros(0, np.int64)
        if key in self.dup_pids:
            return self.dup_pids[key]
        p = self.P.key2pid.get(key)
        return np.array([p], np.int64) if p is not None else np.zeros(0, np.int64)

    def set_eligible(self, ppm: float, min_peaks: int) -> np.ndarray:
        """Спектры-кандидаты запроса: тестовый аддукт, |nm − масса структуры| ≤ ppm, ≥ min_peaks чищеных пиков."""
        L = self.L
        valid = L.sid >= 0
        smass = np.where(valid, L.smass, np.nan)
        with np.errstate(invalid="ignore"):
            ppm_ok = np.abs(self.meta_nm - smass) <= ppm * smass * 1e-6
        self.elig = valid & np.isin(self.meta_adduct, np.array(TEST_ADDUCTS, object)) & ppm_ok & (L.n_clean >= min_peaks)
        return self.elig


# ------------------------------------------------------------------------------------------------ вселенная и план
def universe(W: World, cfg: SimCfg, split: pd.DataFrame | None, holdout_folds, excl_keys: set) -> tuple[np.ndarray, dict]:
    """Отсортированные sid шарда, из которых строятся запросы, и счётчики отсева."""
    from casmi.fpnet import fold_of

    n = W.n_st
    if split is not None:
        sp = split.set_index("sid").reindex(np.arange(n))
        assert sp["key"].astype(str).to_numpy(object).tolist() == W.st_key.tolist(), \
            "e1_split.parquet: ключи не совпадают с train_structs (другой пул?)"
        fold = sp["fold"].fillna(-1).to_numpy(np.int64)
        split_hold = sp["split_holdout"].fillna(False).to_numpy(bool) if "split_holdout" in sp else np.zeros(n, bool)
        vcols = [c for c in sp.columns if c.startswith("val_")]
        val = sp[vcols].fillna(False).to_numpy(bool).any(1) if vcols else np.zeros(n, bool)
    else:
        fold = fold_of(W.st_key).astype(np.int64)
        split_hold = np.zeros(n, bool)
        val = np.zeros(n, bool)
    assert W.elig is not None, "сначала set_eligible"
    has_q = np.bincount(W.L.sid[W.elig], minlength=n)[:n] > 0
    in_pool = np.array([k in W.P.key2pid for k in W.st_key], bool)
    excl = np.array([k in excl_keys for k in W.st_key], bool)
    hold = np.isin(fold, np.asarray(list(holdout_folds), np.int64))
    shard = shard_of(W.st_key, cfg.n_shards) == cfg.shard
    ok = hold & ~split_hold & ~val & ~excl & has_q & in_pool
    stats = dict(n_structs=int(n), holdout_fold=int(hold.sum()), split_holdout=int((hold & split_hold).sum()),
                 val=int((hold & val).sum()), excl_keys=int((hold & excl).sum()), no_query_spectra=int((hold & ~has_q).sum()),
                 not_in_pool=int((hold & ~in_pool).sum()), eligible_all_shards=int(ok.sum()), shard=int((ok & shard).sum()))
    return np.flatnonzero(ok & shard).astype(np.int64), stats


def make_task(W: World, sid: int, cls_req: int, rng: np.random.Generator, cfg: SimCfg) -> dict | None:
    """Запрос по структуре: спектры, маска библиотеки (строки hide), exclude_sid, строки пула для класса 3."""
    L = W.L
    rows_all = W.group_rows(sid)
    el = rows_all[W.elig[rows_all]]
    if len(el) == 0:
        return None
    env = el[L.lib[el] == ENVEDA]
    other = el[L.lib[el] != ENVEDA]
    if len(env) and (len(other) == 0 or rng.random() < cfg.p_enveda):
        sel = rng.random(len(env)) < cfg.query_frac
        if not sel.any():
            sel[rng.integers(len(env))] = True
        q, mode, src_lib = env[sel], "enveda", ENVEDA
    else:
        tims = np.unique(L.lib[other[L.instr[other] == TIMSTOF]])
        libs = tims if len(tims) else np.unique(L.lib[other])
        src_lib = int(rng.choice(libs))
        cand = other[L.lib[other] == src_lib]
        t = cand[L.instr[cand] == TIMSTOF]
        cand = t if len(t) else cand
        q, mode = rng.permutation(cand)[:cfg.max_q_np], "np"
    q = rng.permutation(q)[:cfg.max_spec].astype(np.int64)
    cls = cls_req
    hide = rows_all
    if cls == 1:
        hide = q if (mode == "enveda" or cfg.np_class1 == "query") else rows_all[L.lib[rows_all] == src_lib]
        hide = np.sort(hide)
        if len(np.setdiff1d(rows_all, hide)) == 0:
            cls, hide = 2, rows_all
    key = W.st_key[sid]
    return dict(sid=int(sid), key=key, cls=int(cls), cls_req=int(cls_req), mode=mode, src_lib=int(src_lib),
                rows=q, hide=np.asarray(hide, np.int64), exclude_sid=int(sid) if cls >= 2 else -1,
                n_rest=int(len(rows_all) - len(hide)), is_np=bool(W.struct_np[sid]))


def plan(W: World, U: np.ndarray, cfg: SimCfg, excl_keys: set) -> tuple[list[dict], Counter]:
    """Выборка структур без возвращения пропорционально весу (u^(1/w)) и запросы; v14 истинной — здесь же."""
    rng = np.random.default_rng([cfg.seed, cfg.shard])
    mix = np.asarray(cfg.class_mix, np.float64)
    mix = mix / mix.sum()
    w = np.where(W.struct_np[U], cfg.w_np, 1.0)
    order = U[np.argsort(-(rng.random(len(U)) ** (1.0 / w)), kind="stable")]
    tasks, skipped = [], Counter()
    for sid in order:
        if len(tasks) >= cfg.n_queries:
            break
        tv14 = key_v14(W.st_smiles[sid])
        if tv14 is None:
            skipped["v14_none"] += 1
            continue
        if tv14 in excl_keys:
            skipped["excl_v14"] += 1
            continue
        cls_req = int(rng.choice([1, 2, 3], p=mix))
        t = make_task(W, int(sid), cls_req, rng, cfg)
        if t is None:
            skipped["no_query"] += 1
            continue
        t["tv14"] = tv14
        t["drop"] = (np.unique(np.concatenate([W.pids_of(t["key"]), W.pids_of(tv14)]))
                     if t["cls"] == 3 else np.zeros(0, np.int64))
        t["gid"] = cfg.shard * GID_STRIDE + len(tasks)
        tasks.append(t)
    return tasks, skipped


# ------------------------------------------------------------------------------------------------ один запрос
_G: dict = {}          # мир, движок, сырые пики — до fork; у работника ещё банк


def spectrum(W: World, r: int, raw: dict | None) -> dict:
    """Спектр запроса в формате яч. 20 E006."""
    if raw is not None:
        mz, it = raw[int(r)]
    else:
        a, b = W.L.off[r], W.L.off[r + 1]
        mz, it = W.L.mz[a:b].astype(np.float64), W.L.it[a:b].astype(np.float64)
    ce, n = W.meta_ce[r], int(W.meta_ce_n[r])
    return dict(mz=np.asarray(mz, np.float64), it=np.asarray(it, np.float64), mode=int(W.L.mode[r]),
                adduct=str(W.meta_adduct[r]), prec=float(W.L.prec[r]), ce=float(ce) if np.isfinite(ce) else np.nan,
                ce_n=n if n > 0 else 1)


def rep_positions(E) -> np.ndarray:
    pos = np.full(len(E.L.sid), -1, np.int64)
    pos[E.rep["idx"]] = np.arange(len(E.rep["idx"]))
    return pos


def patched_rep(W: World, E, hide: np.ndarray, rep_pos: np.ndarray, mask: np.ndarray):
    """Engine.rep, как если бы скрытых спектров не было: скрытый представитель группы (sid, полярность, библиотека)
    заменяется лучшим (n_clean, затем номер строки — как lexsort в Engine._reps) оставшимся спектром группы.
    Масса представителя — масса структуры, так что порядок по массе не меняется. None — замен нет."""
    L = W.L
    hit = hide[rep_pos[hide] >= 0]
    if len(hit) == 0:
        return None
    idx = E.rep["idx"].copy()
    for r in hit:
        s = int(L.sid[r])
        cand = W.rows_of_sid(s)
        cand = cand[(L.lib[cand] == L.lib[r]) & ((L.mode[cand] > 0) == (L.mode[r] > 0)) & ~mask[cand]]
        if len(cand):
            best = cand[np.lexsort((cand, -L.n_clean[cand]))[0]]
            idx[rep_pos[r]] = best
    if (idx == E.rep["idx"]).all():
        return None
    return dict(E.rep, idx=idx)


def labels_v14(keys, smiles, tkey: str, tv14: str) -> np.ndarray:
    y = np.zeros(len(keys), np.int8)
    for i, k in enumerate(keys):
        if k == tkey or k == tv14:
            y[i] = key_v14(smiles[i]) == tv14
    return y


def run_task(task: dict) -> dict:
    """Engine.run одного запроса → признаки, метки, ключи; ошибка — в поле err (запрос пропускается)."""
    W, E, raw = _G["W"], _G["E"], _G.get("raw")
    t0 = time.time()
    out = dict(gid=task["gid"], err="")
    pool0, rep0 = E.pool, E.rep
    try:
        spectra = [spectrum(W, int(r), raw) for r in task["rows"]]
        nms = W.meta_nm[task["rows"]]
        nms = nms[np.isfinite(nms)]
        assert len(nms), "нет нейтральной массы"
        target = float(np.median(nms))
        mask = np.zeros(len(W.L.sid), bool)
        mask[task["hide"]] = True
        if task["cls"] == 1 and _G.get("rep_fix", True):
            rp = patched_rep(W, E, task["hide"], _G["rep_pos"], mask)
            if rp is not None:
                E.rep = rp
        if task["cls"] == 3:
            E.pool = DropPool(pool0, task["drop"])
        C, X, info = E.run(spectra, target, exclude=mask, exclude_sid=task["exclude_sid"], drop_pid=-1)
        y = labels_v14(C.key, C.smiles, task["key"], task["tv14"])
        out.update(X=X.astype(np.float32), y=y, pid=np.asarray(C.pid, np.int64), ckey=[str(k) for k in C.key],
                   target=target, info=info)
    except Exception as e:  # noqa: BLE001 — запрос с ошибкой пропускается, счётчик — в sim_s<k>.json
        out["err"] = f"{type(e).__name__}: {e}"
    finally:
        E.pool, E.rep = pool0, rep0
    out["sec"] = time.time() - t0
    return out


def _init_worker(bank_paths, device, threads):
    import torch
    torch.set_num_threads(threads)
    try:
        import numba
        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    except Exception:  # noqa: BLE001 — без numba локально
        pass
    from casmi.e1 import fpnet
    _G["E"].bank = fpnet.ModelBank(list(bank_paths), device=device) if bank_paths else None


# ------------------------------------------------------------------------------------------------ сырые пики
def read_raw_peaks(train_parquet: str, rows: np.ndarray, meta_prec: np.ndarray | None = None) -> dict:
    """Сырые пики строк train.parquet по глобальному номеру строки (кэш спектров построен в том же порядке:
    группы строк подряд). meta_prec — precursor_mz кэша для сверки выравнивания."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(train_parquet)
    sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    rows = np.unique(np.asarray(rows, np.int64))
    out = {}
    for g in range(len(sizes)):
        sel = rows[(rows >= starts[g]) & (rows < starts[g + 1])]
        if not len(sel):
            continue
        t = pf.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
        t = t.take(pa.array(sel - starts[g]))
        mzs = t.column("ms2_mzs").to_pylist()
        its = t.column("ms2_normalized_intensities").to_pylist()
        prec = np.asarray(t.column("precursor_mz").to_pylist(), np.float64)
        if meta_prec is not None:
            assert np.allclose(prec, meta_prec[sel], equal_nan=True), "кэш спектров не выровнен с train.parquet"
        for r, m, i in zip(sel, mzs, its):
            out[int(r)] = (np.asarray(m or [], np.float64), np.asarray(i or [], np.float64))
    miss = [int(r) for r in rows if int(r) not in out]
    assert not miss, f"строк нет в train.parquet: {miss[:5]}"
    return out


# ------------------------------------------------------------------------------------------------ подкоманды
def prepare(args) -> dict:
    t0 = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    pool = Path(args.pool)
    for f in POOL_FILES:
        dst = work / f
        if not dst.exists():
            assert (pool / f).exists(), f"нет {pool / f}"
            os.symlink((pool / f).resolve(), dst)
    if args.force or not (work / "spec_meta.parquet").exists():
        build.build_spec_cache(args.train, str(work), max_row_groups=args.max_row_groups)
    meta = pd.read_parquet(work / "spec_meta.parquet", columns=["sid"])
    info = dict(n_spectra=int(len(meta)), sid_missing=int((meta["sid"] < 0).sum()), max_row_groups=args.max_row_groups,
                seconds=round(time.time() - t0, 1))
    (work / "sim_prepare.json").write_text(json.dumps(info, indent=1))
    log("prepare:", json.dumps(info))
    return info


def check_bank(paths, holdout_folds) -> list[dict]:
    """sha256 банка и (если рядом <stem>.json рецепта casmi.e1.train) проверка: фолды симуляции отложены банком."""
    out = []
    for p in paths:
        rec = {"path": str(p), "sha256": sha256(p)}
        j = Path(p).with_suffix(".json")
        if j.exists():
            r = json.loads(j.read_text()).get("recipe", {})
            rec["holdout_folds"] = r.get("holdout_folds")
            rec["exclude_keys"] = r.get("exclude_keys")
            if r.get("holdout_folds") is not None:
                miss = set(holdout_folds) - set(r["holdout_folds"])
                assert not miss, f"{p}: банк обучен на фолдах симуляции {sorted(miss)} (recipe {r['holdout_folds']})"
        out.append(rec)
    return out


def pool_key_check(W: World, n: int, seed: int = 0) -> dict:
    """Доля строк пула, у которых ключ ≠ v14 по SMILES (на выборке), и доля SMILES со стереохимией."""
    if n <= 0 or not len(W.P.key):
        return {}
    rng = np.random.default_rng(seed)
    pids = rng.choice(len(W.P.key), size=min(n, len(W.P.key)), replace=False)
    bad = sum(key_v14(W.P.smiles[p]) != W.P.key[p] for p in pids)
    stereo = sum(any(c in str(W.P.smiles[p]) for c in "@/\\") for p in pids)
    return dict(n=int(len(pids)), key_ne_v14=int(bad), smiles_with_stereo=int(stereo))


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "pyarrow", "torch", "rdkit", "numba", "lightgbm"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def write_part(rows: list[dict], path: Path) -> int:
    from casmi.e1.engine import FEATURES

    X = np.concatenate([r["X"] for r in rows]).astype(np.float32)
    df = pd.DataFrame(X, columns=list(FEATURES))
    df.insert(0, "gid", np.concatenate([np.full(len(r["y"]), r["gid"], np.int64) for r in rows]))
    df.insert(1, "label", np.concatenate([r["y"] for r in rows]).astype(np.int8))
    df.insert(2, "pid", np.concatenate([r["pid"] for r in rows]).astype(np.int64))
    df.insert(3, "ckey", [k for r in rows for k in r["ckey"]])
    df.to_parquet(path, index=False, compression="zstd")
    return len(df)


def group_record(task: dict, res: dict | None, W: World) -> dict:
    rec = dict(gid=task["gid"], shard=task["gid"] // GID_STRIDE, cls=task["cls"], cls_req=task["cls_req"], sid=task["sid"],
               key=task["key"], key_v14=task["tv14"], mode=task["mode"], src_lib=build.LIBS[task["src_lib"]],
               is_np=task["is_np"], n_spec=len(task["rows"]), n_hide=len(task["hide"]), n_rest=task["n_rest"],
               n_drop=len(task["drop"]), adducts="|".join(str(W.meta_adduct[r]) for r in task["rows"]),
               pool_src=int(W.P.src[W.P.key2pid[task["key"]]]) if task["key"] in W.P.key2pid else -1)
    if res is not None:
        y = res.get("y")
        info = res.get("info") or {}
        is_gen = res["pid"] < 0 if "pid" in res else np.zeros(0, bool)
        rec.update(done=not res["err"], err=res["err"], sec=round(res["sec"], 3), target=res.get("target", np.nan),
                   n_cand=int(len(y)) if y is not None else 0, n_gen=int(is_gen.sum()),
                   n_pos=int(y.sum()) if y is not None else 0,
                   truth_gen=bool((y[is_gen] > 0).any()) if y is not None and len(y) else False,
                   lib_max=float(info.get("lib_max", np.nan)), top_sim=float(info.get("top_sim", np.nan)),
                   fzmax=float(info.get("fzmax", np.nan)))
    else:
        rec.update(done=False, err="not run", sec=np.nan, target=np.nan, n_cand=0, n_gen=0, n_pos=0, truth_gen=False,
                   lib_max=np.nan, top_sim=np.nan, fzmax=np.nan)
    return rec


def run(args) -> dict:
    from casmi.e1.engine import FEATURES, Engine, EngineCfg

    T0 = time.time()
    cfg = SimCfg(n_queries=args.n_queries, shard=args.shard, n_shards=args.n_shards, seed=args.seed,
                 class_mix=tuple(float(x) for x in args.class_mix.split(",")), w_np=args.w_np, p_enveda=args.p_enveda,
                 query_frac=args.query_frac, max_spec=args.max_spec, max_q_np=args.max_q_np, min_peaks=args.min_peaks,
                 ppm_consistent=args.ppm_consistent, np_class1=args.np_class1, rep_fix=not args.no_rep_fix)
    assert len(cfg.class_mix) == 3 and 0 <= cfg.shard < cfg.n_shards
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"s{cfg.shard}"
    bank_info = check_bank(args.bank, args.holdout_folds) if (args.bank and not args.no_check_bank) else \
        [{"path": p} for p in args.bank or []]
    excl = load_keys(args.exclude_keys)
    W = World(args.work)
    W.set_eligible(cfg.ppm_consistent, cfg.min_peaks)
    split = pd.read_parquet(args.split) if args.split else None
    U, ustats = universe(W, cfg, split, args.holdout_folds, excl)
    tasks, skipped = plan(W, U, cfg, excl)
    log(f"вселенная {ustats}; план {len(tasks)} запросов, отсев {dict(skipped)}")
    summary = dict(cfg=asdict(cfg), holdout_folds=list(args.holdout_folds), n_exclude_keys=len(excl),
                   split=str(args.split) if args.split else None, bank=bank_info, universe=ustats, skipped=dict(skipped),
                   planned=len(tasks), planned_cls=dict(Counter(t["cls"] for t in tasks)),
                   planned_mode=dict(Counter(t["mode"] for t in tasks)),
                   query_adducts=dict(Counter(str(W.meta_adduct[r]) for t in tasks for r in t["rows"])),
                   n_spec_mean=float(np.mean([len(t["rows"]) for t in tasks])) if tasks else 0.0,
                   features=list(FEATURES), peaks=args.peaks, versions=versions())
    if args.dry_run:
        pd.DataFrame([group_record(t, None, W) for t in tasks]).to_parquet(out / f"plan_{tag}.parquet", index=False)
        (out / f"sim_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        return summary
    summary["pool_key_check"] = pool_key_check(W, args.check_pool_keys)
    raw = None
    if args.peaks == "raw":
        assert args.train, "--peaks raw: нужен --train"
        allrows = np.concatenate([t["rows"] for t in tasks]) if tasks else np.zeros(0, np.int64)
        raw = read_raw_peaks(args.train, allrows, W.L.prec)
        log(f"сырые пики: {len(raw)} спектров")
    E = Engine(W.L, W.P, W.tfp, EngineCfg(generate=True), None, verbose=True)
    _G.update(W=W, E=E, raw=raw, rep_fix=cfg.rep_fix, rep_pos=rep_positions(E))
    by_gid = {t["gid"]: t for t in tasks}
    results, buf, part, n_rows, stopped, stalled = {}, [], 0, 0, False, False
    budget = args.hours * 3600 if args.hours > 0 else float("inf")

    def flush():
        nonlocal buf, part, n_rows
        if buf:
            n_rows += write_part(buf, out / f"rows_{tag}_p{part:03d}.parquet")
            part += 1
            buf = []
        recs = [group_record(t, results.get(g), W) for g, t in by_gid.items()]
        pd.DataFrame(recs).to_parquet(out / f"groups_{tag}.parquet", index=False)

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

    if args.workers <= 1:
        _init_worker(args.bank or [], args.device, args.threads)
        for t in tasks:
            take(run_task(t))
            if time.time() - T0 > budget:
                stopped = True
                break
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.bank or [], args.device, args.threads)) as pool:
            it = pool.imap_unordered(run_task, tasks, chunksize=1)
            for _ in range(len(tasks)):
                try:      # упавший работник (OOM, segfault) теряет свой запрос: без тайм-аута imap ждал бы вечно
                    res = it.next(timeout=args.task_timeout if args.task_timeout > 0 else None)
                except mp.TimeoutError:
                    stalled = True
                    log(f"нет результата {args.task_timeout:.0f} с: работник упал или запрос завис — останов")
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
    g = pd.read_parquet(out / f"groups_{tag}.parquet")
    gd = g[g["done"]]
    summary.update(
        done=len(done), errors=dict(errs), err_examples=[r["err"] for r in results.values() if r["err"]][:5],
        stopped_by_budget=stopped, stalled=stalled, lost=len(tasks) - len(results), n_rows=n_rows, n_parts=part,
        workers=args.workers, threads=args.threads,
        sec_per_query=dict(mean=float(gd["sec"].mean()) if len(gd) else None,
                           p50=float(gd["sec"].median()) if len(gd) else None,
                           p90=float(gd["sec"].quantile(0.9)) if len(gd) else None),
        wall_seconds=round(time.time() - T0, 1),
        queries_per_hour=round(len(done) / max(time.time() - T0, 1e-9) * 3600, 1),
        by_cls={int(c): dict(n=int(len(x)), truth_in=float((x["n_pos"] > 0).mean()), truth_gen=float(x["truth_gen"].mean()),
                             n_cand=float(x["n_cand"].mean()), n_gen=float(x["n_gen"].mean()))
                for c, x in gd.groupby("cls")})
    (out / f"sim_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    log("итог:", json.dumps({k: summary[k] for k in ("planned", "done", "errors", "n_rows", "sec_per_query", "by_cls")},
                            ensure_ascii=False, default=str))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="ссылки на пул + кэш спектров train.parquet")
    p.add_argument("--train", required=True)
    p.add_argument("--pool", required=True, help="папка casmi26-v2-pool (pool_meta.parquet, pool_fp.npy, …)")
    p.add_argument("--work", required=True)
    p.add_argument("--max-row-groups", type=int, default=None)
    p.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="шард симуляции")
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--train", default=None, help="train.parquet (сырые пики запросов, --peaks raw)")
    r.add_argument("--bank", nargs="*", default=[], help="чекпойнты FPNet банка (H/holdout_H.pt); пусто — без fz_*")
    r.add_argument("--no-check-bank", action="store_true", help="не сверять фолды симуляции с рецептом банка")
    r.add_argument("--split", default=None, help="e1_split.parquet кернела casmi-e1fpnet-hs0 (fold, split_holdout, val_H)")
    r.add_argument("--holdout-folds", type=int, nargs="+", default=[0])
    r.add_argument("--exclude-keys", nargs="*", default=[], help="файлы ключей (.txt/.csv/.parquet), их структуры не берутся")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n-shards", type=int, default=1)
    r.add_argument("--n-queries", type=int, default=2500)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--class-mix", default="0.3,0.35,0.35", help="доли классов 1,2,3")
    r.add_argument("--w-np", type=float, default=2.0, help="вес структур со спектрами NP-библиотек")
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
    r.add_argument("--threads", type=int, default=1, help="потоков torch/numba на работника")
    r.add_argument("--device", default="cpu")
    r.add_argument("--hours", type=float, default=0.0, help="бюджет: новые запросы не выдаются после (0 — без предела)")
    r.add_argument("--flush-every", type=int, default=200)
    r.add_argument("--task-timeout", type=float, default=1800.0,
                   help="с без единого результата от работников → останов (упавший работник теряет запрос); 0 — ждать")
    r.add_argument("--log-every", type=int, default=50)
    r.add_argument("--check-pool-keys", type=int, default=300)
    r.add_argument("--dry-run", action="store_true", help="только вселенная и план (plan_s<k>.parquet)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        prepare(args)
    else:
        run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
