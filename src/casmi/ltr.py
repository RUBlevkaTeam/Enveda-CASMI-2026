"""Learning-to-rank: обучающие запросы, out-of-fold признаки, LightGBM lambdarank, разбор важностей.

Популяции обучающих запросов (структуры отложенных сплитов исключены):
  E — синтетика как в видимом тесте: структуры enveda-180, запросы — часть их M-спектров;
  N — натуральные продукты: структуры train, которые есть в COCONUT; запросы — спектры одной
      публичной библиотеки (до 6); в режиме a из библиотеки убираются ВСЕ спектры структуры в этой
      библиотеке — иначе остаются почти точные реплики (cos ~0.99), и ранкер учится, что у известной
      молекулы совпадение всегда идеальное (а у теста совпадения — с другими приборами, cos ~0.8).
Режимы: a — из библиотеки убраны только запросы (обе популяции); c — структура убрана из train
целиком и находится только через внешний пул (только N, у E покрытия нет). Режим b для обучения не
используется: в нём правильный кандидат — единственный без спектров в окне, и ранкер выучил бы утечку.
Признаки фолда k считаются по библиотеке без запросов/структур фолда k (out-of-fold).
"""
from __future__ import annotations

import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import features, io, metric, validation
from casmi.config import BaselineParams
from casmi.library import RowCache

N_FOLDS = 4


def _fold(keys) -> np.ndarray:
    return np.array([zlib.crc32(str(k).encode()) % N_FOLDS for k in keys])


def select_np_queries(rows: pd.DataFrame, keys: np.ndarray, allowed: set, n: int, seed: int,
                      max_q: int = 6) -> dict[str, np.ndarray]:
    """N: для структуры выбираем одну публичную библиотеку и до max_q её спектров с тестовыми аддуктами."""
    rng = np.random.default_rng(seed)
    lib = rows[io.C_LIB].to_numpy()
    is_q = (~pd.Series(lib).astype(str).str.startswith("enveda").to_numpy()) & rows[io.C_ADDUCT].isin(validation.TEST_ADDUCTS).to_numpy()
    k_all = pd.Series(keys)
    n_rows = k_all.value_counts()
    cand = pd.unique(keys[is_q])
    cand = np.array([k for k in cand if k in allowed and n_rows[k] >= 2])
    chosen = rng.choice(cand, size=min(n, len(cand)), replace=False)
    qi = np.flatnonzero(is_q)
    by_key = pd.Series(qi).groupby(keys[qi]).agg(list)
    rows_per_key_lib = pd.Series(1, index=pd.MultiIndex.from_arrays([keys, lib])).groupby(level=[0, 1]).size()
    picked = {}
    for k in chosen:
        rids = np.array(by_key[k])
        libs = lib[rids]
        chosen_lib = rng.choice(np.unique(libs))
        r = rids[libs == chosen_lib]
        r = rng.permutation(r)[:max_q]
        picked[k] = (r, chosen_lib)
    # режим (a) у N: из библиотеки убираются все спектры структуры в выбранной библиотеке (совпадение
    # возможно только с другими приборами/библиотеками, как у теста) — нужны спектры вне неё
    return {k: r for k, (r, lb) in picked.items() if n_rows[k] - rows_per_key_lib[(k, lb)] >= 1}


def training_queries(cache: RowCache, keys: np.ndarray, train_path: Path, exclude: set, coconut_keys: set,
                     n_env: int, n_np: int, seed: int = 1) -> dict[str, validation.Split]:
    rows = cache.rows
    ok = ~pd.Series(keys).isin(exclude).to_numpy()
    out = {}
    if n_env:
        sub_keys = np.where(ok, keys, "__excluded__")
        picked = validation.select_enveda_queries(rows, sub_keys, n_env, 0.65, seed)
        picked = {k: v for k, v in picked.items() if k != "__excluded__"}
        out["E"] = validation._finish_split("trE", rows, keys, picked, train_path)
    if n_np:
        allowed = coconut_keys - exclude
        picked = select_np_queries(rows, keys, allowed, n_np, seed + 1)
        out["N"] = validation._finish_split("trN", rows, keys, picked, train_path)
    return out


def build_training_features(cache: RowCache, keys: np.ndarray, pops: dict[str, validation.Split],
                            external: pd.DataFrame, struct_meta: pd.DataFrame, params: BaselineParams,
                            n_jobs: int = 10, verbose: bool = True, analog=None) -> pd.DataFrame:
    meta = features.RowMeta.from_cache(cache)
    row_ids = cache.rows.index.to_numpy()
    lib_col = cache.rows[io.C_LIB].astype(object).to_numpy()
    parts = []
    for k in range(N_FOLDS):
        for mode in ("a", "c"):
            t0 = time.time()
            qs = []
            for pop, sp in pops.items():
                if mode == "c" and pop != "N":
                    continue
                q = sp.queries[_fold(sp.queries["metric_key"]) == k]
                qs.append(q.assign(_pop=pop))
            if not qs:
                continue
            q = pd.concat(qs)
            if mode == "a":
                blocked = np.isin(row_ids, q.index.to_numpy())
                qn = q[q["_pop"] == "N"]
                if len(qn):  # N: все спектры структуры из библиотеки запроса
                    pairs = pd.MultiIndex.from_arrays([qn["metric_key"].to_numpy(), qn[io.C_LIB].to_numpy()]).unique()
                    blocked |= pd.MultiIndex.from_arrays([keys, lib_col]).isin(pairs)
                lib_mask = ~blocked
            else:
                lib_mask = ~pd.Series(keys).isin(set(q["metric_key"])).to_numpy()
            pool = features.build_pool(cache, lib_mask, external, struct_meta)
            actx = analog.for_pool(pool.keys, lib_mask) if analog is not None else None
            f = features.featurize(q, pool, cache, meta, params, n_jobs, actx)
            pop_of = q.groupby(io.C_MOL)["_pop"].first()
            f["_pop"] = f["molecule_id"].map(pop_of).to_numpy()
            f["_mode"], f["_fold"] = mode, k
            f["_qid"] = f["molecule_id"] + f"|{mode}"
            parts.append(f)
            if verbose:
                print(f"  fold {k} mode {mode}: {f['_qid'].nunique()} запросов, {len(f)} строк, "
                      f"с позитивом {f.groupby('_qid').label.max().mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(parts, ignore_index=True)


def build_eval_features(cache: RowCache, keys: np.ndarray, split: validation.Split, mode: str,
                        external: pd.DataFrame, struct_meta: pd.DataFrame, params: BaselineParams,
                        n_jobs: int = 10, analog=None) -> pd.DataFrame:
    meta = features.RowMeta.from_cache(cache)
    lib_mask, extra = validation.mode_masks(cache, keys, split, mode, external)
    pool = features.build_pool(cache, lib_mask, extra, struct_meta)
    actx = analog.for_pool(pool.keys, lib_mask) if analog is not None else None
    f = features.featurize(split.queries, pool, cache, meta, params, n_jobs, actx)
    if mode == "c0" and len(f) and f["label"].any():
        raise AssertionError("УТЕЧКА: в режиме c0 правильный кандидат попал в пул")
    return f


def _groups(df: pd.DataFrame, qcol: str) -> np.ndarray:
    return df.groupby(qcol, sort=False).size().to_numpy()


def train_ranker(train: pd.DataFrame, feats: list[str], valid_fold: int = 0, num_rounds: int = 2000,
                 params: dict | None = None, verbose: bool = True) -> lgb.Booster:
    """LightGBM lambdarank; ранняя остановка по фолду valid_fold; запросы без позитива выбрасываются."""
    has_pos = train.groupby("_qid")["label"].transform("max") > 0
    d = train[has_pos].sort_values("_qid", kind="stable")
    tr, va = d[d["_fold"] != valid_fold], d[d["_fold"] == valid_fold]
    p = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05,
         "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
         "bagging_freq": 1, "lambdarank_truncation_level": 30, "verbose": -1, "num_threads": 10, "seed": 0}
    p.update(params or {})
    dtr = lgb.Dataset(tr[feats], tr["label"], group=_groups(tr, "_qid"))
    dva = lgb.Dataset(va[feats], va["label"], group=_groups(va, "_qid"), reference=dtr)
    cb = [lgb.early_stopping(100, verbose=False)]
    if verbose:
        cb.append(lgb.log_evaluation(200))
    return lgb.train(p, dtr, num_rounds, valid_sets=[dva], callbacks=cb)


def rank_top(df: pd.DataFrame, score: np.ndarray, k: int = 25) -> dict[str, list[str]]:
    d = df[["molecule_id", "cand_smiles"]].assign(_s=score)
    d = d.sort_values(["molecule_id", "_s"], ascending=[True, False], kind="stable")
    top = d.groupby("molecule_id", sort=False).head(k)
    return {m: g["cand_smiles"].tolist() for m, g in top.groupby("molecule_id", sort=False)}


def evaluate_scores(df: pd.DataFrame, score: np.ndarray, answers: dict[str, str]) -> dict[str, float]:
    """rr по молекулам (молекулы без кандидатов — 0) через метрику с ключами из признаков."""
    preds = rank_top(df, score) if len(df) else {}
    key_cache = dict(zip(df["cand_smiles"], df["cand_key"])) if len(df) else {}
    return metric.reciprocal_ranks(preds, answers, key_cache=key_cache)


def single_feature_mrr(df: pd.DataFrame, feats: list[str], answers: dict[str, str]) -> pd.Series:
    """MRR при ранжировании только по одному признаку (лучшее из двух направлений, NaN — в конец)."""
    out = {}
    for f in feats:
        v = df[f].to_numpy(float)
        best = 0.0
        for sign in (1, -1):
            s = np.where(np.isnan(v), -np.inf, sign * v)
            best = max(best, metric.mean_rr(evaluate_scores(df, s, answers)))
        out[f] = best
    return pd.Series(out).sort_values(ascending=False)
