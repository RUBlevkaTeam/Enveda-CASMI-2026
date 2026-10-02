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


select_np_queries = validation.select_np_queries  # перенесена в validation (нужна и сплиту nph)


def training_queries(cache: RowCache, keys: np.ndarray, train_path: Path, exclude: set, coconut_keys: set,
                     n_env: int, n_np: int, seed: int = 1, n_pub: int = 0,
                     pubchem_keys: set | None = None, n_obs: int = 0,
                     obscure_keys: set | None = None) -> dict[str, validation.Split]:
    rows = cache.rows
    ok = ~pd.Series(keys).isin(exclude).to_numpy()
    out = {}
    if n_env:
        sub_keys = np.where(ok, keys, "__excluded__")
        picked = validation.select_enveda_queries(rows, sub_keys, n_env, 0.65, seed)
        picked = {k: v for k, v in picked.items() if k != "__excluded__"}
        out["E"] = validation._finish_split("trE", rows, keys, picked, train_path)
    def np_pop(name, allowed, n, sd):
        picked, a_ok = select_np_queries(rows, keys, allowed, n, sd, require_a=False)
        sp = validation._finish_split(name, rows, keys, picked, train_path)
        sp.queries["_a_ok"] = sp.queries["metric_key"].isin(a_ok).to_numpy()  # режим (a) — только им
        return sp

    if n_np:
        out["N"] = np_pop("trN", coconut_keys - exclude, n_np, seed + 1)
    if n_pub:  # P: структуры публичных библиотек вне COCONUT, но в литературном слое PubChem
        out["P"] = np_pop("trP", (pubchem_keys or set()) - coconut_keys - exclude, n_pub, seed + 2)
    if n_obs:  # O: «незнаменитые» NP — train∩COCONUT без публикаций (PMID = 0), как ~24% скрытого теста
        taken = out["N"].holdout_keys if "N" in out else set()
        out["O"] = np_pop("trO", (obscure_keys or set()) & coconut_keys - exclude - taken, n_obs, seed + 3)
    return out


def build_training_features(cache: RowCache, keys: np.ndarray, pops: dict[str, validation.Split],
                            external: pd.DataFrame, struct_meta: pd.DataFrame, params: BaselineParams,
                            n_jobs: int = 10, verbose: bool = True, analog=None,
                            true_ik14: dict | None = None) -> pd.DataFrame:
    meta = features.RowMeta.from_cache(cache)
    row_ids = cache.rows.index.to_numpy()
    lib_col = cache.rows[io.C_LIB].astype(object).to_numpy()
    parts = []
    for k in range(N_FOLDS):
        for mode in ("a", "c"):
            t0 = time.time()
            qs = []
            for pop, sp in pops.items():
                if mode == "c" and pop not in ("N", "P", "O"):
                    continue
                q = sp.queries[_fold(sp.queries["metric_key"]) == k]
                qs.append(q.assign(_pop=pop))
            if not qs:
                continue
            q = pd.concat(qs)
            if mode == "a" and "_a_ok" in q.columns:  # N/P/O: в (a) только структуры со спектрами вне библиотеки запроса
                q = q[q["_a_ok"].fillna(True).astype(bool).to_numpy()]
            if mode == "a":
                blocked = np.isin(row_ids, q.index.to_numpy())
                qn = q[q["_pop"].isin(["N", "P", "O"])]
                if len(qn):  # N: все спектры структуры из библиотеки запроса
                    pairs = pd.MultiIndex.from_arrays([qn["metric_key"].to_numpy(), qn[io.C_LIB].to_numpy()]).unique()
                    blocked |= pd.MultiIndex.from_arrays([keys, lib_col]).isin(pairs)
                lib_mask = ~blocked
            else:
                lib_mask = ~pd.Series(keys).isin(set(q["metric_key"])).to_numpy()
            pool = features.build_pool(cache, lib_mask, external, struct_meta)
            actx = analog.for_pool(pool.keys, lib_mask) if analog is not None else None
            f = features.featurize(q, pool, cache, meta, params, n_jobs, actx, true_ik14)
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
                        n_jobs: int = 10, analog=None, true_ik14: dict | None = None) -> pd.DataFrame:
    meta = features.RowMeta.from_cache(cache)
    lib_mask, extra = validation.mode_masks(cache, keys, split, mode, external)
    pool = features.build_pool(cache, lib_mask, extra, struct_meta)
    actx = analog.for_pool(pool.keys, lib_mask) if analog is not None else None
    f = features.featurize(split.queries, pool, cache, meta, params, n_jobs, actx, true_ik14)
    if mode == "c0" and len(f) and f["label"].any():
        raise AssertionError("УТЕЧКА: в режиме c0 правильный кандидат попал в пул")
    return f


def _groups(df: pd.DataFrame, qcol: str) -> np.ndarray:
    return df.groupby(qcol, sort=False).size().to_numpy()


BASE_PARAMS = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05,
               "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
               "bagging_freq": 1, "lambdarank_truncation_level": 30, "verbose": -1, "num_threads": 10, "seed": 0}
# REC (аудит 2026-09-29, ~30 вариантов на калиброванной цели): регуляризованное дерево
REC_PARAMS = {**BASE_PARAMS, "num_leaves": 31, "min_data_in_leaf": 200, "lambda_l2": 10.0, "feature_fraction": 0.6}
# маркеры популяции: меняют смысл между обучением и скрытым тестом
REC_DROP = ["has_enveda", "has_public", "n_libs"]
# доли классов в публичной части LB (точечная калибровка, EXPERIMENTS.md §6)
TARGET_MIX = {"E": 0.0017, "known": 0.154, "famous": 0.037, "obscure": 0.243}


def query_classes(d: pd.DataFrame) -> pd.Series:
    """Класс запроса по строкам: E (синтетика), known (режим a), famous / obscure (режим c, есть ли у ответа PMID)."""
    pos_pm = d[d["label"] == 1].groupby("_qid")["pmid_log"].max()
    pm = d["_qid"].map(pos_pm).fillna(0).to_numpy()
    cls = np.where(d["_pop"].to_numpy() == "E", "E",
                   np.where(d["_mode"].to_numpy() == "a", "known", np.where(pm > 0, "famous", "obscure")))
    return pd.Series(cls, index=d.index)


def mixture_weights(d: pd.DataFrame, target: dict = TARGET_MIX) -> np.ndarray:
    """Вес строки = доля класса в цели / доля класса среди обучающих запросов (среднее по запросам = 1)."""
    cls = query_classes(d)
    nq = d.assign(_c=cls.to_numpy()).groupby("_c")["_qid"].nunique()
    tot = sum(target[k] for k in nq.index)
    wq = {k: (target[k] / tot) / (nq[k] / nq.sum()) for k in nq.index}
    w = cls.map(wq).to_numpy(float)
    qw = pd.Series(w).groupby(d["_qid"].to_numpy()).first()
    return w / qw.mean()


def _recompute_pmid_relative(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("_qid", sort=False)["pmid_log"]
    best = g.transform("max")
    d["q_best_pmid_log"] = best
    d["pmid_log_gap"] = d["pmid_log"] - best
    d["pmid_log_rank"] = g.rank(ascending=False, method="min")
    if "pmid_log_z" in d.columns:
        d["pmid_log_z"] = (d["pmid_log"] - g.transform("mean")) / (g.transform("std") + 1e-6)
    if "pmid_log_fgap" in d.columns:  # внутри формулы: те же группы, что в query_features (_form)
        form = d["_form"] if "_form" in d.columns else d[["n_C", "n_H", "n_N", "n_O", "n_S", "n_P", "n_hal"]].astype(str).agg("-".join, axis=1)
        gf = d["pmid_log"].groupby([d["_qid"], form])
        d["pmid_log_fgap"] = d["pmid_log"] - gf.transform("max")
        d["pmid_log_frank"] = gf.rank(ascending=False, method="min")
    return d


def obscure_copies(d: pd.DataFrame, frac: float, seed: int = 0) -> pd.DataFrame:
    """Контрфактические копии «знаменитых» запросов режима c: у правильного ответа популярность обнулена
    (pmid_log = 0, is_lit = 0), относительные признаки популярности пересчитаны. Учит ранкер, что ответ бывает
    и незнаменитым (иначе «цитируемый = ответ»). frac — доля знаменитых запросов, получающих копию."""
    sel = d["_mode"].eq("c") & d["_pop"].eq("N")
    pos = d[sel & (d["label"] == 1)]
    g = pos.groupby("_qid")
    ok = (g["pmid_log"].max() > 0) & (g["in_coconut"].min() == 1) & (g["pubchem_only"].max() == 0)
    # P и позитивы-копии из PubChem дали бы невозможную в реальных пулах комбинацию
    # pubchem_only=1 & is_lit=0 & pmid=0 — правильный ответ опознавался бы по ней на 100% (ревью 2026-09-29)
    qids = ok.index[ok.to_numpy()].to_numpy()
    if frac < 1:
        qids = np.random.default_rng(seed).choice(qids, int(len(qids) * frac), replace=False)
    c = d[d["_qid"].isin(set(qids))].copy()
    c["_qid"] = c["_qid"] + "|obs"
    pos = c["label"] == 1
    c.loc[pos, "pmid_log"] = 0.0
    if "is_lit" in c.columns:
        c.loc[pos, "is_lit"] = 0
    return _recompute_pmid_relative(c)


def train_ranker(train: pd.DataFrame, feats: list[str], valid_fold: int = 0, num_rounds: int = 3000,
                 params: dict | None = None, weight: np.ndarray | None = None, verbose: bool = True) -> lgb.Booster:
    """LightGBM lambdarank; обучение на фолдах ≠ valid_fold, ранняя остановка по valid_fold (с теми же весами);
    запросы без позитива выбрасываются."""
    has_pos = (train.groupby("_qid")["label"].transform("max") > 0).to_numpy()
    d = train[has_pos].assign(_w=(weight[has_pos] if weight is not None else 1.0)).sort_values("_qid", kind="stable")
    tr, va = d[d["_fold"] != valid_fold], d[d["_fold"] == valid_fold]
    p = {**BASE_PARAMS, **(params or {})}
    dtr = lgb.Dataset(tr[feats], tr["label"], group=_groups(tr, "_qid"), weight=tr["_w"].to_numpy())
    dva = lgb.Dataset(va[feats], va["label"], group=_groups(va, "_qid"), weight=va["_w"].to_numpy(), reference=dtr)
    cb = [lgb.early_stopping(100, verbose=False)]
    if verbose:
        cb.append(lgb.log_evaluation(200))
    return lgb.train(p, dtr, num_rounds, valid_sets=[dva], callbacks=cb)


CB_PARAMS = {"loss_function": "YetiRank", "eval_metric": "MAP:top=25", "iterations": 2000, "learning_rate": 0.15,
             "depth": 6, "l2_leaf_reg": 10.0, "rsm": 0.6, "od_type": "Iter", "od_wait": 100, "thread_count": 10,
             "verbose": False}


class CatRanker:
    """CatBoost-ранкер с интерфейсом бустера LightGBM для predict_ensemble (best_iteration, predict)."""

    def __init__(self, model):
        self.model = model
        self.best_iteration = int(model.get_best_iteration() or model.tree_count_)

    def predict(self, X, num_iteration=None):
        return self.model.predict(X)

    def save_model(self, path: str) -> None:
        self.model.save_model(path)

    @classmethod
    def load(cls, path: str) -> "CatRanker":
        from catboost import CatBoostRanker
        m = CatBoostRanker()
        m.load_model(path)
        return cls(m)


def train_ranker_cb(train: pd.DataFrame, feats: list[str], valid_fold: int = 0, params: dict | None = None,
                    weight: np.ndarray | None = None) -> CatRanker:
    """CatBoost YetiRank: те же фолды, веса запросов (group_weight) и ранняя остановка, что у train_ranker."""
    from catboost import CatBoostRanker, Pool
    has_pos = (train.groupby("_qid")["label"].transform("max") > 0).to_numpy()
    d = train[has_pos].assign(_w=(weight[has_pos] if weight is not None else 1.0)).sort_values("_qid", kind="stable")
    tr, va = d[d["_fold"] != valid_fold], d[d["_fold"] == valid_fold]
    pool = lambda x: Pool(x[feats], x["label"], group_id=x["_qid"].to_numpy(),  # noqa: E731
                          group_weight=x["_w"].to_numpy())
    m = CatBoostRanker(**{**CB_PARAMS, **(params or {})})
    m.fit(pool(tr), eval_set=pool(va), use_best_model=True)
    return CatRanker(m)


def train_ensemble(train: pd.DataFrame, feats: list[str], params: dict | None = None,
                   weight: np.ndarray | None = None, seeds: tuple[int, ...] = (0,),
                   verbose: bool = True, algo: str = "lgb") -> list:
    """N_FOLDS моделей (каждая остановлена на своём фолде) × seeds; предсказание — среднее сырых скоров.
    algo: 'lgb' — LightGBM lambdarank (params), 'cb' — CatBoost YetiRank (CB_PARAMS)."""
    models = []
    for sd in seeds:
        for k in range(N_FOLDS):
            if algo == "cb":
                m = train_ranker_cb(train, feats, valid_fold=k, params={"random_seed": sd}, weight=weight)
            else:
                p = {**(params or {}), "seed": sd, "bagging_seed": sd, "feature_fraction_seed": sd}
                m = train_ranker(train, feats, valid_fold=k, params=p, weight=weight, verbose=False)
            models.append(m)
            if verbose:
                print(f"  seed {sd} fold {k}: {m.best_iteration} итераций", flush=True)
    return models


def predict_ensemble(models: list, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.mean([m.predict(df[feats], num_iteration=m.best_iteration or None) for m in models], axis=0)


def query_z(score: np.ndarray, qid: np.ndarray) -> np.ndarray:
    """z-нормировка скора внутри запроса: скоры разных ранкеров становятся сопоставимыми (метрика — только порядок)."""
    s = pd.Series(np.asarray(score, float))
    g = s.groupby(np.asarray(qid))
    return ((s - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)).to_numpy()


def rank_top(df: pd.DataFrame, score: np.ndarray, k: int = 25) -> dict[str, list[str]]:
    d = df[["molecule_id", "cand_smiles"]].assign(_s=score)
    d = d.sort_values(["molecule_id", "_s"], ascending=[True, False], kind="stable")
    top = d.groupby("molecule_id", sort=False).head(k)
    return {m: g["cand_smiles"].tolist() for m, g in top.groupby("molecule_id", sort=False)}


def evaluate_scores(df: pd.DataFrame, score: np.ndarray, answers: dict[str, str]) -> dict[str, float]:
    """rr по молекулам (молекулы без кандидатов — 0) по меткам признаков: label = совпадение ключа метрики
    или стандартного InChIKey14 (у кандидатов PubChem ключа метрики нет; расхождение с метрикой ~1.6%)."""
    out = {m: 0.0 for m in answers}
    if not len(df):
        return out
    d = df[["molecule_id", "label"]].assign(_s=score)
    d = d.sort_values(["molecule_id", "_s"], ascending=[True, False], kind="stable")
    d["_r"] = d.groupby("molecule_id", sort=False).cumcount() + 1
    hit = d[(d["label"] == 1) & (d["_r"] <= 25)].groupby("molecule_id")["_r"].min()
    for m, r in hit.items():
        if m in out:
            out[m] = 1.0 / r
    return out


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
