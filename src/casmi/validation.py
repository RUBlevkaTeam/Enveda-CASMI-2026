"""Локальная валидация: отложенные структуры и три режима.

Структуры откладываются группами по ключу метрики (таутомер → InChIKey14), а не по колонке
inchikey14: иначе таутомеры/записи той же структуры под другим ключом утекают в пул.

Сплит "enveda" повторяет устройство теста: тест — это часть спектров структуры из
ingest_lib=enveda-180 (timsTOF) только с M-аддуктами из тестового набора; остальные спектры
структуры (другие энергии, [2M+...]) остаются в train. Сплит "npx" — enveda-np-examples
(250 структур, timsTOF, но все есть и в публичных библиотеках) — вторичный.

Режимы (один и тот же набор запросов, меняется только маска библиотеки и пула):
  a — из библиотеки убраны только сами запросы, остальные спектры структуры на месте;
  b — убраны все спектры отложенных структур, сами структуры остаются в пуле кандидатов;
  c — структуры убраны из пула целиком: MRR обязан быть 0 (проверка на утечку).
Режим bb (только оценка, docs/isomer-combiner-plan.md §2.3; в MODES не входит) — чистая замена b: в b внедрённый
ответ — единственный кандидат окна без спектров и вне COCONUT/литслоя (pubchem_only = 1, is_lit = 0, features.py),
то есть опознаётся по провенансу; в bb из библиотеки (и индекса аналогов — он строится по той же маске) убираются
спектры ответа и всех структур train с его канонической формулой, и все они внедряются в пул, как в b: у ответа и
его изомеров одно происхождение.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import io, library, metric, pipeline
from casmi.adducts import canonical_formula, formula_mass
from casmi.config import BaselineParams

TEST_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
QUERY_COLS = [io.C_ADDUCT, io.C_PMZ, io.C_MZ, io.C_INT, io.C_CE, io.C_LIB, io.C_ION, io.C_INSTR]
MODES = ("a", "b", "c", "c0")  # c0 считается только при внешнем пуле (без него c0 == c)


row_metric_keys = library.row_metric_keys  # перенесена в library: нужна и на инференсе

PRECURSOR_TOL_PPM = 10.0


def precursor_consistent(rows: pd.DataFrame, tol_ppm: float = PRECURSOR_TOL_PPM) -> np.ndarray:
    """Строки, чья нейтральная масса (разбор аддукта) сходится с массой формулы структуры в пределах tol_ppm.
    Битые записи библиотек (целые m/z, перепутанный аддукт, 2M вместо M) иначе дают запросы, ответ которых
    физически не попадает в окно по массе (16% nph/npo до фильтра)."""
    from casmi.adducts import neutral_masses
    nm = neutral_masses(rows[io.C_PMZ].to_numpy(), rows[io.C_ADDUCT].to_numpy(), None)
    fm = rows[io.C_FORMULA].map({f: formula_mass(f) for f in pd.unique(rows[io.C_FORMULA])}).to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        return np.abs(nm - fm) / fm * 1e6 <= tol_ppm


@dataclass
class Split:
    name: str
    queries: pd.DataFrame      # индекс row_id; molecule_id, metric_key + колонки как в test.parquet
    answers: dict[str, str]    # molecule_id → SMILES ответа
    # режим (a): убирать из библиотеки все спектры структуры из библиотеки запроса (ingest_lib), а не
    # только сами запросы — совпадение возможно лишь с другими приборами (как у скрытого теста)
    block_lib: bool = False

    @property
    def holdout_keys(self) -> set[str]:
        return set(self.queries["metric_key"])

    def subset(self, limit: int | None) -> Split:
        """Первые limit молекул (порядок молекул в сплите случайный, так что это случайная подвыборка)."""
        if limit is None:
            return self
        mols = sorted(self.answers)[:limit]
        return Split(self.name, self.queries[self.queries[io.C_MOL].isin(mols)],
                     {m: self.answers[m] for m in mols}, self.block_lib)

    def drop_inconsistent_precursors(self, rows: pd.DataFrame) -> tuple[Split, int, int]:
        """Убрать запросы с несогласованной массой прекурсора; молекулы без запросов — из сплита.
        → (новый сплит, убрано спектров, убрано молекул). Остальные molecule_id не меняются."""
        ok = precursor_consistent(rows.loc[self.queries.index])
        q = self.queries[ok]
        mols = set(q[io.C_MOL])
        answers = {m: a for m, a in self.answers.items() if m in mols}
        return Split(self.name, q, answers, self.block_lib), int((~ok).sum()), len(self.answers) - len(answers)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.queries.to_parquet(d / f"{self.name}.parquet")
        (d / f"{self.name}.answers.json").write_text(json.dumps(self.answers, indent=0))
        (d / f"{self.name}.meta.json").write_text(json.dumps({"block_lib": self.block_lib}))

    @classmethod
    def load(cls, d: Path, name: str) -> Split:
        meta_path = d / f"{name}.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(name, pd.read_parquet(d / f"{name}.parquet"),
                   json.loads((d / f"{name}.answers.json").read_text()), meta.get("block_lib", False))


def _finish_split(name: str, rows: pd.DataFrame, keys: np.ndarray, picked: dict[str, np.ndarray],
                  train_path: Path) -> Split:
    """picked: ключ метрики → row_id запросов; молекулы нумеруются в порядке picked."""
    parts = []
    answers = {}
    for i, (k, rids) in enumerate(picked.items()):
        mol = f"{name}_{i:05d}"
        parts.append(pd.DataFrame({"row_id": rids, io.C_MOL: mol, "metric_key": k}))
        answers[mol] = rows.at[int(rids[0]), io.C_SMILES]
    q = pd.concat(parts).set_index("row_id")
    peaks = io.read_rows(train_path, q.index.to_numpy(), QUERY_COLS)
    q = q.join(peaks)
    return Split(name, q, answers)


def make_enveda_split(rows: pd.DataFrame, keys: np.ndarray, train_path: Path, n_structures: int = 1500,
                      query_frac: float = 0.65, seed: int = 0) -> Split:
    """Тестоподобный сплит из enveda-180 (см. select_enveda_queries)."""
    picked = select_enveda_queries(rows, keys, n_structures, query_frac, seed)
    return _finish_split("enveda", rows, keys, picked, train_path)


def select_enveda_queries(rows: pd.DataFrame, keys: np.ndarray, n_structures: int, query_frac: float,
                          seed: int) -> dict[str, np.ndarray]:
    """Для каждой отложенной структуры каждый её enveda-180 спектр с тестовым аддуктом становится
    запросом с вероятностью query_frac (в видимом тесте так устроено ~65% M-спектров),
    минимум один; хотя бы одна строка структуры остаётся в train (иначе режим (a) не определён).
    """
    rng = np.random.default_rng(seed)
    is_q = ((rows[io.C_LIB] == "enveda-180").to_numpy() & rows[io.C_ADDUCT].isin(TEST_ADDUCTS).to_numpy()
            & precursor_consistent(rows))
    n_rows_of = pd.Series(keys).value_counts()
    cand_keys = pd.unique(keys[is_q])
    cand_keys = cand_keys[n_rows_of.reindex(cand_keys).to_numpy() >= 2]
    chosen = rng.choice(cand_keys, size=n_structures, replace=False)
    qrows = pd.Series(np.flatnonzero(is_q)).groupby(keys[is_q]).agg(list)
    picked = {}
    for k in chosen:
        rids = np.array(qrows[k])
        sel = rng.random(len(rids)) < query_frac
        if not sel.any():
            sel[rng.integers(len(rids))] = True
        if sel.sum() == n_rows_of[k]:  # все строки структуры ушли в запросы — одну возвращаем
            sel[rng.choice(np.flatnonzero(sel))] = False
        picked[k] = rids[sel]
    return picked


def select_np_queries(rows: pd.DataFrame, keys: np.ndarray, allowed: set, n: int, seed: int,
                      max_q: int = 6, require_a: bool = True):
    """Для структуры выбираем одну публичную библиотеку и до max_q её спектров с тестовыми аддуктами.

    require_a=True (сплиты): только структуры со спектрами вне выбранной библиотеки (иначе режим (a) не
    определён) → {ключ: строки}. require_a=False (обучение): все структуры → ({ключ: строки}, множество
    пригодных для режима (a)); режиму (c) это условие не нужно, а без него выпадают самые незнаменитые
    (однобиблиотечные) структуры."""
    rng = np.random.default_rng(seed)
    lib = rows[io.C_LIB].to_numpy()
    is_q = ((~pd.Series(lib).astype(str).str.startswith("enveda").to_numpy())
            & rows[io.C_ADDUCT].isin(TEST_ADDUCTS).to_numpy() & precursor_consistent(rows))
    k_all = pd.Series(keys)
    n_rows = k_all.value_counts()
    cand = pd.unique(keys[is_q])
    cand = np.array([k for k in cand if k in allowed and (n_rows[k] >= 2 or not require_a)])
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
    a_ok = {k for k, (r, lb) in picked.items() if n_rows[k] - rows_per_key_lib[(k, lb)] >= 1}
    if require_a:
        return {k: r for k, (r, lb) in picked.items() if k in a_ok}
    return {k: r for k, (r, lb) in picked.items()}, a_ok


def make_np_hard_split(rows: pd.DataFrame, keys: np.ndarray, train_path: Path, allowed: set, n: int = 1000,
                       max_rows: int = 12, seed: int = 7) -> Split:
    """nph: «трудные известные» NP — структуры train из COCONUT с малым числом спектров (≤ max_rows);
    запросы — спектры одной публичной библиотеки, в режиме (a) вся эта библиотека структуры скрыта."""
    n_rows = pd.Series(keys).value_counts()
    allowed = {k for k in allowed if n_rows.get(k, 0) <= max_rows}
    picked = select_np_queries(rows, keys, allowed, n, seed)
    split = _finish_split("nph", rows, keys, picked, train_path)
    split.block_lib = True
    return split


def make_npx_split(rows: pd.DataFrame, keys: np.ndarray, train_path: Path) -> Split:
    """enveda-np-examples: все их спектры с тестовыми аддуктами — запросы."""
    is_q = (rows[io.C_LIB] == "enveda-np-examples").to_numpy() & rows[io.C_ADDUCT].isin(TEST_ADDUCTS).to_numpy()
    grouped = pd.Series(np.flatnonzero(is_q)).groupby(keys[is_q], sort=True).agg(list)
    picked = {k: np.array(v) for k, v in grouped.items()}
    return _finish_split("npx", rows, keys, picked, train_path)


def mode_masks(cache: library.RowCache, keys: np.ndarray, split: Split, mode: str,
               external: pd.DataFrame | None = None) -> tuple[np.ndarray, pd.DataFrame | None]:
    """(маска строк библиотеки, структуры без спектров для пула) для режима.

    external — внешний пул (COCONUT и т.п., колонки metric_key, inchikey14, smiles, mass):
      a  — убраны только запросы; внешний пул как есть;
      b  — убраны все спектры отложенных структур, сами структуры остаются в пуле (+ внешний пул);
      c  — отложенные структуры убраны из train; внешний пул не трогаем: «новая» молекула,
           которую можно найти, только если она есть во внешней базе;
      c0 — убраны отовсюду, включая внешний пул: MRR обязан быть 0 (проверка утечки);
      bb — как b, но убраны и внедрены ещё все структуры train с канонической формулой отложенных (isomer_removed).
    """
    rows = cache.rows
    if mode == "a":
        blocked = np.isin(rows.index.to_numpy(), split.queries.index.to_numpy())
        if split.block_lib:
            pairs = pd.MultiIndex.from_arrays([split.queries["metric_key"].to_numpy(),
                                               split.queries[io.C_LIB].to_numpy()]).unique()
            blocked |= pd.MultiIndex.from_arrays([keys, rows[io.C_LIB].astype(object).to_numpy()]).isin(pairs)
        return ~blocked, external
    removed = pd.Series(keys).isin(split.holdout_keys).to_numpy()  # хэш; np.isin по object-строкам в разы медленнее
    if mode == "c":
        return ~removed, external
    if mode == "c0":
        if external is not None:
            gone = external["metric_key"].isin(split.holdout_keys)
            if "inchikey14" in external.columns:  # кандидаты PubChem: ключ «PC:<ik14>», убираем и по InChIKey14
                gone |= external["inchikey14"].isin(set(rows.loc[removed, io.C_IK14]))
            external = external[~gone.to_numpy()]
        return ~removed, external
    if mode == "b":
        r = rows[removed]
        extra = pd.DataFrame({io.C_IK14: r[io.C_IK14].to_numpy(), "metric_key": keys[removed],
                              "smiles": r[io.C_SMILES].to_numpy(), "formula": r[io.C_FORMULA].to_numpy(),
                              "mass": [formula_mass(f) for f in r[io.C_FORMULA]]})
        return ~removed, extra if external is None else pd.concat([extra, external], ignore_index=True)
    if mode == "bb":
        removed = isomer_removed(rows, keys, split.holdout_keys)
        r = rows[removed]
        form = r[io.C_FORMULA].astype(object)
        fm = {f: formula_mass(f) for f in pd.unique(form)}
        extra = pd.DataFrame({io.C_IK14: r[io.C_IK14].to_numpy(), "metric_key": keys[removed],
                              "smiles": r[io.C_SMILES].to_numpy(), "formula": form.to_numpy(),
                              "mass": form.map(fm).to_numpy(np.float64)})
        return ~removed, extra if external is None else pd.concat([extra, external], ignore_index=True)
    raise ValueError(mode)


def _canon(formula) -> str | None:
    if not isinstance(formula, str):
        return None
    try:
        return canonical_formula(formula)
    except ValueError:
        return formula


def isomer_removed(rows: pd.DataFrame, keys: np.ndarray, holdout: set) -> np.ndarray:
    """Режим bb: строки структур (целиком, по ключу метрики) — отложенных и всех структур train, у которых хоть одна
    строка имеет каноническую формулу (adducts.canonical_formula, как у пула) одной из отложенных структур."""
    form = rows[io.C_FORMULA].astype(object)
    canon = form.map({f: _canon(f) for f in pd.unique(form)}).to_numpy(object)
    held = pd.Series(keys).isin(holdout).to_numpy()
    forms = {f for f in canon[held] if f is not None}
    iso = pd.Series(canon).isin(forms).to_numpy()
    return pd.Series(keys).isin(set(holdout) | set(keys[iso])).to_numpy()


# Предиктор: (маска библиотеки, доп. пул, запросы) → {molecule_id: [SMILES...]}
Predictor = Callable[[np.ndarray, "pd.DataFrame | None", pd.DataFrame], dict[str, list[str]]]


def baseline_predictor(cache: library.RowCache, params: BaselineParams = BaselineParams(),
                       n_jobs: int = 8) -> Predictor:
    def run(lib_mask, extra_pool, queries):
        lib = library.build_baseline_library(cache, lib_mask, extra_pool, params)
        return pipeline.predict(queries, lib, params, n_jobs=n_jobs)
    return run


def evaluate(split: Split, cache: library.RowCache, keys: np.ndarray, predictor: Predictor,
             modes: tuple[str, ...] = MODES, key_cache: dict[str, str | None] | None = None,
             official_check: int | None = 100, external: pd.DataFrame | None = None,
             verbose: bool = True) -> dict:
    """MRR по режимам. Скор — mean(reciprocal_ranks) с ключами из key_cache; официальный score()
    пересчитывается на official_check случайных молекулах (None — на всех) и обязан совпасть."""
    out = {}
    rng = np.random.default_rng(0)
    if external is not None:
        key_cache = {**(key_cache or {}), **dict(zip(external["smiles"], external["metric_key"]))}
        cov = float(np.mean([k in set(external["metric_key"]) for k in split.holdout_keys]))
        out["external_coverage"] = cov
        if verbose:
            print(f"  [{split.name}] отложенных структур во внешнем пуле: {cov:.3f}", flush=True)
    for mode in modes:
        if mode == "c0" and external is None:
            continue
        t0 = time.time()
        lib_mask, extra = mode_masks(cache, keys, split, mode, external)
        preds = predictor(lib_mask, extra, split.queries)
        t_pred = time.time() - t0
        rr = metric.reciprocal_ranks(preds, split.answers, key_cache=key_cache)
        score = metric.mean_rr(rr)
        mols = list(split.answers)
        if official_check is not None and official_check < len(mols):
            mols = list(rng.choice(mols, size=official_check, replace=False))
        sub_ans = {m: split.answers[m] for m in mols}
        official_score = metric.mrr({m: preds.get(m, []) for m in mols}, sub_ans)
        if abs(official_score - metric.mean_rr({m: rr[m] for m in mols})) > 1e-12:
            raise AssertionError(f"reciprocal_ranks расходится с официальной метрикой на {len(mols)} молекулах")
        if (mode == "c0" or (mode == "c" and external is None)) and score > 0:
            leaked = [m for m, v in rr.items() if v > 0]
            raise AssertionError(f"УТЕЧКА: в режиме ({mode}) найдены ответы для {len(leaked)} молекул, например {leaked[:3]}")
        vals = np.array(list(rr.values()))
        out[mode] = {"mrr": score, "top1": float((vals == 1).mean()), "in_top25": float((vals > 0).mean()),
                     "n_mol": len(rr), "empty": sum(len(v) == 0 for v in preds.values()),
                     "seconds": round(t_pred, 1), "seconds_total": round(time.time() - t0, 1),
                     "rr": rr}  # по молекулам — для парных сравнений (scripts/compare.py)
        if verbose:
            print(f"  [{split.name}/{mode}] MRR={score:.4f} top1={out[mode]['top1']:.3f} "
                  f"in_top25={out[mode]['in_top25']:.3f} n={len(rr)} ({out[mode]['seconds']}s)", flush=True)
    return out
