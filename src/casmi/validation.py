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
from casmi.adducts import formula_mass
from casmi.config import BaselineParams

TEST_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-")
QUERY_COLS = [io.C_ADDUCT, io.C_PMZ, io.C_MZ, io.C_INT, io.C_CE, io.C_LIB, io.C_ION, io.C_INSTR]
MODES = ("a", "b", "c", "c0")  # c0 считается только при внешнем пуле (без него c0 == c)


def row_metric_keys(rows: pd.DataFrame, structures: pd.DataFrame) -> np.ndarray:
    """Ключ метрики для каждой строки кэша (через таблицу структур)."""
    m = pd.Series(structures["metric_key"].to_numpy(), index=structures[io.C_SMILES].to_numpy())
    keys = rows[io.C_SMILES].map(m).to_numpy(dtype=object)
    if pd.isna(keys).any():
        raise ValueError(f"нет ключа метрики у {pd.isna(keys).sum()} строк")
    return keys


@dataclass
class Split:
    name: str
    queries: pd.DataFrame      # индекс row_id; molecule_id, metric_key + колонки как в test.parquet
    answers: dict[str, str]    # molecule_id → SMILES ответа

    @property
    def holdout_keys(self) -> set[str]:
        return set(self.queries["metric_key"])

    def subset(self, limit: int | None) -> Split:
        """Первые limit молекул (порядок молекул в сплите случайный, так что это случайная подвыборка)."""
        if limit is None:
            return self
        mols = sorted(self.answers)[:limit]
        return Split(self.name, self.queries[self.queries[io.C_MOL].isin(mols)],
                     {m: self.answers[m] for m in mols})

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.queries.to_parquet(d / f"{self.name}.parquet")
        (d / f"{self.name}.answers.json").write_text(json.dumps(self.answers, indent=0))

    @classmethod
    def load(cls, d: Path, name: str) -> Split:
        return cls(name, pd.read_parquet(d / f"{name}.parquet"),
                   json.loads((d / f"{name}.answers.json").read_text()))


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
    is_q = (rows[io.C_LIB] == "enveda-180").to_numpy() & rows[io.C_ADDUCT].isin(TEST_ADDUCTS).to_numpy()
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
      c0 — убраны отовсюду, включая внешний пул: MRR обязан быть 0 (проверка утечки).
    """
    rows = cache.rows
    if mode == "a":
        return ~np.isin(rows.index.to_numpy(), split.queries.index.to_numpy()), external
    removed = pd.Series(keys).isin(split.holdout_keys).to_numpy()  # хэш; np.isin по object-строкам в разы медленнее
    if mode == "c":
        return ~removed, external
    if mode == "c0":
        if external is not None:
            external = external[~external["metric_key"].isin(split.holdout_keys)]
        return ~removed, external
    if mode == "b":
        r = rows[removed]
        extra = pd.DataFrame({io.C_IK14: r[io.C_IK14].to_numpy(), "metric_key": keys[removed],
                              "smiles": r[io.C_SMILES].to_numpy(),
                              "mass": [formula_mass(f) for f in r[io.C_FORMULA]]})
        return ~removed, extra if external is None else pd.concat([extra, external], ignore_index=True)
    raise ValueError(mode)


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
