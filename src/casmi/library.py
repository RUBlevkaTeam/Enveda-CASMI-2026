"""Спектральная библиотека из train.

Два уровня:
1. Кэш строк (RowCache): метаданные всех 2.5M строк train + обработанный спектр каждой строки
   в CSR-виде. Строится один раз за проход по parquet.
2. Library: пул кандидатов (ключ → SMILES, масса) и спектры, собранные из кэша по маске строк.
   Маски нужны валидации: режимы (a)/(b)/(c) — это разные маски над одним кэшем.

Логика build_baseline_library повторяет исходный ноутбук 1:1 (проверяется scripts/parity_baseline.py):
- ключ структуры — inchikey14 из данных, строки с неизвестным аддуктом пропускаются целиком;
- SMILES — первый встреченный, масса — медиана нейтральных масс по строкам;
- на пару (ключ, аддукт) один спектр — с максимумом пиков (при равенстве первый);
  если у него пустая предобработка, пара выпадает.
"""
from __future__ import annotations

import multiprocessing as mp
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import io
from casmi.adducts import formula_mass, neutral_masses
from casmi.config import BaselineParams
from casmi.spectrum import Spectrum, prep_spectrum


@dataclass
class SpectraStore:
    """Обработанные спектры всех строк в CSR-виде; пустой срез = None."""

    offsets: np.ndarray  # int64, n_rows + 1
    bins: np.ndarray     # int64
    weights: np.ndarray  # float64

    def get(self, i: int) -> Spectrum:
        lo, hi = self.offsets[i], self.offsets[i + 1]
        if lo == hi:
            return None
        return self.bins[lo:hi], self.weights[lo:hi]

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for name in ("offsets", "bins", "weights"):
            np.save(d / f"{name}.npy", getattr(self, name))

    @classmethod
    def load(cls, d: Path, mmap: bool = True) -> SpectraStore:
        mode = "r" if mmap else None
        return cls(*(np.load(d / f"{n}.npy", mmap_mode=mode) for n in ("offsets", "bins", "weights")))


@dataclass
class RowCache:
    rows: pd.DataFrame  # индекс = row_id (номер строки в train.parquet)
    store: SpectraStore

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.rows.to_parquet(d / "rows.parquet")
        self.store.save(d)

    @classmethod
    def load(cls, d: Path) -> RowCache:
        return cls(pd.read_parquet(d / "rows.parquet"), SpectraStore.load(d))


def _process_row_group(args) -> tuple[int, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    path, rg, params = args
    cols = io.TRAIN_META_COLS + [io.C_MZ, io.C_INT]
    _, table = next(io.iter_row_groups(path, cols, [rg]))
    mz_off, mz_val = io.list_column(table, io.C_MZ)
    it_off, it_val = io.list_column(table, io.C_INT)
    if not np.array_equal(mz_off, it_off):
        raise ValueError(f"row group {rg}: длины m/z и интенсивностей не совпадают")
    meta = table.select(io.TRAIN_META_COLS).to_pandas()
    pmz = meta[io.C_PMZ].to_numpy(np.float64)
    n = len(meta)
    lens = np.zeros(n + 1, dtype=np.int64)
    bins_parts, w_parts = [], []
    for i in range(n):
        s = prep_spectrum(mz_val[mz_off[i]:mz_off[i + 1]], it_val[mz_off[i]:mz_off[i + 1]], pmz[i], params)
        if s is not None:
            bins_parts.append(s[0])
            w_parts.append(s[1])
            lens[i + 1] = len(s[0])
    meta["n_peaks"] = np.diff(mz_off)
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    return (rg, meta,
            np.cumsum(lens),
            np.concatenate(bins_parts) if bins_parts else empty_i,
            np.concatenate(w_parts) if w_parts else empty_f)


def build_row_cache(train_path: str | Path, params: BaselineParams = BaselineParams(),
                    n_jobs: int = 1, row_groups: list[int] | None = None, verbose: bool = True) -> RowCache:
    """Один проход по train: метаданные + обработанный спектр каждой строки."""
    t0 = time.time()
    rgs = list(range(io.num_row_groups(train_path))) if row_groups is None else list(row_groups)
    tasks = [(str(train_path), rg, params) for rg in rgs]
    results = {}
    if n_jobs > 1:
        with mp.get_context("spawn").Pool(n_jobs) as pool:
            for r in pool.imap_unordered(_process_row_group, tasks):
                results[r[0]] = r
                if verbose:
                    print(f"  row group {len(results)}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for t in tasks:
            r = _process_row_group(t)
            results[r[0]] = r
            if verbose:
                print(f"  row group {len(results)}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    metas, offs, bins, ws = [], [np.zeros(1, np.int64)], [], []
    base = 0
    for rg in rgs:
        _, meta, off, b, w = results[rg]
        metas.append(meta)
        offs.append(off[1:] + base)
        bins.append(b)
        ws.append(w)
        base += off[-1]
    rows = pd.concat(metas, ignore_index=True)
    rows.index.name = "row_id"
    store = SpectraStore(np.concatenate(offs), np.concatenate(bins), np.concatenate(ws))
    return RowCache(rows, store)


@dataclass
class Library:
    keys: np.ndarray            # ключи структур, по возрастанию массы
    masses: np.ndarray          # нейтральные массы, по возрастанию
    smiles_of: dict[str, str]
    spectra: dict[str, list]    # ключ → список обработанных спектров


def _group_median(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    """Медиана по группам; для чётного n — (a + b) / 2, как у np.median."""
    order = np.lexsort((values, codes))
    v, c = values[order], codes[order]
    starts = np.searchsorted(c, np.arange(n_groups))
    counts = np.bincount(codes, minlength=n_groups)
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    return np.where(counts % 2 == 1, v[lo], (v[lo] + v[hi]) / 2.0)


def build_baseline_library(cache: RowCache, lib_mask: np.ndarray | None = None,
                           extra_pool: pd.DataFrame | None = None,
                           params: BaselineParams = BaselineParams()) -> Library:
    """Библиотека бейзлайна из строк кэша, отмеченных lib_mask.

    params.adducts / pool_key / pool_mass задают отклонения от исходного ноутбука
    (pool_key='metric_key' требует колонку metric_key в cache.rows).
    extra_pool: структуры без спектров (колонки params.pool_key, smiles, mass), которые добавляются
    в пул кандидатов, если их ключа ещё нет (режим (b) валидации, позже — внешние базы).
    """
    rows = cache.rows
    idx = np.arange(len(rows)) if lib_mask is None else np.flatnonzero(lib_mask)
    nm = neutral_masses(rows[io.C_PMZ].to_numpy()[idx], rows[io.C_ADDUCT].to_numpy()[idx], params.adduct_table)
    ok = ~np.isnan(nm)
    idx, nm = idx[ok], nm[ok]

    keys_col = rows[params.pool_key].to_numpy()[idx]
    codes, uniq_keys = pd.factorize(keys_col, sort=False)  # порядок первого появления
    _, first_pos = np.unique(codes, return_index=True)
    smiles_col = rows[io.C_SMILES].to_numpy()
    smiles_of = {k: smiles_col[idx[p]] for k, p in zip(uniq_keys, first_pos)}
    if params.pool_mass == "observed":
        masses = _group_median(codes, nm, len(uniq_keys))
    elif params.pool_mass == "formula":
        formulas = rows[io.C_FORMULA].to_numpy()[idx[first_pos]]
        fm = {f: formula_mass(f) for f in set(formulas)}
        masses = np.array([fm[f] for f in formulas], dtype=np.float64)
    else:
        raise ValueError(params.pool_mass)

    # лучший спектр на (ключ, аддукт): максимум пиков, при равенстве — первый
    add_codes, _ = pd.factorize(rows[io.C_ADDUCT].to_numpy()[idx], sort=False)
    pair_codes, _ = pd.factorize(codes.astype(np.int64) * (add_codes.max() + 1) + add_codes, sort=False)
    npk = rows["n_peaks"].to_numpy()[idx]
    order = np.lexsort((np.arange(len(idx)), -npk, pair_codes))
    is_first = np.ones(len(order), bool)
    is_first[1:] = pair_codes[order][1:] != pair_codes[order][:-1]
    best = order[is_first]                      # позиция лучшей строки для каждой пары
    best = best[np.argsort(pair_codes[best])]   # пары в порядке первого появления
    spectra: dict[str, list] = {}
    for p in best:
        s = cache.store.get(idx[p])
        if s is not None:
            spectra.setdefault(uniq_keys[codes[p]], []).append(s)

    if extra_pool is not None and len(extra_pool):
        extra = extra_pool[~extra_pool[params.pool_key].isin(smiles_of)].drop_duplicates(params.pool_key)
        for k, s in zip(extra[params.pool_key], extra["smiles"]):
            smiles_of[k] = s
        masses = np.concatenate([masses, extra["mass"].to_numpy(np.float64)])
    keys = np.array(list(smiles_of))  # ширина dtype по самому длинному ключу
    if params.tie_order == "numpy":
        order = np.argsort(masses)
    elif params.tie_order == "hash":
        order = np.lexsort((np.fromiter((zlib.crc32(k.encode()) for k in smiles_of), np.int64, len(smiles_of)), masses))
    else:
        raise ValueError(params.tie_order)
    return Library(keys[order], masses[order], smiles_of, spectra)


def row_metric_keys(rows: pd.DataFrame, structures: pd.DataFrame) -> np.ndarray:
    """Ключ метрики для каждой строки кэша (через таблицу структур)."""
    m = pd.Series(structures["metric_key"].to_numpy(), index=structures[io.C_SMILES].to_numpy())
    keys = rows[io.C_SMILES].map(m).to_numpy(dtype=object)
    if pd.isna(keys).any():
        raise ValueError(f"нет ключа метрики у {pd.isna(keys).sum()} строк")
    return keys
