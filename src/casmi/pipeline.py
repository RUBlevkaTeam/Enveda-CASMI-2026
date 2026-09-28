"""Сквозное предсказание: спектры молекулы → ранжированный список SMILES."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from casmi import io
from casmi.adducts import neutral_mass
from casmi.candidates import mass_window
from casmi.config import BaselineParams
from casmi.library import Library
from casmi.ranking import rank_baseline
from casmi.spectrum import prep_spectrum


def predict_molecule(g: pd.DataFrame, lib: Library, params: BaselineParams = BaselineParams()) -> list[str]:
    """g — все спектры одной молекулы (колонки как в test.parquet)."""
    nm = [neutral_mass(p, a, params.adduct_table) for p, a in zip(g[io.C_PMZ], g[io.C_ADDUCT])]
    nm = [x for x in nm if not np.isnan(x)]
    if not nm:
        return []
    target = np.median(nm)
    qspecs = [prep_spectrum(mz, it, p, params) for mz, it, p in zip(g[io.C_MZ], g[io.C_INT], g[io.C_PMZ])]
    lo, hi = mass_window(lib.masses, target, params)
    return rank_baseline(lib, lo, hi, qspecs, target, params)


# Глобалы воркеров: при fork библиотека наследуется без копирования и пиклинга
_LIB: Library | None = None
_PARAMS: BaselineParams | None = None


def _worker(item):
    mol, g = item
    return mol, predict_molecule(g, _LIB, _PARAMS)


def predict(df: pd.DataFrame, lib: Library, params: BaselineParams = BaselineParams(),
            n_jobs: int = 1) -> dict[str, list[str]]:
    """Предсказания для всех molecule_id в df."""
    groups = list(df.groupby(io.C_MOL, sort=True))
    if n_jobs <= 1:
        return {mol: predict_molecule(g, lib, params) for mol, g in groups}
    global _LIB, _PARAMS
    _LIB, _PARAMS = lib, params
    try:
        with mp.get_context("fork").Pool(n_jobs) as pool:
            return dict(pool.imap(_worker, groups, chunksize=4))
    finally:
        _LIB, _PARAMS = None, None
