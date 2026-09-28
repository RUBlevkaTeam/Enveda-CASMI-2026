"""Синтетический RowCache для тестов."""
from __future__ import annotations

import numpy as np
import pandas as pd

from casmi import io
from casmi.library import RowCache, SpectraStore
from casmi.spectrum import prep_spectrum


def make_cache(rows: pd.DataFrame, peaks: list[tuple[list, list]]) -> RowCache:
    """rows: колонки кэша (без n_peaks); peaks[i] = (mzs, intensities) строки i."""
    rows = rows.reset_index(drop=True).copy()
    rows["n_peaks"] = [len(p[0]) for p in peaks]
    rows.index.name = "row_id"
    offs, bins, ws = [0], [], []
    for (mz, it), pmz in zip(peaks, rows[io.C_PMZ]):
        s = prep_spectrum(mz, it, pmz)
        if s is not None:
            bins.append(s[0])
            ws.append(s[1])
        offs.append(offs[-1] + (0 if s is None else len(s[0])))
    store = SpectraStore(np.array(offs, np.int64),
                         np.concatenate(bins) if bins else np.zeros(0, np.int64),
                         np.concatenate(ws) if ws else np.zeros(0))
    return RowCache(rows, store)
