"""Предобработка MS/MS-спектра."""
from __future__ import annotations

import numpy as np

from casmi.config import BaselineParams

# Обработанный спектр: (номера бинов по возрастанию, L2-нормированные веса) или None
Spectrum = tuple[np.ndarray, np.ndarray] | None


def prep_spectrum(mzs, ints, pmz: float, params: BaselineParams = BaselineParams()) -> Spectrum:
    """Бейзлайн: убрать прекурсор и всё выше, top-N пиков, sqrt интенсивностей, бинирование, L2."""
    mzs, ints = np.asarray(mzs, float), np.asarray(ints, float)
    keep = mzs < pmz - params.precursor_margin
    mzs, ints = mzs[keep], ints[keep]
    if len(mzs) == 0:
        return None
    if len(mzs) > params.top_peaks:
        idx = np.argsort(ints)[-params.top_peaks:]
        mzs, ints = mzs[idx], ints[idx]
    bins = np.round(mzs / params.bin_width).astype(np.int64)
    w = np.sqrt(np.clip(ints, 0, None))  # sqrt ослабляет базовый пик
    ub, inv = np.unique(bins, return_inverse=True)
    wv = np.bincount(inv, weights=w)
    n = np.linalg.norm(wv)
    return (ub, wv / n) if n > 0 else None
