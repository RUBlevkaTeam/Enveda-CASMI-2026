"""Сходства спектров."""
from __future__ import annotations

import numpy as np

from casmi.spectrum import Spectrum


def cosine(a: Spectrum, b: Spectrum) -> float:
    """Бинированный косинус двух обработанных спектров (веса уже L2-нормированы)."""
    if a is None or b is None:
        return 0.0
    _, ia, ib = np.intersect1d(a[0], b[0], assume_unique=True, return_indices=True)
    return float(np.dot(a[1][ia], b[1][ib]))
