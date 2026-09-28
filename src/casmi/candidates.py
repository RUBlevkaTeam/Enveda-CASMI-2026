"""Выборка кандидатов из пула по нейтральной массе."""
from __future__ import annotations

import numpy as np

from casmi.config import BaselineParams


def mass_window(masses: np.ndarray, target: float, params: BaselineParams = BaselineParams()) -> tuple[int, int]:
    """Индексы [lo, hi) в отсортированном masses; окно удваивается, пока кандидатов меньше top_k."""
    ppm = params.ppm
    while True:
        tol = target * ppm * 1e-6
        lo, hi = np.searchsorted(masses, [target - tol, target + tol])
        if hi - lo >= params.top_k or ppm > params.max_ppm:
            return int(lo), int(hi)
        ppm *= 2
