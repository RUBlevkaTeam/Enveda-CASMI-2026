"""Ранжирование кандидатов."""
from __future__ import annotations

from casmi.config import BaselineParams
from casmi.library import Library
from casmi.similarity import cosine
from casmi.spectrum import Spectrum


def rank_baseline(lib: Library, lo: int, hi: int, qspecs: list[Spectrum], target: float,
                  params: BaselineParams = BaselineParams()) -> list[str]:
    """Максимум косинуса по парам (запрос, спектр кандидата) минус штраф за ppm; топ-k SMILES."""
    cand = []
    for i in range(lo, hi):
        k = lib.keys[i]
        sim = max((cosine(q, s) for q in qspecs for s in lib.spectra.get(k, [])), default=0.0)
        ppm_err = abs(lib.masses[i] - target) / target * 1e6
        cand.append((sim - params.ppm_penalty * ppm_err, lib.smiles_of[k]))
    cand.sort(key=lambda x: -x[0])  # сортировка устойчивая: при равенстве — порядок по массе
    return [s for _, s in cand[:params.top_k]]
