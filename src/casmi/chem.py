"""Химия на RDKit: ключ метрики для пула структур (массово, в несколько процессов)."""
from __future__ import annotations

import multiprocessing as mp
from collections.abc import Sequence

from casmi import metric


def _chunk_keys(chunk: Sequence[str]) -> list[str | None]:
    return [metric.metric_ik14(s) for s in chunk]


def metric_keys(smiles: Sequence[str], n_jobs: int = 1, chunk: int = 2000) -> list[str | None]:
    """Ключ метрики для каждого SMILES (~6 мс/мол в одно ядро)."""
    smiles = list(smiles)
    if n_jobs <= 1:
        return _chunk_keys(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with mp.get_context("spawn").Pool(n_jobs) as pool:
        return [k for part in pool.imap(_chunk_keys, parts) for k in part]
