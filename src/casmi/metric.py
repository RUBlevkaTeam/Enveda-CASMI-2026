"""MRR@25 как в соревновании.

Итоговый скор всегда считается официальной функцией score() (casmi._official_metric).
reciprocal_ranks() — поэлементная версия на тех же функциях канонизации, для разбивок по
режимам и разбора ошибок; её совпадение с score() проверяется тестами.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from casmi import _official_metric as official

MAX_RANK = 25


def _frames(predictions: Mapping[str, Sequence[str]], answers: Mapping[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    solution = pd.DataFrame({"molecule_id": list(answers), "smiles": list(answers.values())})
    # официальный score() требует хотя бы одну догадку на строку; пустые предсказания
    # эквивалентны отсутствию молекулы в сабмите (0 за неё)
    subm = [(m, ";".join(g)) for m, g in predictions.items() if len(g) > 0]
    submission = pd.DataFrame(subm, columns=["molecule_id", "smiles"])
    return solution, submission


def mrr(predictions: Mapping[str, Sequence[str]], answers: Mapping[str, str], max_rank: int = MAX_RANK) -> float:
    """Официальный MRR@max_rank. answers: molecule_id → SMILES ответа (можно несколько через ',')."""
    solution, submission = _frames(predictions, answers)
    if len(submission) == 0:
        return 0.0
    return official.score(solution, submission, "molecule_id", max_rank=max_rank)


def metric_ik14(smiles: str) -> str | None:
    """Ключ, по которому метрика сравнивает структуры: таутомер → InChIKey → первые 14 символов."""
    official.install_dependencies()
    return official.canonicalize_smiles_to_ik14(smiles)


def reciprocal_ranks(predictions: Mapping[str, Sequence[str]], answers: Mapping[str, str],
                     max_rank: int = MAX_RANK, key_cache: Mapping[str, str | None] | None = None
                     ) -> dict[str, float]:
    """1/ранг первого совпадения для каждой молекулы из answers (0, если нет в топе).

    key_cache: заранее посчитанные ключи метрики (SMILES → ключ той же функцией), чтобы не
    канонизировать кандидатов из train заново (~6 мс на SMILES).
    """
    official.install_dependencies()
    canon_cache: dict[str, str | None] = {}
    known = key_cache or {}

    def canon(s: str) -> str | None:
        if s in known:
            return known[s]
        if s not in canon_cache:
            canon_cache[s] = official.canonicalize_smiles_to_ik14(s)
        return canon_cache[s]

    out = {}
    for mol, ans in answers.items():
        accept = {k for k in map(canon, [a for a in ans.split(",") if a]) if k}
        if not accept:
            raise ValueError(f"не разбирается SMILES ответа для {mol}: {ans!r}")
        guesses = [g.strip() for g in predictions.get(mol, [])]
        guesses = [g for g in guesses if g]
        if len(guesses) > max_rank:
            raise ValueError(f"{mol}: {len(guesses)} догадок > {max_rank}")
        rr = 0.0
        for rank, g in enumerate(guesses, 1):
            if canon(g) in accept:
                rr = 1.0 / rank
                break
        out[mol] = rr
    return out


def mean_rr(rr: Mapping[str, float]) -> float:
    return float(np.mean(list(rr.values()))) if rr else 0.0
