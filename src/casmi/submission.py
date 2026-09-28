"""Сабмит в формате официальной метрики.

Одна строка на molecule_id: `molecule_id,smiles`, в smiles до 25 SMILES через ';', лучший первым.
Метрика отвергает весь файл при дублях molecule_id, NaN, пустой строке или > 25 догадках.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

FILL = "C"  # заглушка для молекулы без кандидатов: пустая строка недопустима
MAX_RANK = 25


def make_submission(preds: Mapping[str, Sequence[str]], molecule_ids: Iterable[str],
                    max_rank: int = MAX_RANK) -> pd.DataFrame:
    rows = []
    for mol in molecule_ids:
        guesses = [g.strip() for g in preds.get(mol, []) if isinstance(g, str) and g.strip()][:max_rank]
        rows.append((mol, ";".join(guesses) if guesses else FILL))
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def validate_submission(sub: pd.DataFrame, molecule_ids: Iterable[str], max_rank: int = MAX_RANK) -> None:
    """Те же проверки, что делает метрика, плюс покрытие всех molecule_id теста."""
    if list(sub.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"колонки {list(sub.columns)} вместо ['molecule_id', 'smiles']")
    if sub.isna().any().any():
        raise ValueError("NaN в сабмите")
    if sub["molecule_id"].duplicated().any():
        raise ValueError("molecule_id повторяется")
    missing = set(molecule_ids) - set(sub["molecule_id"])
    if missing:
        raise ValueError(f"нет {len(missing)} molecule_id, например {sorted(missing)[:3]}")
    for mol, s in zip(sub["molecule_id"], sub["smiles"]):
        guesses = [g for g in (x.strip() for x in str(s).split(";")) if g]
        if not guesses:
            raise ValueError(f"{mol}: нет догадок")
        if len(guesses) > max_rank:
            raise ValueError(f"{mol}: {len(guesses)} догадок > {max_rank}")
