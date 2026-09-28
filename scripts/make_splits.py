"""Валидационные сплиты → artifacts/splits/{enveda,npx}.parquet (+ .answers.json).

Нужны artifacts/baseline_cache и artifacts/structures.parquet.
Запуск: python scripts/make_splits.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from casmi import config, io, library, validation


def describe(split: validation.Split, rows: pd.DataFrame, keys: np.ndarray) -> None:
    q = split.queries
    per_mol = q.groupby(io.C_MOL).size()
    npk = q[io.C_MZ].map(len)
    left = pd.Series(keys).value_counts().reindex(list(split.holdout_keys)) - q.groupby("metric_key").size()
    print(f"[{split.name}] молекул {len(split.answers)}, спектров {len(q)}, спектров/молекулу "
          f"{per_mol.mean():.2f} (медиана {per_mol.median():.0f}, макс {per_mol.max()})")
    print(f"  пиков: медиана {npk.median():.0f}, p90 {npk.quantile(.9):.0f}; "
          f"строк структуры осталось в train: медиана {left.median():.0f}, мин {left.min():.0f}")
    print("  аддукты:", q[io.C_ADDUCT].value_counts().to_dict())
    print("  энергии:", q[io.C_CE].value_counts().head(8).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    art = config.artifacts_dir()
    train = config.find_data_dir() / "train.parquet"
    cache = library.RowCache.load(art / "baseline_cache")
    keys = validation.row_metric_keys(cache.rows, pd.read_parquet(art / "structures.parquet"))
    for split in (validation.make_enveda_split(cache.rows, keys, train, args.n, seed=args.seed),
                  validation.make_npx_split(cache.rows, keys, train)):
        split.save(art / "splits")
        describe(split, cache.rows, keys)

    test = io.read_test(config.find_data_dir() / "test.parquet")
    per_mol = test.groupby(io.C_MOL).size()
    print(f"[видимый тест для сравнения] спектров/молекулу {per_mol.mean():.2f}, "
          f"пиков: медиана {test[io.C_MZ].map(len).median():.0f}")


if __name__ == "__main__":
    main()
