"""Паритет: пакет vs исходный ноутбук (notebooks/legacy/casmi26_baseline.ipynb) на видимом тесте.

Исполняет ячейки ноутбука как есть (кроме последней, которая пишет сабмит в /kaggle/working),
подменяя только поиск данных, и сравнивает побитово: ключи и массы пула, число спектров,
ранжированные списки для каждой молекулы. Нужен artifacts/baseline_cache (scripts/build_cache.py).
Запуск: python scripts/parity_baseline.py   (~10 мин: ноутбук строит библиотеку в чистом Python)
"""
from __future__ import annotations

import glob
import json
import sys
import time

import numpy as np

from casmi import config, io, library, pipeline

LEGACY = config.PROJECT_ROOT / "notebooks" / "legacy" / "casmi26_baseline.ipynb"


def run_legacy() -> dict:
    cells = [''.join(c["source"]) for c in json.load(open(LEGACY))["cells"] if c["cell_type"] == "code"]
    train = str(config.find_data_dir() / "train.parquet")
    real_glob = glob.glob
    glob.glob = lambda pat, recursive=False: [train] if pat.startswith("/kaggle/input") else real_glob(pat, recursive=recursive)
    ns = {"display": print}
    try:
        for src in cells[:-1]:
            exec(src, ns)
    finally:
        glob.glob = real_glob
    return ns


def main() -> int:
    t0 = time.time()
    ns = run_legacy()
    t_legacy = time.time() - t0

    t0 = time.time()
    cache = library.RowCache.load(config.artifacts_dir() / "baseline_cache")
    lib = library.build_baseline_library(cache)
    test = io.read_test(config.find_data_dir() / "test.parquet")
    preds = pipeline.predict(test, lib, n_jobs=8)
    t_pkg = time.time() - t0

    checks = {
        "keys": np.array_equal(ns["keys"], lib.keys),
        "masses (bitwise)": np.array_equal(ns["masses"], lib.masses),
        "smiles_of": ns["smiles_of"] == lib.smiles_of,
        "spectra per key": {k: len(v) for k, v in ns["spectra"].items()} == {k: len(v) for k, v in lib.spectra.items()},
        "molecules": set(ns["preds"]) == set(preds),
    }
    rng = np.random.default_rng(0)
    sample = rng.choice(list(ns["spectra"]), size=min(5000, len(ns["spectra"])), replace=False)
    checks["spectra arrays (5000 keys)"] = all(
        len(ns["spectra"][k]) == len(lib.spectra.get(k, []))
        and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                for a, b in zip(ns["spectra"][k], lib.spectra[k]))
        for k in sample)
    diff = [m for m in ns["preds"] if ns["preds"][m] != preds.get(m)]
    checks["ranked lists"] = not diff
    for name, ok in checks.items():
        print(f"{'OK  ' if ok else 'FAIL'} {name}")
    if diff:
        print(f"расходятся {len(diff)} молекул, например {diff[:5]}")
    empty = sum(len(v) == 0 for v in preds.values())
    print(f"пул {len(lib.keys)} структур; молекул без кандидатов: {empty}")
    print(f"время: ноутбук {t_legacy:.0f}s, пакет (из кэша) {t_pkg:.0f}s")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
