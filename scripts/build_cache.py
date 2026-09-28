"""train.parquet → кэш строк с обработанными спектрами бейзлайна (artifacts/baseline_cache/).

Запуск: python scripts/build_cache.py --jobs 10
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from casmi import config, library


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(config.artifacts_dir() / "baseline_cache"))
    args = ap.parse_args()
    t0 = time.time()
    cache = library.build_row_cache(config.find_data_dir() / "train.parquet", config.BaselineParams(), n_jobs=args.jobs)
    print(f"built: {len(cache.rows)} rows, {len(cache.store.bins)} peaks, {time.time() - t0:.0f}s")
    cache.save(Path(args.out))
    size = (cache.store.bins.nbytes + cache.store.weights.nbytes + cache.store.offsets.nbytes) / 1e9
    print(f"saved to {args.out}; spectra {size:.2f} GB, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
