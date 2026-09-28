"""Замер метода на локальной валидации в режимах a/b/c.

Запуск:
  python scripts/evaluate.py --method baseline --split enveda --limit 500   # быстрый dev-замер
  python scripts/evaluate.py --method baseline --split enveda npx          # полный
Результат: таблица в консоли + artifacts/results/<name>.json; строку в EXPERIMENTS.md вносим руками.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import pandas as pd

from casmi import config, library, validation


def make_predictor(name: str, cache: library.RowCache, jobs: int) -> validation.Predictor:
    if name == "baseline":
        return validation.baseline_predictor(cache, config.BaselineParams(), n_jobs=jobs)
    raise ValueError(f"неизвестный метод {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", help="какой предиктор (см. make_predictor)")
    ap.add_argument("--name", default=None, help="тег результата; по умолчанию = method")
    ap.add_argument("--split", nargs="+", default=["enveda", "npx"])
    ap.add_argument("--modes", nargs="+", default=list(validation.MODES))
    ap.add_argument("--limit", type=int, default=None, help="первые N молекул сплита")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--official-check", type=int, default=100,
                    help="на скольких молекулах сверять с официальным score(); 0 — на всех")
    args = ap.parse_args()
    args.official_check = args.official_check or None
    args.name = args.name or args.method

    art = config.artifacts_dir()
    t0 = time.time()
    cache = library.RowCache.load(art / "baseline_cache")
    structures = pd.read_parquet(art / "structures.parquet")
    keys = validation.row_metric_keys(cache.rows, structures)
    key_cache = dict(zip(structures["normalized_smiles"], structures["metric_key"]))
    print(f"кэш загружен за {time.time() - t0:.0f}s", flush=True)
    predictor = make_predictor(args.method, cache, args.jobs)

    results = {"name": args.name, "method": args.method, "limit": args.limit, "argv": sys.argv[1:], "splits": {}}
    for s in args.split:
        split = validation.Split.load(art / "splits", s).subset(args.limit)
        results["splits"][s] = validation.evaluate(split, cache, keys, predictor, tuple(args.modes),
                                                    key_cache=key_cache, official_check=args.official_check)
    # macOS отдаёт ru_maxrss в байтах; воркеры (fork) делят память библиотеки с родителем
    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    results["peak_rss_child_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9, 2)

    out = art / "results"
    out.mkdir(exist_ok=True)
    tag = f"{args.name}{'' if args.limit is None else f'_n{args.limit}'}"
    (out / f"{tag}.json").write_text(json.dumps(results, indent=1))
    print("\n| сплит | n | (a) | (b) | (c) | время a/b/c, с |")
    print("|---|---|---|---|---|---|")
    for s, r in results["splits"].items():
        cells = [f"{r[m]['mrr']:.4f}" if m in r else "—" for m in validation.MODES]
        secs = "/".join(str(r[m]["seconds"]) for m in validation.MODES if m in r)
        print(f"| {s} | {next(iter(r.values()))['n_mol']} | {' | '.join(cells)} | {secs} |")
    print(f"пик памяти: процесс {results['peak_rss_gb']} ГБ, воркер {results['peak_rss_child_gb']} ГБ; "
          f"всего {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
