"""Парное сравнение двух замеров по молекулам: разница MRR, 95% бутстреп-ДИ, сколько молекул лучше/хуже.

Запуск: python scripts/compare.py baseline_n500 e5_all3_ppm5_n500
(имена — файлы artifacts/results/<name>.json, сохранённые scripts/evaluate.py)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()
    res = config.artifacts_dir() / "results"
    a, b = (json.loads((res / f"{n}.json").read_text()) for n in (args.base, args.new))
    rng = np.random.default_rng(0)
    print(f"{args.new} − {args.base}")
    print("| сплит | режим | n | base | new | Δ | 95% ДИ | лучше/хуже |")
    print("|---|---|---|---|---|---|---|---|")
    for split in a["splits"]:
        if split not in b["splits"]:
            continue
        for mode, ra in a["splits"][split].items():
            if not isinstance(ra, dict):
                continue
            rb = b["splits"][split].get(mode)
            if rb is None or "rr" not in ra or "rr" not in rb:
                continue
            mols = sorted(set(ra["rr"]) & set(rb["rr"]))
            x = np.array([ra["rr"][m] for m in mols])
            y = np.array([rb["rr"][m] for m in mols])
            d = y - x
            boots = d[rng.integers(0, len(d), size=(args.boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"| {split} | {mode} | {len(mols)} | {x.mean():.4f} | {y.mean():.4f} | {d.mean():+.4f} | "
                  f"[{lo:+.4f}, {hi:+.4f}] | {(d > 0).sum()}/{(d < 0).sum()} |")


if __name__ == "__main__":
    main()
