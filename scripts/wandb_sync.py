"""Офлайн-прогоны W&B из вывода Kaggle-кернела → облако W&B (нужен `wandb login` на этой машине).

Кернелы обучения пишут прогоны offline в /kaggle/working/wandb (casmi.tracking, флаг --wandb). Скрипт скачивает только
папку wandb/ из вывода кернела и выгружает каждый offline-run-* командой `wandb sync`.

  python scripts/wandb_sync.py kratosyan/casmi-msnet-hard [ещё кернелы …]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernels", nargs="+", help="owner/slug кернелов")
    ap.add_argument("--keep", action="store_true", help="не удалять скачанные файлы")
    args = ap.parse_args()
    bindir = Path(sys.executable).parent
    for k in args.kernels:
        d = Path(tempfile.mkdtemp(prefix="wandb_"))
        subprocess.run([str(bindir / "kaggle"), "kernels", "output", k, "-p", str(d), "--file-pattern", r"wandb/.*"],
                       check=True, stdout=subprocess.DEVNULL)
        runs = sorted(d.rglob("offline-run-*"))
        print(f"{k}: офлайн-прогонов {len(runs)}", flush=True)
        for r in runs:
            subprocess.run([str(bindir / "wandb"), "sync", str(r)], check=False)
        if not args.keep:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
