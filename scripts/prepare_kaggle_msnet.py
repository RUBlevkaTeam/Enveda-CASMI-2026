"""Kaggle-кернел обучения MSNet на 2×T4 (публикация — только по согласию пользователя).

Код — датасет <user>/casmi-code (пакет casmi с msnet*.py), данные — <user>/casmi-fpnet-data (как у FPNet, с декоями).
Задания (JOBS) — по одному процессу `python -m casmi.msnet_train` на карту; задание = фолды + аргументы + папка вывода.
Сокомандники запускают тот же кернел под своими аккаунтами (Copy & Edit): правят только строку JOBS.

  python scripts/prepare_kaggle_msnet.py --user kratosyan --code            # папка датасета кода (затем datasets version)
  python scripts/prepare_kaggle_msnet.py --user kratosyan --slug casmi-msnet-a \\
      --jobs '[{"folds": [0], "args": "--contrast 1", "out": "a1"}, {"folds": [0], "args": "--spectra 1", "out": "a2"}]'
  kaggle kernels push -p artifacts/kaggle/<slug> --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import json
import shutil

from casmi import config
from prepare_kaggle_fpnet import RUN as FPNET_RUN

RUN = FPNET_RUN.replace('glob.glob(f"{{INPUT}}/**/fpnet_train.py", recursive=True)',
                        'glob.glob(f"{{INPUT}}/**/msnet_train.py", recursive=True)')
RUN = RUN.replace('"-m", "casmi.fpnet_train"', '"-m", "casmi.msnet_train"')
RUN = RUN.replace('"""Обучение FPNet на Kaggle GPU', '"""Обучение MSNet на Kaggle GPU (JOBS — правится при копировании кернела)')
assert RUN.count("msnet_train") == 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code", action="store_true", help="собрать папку датасета кода artifacts/kaggle/code")
    ap.add_argument("--code-slug", default="casmi-code")
    ap.add_argument("--data-slug", default="casmi-fpnet-data")
    ap.add_argument("--slug", default=None, help="кернел обучения")
    ap.add_argument("--hours", type=float, default=4.0, help="бюджет на фолд")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--jobs", default=None, help='JSON: [{"folds": [0], "args": "...", "out": "a1"}, …]; задание i — карта i % 2')
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"
    if args.code:
        code = root / "code"
        shutil.rmtree(code, ignore_errors=True)
        shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (code / "dataset-metadata.json").write_text(json.dumps(
            {"title": args.code_slug, "id": f"{args.user}/{args.code_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
        print(f"код: {code}  →  kaggle datasets version -p {code} --dir-mode zip -m '...'")
    if args.slug:
        assert args.jobs, "--jobs обязателен"
        base = f"--hours {args.hours} --epochs {args.epochs}"
        jobs = [{**j, "args": f"{base} {j.get('args', '')}".strip()} for j in json.loads(args.jobs)]
        kernel = root / args.slug
        shutil.rmtree(kernel, ignore_errors=True)
        kernel.mkdir(parents=True)
        (kernel / "run.py").write_text(RUN.format(jobs=jobs))
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.data_slug}"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        print(f"кернел: {kernel}; задания {jobs}")


if __name__ == "__main__":
    main()
