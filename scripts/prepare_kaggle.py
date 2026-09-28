"""Готовит к публикации на Kaggle (сама публикация — вручную или по явному согласию):

  artifacts/kaggle/code/    — dataset <user>/casmi-code с пакетом casmi/
  artifacts/kaggle/kernel/  — ноутбук notebooks/casmi26_submission.ipynb + kernel-metadata.json
                              (приватный, интернет выключен, подключены соревнование и casmi-code)

Публикация и сабмит:
  kaggle datasets create  -p artifacts/kaggle/code                  # первый раз (приватный)
  kaggle datasets version -p artifacts/kaggle/code -m "что изменилось"  # обновление кода
  kaggle kernels push -p artifacts/kaggle/kernel                    # новая версия ноутбука, запускается на Kaggle
  kaggle kernels status <user>/casmi26-submission                   # дождаться complete
  kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \\
      -k <user>/casmi26-submission -v <версия> -f submission.csv -m "описание"
Запуск: python scripts/prepare_kaggle.py --user kratosyan
"""
from __future__ import annotations

import argparse
import json
import shutil

from casmi import config

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code-slug", default="casmi-code")
    ap.add_argument("--kernel-slug", default="casmi26-submission")
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"

    code = root / "code"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.code_slug, "id": f"{args.user}/{args.code_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    kernel = root / "kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    nb = config.PROJECT_ROOT / "notebooks" / "casmi26_submission.ipynb"
    shutil.copy(nb, kernel / nb.name)
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.kernel_slug}",
        "title": args.kernel_slug,
        "code_file": nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{args.user}/{args.code_slug}"],
        "competition_sources": [COMPETITION],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=1))
    print(f"готово: {code}, {kernel}")


if __name__ == "__main__":
    main()
