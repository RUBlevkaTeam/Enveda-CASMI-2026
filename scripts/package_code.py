"""Готовит папку для Kaggle dataset с кодом пакета: artifacts/kaggle_code/{casmi/, dataset-metadata.json}.

Загрузка (делается вручную, это публикация на Kaggle):
  первый раз:  kaggle datasets create -p artifacts/kaggle_code   (по умолчанию приватный)
  обновление:  kaggle datasets version -p artifacts/kaggle_code -m "описание"
Запуск: python scripts/package_code.py --user <kaggle-username>
"""
from __future__ import annotations

import argparse
import json
import shutil

from casmi import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default="casmi-code")
    args = ap.parse_args()
    out = config.artifacts_dir() / "kaggle_code"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", out / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    meta = {"title": args.slug, "id": f"{args.user}/{args.slug}", "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"готово: {out}")


if __name__ == "__main__":
    main()
