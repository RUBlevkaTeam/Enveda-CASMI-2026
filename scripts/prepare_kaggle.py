"""Готовит к публикации на Kaggle (сама публикация — вручную или по явному согласию):

  artifacts/kaggle/code/      — dataset <user>/casmi-code с пакетом casmi/
  artifacts/kaggle/artifacts/ — dataset <user>/casmi-artifacts: structures.parquet (SMILES train → ключ
                                метрики), внешние пулы (coconut.parquet) — только нужные колонки
  artifacts/kaggle/kernel/  — ноутбук notebooks/casmi26_submission.ipynb + kernel-metadata.json
                              (приватный, интернет выключен, подключены соревнование и casmi-code)

Публикация и сабмит:
  kaggle datasets create  -p artifacts/kaggle/code --dir-mode zip   # первый раз (приватный)
  kaggle datasets version -p artifacts/kaggle/code --dir-mode zip -m "что изменилось"  # обновление кода
  kaggle datasets create  -p artifacts/kaggle/artifacts             # артефакты (аналогично version)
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

import pandas as pd

from casmi import config

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
STATIC_FILES = ["morgan2048.npy", "morgan2048_taut.npy", "fp_keys.parquet", "lit.parquet", "pmid_by_ik14.parquet",
                "coconut.parquet", "structures.parquet"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code-slug", default="casmi-code")
    ap.add_argument("--kernel-slug", default="casmi26-submission")
    ap.add_argument("--artifacts-slug", default="casmi-artifacts")
    ap.add_argument("--external", nargs="*", default=["coconut"])
    ap.add_argument("--model", default=None, help="LTR-модель из artifacts/models для датасета артефактов")
    ap.add_argument("--keep-models", nargs="*", default=[], help="ещё модели в датасет (без их доп. файлов), напр. A4P")
    ap.add_argument("--pubchem-lit", action="store_true", help="литературный слой PubChem (lit.parquet)")
    ap.add_argument("--static", action="store_true",
                    help="большие неизменные файлы (фингерпринты, литслой, COCONUT, структуры) — в отдельный датасет "
                         "<user>/casmi-static (artifacts/kaggle/static, грузится один раз); в casmi-artifacts — модели и мелочь")
    ap.add_argument("--ice", action="store_true",
                    help="GPU-ноутбук с ICEBERG/GLACIER (публичные ahmedberatozer/casmi26-iceberg, casmi26-glacier)")
    ap.add_argument("--gen", action="store_true", help="модели генерации (gen_rank/gen_merge) и библиотека групп")
    ap.add_argument("--rdkit", action="store_true", help="подключить датасет <user>/rdkit-wheel (RDKit на Kaggle)")
    ap.add_argument("--pubchem-tier", action="store_true",
                    help="подключить датасет <user>/casmi-pubchem-tier (уровень «только PubChem», компактный, 1.2 ГБ, "
                         "грузится отдельно: artifacts/kaggle/pubchem_tier из pubchem/tier_pack)")
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"

    code = root / "code"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.code_slug, "id": f"{args.user}/{args.code_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    arts = root / "artifacts"
    shutil.rmtree(arts, ignore_errors=True)
    arts.mkdir(parents=True)
    src = config.artifacts_dir()
    pd.read_parquet(src / "structures.parquet", columns=["normalized_smiles", "metric_key", "inchikey14"]).to_parquet(
        arts / "structures.parquet")
    for name in args.external:
        pd.read_parquet(src / "external" / f"{name}.parquet",
                        columns=["smiles", "inchikey14", "metric_key", "mass", "formula", "np_likeness"]
                        ).to_parquet(arts / f"{name}.parquet")
    if args.pubchem_lit:  # литературный слой PubChem (PMID ≥ 1) и популярность структур train/COCONUT
        shutil.copy(src / "pubchem" / "lit.parquet", arts / "lit.parquet")
        shutil.copy(src / "pubchem" / "pmid_by_ik14.parquet", arts / "pmid_by_ik14.parquet")
    if args.model:  # LTR: фингерпринты пула и модель
        shutil.copy(src / "fp" / "morgan2048.npy", arts / "morgan2048.npy")
        shutil.copy(src / "fp" / "keys.parquet", arts / "fp_keys.parquet")
        meta = json.loads((src / "models" / f"{args.model}.json").read_text())
        shutil.copy(src / "models" / f"{args.model}.json", arts / f"{args.model}.json")
        if meta.get("prior_version"):  # NP-приоры COCONUT
            shutil.copy(src / "external" / "coconut_priors.parquet", arts / "coconut_priors.parquet")
        if meta.get("popprior_version"):  # PubChem-популярность, патенты, NP-флаги (casmi.popprior)
            shutil.copy(src / "external" / "popprior.parquet", arts / "popprior.parquet")
        if meta.get("frag_version"):   # фрагментация: базовая модель для отбора топ-K (+ RDKit из rdkit-wheel)
            bm = json.loads((src / "models" / f"{meta['frag_base']}.json").read_text())
            shutil.copy(src / "models" / f"{meta['frag_base']}.json", arts / f"{meta['frag_base']}.json")
            for fn in bm["files"]:
                shutil.copy(src / "models" / fn, arts / fn)
            args.rdkit = True
        if args.gen:   # генерация кандидатов: ранкер продуктов, слияние, библиотека групп (+ RDKit)
            for fn in ("gen_rank.txt", "gen_merge.txt", "gen_merge.json"):
                shutil.copy(src / "models" / fn, arts / fn)
            shutil.copy(src / "gen" / "piece_lib.parquet", arts / "piece_lib.parquet")
            args.rdkit = True
        if meta.get("fp_version"):  # признаки FPNet: веса моделей фолдов + биты каноничных таутомеров
            shutil.copy(src / "fp" / "morgan2048_taut.npy", arts / "morgan2048_taut.npy")
            for p in sorted((config.PROJECT_ROOT / meta["fpnet"]).glob("fpnet_f*.pt")):
                shutil.copy(p, arts / p.name)
            for pfx, d in (meta.get("fpnet_extra") or {}).items():   # второй набор: fpnet<суффикс>_f<k>.pt
                for p in sorted((config.PROJECT_ROOT / d).glob("fpnet_f[0-9].pt")):
                    shutil.copy(p, arts / p.name.replace("fpnet_", f"fpnet{pfx[2:]}_"))
        for fn in meta.get("files") or [f"{args.model}.txt"]:  # ансамбль: все бустеры
            shutil.copy(src / "models" / fn, arts / fn)
        for km in args.keep_models:   # прежние модели (для форков, закоммиченных на их имени)
            kmeta = json.loads((src / "models" / f"{km}.json").read_text())
            shutil.copy(src / "models" / f"{km}.json", arts / f"{km}.json")
            for fn in kmeta.get("files") or [f"{km}.txt"]:
                shutil.copy(src / "models" / fn, arts / fn)
    (arts / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.artifacts_slug, "id": f"{args.user}/{args.artifacts_slug}",
         "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    if args.static:
        static = root / "static"
        shutil.rmtree(static, ignore_errors=True)
        static.mkdir(parents=True)
        for fn in STATIC_FILES:
            if (arts / fn).exists():
                shutil.move(arts / fn, static / fn)
        (static / "dataset-metadata.json").write_text(json.dumps(
            {"title": "casmi-static", "id": f"{args.user}/casmi-static", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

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
        "enable_gpu": bool(args.ice),
        **({"machine_shape": "NvidiaTeslaT4"} if args.ice else {}),
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.artifacts_slug}"]
                           + ([f"{args.user}/casmi-static"] if args.static else [])
                           + ([f"{args.user}/casmi-pubchem-tier"] if args.pubchem_tier else [])
                           + ([f"{args.user}/rdkit-wheel"] if args.rdkit or args.pubchem_tier else [])
                           + (["ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier"] if args.ice else []),
        "competition_sources": [COMPETITION],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=1))
    if args.pubchem_tier:  # отдельный датасет: жёсткие ссылки на artifacts/pubchem/tier_pack (грузится один раз)
        import os
        tier = root / "pubchem_tier"
        shutil.rmtree(tier, ignore_errors=True)
        tier.mkdir(parents=True)
        for f in (src / "pubchem" / "tier_pack").glob("tier_*"):
            os.link(f, tier / f.name)
        (tier / "dataset-metadata.json").write_text(json.dumps(
            {"title": "casmi-pubchem-tier", "id": f"{args.user}/casmi-pubchem-tier",
             "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    print(f"готово: {code}, {arts}, {kernel}")


if __name__ == "__main__":
    main()
