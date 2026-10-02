"""Логиты FPNet для набора LTR на Kaggle GPU (тяжёлая часть ltr.py add-fp; склейка признаков — локально).

  artifacts/kaggle/fplogits_data/   — dataset <user>/casmi-fplogits-data: модули casmi.fpnet*, модели fpnet_f*.pt,
                                      запросы q_eval_<сплит>.parquet и q_train.parquet (кэш train_queries набора)
  artifacts/kaggle/fplogits_kernel/ — script-кернел <user>/casmi-fplogits: eval — среднее моделей,
                                      train — модель фолда запроса (OOF) → /kaggle/working/<prefix>_logits_*.npz

  kaggle datasets create -p artifacts/kaggle/fplogits_data          # далее datasets version
  kaggle kernels push -p artifacts/kaggle/fplogits_kernel --accelerator NvidiaTeslaT4
  kaggle kernels output <user>/casmi-fplogits -p artifacts/ltr/<out-tag>
  python scripts/ltr.py add-fp --tag <tag> --out-tag <out-tag> --fpnet <models> --prefix <prefix> --reuse-logits
Запуск: python scripts/prepare_kaggle_fplogits.py --user kratosyan --models artifacts/fpnet/models_big4 \\
            --out-tag rec2fpFPB --prefix fpb
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from casmi import config, validation

MODULES = ["__init__.py", "fpnet.py", "fpnet_model.py", "fpnet_predict.py"]

RUN = '''"""Логиты FPNet на GPU: q_eval_*.parquet — среднее всех моделей, q_train.parquet — OOF по фолду запроса."""
import glob, os, sys, time
import pandas as pd
import torch

PREFIX = {prefix!r}
d = os.path.dirname(glob.glob("/kaggle/input/**/fpnet_predict.py", recursive=True)[0])
os.makedirs("/tmp/code", exist_ok=True)
if not os.path.islink("/tmp/code/casmi"):
    os.symlink(d, "/tmp/code/casmi")
sys.path.insert(0, "/tmp/code")
from casmi.fpnet_predict import predict_molecules

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "| data:", d, flush=True)
for qp in sorted(glob.glob(f"{{d}}/q_*.parquet")):
    name = os.path.basename(qp)[2:-len(".parquet")]
    t0 = time.time()
    q = pd.read_parquet(qp)
    lg = predict_molecules(q, d, name == "train", dev, f"/kaggle/working/{{PREFIX}}_logits_{{name}}.npz")
    print(f"{{name}}: {{len(q)}} спектров, {{len(lg)}} молекул ({{time.time() - t0:.0f}}s)", flush=True)
print("файлы:", sorted(os.listdir("/kaggle/working")), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--models", required=True, help="папка с fpnet_f*.pt")
    ap.add_argument("--out-tag", required=True, help="набор LTR, чей train_queries.parquet брать (artifacts/ltr/<tag>)")
    ap.add_argument("--prefix", default="fpb")
    ap.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    ap.add_argument("--data-slug", default="casmi-fplogits-data")
    ap.add_argument("--kernel-slug", default="casmi-fplogits")
    args = ap.parse_args()
    art = config.artifacts_dir()
    root = art / "kaggle"

    data = root / "fplogits_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    for fn in MODULES:
        shutil.copy(config.PROJECT_ROOT / "src" / "casmi" / fn, data / fn)
    models = sorted(Path(args.models).glob("fpnet_f[0-9].pt"))
    assert len(models) == 4, models
    for m in models:
        os.link(m, data / m.name)
    tq = art / "ltr" / args.out_tag / "train_queries.parquet"
    assert tq.exists(), f"нет {tq}: сначала ltr.py add-fp строит популяции train (или скопировать из другого набора)"
    os.link(tq, data / "q_train.parquet")
    for s in args.splits:
        validation.Split.load(art / "splits", s).queries.to_parquet(data / f"q_eval_{s}.parquet")
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.data_slug, "id": f"{args.user}/{args.data_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    kernel = root / "fplogits_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    (kernel / "run.py").write_text(RUN.format(prefix=args.prefix))
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.kernel_slug}", "title": args.kernel_slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{args.user}/{args.data_slug}"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    size = sum(f.stat().st_size for f in data.iterdir()) / 1e6
    print(f"готово: {data} ({size:.0f} МБ), {kernel}")


if __name__ == "__main__":
    main()
