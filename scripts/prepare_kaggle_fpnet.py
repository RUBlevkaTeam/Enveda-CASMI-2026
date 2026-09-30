"""Kaggle-ресурсы для обучения FPNet на GPU (публикация — только по согласию пользователя):

  artifacts/kaggle/code/         — dataset <user>/casmi-code (пакет casmi, включая fpnet*.py)
  artifacts/kaggle/fpnet_data/   — dataset <user>/casmi-fpnet-data (жёсткие ссылки на artifacts/fpnet/data)
  artifacts/kaggle/fpnet_kernel/ — script-кернел <user>/casmi-fpnet-train: 2×T4, по процессу
                                   `python -m casmi.fpnet_train` на GPU, модели → /kaggle/working/fpnet

  kaggle datasets version -p artifacts/kaggle/code --dir-mode zip -m "fpnet"
  kaggle datasets create  -p artifacts/kaggle/fpnet_data            # далее datasets version
  kaggle kernels push -p artifacts/kaggle/fpnet_kernel --accelerator NvidiaTeslaT4
  kaggle kernels output <user>/casmi-fpnet-train -p artifacts/fpnet/models
Запуск: python scripts/prepare_kaggle_fpnet.py --user kratosyan --folds 0 1 --hours 3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from casmi import config

DATA_FILES = ["offsets.npy", "mz.npy", "it.npy", "ce.npy", "targets.npy", "meta.parquet", "target_keys.parquet",
              "info.json"]

RUN = '''"""Обучение FPNet на Kaggle GPU: по процессу на карту, фолды распределяются по картам."""
import glob, os, subprocess, sys, time
import torch

FOLDS = {folds}
TRAIN_ARGS = {train_args}
INPUT = "/kaggle/input"
code = [p for p in glob.glob(f"{{INPUT}}/**/fpnet_train.py", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "library.py"))]
data = glob.glob(f"{{INPUT}}/**/targets.npy", recursive=True)
assert code and data, (code, data)
CODE = "/tmp/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{{CODE}}/casmi"):
    os.symlink(os.path.dirname(code[0]), f"{{CODE}}/casmi")
env = dict(os.environ, PYTHONPATH=CODE)
ngpu = max(torch.cuda.device_count(), 1)
print("gpu:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "| code:", code[0],
      "| data:", data[0], flush=True)
OUT = "/kaggle/working/fpnet"
os.makedirs(OUT, exist_ok=True)
procs, logs = [], []
for g in range(ngpu):
    fl = [str(f) for i, f in enumerate(FOLDS) if i % ngpu == g]
    if not fl:
        continue
    lp = f"/kaggle/working/train_gpu{{g}}.log"
    logs.append(lp)
    procs.append(subprocess.Popen([sys.executable, "-m", "casmi.fpnet_train", "--data", os.path.dirname(data[0]),
                                   "--out", OUT, "--folds", *fl, "--device", f"cuda:{{g}}", *TRAIN_ARGS],
                                  env=env, stdout=open(lp, "w"), stderr=subprocess.STDOUT))
seen = {{lp: 0 for lp in logs}}
while True:
    for lp in logs:
        with open(lp) as f:
            lines = f.readlines()
        for line in lines[seen[lp]:]:
            print(os.path.basename(lp), line.rstrip(), flush=True)
        seen[lp] = len(lines)
    if all(p.poll() is not None for p in procs):
        break
    time.sleep(30)
print("коды возврата:", [p.returncode for p in procs], "| файлы:", sorted(os.listdir(OUT)), flush=True)
assert all(p.returncode == 0 for p in procs)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code-slug", default="casmi-code")
    ap.add_argument("--data-slug", default="casmi-fpnet-data")
    ap.add_argument("--kernel-slug", default="casmi-fpnet-train")
    ap.add_argument("--data", default="data", help="подпапка artifacts/fpnet")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--hours", type=float, default=4.5, help="бюджет на фолд")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--extra", default="", help="доп. аргументы casmi.fpnet_train (строкой)")
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"

    code = root / "code"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.code_slug, "id": f"{args.user}/{args.code_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    data = root / "fpnet_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    src = config.artifacts_dir() / "fpnet" / args.data
    info = json.loads((src / "info.json").read_text())
    assert info.get("fp_file", "morgan2048_taut.npy") == "morgan2048_taut.npy", f"цели не таутомерные: {info}"
    for fn in DATA_FILES:
        os.link(src / fn, data / fn)
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.data_slug, "id": f"{args.user}/{args.data_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    kernel = root / "fpnet_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    train_args = ["--hours", str(args.hours), "--epochs", str(args.epochs), *args.extra.split()]
    (kernel / "run.py").write_text(RUN.format(folds=args.folds, train_args=train_args))
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.kernel_slug}", "title": args.kernel_slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.data_slug}"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    size = sum((data / fn).stat().st_size for fn in DATA_FILES) / 1e6
    print(f"готово: {code}, {data} ({size:.0f} МБ), {kernel}; фолды {args.folds}, {args.hours} ч/фолд")


if __name__ == "__main__":
    main()
