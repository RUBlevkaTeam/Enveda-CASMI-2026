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
OPTIONAL_FILES = ["decoy_idx.npy", "decoy_fps.npy"]   # контраст против изомеров (scripts/build_fpnet_decoys.py)

RUN = '''"""Обучение FPNet на Kaggle GPU: задания (фолды + аргументы + папка) распределяются по картам,
задания одной карты идут последовательно."""
import glob, os, subprocess, sys, threading, time
import torch

JOBS = {jobs}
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
      "| data:", data[0], "| jobs:", JOBS, flush=True)
logs, rcs = [], []


def run_gpu(g, jobs):
    for j, job in jobs:
        out = f"/kaggle/working/{{job['out']}}"
        os.makedirs(out, exist_ok=True)
        lp = f"/kaggle/working/train_job{{j}}.log"
        logs.append(lp)
        cmd = [sys.executable, "-m", "casmi.fpnet_train", "--data", os.path.dirname(data[0]), "--out", out,
               "--folds", *map(str, job["folds"]), "--device", f"cuda:{{g}}", *job["args"].split()]
        rcs.append(subprocess.call(cmd, env=env, stdout=open(lp, "w"), stderr=subprocess.STDOUT))


threads = [threading.Thread(target=run_gpu, args=(g, [(j, job) for j, job in enumerate(JOBS) if j % ngpu == g]))
           for g in range(ngpu)]
for t in threads:
    t.start()
seen = {{}}
while any(t.is_alive() for t in threads):
    time.sleep(30)
    for lp in list(logs):
        with open(lp) as f:
            lines = f.readlines()
        for line in lines[seen.get(lp, 0):]:
            print(os.path.basename(lp), line.rstrip(), flush=True)
        seen[lp] = len(lines)
for lp in logs:
    with open(lp) as f:
        lines = f.readlines()
    for line in lines[seen.get(lp, 0):]:
        print(os.path.basename(lp), line.rstrip(), flush=True)
print("коды возврата:", rcs, "| файлы:", sorted(glob.glob("/kaggle/working/*/*")), flush=True)
assert all(r == 0 for r in rcs)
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
    ap.add_argument("--jobs", default=None,
                    help='JSON: [{"folds": [0], "args": "--contrast 2", "out": "c2"}, …] — задание i на карте i % n_gpu; '
                         'по умолчанию фолды поровну по картам с общими аргументами, папка fpnet')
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
    for fn in DATA_FILES + [f for f in OPTIONAL_FILES if (src / f).exists()]:
        os.link(src / fn, data / fn)
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.data_slug, "id": f"{args.user}/{args.data_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    kernel = root / "fpnet_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    base = f"--hours {args.hours} --epochs {args.epochs} {args.extra}".strip()
    if args.jobs:
        jobs = [{**j, "args": f"{base} {j.get('args', '')}".strip()} for j in json.loads(args.jobs)]
    else:   # как раньше: фолды поровну по двум картам, модели в /kaggle/working/fpnet
        jobs = [{"folds": args.folds[g::2], "args": base, "out": "fpnet"} for g in range(2) if args.folds[g::2]]
    (kernel / "run.py").write_text(RUN.format(jobs=jobs))
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.kernel_slug}", "title": args.kernel_slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.data_slug}"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    size = sum(f.stat().st_size for f in data.iterdir()) / 1e6
    print(f"готово: {code}, {data} ({size:.0f} МБ), {kernel}; задания {jobs}")


if __name__ == "__main__":
    main()
