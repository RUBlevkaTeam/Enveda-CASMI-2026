"""Kaggle-ресурсы для генерации кандидатов (публикация — по согласию пользователя):

  artifacts/kaggle/code/        — dataset <user>/casmi-code (пакет casmi с gen_cli, generate, fragments)
  artifacts/kaggle/gen_data/    — dataset <user>/casmi-gen-data: библиотека групп, таблицы пула, запросы и логиты
                                  FPNet обучающих запросов, логиты и сплиты NP (имена «папка__файл» — датасет плоский)
  artifacts/kaggle/gen_kernel/  — CPU script-кернел <user>/casmi-gen: дерево артефактов из casmi-static + gen-data,
                                  `python -m casmi.gen_cli` products eval/train → train → evaluate; модели в /kaggle/working/out

  kaggle datasets version -p artifacts/kaggle/code --dir-mode zip -m "gen"
  kaggle datasets create  -p artifacts/kaggle/gen_data
  kaggle kernels push -p artifacts/kaggle/gen_kernel
Запуск: python scripts/prepare_kaggle_gen.py --user kratosyan
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from casmi import config

SPLITS = ["npo", "nph", "npx", "pcl"]

RUN = '''"""Генерация кандидатов на Kaggle CPU: products eval/train → train → evaluate (casmi.gen_cli)."""
import glob, os, shutil, subprocess, sys, time

INPUT = "/kaggle/input"
code = [p for p in glob.glob(f"{{INPUT}}/**/gen_cli.py", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "library.py"))]
assert code, "нет кода casmi"
CODE = "/tmp/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{{CODE}}/casmi"):
    os.symlink(os.path.dirname(code[0]), f"{{CODE}}/casmi")
whl = glob.glob(f"{{INPUT}}/**/rdkit-*.whl", recursive=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl[0]], check=True)

ART = "/kaggle/working/art"


def link(src_name, dst_rel):
    hits = glob.glob(f"{{INPUT}}/**/{{src_name}}", recursive=True)
    assert hits, src_name
    dst = os.path.join(ART, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.symlink(hits[0], dst)


for src, dst in [("fp_keys.parquet", "fp/keys.parquet"), ("morgan2048_taut.npy", "fp/morgan2048_taut.npy"),
                 ("structures.parquet", "structures.parquet"), ("coconut.parquet", "external/coconut.parquet"),
                 ("lit.parquet", "pubchem/lit.parquet")]:
    link(src, dst)
for p in glob.glob(f"{{INPUT}}/**/*__*", recursive=True):
    name = os.path.basename(p)
    if name.startswith(("gen__", "ltr__", "splits__")):
        link(name, name.replace("__", "/"))
os.makedirs(f"{{ART}}/models", exist_ok=True)
env = dict(os.environ, PYTHONPATH=CODE, CASMI_ARTIFACTS=ART)
print("cpu:", os.cpu_count(), "| code:", code[0], flush=True)
for args in {steps}:
    t0 = time.time()
    print(">>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "-m", "casmi.gen_cli", *args], env=env, capture_output=True, text=True)
    out = "\\n".join(l for l in (r.stdout + r.stderr).splitlines() if "WARNING" not in l and "Warning" not in l)
    print(out[-6000:], flush=True)
    print(f"<<< код {{r.returncode}}, {{time.time() - t0:.0f}}s", flush=True)
    assert r.returncode == 0
os.makedirs("/kaggle/working/out", exist_ok=True)
for f in glob.glob(f"{{ART}}/models/gen_*") + [f"{{ART}}/gen/products_eval.parquet"]:
    shutil.copy(f, "/kaggle/working/out/")
shutil.rmtree(ART)   # в выводе кернела — только out/
print("готово:", sorted(os.listdir("/kaggle/working/out")), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="запросов на набор (проверка)")
    args = ap.parse_args()
    a = config.artifacts_dir()
    root = a / "kaggle"

    code = root / "code"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": "casmi-code", "id": f"{args.user}/casmi-code", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    data = root / "gen_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    files = [a / "gen" / "piece_lib.parquet", a / "gen" / "pool_train.parquet",
             *[a / "gen" / f"pool_eval_{s}_{m}.parquet" for s in SPLITS for m in ("a", "c", "c0")],
             a / "ltr" / "rec2fp" / "train_queries.parquet", a / "ltr" / "rec2fp" / "fp_logits_train.npz",
             *[a / "ltr" / "rec2fp" / f"fp_logits_eval_{s}.npz" for s in SPLITS],
             *[a / "splits" / f"{s}{ext}" for s in SPLITS for ext in (".parquet", ".answers.json", ".meta.json")]]
    for f in files:
        os.link(f, data / str(f.relative_to(a)).replace("/", "__"))
    (data / "dataset-metadata.json").write_text(json.dumps(
        {"title": "casmi-gen-data", "id": f"{args.user}/casmi-gen-data", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    kernel = root / "gen_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    lim = ["--limit", str(args.limit)] if args.limit else []
    steps = [["products", "--set", "eval", "--jobs", str(args.jobs), *lim],
             ["products", "--set", "train", "--jobs", str(args.jobs), *lim], ["train"], ["evaluate"]]
    (kernel / "run.py").write_text(RUN.format(steps=steps))
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/casmi-gen", "title": "casmi-gen", "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{args.user}/casmi-code", f"{args.user}/casmi-static", f"{args.user}/casmi-gen-data",
                            f"{args.user}/rdkit-wheel"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    size = sum(f.stat().st_size for f in data.iterdir()) / 1e6
    print(f"готово: {code}, {data} ({size:.0f} МБ), {kernel}; шаги {steps}")


if __name__ == "__main__":
    main()
