"""Kaggle-кернел обучения MSNet на 2×T4 (публикация — только по согласию пользователя).

Код — датасет <user>/casmi-code (пакет casmi с msnet*.py), данные — <user>/casmi-fpnet-data (как у FPNet, с декоями).
Задания (JOBS) — по одному процессу `python -m casmi.msnet_train` на карту; задание = фолды + аргументы + папка вывода.
Сокомандники запускают тот же кернел под своими аккаунтами (Copy & Edit): правят только строку JOBS.

  python scripts/prepare_kaggle_msnet.py --user kratosyan --code            # папка датасета кода (затем datasets version)
  python scripts/prepare_kaggle_msnet.py --user kratosyan --slug casmi-msnet-a \\
      --jobs '[{"folds": [0], "args": "--contrast 1", "out": "a1"}, {"folds": [0], "args": "--spectra 1", "out": "a2"}]'
  kaggle kernels push -p artifacts/kaggle/<slug> --accelerator NvidiaTeslaT4

Кандидатный энкодер GNN (--cand gnn|both): код — отдельный датасет (--code-slug casmi-code-gnn, casmi-code не трогать:
им пользуются боевые кернелы), графы — датасет <user>/casmi-graph-data (--graph-slug). Сборка графов на Kaggle CPU:
  python scripts/prepare_kaggle_msnet.py --user kratosyan --code-slug casmi-code-gnn --graph-build 4
  → кернелы casmi-graph-build-{0..3} (python -m casmi.graph_data shard), затем локально
  python -m casmi.graph_data merge --shards <выводы> --fpdata <папка с decoy_idx.npy> --out <папка датасета>
  Жёсткие декои (самые похожие изомеры по Танимото): --hard-build 4 → кернелы casmi-hard-build-{0..3}
  (python -m casmi.graph_data hard), затем локально python -m casmi.graph_data merge-hard --shards ... --out <датасет>
  python scripts/prepare_kaggle_msnet.py --user kratosyan --code-slug casmi-code-gnn --graph-slug casmi-graph-data \\
      --slug casmi-msnet-gnn --hours 2 --epochs 30 \\
      --jobs '[{"folds": [0], "args": "--cand gnn", "out": "gnn"}, {"folds": [0], "args": "--cand both", "out": "both"}]'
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
# графы кандидатов (датасет casmi-graph-data) — заданиям с --cand gnn/both
RUN = RUN.replace('*job["args"].split()]', '*job["args"].split(), *graph_args(job)]')
RUN = RUN.replace("logs, rcs = [], []", """graph = glob.glob(f"{{INPUT}}/**/graph_atom_off.npy", recursive=True)
print("graph:", graph, flush=True)


def graph_args(job):
    a = job["args"].split()
    need = ("--cand" in a and a[a.index("--cand") + 1] in ("gnn", "both")) or \\
        ("--decoys" in a and a[a.index("--decoys") + 1] != "rand")
    assert graph or not need, "нет датасета графов"
    # датасет графов подключён — и для MLP: контроль против жёстких декоев (hard_iso_*)
    return ["--graph-data", os.path.dirname(graph[0])] if graph else []


logs, rcs = [], []""")
assert RUN.count("graph_args(job)") == 2

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

GRAPH_BUILD = '''"""Графы / жёсткие декои MSNet, шард {shard}/{n}: python -m casmi.graph_data {cmd} (Kaggle CPU)."""
import glob, os, subprocess, sys

INPUT = "/kaggle/input"
code = [p for p in glob.glob(f"{{INPUT}}/**/graph_data.py", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "library.py"))]
assert code, "нет кода casmi"
CODE = "/tmp/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{{CODE}}/casmi"):
    os.symlink(os.path.dirname(code[0]), f"{{CODE}}/casmi")
try:
    import rdkit
except ImportError:
    tag = f"cp{{sys.version_info.major}}{{sys.version_info.minor}}"
    whl = [w for w in glob.glob(f"{{INPUT}}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, ("нет колеса RDKit под", tag)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl[0]], check=True)
r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True, text=True)
print("rdkit", r.stdout.strip(), r.stderr[-300:], "| cpu", os.cpu_count(), flush=True)
assert r.stdout.strip() == "2026.03.3"
static = os.path.dirname(glob.glob(f"{{INPUT}}/**/fp_keys.parquet", recursive=True)[0])
fpdata = os.path.dirname(glob.glob(f"{{INPUT}}/**/decoy_fps.npy", recursive=True)[0])
env = dict(os.environ, PYTHONPATH=CODE)
cmd = [sys.executable, "-m", "casmi.graph_data", "{cmd}", "--static", static, "--fpdata", fpdata,
       "--shard", "{shard}", "--n-shards", "{n}", "--jobs", str(os.cpu_count()), "--out", "/kaggle/working/{cmd}{shard}",
       *{extra}]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, env=env, check=True)
print(sorted(os.listdir("/kaggle/working/{cmd}{shard}")), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code", action="store_true", help="собрать папку датасета кода artifacts/kaggle/code")
    ap.add_argument("--code-slug", default="casmi-code")
    ap.add_argument("--data-slug", default="casmi-fpnet-data")
    ap.add_argument("--slug", default=None, help="кернел обучения")
    ap.add_argument("--hours", type=float, default=4.0, help="бюджет на фолд")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--graph-slug", default=None, help="датасет графов кандидатов (casmi-graph-data) для --cand gnn/both")
    ap.add_argument("--graph-build", type=int, default=0, help="N: CPU-кернелы сборки графов casmi-graph-build-{0..N-1}")
    ap.add_argument("--hard-build", type=int, default=0,
                    help="N: CPU-кернелы жёстких декоев casmi-hard-build-{0..N-1} (python -m casmi.graph_data hard)")
    ap.add_argument("--graph-limit", type=int, default=None, help="молекул (групп формул для hard) на шард (проверка)")
    ap.add_argument("--jobs", default=None, help='JSON: [{"folds": [0], "args": "...", "out": "a1"}, …]; задание i — карта i % 2')
    ap.add_argument("--wandb", default=None,
                    help="проект W&B: прогоны пишутся offline в /kaggle/working/wandb (выгрузка: scripts/wandb_sync.py)")
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"
    if args.code:
        code = root / ("code" if args.code_slug == "casmi-code" else args.code_slug)
        shutil.rmtree(code, ignore_errors=True)
        shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (code / "dataset-metadata.json").write_text(json.dumps(
            {"title": args.code_slug, "id": f"{args.user}/{args.code_slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
        print(f"код: {code}  →  kaggle datasets version -p {code} --dir-mode zip -m '...'")
    if args.slug:
        assert args.jobs, "--jobs обязателен"
        base = f"--hours {args.hours} --epochs {args.epochs}"
        wb = lambda j: f" --wandb {args.wandb} --wandb-name {j['out']}" if args.wandb else ""  # noqa: E731
        jobs = [{**j, "args": f"{base} {j.get('args', '')}{wb(j)}".strip()} for j in json.loads(args.jobs)]
        kernel = root / args.slug
        shutil.rmtree(kernel, ignore_errors=True)
        kernel.mkdir(parents=True)
        (kernel / "run.py").write_text(RUN.format(jobs=jobs))
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.data_slug}"]
            + ([f"{args.user}/{args.graph_slug}"] if args.graph_slug else []),
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        print(f"кернел: {kernel}; задания {jobs}")
    builds = [("shard", "casmi-graph-build", i, args.graph_build) for i in range(args.graph_build)] + \
             [("hard", "casmi-hard-build", i, args.hard_build) for i in range(args.hard_build)]
    for cmd, prefix, i, n in builds:
        slug = f"{prefix}-{i}"
        kernel = root / slug
        shutil.rmtree(kernel, ignore_errors=True)
        kernel.mkdir(parents=True)
        extra = ["--limit", str(args.graph_limit)] if args.graph_limit else []
        (kernel / "run.py").write_text(GRAPH_BUILD.format(cmd=cmd, shard=i, n=n, extra=extra))
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": False, "docker_image": GOOD_IMAGE,
            "dataset_sources": [f"{args.user}/{args.code_slug}", f"{args.user}/{args.data_slug}",
                                f"{args.user}/casmi-static", f"{args.user}/rdkit-wheel"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        print(f"кернел сборки графов: {kernel}")


if __name__ == "__main__":
    main()
