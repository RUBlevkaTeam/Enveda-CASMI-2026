"""Обучение LTR (A4P и её развитие) на Kaggle: датасет кода и этапы-кернелы (публикация — по согласию пользователя).

Код — приватный датасет <user>/casmi-train-code: пакет casmi + scripts/ как casmi_scripts (рабочий casmi-code,
который подключают сабмиты, не трогается). Этап — script-кернел: собирает дерево artifacts в /tmp/art
(casmi.kaggle_art.assemble: датасеты + выходы прошлых этапов), выполняет команды скриптов репозитория с
CASMI_ARTIFACTS=/tmp/art и CASMI_DATA=<данные соревнования>, продукты переносит в /kaggle/working/art.
Следующий этап подключает выход предыдущего (kernel_sources).

  python scripts/prepare_kaggle_train.py --user kratosyan --code     # → kaggle datasets create/version -p … --dir-mode zip
  python scripts/prepare_kaggle_train.py --user kratosyan --stage base
  kaggle kernels push -p artifacts/kaggle/train_base
"""
from __future__ import annotations

import argparse
import json
import shutil

from casmi import config

DATASETS = ["casmi-static", "casmi-artifacts", "casmi-gen-data", "rdkit-wheel"]
# CPU-образ на Python 3.12: колесо RDKit 2026.3.3 из rdkit-wheel — cp312 (в образе по умолчанию 3.13 и нет RDKit)
IMAGE = "gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9"
ANALOG_INDEX = ("from casmi import analogs, config, library; a = config.artifacts_dir(); "
                "analogs.SpectralIndex.build(library.RowCache.load(a / 'baseline_cache').store).save(a / 'analog_index')")

# веса калибровки CALIB по 7 точкам LB (EXPERIMENTS.md §7: известные ~13% — npx_a 3.6%, pcl_a 9.3%; новые NP ~24% —
# nph_c 12.8%, npo_c 11.1%); исходный results/ остался на Mac
# (файл мог прийти ссылкой из выхода прошлого этапа — только для чтения: ссылка удаляется)
CALIB_WEIGHTS = ("import json; from casmi import config; r = config.artifacts_dir() / 'results'; r.mkdir(exist_ok=True); "
                 "p = r / 'lb_calibration_weights.json'; p.unlink(missing_ok=True); p.write_text(json.dumps("
                 "{'npx_a': 0.036, 'pcl_a': 0.093, 'nph_c': 0.128, 'npo_c': 0.111}))")

STAGES = {
    # база: полная таблица структур, кэш train, сплит enveda (остальные — из casmi-gen-data), индекс аналогов
    "base": dict(cmds=[["kaggle_structures.py"], ["build_cache.py", "--jobs", "4"],
                       ["make_splits.py", "--only", "enveda"], ["-c", ANALOG_INDEX]],
                 products=["structures.parquet", "baseline_cache", "splits", "analog_index"], after=[], gpu=False),
    # признаки rec2 (как у A3/A4P): обучающие популяции E/N/P/O и 5 сплитов × 4 режима
    "feat": dict(cmds=[["ltr.py", "build-train", "--n-env", "4000", "--n-np", "4000", "--n-pub", "2000", "--n-obs", "4000",
                        "--seed", "1", "--analogs", "--tag", "rec2", "--jobs", "4"],
                       ["ltr.py", "build-eval", "--splits", "enveda", "npx", "nph", "pcl", "npo", "--analogs",
                        "--tag", "rec2", "--jobs", "4"]],
                 products=["ltr/rec2"], after=["base"], gpu=False),
    # A4P заново (копия A4R), признаки: FPNet (логиты старых сплитов и train — переиспользуются, enveda — заново),
    # фрагментация топ-50 по A3, NP-приоры
    "a4pfeat": dict(cmds=[["ltr.py", "add-fp", "--tag", "rec2", "--out-tag", "rec2fp", "--fpnet", "/tmp/art/fpnet/models",
                           "--reuse-logits"],
                          ["ltr.py", "add-frag", "--tag", "rec2fp", "--out-tag", "rec2fpF", "--base", "A3", "--jobs", "4"],
                          ["ltr.py", "add-prior", "--tag", "rec2fpF", "--out-tag", "rec2fpFP"]],
                    products=["ltr/rec2fpFP"], after=["base", "feat"], gpu=False),
    # обучение по рецепту A4P и сравнение с исходной A4P на тех же признаках
    "a4ptrain": dict(cmds=[["-c", CALIB_WEIGHTS],
                           ["ltr.py", "train", "--name", "A4R", "--tag", "rec2fpFP", "--pops", "E", "N", "P", "O", "--rec",
                            "--seeds", "0", "1", "2", "--drop", "has_enveda", "has_public", "n_libs"],
                           ["ltr.py", "evaluate", "--name", "A4R", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                            "--base", "A4P"]],
                     products=["models", "results"], after=["base", "feat", "a4pfeat"], gpu=False),
    # A4G: A4P с повышенным весом запросов без [M+H]+ (где A4P работает в сабмите c3/c4); оценка на разрезе nomh
    **{f"a4g{w}": dict(cmds=[["-c", CALIB_WEIGHTS],
                             ["ltr.py", "train", "--name", f"A4G{w}", "--tag", "rec2fpFP", "--pops", "E", "N", "P", "O",
                              "--rec", "--seeds", "0", "1", "2", "--drop", "has_enveda", "has_public", "n_libs",
                              "--gap-weight", str(w)],
                             ["ltr.py", "evaluate", "--name", "A4R", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--subset", "nomh", "--base", "A4P"],
                             ["ltr.py", "evaluate", "--name", f"A4G{w}", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--subset", "nomh", "--base", "A4R"],
                             ["ltr.py", "evaluate", "--name", f"A4G{w}", "--splits", "enveda", "npx", "nph", "pcl", "npo",
                              "--base", "A4R"]],
                       products=["models", "results"], after=["base", "feat", "a4pfeat", "a4ptrain"], gpu=False)
       for w in (3, 10)},
    # разложение ошибки A4R (scripts/error_decomp.py): R1/ISO/FORM/DEEP/ABSENT по сплитам × режимам a/b/c,
    # оракулы изомеров/формулы/полноты, сводка CALIB и разрез nomh → results/error_decomp_A4R.json
    "diag": dict(cmds=[["-c", CALIB_WEIGHTS],
                       ["error_decomp.py", "--name", "A4R", "--tag", "rec2fpFP", "--splits", "enveda", "npx", "nph", "pcl",
                        "npo", "--modes", "a", "b", "c"]],
                 products=["results"], after=["base", "feat", "a4pfeat", "a4ptrain"], gpu=False),
}

RUN = '''"""Этап {name} обучения LTR на Kaggle (scripts/prepare_kaggle_train.py)."""
import glob, os, subprocess, sys, time
from pathlib import Path

CMDS = {cmds}
PRODUCTS = {products}
T0 = time.time()
pkg = sorted({{os.path.dirname(p) for p in glob.glob("/kaggle/input/**/kaggle_art.py", recursive=True)}}, key=len)
scripts = sorted(glob.glob("/kaggle/input/**/casmi_scripts", recursive=True), key=len)
train = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True), key=len)
assert pkg and scripts and train, (pkg, scripts, train)
try:
    import rdkit
except ImportError:                           # фрагментация и ключи метрики — RDKit 2026.3.3 (колесо из rdkit-wheel)
    tag = f"cp{{sys.version_info.major}}{{sys.version_info.minor}}"
    whl = [w for w in glob.glob("/kaggle/input/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit под {{tag}}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
code = "/tmp/casmi_code"
os.makedirs(code, exist_ok=True)
if not os.path.islink(f"{{code}}/casmi"):
    os.symlink(pkg[0], f"{{code}}/casmi")
sys.path.insert(0, code)
from casmi import kaggle_art
ART = Path("/tmp/art")
env = dict(os.environ, PYTHONPATH=code, CASMI_ARTIFACTS=str(ART), CASMI_DATA=os.path.dirname(train[0]),
           CASMI_WANDB="casmi26", WANDB_MODE="offline", WANDB_DIR="/kaggle/working", WANDB_SILENT="true")
print("входы:", kaggle_art.assemble(ART), flush=True)
for c in CMDS:
    argv = [sys.executable, *c] if c[0] == "-c" else [sys.executable, os.path.join(scripts[0], c[0]), *c[1:]]
    print(f"[{{time.time() - T0:.0f}}s] $", " ".join(argv[:6]), flush=True)
    r = subprocess.run(argv, env=env, cwd="/tmp")
    assert r.returncode == 0, f"команда упала: {{c}}"
done = kaggle_art.export(ART, PRODUCTS)
print(f"[{{time.time() - T0:.0f}}s] продукты: {{len(done)}} файлов", sorted({{d.split('/')[0] for d in done}}), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code", action="store_true", help="папка датасета кода artifacts/kaggle/train_code")
    ap.add_argument("--stage", choices=sorted(STAGES), default=None)
    args = ap.parse_args()
    root = config.artifacts_dir() / "kaggle"
    if args.code:
        code = root / "train_code"
        shutil.rmtree(code, ignore_errors=True)
        ign = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", code / "casmi", ignore=ign)
        shutil.copytree(config.PROJECT_ROOT / "scripts", code / "casmi_scripts", ignore=ign)
        (code / "dataset-metadata.json").write_text(json.dumps(
            {"title": "casmi-train-code", "id": f"{args.user}/casmi-train-code", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
        print(f"код: {code}")
    if args.stage:
        st = STAGES[args.stage]
        k = root / f"train_{args.stage}"
        shutil.rmtree(k, ignore_errors=True)
        k.mkdir(parents=True)
        (k / "run.py").write_text(RUN.format(name=args.stage, cmds=st["cmds"], products=st["products"]))
        slug = f"casmi-train-{args.stage}"
        (k / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": st["gpu"], "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [f"{args.user}/casmi-train-code"] + [f"{args.user}/{d}" for d in DATASETS],
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            "kernel_sources": [f"{args.user}/casmi-train-{a}" for a in st["after"]], "model_sources": [],
            "docker_image": IMAGE}, indent=1))
        print(f"этап {args.stage}: {k}")


if __name__ == "__main__":
    main()
