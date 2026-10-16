"""Kaggle-кернелы WP8a: свои FPNet Engine 2 опубликованным кодом prvsiyan (casmi.pv_fpmodel, Apache-2.0) на нашей
подготовке данных (scripts/build_pv_fpdata.py). Публикация — только по согласию пользователя / оркестратором.

Код в кернелы встраивается текстом (pv_fpmodel.py, build_pv_fpdata.py — словарь SOURCES в run.py): датасет кода не нужен,
и код обучения виден прямо в исходнике кернела.

  --stage data  → artifacts/kaggle/pvfp_data: CPU-кернел <user>/casmi-pvfp-data (~20–40 мин) → /kaggle/working/pvfp
                  (ds/spec.npz, up_train/fp_meta.pkl, pool_meta.pkl, pool_mass.npy, pool_fp.npy, info.json; ~2 ГБ).
                  Входы: train.parquet соревнования, prvsiyan/coconut-casmi26-candidates (COCONUT + fp_bits, CC BY 4.0),
                  <user>/casmi-static (ключи метрики), <user>/casmi-gen-data (сплиты npx/nph/pcl/npo),
                  выход <user>/casmi-train-base (сплит enveda), <user>/rdkit-wheel и metric/rdkit-2026-3-3-wheel
                  (RDKit 2026.3.3, как у скорера и E006).
  --stage train → artifacts/kaggle/pvfp_train: GPU-кернел <user>/casmi-pvfp-train (T4×2, ~2 ч): single (merge_p 0)
                  и merged (merge_p 0.6) параллельно, по модели на карту → /kaggle/working/fp_single_ours.pt,
                  fp_merged_ours.pt (без состояния оптимизатора), логи *.log, pvfp_summary.json (hardneg-top1 и критерий
                  WP8: ≥ 0.43 single / ≥ 0.47 merged). Вход — выход кернела данных (kernel_sources).
  --stage train --holdout-fold K → artifacts/kaggle/pvfp_hold<K>: <user>/casmi-pvfp-hold<K>, модели
                  fp_single_ours_h<K>.pt / fp_merged_ours_h<K>.pt без структур фолда IK14 K (маска is_val_f<K>) — для
                  строк ранкера WP8b. Отдельный кернел: glob движка fp_*.pt не должен видеть их рядом с полными.

  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage data
  kaggle kernels push -p artifacts/kaggle/pvfp_data                    # дождаться COMPLETE
  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage train [--minutes 110] [--extra "--steps 40000"]
  kaggle kernels push -p artifacts/kaggle/pvfp_train
  kaggle kernels output <user>/casmi-pvfp-train -p <папка>           # fp_*_ours.pt ~150 МБ каждая
Проверка кода без GPU: tests/test_pv_fpdata.py запускает оба run.py на синтетике (PVFP_INPUT/PVFP_WORKING/PVFP_TMP,
PVFP_CPU_OK=1).
W&B: процессы обучения получают CASMI_WANDB=<--wandb>, CASMI_WANDB_GROUP=pvfp, WANDB_MODE=offline, WANDB_DIR=/kaggle/working
(casmi.pv_fpmodel пишет шаги, контроль hardneg-top1 и итог; без пакета wandb в образе — ничего); прогоны — в
/kaggle/working/wandb, выгрузка: scripts/wandb_sync.py <user>/<slug>. --wandb '' — без W&B.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from casmi import config

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCO_DS = "prvsiyan/coconut-casmi26-candidates"
BIO_DS = "prvsiyan/chebi-lipidmaps-casmi26"
RDKIT_DS = "metric/rdkit-2026-3-3-wheel"   # запасное колесо RDKit 2026.3.3 (его ставит E006 на этом же образе)
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
# критерий WP8 (docs/compliance-2026-10-15.md): уровень повторного обучения megayak
MODELS = {"single": dict(merge_p=0.0, crit=0.43), "merged": dict(merge_p=0.6, crit=0.47)}
RECIPE = "prvsiyan TRAIN_SCRIPT_SRC (analog-propagation-casmi-2026-baseline, Apache-2.0) via casmi.pv_fpmodel"

COMMON = r'''
import glob, json, os, subprocess, sys, threading, time

INPUT = os.environ.get("PVFP_INPUT", "/kaggle/input")
WORK = os.environ.get("PVFP_WORKING", "/kaggle/working")
CODE = os.path.join(os.environ.get("PVFP_TMP", "/tmp"), "pvfp_code")
T0 = time.time()
for _rel, _src in SOURCES.items():
    _p = os.path.join(CODE, _rel)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(_src)
os.makedirs(WORK, exist_ok=True)


def find(name):
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True), key=len)
    assert hits, f"нет {name} во входах"
    return hits[0]


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)
'''

DATA_BODY = r'''
try:
    import rdkit
except ImportError:   # RDKit 2026.3.3 (как у скорера и в E006) — колесо из rdkit-wheel
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, ("нет колеса RDKit под", tag)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl[0]], check=True)
r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True, text=True)
log(f"rdkit {r.stdout.strip()} | cpu {os.cpu_count()}")
assert r.stdout.strip() == "2026.03.3", r.stderr[-500:]
splits = {}
for p in sorted(glob.glob(f"{INPUT}/**/splits/*.parquet", recursive=True)
                + glob.glob(f"{INPUT}/**/splits__*.parquet", recursive=True), key=len):
    splits.setdefault(os.path.basename(p).replace("splits__", "").removesuffix(".parquet"), p)
log(f"сплиты во входах: {splits}")
missing = [s for s in CFG["splits"] if s not in splits]
assert not missing, f"нет сплитов {missing}: без них is_val неполон"
out = os.path.join(WORK, "pvfp")
cmd = [sys.executable, os.path.join(CODE, "build_pv_fpdata.py"), "--train", find("train.parquet"),
       "--coco", os.path.dirname(find("coco_fp.npy")), "--structures", find("structures.parquet"),
       "--splits", *[splits[s] for s in CFG["splits"]], "--out", out, "--jobs", str(os.cpu_count())]
if CFG["bio"]:
    cmd += ["--bio", os.path.dirname(find("bio_fp.npy"))]
cmd += CFG["extra"]
log(" ".join(cmd))
subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=CODE), check=True)
for dp, _, fs in os.walk(out):
    for f in sorted(fs):
        log(f"  {os.path.relpath(os.path.join(dp, f), out)}: {os.path.getsize(os.path.join(dp, f)) / 1e6:.1f} МБ")
'''

TRAIN_BODY = r'''
RAW = os.path.join(os.environ.get("PVFP_TMP", "/tmp"), "pvfp_raw")   # чекпойнты с оптимизатором — не в выход
os.makedirs(RAW, exist_ok=True)
sys.path.insert(0, CODE)
import torch
from casmi import pv_fpmodel as pvm

ngpu = torch.cuda.device_count()
log(f"gpu: {[torch.cuda.get_device_name(i) for i in range(ngpu)]} | cpu {os.cpu_count()} | torch {torch.__version__}")
assert ngpu or os.environ.get("PVFP_CPU_OK") == "1", "нет GPU: обучение на CPU не запускаем"
spec = sorted(glob.glob(f"{INPUT}/**/ds/spec.npz", recursive=True), key=len)
assert spec, "нет ds/spec.npz: подключите выход кернела данных (casmi-pvfp-data)"
spec = spec[0]
root = os.path.dirname(os.path.dirname(spec))
ipath = os.path.join(root, "info.json")
info = json.load(open(ipath)) if os.path.exists(ipath) else {}
log(f"данные {root}: {info}")
try:   # W&B у процессов обучения (casmi.pv_fpmodel → casmi.tracking): без пакета wandb — логирование выключено
    from importlib.metadata import version as _version
    WANDB_V = _version("wandb")
except Exception:
    WANDB_V = None
WANDB_ENV = {} if not CFG.get("wandb") else dict(
    CASMI_WANDB=CFG["wandb"], CASMI_WANDB_GROUP=CFG.get("wandb_group") or "pvfp", WANDB_DIR=WORK, WANDB_SILENT="true",
    WANDB_MODE=os.environ.get("WANDB_MODE", "offline"))
log(f"W&B: проект {CFG.get('wandb')}, wandb {WANDB_V}, режим {WANDB_ENV.get('WANDB_MODE')}")
init_lock = threading.Lock()
rcs = {}


def run_job(g, job):
    name = job["name"]
    lp, raw = os.path.join(WORK, f"{name}.log"), os.path.join(RAW, f"{name}.pt")
    cmd = [sys.executable, "-m", "casmi.pv_fpmodel", "--spec", spec, "--fpdir", os.path.join(root, "up_train"),
           "--pooldir", root, "--out", raw, *job["args"]]
    env = dict(os.environ, PYTHONPATH=CODE, OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 2) // n)), **WANDB_ENV)
    if ngpu:
        env["CUDA_VISIBLE_DEVICES"] = str(g)
    # загрузка пула: распаковка битов ~10 ГБ ОЗУ на пике — процессы стартуют по очереди (до строки «params»)
    with init_lock:
        log(f"{name} на {'cuda:' + str(g) if ngpu else 'cpu'}: {' '.join(cmd[3:])}")
        with open(lp, "w") as f:
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        t = time.time()
        while p.poll() is None and time.time() - t < 1800:
            with open(lp) as f:
                if "params" in f.read():
                    break
            time.sleep(5)
    rcs[name] = p.wait()
    log(f"{name}: код возврата {rcs[name]}")


n = max(ngpu, 1)
threads = [threading.Thread(target=lambda g=g: [run_job(g, j) for i, j in enumerate(JOBS) if i % n == g])
           for g in range(n)]
for t in threads:
    t.start()
seen = {}


def tail():
    for job in JOBS:
        lp = os.path.join(WORK, f"{job['name']}.log")
        if not os.path.exists(lp):
            continue
        with open(lp) as f:
            lines = f.readlines()
        for line in lines[seen.get(lp, 0):]:
            print(job["name"], line.rstrip(), flush=True)
        seen[lp] = len(lines)


while any(t.is_alive() for t in threads):
    time.sleep(CFG["tail_every"])
    tail()
for t in threads:
    t.join()
tail()

summary = {}
for job in JOBS:
    name = job["name"]
    lp, raw, dst = os.path.join(WORK, f"{name}.log"), os.path.join(RAW, f"{name}.pt"), os.path.join(WORK, f"{name}.pt")
    text = open(lp).read() if os.path.exists(lp) else ""
    hist, best = pvm.val_history(text), pvm.best_from_log(text)   # best: (шаг чекпойнта, hardneg-top1)
    rec = dict(rc=rcs.get(name), args=job["args"], criterion=job["crit"], n_val=len(hist),
               best_step=best[0] if best else None, best_hardneg_top1=best[1] if best else None,
               history=[[h[0] + 1, h[2]] for h in hist], file=None)
    if os.path.exists(raw):
        ck = pvm.export_checkpoint(raw, dst, recipe=CFG["recipe"], name=name, args=" ".join(job["args"]),
                                   best_hardneg_top1=rec["best_hardneg_top1"], criterion=job["crit"],
                                   data={k: info.get(k) for k in ("spectra", "structures", "val_structures", "pool",
                                                                  "nbits", "cap")})
        rec.update(file=os.path.basename(dst), saved_step=int(ck["step"]), size_mb=round(os.path.getsize(dst) / 1e6, 1),
                   has_opt="opt" in torch.load(dst, map_location="cpu", weights_only=False))
    rec["passed"] = bool(best is not None and best[1] >= job["crit"])
    summary[name] = rec
    top = "—" if best is None else f"{best[1]:.3f} (шаг {best[0]})"
    log(f"ИТОГ {name}: hardneg-top1 {top}, критерий ≥ {job['crit']} → {'PASS' if rec['passed'] else 'FAIL'}; "
        f"файл {rec['file']}")
with open(os.path.join(WORK, "pvfp_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
assert all(r == 0 for r in rcs.values()) and len(rcs) == len(JOBS), f"обучение упало: {rcs}"
assert all(s["file"] for s in summary.values()), "нет сохранённого чекпойнта (контроль не прошёл ни разу?)"
'''


def _sources(train: bool) -> dict[str, str]:
    root = config.PROJECT_ROOT
    src = {"casmi/__init__.py": "", "casmi/pv_fpmodel.py": (root / "src" / "casmi" / "pv_fpmodel.py").read_text()}
    if train:   # W&B процессов обучения (без файла pv_fpmodel не логирует, но обучается)
        src["casmi/tracking.py"] = (root / "src" / "casmi" / "tracking.py").read_text()
    else:
        src["build_pv_fpdata.py"] = (root / "scripts" / "build_pv_fpdata.py").read_text()
    return src


def _write(kdir: Path, doc: str, consts: dict, body: str, meta: dict) -> None:
    shutil.rmtree(kdir, ignore_errors=True)
    kdir.mkdir(parents=True)
    head = f'"""{doc}"""\n' + "".join(f"{k} = {v!r}\n" for k, v in consts.items())
    (kdir / "run.py").write_text(head + COMMON + body)
    (kdir / "kernel-metadata.json").write_text(json.dumps({**meta, "code_file": "run.py", "language": "python",
                                                           "kernel_type": "script", "is_private": True,
                                                           "enable_tpu": False, "enable_internet": False,
                                                           "model_sources": [], "docker_image": GOOD_IMAGE}, indent=1))


def train_jobs(models: list[str], minutes: float, holdout_fold: int | None, extra: str) -> list[dict]:
    """Задания обучения: имя файла (в имени merged-модели обязательно «merged» — так её узнаёт load_fp_models E006)."""
    jobs = []
    for m in models:
        sfx = "" if holdout_fold is None else f"_h{holdout_fold}"
        args = ["--merge_p", str(MODELS[m]["merge_p"]), "--max_minutes", str(minutes)]
        if holdout_fold is not None:
            args += ["--val_key", f"is_val_f{holdout_fold}"]
        jobs.append(dict(name=f"fp_{m}_ours{sfx}", args=args + extra.split(), crit=MODELS[m]["crit"]))
    return jobs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--stage", choices=["data", "train"], required=True)
    ap.add_argument("--root", default=None, help="куда класть папки кернелов (по умолчанию artifacts/kaggle)")
    ap.add_argument("--data-slug", default="casmi-pvfp-data", help="кернел данных (вход кернела обучения)")
    ap.add_argument("--base-kernel", default="casmi-train-base", help="кернел с art/splits/enveda.parquet")
    ap.add_argument("--slug", default=None, help="slug кернела (по умолчанию casmi-pvfp-data/-train/-hold<K>)")
    ap.add_argument("--splits", nargs="+", default=SPLITS, help="data: сплиты, чьи структуры идут в is_val")
    ap.add_argument("--bio", action="store_true", help="data: добавить ChEBI/LIPID MAPS в пул (как пул E006)")
    ap.add_argument("--data-extra", default="", help='data: доп. аргументы build_pv_fpdata.py, напр. "--cap 16"')
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), default=["single", "merged"])
    ap.add_argument("--holdout-fold", type=int, default=None, choices=range(4), help="train: holdout-модели фолда")
    ap.add_argument("--minutes", type=float, default=110.0, help="train: бюджет обучения модели (--max_minutes)")
    ap.add_argument("--extra", default="", help='train: доп. аргументы pv_fpmodel, напр. "--steps 40000"')
    ap.add_argument("--tail-every", type=int, default=60, help="train: период вывода логов, с")
    ap.add_argument("--wandb", default="casmi26",
                    help="train: проект W&B (offline в /kaggle/working/wandb; '' — без W&B)")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    u = args.user

    if args.stage == "data":
        slug = args.slug or args.data_slug
        cfg = dict(splits=args.splits, bio=args.bio, extra=args.data_extra.split())
        doc = ("Данные FPNet prvsiyan (WP8a), Kaggle CPU: build_pv_fpdata.py (встроен) → /kaggle/working/pvfp. "
               "Собран scripts/prepare_kaggle_pvfp.py --stage data.")
        meta = {"id": f"{u}/{slug}", "title": slug, "enable_gpu": False,
                "dataset_sources": [COCO_DS, f"{u}/casmi-static", f"{u}/casmi-gen-data", f"{u}/rdkit-wheel", RDKIT_DS]
                + ([BIO_DS] if args.bio else []),
                "competition_sources": [COMPETITION], "kernel_sources": [f"{u}/{args.base_kernel}"]}
        kdir = root / slug.removeprefix("casmi-").replace("-", "_")
        _write(kdir, doc, {"SOURCES": _sources(False), "CFG": cfg}, DATA_BODY, meta)
        print(f"кернел данных: {kdir} ({slug}); сплиты {args.splits}, bio {args.bio}, доп. {cfg['extra']}")
        return

    hf = args.holdout_fold
    slug = args.slug or ("casmi-pvfp-train" if hf is None else f"casmi-pvfp-hold{hf}")
    jobs = train_jobs(args.models, args.minutes, hf, args.extra)
    cfg = dict(recipe=RECIPE, tail_every=args.tail_every, wandb=args.wandb or None, wandb_group="pvfp")
    doc = ("Обучение FPNet prvsiyan (WP8a) на Kaggle T4: опубликованный TRAIN_SCRIPT_SRC (casmi.pv_fpmodel, "
           "Apache-2.0, встроен) на наших данных; модели по картам, файлы без оптимизатора. "
           "Собран scripts/prepare_kaggle_pvfp.py --stage train.")
    meta = {"id": f"{u}/{slug}", "title": slug, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{u}/{args.data_slug}"]}
    kdir = root / slug.removeprefix("casmi-").replace("-", "_")
    _write(kdir, doc, {"SOURCES": _sources(True), "JOBS": jobs, "CFG": cfg}, TRAIN_BODY, meta)
    print(f"кернел обучения: {kdir} ({slug}); задания:")
    for j in jobs:
        print(f"  {j['name']}: {' '.join(j['args'])} (критерий hardneg-top1 ≥ {j['crit']})")


if __name__ == "__main__":
    main()
