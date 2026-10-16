"""Kaggle-кернел обучения FPNet Engine 1 / PubChem-канала (WP6, docs/compliance-2026-10-15.md): 2×T4, по модели на карту.

Публикация (dataset / kernel push) — только по согласию пользователя.
Код — датасет <user>/casmi-e1fpnet-code: только то, чем идёт обучение — casmi/__init__.py, casmi/fpnet.py (fold_of:
фолды IK14 как у LTR) и casmi/e1 (перенесённый MIT-код ahmedberatozer с LICENSE-MIT-ahmedberatozer.txt + наш цикл
casmi.e1.train и casmi.e1.parity); pipeline.py в нём нет, так что glob сабмита его не найдёт; sha256 файлов — в
e1_prepare.json. Боевой casmi-code, который подключают сабмиты, не трогается.
Данные — соревнование (train.parquet) и ahmedberatozer/casmi26-v2-pool (пул train ∪ COCONUT, фингерпринты RDKit;
только данные, весов в нём нет). Шаги кернела: prepare (кэш спектров + наш split.parquet по фолдам IK14) → по процессу
`python -m casmi.e1.train fit` на карту (задание i — карта i % n_gpu) → `check --strict` → `parity` (критерий WP6 на
псевдотесте против fpnet_full1 / FPNet A / A+B — эталоны подключаются только для оценки, в сабмиты не идут) →
проверка договора: все задания прошли ровно --steps шагов (без --allow-cut), parity отработал.

H не видит структур наших сплитов (--exclude-keys @splits: ключи метрики enveda, npx, nph, pcl, npo из
<user>/casmi-gen-data и выхода кернела <user>/casmi-train-base — там сплит enveda), чтобы оценки E1-lite на них
оставались чистыми. S0 и S1 — на всём train (как в документе).

Продукты (/kaggle/working): S0/fpnet_S0.pt, S1/fpnet_S1.pt (формат fpnet_full1.pt), H/holdout_H.pt (префикс holdout —
glob fpnet_*.pt pc_runner его не берёт; потребители — явными путями), рядом <stem>.json (рецепт, история
window_mrr / fmrr, sha256, cut / stopped_early), H/ckpt_H_last.pt, H/val_H.parquet; e1_split.parquet {sid, key, fold,
split_holdout, val_H} — какие структуры H не видел и на каких выбирался (для WP7); e1_parity.json; e1_run.json.
Модели (одинаковый рецепт и --steps; шаги не урезаются, --hours — аварийная остановка): H — без фолда 0 и сплитов,
S0 и S1 — весь train, сиды 0 и 1. Сессия GPU — до 12 ч: сборщик проверяет, что задания карты влезают.
W&B: процессы fit и parity получают CASMI_WANDB=<--wandb>, CASMI_WANDB_GROUP=e1fpnet-<x> (слаг casmi-e1fpnet-<x>, как у
scripts/wandb_backfill.py), WANDB_MODE=offline, WANDB_DIR=/kaggle/working (casmi.e1.train: шаги, контроль wmrr / fmrr,
итог; прогоны e1fpnet_<x>_<name>, e1fpnet_<x>_parity;
без пакета wandb в образе — не логируется, обучение то же); выгрузка: scripts/wandb_sync.py <user>/<slug>. В датасете
кода для этого casmi/tracking.py. --wandb '' — без W&B.

  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --code
  kaggle datasets create -p artifacts/kaggle/e1fpnet_code --dir-mode zip          # далее datasets version
  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --slug casmi-e1fpnet-dev --models H S0 --dev   # ~30 мин
  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --slug casmi-e1fpnet-var --sweep   # рецепты, ~3 ч
  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --slug casmi-e1fpnet-hs0 --models H S0 --steps N
  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --slug casmi-e1fpnet-s1 --models S1 --steps N   # параллельно hs0
  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --slug casmi-e1fpnet-parity --parity-only \
      --with-kernel casmi-e1fpnet-hs0 --with-kernel casmi-e1fpnet-s1      # только parity, минуты
  kaggle kernels push -p artifacts/kaggle/<slug>
Свои задания: --jobs '[{"name": "H", "args": "--w-bce 0"}, {"name": "Hb", "args": "--holdout-folds 0 --select wmrr
--tau 1 --exclude-keys @splits"}]' (имя не из пресетов — без пресета: сид 0, select last, если не задано иное).
Порядок: dev (код, мс/шаг → N) → var (рецепт: варианты сравниваются между собой по mol_window / mol_formula
псевдотеста и best_wmrr; вердикт против эталонов там ожидаемо FAIL — бюджет 1.25 ч) → hs0 и s1 с выбранным рецептом
(--extra) и одним N → parity-only (пара S0+S1 против A+B). Модели принимаются, если PARITY … PASS (e1_parity.json).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from casmi import config

POOL_DATASET = "ahmedberatozer/casmi26-v2-pool"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
# проверенный GPU-образ форков E006 (GOOD_IMAGE в prepare_kaggle_e006.py): Python 3.12, torch с CUDA, numba, pyarrow
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
DEV_ARGS = "--steps 400 --eval-every 200 --n-val 200 --hours 0.5 --log-every 50 --probe-steps 100"
DEV_PREPARE = ["--max-row-groups", "2"]
# сплиты валидации, чьи структуры H не видит (@splits): npx/nph/pcl/npo — датасет casmi-gen-data (splits__<имя>.parquet),
# enveda — выход кернела casmi-train-base (art/splits/enveda.parquet)
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
SPLIT_DATASET = "casmi-gen-data"
SPLIT_KERNEL = "casmi-train-base"
EXCL_SPLITS = "--exclude-keys @splits"
EXCL_PRESETS = {"H"}
# parity: псевдотест (kratosyan/casmi-pseudo; ответы встраиваются), колесо RDKit 2026.3.3, эталоны только для оценки
PARITY_OWN = ["casmi-pseudo", "rdkit-wheel"]
PARITY_REFS = ["ahmedberatozer/casmi26-fpnet-full1", "ahmedberatozer/casmi26-v3-models"]
ANSWER_COLS = ["molecule_id", "smiles", "metric_key", "formula", "contributor"]
# перебор рецептов перед полным запуском: варианты H одного бюджета (план урезается под него), один выбор по wmrr
SWEEP = [("Vt4b2", ""), ("Vt1b2", "--tau 1"), ("Vt4b0", "--w-bce 0"), ("Vt1b0", "--tau 1 --w-bce 0")]
SWEEP_BASE = f"--holdout-folds 0 --select wmrr --allow-cut {EXCL_SPLITS}"
SESSION_H, OVERHEAD_H, N_GPU = 11.8, 0.5, 2     # сессия Kaggle 12 ч; prepare + check + parity ~0.5 ч

RUN = '''"""Обучение FPNet Engine 1 (WP6) на Kaggle: prepare → по процессу casmi.e1.train fit на карту → check → parity.
JOBS правится при копировании кернела (scripts/prepare_kaggle_e1fpnet.py). Пустой JOBS — только parity по продуктам
подключённых выходов прошлых кернелов (<имя>/fpnet_<имя>.pt, <имя>/holdout_<имя>.pt)."""
import glob, json, os, subprocess, sys, threading, time
import pandas as pd
import torch

JOBS = __JOBS__
PREPARE_ARGS = __PREPARE_ARGS__
WANDB = __WANDB__               # проект W&B (None — без него) и группа прогонов кернела
WANDB_GROUP = __WANDB_GROUP__
SPLITS = __SPLITS__             # сплиты, чьих структур не видят задания с @splits
PARITY = __PARITY__             # критерий WP6 на псевдотесте после обучения
ANSWER_COLS = __ANSWER_COLS__
ANSWERS = __ANSWERS__           # ответы псевдотеста (в kratosyan/casmi-pseudo их нет)
STRICT = True                   # check --strict: 10226/512/8/8 (False — только в локальной проверке на крошечном мире)
# пути переопределяются переменными окружения только в локальной проверке (tests/test_e1_fpnet.py)
INPUT = os.environ.get("E1_INPUT", "/kaggle/input")
OUT = os.environ.get("E1_OUT", "/kaggle/working")
TMP = os.environ.get("E1_TMP", "/tmp")
WORK = f"{TMP}/e1work"          # не в /kaggle/working: имена pool_meta.parquet, fp_bits.npy не должны попасть в вывод
HOLD = f"{TMP}/e1_holdout_keys.txt"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


code = [p for p in glob.glob(f"{INPUT}/**/e1/train.py", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "fpnet.py"))]
pool = [os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/pool_meta.parquet", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "pool_fp.npy"))]
train = sorted(glob.glob(f"{INPUT}/**/train.parquet", recursive=True), key=len)
assert code and pool and (train or not JOBS), (code, pool, train)
CODE = f"{TMP}/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{CODE}/casmi"):
    os.symlink(os.path.dirname(os.path.dirname(code[0])), f"{CODE}/casmi")
env = dict(os.environ, PYTHONPATH=CODE)
if WANDB:   # W&B процессов fit / parity (casmi.e1.train → casmi.tracking): offline в OUT/wandb
    env.update(CASMI_WANDB=WANDB, CASMI_WANDB_GROUP=WANDB_GROUP, WANDB_DIR=OUT, WANDB_SILENT="true",
               WANDB_MODE=os.environ.get("WANDB_MODE", "offline"))
try:        # без пакета wandb (или casmi/tracking.py в датасете кода) логирование выключено, обучение то же
    from importlib.metadata import version as _version
    wandb_v = _version("wandb")
except Exception:
    wandb_v = None
E1 = [sys.executable, "-m", "casmi.e1.train"]
ngpu = max(torch.cuda.device_count(), 1)
log("gpu:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "| code:", code[0],
    "| pool:", pool[0], "| train:", train[:1], "| jobs:", JOBS)
log(f"W&B: проект {WANDB}, группа {WANDB_GROUP}, wandb {wandb_v}, режим {env.get('WANDB_MODE') if WANDB else None}, "
    f"tracking.py {os.path.exists(os.path.join(os.path.dirname(os.path.dirname(code[0])), 'tracking.py'))}")

# входы проверяются до обучения: сплиты для @splits, псевдотест и RDKit 2026.3.3 для parity
hkeys = set()
if any("@splits" in j["args"] for j in JOBS):
    files = {}
    for p in sorted(glob.glob(f"{INPUT}/**/splits/*.parquet", recursive=True)
                    + glob.glob(f"{INPUT}/**/splits__*.parquet", recursive=True), key=len):
        files.setdefault(os.path.basename(p).replace("splits__", "").removesuffix(".parquet"), p)
    miss = [s for s in SPLITS if s not in files]
    assert not miss, f"нет сплитов {miss} во входах: {files}"
    for s in SPLITS:
        hkeys |= set(pd.read_parquet(files[s], columns=["metric_key"])["metric_key"].dropna().astype(str))
    with open(HOLD, "w") as f:
        f.write("\\n".join(sorted(hkeys)))
    log(f"ключи сплитов {SPLITS}: {len(hkeys)} → {HOLD} ({files})")
pseudo = sorted(glob.glob(f"{INPUT}/**/pseudo_test.parquet", recursive=True), key=len)
if PARITY:
    assert pseudo and ANSWERS, "parity: нет pseudo_test.parquet (kratosyan/casmi-pseudo) или ответов"
    try:
        import rdkit
        rdv = rdkit.__version__
    except ImportError:
        rdv = None
    if rdv != "2026.03.3":
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
        if whl:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
            rdv = "2026.03.3 (колесо)"
        assert rdv, "parity: нет RDKit и колеса 2026.3.3"
    log("rdkit:", rdv)

if JOBS:
    subprocess.run(E1 + ["prepare", "--train", train[0], "--pool", pool[0], "--work", WORK, *PREPARE_ARGS], env=env,
                   check=True)
    subprocess.run(["cp", f"{WORK}/prepare.json", f"{OUT}/e1_prepare.json"], check=True)
    log("prepare готов")
logs, rcs = [], {}


def run_gpu(g, jobs):
    for job in jobs:
        out = f"{OUT}/{job['name']}"
        os.makedirs(out, exist_ok=True)
        lp = f"{OUT}/train_{job['name']}.log"
        logs.append(lp)
        cmd = E1 + ["fit", "--work", WORK, "--name", job["name"], "--out", out,
                    "--device", f"cuda:{g}" if torch.cuda.is_available() else "cpu",
                    *job["args"].replace("@splits", HOLD).split()]
        rcs[job["name"]] = subprocess.call(cmd, env=env, stdout=open(lp, "w"), stderr=subprocess.STDOUT)


def flush_logs(seen):
    for lp in list(logs):
        with open(lp) as f:
            lines = f.readlines()
        for line in lines[seen.get(lp, 0):]:
            print(os.path.basename(lp), line.rstrip(), flush=True)
        seen[lp] = len(lines)


threads = [threading.Thread(target=run_gpu, args=(g, [job for j, job in enumerate(JOBS) if j % ngpu == g]))
           for g in range(ngpu)]
for t in threads:
    t.start()
seen = {}
while any(t.is_alive() for t in threads):
    time.sleep(30)
    flush_logs(seen)
flush_logs(seen)
log("коды возврата:", rcs, "| файлы:", sorted(glob.glob(f"{OUT}/*/*")))

# продукты: fpnet_<name>.pt (все фолды) или holdout_<name>.pt (с отложенными) — ровно один на задание
products = {}
for job in JOBS:
    ps = glob.glob(f"{OUT}/{job['name']}/fpnet_{job['name']}.pt") + glob.glob(f"{OUT}/{job['name']}/holdout_{job['name']}.pt")
    if rcs.get(job["name"]) == 0:
        assert len(ps) == 1, (job["name"], ps)
        products[job["name"]] = ps[0]
check_rc = (subprocess.call(E1 + ["check", *(["--strict"] if STRICT else []), *products.values()], env=env)
            if products else (1 if JOBS else 0))
# продукты подключённых выходов прошлых кернелов (только для parity): <имя>/fpnet_<имя>.pt или holdout_<имя>.pt —
# так не путаются с fpnet_0.pt / fpnet_full1.pt ahmedberatozer
ext = {}
for p in sorted(glob.glob(f"{INPUT}/**/fpnet_*.pt", recursive=True) + glob.glob(f"{INPUT}/**/holdout_*.pt", recursive=True)):
    n = os.path.basename(p)[:-3].split("_", 1)[1]
    if os.path.basename(os.path.dirname(p)) == n and n not in products and n not in ("full1", "A", "AB", "S01"):
        ext.setdefault(n, p)
if ext:
    log("продукты прошлых кернелов (для parity):", ext)

# e1_split.parquet: фолды IK14, структуры сплитов (не видел H), структуры выбора чекпойнта (val_<name>)
if JOBS:
    sp = pd.read_parquet(f"{WORK}/split_keys.parquet")
    sp["split_holdout"] = sp["key"].astype(str).isin(hkeys)
    for job in JOBS:
        vp = f"{OUT}/{job['name']}/val_{job['name']}.parquet"
        if os.path.exists(vp):
            sp[f"val_{job['name']}"] = sp["sid"].isin(set(pd.read_parquet(vp)["sid"]))
    sp.to_parquet(f"{OUT}/e1_split.parquet", index=False)

parity_rc = None
if PARITY and (products or ext):
    ans = f"{TMP}/e1_pseudo_answers.csv"
    pd.DataFrame(ANSWERS, columns=ANSWER_COLS).to_csv(ans, index=False)

    def ref(name, prefer):
        ps = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True), key=lambda p: (prefer not in p, len(p)))
        return ps[0] if ps else None

    full1, a, b = ref("fpnet_full1.pt", "fpnet-full1"), ref("fpnet_0.pt", "v3-models"), ref("fpnet_1.pt", "v3-models")
    ours = {**ext, **products}
    banks = [f"{n}={p}" for n, p in ours.items()]
    gates = [f"{n}=full1,A" for n in ours]
    if "S0" in ours and "S1" in ours:              # пара плана B pc_runner против пары A+B
        banks.append(f"S01={ours['S0']},{ours['S1']}")
        gates.append("S01=AB")
    for n, ps in (("full1", [full1]), ("A", [a]), ("AB", [a, b])):
        if all(ps):
            banks.append(f"{n}={','.join(ps)}")
        else:
            log(f"ВНИМАНИЕ: эталона {n} нет во входах")
    cmd = E1 + ["parity", "--test", pseudo[0], "--answers", ans, "--pool", pool[0], "--out", f"{OUT}/e1_parity.json"]
    for x in banks:
        cmd += ["--bank", x]
    for x in gates:
        cmd += ["--gate", x]
    parity_rc = subprocess.call(cmd, env=env)

# договор: одинаковые шаги у всех заданий (без --allow-cut план не урезается), без аварийной остановки;
# у вариантов перебора (--allow-cut) план урезан под бюджет, остановка у самого конца плана допустима
results = {n: json.load(open(p[:-3] + ".json")) for n, p in products.items()}
contract = {n: dict(step=r["step"], steps_planned=r["steps_planned"], cut=r["cut"], stopped_early=r["stopped_early"])
            for n, r in results.items()}
summary = dict(jobs=JOBS, rcs=rcs, products=products, external=ext, check_rc=check_rc, parity_rc=parity_rc, contract=contract,
               n_split_holdout_keys=len(hkeys), seconds=round(time.time() - T0))
if PARITY and os.path.exists(f"{OUT}/e1_parity.json"):
    summary["parity_gate"] = {k: v["ok"] for k, v in json.load(open(f"{OUT}/e1_parity.json"))["gate"].items()}
json.dump(summary, open(f"{OUT}/e1_run.json", "w"), indent=1, ensure_ascii=False)
log("итог:", json.dumps(summary, ensure_ascii=False))
assert len(rcs) == len(JOBS) and all(r == 0 for r in rcs.values()), rcs
assert check_rc == 0, "check --strict не прошёл"
for n, c in contract.items():
    if not results[n]["recipe"]["allow_cut"]:
        assert not c["stopped_early"], f"{n}: остановка по времени на шаге {c['step']} — косинус не завершён"
        assert c["step"] == c["steps_planned"], f"{n}: шаг {c['step']} ≠ план {c['steps_planned']}"
assert not PARITY or parity_rc == 0, f"parity не отработал (код {parity_rc})"
log(f"готово: {products}")
'''


def make_jobs(models: list[str], jobs_json: str | None, base: str, excl_splits: bool = True) -> list[dict]:
    """Задания {name, args}: пресеты --models или свои --jobs; общие аргументы base — первыми (задание перекрывает).
    Заданиям-пресетам EXCL_PRESETS (H) добавляется --exclude-keys @splits (структуры наших сплитов), если в их
    аргументах нет своего --exclude-keys."""
    raw = json.loads(jobs_json) if jobs_json else [{"name": m} for m in models]
    names = [j["name"] for j in raw]
    assert len(set(names)) == len(names), f"имена заданий повторяются: {names}"
    jobs = []
    for j in raw:
        args = f"{base} {j.get('args', '')}".strip()
        if excl_splits and j["name"] in EXCL_PRESETS and "--exclude-keys" not in args:
            args = f"{args} {EXCL_SPLITS}".strip()
        jobs.append({"name": j["name"], "args": args})
    return jobs


def session_hours(jobs: list[dict], n_gpu: int = N_GPU) -> float:
    """Длительность сессии: задания карты идут друг за другом (задание i — карта i % n_gpu), --hours каждого — предел."""
    from casmi.e1.train import build_parser

    per = [0.0] * n_gpu
    for i, j in enumerate(jobs):
        a = build_parser().parse_args(["fit", "--work", "w", "--name", j["name"], "--out", "o",
                                       *j["args"].replace("@splits", "keys.txt").split()])
        assert a.hours > 0, f"{j['name']}: --hours 0 (без предела) — сессия Kaggle 12 ч"
        per[i % n_gpu] += a.hours
    return max(per) + OVERHEAD_H


def write_code(root: Path, user: str, slug: str) -> Path:
    """Датасет кода обучения: casmi/__init__.py, casmi/fpnet.py (fold_of), casmi/tracking.py (W&B), casmi/e1 — и
    ничего больше."""
    src = config.PROJECT_ROOT / "src" / "casmi"
    code = root / "e1fpnet_code"
    shutil.rmtree(code, ignore_errors=True)
    (code / "casmi").mkdir(parents=True)
    for f in ("__init__.py", "fpnet.py", "tracking.py"):
        shutil.copy2(src / f, code / "casmi" / f)
    shutil.copytree(src / "e1", code / "casmi" / "e1", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert (code / "casmi" / "e1" / "LICENSE-MIT-ahmedberatozer.txt").exists()
    assert not (code / "casmi" / "pipeline.py").exists()
    (code / "dataset-metadata.json").write_text(json.dumps({
        "title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}],
        "description": "CASMI 2026: FPNet training code (casmi/e1: our loop, split and parity check) on the architecture "
                       "and data loader of Ahmed Berat Özer's casmi package (MIT, see casmi/e1/LICENSE-MIT-ahmedberatozer.txt); "
                       "casmi/fpnet.py provides our IK14 folds."},
        indent=1, ensure_ascii=False))
    return code


def load_answers(path: str | None) -> list[tuple]:
    p = Path(path or os.environ.get("CASMI_PSEUDO_ANSWERS") or config.artifacts_dir() / "pseudo" / "answers.csv")
    if not p.exists():
        raise SystemExit(f"нет {p}: передай --answers (answers.csv из scripts/build_pseudotest.py) или --no-parity")
    a = pd.read_csv(p)
    miss = set(ANSWER_COLS) - set(a.columns)
    assert not miss, f"в {p} нет колонок {miss}"
    a = a[ANSWER_COLS].astype(object).where(a[ANSWER_COLS].notna(), None)
    return [tuple(r) for r in a.itertuples(index=False, name=None)]


def wandb_group(slug: str) -> str:
    """Группа W&B кернела: casmi-e1fpnet-<x> → e1fpnet-<x> (как e1_specs в scripts/wandb_backfill.py)."""
    return "e1fpnet-" + (slug.removeprefix("casmi-").removeprefix("e1fpnet-") or slug)


def write_kernel(root: Path, user: str, slug: str, code_slug: str, jobs: list[dict], prepare_args: list[str],
                 docker_image: str | None, pool_dataset: str = POOL_DATASET, splits: list[str] = SPLITS,
                 split_kernel: str = SPLIT_KERNEL, answers: list[tuple] | None = None,
                 with_kernels: tuple[str, ...] = (), wandb: str | None = None) -> Path:
    kernel = root / slug
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    parity = answers is not None
    run = RUN
    for tok, val in [("__JOBS__", repr(jobs)), ("__PREPARE_ARGS__", repr(prepare_args)), ("__SPLITS__", repr(splits)),
                     ("__PARITY__", repr(parity)), ("__ANSWER_COLS__", repr(ANSWER_COLS)),
                     ("__ANSWERS__", repr(answers or [])), ("__WANDB__", repr(wandb or None)),
                     ("__WANDB_GROUP__", repr(wandb_group(slug)))]:
        assert run.count(tok) == 1, tok
        run = run.replace(tok, val)
    compile(run, "run.py", "exec")
    (kernel / "run.py").write_text(run)
    need_splits = any("@splits" in j["args"] for j in jobs)
    datasets = [f"{user}/{code_slug}", pool_dataset]
    kernels = []
    if need_splits:
        datasets.append(f"{user}/{SPLIT_DATASET}")
        if "enveda" in splits and split_kernel:
            kernels.append(f"{user}/{split_kernel}")
    if parity:
        datasets += [f"{user}/{d}" for d in PARITY_OWN] + PARITY_REFS
    kernels += [k if "/" in k else f"{user}/{k}" for k in with_kernels]
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets,
            "competition_sources": [COMPETITION], "kernel_sources": kernels, "model_sources": []}
    if docker_image:
        meta["docker_image"] = docker_image
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return kernel


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--code", action="store_true", help="папка датасета кода artifacts/kaggle/e1fpnet_code")
    ap.add_argument("--code-slug", default="casmi-e1fpnet-code")
    ap.add_argument("--pool-dataset", default=POOL_DATASET)
    ap.add_argument("--slug", default=None, help="кернел обучения (папка artifacts/kaggle/<slug>)")
    ap.add_argument("--models", nargs="+", default=["H", "S0"], help="пресеты casmi.e1.train: H, S0, S1")
    ap.add_argument("--jobs", default=None, help='JSON [{"name": "H", "args": "..."}, …] вместо --models')
    ap.add_argument("--sweep", action="store_true",
                    help="перебор рецепта (τ √nbits/4 и 1 × w-bce 0.02 и 0) вариантами H одного бюджета --sweep-hours")
    ap.add_argument("--sweep-hours", type=float, default=1.25, help="бюджет варианта перебора (план урезается под него)")
    ap.add_argument("--steps", type=int, default=120000, help="шагов на модель (одинаково у H, S0, S1)")
    ap.add_argument("--hours", type=float, default=10.5, help="аварийный предел времени на модель (шаги не урезаются)")
    ap.add_argument("--extra", default="", help="общие доп. аргументы fit (строкой)")
    ap.add_argument("--dev", action="store_true", help="проверка кода: 2 группы строк train, 400 шагов, ~30 мин")
    ap.add_argument("--splits", nargs="*", default=SPLITS, help="сплиты для @splits (их структуры H не видит)")
    ap.add_argument("--split-kernel", default=SPLIT_KERNEL, help="кернел с art/splits/enveda.parquet ('' — без него)")
    ap.add_argument("--no-exclude-splits", action="store_true", help="H без --exclude-keys @splits")
    ap.add_argument("--no-parity", action="store_true", help="без проверки паритета на псевдотесте")
    ap.add_argument("--with-kernel", action="append", default=[],
                    help="выход прошлого кернела (kernel_sources): его <имя>/fpnet_<имя>.pt идут в parity (S0 к S1 → S01)")
    ap.add_argument("--parity-only", action="store_true", help="без обучения: parity по продуктам --with-kernel")
    ap.add_argument("--answers", default=None,
                    help="answers.csv псевдотеста; по умолчанию $CASMI_PSEUDO_ANSWERS, затем artifacts/pseudo/answers.csv")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ Kaggle ('' — образ по умолчанию)")
    ap.add_argument("--root", default=None, help="куда писать папки (по умолчанию artifacts/kaggle)")
    ap.add_argument("--wandb", default="casmi26",
                    help="проект W&B процессов fit / parity (offline в /kaggle/working/wandb; '' — без W&B)")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    if args.code:
        code = write_code(root, args.user, args.code_slug)
        print(f"код: {code}  →  kaggle datasets create -p {code} --dir-mode zip  (далее datasets version)")
    if args.slug:
        if args.parity_only:
            assert args.with_kernel and not args.no_parity, "--parity-only: нужны --with-kernel и parity"
            jobs_json = "[]"
            base = ""
        elif args.sweep:
            assert not args.jobs, "--sweep и --jobs вместе не задаются"
            base = DEV_ARGS if args.dev else f"--steps {args.steps} --hours {args.sweep_hours}"
            jobs_json = json.dumps([{"name": n, "args": f"{SWEEP_BASE} {a}".strip()} for n, a in SWEEP])
        else:
            base = DEV_ARGS if args.dev else f"--steps {args.steps} --hours {args.hours}"
            jobs_json = args.jobs
        jobs = make_jobs(args.models, jobs_json, f"{base} {args.extra}".strip(), not args.no_exclude_splits)
        assert jobs or args.parity_only, "нет заданий"
        if not args.splits:
            assert not any("@splits" in j["args"] for j in jobs), "@splits без --splits"
        hours = session_hours(jobs)
        assert hours <= SESSION_H, (f"задания карты займут до {hours:.1f} ч (> {SESSION_H} ч сессии Kaggle): раздели их "
                                    f"по кернелам или уменьши --hours")
        answers = None if args.no_parity else load_answers(args.answers)
        kernel = write_kernel(root, args.user, args.slug, args.code_slug, jobs, DEV_PREPARE if args.dev else [],
                              args.docker_image or None, args.pool_dataset, args.splits, args.split_kernel, answers,
                              tuple(args.with_kernel), args.wandb)
        print(f"кернел: {kernel}; задания {jobs}; сессия до {hours:.1f} ч"
              f"{'' if answers is None else f'; parity: {len(answers)} ответов псевдотеста'}"
              f"  →  kaggle kernels push -p {kernel}")


if __name__ == "__main__":
    main()
