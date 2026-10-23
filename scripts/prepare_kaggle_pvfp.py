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
  --stage data --banks KERNEL → artifacts/kaggle/pvfp_data_ob: <user>/casmi-pvfp-data-ob (E2-BANKS) — то же, но COCONUT и
                  fp_bits — из выхода нашего кернела банков KERNEL (scripts/prepare_kaggle_banks.py, по умолчанию
                  <user>/KERNEL), без prvsiyan/coconut-casmi26-candidates; ChEBI / LIPID MAPS в пул не идут (их добавляют
                  строки e2rows); до сборки — sha256 файлов банков = манифесту, после — сверка info.json с манифестом,
                  справка pvfp/e2banks_ref.json: banks_key (scripts/e2banks_key.py — sha256 файлов банков и nbits; его
                  сверяют шарды e2rows) и sha256 манифеста (только для сведения).
                  Новый слаг: casmi-pvfp-data не перезаписывается (его выход — вход прежних кернелов).
  --stage train → artifacts/kaggle/pvfp_train: GPU-кернел <user>/casmi-pvfp-train (T4×2, ~2 ч): single (merge_p 0)
                  и merged (merge_p 0.6) параллельно, по модели на карту → /kaggle/working/fp_single_ours.pt,
                  fp_merged_ours.pt (без состояния оптимизатора), логи *.log, pvfp_summary.json (hardneg-top1 и критерий
                  WP8: ≥ 0.43 single / ≥ 0.47 merged). Вход — выход кернела данных (kernel_sources).
  --stage train --holdout-fold K → artifacts/kaggle/pvfp_hold<K>: <user>/casmi-pvfp-hold<K>, модели
                  fp_single_ours_h<K>.pt / fp_merged_ours_h<K>.pt без структур фолда IK14 K (маска is_val_f<K>) — для
                  строк ранкера WP8b. Отдельный кернел: glob движка fp_*.pt не должен видеть их рядом с полными.
  --stage train --long [--holdout-fold K] → artifacts/kaggle/pvfp_long[_hold<K>]: <user>/casmi-pvfp-long[-hold<K>]
                  (T4×2, ~10–11 ч в одной сессии): то же обучение, но косинусное расписание pv_fpmodel пройдено
                  целиком — --steps = plan_steps(--hours 10.5) по замеру скорости (SEC_PER_STEP, VAL_SEC; --speed-log —
                  заново по логам моделей), --max_minutes 660 — жёсткий стоп до 12-часового обрыва сессии Kaggle;
                  одно расписание у полной и holdout-пары (строки WP8b на holdout-моделях ↔ полные модели на
                  инференсе). Файлы fp_single_long[_h<K>].pt / fp_merged_long[_h<K>].pt в формате fp_*_ours.pt;
                  лучший на сейчас чекпойнт выгружается в вывод и по ходу — под именем interim_fp_*.pt (meta.interim),
                  которое не ловят glob'ы потребителей fp_*.pt / fp_*_h<K>.pt: страховка от обрыва контейнера, в дело —
                  только переименованием вручную; после итогового экспорта удаляется. Кернел требует по GPU на модель
                  (CFG.min_gpus): на одной карте модели пошли бы друг за другом и не уложились бы в 12 ч сессии.

  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage data
  kaggle kernels push -p artifacts/kaggle/pvfp_data                    # дождаться COMPLETE
  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage data --banks casmi-e2banks   # → pvfp_data_ob
  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage train [--minutes 110] [--extra "--steps 40000"]
  kaggle kernels push -p artifacts/kaggle/pvfp_train
  kaggle kernels output <user>/casmi-pvfp-train -p <папка>           # fp_*_ours.pt ~150 МБ каждая
  python scripts/prepare_kaggle_pvfp.py --user kratosyan --stage train --long [--holdout-fold 0]   # docs/team-gpu.md
Проверка кода без GPU: tests/test_pv_fpdata.py запускает оба run.py на синтетике (PVFP_INPUT/PVFP_WORKING/PVFP_TMP,
PVFP_CPU_OK=1).
W&B: процессы обучения получают CASMI_WANDB=<--wandb>, CASMI_WANDB_GROUP=pvfp, WANDB_MODE=offline, WANDB_DIR=/kaggle/working
(casmi.pv_fpmodel пишет шаги, контроль hardneg-top1 и итог; без пакета wandb в образе — ничего); прогоны — в
/kaggle/working/wandb, выгрузка: scripts/wandb_sync.py <user>/<slug>. --wandb '' — без W&B.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import build_e2_banks as EB
import e2banks_key as BK
from casmi import config

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCO_DS = "prvsiyan/coconut-casmi26-candidates"
BIO_DS = "prvsiyan/chebi-lipidmaps-casmi26"
BANKS_DATA_SLUG = "casmi-pvfp-data-ob"     # --banks: данные на наших банках Engine 2 (E2-BANKS) — отдельный кернел
RDKIT_DS = "metric/rdkit-2026-3-3-wheel"   # запасное колесо RDKit 2026.3.3 (его ставит E006 на этом же образе)
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
# критерий WP8 (docs/compliance-2026-10-15.md): уровень повторного обучения megayak
MODELS = {"single": dict(merge_p=0.0, crit=0.43), "merged": dict(merge_p=0.6, crit=0.47)}
RECIPE = "prvsiyan TRAIN_SCRIPT_SRC (analog-propagation-casmi-2026-baseline, Apache-2.0) via casmi.pv_fpmodel"
DEFAULT_STEPS, VAL_EVERY = 80000, 2000      # --steps / --val_every pv_fpmodel по умолчанию (рецепт prvsiyan)
# Скорость на Kaggle 2×T4, обе модели параллельно (по карте на модель, 4 CPU; bs 256, d 512 × 6 слоёв, K 63) —
# speed_from_log по логам моделей: casmi-pvfp-train (kratosyan, 16.10) single 0.365 / merged 0.393 с/шаг, контроль
# 3.7 / 3.9 с; casmi-pvfp-hold0 (kartu72, 17.10) 0.402 / 0.395 с/шаг, 4.1 / 3.8 с. Машины Kaggle различаются на ~10% —
# план по худшему замеру, одно расписание на обе модели и на полную/holdout-пару; запас — в стопе LONG_MINUTES.
SEC_PER_STEP, VAL_SEC = 0.4025, 4.2
LONG_HOURS = 10.5             # --long: длина расписания, ч (шаги + контроли по замеру)
LONG_MINUTES = 660.0          # --long: --max_minutes — стоп цикла обучения; + загрузка ~2 мин и экспорт < 12 ч сессии
KAGGLE_MAX_MINUTES = 690.0    # потолок --minutes: на 12 ч Kaggle обрывает сессию, вывод может не сохраниться
_STEP_LINE = re.compile(r"(?m)^step (\d+) bce \S+ ctr \S+ top1 \S+ lr \S+ (\d+(?:\.\d+)?)s \d+ spec/s\s*$")
_VAL_LINE = re.compile(r"(?m)^\s*VAL step (\d+) ")


def speed_from_log(text: str) -> dict:
    """Лог модели pv_fpmodel (<модель>.log: «step N … <с>s … spec/s» раз в 200 шагов, «VAL step N …») → скорость:
    sec_per_step — по окнам без контроля (сумма времени / сумма шагов: округление до секунды гасится), val_sec — лишнее
    время окон с контролем на один контроль. Окно от шага 0 (прогрев) не берётся."""
    pts = [(int(s), float(e)) for s, e in _STEP_LINE.findall(text)]
    vals = [int(v) for v in _VAL_LINE.findall(text)]
    dt = ds = 0.0
    vwin = []
    for (s0, e0), (s1, e1) in zip(pts, pts[1:]):
        if s0 == 0:
            continue
        nv = sum(s0 <= v < s1 for v in vals)
        if nv:
            vwin.append((s1 - s0, e1 - e0, nv))
        else:
            dt, ds = dt + e1 - e0, ds + s1 - s0
    if not ds:
        raise ValueError("в логе нет двух соседних строк «step N … s» без контроля между ними")
    sps = dt / ds
    nv = sum(w[2] for w in vwin)
    return dict(sec_per_step=sps, val_sec=(sum(t - s * sps for s, t, _ in vwin) / nv) if nv else 0.0,
                last_step=pts[-1][0], n_windows=len(pts) - 1, n_val=len(vals))


def plan_steps(hours: float, sec_per_step: float = SEC_PER_STEP, val_sec: float = VAL_SEC,
               val_every: int = VAL_EVERY) -> int:
    """Длина косинусного расписания под бюджет: наибольшее кратное val_every число шагов, у которого шаги × с/шаг +
    контроли (каждые val_every шагов, последний — на последнем шаге) укладываются в hours."""
    block = val_every * sec_per_step + val_sec
    return max(1, int(hours * 3600 // block)) * val_every


def plan_hours(steps: int, sec_per_step: float = SEC_PER_STEP, val_sec: float = VAL_SEC,
               val_every: int = VAL_EVERY) -> float:
    """Ожидаемая длительность цикла обучения из steps шагов, ч."""
    return (steps * sec_per_step + steps // val_every * val_sec) / 3600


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

# E2-BANKS (--banks): до DATA_BODY — сторонних банков во входах нет, COCONUT и fp_bits — только из выхода кернела
# банков, sha256 файлов банков = манифесту; после — info.json сверяется с манифестом банков, справка e2banks_ref.json
# (её banks_key сверяют шарды e2rows). banks_key — e2banks_key (BK.BANKS_KEY_SRC, тот же текст в шардах и ячейке
# E2-BANKS ноутбука)
BANKS_DATA_HEAD = r'''
import hashlib


def _sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

''' + BK.BANKS_KEY_SRC + r'''

# E2-BANKS: COCONUT и fp_bits — только из выхода нашего кернела банков; сторонних банков во входах нет
_third = sorted({h for s in CFG["banks_dropped"] for pat in ("{i}/{s}", "{i}/*/{s}", "{i}/*/*/{s}")
                 for h in glob.glob(pat.format(i=INPUT, s=s)) if os.path.isdir(h)})
assert not _third, f"подключены сторонние банки Engine 2: {_third}"
_man = glob.glob(f"{INPUT}/**/{CFG['banks_manifest']}", recursive=True)
assert len(_man) == 1, f"манифест банков: {_man}"
BANKS = os.path.dirname(_man[0])
assert CFG["banks"].split("/")[1] in BANKS.split(os.sep), (BANKS, CFG["banks"])
_h = sorted(glob.glob(f"{INPUT}/**/coco_fp.npy", recursive=True))
assert _h == [os.path.join(BANKS, "coco_fp.npy")], f"coco_fp.npy во входах: {_h}"
# ключ банков — по sha256 файлов и nbits (изменчивые поля манифеста в него не входят); файлы = манифесту — до сборки
_m = json.load(open(_man[0]))
BANKS_KEY = e2banks_key(_m)
_bad = [f for f, r in _m["files"].items() if _sha256f(os.path.join(BANKS, f)) != r["sha256"]]
assert not _bad, f"sha256 банков ≠ манифесту: {_bad}"
log(f"банки Engine 2: {BANKS}, banks_key {BANKS_KEY}")
'''
BANKS_DATA_TAIL = r'''
_info = json.load(open(os.path.join(out, "info.json")))
assert (_info["pool_coconut"] == _m["coco"]["rows"] and _info["pool_bio"] == 0 and _info["nbits"] == _m["nbits"]
        and _info["pool_train_fp"] == _m["train"]["valid_structures"]), \
    ("pvfp ≠ банкам", {k: _info.get(k) for k in ("pool", "pool_coconut", "pool_bio", "pool_train_fp", "nbits")})
# справка для шардов e2rows: сверяют banks_key; manifest_sha256 — только для сведения (меняется при перезапуске банков)
_ref = dict(kernel=CFG["banks"], dir=BANKS, banks_key=BANKS_KEY, manifest_sha256=_sha256f(_man[0]),
            coco_rows=_m["coco"]["rows"], nbits=_m["nbits"], pool=_info["pool"], pool_train_fp=_info["pool_train_fp"])
with open(os.path.join(out, "e2banks_ref.json"), "w") as f:
    json.dump(_ref, f, indent=1)
log(f"e2banks_ref.json: {_ref}")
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

# Промежуточный экспорт (CFG["interim"], по умолчанию у --long): часть TRAIN_BODY, отдельной строкой — для теста
# (tests/test_pv_fpdata.py исполняет её с подставными JOBS/RAW/WORK). Нужны: os, JOBS, RAW, WORK, CFG, DATA, pvm, log.
INTERIM_SRC = r'''
_isig, _idone = {}, {}


def interim_path(name):
    return os.path.join(WORK, f"interim_{name}.pt")


def interim():
    """Лучший на сейчас чекпойнт модели → файл для инференса в вывод под именем interim_<модель>.pt (meta.interim):
    страховка длинного прогона от обрыва контейнера. Имя не попадает под glob'ы fp_*.pt / fp_*_h<K>.pt — недообученная
    модель не подключится молча, в дело — только переименованием вручную; итоговый экспорт его удаляет. Обучение пишет
    чекпойнт не атомарно — экспорт, только когда (mtime, размер) не изменились за целый тик; файл вывода подменяется
    атомарно (os.replace). Сбой не роняет кернел, повтор — после следующего сохранения."""
    for job in JOBS:
        name = job["name"]
        raw = os.path.join(RAW, f"{name}.pt")
        try:
            st = os.stat(raw)
        except OSError:
            continue
        sig = (st.st_mtime_ns, st.st_size)
        if _isig.get(name) != sig:          # новый или ещё пишется — ждём тик
            _isig[name] = sig
            continue
        if _idone.get(name) == sig:
            continue
        _idone[name] = sig
        tmp = os.path.join(WORK, f".interim_{name}.pt.tmp")
        try:
            ck = pvm.export_checkpoint(raw, tmp, recipe=CFG["recipe"], name=name, args=" ".join(job["args"]),
                                       data=DATA, interim=True)
            os.replace(tmp, interim_path(name))
            log(f"промежуточный interim_{name}.pt: шаг {int(ck['step'])}")
        except Exception as e:  # noqa: BLE001 — страховка не должна ронять обучение
            log(f"промежуточный экспорт {name} не удался: {e!r}")
            if os.path.exists(tmp):
                os.remove(tmp)
'''

# Итог расписания модели по её логу: часть TRAIN_BODY, отдельной строкой — для теста. Нужен re.
SCHEDULE_SRC = r'''

def arg_of(args, key, default):
    """Последнее значение ключа в списке аргументов (как у argparse: позднее перекрывает раннее; сборщик приводит
    --key=value к двум токенам)."""
    v = default
    for a, b in zip(args, args[1:]):
        if a == key:
            v = b
    return v


def schedule(text, steps):
    """Лог модели pv_fpmodel → (пройдено шагов, расписание пройдено целиком, стоп по --max_minutes). Целиком — по
    самому логу: цикл дошёл до «done.» без «time budget reached» (строки «step N» / «VAL step N» идут лишь раз в 200 /
    val_every шагов, по ним конец расписания не кратного им --steps не виден) или строка уже после шага steps - 1
    (стоп по времени на последнем шаге). Иначе пройдено — по последней такой строке (после шага N — N + 1)."""
    budget = "time budget reached" in text
    seen = [int(s) + 1 for s in re.findall(r"(?m)^step (\d+) ", text)]
    seen += [int(s) + 1 for s in re.findall(r"(?m)^\s*VAL step (\d+) ", text)]
    last = max(seen, default=0)
    complete = last >= steps or (bool(re.search(r"(?m)^done\. ", text)) and not budget)
    return (steps if complete else last), complete, budget
'''

TRAIN_BODY = r'''
import re
RAW = os.path.join(os.environ.get("PVFP_TMP", "/tmp"), "pvfp_raw")   # чекпойнты с оптимизатором — не в выход
os.makedirs(RAW, exist_ok=True)
sys.path.insert(0, CODE)
import torch
from casmi import pv_fpmodel as pvm

ngpu = torch.cuda.device_count()
log(f"gpu: {[torch.cuda.get_device_name(i) for i in range(ngpu)]} | cpu {os.cpu_count()} | torch {torch.__version__}")
assert ngpu or os.environ.get("PVFP_CPU_OK") == "1", "нет GPU: обучение на CPU не запускаем"
# по карте на модель (CFG.min_gpus; у --long — обе): на одной карте модели идут друг за другом и не укладываются в 12 ч
assert ngpu >= CFG.get("min_gpus", 0) or os.environ.get("PVFP_CPU_OK") == "1", (
    f"GPU {ngpu} < {CFG.get('min_gpus')}: нужен Accelerator GPU T4 ×2 — модели обучаются параллельно, по карте на "
    "модель; на одной карте они пойдут друг за другом и не уложатся в 12 ч сессии Kaggle")
spec = sorted(glob.glob(f"{INPUT}/**/ds/spec.npz", recursive=True), key=len)
assert spec, "нет ds/spec.npz: подключите выход кернела данных (casmi-pvfp-data)"
spec = spec[0]
root = os.path.dirname(os.path.dirname(spec))
ipath = os.path.join(root, "info.json")
info = json.load(open(ipath)) if os.path.exists(ipath) else {}
DATA = {k: info.get(k) for k in ("spectra", "structures", "val_structures", "pool", "nbits", "cap")}   # → meta.data
log(f"данные {root}: {info}")
if CFG.get("plan"):
    log(f"расписание: {CFG['plan']}")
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

''' + INTERIM_SRC + r'''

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
    if CFG.get("interim"):
        interim()
for t in threads:
    t.join()
tail()
''' + SCHEDULE_SRC + r'''

summary = {}
for job in JOBS:
    name = job["name"]
    lp, raw, dst = os.path.join(WORK, f"{name}.log"), os.path.join(RAW, f"{name}.pt"), os.path.join(WORK, f"{name}.pt")
    text = open(lp).read() if os.path.exists(lp) else ""
    hist, best = pvm.val_history(text), pvm.best_from_log(text)   # best: (шаг чекпойнта, hardneg-top1)
    rec = dict(rc=rcs.get(name), args=job["args"], criterion=job["crit"], n_val=len(hist),
               best_step=best[0] if best else None, best_hardneg_top1=best[1] if best else None,
               history=[[h[0] + 1, h[2]] for h in hist], file=None)
    steps = int(arg_of(job["args"], "--steps", CFG["default_steps"]))
    done, complete, budget = schedule(text, steps)
    rec.update(steps=steps, steps_done=done, schedule_complete=complete, time_budget_reached=budget)
    if os.path.exists(raw):
        ck = pvm.export_checkpoint(raw, dst, recipe=CFG["recipe"], name=name, args=" ".join(job["args"]),
                                   best_hardneg_top1=rec["best_hardneg_top1"], criterion=job["crit"], data=DATA)
        rec.update(file=os.path.basename(dst), saved_step=int(ck["step"]), size_mb=round(os.path.getsize(dst) / 1e6, 1),
                   has_opt="opt" in torch.load(dst, map_location="cpu", weights_only=False))
        if os.path.exists(interim_path(name)):   # итог записан — страховка больше не нужна
            os.remove(interim_path(name))
    rec["passed"] = bool(best is not None and best[1] >= job["crit"])
    summary[name] = rec
    top = "—" if best is None else f"{best[1]:.3f} (шаг {best[0]})"
    log(f"ИТОГ {name}: hardneg-top1 {top}, критерий ≥ {job['crit']} → {'PASS' if rec['passed'] else 'FAIL'}; "
        f"файл {rec['file']}")
    log(f"РАСПИСАНИЕ {name}: пройдено {done} из {steps} шагов ({'полностью' if complete else 'НЕ полностью'}); "
        f"стоп по --max_minutes: {'да' if budget else 'нет'}")
for p in glob.glob(os.path.join(WORK, ".*.pt.tmp")):   # недописанный промежуточный экспорт
    os.remove(p)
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


def split_extra(extra: str) -> list[str]:
    """--extra → токены аргументов pv_fpmodel: «--key=value» → «--key value» (план, CFG.plan и итог читают --steps
    по токенам). Сокращение --steps (argparse pv_fpmodel принял бы «--step 9») — отказ: план бы его не увидел."""
    out = []
    for t in extra.split():
        if t.startswith("--") and "=" in t:
            out += t.split("=", 1)
        else:
            out.append(t)
    bad = [t for t in out if t != "--steps" and len(t) > 3 and "--steps".startswith(t)]
    if bad:
        raise SystemExit(f"--extra: сокращение {bad[0]} — пишите --steps целиком")
    return out


def train_jobs(models: list[str], minutes: float, holdout_fold: int | None, extra: str, *, tag: str = "ours",
               steps: int | None = None) -> list[dict]:
    """Задания обучения: имя файла fp_<модель>_<tag>[_h<K>] (в имени merged-модели обязательно «merged» — так её узнаёт
    load_fp_models E006; e2rows ищет holdout-пару по fp_*_h<K>.pt). steps — длина косинусного расписания (--steps;
    None — 80 тыс. шагов pv_fpmodel); extra идёт последним и перекрывает всё (argparse: позднее значение выигрывает)."""
    jobs = []
    for m in models:
        sfx = "" if holdout_fold is None else f"_h{holdout_fold}"
        args = ["--merge_p", str(MODELS[m]["merge_p"])] + (["--steps", str(steps)] if steps else [])
        args += ["--max_minutes", str(minutes)]
        if holdout_fold is not None:
            args += ["--val_key", f"is_val_f{holdout_fold}"]
        jobs.append(dict(name=f"fp_{m}_{tag}{sfx}", args=args + split_extra(extra), crit=MODELS[m]["crit"]))
    return jobs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--stage", choices=["data", "train"], required=True)
    ap.add_argument("--root", default=None, help="куда класть папки кернелов (по умолчанию artifacts/kaggle)")
    ap.add_argument("--data-slug", default="casmi-pvfp-data", help="кернел данных (вход кернела обучения)")
    ap.add_argument("--base-kernel", default="casmi-train-base", help="кернел с art/splits/enveda.parquet")
    ap.add_argument("--slug", default=None,
                    help="slug кернела (по умолчанию casmi-pvfp-data/-train/-hold<K>, "
                         "при --long casmi-pvfp-long[-hold<K>])")
    ap.add_argument("--splits", nargs="+", default=SPLITS, help="data: сплиты, чьи структуры идут в is_val")
    ap.add_argument("--bio", action="store_true", help="data: добавить ChEBI/LIPID MAPS в пул (как пул E006)")
    ap.add_argument("--banks", default=None, metavar="KERNEL",
                    help="data (E2-BANKS): COCONUT и fp_bits — выход нашего кернела банков KERNEL (слаг или "
                         "'<owner>/<слаг>'; scripts/prepare_kaggle_banks.py) вместо prvsiyan; слаг по умолчанию "
                         "casmi-pvfp-data-ob; несовместим с --bio")
    ap.add_argument("--data-extra", default="", help='data: доп. аргументы build_pv_fpdata.py, напр. "--cap 16"')
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), default=["single", "merged"])
    ap.add_argument("--holdout-fold", type=int, default=None, choices=range(4), help="train: holdout-модели фолда")
    ap.add_argument("--long", action="store_true",
                    help=f"train: полное косинусное расписание в одной сессии: --hours {LONG_HOURS}, --minutes "
                         f"{LONG_MINUTES:g}, --tag long, slug casmi-pvfp-long[-hold<K>], промежуточный экспорт")
    ap.add_argument("--minutes", type=float, default=None,
                    help=f"train: стоп цикла обучения модели (--max_minutes; по умолчанию 110, при --long "
                         f"{LONG_MINUTES:g}; не больше {KAGGLE_MAX_MINUTES:g})")
    ap.add_argument("--hours", type=float, default=None,
                    help="train: длина расписания, ч → --steps = plan_steps (по умолчанию при --long "
                         f"{LONG_HOURS}; без --long и --hours — {DEFAULT_STEPS} шагов pv_fpmodel)")
    ap.add_argument("--sec-per-step", type=float, default=SEC_PER_STEP, help="train: с/шаг для плана (замер 2×T4)")
    ap.add_argument("--val-sec", type=float, default=VAL_SEC, help="train: с на контроль hardneg-top1 для плана")
    ap.add_argument("--speed-log", nargs="+", default=None,
                    help="train: логи моделей прошлого прогона (<модель>.log) → с/шаг и цена контроля для плана "
                         "(худшие по логам) вместо --sec-per-step / --val-sec")
    ap.add_argument("--tag", default=None, help="train: файлы fp_<модель>_<tag>[_h<K>].pt (ours; при --long — long)")
    ap.add_argument("--interim", action=argparse.BooleanOptionalAction, default=None,
                    help="train: выгружать лучший на сейчас чекпойнт в вывод по ходу обучения "
                         "(по умолчанию — при --long)")
    ap.add_argument("--extra", default="",
                    help='train: доп. аргументы pv_fpmodel, напр. "--steps 40000" (перекрывают план)')
    ap.add_argument("--tail-every", type=float, default=60, help="train: период вывода логов, с")
    ap.add_argument("--wandb", default="casmi26",
                    help="train: проект W&B (offline в /kaggle/working/wandb; '' — без W&B)")
    args = ap.parse_args(argv)
    if args.banks is not None:
        if args.stage != "data":
            ap.error("--banks — только с --stage data (пул данных FPNet на наших банках Engine 2)")
        if args.bio:
            ap.error("--banks и --bio: пул данных — COCONUT ∪ train; ChEBI / LIPID MAPS (bio_* банка) добавляют строки e2rows")
        if not args.banks or len(args.banks.split("/")) > 2 or not all(args.banks.split("/")):
            ap.error(f"--banks: слаг кернела банков или '<owner>/<слаг>': {args.banks!r}")
        if args.slug == "casmi-pvfp-data":
            ap.error("--banks --slug casmi-pvfp-data: прежний кернел данных не перезаписывается (его выход — вход прежних "
                     f"кернелов); слаг по умолчанию {BANKS_DATA_SLUG}")
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    u = args.user

    if args.stage == "data":
        if args.banks is not None:                       # E2-BANKS: COCONUT и fp_bits — наш кернел банков
            slug = args.slug or BANKS_DATA_SLUG
            ref = args.banks if "/" in args.banks else f"{u}/{args.banks}"
            cfg = dict(splits=args.splits, bio=False, extra=args.data_extra.split(), banks=ref,
                       banks_manifest=EB.MANIFEST, banks_dropped=list(EB.THIRD_PARTY_DIRS))
            doc = ("Данные FPNet prvsiyan (WP8a) на наших банках Engine 2 (E2-BANKS), Kaggle CPU: build_pv_fpdata.py "
                   f"(встроен) → /kaggle/working/pvfp; COCONUT и fp_bits — выход {ref} (scripts/build_e2_banks.py), "
                   "сверка с его манифестом (sha256 файлов) → pvfp/e2banks_ref.json (banks_key: файлы банков и nbits). "
                   "Собран scripts/prepare_kaggle_pvfp.py --stage data --banks.")
            meta = {"id": f"{u}/{slug}", "title": slug, "enable_gpu": False,
                    "dataset_sources": [f"{u}/casmi-static", f"{u}/casmi-gen-data", f"{u}/rdkit-wheel", RDKIT_DS],
                    "competition_sources": [COMPETITION], "kernel_sources": [f"{u}/{args.base_kernel}", ref]}
            assert not set(meta["dataset_sources"]) & set(EB.THIRD_PARTY), meta["dataset_sources"]
            body = BANKS_DATA_HEAD + DATA_BODY + BANKS_DATA_TAIL
        else:
            slug = args.slug or args.data_slug
            cfg = dict(splits=args.splits, bio=args.bio, extra=args.data_extra.split())
            doc = ("Данные FPNet prvsiyan (WP8a), Kaggle CPU: build_pv_fpdata.py (встроен) → /kaggle/working/pvfp. "
                   "Собран scripts/prepare_kaggle_pvfp.py --stage data.")
            meta = {"id": f"{u}/{slug}", "title": slug, "enable_gpu": False,
                    "dataset_sources": [COCO_DS, f"{u}/casmi-static", f"{u}/casmi-gen-data", f"{u}/rdkit-wheel", RDKIT_DS]
                    + ([BIO_DS] if args.bio else []),
                    "competition_sources": [COMPETITION], "kernel_sources": [f"{u}/{args.base_kernel}"]}
            body = DATA_BODY
        kdir = root / slug.removeprefix("casmi-").replace("-", "_")
        _write(kdir, doc, {"SOURCES": _sources(False), "CFG": cfg}, body, meta)
        print(f"кернел данных: {kdir} ({slug}); сплиты {args.splits}, bio {args.bio}, доп. {cfg['extra']}"
              + (f"; банки Engine 2 — {cfg['banks']}" if args.banks is not None else ""))
        return

    hf = args.holdout_fold
    base = "casmi-pvfp-long" if args.long else "casmi-pvfp-train"
    slug = args.slug or (base if hf is None else ("casmi-pvfp-long-hold" if args.long else "casmi-pvfp-hold") + str(hf))
    minutes = args.minutes if args.minutes is not None else (LONG_MINUTES if args.long else 110.0)
    if minutes > KAGGLE_MAX_MINUTES:
        raise SystemExit(f"--minutes {minutes:g} > {KAGGLE_MAX_MINUTES:g}: сессия Kaggle обрывается на 12 ч "
                         "(с загрузкой и экспортом), итоговые файлы не будут записаны")
    sps, vsec = args.sec_per_step, args.val_sec
    if args.speed_log:
        sp = [speed_from_log(Path(p).read_text()) for p in args.speed_log]
        sps, vsec = max(s["sec_per_step"] for s in sp), max(s["val_sec"] for s in sp)
        print("скорость по логам: " + "; ".join(f"{Path(p).name} {s['sec_per_step']:.4f} с/шаг, контроль "
                                                 f"{s['val_sec']:.1f} с" for p, s in zip(args.speed_log, sp)))
    ex = split_extra(args.extra)
    over = [int(b) for a, b in zip(ex, ex[1:]) if a == "--steps"]   # --extra "--steps N" перекрывает план
    ve = ([int(b) for a, b in zip(ex, ex[1:]) if a == "--val_every"] or [VAL_EVERY])[-1]
    hours = args.hours if args.hours is not None else (LONG_HOURS if args.long else None)
    steps = plan_steps(hours, sps, vsec, ve) if hours else None
    eff = over[-1] if over else steps or DEFAULT_STEPS
    plan = dict(steps=eff, val_every=ve, sec_per_step=round(sps, 4), val_sec=round(vsec, 2),
                expected_hours=round(plan_hours(eff, sps, vsec, ve), 2), max_minutes=minutes, budget_hours=hours)
    tag = args.tag or ("long" if args.long else "ours")
    jobs = train_jobs(args.models, minutes, hf, args.extra, tag=tag, steps=steps)
    interim = args.long if args.interim is None else args.interim
    # друг за другом на одной карте (Kaggle P100 / T4 ×1) модели не уложатся в сессию → по карте на модель обязательно
    per_job = min(minutes, plan["expected_hours"] * 60)
    min_gpus = len(jobs) if len(jobs) > 1 and per_job * len(jobs) > KAGGLE_MAX_MINUTES else 0
    cfg = dict(recipe=RECIPE, tail_every=args.tail_every, wandb=args.wandb or None, wandb_group="pvfp",
               default_steps=DEFAULT_STEPS, interim=bool(interim), plan=plan, min_gpus=min_gpus)
    doc = ("Обучение FPNet prvsiyan (WP8a) на Kaggle T4: опубликованный TRAIN_SCRIPT_SRC (casmi.pv_fpmodel, "
           "Apache-2.0, встроен) на наших данных; модели по картам, файлы без оптимизатора. "
           + (f"Полное косинусное расписание: {eff} шагов (~{plan['expected_hours']:.1f} ч на T4 при {sps:.3f} с/шаг), "
              f"стоп по времени {minutes:g} мин, лучший чекпойнт выгружается и по ходу (interim_fp_*.pt). "
              if args.long else "")
           + "Собран scripts/prepare_kaggle_pvfp.py --stage train" + (" --long" if args.long else "")
           + (f" --holdout-fold {hf}" if hf is not None else "") + ".")
    meta = {"id": f"{u}/{slug}", "title": slug, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{u}/{args.data_slug}"]}
    kdir = root / slug.removeprefix("casmi-").replace("-", "_")
    _write(kdir, doc, {"SOURCES": _sources(True), "JOBS": jobs, "CFG": cfg}, TRAIN_BODY, meta)
    print(f"кернел обучения: {kdir} ({slug}); расписание {eff} шагов ≈ {plan['expected_hours']:.2f} ч при "
          f"{sps:.4f} с/шаг + {vsec:.1f} с на контроль, стоп по времени {minutes:g} мин"
          + (f"; нужно GPU ≥ {min_gpus} (по карте на модель)" if min_gpus else "") + "; задания:")
    if plan["expected_hours"] * 60 > minutes:
        print(f"  ВНИМАНИЕ: расписание длиннее стопа ({plan['expected_hours'] * 60:.0f} > {minutes:g} мин) — "
              "косинус не дойдёт до конца")
    for j in jobs:
        print(f"  {j['name']}: {' '.join(j['args'])} (критерий hardneg-top1 ≥ {j['crit']})")


if __name__ == "__main__":
    main()
