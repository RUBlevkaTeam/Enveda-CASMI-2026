"""Kaggle-кернелы WP7 (docs/compliance-2026-10-15.md): шарды симуляции строк ранкера E1-lite и обучение ранкера, CPU.

Публикация (dataset / kernel push) — только по согласию пользователя.
Шард k (папка и slug <prefix>-s<k>, по умолчанию casmi-e1sim-s<k>), входы:
  - <user>/casmi-e1fpnet-code — код: casmi/e1 (перенесённый MIT-код Engine 1: engine, speclib, pool, search, frag,
    derive, ranker; наш casmi.e1.sim и casmi.e1.rank). Датасет собирает prepare_kaggle_e1fpnet.py --code (копирует весь
    src/casmi/e1): после добавления модулей WP7 его версию нужно обновить (kaggle datasets version);
  - ahmedberatozer/casmi26-v2-pool — только данные (пул train ∪ COCONUT, фингерпринты RDKit, массы фрагментов);
  - соревнование (train.parquet — библиотека и сырые пики запросов); <user>/rdkit-wheel (RDKit 2026.3.3, если в образе
    другой: ключи и фингерпринты сгенерированных кандидатов должны совпасть с pool_fp);
  - выход кернела <user>/casmi-e1fpnet-hs0: H/holdout_H.pt (банк — наш FPNet без фолда 0 и наших сплитов),
    H/holdout_H.json (рецепт: сверяется, что фолды симуляции отложены), e1_split.parquet (fold, split_holdout, val_H);
  - для повторного исключения наших сплитов — <user>/casmi-gen-data и выход <user>/casmi-train-base (как у hs0;
    --no-splits — без них, тогда только split_holdout из e1_split.parquet). Ключи псевдотеста (answers.csv) встраиваются.
Шаги: `casmi.e1.sim prepare` (ссылки на пул + кэш спектров, ~15–20 мин) → `casmi.e1.sim run` шарда (работники по числу
ядер, --hours — бюджет: новые запросы не выдаются после него) → проверка sim_s<k>.json. Продукты: rows_s<k>_p*.parquet,
groups_s<k>.parquet, sim_s<k>.json. Рабочая папка — в /tmp: имена pool_meta.parquet и т.п. не попадают в вывод
(find() E006 берёт самый короткий путь).
Ранкер (--ranker / --ranker-only, slug <prefix>-rank → casmi-e1rank): входы — код и выходы всех шардов;
`casmi.e1.rank train` → ranker_e1lite.pkl (+ .json: CV по структурам, ориентиры) → `check`. Образ — GOOD_IMAGE, как у
ноутбука E006: строки моделей LightGBM пишет та же версия, что их читает.
Перебор гиперпараметров ранкера (--ranker-sweep, slug --sweep-slug → casmi-e1rank-sweep, CPU 4 ядра, ≤ 9 ч): входы — код,
выходы шардов и выход текущего ранкера (--sweep-ref-kernel casmi-e1rank: e1rank_oof.parquet — ориентир на тех же
фолдах); `casmi.e1.rank sweep` (сетка по умолчанию num_leaves {31, 63, 127} × min_data_in_leaf {50, 200} × {lr 0.05:
500/1000/1500 раундов, lr 0.03: 1000/2000, +3000 — у лучшего по фазе 1 (num_leaves, min_data_in_leaf)}; выбор по CV MRR
на классах 1+2 в режиме np, ничья (отставание ≤ 0.0005) → проще, не ниже текущего ранкера, если лучшая точка выше него;
оценка без смещения выбора — heldout) → финальный ranker_e1lite_v2.pkl (--sweep-out-name; формат ranker_e1lite.pkl,
4 сида; cv в нём — выбранной точки, смещён выбором, без смещения — sweep.heldout) + e1rank_sweep.json / .csv (таблица:
MRR всего / по классам / по режимам, rec60, раунды, время; лучшая и выбранная точки) + e1rank_sweep_oof.parquet →
`check`. rank.py встраивается в run.py (sha256 сверяется) поверх кода датасета: версию датасета кода ради перебора
обновлять не нужно. Оценка времени по логу casmi-e1rank печатается при сборке: вся сетка по умолчанию ≤ SWEEP_LIMIT_H
(9 ч) вместе с худшим финалом; кернел идёт по фазам (сначала lr 0.05, затем lr 0.03 в порядке результата фазы 1) и
пропускает то, что не укладывается в --budget-hours (8.25 ч; в худшем случае — '+3000' у 127 листьев — один конфиг).
В E006 ранкер перебора подключается так (имя pickle — из E1_RANK_FILES prepare_kaggle_e006.py по --e1-rank-kernel):
  --e1-own --e1-rank-kernel casmi-e1rank-sweep              (или --e1-own casmi-e1fpnet-hs0 casmi-e1rank-sweep
                                                             --e1-rank-kernel casmi-e1rank-sweep)
Только `--e1-own casmi-e1fpnet-hs0 casmi-e1rank-sweep` без --e1-rank-kernel НЕ работает: слот ищет ranker_e1lite.pkl,
которого в выходе перебора нет (assert 'E1-OWN: файл' в ноутбуке). Имена вывода перебора не пересекаются с find()-именами
E006.
Ранкер на нескольких батчах симуляции (--ranker-only --shard-prefixes P1 P2 … --shards N1 N2 …, slug --rank-slug →
casmi-e1rank3, pickle --rank-out-name → ranker_e1lite_v3.pkl, CPU): входы — код, шарды всех батчей (<P>-s0 … <P>-s<N-1>),
кернел перебора --params-from-sweep (e1rank_sweep.json: гиперпараметры и раунды — его выбранная точка; нет отчёта или
выбора — --rank-args) и текущий ранкер --rank-ref-kernel (casmi-e1rank). Батч шарда — по папке <P>-s<k>: имена
rows_s<k>_p*.parquet / groups_s<k>.parquet / sim_s<k>.json у батчей совпадают, как и gid (shard·10⁶ + номер запроса),
поэтому `casmi.e1.rank train --batches` сдвигает gid батча b на b·10⁹ (у первого — прежние: его OOF сравним с OOF
casmi-e1rank и перебора на тех же группах — ориентиры отчёта). run.py сверяет шарды каждого батча (0…N-1, рецепт cfg
одинаков внутри батча и различается между батчами), встраивает rank.py (как перебор) и задаёт срок train --rank-hard-hours
(11 ч: CV обрывается, сиды финала отбрасываются). Отчёт — CV по классам, с классами поровну (cls_bal: смеси классов батчей
разные), sel (классы 1+2, np — как выбор перебора), по батчам; разности с ориентирами. Продукты: ranker_e1lite_v3.pkl
(+ .json), e1rank_oof.parquet, e1rank_inputs.json. В E006: --e1-own --e1-rank-kernel casmi-e1rank3 ranker_e1lite_v3.pkl.
Защита: slug casmi-e1rank / casmi-e1rank-sweep не принимается (их выходы — в сборках E006).

  python scripts/prepare_kaggle_e1sim.py --user kratosyan --ranker-only --shard-prefixes casmi-e1sim casmi-e1sim2 \\
      --shards 6 6 --params-from-sweep casmi-e1rank-sweep                       # → kaggle kernels push -p …/casmi-e1rank3
  python scripts/prepare_kaggle_e1sim.py --user kratosyan --shards 6 --ranker-sweep    # → kaggle kernels push -p …

  python scripts/prepare_kaggle_e1fpnet.py --user kratosyan --code          # → kaggle datasets version -p … --dir-mode zip
  python scripts/prepare_kaggle_e1sim.py --user kratosyan --dev             # 1 кернел, 60 запросов: с/запрос → план шардов
  python scripts/prepare_kaggle_e1sim.py --user kratosyan --shards 8 --n-queries 2500
  for k in 0 1 2 3 4 5 6 7; do kaggle kernels push -p artifacts/kaggle/casmi-e1sim-s$k; done
  python scripts/prepare_kaggle_e1sim.py --user kratosyan --shards 8 --ranker-only   # после всех шардов
  kaggle kernels push -p artifacts/kaggle/casmi-e1rank
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import sys
from pathlib import Path

import pandas as pd

from casmi import config

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
POOL_DATASET = "ahmedberatozer/casmi26-v2-pool"
# образ ноутбука E006 (GOOD_IMAGE в prepare_kaggle_e006.py / prepare_kaggle_fusion.py): Python 3.12, numba, torch, LightGBM
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
SPLIT_DATASET, SPLIT_KERNEL = "casmi-gen-data", "casmi-train-base"
SESSION_H, OVERHEAD_H = 11.8, 0.8           # сессия Kaggle 12 ч; prepare (кэш спектров) + загрузка пула ≤ 0.8 ч
DEV_QUERIES, DEV_HOURS = 60, 1.0
# лог casmi-e1rank (6 шардов, 2.23 млн строк): обучение фолда CV 1.13–1.15 млн строк (среднее 1.145), финал — все группы
# с истинной, 1.527 млн строк (каждая такая строка — в обучении 3 фолдов из 4: 4.58 млн / 3); для оценки времени перебора
E1RANK_FOLD_MROWS, E1RANK_FINAL_MROWS = 1.145, 1.527
SWEEP_LIMIT_H = 9.0                         # предел кернела перебора: оценка запланированного ≤ его
SWEEP_KERNEL_ARGS = ("--rows", "--groups", "--out", "--report", "--oof", "--ref-oof", "--started")   # задаёт run.py

RUN_SIM = '''"""Симуляция строк ранкера E1-lite (WP7), шард SHARD из N_SHARDS: prepare → casmi.e1.sim run → проверка.
Правится при копировании (scripts/prepare_kaggle_e1sim.py)."""
import glob, json, os, subprocess, sys, time

SHARD = __SHARD__
N_SHARDS = __N_SHARDS__
RUN_ARGS = __RUN_ARGS__
PREPARE_ARGS = __PREPARE_ARGS__
EXCL_KEYS = __EXCL_KEYS__       # ключи метрики псевдотеста (answers.csv): их структуры не берутся в запросы
SPLITS = __SPLITS__             # наши сплиты: их ключи исключаются ещё раз (кроме split_holdout в e1_split.parquet)
MAX_ERR_FRAC = 0.02
# пути переопределяются переменными окружения только в локальной проверке (tests/test_e1_sim.py)
INPUT = os.environ.get("E1_INPUT", "/kaggle/input")
OUT = os.environ.get("E1_OUT", "/kaggle/working")
TMP = os.environ.get("E1_TMP", "/tmp")
WORK = f"{TMP}/e1sim"            # не в /kaggle/working: pool_meta.parquet и т.п. не должны попасть в вывод
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


def one(pattern, pred=None):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits, f"нет {pattern} во входах {INPUT}"
    return hits[0]


up2 = lambda p: os.path.dirname(os.path.dirname(p))
code = up2(one("e1/sim.py", lambda p: os.path.exists(os.path.join(up2(p), "fpnet.py"))))
pool = os.path.dirname(one("pool_meta.parquet",
                           lambda p: os.path.exists(os.path.join(os.path.dirname(p), "pool_frag_off.npy"))))
# данные соревнования — рядом test.parquet (у выходов наших этапов бывают свои train.parquet с более коротким путём)
train = one("train.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "test.parquet")))
bank = one("H/holdout_H.pt")
split = one("e1_split.parquet")
CODE = f"{TMP}/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{CODE}/casmi"):
    os.symlink(code, f"{CODE}/casmi")
env = dict(os.environ, PYTHONPATH=CODE, NUMBA_CACHE_DIR=f"{TMP}/numba_cache", NUMBA_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
log("code:", code, "| pool:", pool, "| train:", train, "| bank:", bank, "| split:", split, "| cpu:", os.cpu_count())

try:
    import rdkit
    rdv = rdkit.__version__
except ImportError:
    rdv = None
if rdv != "2026.03.3":
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit 2026.3.3 ({tag}); в образе {rdv}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
    rdv = "2026.03.3 (колесо)"
log("rdkit:", rdv)

keys = set(EXCL_KEYS)
if SPLITS:
    import pandas as pd
    files = {}
    for p in sorted(glob.glob(f"{INPUT}/**/splits/*.parquet", recursive=True)
                    + glob.glob(f"{INPUT}/**/splits__*.parquet", recursive=True), key=len):
        files.setdefault(os.path.basename(p).replace("splits__", "").removesuffix(".parquet"), p)
    miss = [s for s in SPLITS if s not in files]
    assert not miss, f"нет сплитов {miss} во входах: {files}"
    for s in SPLITS:
        keys |= set(pd.read_parquet(files[s], columns=["metric_key"])["metric_key"].dropna().astype(str))
EXCL = f"{TMP}/e1sim_exclude_keys.txt"
with open(EXCL, "w") as f:
    f.write("\\n".join(sorted(keys)))
log(f"ключей исключения: {len(keys)} (псевдотест {len(EXCL_KEYS)}, сплиты {SPLITS})")

subprocess.run([sys.executable, "-m", "casmi.e1.sim", "prepare", "--train", train, "--pool", pool, "--work", WORK,
                *PREPARE_ARGS], env=env, check=True)
log("prepare готов")
cmd = [sys.executable, "-m", "casmi.e1.sim", "run", "--work", WORK, "--out", OUT, "--train", train, "--bank", bank,
       "--split", split, "--exclude-keys", EXCL, "--shard", str(SHARD), "--n-shards", str(N_SHARDS), *RUN_ARGS]
log("run:", " ".join(cmd))
rc = subprocess.call(cmd, env=env)
s = json.load(open(f"{OUT}/sim_s{SHARD}.json"))
n_err = sum(s.get("errors", {}).values())
log("итог:", json.dumps({k: s.get(k) for k in ("universe", "planned", "done", "errors", "err_examples", "n_rows",
                                                "sec_per_query", "queries_per_hour", "by_cls", "pool_key_check",
                                                "stopped_by_budget", "versions")}, ensure_ascii=False, default=str))
assert rc == 0, f"casmi.e1.sim run: код {rc}"
assert s["done"] > 0, "ни одного запроса"
assert n_err <= MAX_ERR_FRAC * max(1, s["planned"]), f"ошибок {n_err} из {s['planned']}: {s.get('err_examples')}"
log("готово")
'''

RUN_RANK = '''"""Ранкер E1-lite (WP7): строки шардов casmi-e1sim-s* → casmi.e1.rank train → check (образ ноутбука E006)."""
import glob, json, os, subprocess, sys, time

N_SHARDS = __N_SHARDS__
TRAIN_ARGS = __TRAIN_ARGS__
INPUT = os.environ.get("E1_INPUT", "/kaggle/input")
OUT = os.environ.get("E1_OUT", "/kaggle/working")
TMP = os.environ.get("E1_TMP", "/tmp")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


up2 = lambda p: os.path.dirname(os.path.dirname(p))
code = [up2(p) for p in sorted(glob.glob(f"{INPUT}/**/e1/rank.py", recursive=True), key=len)
        if os.path.exists(os.path.join(up2(p), "fpnet.py"))]
assert code, "нет кода casmi/e1/rank.py во входах"
CODE = f"{TMP}/casmi_code"
os.makedirs(CODE, exist_ok=True)
if not os.path.islink(f"{CODE}/casmi"):
    os.symlink(code[0], f"{CODE}/casmi")
env = dict(os.environ, PYTHONPATH=CODE)
sims = sorted(glob.glob(f"{INPUT}/**/sim_s*.json", recursive=True))
shards = sorted({os.path.basename(p)[len("sim_s"):-len(".json")] for p in sims})
log("шарды:", shards, "| cpu:", os.cpu_count())
assert len(shards) == N_SHARDS, f"шардов {len(shards)} ≠ {N_SHARDS}: {sims}"
summ = {os.path.basename(p): {k: v for k, v in json.load(open(p)).items() if k in
        ("planned", "done", "errors", "n_rows", "sec_per_query", "by_cls", "stopped_by_budget", "versions")} for p in sims}
json.dump(summ, open(f"{OUT}/e1rank_inputs.json", "w"), indent=1, ensure_ascii=False, default=str)
pkl = f"{OUT}/ranker_e1lite.pkl"
cmd = [sys.executable, "-m", "casmi.e1.rank", "train", "--rows", f"{INPUT}/**/rows_s*_p*.parquet",
       "--groups", f"{INPUT}/**/groups_s*.parquet", "--out", pkl, "--oof", f"{OUT}/e1rank_oof.parquet", *TRAIN_ARGS]
log("train:", " ".join(cmd))
subprocess.run(cmd, env=env, check=True)
subprocess.run([sys.executable, "-m", "casmi.e1.rank", "check", pkl], env=env, check=True)
rep = json.load(open(pkl + ".json"))
log("CV:", json.dumps(rep.get("cv"), ensure_ascii=False), "| fz:", json.dumps(rep["baselines"]["fz"]["all"]))
log("готово")
'''

RUN_SWEEP = '''"""Перебор гиперпараметров ранкера E1-lite (WP7): строки шардов casmi-e1sim-s* → casmi.e1.rank sweep (CV на фолдах
casmi-e1rank, выбор по классам 1+2 в режиме np) → финальный ранкер выбранного конфига → check (образ ноутбука E006).
rank.py встроен (RANK_SRC — src/casmi/e1/rank.py при сборке scripts/prepare_kaggle_e1sim.py --ranker-sweep) и кладётся
поверх кода датасета (остальные модули casmi и casmi/e1 — ссылки на датасет)."""
import glob, hashlib, json, os, shutil, subprocess, sys, time

T_START = time.time()
N_SHARDS = __N_SHARDS__
SWEEP_ARGS = __SWEEP_ARGS__
OUT_NAME = __OUT_NAME__
RANK_SHA = __RANK_SHA__
RANK_SRC = __RANK_SRC__
INPUT = os.environ.get("E1_INPUT", "/kaggle/input")
OUT = os.environ.get("E1_OUT", "/kaggle/working")
TMP = os.environ.get("E1_TMP", "/tmp")


def log(*a):
    print(f"[{time.time() - T_START:.0f}s]", *a, flush=True)


assert hashlib.sha256(RANK_SRC.encode("utf-8")).hexdigest() == RANK_SHA, "встроенный rank.py повреждён"
up2 = lambda p: os.path.dirname(os.path.dirname(p))
code = [up2(p) for p in sorted(glob.glob(f"{INPUT}/**/e1/engine.py", recursive=True), key=len)
        if os.path.exists(os.path.join(up2(p), "fpnet.py")) and os.path.exists(os.path.join(os.path.dirname(p), "ranker.py"))]
assert code, "нет кода casmi/e1 (engine.py, ranker.py) во входах"
OVL = f"{TMP}/casmi_sweep"                      # пакет casmi: ссылки на датасет + встроенный e1/rank.py
shutil.rmtree(OVL, ignore_errors=True)
os.makedirs(f"{OVL}/casmi/e1")
for sub in ("", "e1"):
    for name in sorted(os.listdir(os.path.join(code[0], sub))):
        if name in ("e1", "__pycache__") or (sub == "e1" and name == "rank.py"):
            continue
        os.symlink(os.path.join(code[0], sub, name), os.path.join(OVL, "casmi", sub, name))
with open(f"{OVL}/casmi/e1/rank.py", "w", encoding="utf-8") as f:
    f.write(RANK_SRC)
env = dict(os.environ, PYTHONPATH=OVL, PYTHONDONTWRITEBYTECODE="1")
mods = subprocess.run([sys.executable, "-c", "import casmi.e1.rank as r, casmi.e1.ranker as k; print(r.__file__); "
                       "print(k.__file__)"], env=env, capture_output=True, text=True, check=True).stdout.split()
assert mods == [f"{OVL}/casmi/e1/rank.py", f"{OVL}/casmi/e1/ranker.py"], ("casmi не из пакета перебора", mods)
log("code:", code[0], "| rank.py встроенный, sha256", RANK_SHA[:16], "| cpu:", os.cpu_count())
sims = sorted(glob.glob(f"{INPUT}/**/sim_s*.json", recursive=True))
shards = sorted({os.path.basename(p)[len("sim_s"):-len(".json")] for p in sims})
log("шарды:", shards)
assert len(shards) == N_SHARDS, f"шардов {len(shards)} ≠ {N_SHARDS}: {sims}"
summ = {os.path.basename(p): {k: v for k, v in json.load(open(p)).items() if k in
        ("planned", "done", "errors", "n_rows", "sec_per_query", "by_cls", "stopped_by_budget", "versions")} for p in sims}
json.dump(summ, open(f"{OUT}/e1rank_sweep_inputs.json", "w"), indent=1, ensure_ascii=False, default=str)
ref = sorted(glob.glob(f"{INPUT}/**/e1rank_oof.parquet", recursive=True), key=len)
log("ориентир — OOF текущего ранкера:", ref[0] if ref else "нет")
pkl = f"{OUT}/{OUT_NAME}"
rep_path = f"{OUT}/e1rank_sweep.json"
cmd = [sys.executable, "-m", "casmi.e1.rank", "sweep", "--rows", f"{INPUT}/**/rows_s*_p*.parquet",
       "--groups", f"{INPUT}/**/groups_s*.parquet", "--out", pkl, "--report", rep_path,
       "--oof", f"{OUT}/e1rank_sweep_oof.parquet", "--started", repr(T_START),
       *(["--ref-oof", ref[0]] if ref else []), *SWEEP_ARGS]
log("sweep:", " ".join(cmd))
subprocess.run(cmd, env=env, check=True)
if "--no-final" not in SWEEP_ARGS:
    subprocess.run([sys.executable, "-m", "casmi.e1.rank", "check", pkl], env=env, check=True)
rep = json.load(open(rep_path))
ref = rep.get("ref") or {}
log("выбор (CV смещён выбором):", json.dumps(rep.get("chosen"), ensure_ascii=False),
    "| лучшая:", json.dumps(rep.get("best"), ensure_ascii=False),
    "| без смещения выбора (heldout) sel / all:", json.dumps([((rep.get("heldout") or {}).get("cv") or {}).get(k)
                                                             for k in ("sel", "all")]),
    "| ориентир (sel):", json.dumps((ref.get("cv") or {}).get("sel")),
    "| выбранный − ориентир, heldout − ориентир:", json.dumps([ref.get(k) for k in ("chosen_minus_ref_sel", "se",
                                                                                 "heldout_minus_ref_sel", "heldout_se")]),
    "| ниже ориентира:", ref.get("chosen_below_ref"),
    "| статусы:", json.dumps({k: v.get("status") for k, v in rep["configs"].items()}),
    "| финал:", json.dumps(rep.get("final"), ensure_ascii=False))
log("готово")
'''

# ранкер на нескольких батчах симуляции (--ranker-only --shard-prefixes …): флаги casmi.e1.rank train, которые задаёт run.py
MULTI_KERNEL_ARGS = ("--rows", "--groups", "--batches", "--out", "--oof", "--started", "--hard-hours",
                     "--params-from-sweep", "--ref-oof")
MULTI_SWEEP_FLAGS = ("--num-leaves", "--min-data-in-leaf", "--learning-rate")   # их задаёт выбор перебора
MULTI_RANK_SLUG, MULTI_OUT_NAME = "casmi-e1rank3", "ranker_e1lite_v3.pkl"
PROTECTED_RANK_SLUGS = ("casmi-e1rank", "casmi-e1rank-sweep")   # их выходы уже в сборках E006 (m4 …): не перезаписывать
RANK_HARD_H = 11.0                          # срок train в кернеле от старта (сессия 12 ч; загрузка, check — до 0.3 ч)

RUN_RANK_MULTI = '''"""Ранкер E1-lite на нескольких батчах симуляции (WP7): выходы шардов <prefix>-s<k> каждого батча BATCHES →
casmi.e1.rank train --batches (gid батча b += b·10⁹; CV по структурам; отчёт по классам, с классами поровну, sel и по
батчам) → check (образ ноутбука E006). Гиперпараметры — выбранная точка перебора SWEEP_SLUG (e1rank_sweep.json), если он
во входах и дошёл до выбора, иначе TRAIN_ARGS. Ориентиры (разность MRR на общих группах батча 0): OOF выбранной точки
перебора и OOF текущего ранкера REF_SLUG. rank.py встроен (RANK_SRC — src/casmi/e1/rank.py при сборке
scripts/prepare_kaggle_e1sim.py --ranker-only --shard-prefixes …) и кладётся поверх кода датасета (остальные модули casmi
и casmi/e1 — ссылки на датасет): версию датасета кода обновлять не нужно."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time

T_START = time.time()
BATCHES = __BATCHES__            # [(префикс слагов шардов, число шардов)]: порядок — номер батча (gid += номер · 10⁹)
TRAIN_ARGS = __TRAIN_ARGS__
OUT_NAME = __OUT_NAME__
SWEEP_SLUG = __SWEEP_SLUG__      # кернел перебора (e1rank_sweep.json — выбор, e1rank_sweep_oof.parquet — ориентир) или None
REF_SLUG = __REF_SLUG__          # кернел текущего ранкера (e1rank_oof.parquet — ориентир) или None
HARD_HOURS = __HARD_HOURS__
RANK_SHA = __RANK_SHA__
RANK_SRC = __RANK_SRC__
INPUT = os.environ.get("E1_INPUT", "/kaggle/input")
OUT = os.environ.get("E1_OUT", "/kaggle/working")
TMP = os.environ.get("E1_TMP", "/tmp")


def log(*a):
    print(f"[{time.time() - T_START:.0f}s]", *a, flush=True)


assert hashlib.sha256(RANK_SRC.encode("utf-8")).hexdigest() == RANK_SHA, "встроенный rank.py повреждён"
up2 = lambda p: os.path.dirname(os.path.dirname(p))
code = [up2(p) for p in sorted(glob.glob(f"{INPUT}/**/e1/engine.py", recursive=True), key=len)
        if os.path.exists(os.path.join(up2(p), "fpnet.py")) and os.path.exists(os.path.join(os.path.dirname(p), "ranker.py"))]
assert code, "нет кода casmi/e1 (engine.py, ranker.py) во входах"
OVL = f"{TMP}/casmi_rank_multi"                 # пакет casmi: ссылки на датасет + встроенный e1/rank.py
shutil.rmtree(OVL, ignore_errors=True)
os.makedirs(f"{OVL}/casmi/e1")
for sub in ("", "e1"):
    for name in sorted(os.listdir(os.path.join(code[0], sub))):
        if name in ("e1", "__pycache__") or (sub == "e1" and name == "rank.py"):
            continue
        os.symlink(os.path.join(code[0], sub, name), os.path.join(OVL, "casmi", sub, name))
with open(f"{OVL}/casmi/e1/rank.py", "w", encoding="utf-8") as f:
    f.write(RANK_SRC)
env = dict(os.environ, PYTHONPATH=OVL, PYTHONDONTWRITEBYTECODE="1")
mods = subprocess.run([sys.executable, "-c", "import casmi.e1.rank as r, casmi.e1.ranker as k; print(r.__file__); "
                       "print(k.__file__)"], env=env, capture_output=True, text=True, check=True).stdout.split()
assert mods == [f"{OVL}/casmi/e1/rank.py", f"{OVL}/casmi/e1/ranker.py"], ("casmi не из пакета ранкера", mods)
log("code:", code[0], "| rank.py встроенный, sha256", RANK_SHA[:16], "| cpu:", os.cpu_count())

# шарды: sim_s<k>.json в папке <prefix>-s<k> (компонент пути; у разных батчей имена файлов одинаковые)
sims = {}
for p in sorted(glob.glob(f"{INPUT}/**/sim_s*.json", recursive=True)):
    hits = [(b, int(m.group(1))) for b, (pre, _) in enumerate(BATCHES) for part in p.split(os.sep)
            for m in [re.fullmatch(re.escape(pre) + r"-s(\\d+)", part)] if m]
    assert len(hits) == 1, f"{p}: батч шарда не определён (совпадения {hits}; батчи {BATCHES})"
    b, k = hits[0]
    assert os.path.basename(p) == f"sim_s{k}.json", f"{p}: имя не по папке шарда {k}"
    assert (b, k) not in sims, f"шард {k} батча {BATCHES[b][0]} дважды: {sims.get((b, k))}, {p}"
    sims[(b, k)] = p
summ, recipes = {}, []
for b, (pre, n) in enumerate(BATCHES):
    ks = sorted(k for bb, k in sims if bb == b)
    assert ks == list(range(n)), f"батч {pre}: шарды {ks} ≠ 0…{n - 1}"
    js = {k: json.load(open(sims[(b, k)])) for k in ks}
    cf = [{kk: vv for kk, vv in (j.get("cfg") or {}).items() if kk != "shard"} for j in js.values()]
    if all(cf):
        assert all(c == cf[0] for c in cf), f"батч {pre}: рецепты шардов разные: {cf}"
        assert cf[0].get("n_shards", n) == n, f"батч {pre}: n_shards {cf[0].get('n_shards')} ≠ {n}"
        assert cf[0] not in recipes, f"батч {pre}: рецепт как у другого батча — те же запросы дважды"
        if any(r.get("seed") == cf[0].get("seed") for r in recipes):
            log(f"ВНИМАНИЕ: батч {pre}: сид {cf[0].get('seed')} — как у другого батча (запросы частично повторятся)")
        recipes.append(cf[0])
    else:
        log(f"ВНИМАНИЕ: батч {pre}: в sim_s*.json нет рецепта cfg — сверка рецептов пропущена")
    summ[pre] = {f"sim_s{k}.json": {kk: vv for kk, vv in j.items() if kk in
                                    ("cfg", "planned", "done", "errors", "n_rows", "sec_per_query", "by_cls",
                                     "stopped_by_budget", "versions")} for k, j in js.items()}
    log(f"батч {b} {pre}: шардов {n}, запросов {sum(int(j.get('done') or 0) for j in js.values())}, строк "
        f"{sum(int(j.get('n_rows') or 0) for j in js.values())}, сид {cf[0].get('seed')}, классы "
        f"{cf[0].get('class_mix')}, остановлено бюджетом {sum(bool(j.get('stopped_by_budget')) for j in js.values())}")
json.dump(summ, open(f"{OUT}/e1rank_inputs.json", "w"), indent=1, ensure_ascii=False, default=str)

pkl = f"{OUT}/{OUT_NAME}"
cmd = [sys.executable, "-m", "casmi.e1.rank", "train", "--rows", f"{INPUT}/**/rows_s*_p*.parquet",
       "--groups", f"{INPUT}/**/groups_s*.parquet", "--batches", *[pre for pre, _ in BATCHES], "--out", pkl,
       "--oof", f"{OUT}/e1rank_oof.parquet", "--started", repr(T_START), "--hard-hours", str(HARD_HOURS), *TRAIN_ARGS]
refs = []
if SWEEP_SLUG:
    sw = sorted(glob.glob(f"{INPUT}/**/{SWEEP_SLUG}/e1rank_sweep.json", recursive=True))
    log("перебор:", sw if sw else f"нет e1rank_sweep.json кернела {SWEEP_SLUG} — гиперпараметры TRAIN_ARGS")
    cmd += ["--params-from-sweep", f"{INPUT}/**/{SWEEP_SLUG}/e1rank_sweep.json"]
    refs.append(f"sweep={INPUT}/**/{SWEEP_SLUG}/e1rank_sweep_oof.parquet")
if REF_SLUG:
    refs.append(f"{REF_SLUG}={INPUT}/**/{REF_SLUG}/e1rank_oof.parquet")
if refs:
    cmd += ["--ref-oof", *refs]
log("train:", " ".join(cmd))
subprocess.run(cmd, env=env, check=True)
subprocess.run([sys.executable, "-m", "casmi.e1.rank", "check", pkl], env=env, check=True)
rep = json.load(open(pkl + ".json"))
cv = rep.get("cv") or {}
log("гиперпараметры:", json.dumps({k: rep["hp"].get(k) for k in ("source", "config", "rounds", "reason")},
                                  ensure_ascii=False),
    "| CV:", json.dumps(cv.get("all")), "| классы поровну:", json.dumps(cv.get("cls_bal")), "| sel:", json.dumps(cv.get("sel")),
    "| по батчам:", json.dumps({k: v for k, v in cv.items() if k.startswith("batch=")}, ensure_ascii=False),
    "| ориентиры (наш − ориентир):", json.dumps({k: v.get("error") or {kk: v.get(kk) for kk in ("n_common", "sel", "cls_bal")}
                                                 for k, v in (rep.get("ref") or {}).items()}, ensure_ascii=False),
    "| CV оборван:", json.dumps(rep.get("cv_aborted"), ensure_ascii=False),
    "| финал урезан:", json.dumps(rep.get("final_truncated")))
log("готово")
'''


def fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tok = f"__{k}__"
        assert tpl.count(tok) == 1, tok
        tpl = tpl.replace(tok, repr(v))
    compile(tpl, "run.py", "exec")
    return tpl


def load_pseudo_keys(path: str | None) -> list[str]:
    p = Path(path) if path else config.artifacts_dir() / "pseudo" / "answers.csv"
    if not p.exists():
        raise SystemExit(f"нет {p}: передай --answers (answers.csv псевдотеста) или --no-pseudo")
    a = pd.read_csv(p)
    assert "metric_key" in a.columns, f"в {p} нет metric_key"
    return sorted(set(a["metric_key"].dropna().astype(str)))


def run_args(args, n_queries: int, hours: float) -> list[str]:
    from casmi.e1.sim import build_parser

    out = ["--n-queries", str(n_queries), "--hours", str(hours), "--seed", str(args.seed), "--class-mix", args.class_mix,
           "--w-np", str(args.w_np)]
    if args.workers:
        out += ["--workers", str(args.workers)]
    out += shlex.split(args.extra)
    build_parser().parse_args(["run", "--work", "w", "--out", "o", *out])        # проверка аргументов при сборке
    return out


def kernel_meta(user: str, slug: str, datasets: list[str], kernels: list[str], image: str | None, competition=True) -> dict:
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": datasets, "competition_sources": [COMPETITION] if competition else [],
            "kernel_sources": kernels, "model_sources": []}
    if image:
        meta["docker_image"] = image
    return meta


def write(root: Path, slug: str, run: str, meta: dict) -> Path:
    d = root / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return d


def sweep_kernel(args, root: Path, image: str | None, shard_slugs: list[str]) -> Path:
    """--ranker-sweep: кернел перебора гиперпараметров ранкера (rank.py встроен в run.py) + оценка времени по логу
    casmi-e1rank (запланированное по правилу пропуска должно укладываться в SWEEP_LIMIT_H)."""
    import pandas as pd

    from casmi.e1 import rank

    sa = shlex.split(args.sweep_args)
    own = [a for a in sa if a.split("=")[0] in SWEEP_KERNEL_ARGS]
    if own:
        raise SystemExit(f"--sweep-args: {own} задаёт run.py кернела")
    name = args.sweep_out_name
    if Path(name).name != name or not name.endswith(".pkl"):
        raise SystemExit(f"--sweep-out-name: имя файла .pkl без каталога, а не {name!r}")
    ns = rank.build_parser().parse_args(["sweep", "--rows", "r", "--groups", "g", "--out", "o", *sa])
    grid = rank.build_grid(ns.leaves, ns.min_data, ns.lr_rounds, ns.max_configs)
    if ns.hard_hours > SWEEP_LIMIT_H or ns.hard_hours < ns.budget_hours:
        raise SystemExit(f"--hard-hours {ns.hard_hours}: нужно --budget-hours ≤ … ≤ {SWEEP_LIMIT_H}")
    plan = rank.sweep_plan(grid, E1RANK_FOLD_MROWS, E1RANK_FINAL_MROWS, ns.rate, ns.folds, ns.curve_step,
                           0 if ns.no_final else len(ns.seeds), budget_h=ns.budget_hours, start_h=0.05)
    assert plan["n_fit"] >= 1 and plan["fit_total_h"] <= SWEEP_LIMIT_H, plan
    over = plan["total_h"] > SWEEP_LIMIT_H
    src = Path(rank.__file__).read_text(encoding="utf-8")
    run = fill(RUN_SWEEP, N_SHARDS=args.shards, SWEEP_ARGS=sa, OUT_NAME=name,
               RANK_SHA=hashlib.sha256(src.encode("utf-8")).hexdigest(), RANK_SRC=src)
    kernels = [f"{args.user}/{s}" for s in shard_slugs]
    if args.sweep_ref_kernel:
        kernels.append(f"{args.user}/{args.sweep_ref_kernel}")
    meta = kernel_meta(args.user, args.sweep_slug, [f"{args.user}/{args.code_slug}"], kernels, image, competition=False)
    d = write(root, args.sweep_slug, run, meta)
    print(f"перебор: конфигов {len(grid)}, оценка по логу casmi-e1rank (фолд {E1RANK_FOLD_MROWS} млн строк, финал "
          f"{E1RANK_FINAL_MROWS} млн, {plan['rate']} с/(раунд·млн)): вся сетка {plan['total_h']} ч (CV {plan['cv_h']} + "
          f"финал ≤ {plan['final_max_h']}); при бюджете {ns.budget_hours} ч по оценке проходят {plan['n_fit']} из "
          f"{len(grid)} — {plan['fit_total_h']} ч (фаза 2 на Kaggle идёт по результату фазы 1)")
    print(pd.DataFrame(plan["configs"]).to_string(index=False))
    if over:
        print(f"ВНИМАНИЕ: вся сетка по оценке {plan['total_h']} ч > {SWEEP_LIMIT_H} ч — часть конфигов кернел пропустит")
    print(f"кернел: {d}  →  kaggle kernels push -p {d}  (входы: {args.code_slug}, {shard_slugs[0]}…{shard_slugs[-1]}"
          f"{', ' + args.sweep_ref_kernel if args.sweep_ref_kernel else ''})")
    print(f"E006: --e1-own --e1-rank-kernel {args.sweep_slug}"
          + ("" if name == "ranker_e1lite_v2.pkl" and args.sweep_slug == "casmi-e1rank-sweep" else f" {name}")
          + "  (без --e1-rank-kernel слот --e1-own ищет ranker_e1lite.pkl)")
    return d


def multi_rank_kernel(args, root: Path, image: str | None) -> Path:
    """--ranker-only --shard-prefixes P… --shards N…: кернел ранкера на нескольких батчах симуляции (rank.py встроен в
    run.py; входы — код, все шарды всех батчей, перебор --params-from-sweep и текущий ранкер --rank-ref-kernel) + оценка
    времени по логу casmi-e1rank (данных — --rank-est-scale × casmi-e1rank)."""
    from casmi.e1 import rank

    prefixes, shards = list(args.shard_prefixes), list(args.shards)
    if len(set(prefixes)) != len(prefixes) or any(not p or "/" in p for p in prefixes):
        raise SystemExit(f"--shard-prefixes: слаги без '<user>/', без повторов: {prefixes}")
    if len(shards) != len(prefixes) or min(shards) < 1:
        raise SystemExit(f"--shards: по числу шардов (≥ 1) на каждый префикс {prefixes}, а не {shards}")
    slug = args.rank_slug or MULTI_RANK_SLUG
    name = args.rank_out_name or MULTI_OUT_NAME
    shard_slugs = [f"{p}-s{k}" for p, n in zip(prefixes, shards) for k in range(n)]
    if slug in PROTECTED_RANK_SLUGS or slug in shard_slugs or slug in prefixes:
        raise SystemExit(f"--rank-slug {slug}: выход {slug} уже используется (сборки E006 / шарды) — нужен новый слаг")
    if Path(name).name != name or not name.endswith(".pkl") or name in ("ranker_v4b.pkl",):
        raise SystemExit(f"--rank-out-name: имя файла .pkl без каталога (не чужие имена E006), а не {name!r}")
    sweep = args.params_from_sweep or None
    ref = args.rank_ref_kernel or None
    for s in (sweep, ref):
        if s and ("/" in s or s == slug or s in shard_slugs):
            raise SystemExit(f"--params-from-sweep / --rank-ref-kernel: слаг нашего кернела без '<user>/', не {s!r}")
    ta = shlex.split(args.rank_args)
    own = [a for a in ta if a.split("=")[0] in MULTI_KERNEL_ARGS]
    if own:
        raise SystemExit(f"--rank-args: {own} задаёт run.py кернела")
    if sweep:
        clash = [a for a in ta if a.split("=")[0] in MULTI_SWEEP_FLAGS]
        if clash:
            raise SystemExit(f"--rank-args: {clash} задаёт выбор перебора --params-from-sweep {sweep}")
    ns = rank.build_parser().parse_args(["train", "--rows", "r", "--groups", "g", "--out", "o", *ta])
    try:
        js = json.loads(ns.params) if ns.params else {}
    except ValueError as e:
        raise SystemExit(f"--rank-args --params: не JSON ({ns.params!r}: {e})") from e
    if sweep and set(js) & set(rank.SWEPT):
        raise SystemExit(f"--rank-args --params: ключи {rank.SWEPT} задаёт выбор перебора")
    if not 0 < args.rank_hard_hours <= SESSION_H - 0.3:
        raise SystemExit(f"--rank-hard-hours {args.rank_hard_hours}: от 0 до {SESSION_H - 0.3} ч")
    src = Path(rank.__file__).read_text(encoding="utf-8")
    run = fill(RUN_RANK_MULTI, BATCHES=[(p, n) for p, n in zip(prefixes, shards)], TRAIN_ARGS=ta, OUT_NAME=name,
               SWEEP_SLUG=sweep, REF_SLUG=ref, HARD_HOURS=float(args.rank_hard_hours),
               RANK_SHA=hashlib.sha256(src.encode("utf-8")).hexdigest(), RANK_SRC=src)
    kernels = [f"{args.user}/{s}" for s in shard_slugs] + [f"{args.user}/{s}" for s in (sweep, ref) if s]
    meta = kernel_meta(args.user, slug, [f"{args.user}/{args.code_slug}"], kernels, image, competition=False)
    d = write(root, slug, run, meta)
    # оценка времени: casmi-e1rank (6 шардов batch 1) × --rank-est-scale; 1 сид CV, финал — все сиды
    sc = args.rank_est_scale
    fold_m, fin_m = E1RANK_FOLD_MROWS * sc, E1RANK_FINAL_MROWS * sc
    rows = []
    for label, nl, r in (("TRAIN_ARGS", rank.make_params(4, ns.params, num_leaves=ns.num_leaves)["num_leaves"],
                          ns.rounds),
                         ("худшая точка перебора по умолчанию", max(rank.SWEEP_LEAVES), 3000)):
        cfg = rank.Config(nl, 1, 0.03, (r,))
        cvh = rank.est_cv_seconds(cfg, fold_m, rank.RATE_S_PER_ROUND_MROW, ns.folds) * len(ns.cv_seeds) / 3600
        fih = rank.est_final_seconds(cfg, r, fin_m, rank.RATE_S_PER_ROUND_MROW, len(ns.seeds)) / 3600
        rows.append(f"{label} (num_leaves {nl}, раундов {r}): CV {cvh:.1f} ч + финал {fih:.1f} ч = {cvh + fih:.1f} ч")
    print(f"ранкер на {len(prefixes)} батчах: {d}  →  kaggle kernels push -p {d}  (входы: {args.code_slug}, "
          + ", ".join(f"{p}-s0…s{n - 1}" for p, n in zip(prefixes, shards))
          + (f", перебор {sweep}" if sweep else "") + (f", ориентир {ref}" if ref else "") + ")")
    print(f"оценка времени при данных ×{sc:g} к casmi-e1rank (фолд CV {fold_m:.2f} млн строк, финал {fin_m:.2f} млн): "
          + "; ".join(rows) + f". Срок train {args.rank_hard_hours} ч: CV обрывается, сиды финала отбрасываются")
    print(f"гиперпараметры: {'выбор перебора ' + sweep + ' (e1rank_sweep.json), без него — ' if sweep else ''}"
          f"--rank-args {' '.join(ta)}")
    print(f"E006: --e1-own --e1-rank-kernel {slug} {name}")
    return d


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--root", default=None, help="куда писать папки (по умолчанию artifacts/kaggle)")
    ap.add_argument("--prefix", default="casmi-e1sim", help="slug шардов <prefix>-s<k>, ранкера <prefix> → casmi-e1rank")
    ap.add_argument("--rank-slug", default=None,
                    help=f"slug ранкера (по умолчанию casmi-e1rank; с --shard-prefixes — {MULTI_RANK_SLUG})")
    ap.add_argument("--code-slug", default="casmi-e1fpnet-code")
    ap.add_argument("--pool-dataset", default=POOL_DATASET)
    ap.add_argument("--rdkit-dataset", default="rdkit-wheel")
    ap.add_argument("--fpnet-kernel", default="casmi-e1fpnet-hs0", help="выход с H/holdout_H.pt и e1_split.parquet")
    ap.add_argument("--shards", type=int, nargs="+", default=[8],
                    help="число шардов; с --shard-prefixes — по числу на каждый префикс")
    ap.add_argument("--n-queries", type=int, default=2500, help="запросов на шард")
    ap.add_argument("--hours", type=float, default=10.5, help="бюджет run шарда (без prepare)")
    ap.add_argument("--workers", type=int, default=0, help="работников (0 — по числу ядер кернела)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--class-mix", default="0.3,0.35,0.35")
    ap.add_argument("--w-np", type=float, default=2.0)
    ap.add_argument("--extra", default="", help="доп. аргументы casmi.e1.sim run (строкой)")
    ap.add_argument("--prepare-args", default="", help="доп. аргументы casmi.e1.sim prepare (строкой)")
    ap.add_argument("--dev", action="store_true", help=f"один кернел <prefix>-dev: {DEV_QUERIES} запросов, {DEV_HOURS} ч")
    ap.add_argument("--no-splits", action="store_true", help="без casmi-gen-data / casmi-train-base")
    ap.add_argument("--answers", default=None, help="answers.csv псевдотеста (metric_key)")
    ap.add_argument("--no-pseudo", action="store_true", help="без ключей псевдотеста")
    ap.add_argument("--ranker", action="store_true", help="ещё кернел ранкера")
    ap.add_argument("--ranker-only", action="store_true", help="только кернел ранкера")
    ap.add_argument("--rank-args", default="--rounds 500 --seeds 0 1 2 3 --folds 4",
                    help="аргументы casmi.e1.rank train (строкой)")
    ap.add_argument("--ranker-sweep", action="store_true",
                    help="только кернел перебора гиперпараметров ранкера (--sweep-slug), без шардов")
    ap.add_argument("--sweep-slug", default="casmi-e1rank-sweep")
    ap.add_argument("--sweep-args", default="", help="аргументы casmi.e1.rank sweep (строкой; пусто — сетка модуля)")
    ap.add_argument("--sweep-ref-kernel", default="casmi-e1rank",
                    help="выход текущего ранкера (e1rank_oof.parquet — ориентир на тех же фолдах; '' — без)")
    ap.add_argument("--sweep-out-name", default="ranker_e1lite_v2.pkl", help="имя финального pickle в выводе")
    ap.add_argument("--shard-prefixes", nargs="+", default=None,
                    help="с --ranker-only: ранкер на нескольких батчах симуляции — шарды <prefix>-s<k> каждого "
                         f"(--shards по числу на префикс; slug {MULTI_RANK_SLUG}, pickle {MULTI_OUT_NAME})")
    ap.add_argument("--params-from-sweep", default=None,
                    help="с --shard-prefixes: кернел перебора (e1rank_sweep.json): гиперпараметры и раунды — его выбор, "
                         "без отчёта или выбора — --rank-args")
    ap.add_argument("--rank-ref-kernel", default="casmi-e1rank",
                    help="с --shard-prefixes: текущий ранкер (e1rank_oof.parquet — ориентир на группах батча 0; '' — без)")
    ap.add_argument("--rank-out-name", default=None, help=f"с --shard-prefixes: имя pickle (по умолчанию {MULTI_OUT_NAME})")
    ap.add_argument("--rank-hard-hours", type=float, default=RANK_HARD_H,
                    help="с --shard-prefixes: срок train от старта кернела (обрыв CV, отброс сидов финала)")
    ap.add_argument("--rank-est-scale", type=float, default=3.0,
                    help="с --shard-prefixes: данных во столько раз больше, чем у casmi-e1rank (только оценка времени)")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ ('' — по умолчанию Kaggle)")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    image = args.docker_image or None
    if args.shard_prefixes:
        if not args.ranker_only or args.ranker or args.ranker_sweep or args.dev:
            ap.error("--shard-prefixes — только с --ranker-only (без --ranker / --ranker-sweep / --dev)")
        multi_rank_kernel(args, root, image)
        return
    if args.params_from_sweep or args.rank_out_name:
        ap.error("--params-from-sweep / --rank-out-name — только с --shard-prefixes")
    if len(args.shards) != 1:
        ap.error(f"--shards: одно число без --shard-prefixes, а не {args.shards}")
    args.shards = args.shards[0]
    args.rank_slug = args.rank_slug or "casmi-e1rank"
    shard_slugs = [f"{args.prefix}-s{k}" for k in range(args.shards)]
    if args.ranker_sweep:
        if args.ranker or args.ranker_only or args.dev:
            ap.error("--ranker-sweep собирает только кернел перебора: без --ranker / --ranker-only / --dev")
        sweep_kernel(args, root, image, shard_slugs)
        return
    if not args.ranker_only:
        n_q, hours, n_sh = ((DEV_QUERIES, min(args.hours, DEV_HOURS), 1) if args.dev
                            else (args.n_queries, args.hours, args.shards))
        assert hours + OVERHEAD_H <= SESSION_H, f"{hours} ч + {OVERHEAD_H} ч подготовки > сессии {SESSION_H} ч"
        excl = [] if args.no_pseudo else load_pseudo_keys(args.answers)
        splits = [] if args.no_splits else SPLITS
        ra = run_args(args, n_q, hours)
        datasets = [f"{args.user}/{args.code_slug}", args.pool_dataset, f"{args.user}/{args.rdkit_dataset}"]
        kernels = [f"{args.user}/{args.fpnet_kernel}"]
        if splits:
            datasets.append(f"{args.user}/{SPLIT_DATASET}")
            kernels.append(f"{args.user}/{SPLIT_KERNEL}")
        slugs = [f"{args.prefix}-dev"] if args.dev else shard_slugs
        for k, slug in enumerate(slugs):
            run = fill(RUN_SIM, SHARD=k, N_SHARDS=n_sh, RUN_ARGS=ra, PREPARE_ARGS=shlex.split(args.prepare_args),
                       EXCL_KEYS=excl, SPLITS=splits)
            d = write(root, slug, run, kernel_meta(args.user, slug, datasets, kernels, image))
            print(f"шард {k}/{n_sh}: {d}  →  kaggle kernels push -p {d}")
        print(f"запросов {n_q} × {len(slugs)}, бюджет run {hours} ч; ключей псевдотеста {len(excl)}; сплиты {splits}")
    if args.ranker or args.ranker_only:
        from casmi.e1.rank import build_parser as rank_parser

        ta = shlex.split(args.rank_args)
        rank_parser().parse_args(["train", "--rows", "r", "--groups", "g", "--out", "o", *ta])
        run = fill(RUN_RANK, N_SHARDS=args.shards, TRAIN_ARGS=ta)
        meta = kernel_meta(args.user, args.rank_slug, [f"{args.user}/{args.code_slug}"],
                           [f"{args.user}/{s}" for s in shard_slugs], image, competition=False)
        d = write(root, args.rank_slug, run, meta)
        print(f"ранкер: {d}  →  kaggle kernels push -p {d}  (после шардов {shard_slugs[0]}…{shard_slugs[-1]})")


if __name__ == "__main__":
    main(sys.argv[1:])
