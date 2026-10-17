"""Kaggle-кернелы pcrank (docs/pcrank-plan.md): офлайн-оценка «PubChem-кандидаты через ранкер E1-lite», CPU.

Публикация (kernels push) — только по согласию пользователя. Датасет кода обновлять не нужно: src/casmi/e1/pcrank.py,
sim.py и rank.py встраиваются в run.py (sha256 сверяется) и кладутся поверх пакета casmi из датасета кода (остальные
модули casmi и casmi/e1 — ссылки на него), как у кернела перебора ранкера (prepare_kaggle_e1sim.py --ranker-sweep).

Шард k (slug <prefix>-s<k>, по умолчанию casmi-pcrank-s<k>), входы:
  - <user>/casmi-e1fpnet-code — MIT-порт Engine 1 (engine, speclib, pool, search, frag, derive, fpnet, ranker, chem …);
  - ahmedberatozer/casmi26-v2-pool — пул train ∪ COCONUT (данные); соревнование — train.parquet (библиотека, сырые пики);
  - <user>/rdkit-wheel — RDKit 2026.3.3, если в образе другой;
  - dmitriigluzdov/casmi26-pubchem-popularity-prior — зеркало хранилища PubChem casmi26-pubchem-tier/pc_*.npy, популярность
    pc_lsid / pc_lpmid и pool_lsid / pool_lpmid (POOLPOP яч. 24) — тот же набор, что в чистой сборке E006;
  - выход <user>/casmi-e1fpnet-hs0: H/holdout_H.pt (банк — наш FPNet без фолда 0) и e1_split.parquet;
  - выходы шардов батча 1 симуляции E1 <user>/casmi-e1sim-s0…s5 (rows_s*_p*.parquet, groups_s*.parquet) — строки для
    ранкера E1-lite без cv-фолда оценки (--cv-fold, по умолчанию 0): структуры запросов оценки он не видел;
  - для повторного исключения наших сплитов — <user>/casmi-gen-data и выход <user>/casmi-train-base (--no-splits — без них);
    ключи псевдотеста (answers.csv) встраиваются.
Шаги: casmi.e1.sim prepare (ссылки на пул + кэш спектров, ~15–20 мин) → casmi.e1.pcrank train-ranker (~5–10 мин) →
casmi.e1.pcrank run (запросы фолда 0 банка H ∩ cv-фолд оценки; классы --class-mix, по умолчанию 0.2/0.2/0.6) → проверка
pcrank_s<k>.json. Выход: pcrank_groups_s<k>.parquet (запись на запрос), pcrank_rows_s<k>_p*.parquet (строки прогона с
PubChem: 94 признака + s1, is_pc, метка), pcrank_s<k>.json (рецепт, паритет PubChem ↔ пул, время по этапам),
ranker_pcrank_cv<F>.pkl. Рабочая папка — в /tmp (pool_meta.parquet и т.п. не попадают в вывод).
Ворота шарда: паритет PubChem ↔ пул (fp и фрагменты строк train ≥ 0.95) — до старта работников.
Кернел оценки (--eval / --eval-only, slug <prefix>-eval): входы — код и выходы шардов; проверка, что все шарды — один
рецепт (plan) и один ранкер (sha256 бустеров); casmi.e1.pcrank eval (политики, перекрёстный подбор δ / θ / N, бутстреп,
вердикт) и shift → pcrank_report.json / .md, pcrank_shift.json, pcrank_inputs.json.
Встроенные pcrank.py / sim.py / rank.py берутся из рабочего дерева: сборщик предупреждает о расхождении с HEAD git
(--require-clean — отказ). Папки кернелов пересобирать прямо перед push, после коммитов владельцев модулей.
Оценку можно сделать и локально по скачанным pcrank_groups_s*.parquet (python scripts/pcrank_eval.py eval …).

  python scripts/prepare_kaggle_pcrank.py --user kratosyan --dev          # 1 кернел, 40 запросов: с/запрос → план шардов
  python scripts/prepare_kaggle_pcrank.py --user kratosyan --shards 4 --n-queries 1000 --eval
  for k in 0 1 2 3; do kaggle kernels push -p artifacts/kaggle/casmi-pcrank-s$k; done
  kaggle kernels push -p artifacts/kaggle/casmi-pcrank-eval              # после всех шардов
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

SRC = Path(__file__).resolve().parents[1] / "src" / "casmi"
sys.path.insert(0, str(SRC.parent))

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
POOL_DATASET = "ahmedberatozer/casmi26-v2-pool"
POP_DATASET = "dmitriigluzdov/casmi26-pubchem-popularity-prior"
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
SPLIT_DATASET, SPLIT_KERNEL = "casmi-gen-data", "casmi-train-base"
EMBED = ("e1/pcrank.py", "e1/sim.py", "e1/rank.py")     # поверх кода датасета
SESSION_H, OVERHEAD_H = 11.8, 0.9                      # prepare + ранкер + загрузка пула и PubChem ≤ 0.9 ч
SEC_PER_QUERY = 45.0                                   # оценка до замера --dev: базовый Engine.run (~14 с) + канал +
                                                       # прогоны a / j / ax (только признаки, ~4–5 с каждый)
DEV_QUERIES, DEV_HOURS = 40, 1.0

COMMON = '''import glob, hashlib, json, os, re, shutil, subprocess, sys, time

INPUT = os.environ.get("PCRANK_INPUT", "/kaggle/input")
OUT = os.environ.get("PCRANK_OUT", "/kaggle/working")
TMP = os.environ.get("PCRANK_TMP", "/tmp")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


def one(pattern, pred=None):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits, f"нет {pattern} во входах {INPUT}"
    return hits[0]


up2 = lambda p: os.path.dirname(os.path.dirname(p))
code = up2(one("e1/engine.py", lambda p: os.path.exists(os.path.join(up2(p), "fpnet.py"))
               and os.path.exists(os.path.join(os.path.dirname(p), "ranker.py"))))
OVL = f"{TMP}/casmi_pcrank"                       # пакет casmi: ссылки на датасет кода + встроенные модули
shutil.rmtree(OVL, ignore_errors=True)
os.makedirs(f"{OVL}/casmi/e1")
for sub in ("", "e1"):
    for name in sorted(os.listdir(os.path.join(code, sub))):
        if name in ("e1", "__pycache__") or (sub and f"e1/{name}" in EMBED):
            continue
        os.symlink(os.path.join(code, sub, name), os.path.join(OVL, "casmi", sub, name))
for rel, (sha, src) in EMBED.items():
    assert hashlib.sha256(src.encode("utf-8")).hexdigest() == sha, f"встроенный {rel} повреждён"
    with open(f"{OVL}/casmi/{rel}", "w", encoding="utf-8") as f:
        f.write(src)
env = dict(os.environ, PYTHONPATH=OVL, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=f"{TMP}/numba_cache",
           NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
mods = subprocess.run([sys.executable, "-c", "import casmi.e1.pcrank as a, casmi.e1.sim as b, casmi.e1.rank as c; "
                       "print(a.__file__, b.__file__, c.__file__)"], env=env, capture_output=True, text=True)
assert mods.returncode == 0, mods.stderr[-2000:]
assert mods.stdout.split() == [f"{OVL}/casmi/{r}" for r in EMBED], ("casmi не из пакета pcrank", mods.stdout)
log("код:", code, "| встроены:", {r: s[:12] for r, (s, _) in EMBED.items()}, "| cpu:", os.cpu_count())
'''

RUN_SHARD = '''"""pcrank (docs/pcrank-plan.md), шард SHARD из N_SHARDS: casmi.e1.sim prepare → ранкер E1-lite без cv-фолда оценки
(casmi.e1.pcrank train-ranker по строкам батча 1 симуляции) → casmi.e1.pcrank run → проверка.
Правится при копировании (scripts/prepare_kaggle_pcrank.py)."""
SHARD = __SHARD__
N_SHARDS = __N_SHARDS__
RUN_ARGS = __RUN_ARGS__
PREPARE_ARGS = __PREPARE_ARGS__
RANK_ARGS = __RANK_ARGS__
RANK_OUT = __RANK_OUT__         # ранкер E1-lite без cv-фолда оценки (в выводе шарда)
RANK_PREFIX = __RANK_PREFIX__   # выходы шардов батча 1 симуляции: <prefix>-s<k> (строки ранкера)
RANK_SHARDS = __RANK_SHARDS__
EXCL_KEYS = __EXCL_KEYS__       # ключи метрики псевдотеста: их структуры не берутся в запросы
SPLITS = __SPLITS__
EMBED = __EMBED__
MAX_ERR_FRAC = 0.02
''' + COMMON + '''
WORK = f"{TMP}/e1sim"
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
pool = os.path.dirname(one("pool_meta.parquet",
                           lambda p: os.path.exists(os.path.join(os.path.dirname(p), "pool_frag_off.npy"))))
train = one("train.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "test.parquet")))
bank = one("H/holdout_H.pt")
split = one("e1_split.parquet")
pc_dir = os.path.dirname(one("pc_smiles.npy"))
pop_dir = os.path.dirname(one("pc_lsid.npy"))
pool_pop_dir = os.path.dirname(one("pool_lsid.npy"))
pat = re.compile(re.escape(RANK_PREFIX) + r"-s\\d+")
in_batch = lambda p: any(pat.fullmatch(x) for x in p.split(os.sep))
rows = sorted(p for p in glob.glob(f"{INPUT}/**/rows_s*_p*.parquet", recursive=True) if in_batch(p))
groups = sorted(p for p in glob.glob(f"{INPUT}/**/groups_s*.parquet", recursive=True) if in_batch(p))
shards = sorted({pat.search(p).group(0) for p in groups})
log("пул:", pool, "| train:", train, "| банк:", bank, "| PubChem:", pc_dir, "| популярность:", pop_dir, pool_pop_dir,
    "| строки ранкера:", len(rows), "файлов, шарды", shards)
assert len(shards) == RANK_SHARDS and rows, f"шардов батча 1 {shards} ≠ {RANK_SHARDS} или нет строк"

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
EXCL = f"{TMP}/pcrank_exclude_keys.txt"
with open(EXCL, "w") as f:
    f.write("\\n".join(sorted(keys)))
log(f"ключей исключения: {len(keys)} (псевдотест {len(EXCL_KEYS)}, сплиты {SPLITS})")

subprocess.run([sys.executable, "-m", "casmi.e1.sim", "prepare", "--train", train, "--pool", pool, "--work", WORK,
                *PREPARE_ARGS], env=env, check=True)
log("prepare готов")
rk = f"{OUT}/{RANK_OUT}"
subprocess.run([sys.executable, "-m", "casmi.e1.pcrank", "train-ranker", "--rows", *rows, "--groups", *groups, "--out", rk,
                *RANK_ARGS], env=env, check=True)
log("ранкер:", rk)
cmd = [sys.executable, "-m", "casmi.e1.pcrank", "run", "--work", WORK, "--out", OUT, "--train", train, "--bank", bank,
       "--split", split, "--exclude-keys", EXCL, "--ranker", rk, "--pc-dir", pc_dir, "--pop-dir", pop_dir,
       "--pool-pop-dir", pool_pop_dir, "--shard", str(SHARD), "--n-shards", str(N_SHARDS), *RUN_ARGS]
log("run:", " ".join(cmd))
rc = subprocess.call(cmd, env=env)
s = json.load(open(f"{OUT}/pcrank_s{SHARD}.json"))
n_err = sum(s.get("errors", {}).values())
log("итог:", json.dumps({k: s.get(k) for k in ("universe", "planned", "done", "errors", "err_examples", "n_rows", "by_cls",
                                                "runtime", "parity", "parity_gate", "lib_max_aug_equal", "queries_per_hour",
                                                "stopped_by_budget", "plan", "ranker", "versions")},
                        ensure_ascii=False, default=str))
assert (s.get("parity_gate") or {}).get("ok", False), f"ворота паритета PubChem ↔ пул: {s.get('parity_gate')}"
assert rc == 0, f"casmi.e1.pcrank run: код {rc}"
assert s["done"] > 0, "ни одного запроса"
assert n_err <= MAX_ERR_FRAC * max(1, s["planned"]), f"ошибок {n_err} из {s['planned']}: {s.get('err_examples')}"
log("готово")
'''

RUN_EVAL = '''"""pcrank (docs/pcrank-plan.md): оценка по выходам шардов — casmi.e1.pcrank eval (политики, перекрёстный подбор,
бутстреп, вердикт GO / NO-GO) и shift (сдвиг признаков строк PubChem). Правится при копировании
(scripts/prepare_kaggle_pcrank.py)."""
N_SHARDS = __N_SHARDS__
EVAL_ARGS = __EVAL_ARGS__
ALLOW_MIXED_RANKERS = __ALLOW_MIXED_RANKERS__
EMBED = __EMBED__
''' + COMMON + '''
grp = sorted(glob.glob(f"{INPUT}/**/pcrank_groups_s*.parquet", recursive=True))
rws = sorted(glob.glob(f"{INPUT}/**/pcrank_rows_s*_p*.parquet", recursive=True))
sj = sorted(glob.glob(f"{INPUT}/**/pcrank_s*.json", recursive=True))
log("записей:", len(grp), "файлов | строк:", len(rws), "| сводок:", len(sj))
assert len(grp) == N_SHARDS == len(sj), f"шардов с записями {len(grp)} / сводок {len(sj)} ≠ {N_SHARDS}"
summ = {os.path.basename(p): {k: v for k, v in json.load(open(p)).items() if k in
        ("planned", "done", "errors", "n_rows", "by_cls", "runtime", "parity", "parity_gate", "ranker", "plan",
         "lib_max_aug_equal", "stopped_by_budget", "versions")} for p in sj}
json.dump(summ, open(f"{OUT}/pcrank_inputs.json", "w"), indent=1, ensure_ascii=False, default=str)
shas = {k: (v.get("ranker") or {}).get("sha256") for k, v in summ.items()}
plans = {k: v.get("plan") for k, v in summ.items()}
log("ранкеры шардов (sha256 бустеров):", shas, "| рецепты (plan):", plans)
assert ALLOW_MIXED_RANKERS or (None not in shas.values() and len(set(shas.values())) == 1), \
    f"шарды оценены разными ранкерами (или без sha256): {shas}"
assert len(set(plans.values())) == 1, f"шарды разных прогонов: {plans}"
subprocess.run([sys.executable, "-m", "casmi.e1.pcrank", "eval", "--groups", *grp, "--out", f"{OUT}/pcrank_report.json",
                "--md", f"{OUT}/pcrank_report.md", *EVAL_ARGS], env=env, check=True)
if rws:
    subprocess.run([sys.executable, "-m", "casmi.e1.pcrank", "shift", "--rows", *rws, "--out",
                    f"{OUT}/pcrank_shift.json"], env=env, check=True)
rep = json.load(open(f"{OUT}/pcrank_report.json"))
log("вердикт:", json.dumps(rep["verdict"], ensure_ascii=False, default=str)[:3000])
log("готово")
'''


def sha(rel: str) -> str:
    return hashlib.sha256((SRC / rel).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def dirty_embedded() -> list[str]:
    """Встраиваемые модули, которые расходятся с HEAD git (незакоммиченные правки — в том числе чужого пакета, например
    rank.py): кернел встроит рабочее дерево. Пересобирать папки кернелов сразу перед push, после коммитов владельцев."""
    import subprocess

    paths = [str(SRC / rel) for rel in EMBED]
    try:
        r = subprocess.run(["git", "-C", str(SRC.parent.parent), "status", "--porcelain", "--", *paths],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    return [ln[3:] for ln in r.stdout.splitlines() if ln.strip()]


def embed() -> dict:
    return {rel: (sha(rel), (SRC / rel).read_text(encoding="utf-8")) for rel in EMBED}


def fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tok = f"__{k}__"
        assert tpl.count(tok) == 1, tok
        tpl = tpl.replace(tok, repr(v))
    compile(tpl, "run.py", "exec")
    return tpl


def load_pseudo_keys(path: str | None) -> list[str]:
    from casmi import config

    p = Path(path) if path else config.artifacts_dir() / "pseudo" / "answers.csv"
    if not p.exists():
        raise SystemExit(f"нет {p}: передай --answers (answers.csv псевдотеста) или --no-pseudo")
    a = pd.read_csv(p)
    assert "metric_key" in a.columns, f"в {p} нет metric_key"
    return sorted(set(a["metric_key"].dropna().astype(str)))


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


def run_args(args, n_queries: int, hours: float) -> list[str]:
    from casmi.e1.pcrank import build_parser

    out = ["--n-queries", str(n_queries), "--hours", str(hours), "--seed", str(args.seed), "--class-mix", args.class_mix,
           "--cv-fold", str(args.cv_fold), "--cv-folds", str(args.cv_folds)]
    if args.cv_fold < 0:
        out.append("--allow-any-ranker")          # только для проверок: запросы без cv-фолда — утечка структур
    if args.workers:
        out += ["--workers", str(args.workers)]
    out += shlex.split(args.extra)
    build_parser().parse_args(["run", "--work", "w", "--out", "o", "--bank", "b", "--ranker", "r", "--pc-dir", "p", *out])
    return out


def rank_args(args) -> tuple[list[str], str]:
    """Аргументы train-ranker (без --rows / --groups / --out) и имя pickle. cv-фолд −1 (проверки) — ранкер без фолда 0."""
    from casmi.e1.pcrank import build_parser

    fold = max(args.cv_fold, 0)
    out = ["--cv-fold", str(fold), "--cv-folds", str(args.cv_folds), *shlex.split(args.rank_args)]
    ns = build_parser().parse_args(["train-ranker", "--rows", "r", "--groups", "g", "--out", "o", *out])
    assert ns.out == "o", "--out в --rank-args задаёт сборщик"
    return out, f"ranker_pcrank_cv{fold}.pkl"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--root", default=None, help="куда писать папки (по умолчанию artifacts/kaggle)")
    ap.add_argument("--prefix", default="casmi-pcrank")
    ap.add_argument("--code-slug", default="casmi-e1fpnet-code")
    ap.add_argument("--pool-dataset", default=POOL_DATASET)
    ap.add_argument("--pop-dataset", default=POP_DATASET)
    ap.add_argument("--rdkit-dataset", default="rdkit-wheel")
    ap.add_argument("--fpnet-kernel", default="casmi-e1fpnet-hs0", help="выход с H/holdout_H.pt и e1_split.parquet")
    ap.add_argument("--rank-prefix", default="casmi-e1sim", help="шарды симуляции E1 со строками ранкера (батч 1)")
    ap.add_argument("--rank-shards", type=int, default=6)
    ap.add_argument("--rank-args", default="--rounds 500 --seeds 0 1",
                    help="аргументы casmi.e1.pcrank train-ranker (строкой; --out/--cv-fold задаёт сборщик)")
    ap.add_argument("--cv-fold", type=int, default=0, help="cv-фолд оценки (−1 — без ограничения: только для проверок)")
    ap.add_argument("--cv-folds", type=int, default=4)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--n-queries", type=int, default=1000, help="запросов на шард")
    ap.add_argument("--hours", type=float, default=9.0, help="бюджет run шарда (без подготовки)")
    ap.add_argument("--workers", type=int, default=0, help="работников (0 — по числу ядер)")
    ap.add_argument("--seed", type=int, default=101, help="сид плана (батчи симуляции E1 — 0 и 1)")
    ap.add_argument("--class-mix", default="0.2,0.2,0.6")
    ap.add_argument("--extra", default="", help="доп. аргументы casmi.e1.pcrank run (строкой)")
    ap.add_argument("--prepare-args", default="", help="доп. аргументы casmi.e1.sim prepare (строкой)")
    ap.add_argument("--dev", action="store_true", help=f"один кернел <prefix>-dev: {DEV_QUERIES} запросов, {DEV_HOURS} ч")
    ap.add_argument("--eval", action="store_true", help="ещё кернел оценки <prefix>-eval")
    ap.add_argument("--eval-only", action="store_true", help="только кернел оценки")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-splits", action="store_true", help="без casmi-gen-data / casmi-train-base")
    ap.add_argument("--answers", default=None, help="answers.csv псевдотеста (metric_key)")
    ap.add_argument("--no-pseudo", action="store_true")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ ('' — по умолчанию Kaggle)")
    ap.add_argument("--allow-mixed-rankers", action="store_true",
                    help="кернел оценки не требует одного sha256 ранкера у всех шардов")
    ap.add_argument("--require-clean", action="store_true",
                    help="отказ, если встраиваемые модули расходятся с HEAD git (сборка прямо перед push)")
    args = ap.parse_args(argv)
    dirty = dirty_embedded()
    if dirty:
        msg = f"встраиваемые модули расходятся с HEAD git: {dirty} — кернел встроит рабочее дерево"
        if args.require_clean:
            raise SystemExit(msg)
        print("ВНИМАНИЕ:", msg, "(пересобрать папки перед push, после коммитов владельцев модулей)", file=sys.stderr)
    from casmi import config

    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    image = args.docker_image or None
    emb = embed()
    shard_slugs = [f"{args.prefix}-s{k}" for k in range(args.shards)]
    if not args.eval_only:
        n_q, hours, n_sh = ((DEV_QUERIES, min(args.hours, DEV_HOURS), 1) if args.dev
                            else (args.n_queries, args.hours, args.shards))
        assert hours + OVERHEAD_H <= SESSION_H, f"{hours} ч + {OVERHEAD_H} ч подготовки > сессии {SESSION_H} ч"
        excl = [] if args.no_pseudo else load_pseudo_keys(args.answers)
        splits = [] if args.no_splits else SPLITS
        ra, (rka, rk_out) = run_args(args, n_q, hours), rank_args(args)
        datasets = [f"{args.user}/{args.code_slug}", args.pool_dataset, f"{args.user}/{args.rdkit_dataset}", args.pop_dataset]
        kernels = [f"{args.user}/{args.fpnet_kernel}"] + [f"{args.user}/{args.rank_prefix}-s{k}" for k in range(args.rank_shards)]
        if splits:
            datasets.append(f"{args.user}/{SPLIT_DATASET}")
            kernels.append(f"{args.user}/{SPLIT_KERNEL}")
        slugs = [f"{args.prefix}-dev"] if args.dev else shard_slugs
        for k, slug in enumerate(slugs):
            run = fill(RUN_SHARD, SHARD=k, N_SHARDS=n_sh, RUN_ARGS=ra, PREPARE_ARGS=shlex.split(args.prepare_args),
                       RANK_ARGS=rka, RANK_OUT=rk_out, RANK_PREFIX=args.rank_prefix, RANK_SHARDS=args.rank_shards, EXCL_KEYS=excl,
                       SPLITS=splits, EMBED=emb)
            d = write(root, slug, run, kernel_meta(args.user, slug, datasets, kernels, image))
            print(f"шард {k}/{n_sh}: {d}  →  kaggle kernels push -p {d}")
        w = args.workers or 4
        est = n_q * SEC_PER_QUERY / w / 3600
        print(f"запросов {n_q} × {len(slugs)} (cv-фолд {args.cv_fold}, классы {args.class_mix}), бюджет run {hours} ч; "
              f"оценка до замера --dev ~{est:.1f} ч на шард при {w} работниках ({SEC_PER_QUERY:.0f} с/запрос); "
              f"ключей псевдотеста {len(excl)}; сплиты {splits}")
    if args.eval or args.eval_only:
        ea = ["--boot", str(args.boot)]
        run = fill(RUN_EVAL, N_SHARDS=args.shards, EVAL_ARGS=ea, ALLOW_MIXED_RANKERS=bool(args.allow_mixed_rankers),
                   EMBED=emb)
        meta = kernel_meta(args.user, f"{args.prefix}-eval", [f"{args.user}/{args.code_slug}"],
                           [f"{args.user}/{s}" for s in shard_slugs], image, competition=False)
        d = write(root, f"{args.prefix}-eval", run, meta)
        print(f"оценка: {d}  →  kaggle kernels push -p {d}  (после шардов {shard_slugs[0]}…{shard_slugs[-1]})")


if __name__ == "__main__":
    main(sys.argv[1:])
