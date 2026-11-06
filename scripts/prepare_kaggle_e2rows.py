"""Kaggle-кернелы WP8b (docs/compliance-2026-10-15.md): строки ранкеров Engine 2 на наших holdout-FPNet — шарды
симуляции и сборка. Публикация (kernels push) — только по согласию пользователя / оркестратором.

Код встраивается в run.py текстом (словарь SOURCES): casmi/e2rows.py и scripts/e2_rows.py (наши), eng/pv.py, eng/pv_fp.py,
eng/casmi_engine.py — ячейка ENG_FILES ноутбука E006 (canqiang/casmi26-e006-window-40-ice-fallback-true; код prvsiyan и
megayak, Apache-2.0), без изменений. Датасет кода не нужен; чужого кода, кроме этих публичных модулей, нет.

Шард k (slug <prefix>-s<k>, по умолчанию casmi-e2rows-s<k>; --dev — один <prefix>-dev на DEV_QUERIES запросов), входы:
  - соревнование (train.parquet — библиотека и сырые пики запросов);
  - выход <user>/casmi-pvfp-data: pvfp/ds/spec.npz (six, is_val_f*), pvfp/up_train/fp_meta.pkl (ключи метрики, фолды,
    val наших сплитов), pvfp/pool_* (пул COCONUT ∪ train, 6 930 бит);
  - выход kartu72/casmi-pvfp-hold0 (--hold-kernel): fp_single_ours_h0.pt, fp_merged_ours_h0.pt — FPNet без фолда 0
    (--holdout-fold; фолд сверяется с meta.args чекпойнтов, запросы — только структуры этого фолда); --no-fp — без них;
  - prvsiyan/coconut-casmi26-candidates — только сверка fp_bits.npy с шириной пула (--no-coco — без);
  - <user>/rdkit-wheel и metric/rdkit-2026-3-3-wheel (RDKit 2026.3.3: ключи v14 меток и MetFrag-lite);
  - --bio <датасет> (по умолчанию sergiomalv/casmi-chebi-lmsd-structures, CC BY) — ChEBI / LIPID MAPS (bio_*) в пул:
    тот же пул, что у Engine 2 сборки m3 (--bio-src sergiomalv), иначе в окнах ±10 ppm рантайма были бы ложные
    кандидаты, которых ранкеры не видели; --no-bio — пул casmi-pvfp-data как есть (рецепт megayak: COCONUT ∪ train).
  Ключи псевдотеста (artifacts/pseudo/answers.csv) встраиваются: их структуры не берутся в запросы.
  --banks KERNEL (E2-BANKS, только с --no-fp): банки Engine 2 — выход нашего кернела банков KERNEL
    (scripts/prepare_kaggle_banks.py: coco_* + fp_bits + bio_* + e2banks_manifest.json) вместо prvsiyan / sergiomalv;
    данные — кернел pvfp, собранный на них же (--data-kernel casmi-pvfp-data-ob: prepare_kaggle_pvfp.py --banks).
    Шард (BANKS_BODY) проверяет: сторонних банков во входах нет, coco_fp / bio_fp — только из банка, sha256 файлов =
    манифесту, ширина = --banks-nbits, banks_key pvfp/e2banks_ref.json = banks_key банков; справка
    e2rows_banks_s<k>.json (banks_key; sha256 манифеста — только для сведения) — в выход. banks_key —
    scripts/e2banks_key.py: sha256 файлов банков и nbits, без изменчивых полей манифеста (повторный прогон кернела банков
    с теми же файлами — тот же ключ). Сборка сверяет справки шардов (один banks_key; справка без него — отказ) →
    e2rows_banks.json, его banks_key сверяет ячейка E2-BANKS ноутбука (prepare_kaggle_e006.py --e2-banks).
  Сверка данных: meta.data holdout-моделей ↔ pvfp/info.json (e2_rows.py run падает при расхождении; в --extra можно
  передать --allow-data-mismatch). Класс 1 enveda-запросов — --extra "--enveda-class1 lib" для A/B (по умолчанию query).
Выход шарда: e2rows_s<k>_p<NNN>.npz + .groups.parquet, e2rows_s<k>.json (переписывается после каждой части: partial).
Сборка (--merge / --merge-only, slug <prefix>, по умолчанию casmi-e2rows): входы — выходы шардов;
`e2_rows.py merge --cv 3 --fit-timing` → rank_train_ours.npz (≤ 150 000 строк, целые запросы), e2_pair_rows_ours.npz,
sim_rank_rows_nofp_ours.npz, e2rows_summary.json (CV по запросам: pv / ours / blend против f·z и библиотеки, по классам и
режимам; время обучения ранкеров рантайма), e2rows_groups.parquet, e2rows_inputs.json.
В run.py записан BUILD_ARGV — аргументы сборщика (без --root): tests/test_e2_rows.py пересобирает папки artifacts/kaggle
и сверяет побайтно (устаревшая папка — ошибка теста).

  python scripts/prepare_kaggle_e2rows.py --user kratosyan --dev                       # с/запрос на реальных данных
  python scripts/prepare_kaggle_e2rows.py --user kratosyan --shards 3 --n-queries 800 --hours 9.5 --merge
  for k in 0 1 2; do kaggle kernels push -p artifacts/kaggle/casmi-e2rows-s$k; done
  python scripts/prepare_kaggle_e2rows.py --user kratosyan --shards 3 --merge-only    # после шардов
  kaggle kernels push -p artifacts/kaggle/casmi-e2rows
  python scripts/prepare_kaggle_e2rows.py --user kratosyan --prefix casmi-e2rows-ob --data-kernel casmi-pvfp-data-ob \
      --banks casmi-e2banks --no-fp --folds 0 --shards 3 --n-queries 800 --hours 9.5 --merge --extra "--enveda-class1 lib"
Проверка без Kaggle: tests/test_e2_rows.py запускает оба run.py на синтетике (E2_INPUT / E2_OUT / E2_TMP).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
from pathlib import Path

import pandas as pd

import build_e2_banks as EB
import e2banks_key as BK
from casmi import config
from casmi import e2rows as R

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCO_DS = "prvsiyan/coconut-casmi26-candidates"
RDKIT_DS = "metric/rdkit-2026-3-3-wheel"
BIO_DS = "sergiomalv/casmi-chebi-lmsd-structures"   # ChEBI + LIPID MAPS пула Engine 2 сборки m3 (--bio-src sergiomalv)
HOLD_KERNEL = "kartu72/casmi-pvfp-hold0"
E006_NAME = "casmi26-e006-window-40-ice-fallback-true.ipynb"
# образ ноутбука E006 (GOOD_IMAGE в prepare_kaggle_e006.py / prepare_kaggle_pvfp.py): Python 3.12, numba, torch, sklearn
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SESSION_H, OVERHEAD_H = 11.8, 0.6           # сессия 12 ч; библиотека, индекс, пул, модели ≤ 0.6 ч
DEV_QUERIES, DEV_HOURS = 40, 1.0

COMMON = r'''
import glob, json, os, subprocess, sys, time

INPUT = os.environ.get("E2_INPUT", "/kaggle/input")
OUT = os.environ.get("E2_OUT", "/kaggle/working")
TMP = os.environ.get("E2_TMP", "/tmp")
CODE = os.path.join(TMP, "e2rows_code")
T0 = time.time()
for _rel, _src in SOURCES.items():
    _p = os.path.join(CODE, _rel)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(_src)
os.makedirs(OUT, exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=CODE, NUMBA_CACHE_DIR=os.path.join(TMP, "numba_cache"))


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def one(pattern, pred=None):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits, f"нет {pattern} во входах {INPUT}"
    return hits[0]


up2 = lambda p: os.path.dirname(os.path.dirname(p))
'''

SHARD_BODY = r'''
try:
    import rdkit
    rdv = rdkit.__version__
except ImportError:
    rdv = None
if rdv != "2026.03.3":   # ключи v14 меток и фрагменты MetFrag-lite — той же сборкой, что скорер и пул
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit 2026.3.3 ({tag}); в образе {rdv}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True, text=True)
assert r.stdout.strip() == "2026.03.3", r.stdout + r.stderr[-500:]
log("rdkit", r.stdout.strip(), "| cpu", os.cpu_count())

# данные соревнования — рядом test.parquet
train = one("train.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "test.parquet")))
pvfp = up2(one("ds/spec.npz", lambda p: os.path.exists(os.path.join(up2(p), "pool_fp.npy"))))
models = []
if CFG["fold"] is not None:
    hits = sorted(glob.glob(f"{INPUT}/**/fp_*_h{CFG['fold']}.pt", recursive=True))
    single = [h for h in hits if "merged" not in os.path.basename(h)]
    merged = [h for h in hits if "merged" in os.path.basename(h)]
    assert len(single) == 1 and len(merged) == 1, f"нужны одна single и одна merged holdout-модель: {hits}"
    models = single + merged
    summ = glob.glob(f"{INPUT}/**/pvfp_summary.json", recursive=True)
    if summ:
        log("модели:", {k: (v.get("best_hardneg_top1"), v.get("passed")) for k, v in json.load(open(summ[0])).items()})
bio = os.path.dirname(one("bio_fp.npy")) if CFG["bio"] else None
if CFG["coco_check"]:
    import pickle
    import numpy as np
    bits = np.load(one("fp_bits.npy", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "coco_fp.npy"))))
    nb = pickle.load(open(os.path.join(pvfp, "pool_meta.pkl"), "rb"))["nbits"]
    assert len(bits) == nb, f"fp_bits COCONUT {len(bits)} ≠ биты пула {nb}"
    log("fp_bits COCONUT = биты пула:", nb)
excl = os.path.join(TMP, "e2rows_exclude_keys.txt")
with open(excl, "w") as f:
    f.write("\n".join(EXCL_KEYS))
log("train:", train, "| pvfp:", pvfp, "| models:", models, "| bio:", bio, "| ключей исключения:", len(EXCL_KEYS))
cmd = [sys.executable, os.path.join(CODE, "e2_rows.py"), "run", "--train", train, "--pvfp", pvfp,
       "--engine-dir", os.path.join(CODE, "eng"), "--out", OUT, "--shard", str(SHARD), "--n-shards", str(N_SHARDS),
       "--exclude-keys", excl]
cmd += ["--models", *models] if models else ["--no-fp"]
cmd += ["--bio", bio] if bio else []
cmd += RUN_ARGS
log("run:", " ".join(cmd))
rc = subprocess.call(cmd, env=ENV)
s = json.load(open(os.path.join(OUT, f"e2rows_s{SHARD}.json")))
n_err = sum(s.get("errors", {}).values())
log("итог:", json.dumps({k: s.get(k) for k in ("universe", "plan", "done", "n_rows", "errors", "err_examples",
                                                "stats", "sec_per_query", "queries_per_hour", "stopped_by_budget",
                                                "frag_pool", "diag", "models", "data_pvfp", "pool", "versions")},
                        ensure_ascii=False, default=str))
assert rc == 0, f"e2_rows.py run: код {rc}"
assert not s.get("partial"), "json шарда помечен partial"
assert s["done"] > 0, "ни одного запроса"
assert n_err <= MAX_ERR_FRAC * max(1, s["plan"]["planned"]), f"ошибок {n_err}: {s.get('err_examples')}"
if CFG["fold"] is not None:
    assert all(m["holdout_fold"] == CFG["fold"] for m in s["models"]["models"]), s["models"]
    assert s["models"]["data_checked"], "данные моделей не сверены с pvfp/info.json"
if CFG["bio"]:
    assert s["pool"]["n_bio"] > 0, "bio подключён, но в пул не добавлено ни одной структуры"
log("готово")
'''

# E2-BANKS (--banks): между COMMON и SHARD_BODY шарда / перед MERGE_BODY сборки. Банки сверяются по banks_key —
# e2banks_key (BK.BANKS_KEY_SRC, тот же текст в кернеле pvfp-data-ob и ячейке E2-BANKS ноутбука), не по sha256 манифеста
BANKS_BODY = r'''
import hashlib


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

''' + BK.BANKS_KEY_SRC + r'''

# E2-BANKS: банки Engine 2 — только выход CFG["banks"] (coco_* + fp_bits + bio_* + манифест), сторонних нет; данные
# pvfp собраны на этих же банках (banks_key pvfp/e2banks_ref.json); справка шарда — e2rows_banks_s<k>.json (её сверяет
# сборка). banks_key — sha256 файлов банков и nbits: изменчивые поля манифеста (created_utc, даты / ETag источников) в
# него не входят, так что перезапуск кернела банков с теми же файлами цепочку не рвёт, а другие файлы — отказ
_third = sorted({h for s in CFG["banks_dropped"] for pat in ("{i}/{s}", "{i}/*/{s}", "{i}/*/*/{s}")
                 for h in glob.glob(pat.format(i=INPUT, s=s)) if os.path.isdir(h)})
assert not _third, f"подключены сторонние банки Engine 2: {_third}"
_man = glob.glob(f"{INPUT}/**/{CFG['banks_manifest']}", recursive=True)
assert len(_man) == 1, f"манифест банков: {_man}"
banks = os.path.dirname(_man[0])
assert CFG["banks"].split("/")[1] in banks.split(os.sep), (banks, CFG["banks"])
for _f in ("coco_fp.npy", "bio_fp.npy"):
    _h = sorted(glob.glob(f"{INPUT}/**/{_f}", recursive=True))
    assert _h == [os.path.join(banks, _f)], f"{_f} во входах: {_h}"
manifest = json.load(open(_man[0]))
banks_key = e2banks_key(manifest)
_bad = [f for f, r in manifest["files"].items() if sha256f(os.path.join(banks, f)) != r["sha256"]]
assert not _bad, f"sha256 банков ≠ манифесту: {_bad}"
assert manifest["nbits"] == CFG["banks_nbits"], (manifest["nbits"], CFG["banks_nbits"])
_pv = up2(one("ds/spec.npz", lambda p: os.path.exists(os.path.join(up2(p), "pool_fp.npy"))))
_ref = json.load(open(os.path.join(_pv, "e2banks_ref.json")))
_info = json.load(open(os.path.join(_pv, "info.json")))
banks_rec = dict(kernel=CFG["banks"], dir=banks, banks_key=banks_key, manifest_sha256=sha256f(_man[0]),
                 nbits=manifest["nbits"], coco_rows=manifest["coco"]["rows"], bio_rows=manifest["bio"]["rows"],
                 pvfp=_pv)
assert _ref.get("banks_key"), ("pvfp/e2banks_ref.json без banks_key: данные собраны прежним кернелом pvfp-data-ob "
                               "(сверка по sha256 манифеста) — пересоберите его (prepare_kaggle_pvfp.py --banks): "
                               f"{_ref}")
assert _ref["banks_key"] == banks_key, f"pvfp собраны на других банках (banks_key {banks_key}): {_ref}"
assert (_info["pool_coconut"] == banks_rec["coco_rows"] and _info["pool_bio"] == 0
        and _info["nbits"] == banks_rec["nbits"]), {k: _info.get(k) for k in ("pool_coconut", "pool_bio", "nbits")}
with open(os.path.join(OUT, f"e2rows_banks_s{SHARD}.json"), "w") as f:
    json.dump(banks_rec, f, indent=1)
log("банки:", json.dumps(banks_rec, ensure_ascii=False))
'''

# сборка: один banks_key у всех шардов (sha256 их манифестов могут различаться — перезапуск кернела банков с теми же
# файлами; в e2rows_banks.json — только для сведения); справка шарда без banks_key (прежний формат) — отказ
BANKS_MERGE_BODY = r'''
_bj = sorted(glob.glob(f"{INPUT}/**/e2rows_banks_s*.json", recursive=True))
_b = {os.path.basename(p): json.load(open(p)) for p in _bj}
assert len(_b) == N_SHARDS, f"справок о банках {len(_b)} ≠ {N_SHARDS}: {_bj}"
_old = sorted(k for k, v in _b.items() if not v.get("banks_key"))
assert not _old, (f"справки шардов без banks_key: {_old} — шарды собраны прежним prepare_kaggle_e2rows.py (сверка по "
                  "sha256 манифеста); пересоберите шарды (--banks)")
_key = {v["banks_key"] for v in _b.values()}
assert len(_key) == 1 and all(v["kernel"] == BANKS for v in _b.values()), f"шарды на разных банках: {_b}"
_key = _key.pop()
_msha = sorted({str(v.get("manifest_sha256")) for v in _b.values()})      # для сведения
with open(os.path.join(OUT, "e2rows_banks.json"), "w") as f:
    json.dump(dict(kernel=BANKS, banks_key=_key, manifest_sha256=_msha, shards=_b), f, indent=1, ensure_ascii=False)
log("банки шардов:", BANKS, "| banks_key", _key)
'''

MERGE_BODY = r'''
sims = sorted(glob.glob(f"{INPUT}/**/e2rows_s*.json", recursive=True))
shards = sorted({os.path.basename(p)[len("e2rows_s"):-len(".json")] for p in sims})
log("шарды:", shards, "| cpu:", os.cpu_count())
assert len(shards) == N_SHARDS, f"шардов {len(shards)} ≠ {N_SHARDS}: {sims}"
inputs = {os.path.basename(p): {k: v for k, v in json.load(open(p)).items()
                                if k in ("plan", "done", "n_rows", "errors", "stats", "sec_per_query", "diag", "fp",
                                         "fp_fold", "models", "universe", "stopped_by_budget", "versions", "engine",
                                         "partial", "frag_pool", "pool", "data_pvfp", "cfg")}
          for p in sims}
partial = sorted(k for k, v in inputs.items() if v.get("partial"))
if partial:   # шард не дошёл до конца (сессия оборвалась): его целые части берутся, но это видно в итоге
    log("ВНИМАНИЕ: шарды с partial = true:", partial)
fp = {v["fp"] for v in inputs.values()}
assert len(fp) == 1, f"шарды с FP и без: {fp}"
eng = {json.dumps(v["engine"], sort_keys=True) for v in inputs.values()}
assert len(eng) == 1, f"шарды на разных исходниках движка: {eng}"
json.dump(inputs, open(os.path.join(OUT, "e2rows_inputs.json"), "w"), indent=1, ensure_ascii=False, default=str)
cmd = [sys.executable, os.path.join(CODE, "e2_rows.py"), "merge", "--parts", f"{INPUT}/**/e2rows_s*_p*.npz",
       "--out", OUT, "--engine-dir", os.path.join(CODE, "eng"), *MERGE_ARGS]
log("merge:", " ".join(cmd))
subprocess.run(cmd, env=ENV, check=True)
subprocess.run([sys.executable, os.path.join(CODE, "e2_rows.py"), "check", OUT], env=ENV, check=True)
s = json.load(open(os.path.join(OUT, "e2rows_summary.json")))
log("файлы:", s["files"], "| строк", s["rows"], "| групп", s["groups"], "| pv:", s.get("pv_rows"), "| partial:", partial)
log("CV:", json.dumps(s.get("cv"), ensure_ascii=False))
log("обучение ранкеров:", json.dumps(s.get("fit_timing"), ensure_ascii=False))
log("готово")
'''


def default_e006() -> Path:
    return config.artifacts_dir() / "kaggle" / "e006_src" / E006_NAME


def sources(e006: Path) -> dict[str, str]:
    root = config.PROJECT_ROOT
    src = {"casmi/__init__.py": "", "casmi/e2rows.py": (root / "src" / "casmi" / "e2rows.py").read_text(),
           "e2_rows.py": (root / "scripts" / "e2_rows.py").read_text()}
    src.update({f"eng/{k}": v for k, v in R.engine_sources(e006).items()})
    return src


def load_pseudo_keys(path: str | None) -> list[str]:
    p = Path(path) if path else config.artifacts_dir() / "pseudo" / "answers.csv"
    if not p.exists():
        raise SystemExit(f"нет {p}: передай --answers (answers.csv псевдотеста) или --no-pseudo")
    a = pd.read_csv(p)
    assert "metric_key" in a.columns, f"в {p} нет metric_key"
    return sorted(set(a["metric_key"].dropna().astype(str)))


def build_argv_of(argv: list[str]) -> list[str]:
    """Аргументы сборщика без --root (папки пересобираются тестом в другой каталог и сверяются побайтно)."""
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
        elif x == "--root":
            skip = True
        elif not x.startswith("--root="):
            out.append(x)
    return out


def head(doc: str, consts: dict) -> str:
    return f'"""{doc}"""\n' + "".join(f"{k} = {v!r}\n" for k, v in consts.items())


def kernel_meta(user: str, slug: str, datasets: list[str], kernels: list[str], image: str | None, gpu: bool,
                competition: bool = True) -> dict:
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": datasets, "competition_sources": [COMPETITION] if competition else [],
            "kernel_sources": kernels, "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    if image:
        meta["docker_image"] = image
    return meta


def write(root: Path, slug: str, run: str, meta: dict) -> Path:
    compile(run, f"{slug}/run.py", "exec")
    d = root / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return d


def run_args(args, n_queries: int, hours: float) -> list[str]:
    out = ["--n-queries", str(n_queries), "--hours", str(hours), "--seed", str(args.seed), "--w-np", str(args.w_np),
           "--p-enveda", str(args.p_enveda)]
    if args.no_fp:
        out += ["--folds", *[str(f) for f in args.folds]]
    if args.workers:
        out += ["--workers", str(args.workers)]
    out += shlex.split(args.extra)
    R.build_parser().parse_args(["run", "--train", "t", "--pvfp", "p", "--engine-dir", "e", "--out", "o",
                                 *(["--no-fp"] if args.no_fp else ["--models", "a", "b"]), *out])   # проверка
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--root", default=None, help="куда писать папки (по умолчанию artifacts/kaggle)")
    ap.add_argument("--prefix", default="casmi-e2rows", help="slug шардов <prefix>-s<k>, сборки — <prefix>")
    ap.add_argument("--e006-src", default=None, help=f"скачанный .ipynb E006 (по умолчанию artifacts/kaggle/e006_src/{E006_NAME})")
    ap.add_argument("--data-kernel", default="casmi-pvfp-data", help="кернел данных FPNet E2 (<user>/…)")
    ap.add_argument("--hold-kernel", default=HOLD_KERNEL, help="выход с fp_*_h<K>.pt (владелец/slug)")
    ap.add_argument("--holdout-fold", type=int, default=0)
    ap.add_argument("--no-fp", action="store_true", help="без FP-моделей: только nofp-строки (фолды — --folds)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="--no-fp: фолды структур запросов")
    ap.add_argument("--bio", default=None,
                    help=f"датасет ChEBI / LIPID MAPS (bio_*) для пула (как Engine 2 рантайма; по умолчанию {BIO_DS})")
    ap.add_argument("--no-bio", action="store_true", help="без ChEBI / LIPID MAPS: пул casmi-pvfp-data как есть")
    ap.add_argument("--no-coco", action="store_true", help="без сверки fp_bits с COCONUT prvsiyan")
    ap.add_argument("--banks", default=None, metavar="KERNEL",
                    help="E2-BANKS: банки Engine 2 (COCONUT, fp_bits, ChEBI / LIPID MAPS) — выход нашего кернела банков "
                         "(слаг или '<owner>/<слаг>'; scripts/prepare_kaggle_banks.py); только с --no-fp и "
                         "--data-kernel, собранным на них же (prepare_kaggle_pvfp.py --banks)")
    ap.add_argument("--banks-nbits", type=int, default=EB.NBITS, help="--banks: ширина fp_bits банков (тесты)")
    ap.add_argument("--rdkit-dataset", default="rdkit-wheel")
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--n-queries", type=int, default=1200, help="запросов на шард")
    ap.add_argument("--hours", type=float, default=9.5, help="бюджет run шарда (новые пачки не берутся после него)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-np", type=float, default=2.0)
    ap.add_argument("--p-enveda", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--extra", default="", help="доп. аргументы e2_rows.py run (строкой)")
    ap.add_argument("--npex-base", default=None, metavar="PREFIX",
                    help="c23: только последний шард, запросы enveda-np-examples (scripts/e2_rows_npex.py); сборка берёт ещё шарды PREFIX")
    ap.add_argument("--gpu", action="store_true", help="шарды на T4 (FPNet на cuda); по умолчанию CPU")
    ap.add_argument("--dev", action="store_true", help=f"один кернел <prefix>-dev: {DEV_QUERIES} запросов, {DEV_HOURS} ч")
    ap.add_argument("--answers", default=None, help="answers.csv псевдотеста (metric_key)")
    ap.add_argument("--no-pseudo", action="store_true")
    ap.add_argument("--merge", action="store_true", help="ещё кернел сборки")
    ap.add_argument("--merge-only", action="store_true", help="только кернел сборки")
    ap.add_argument("--merge-args", default="--cv 3 --cv-iter 200 --fit-timing",
                    help="аргументы e2_rows.py merge (строкой)")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ ('' — по умолчанию Kaggle)")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(argv)
    bio_explicit = args.bio is not None
    if args.bio is None:
        args.bio = BIO_DS
    if args.no_bio:
        args.bio = None
    banks_ref = None
    if args.banks is not None:                  # E2-BANKS: банки Engine 2 — наш кернел
        if not args.banks or len(args.banks.split("/")) > 2 or not all(args.banks.split("/")):
            ap.error(f"--banks: слаг кернела банков или '<owner>/<слаг>': {args.banks!r}")
        if not args.no_fp:
            ap.error("--banks требует --no-fp: holdout-FPNet обучены на пуле prvsiyan (их биты — не биты наших банков)")
        if args.no_bio or args.no_coco or bio_explicit:
            ap.error("--banks: ChEBI / LIPID MAPS и COCONUT — из кернела банков (--no-bio, --no-coco, --bio с ним нельзя)")
        if args.data_kernel.split("/")[-1] == "casmi-pvfp-data":
            ap.error("--banks с --data-kernel casmi-pvfp-data: его пул — COCONUT prvsiyan; нужен кернел данных, собранный "
                     "на этих банках (prepare_kaggle_pvfp.py --stage data --banks, casmi-pvfp-data-ob)")
        banks_ref = args.banks if "/" in args.banks else f"{args.user}/{args.banks}"
    build_argv = build_argv_of(argv)
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    image = args.docker_image or None
    e006 = Path(args.e006_src) if args.e006_src else default_e006()
    if not e006.is_file():
        raise SystemExit(f"нет {e006}: скачанный ноутбук E006 (kaggle kernels pull -m), --e006-src")
    src = sources(e006)
    u = args.user
    shard_slugs = [f"{args.prefix}-s{k}" for k in range(args.shards)]
    merge_slugs = shard_slugs
    if args.npex_base:                          # части шардов PREFIX + один шард enveda-np-examples под следующим номером
        src["e2_rows_npex.py"] = (config.PROJECT_ROOT / "scripts" / "e2_rows_npex.py").read_text()
        merge_slugs = [f"{args.npex_base}-s{k}" for k in range(args.shards - 1)] + shard_slugs[-1:]
    if not args.merge_only:
        n_q, hours, n_sh = ((DEV_QUERIES, min(args.hours, DEV_HOURS), 1) if args.dev
                            else (args.n_queries, args.hours, args.shards))
        assert hours + OVERHEAD_H <= SESSION_H, f"{hours} ч + {OVERHEAD_H} ч подготовки > сессии {SESSION_H} ч"
        excl = [] if args.no_pseudo else load_pseudo_keys(args.answers)
        ra = run_args(args, n_q, hours)
        if banks_ref:                           # E2-BANKS: банки — kernel_sources, сторонних датасетов нет
            cfg = dict(fold=None, bio=True, coco_check=True, banks=banks_ref, banks_nbits=args.banks_nbits,
                       banks_dropped=list(EB.THIRD_PARTY_DIRS), banks_manifest=EB.MANIFEST)
            datasets = [f"{u}/{args.rdkit_dataset}", RDKIT_DS]
            kernels = [f"{u}/{args.data_kernel}", banks_ref]
            assert not set(datasets) & set(EB.THIRD_PARTY), datasets
        else:
            cfg = dict(fold=None if args.no_fp else args.holdout_fold, bio=bool(args.bio), coco_check=not args.no_coco)
            datasets = ([] if args.no_coco else [COCO_DS]) + [f"{u}/{args.rdkit_dataset}", RDKIT_DS] + \
                ([args.bio] if args.bio else [])
            kernels = [f"{u}/{args.data_kernel}"] + ([] if args.no_fp else [args.hold_kernel])
        slugs = [f"{args.prefix}-dev"] if args.dev else shard_slugs
        for k, slug in enumerate(slugs):
            if args.npex_base and k < args.shards - 1:
                continue
            doc = (f"Строки ранкеров Engine 2 (WP8b), шард {k} из {n_sh}: e2_rows.py run (casmi.e2rows, встроен) поверх "
                   "движка Engine 2 из ноутбука E006 (casmi_engine / pv / pv_fp — код prvsiyan и megayak, Apache-2.0, "
                   "без изменений) на holdout-FPNet "
                   + ("— нет (--no-fp)" if args.no_fp else f"{args.hold_kernel} (фолд {args.holdout_fold})")
                   + (f"; банки Engine 2 — {banks_ref}" if banks_ref else "")
                   + ". Собран scripts/prepare_kaggle_e2rows.py.")
            run = head(doc, dict(BUILD_ARGV=build_argv, SOURCES=src, SHARD=k, N_SHARDS=n_sh, RUN_ARGS=ra, CFG=cfg,
                                 EXCL_KEYS=excl, MAX_ERR_FRAC=0.02)) + COMMON + (BANKS_BODY if banks_ref else "") \
                + (SHARD_BODY.replace('"e2_rows.py"), "run"', '"e2_rows_npex.py"), "run"') if args.npex_base else SHARD_BODY)
            d = write(root, slug, run, kernel_meta(u, slug, datasets, kernels, image, args.gpu))
            print(f"шард {k}/{n_sh}: {d}  →  kaggle kernels push -p {d}")
        print(f"запросов {n_q} × {len(slugs)}, бюджет {hours} ч, {'GPU' if args.gpu else 'CPU'}; FP: "
              f"{'нет' if args.no_fp else args.hold_kernel + ' фолд ' + str(args.holdout_fold)}; псевдотест {len(excl)}")
    if args.merge or args.merge_only:
        ma = shlex.split(args.merge_args)
        R.build_parser().parse_args(["merge", "--parts", "x", "--out", "o", *ma])
        doc = ("Сборка строк Engine 2 (WP8b): части шардов " + ", ".join(shard_slugs) + " → " + ", ".join(R.OUTPUT_NAMES)
               + " (+ CV, время обучения ранкеров" + (f"; справки шардов о банках {banks_ref} → e2rows_banks.json"
                                                       if banks_ref else "")
               + "). Собран scripts/prepare_kaggle_e2rows.py.")
        consts = dict(BUILD_ARGV=build_argv, SOURCES=src, N_SHARDS=args.shards, MERGE_ARGS=ma)
        if banks_ref:                           # E2-BANKS: справки шардов о банках → e2rows_banks.json
            consts["BANKS"] = banks_ref
        run = head(doc, consts) + COMMON + (BANKS_MERGE_BODY if banks_ref else "") + MERGE_BODY
        meta = kernel_meta(u, args.prefix, [], [f"{u}/{s}" for s in merge_slugs], image, False, competition=False)
        d = write(root, args.prefix, run, meta)
        print(f"сборка: {d}  →  kaggle kernels push -p {d}  (после {shard_slugs[0]}…{shard_slugs[-1]})")


if __name__ == "__main__":
    main()
