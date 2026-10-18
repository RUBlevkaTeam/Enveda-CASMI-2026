"""BM1 (docs/benchmark-plan.md §3): CPU-кернел <user>/casmi-bench — данные офлайн-бенчмарка timsTOF (контракт K1).

  artifacts/kaggle/casmi-bench/ — run.py + kernel-metadata.json: script-кернел без GPU и интернета, образ закреплён
                                  (GOOD_IMAGE, как у E006: тем же pandas / pyarrow ноутбук бенчмарка читает выход).
Код встроен в run.py на момент сборки (sha256 сверяется в кернеле): scripts/build_bench.py (отбор, проверки контракта),
src/casmi/adducts.py и src/casmi/_official_metric.py (ключ v14 — та же функция, что у скорера; модули пакета, нужные
отбору) — датасет кода не нужен, версия кода в выходе однозначна (bench_info.json: build_bench_sha256,
versions.official_metric_sha256). RDKit 2026.3.3 — колесо из <user>/rdkit-wheel (PubChem, ключи v14, графы).
Входы (find — самый короткий путь по /kaggle/input, как в E006):
  данные соревнования (train.parquet, схема test.parquet); <user>/casmi-gen-data (splits__{npx,nph,npo,pcl}.parquet);
  <user>/casmi-static (structures.parquet, coconut.parquet, lit.parquet); <user>/casmi-msg-keys (msg_keys.parquet);
  ahmedberatozer/casmi26-v2-pool (pool_meta.parquet, train_structs.parquet); ahmedberatozer/casmi26-pubchem-tier
  (pc_mass / pc_off / pc_smiles.npy); prvsiyan/coconut-casmi26-candidates (coco_meta.pkl + coco_mass.npy);
  sergiomalv/casmi-chebi-lmsd-structures (bio_meta.pkl + bio_mass.npy); при --n-enveda > 0 — выход кернела
  <user>/casmi-train-base (art/splits/enveda.parquet).
Выход: шесть файлов K1 в корне /kaggle/working (bench_test.parquet, bench_sample_submission.csv, bench_answers.csv,
bench_drop.json, bench_mask.json, bench_info.json) — их подключает режим --bench сборщика E006; имена не совпадают ни с
одним find() ноутбука. Кернел падает (AssertionError) при нарушении контракта: недобор класса сверх --min-frac,
повтор molecule_id, запись пула той же метрической идентичности, что молекула 2b/3, вне маски, маска на молекуле 1/2,
оставшиеся после удаления строки (build_bench.check_*), файлы не по K1 (build_bench.verify_outputs, схема bench_test =
схема test.parquet).
Оценка: ~15–30 мин CPU (колонки train без пиков ~1–2 мин, строки запросов ~2 мин, PubChem ≲ 5 мин, ключи v14 и сверка
пулов и train по метрической идентичности ≲ 10 мин, таблицы пулов со SMILES ~1 мин), память ~4–6 ГБ (SMILES пулов v2,
COCONUT, bio и литслоя — ~1 ГБ).

  python scripts/prepare_kaggle_bench.py --user kratosyan [--seed 0] [--n1 60 --n2 170 --n2b 30 --n3 40] \\
      [--extra "--f-mh 0.8 --max-spec 12"]       # один флаг: --extra=--no-pc-all или --extra "--no-pc-all"
  kaggle kernels push -p artifacts/kaggle/casmi-bench          # публикация — только по согласию пользователя
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_bench  # noqa: E402

from casmi import config  # noqa: E402

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SLUG = "casmi-bench"
SPLITS = ["npx", "nph", "npo", "pcl"]
EXT_DATASETS = ["ahmedberatozer/casmi26-v2-pool", "ahmedberatozer/casmi26-pubchem-tier",
                "prvsiyan/coconut-casmi26-candidates", "sergiomalv/casmi-chebi-lmsd-structures"]
OWN_DATASETS = ["casmi-gen-data", "casmi-static", "casmi-msg-keys", "rdkit-wheel"]
EMBED = {"build_bench.py": ROOT / "scripts" / "build_bench.py", "casmi/__init__.py": None,
         "casmi/adducts.py": ROOT / "src" / "casmi" / "adducts.py",
         "casmi/_official_metric.py": ROOT / "src" / "casmi" / "_official_metric.py"}
INIT = '"""casmi (только adducts и копия официальной метрики — отбор бенчмарка, scripts/prepare_kaggle_bench.py)."""\n'

RUN = r'''"""Бенчмарк timsTOF (BM1, scripts/prepare_kaggle_bench.py): входы → build_bench.main → файлы K1 в OUT."""
import glob, hashlib, importlib, json, os, shutil, subprocess, sys, time
from importlib import metadata

T0 = time.time()
# пути переопределяются переменными окружения только в локальной проверке (tests/test_bench.py)
INPUT = os.environ.get("BENCH_INPUT", "/kaggle/input")
OUT = os.environ.get("BENCH_OUT", "/kaggle/working")
TMP = os.environ.get("BENCH_TMP", "/tmp")
SRC = __SRC__            # {путь в оверлее: текст} на момент сборки
SHA = __SHA__
ARGS = __ARGS__          # аргументы build_bench.py, кроме входов и --out
SPLITS = __SPLITS__      # обязательные сплиты
RDKIT = "2026.3.3"


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


def find(pattern, pred=None, need=True):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits or not need, f"нет {pattern} во входах {INPUT}"
    return hits[0] if hits else None


def ensure_rdkit():
    """RDKit 2026.3.3 из колеса rdkit-wheel, если в образе другой или нет (версия — по метаданным, без импорта: иначе
    в процессе осталась бы старая)."""
    try:
        have = metadata.version("rdkit")
    except metadata.PackageNotFoundError:
        have = None
    if have != RDKIT:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-{RDKIT}-*.whl", recursive=True) if tag in w]
        assert whl, f"нет колеса RDKit {RDKIT} ({tag}); в образе {have}"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
        importlib.invalidate_caches()
    log("rdkit:", have, "→", metadata.version("rdkit"))


def overlay():
    """build_bench.py + пакет casmi (adducts, _official_metric) в TMP/benchpkg; sha256 — как при сборке."""
    ovl = os.path.join(TMP, "benchpkg")
    shutil.rmtree(ovl, ignore_errors=True)
    for name, text in SRC.items():
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SHA[name], f"встроенный {name} повреждён"
        p = os.path.join(ovl, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    return ovl


ensure_rdkit()
sys.path.insert(0, overlay())
sys.dont_write_bytecode = True
import build_bench as bb

up = os.path.dirname
train = find("train.parquet", lambda p: os.path.exists(os.path.join(up(p), "test.parquet")))
test = os.path.join(up(train), "test.parquet")
files = {}
for p in sorted(glob.glob(f"{INPUT}/**/splits/*.parquet", recursive=True)
                + glob.glob(f"{INPUT}/**/splits__*.parquet", recursive=True), key=len):
    files.setdefault(os.path.basename(p).replace("splits__", "").removesuffix(".parquet"), p)
miss = [s for s in SPLITS if s not in files]
assert not miss, f"нет сплитов {miss} во входах: {files}"
pool = find("pool_meta.parquet", lambda p: os.path.exists(os.path.join(up(p), "train_structs.parquet")))
pc = find("pc_smiles.npy", lambda p: os.path.exists(os.path.join(up(p), "pc_mass.npy")))
inputs = dict(train=train, test=test, structures=find("structures.parquet"), msg_keys=find("msg_keys.parquet"),
              coconut=find("coconut.parquet"), coco_meta=find("coco_meta.pkl"), bio_meta=find("bio_meta.pkl"),
              v2_pool=up(pool), lit=find("lit.parquet"), pc_dir=up(pc))
log("входы:", json.dumps(inputs, ensure_ascii=False), "| сплиты:", json.dumps({s: files[s] for s in SPLITS}),
    "| cpu:", os.cpu_count())
argv = [x for k, v in inputs.items() for x in (f"--{k.replace('_', '-')}", v)]
argv += [x for s in SPLITS for x in ("--split", f"{s}={files[s]}")] + ["--out", OUT] + ARGS
info = bb.main(argv)
res = bb.verify_outputs(OUT, test)
log("контракт K1:", json.dumps(res, ensure_ascii=False))
log("классы × источники:", json.dumps(info["counts"]["cls_source"]), "| недобор:", json.dumps(info["shortfall"]))
log("страты:", {k: info["counts"][k] for k in ("mh_share", "no_mh", "no_mh_na", "polarity", "spectra_per_molecule")})
log("аддукты (спектры):", json.dumps(info["counts"]["adduct_spectra"]))
log("пулы по классам:", json.dumps(info["pools"]))
log("снятые молекулы:", info["rounds"], "раунд(ов),", json.dumps(info["excluded"], ensure_ascii=False))
log("PubChem:", json.dumps(info["pubchem"]), "| варианты в COCONUT/bio:", json.dumps(info["variants"]))
log("v14 ≠ K:", info["v14"]["differ"], "|", json.dumps({k: v for k, v in info["v14"].items() if k != "pairs"}))
log("удаление:", json.dumps(info["drop"]))
log("маски:", json.dumps(info["mask"]), "| сверка:", json.dumps(info["mask_check"]))
log("таблицы пулов:", json.dumps(info["pool_tables"], ensure_ascii=False))
log("сдвиг −e:", info["test"]["shifted"], "спектров |", json.dumps(info["test"]["shift_check"]))
log("лишние файлы в выходе:", sorted(set(os.listdir(OUT)) - set(bb.OUT_FILES)))
log("готово")
'''


def embedded() -> tuple[dict, dict]:
    src = {k: (p.read_text(encoding="utf-8") if p else INIT) for k, p in EMBED.items()}
    return src, {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in src.items()}


def fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tok = f"__{k}__"
        assert tok in tpl, tok
        tpl = tpl.replace(tok, repr(v))
    left = set(re.findall(r"__[A-Z][A-Z0-9_]*__", tpl))
    assert not left, f"незаполненные поля шаблона: {sorted(left)}"
    compile(tpl, "run.py", "exec")
    return tpl


def bench_args(args) -> list[str]:
    """Аргументы build_bench.py (кроме входов): разбираются его парсером при сборке — опечатка падает здесь, а не
    в кернеле."""
    out = ["--seed", str(args.seed), "--n1", str(args.n1), "--n2", str(args.n2), "--n2b", str(args.n2b),
           "--n3", str(args.n3), "--n-enveda", str(args.n_enveda)] + shlex.split(args.extra or "")
    dummy = ["--train", "t", "--test", "t", "--split", "npx=s", "--structures", "s", "--msg-keys", "m", "--out", "o"]
    try:
        build_bench.build_parser().parse_args(dummy + out)
    except SystemExit as e:
        raise SystemExit(f"аргументы build_bench не разбираются: {shlex.join(out)}") from e
    return out


def kernel_meta(args) -> dict:
    u = args.user
    meta = {"id": f"{u}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [f"{u}/{d}" for d in OWN_DATASETS] + EXT_DATASETS,
            "competition_sources": [COMPETITION],
            "kernel_sources": [f"{u}/{args.split_kernel}"] if args.n_enveda > 0 else [], "model_sources": []}
    if args.docker_image:
        meta["docker_image"] = args.docker_image
    return meta


def build(args) -> Path:
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    src, sha = embedded()
    splits = SPLITS + (["enveda"] if args.n_enveda > 0 else [])
    run = fill(RUN, SRC=src, SHA=sha, ARGS=bench_args(args), SPLITS=splits)
    d = root / args.slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(args), indent=1))
    print(f"бенчмарк BM1: {d} (build_bench sha256 {sha['build_bench.py'][:12]}…, сплиты {splits})")
    print(f"  →  kaggle kernels push -p {d}")
    return d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default=SLUG)
    ap.add_argument("--root", default=None, help="куда писать папку кернела (по умолчанию artifacts/kaggle)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n1", type=int, default=60)
    ap.add_argument("--n2", type=int, default=170)
    ap.add_argument("--n2b", type=int, default=30)
    ap.add_argument("--n3", type=int, default=40)
    ap.add_argument("--n-enveda", type=int, default=0,
                    help="страт синтетики enveda (вес 0): нужен выход casmi-train-base")
    ap.add_argument("--split-kernel", default="casmi-train-base")
    ap.add_argument("--extra", default="",
                    help="доп. аргументы build_bench.py (строкой), напр. --extra \"--f-mh 0.8 --max-spec 12\" "
                         "или --extra --no-pc-all")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ ('' — по умолчанию Kaggle)")
    return ap


def main(argv=None) -> Path:
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 1):          # --extra "--no-pc-all": значение с «-» без пробела argparse счёл бы флагом
        if argv[i] == "--extra":
            argv[i:i + 2] = [f"--extra={argv[i + 1]}"]
            break
    return build(build_parser().parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
