"""Kaggle-кернел E2-BANKS (docs/compliance-2026-10-23.md, §«Свои банки Engine 2»): банки кандидатов Engine 2 — COCONUT
(coco_* + fp_bits.npy) и ChEBI + LIPID MAPS (bio_*) — нашим кодом scripts/build_e2_banks.py из официальных
файлов источников вместо prvsiyan/coconut-casmi26-candidates и sergiomalv/casmi-chebi-lmsd-structures (у них нет кода
сборки; решение организаторов 22.10 о промежуточных данных). Публикация (kernels push) — только по согласию пользователя /
оркестратором; --public (кернел публичный — код сборки виден всем) — решение пользователя: без него кернел и код сборки
приватные, и описания m12 / c12 не называют код публичным.

Код встраивается в run.py текстом (SOURCES: build_e2_banks.py) — датасет кода не нужен, чужого кода нет.
Кернел <user>/casmi-e2banks (CPU, интернет включён, образ GOOD_IMAGE prepare_kaggle_e2rows), входы:
  - соревнование (train.parquet — ключи inchikey14 и SMILES структур: выбор битов и исключение структур train);
  - <user>/rdkit-wheel и metric/rdkit-2026-3-3-wheel (RDKit 2026.3.3, как у скорера и движка E006);
  - из сети (CFG["sources"], закреплённые URL): COCONUT 2026-09 полный CSV (CC0; размер архива, размер и sha256 CSV-члена
    закреплены), ChEBI release 255 из неизменяемого архива EBI (CC BY 4.0; размер закреплён), LIPID MAPS LMSD (CC BY 4.0;
    архива нет — sha256, Last-Modified и дата скачивания записываются в манифест).
Выход /kaggle/working — ровно CFG["outputs"]: coco_fp.npy, coco_mass.npy, coco_meta.pkl, fp_bits.npy, bio_fp.npy,
bio_mass.npy, bio_meta.pkl, e2banks_manifest.json (~0.45 ГБ); исходники и train в выход не попадают (проверка списка).
Итог в логе: «E2BANKS VERDICT OK | fp_bits … | coco … | bio … | lmsd sha=… last_modified=…».
Время: ~30–45 мин (скачивание ~0.4 ГБ 2–5 мин, фингерпринты train ~3 мин, COCONUT ~12–15 мин, ChEBI + LMSD ~5–8 мин);
ОЗУ < 8 ГБ. В run.py записан BUILD_ARGV (аргументы сборщика без --root): tests/test_e2_banks.py пересобирает папку
artifacts/kaggle/casmi-e2banks и сверяет побайтно.

  python scripts/prepare_kaggle_banks.py --user kratosyan          # → artifacts/kaggle/casmi-e2banks
  kaggle kernels push -p artifacts/kaggle/casmi-e2banks            # затем pvfp_data_ob, casmi-e2rows-ob-s*, сборка
Проверка без Kaggle: tests/test_e2_banks.py запускает run.py на синтетике (BANKS_INPUT / BANKS_OUT / BANKS_TMP,
BANKS_SRC — каталог с готовыми файлами источников вместо сети; сборка --no-pins).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import build_e2_banks as EB
from casmi import config
from prepare_kaggle_e2rows import COMPETITION, GOOD_IMAGE, RDKIT_DS, build_argv_of

SLUG = "casmi-e2banks"
RDKIT_VERSION = "2026.03.3"
SOURCES_CFG = {
    "coconut": {"url": "https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv-09-2026.zip",
                "file": "coconut_csv-09-2026.zip", "release": "COCONUT 2026-09 (full CSV)", "licence": "CC0 1.0",
                "bytes": 247982286, "member_bytes": 699943510,
                "member_sha256": "1360a7f38a134328c8759aa8a6762a24cccdc974d6fce51db710dd1283d9da75"},
    "chebi": {"url": "https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel255/SDF/chebi.sdf.gz", "file": "chebi.sdf.gz",
              "release": "ChEBI rel255 (2026-09-09)", "licence": "CC BY 4.0", "bytes": 145814280},
    "lmsd": {"url": "https://www.lipidmaps.org/files/?file=LMSD&ext=sdf.zip", "file": "LMSD.sdf.zip",
             "release": "LIPID MAPS LMSD (live, no archive: date and sha256 recorded)", "licence": "CC BY 4.0"}}
PINS = ("bytes", "member_bytes", "member_sha256")

COMMON = r'''
import glob, hashlib, json, os, subprocess, sys, time, urllib.request
from datetime import datetime, timezone

INPUT = os.environ.get("BANKS_INPUT", "/kaggle/input")
OUT = os.environ.get("BANKS_OUT", "/kaggle/working")
TMP = os.environ.get("BANKS_TMP", "/tmp")
SRC_DIR = os.environ.get("BANKS_SRC")             # только тесты: каталог с готовыми файлами источников, без сети
CODE = os.path.join(TMP, "e2banks_code")
T0 = time.time()
for _rel, _src in SOURCES.items():
    _p = os.path.join(CODE, _rel)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(_src)
os.makedirs(OUT, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def one(pattern, pred=None):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits, f"нет {pattern} во входах {INPUT}"
    return hits[0]


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest, tries=4, timeout=600):
    """url → файл dest (имя задано явно: у LMSD путь URL — /files). HTML вместо файла и недокачка — ошибка; повторы с
    паузой. → заголовки ответа (Last-Modified, ETag, Content-Length) и итоговый URL после редиректов."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    errors = []
    for attempt in range(tries):
        part = dest + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (casmi e2banks)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                total, n, mark = r.headers.get("Content-Length"), 0, 0
                hdr = dict(last_modified=r.headers.get("Last-Modified"), etag=r.headers.get("ETag"),
                           content_length=total, final_url=r.geturl())
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
                    if n - mark >= 100 << 20:
                        mark = n
                        log(f"  {n / 1e6:.0f} / {int(total) / 1e6 if total else float('nan'):.0f} МБ")
            with open(part, "rb") as f:
                head = f.read(256).lstrip().lower()
            if head.startswith(b"<"):
                raise ValueError(f"вместо файла пришла HTML-страница ({n} байт)")
            if total and n != int(total):
                raise ValueError(f"скачано {n} байт из {total}")
            os.replace(part, dest)
            return hdr
        except Exception as e:
            errors.append(f"[{attempt + 1}] {e!r}")
            log("  ошибка:", url, errors[-1])
            if os.path.exists(part):
                os.remove(part)
            if attempt + 1 < tries:
                time.sleep(10 * (attempt + 1))
    raise RuntimeError("не скачалось: " + " | ".join(errors))
'''

BODY = r'''
try:
    import rdkit
    rdv = rdkit.__version__
except ImportError:
    rdv = None
if rdv != RDKIT_VERSION:   # ключи InChIKey14 и фингерпринты — той же сборкой, что движок E006 и скорер
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit 2026.3.3 ({tag}); в образе {rdv}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True, text=True)
assert r.stdout.strip() == RDKIT_VERSION, r.stdout + r.stderr[-500:]
log("rdkit", r.stdout.strip(), "| cpu", os.cpu_count())

# данные соревнования — рядом test.parquet
train = one("train.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "test.parquet")))
log("train:", train)

# источники: закреплённые URL (или BANKS_SRC в тестах); размер, sha256, заголовки — в справку для манифеста
src_dir = os.path.join(TMP, "e2banks_src")
paths, sources = {}, {}
for name, s in CFG["sources"].items():
    rec = {k: s[k] for k in ("url", "file", "release", "licence")}
    if SRC_DIR:
        p = os.path.join(SRC_DIR, s["file"])
        assert os.path.isfile(p), f"BANKS_SRC: нет {p}"
        rec["offline"] = True
    else:
        p = os.path.join(src_dir, s["file"])
        log("скачиваю", name, s["url"])
        rec.update(offline=False, **download(s["url"], p))
        rec["downloaded_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec.update(bytes=os.path.getsize(p), sha256=sha256f(p))
    if s.get("bytes") is not None:
        assert rec["bytes"] == s["bytes"], f"{name}: {rec['bytes']} байт ≠ закреплённым {s['bytes']} (другой выпуск?)"
    for k in ("member_bytes", "member_sha256"):   # член архива COCONUT — сверяет сборщик (build_e2_banks.read_coconut)
        if s.get(k) is not None:
            rec[k] = s[k]
    paths[name], sources[name] = p, rec
    log(f"  {name}: {rec['bytes']:,} байт, sha256 {rec['sha256']}", rec.get("last_modified") or "")
sj = os.path.join(TMP, "e2banks_sources.json")
with open(sj, "w") as f:
    json.dump(sources, f, indent=1)

cmd = [sys.executable, os.path.join(CODE, "build_e2_banks.py"), "--train", train, "--coconut", paths["coconut"],
       "--chebi", paths["chebi"], "--lmsd", paths["lmsd"], "--out", OUT, "--jobs", str(os.cpu_count()),
       "--nbits", str(CFG["nbits"]), "--sources-json", sj]
log("run:", " ".join(cmd))
subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=CODE), check=True)

# выход — строго список CFG["outputs"]: исходники и train в него не попадают (служебные файлы Kaggle «__*» — не наши)
got = sorted(f for f in os.listdir(OUT) if not f.startswith("__"))
assert got == CFG["outputs"], f"выход ≠ списку: {got}"
for f in got:
    log(f"  {f}: {os.path.getsize(os.path.join(OUT, f)) / 1e6:.1f} МБ")
m = json.load(open(os.path.join(OUT, CFG["manifest"])))
fb, co, bi, lm = m["fp_bits"], m["coco"], m["bio"], m["sources"].get("lmsd", {})
log(f"E2BANKS VERDICT OK | fp_bits {fb['rule_used']} legacy_count={fb['legacy_count']} "
    f"legacy_sha={fb['legacy_sha256_match']} | coco {co['rows']} (prvsiyan {co['legacy_rows']}, "
    f"mass_sha={co['legacy_mass_sha256_match']}) | bio {bi['rows']} (chebi {bi['by_source']['chebi']}, "
    f"lmsd {bi['by_source']['lmsd']}) | lmsd sha={lm.get('sha256')} last_modified={lm.get('last_modified')}")
'''


def head(doc: str, consts: dict) -> str:
    return f'"""{doc}"""\n' + "".join(f"{k} = {v!r}\n" for k, v in consts.items())


def sources_cfg(args) -> dict:
    """CFG["sources"]: закреплённые URL (переопределение --*-url), без закрепов размеров / sha256 при --no-pins."""
    src = json.loads(json.dumps(SOURCES_CFG))
    for name in src:
        url = getattr(args, f"{name}_url")
        if url:
            src[name]["url"] = url
        if args.no_pins:
            for k in PINS:
                src[name].pop(k, None)
    return src


def kernel_meta(user: str, slug: str, public: bool) -> dict:
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": not public, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [f"{user}/rdkit-wheel", RDKIT_DS], "competition_sources": [COMPETITION],
            "kernel_sources": [], "model_sources": [], "docker_image": GOOD_IMAGE}
    assert not set(meta["dataset_sources"]) & set(EB.THIRD_PARTY), meta["dataset_sources"]
    return meta


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default=SLUG)
    ap.add_argument("--root", default=None, help="куда писать папку (по умолчанию artifacts/kaggle)")
    ap.add_argument("--nbits", type=int, default=EB.NBITS, help="ширина fp_bits (только тесты; движок — 6930)")
    ap.add_argument("--no-pins", action="store_true", help="только тесты: без закрепов размеров и sha256 источников")
    ap.add_argument("--coconut-url", default=None)
    ap.add_argument("--chebi-url", default=None)
    ap.add_argument("--lmsd-url", default=None)
    ap.add_argument("--public", action="store_true", help="is_private = False (публикация — решение пользователя)")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    cfg = {"nbits": args.nbits, "manifest": EB.MANIFEST, "outputs": sorted(EB.BANK_FILES + (EB.MANIFEST,)),
           "sources": sources_cfg(args)}
    src = {"build_e2_banks.py": (config.PROJECT_ROOT / "scripts" / "build_e2_banks.py").read_text()}
    doc = ("Банки кандидатов Engine 2 (E2-BANKS): build_e2_banks.py (встроен) — COCONUT 2026-09 (CC0), ChEBI rel255 и "
           "LIPID MAPS LMSD (CC BY 4.0) из официальных файлов → coco_*, bio_*, fp_bits.npy и e2banks_manifest.json в "
           "формате движка E006. Рецепты: нормализация COCONUT и выбор битов — cubres legacy-v2 (Apache-2.0), "
           "fp_and_mass — prvsiyan (Apache-2.0). Собран scripts/prepare_kaggle_banks.py.")
    run = head(doc, dict(BUILD_ARGV=build_argv_of(argv), SOURCES=src, CFG=cfg, RDKIT_VERSION=RDKIT_VERSION)) + COMMON + BODY
    compile(run, f"{args.slug}/run.py", "exec")
    d = root / args.slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run)
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(args.user, args.slug, args.public), indent=1))
    print(f"кернел банков: {d}  →  kaggle kernels push -p {d}  (CPU, интернет; ~30–45 мин)"
          + ("; БЕЗ закрепов источников (--no-pins)" if args.no_pins else "")
          + ("; ПУБЛИЧНЫЙ" if args.public else ""))
    return d


if __name__ == "__main__":
    main()
