"""Пины sha256 всех файлов датасетов ahmedberatozer, которые грузит c-линия (WP11 T15, docs/icr-design.md §4.4; план
c-линии §4: «assert sha на все файлы ahmed»; допуск весов — docs/compliance-2026-10-23.md §1).

  artifacts/kaggle/casmi_ahmed_sha/ — script-кернел <user>/casmi-ahmed-sha: CPU, без интернета, образ GOOD_IMAGE
                                      (prepare_kaggle_glr.py). Монтирует те же датасеты, что c16h / c16i, без версий:
                                      пять датасетов ahmedberatozer (AHMED_SLUGS) и, только для сведения, PRIOR_SLUG
                                      dmitriigluzdov (его ноутбук не пинует). Только чтение: os.walk по корню каждого
                                      датасета (обе раскладки монтирования: /kaggle/input/datasets/<owner>/<slug> и
                                      /kaggle/input/<slug>), sha256 чанками по 16 МБ, байты, время по датасету →
                                      /kaggle/working/ahmed_sha.json и строки «sha bytes slug/rel» в лог.
  scripts/ahmed_sha.json            — снимок выхода (release): только AHMED_SLUGS, {slug: {files: {rel: {sha256, bytes}},
                                      n_files, bytes, seconds}}, ссылка на кернел и версию, seconds_total ахмед-части,
                                      sha256 входного ahmed_sha.json. Из него prepare_kaggle_e006.py --pin-ahmed-sha
                                      встраивает пины в ячейку настройки ноутбука.

Ворота §4.4: хэширование ахмед-части ≤ GATE_S (120 с) на CPU-части ноутбука. release сверяет с порогом только замер
кернела (прокси: тот же образ, но другая машина и холодный диск — шаг c8 по тем же файлам v4b шёл на T4-машинах коммитов
17–146 с против 16.3 с в кернеле); v1 (26.10): 95 файлов, ≈11.2 ГБ, 78.6 с. Сами ворота — по логу коммита c16i (T12):
строка «AHMED-SHA OK: N files, B bytes, T s (pins <12>)», T ≤ GATE_S (команда gate); иначе решение по §4.4 — в карточку.

  python scripts/prepare_kaggle_ahmedsha.py build --user kratosyan        # → artifacts/kaggle/casmi_ahmed_sha
  kaggle kernels push -p artifacts/kaggle/casmi_ahmed_sha                 # публикация — по согласию пользователя
  kaggle kernels output kratosyan/casmi-ahmed-sha -p <папка>
  python scripts/prepare_kaggle_ahmedsha.py release --out <папка> --version 1   # → scripts/ahmed_sha.json
  python scripts/prepare_kaggle_ahmedsha.py gate --log <лог коммита c16i>       # ворота §4.4 на машине ноутбука
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_kaggle_glr import GOOD_IMAGE  # noqa: E402

SLUG = "casmi-ahmed-sha"
KERNEL_DIR = ROOT / "artifacts" / "kaggle" / "casmi_ahmed_sha"
RELEASE = ROOT / "scripts" / "ahmed_sha.json"
OUTPUT = "ahmed_sha.json"                       # выход кернела в /kaggle/working
LOG = f"{SLUG}.log"                             # лог кернела (kaggle kernels output кладёт рядом)
GATE_S = 120.0                                  # ворота §4.4: хэширование ахмед-части на CPU-части ноутбука
# пять датасетов ahmedberatozer c-линии (c16h / c16i dataset_sources); порядок — как в run.py
AHMED_SLUGS = ("ahmedberatozer/casmi26-fpnet-full1", "ahmedberatozer/casmi26-pubchem-tier",
               "ahmedberatozer/casmi26-v2-pool", "ahmedberatozer/casmi26-v3-models",
               "ahmedberatozer/casmi26-v4b-models")
PRIOR_SLUG = "dmitriigluzdov/casmi26-pubchem-popularity-prior"   # в кернеле — для сведения, не пинуется
_SHA = re.compile(r"[0-9a-f]{64}")

# код кернела — дословно то, что пушилось как v1 (26.10); правка → новая версия кернела и новый снимок
RUN_PY = '''"""casmi-ahmed-sha: sha256 + bytes of every file of the third-party datasets mounted by c16i (read-only),
with per-dataset hashing time, to pin them in the c16i notebook (c-line plan §4: assert sha on all ahmed files)."""
import hashlib, json, os, time
SLUGS = ["ahmedberatozer/casmi26-fpnet-full1", "ahmedberatozer/casmi26-pubchem-tier", "ahmedberatozer/casmi26-v2-pool",
         "ahmedberatozer/casmi26-v3-models", "ahmedberatozer/casmi26-v4b-models",
         "dmitriigluzdov/casmi26-pubchem-popularity-prior"]
def find_root(slug):
    owner, name = slug.split("/")
    for cand in (f"/kaggle/input/datasets/{owner}/{name}", f"/kaggle/input/{name}"):
        if os.path.isdir(cand):
            return cand
    for dp, dn, fn in os.walk("/kaggle/input"):
        if os.path.basename(dp) == name:
            return dp
    return None
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
out = {"slugs": {}}
T0 = time.time()
for slug in SLUGS:
    root = find_root(slug)
    rec = {"root": root, "files": {}}
    t = time.time(); nb = 0
    if root:
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root)
                sz = os.path.getsize(p)
                rec["files"][rel] = {"bytes": sz, "sha256": sha(p)}
                nb += sz
    rec["bytes"] = nb; rec["n_files"] = len(rec["files"]); rec["seconds"] = round(time.time() - t, 1)
    rec["mb_per_s"] = round(nb / 1e6 / max(rec["seconds"], 1e-3), 1)
    out["slugs"][slug] = rec
    print("SLUG", slug, root, rec["n_files"], "files", nb, "bytes", rec["seconds"], "s", rec["mb_per_s"], "MB/s", flush=True)
out["seconds_total"] = round(time.time() - T0, 1)
out["cpu_count"] = os.cpu_count()
json.dump(out, open("/kaggle/working/ahmed_sha.json", "w"), indent=1, sort_keys=True)
for slug, rec in out["slugs"].items():
    for rel, v in sorted(rec["files"].items()):
        print(v["sha256"], v["bytes"], slug + "/" + rel)
print("AHMED SHA DONE", out["seconds_total"], "s")
'''


def kernel_metadata(user: str) -> dict:
    return {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": list(AHMED_SLUGS) + [PRIOR_SLUG], "competition_sources": [],
            "kernel_sources": [], "model_sources": [], "docker_image": GOOD_IMAGE}


def build(user: str, out: Path | None = None) -> Path:
    """Папка кернела: run.py (RUN_PY) и kernel-metadata.json (indent=1, без перевода строки в конце — как пушилось)."""
    d = Path(out) if out else KERNEL_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(RUN_PY)
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(user), indent=1))
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _log_lines(log: Path) -> list[str]:
    """Строки stdout лога кернела (JSON-массив потоков Kaggle или простой текст)."""
    text = log.read_text()
    try:
        data = "".join(e.get("data", "") for e in json.loads(text) if e.get("stream_name") == "stdout")
    except (json.JSONDecodeError, AttributeError, TypeError):
        data = text
    return data.splitlines()


def _check_files(slug: str, rec: dict) -> list[str]:
    bad = []
    files = rec.get("files")
    if not rec.get("root") or not isinstance(files, dict) or not files:
        return [f"{slug}: датасет не найден или пуст (root {rec.get('root')!r})"]
    for rel, v in files.items():
        if (not isinstance(v, dict) or not _SHA.fullmatch(str(v.get("sha256", "")))
                or not isinstance(v.get("bytes"), int) or v["bytes"] < 0):
            bad.append(f"{slug}/{rel}: нет sha256 / bytes")
        if rel.startswith("/") or ".." in Path(rel).parts or "\\" in rel:
            bad.append(f"{slug}/{rel}: путь не относительный")
    if rec.get("n_files") != len(files):
        bad.append(f"{slug}: n_files {rec.get('n_files')} ≠ {len(files)}")
    if not bad and rec.get("bytes") != sum(v["bytes"] for v in files.values()):
        bad.append(f"{slug}: bytes {rec.get('bytes')} ≠ сумме файлов")
    if not isinstance(rec.get("seconds"), (int, float)):
        bad.append(f"{slug}: нет seconds")
    return bad


def release_info(out_dir: Path, user: str, version: int) -> dict:
    """Снимок scripts/ahmed_sha.json из выхода кернела (папка out_dir с ahmed_sha.json и, если есть, логом): только
    AHMED_SLUGS; проверки — все пять датасетов найдены, sha256 / bytes у каждого файла, n_files / bytes сходятся; если
    лог рядом — строки «sha bytes slug/rel» ахмед-части = JSON. Иначе ValueError."""
    src = Path(out_dir) / OUTPUT
    if not src.is_file():
        raise ValueError(f"нет {src} (kaggle kernels output {user}/{SLUG} -p {out_dir})")
    data = json.loads(src.read_text())
    slugs = data.get("slugs") or {}
    missing = [s for s in AHMED_SLUGS if s not in slugs]
    if missing:
        raise ValueError(f"в {src} нет датасетов {missing}")
    bad = [b for s in AHMED_SLUGS for b in _check_files(s, slugs[s])]
    if bad:
        raise ValueError(f"{src}: {bad[:10]}")
    log = Path(out_dir) / LOG
    if log.is_file():
        got = {}
        for ln in _log_lines(log):
            m = re.fullmatch(r"([0-9a-f]{64}) (\d+) ([^/\s]+/[^/\s]+)/(.+)", ln.strip())
            if m and m.group(3) in AHMED_SLUGS:
                got[(m.group(3), m.group(4))] = (m.group(1), int(m.group(2)))
        want = {(s, r): (v["sha256"], v["bytes"]) for s in AHMED_SLUGS for r, v in slugs[s]["files"].items()}
        if got != want:
            diff = sorted(set(got.items()) ^ set(want.items()))[:10]
            raise ValueError(f"лог {log} не равен {src}: {diff}")
    ds = {s: {"files": {r: {"sha256": v["sha256"], "bytes": v["bytes"]} for r, v in sorted(slugs[s]["files"].items())},
              "n_files": slugs[s]["n_files"], "bytes": slugs[s]["bytes"], "seconds": slugs[s]["seconds"]}
          for s in AHMED_SLUGS}
    return {"format": 1, "kernel": f"{user}/{SLUG}", "kernel_version": int(version), "source": OUTPUT,
            "source_sha256": sha256(src), "log_checked": log.is_file(),
            "n_files": sum(d["n_files"] for d in ds.values()), "bytes": sum(d["bytes"] for d in ds.values()),
            "seconds_total": round(sum(d["seconds"] for d in ds.values()), 1), "gate_s": GATE_S, "datasets": ds}


def release(out_dir: Path, user: str, version: int, dest: Path | None = RELEASE) -> dict:
    """release_info → dest (indent=1, sort_keys, перевод строки в конце). Прокси ворот §4.4 по замеру кернела:
    seconds_total ≤ GATE_S, иначе ValueError (тогда — пины только реально открываемых файлов и запись в карточку, дизайн
    §4.4). Ворота на машине ноутбука — notebook_gate по логу коммита."""
    rel = release_info(out_dir, user, version)
    if rel["seconds_total"] > GATE_S:
        raise ValueError(f"хэширование ахмед-части {rel['seconds_total']} с > {GATE_S} с (ворота §4.4)")
    if dest is not None:
        Path(dest).write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n")
    return rel


NB_LINE = re.compile(r"AHMED-SHA OK: (\d+) files, (\d+) bytes, (\d+(?:\.\d+)?) s \(pins ([0-9a-f]{12})\)")


def notebook_gate(log: Path, rel: dict | None = None) -> dict:
    """Ворота §4.4 на машине ноутбука: в логе коммита (JSON-поток Kaggle или текст) ровно одна строка «AHMED-SHA OK: N
    files, B bytes, T s (pins <12>)»; N, B и начало sha256 пинов = снимку rel (по умолчанию scripts/ahmed_sha.json).
    → {n_files, bytes, seconds, gate_s, ok: T ≤ GATE_S}. Нет строки / не тот снимок — ValueError."""
    rel = rel or load_release()
    hits = [m for ln in _log_lines(Path(log)) if (m := NB_LINE.fullmatch(ln.strip()))]
    if len(hits) != 1:
        raise ValueError(f"{log}: строк «AHMED-SHA OK» {len(hits)} (нужна 1; блок не дошёл до конца или не собран)")
    n, b, t, pins = int(hits[0][1]), int(hits[0][2]), float(hits[0][3]), hits[0][4]
    if (n, b, pins) != (rel["n_files"], rel["bytes"], rel["source_sha256"][:12]):
        raise ValueError(f"{log}: {n} files, {b} bytes, pins {pins} ≠ снимку {rel['n_files']} / {rel['bytes']} / "
                         f"{rel['source_sha256'][:12]}")
    return {"n_files": n, "bytes": b, "seconds": t, "gate_s": GATE_S, "ok": t <= GATE_S}


def load_release(path: Path = RELEASE) -> dict:
    """Снимок scripts/ahmed_sha.json с проверкой формы: ровно AHMED_SLUGS, sha256 / bytes у каждого файла, n_files и
    bytes сходятся, ссылка на кернел и версия. Иначе ValueError."""
    if not Path(path).is_file():
        raise ValueError(f"нет {path} (python scripts/prepare_kaggle_ahmedsha.py release --out … --version …)")
    rel = json.loads(Path(path).read_text())
    ds = rel.get("datasets")
    if not isinstance(ds, dict) or tuple(sorted(ds)) != tuple(sorted(AHMED_SLUGS)):
        raise ValueError(f"{path}: датасеты не равны {list(AHMED_SLUGS)}")
    bad = [b for s in AHMED_SLUGS for b in _check_files(s, dict(ds[s], root=s))]
    if not _SHA.fullmatch(str(rel.get("source_sha256", ""))):
        bad.append("source_sha256 не sha256")
    if not str(rel.get("kernel", "")).endswith(f"/{SLUG}") or not isinstance(rel.get("kernel_version"), int):
        bad.append("kernel / kernel_version")
    if rel.get("n_files") != sum(d["n_files"] for d in ds.values()):
        bad.append("n_files")
    if bad:
        raise ValueError(f"{path}: {bad[:10]}")
    return rel


def main(argv: list[str] | None = None) -> Path | dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("build", help="папка кернела casmi-ahmed-sha")
    a1.add_argument("--user", required=True)
    a1.add_argument("--dir", default=None, help=f"куда писать (по умолчанию {KERNEL_DIR})")
    a2 = sub.add_parser("release", help="выход кернела → scripts/ahmed_sha.json")
    a2.add_argument("--out", required=True, help="папка kaggle kernels output (ahmed_sha.json, лог)")
    a2.add_argument("--user", default="kratosyan")
    a2.add_argument("--version", type=int, required=True, help="версия кернела, давшая этот выход")
    a2.add_argument("--dest", default=str(RELEASE))
    a3 = sub.add_parser("gate", help="ворота §4.4 по логу коммита ноутбука (строка AHMED-SHA OK)")
    a3.add_argument("--log", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        d = build(a.user, Path(a.dir) if a.dir else None)
        print(f"build: {d}")
        return d
    if a.cmd == "gate":
        g = notebook_gate(Path(a.log))
        print(f"gate: AHMED-SHA {g['n_files']} файлов, {g['seconds']} с на машине ноутбука, порог {g['gate_s']} с — "
              + ("PASS" if g["ok"] else "FAIL (ворота §4.4: решение — в карточку)"))
        if not g["ok"]:
            raise SystemExit(1)
        return g
    rel = release(Path(a.out), a.user, a.version, Path(a.dest))
    print(f"release: {a.dest}: {rel['n_files']} файлов, {rel['bytes']} байт, {rel['seconds_total']} с "
          f"(кернел {rel['kernel']} v{rel['kernel_version']}, источник {rel['source_sha256'][:12]})")
    return rel


if __name__ == "__main__":
    main()
