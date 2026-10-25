"""Свой раннер GLACIER (SIM-4, docs/own-glacier-runner.md): приватный датасет кода <user>/casmi-glr и replay-кернел.

Публикация — приватная (kernels push / datasets create|version без --public); сделать публичным — только по согласию.

  dataset — artifacts/kaggle/glr_dataset/casmi_glr/: glr_facade.py (в рантайме копируется в <GL_PKG>/gl_runner.py), glr/
            (пакет src/casmi/glr без facade.py; msp.py и vendor/** — разыменованные копии src/casmi/glft), LICENSE (MIT, наш
            код), NOTICE.md, glr_manifest.json {"format": 1, "files": {rel: {"sha256", "bytes"}}} (sort_keys, без дат).
            Всё в одной папке: --dir-mode zip упаковывает её в casmi_glr.zip, Kaggle распаковывает плоско (как casmi-code),
            и пути манифеста (относительно его папки) верны при любом монтировании.
            Имена файлов не пересекаются с целями find() ноутбука c16 (gl_runner.py, ice_runner.py, MANIFEST.json, ...).
            --release пишет снимок выпущенной версии в scripts/glr_release.json (пины для сборщика e006 --own-gl).
  replay  — artifacts/kaggle/glr_replay/: GPU-кернел (T4, образ c16). Наш раннер (casmi-glr, через fuse.run_gl, как
            ячейка 25 c16) на точных входах эталонных прогонов обёртки casmi26-glacier — gl_work/gl_in.json выходов
            кернелов c13 / c14 / c16 (= c12) / m11 / m12 (= m13) / m14 — и точное сравнение с их gl_out.json; драйвер N1
            (glb_driver.py, встроенный в c16, sha сверяется) с нашим фасадом на n1_work/n1_in.json c13 / c15 / c16 / m13.
            Код ahmed не исполняется: чекпойнт — наш экспорт (выход кернела <user>/casmi-glacier-ckpt), из
            casmi26-iceberg — только колёса site.
            Этапы: S1 — все варианты LinSAT на эталоне c16; S2 — лучшие --top на остальных эталонах; S3 — лучший вариант
            ещё раз отдельным процессом (детерминизм) и с --bs 16 (диагностика); S4 — N1 (DEFAULT_LINSAT пакета).
            Вердикт: /kaggle/working/glr_replay.json и строка «GLR REPLAY: PASS|FAIL variant=… exact=…».

  python scripts/prepare_kaggle_glr.py dataset --user kratosyan [--release]
  kaggle datasets create -p artifacts/kaggle/glr_dataset --dir-mode zip      # далее: datasets version -m ... --dir-mode zip
  python scripts/prepare_kaggle_glr.py replay --user kratosyan [--variants a b] [--top 2]
  kaggle kernels push -p artifacts/kaggle/glr_replay
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "casmi" / "glr"
GLFT = ROOT / "src" / "casmi" / "glft"
C16_NB = ROOT / "artifacts" / "kaggle" / "e006_c16_kernel" / "casmi26-e006-c16.ipynb"
RELEASE = ROOT / "scripts" / "glr_release.json"
SLUG = "casmi-glr"
PACK = "casmi_glr"      # единственная папка датасета (zip → плоская распаковка на Kaggle)
REPLAY_SLUG = "casmi-glr-replay"
CKPT_KERNEL = "casmi-glacier-ckpt"     # наш экспорт официального ms-pred GLACIER (scripts/prepare_kaggle_glckpt.py)
ICEBERG_DS = "ahmedberatozer/casmi26-iceberg"     # только колёса site (RDKit 2025.03.6, PL, torchmetrics, einops)
# образ c16 (GOOD_IMAGE в prepare_kaggle_e006.py): Python 3.12.13, torch 2.10.0+cu128, numba
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
CKPT_SHA256 = "83356654a3018da8e5b000d88dc15fefb46dd71e49bf27bc705e2508e7311c1a"   # = glr.pins.GLR_CKPT_SHA256
# эталоны: gl_out.json побайтно совпадает у c12≡c16, c14≡c15, m12≡m13 — берётся по одному кернелу на класс
GL_REFS = {"c16": "casmi26-e006-c16", "c13": "casmi26-e006-c13", "c14": "casmi26-e006-c14",
           "m11": "casmi26-clean-m11", "m12": "casmi26-clean-m12", "m14": "casmi26-clean-m14"}
N1_REFS = {"c16": "casmi26-e006-c16", "c13": "casmi26-e006-c13", "c15": "casmi26-e006-c15", "m13": "casmi26-clean-m13"}
N1_CORE_SHA256 = "f7a3b8cd8802a7ba3b69a297603241784a63c069044cf7bd6efda7d68cc8fdfa"
N1_DRIVER_SHA256 = "e919a154b57bda5a52573481348e38d8b4e7c97883532ea5b385bc3cb6f98502"
# цели find() / списков коллизий ноутбука c16 (яч. 8, 13, 14, 25): таких имён в датасете быть не должно
FORBIDDEN = {"gl_runner.py", "gl_fuse.py", "ice_runner.py", "MANIFEST.json", "pipeline.py", "kaggle_art.py", "engine.py",
             "ranker_0.pkl", "fpnet_full1.pt", "test.parquet"}
SKIP = {"__pycache__", ".pytest_cache"}

LICENSE = """MIT License

Copyright (c) 2026 RUBlevka team (Kaggle: kratosyan)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

NOTICE = """# casmi-glr — notices

Own GLACIER runner of team RUBlevka (CASMI 2026), clean-room re-implementation of the wrapper interface used by our
submission notebooks (behavioural specification: docs/glr-spec.md in our repository). Our code: MIT (LICENSE).

Third-party code included:
- glr/kernels.py — spectral kernels (clean_peaks, prep_query, entropy similarity) copied from the casmi package of
  Ahmed Berat Özer, MIT licence (glr/LICENSE-MIT-ahmedberatozer.txt); one change: similarity below 1e-9 -> 0.
- glr/vendor/ms_pred — coleygroup/ms-pred, commit 708148c2a8eb0c32120644436fefd2fe90cd2214, MIT (glr/vendor/LICENSE-ms-pred).
- glr/vendor/LinSATNet — Thinklab-SJTU/LinSATNet v0.1.3, MIT (glr/vendor/LICENSE-LinSATNet).
- glr/linsat.py — our implementation of LinSAT (Wang et al., ICML 2023, Algorithm 1).

Not included: model weights. The notebook reads ckpt/glacier.pt from the output of our kernel
kratosyan/casmi-glacier-ckpt: an export of the official ms-pred MassSpecGym GLACIER checkpoint (GLACIER_checkpoint/best.ckpt,
sha256 5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11; ms-pred MIT), tensors unchanged.
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _copy_tree(src: Path, dst: Path) -> None:
    """Разыменованная копия (симлинки src/casmi/glr/{msp.py,vendor} → файлы), без кэшей и .pyc."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name in SKIP or p.suffix == ".pyc":
            continue
        q = dst / p.name
        if p.is_dir():
            _copy_tree(p.resolve(), q)
        else:
            shutil.copyfile(p.resolve(), q)


def dataset_files(d: Path) -> dict[str, dict]:
    files = {}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d).as_posix()
        if p.is_file() and rel not in ("glr_manifest.json", "dataset-metadata.json"):
            files[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    return files


def check_names(files: dict[str, dict]) -> None:
    bad = [r for r in files if Path(r).name in FORBIDDEN or ".whl" in Path(r).name]
    if bad:
        raise SystemExit(f"casmi-glr: имена из целей find() ноутбука: {bad}")


def build_dataset(user: str, out: Path | None = None, release: bool = False) -> Path:
    top = out or ROOT / "artifacts" / "kaggle" / "glr_dataset"
    shutil.rmtree(top, ignore_errors=True)
    d = top / PACK
    (d / "glr").mkdir(parents=True)
    for p in sorted(SRC.iterdir()):
        if p.name in SKIP or p.suffix == ".pyc" or p.name == "facade.py":
            continue
        if p.is_dir():
            _copy_tree(p.resolve(), d / "glr" / p.name)
        else:
            shutil.copyfile(p.resolve(), d / "glr" / p.name)
    for need in ("msp.py", "vendor", "kernels.py", "fuse.py", "api.py", "LICENSE-MIT-ahmedberatozer.txt"):
        if not (d / "glr" / need).exists():
            raise SystemExit(f"casmi-glr: нет glr/{need} (симлинки src/casmi/glr/msp.py и vendor?)")
    shutil.copyfile(SRC / "facade.py", d / "glr_facade.py")
    (d / "LICENSE").write_text(LICENSE)
    (d / "NOTICE.md").write_text(NOTICE)
    files = dataset_files(d)
    check_names(files)
    man = {"format": 1, "files": files}
    (d / "glr_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    meta = {"title": SLUG, "id": f"{user}/{SLUG}", "licenses": [{"name": "other"}],
            "description": "CASMI 2026 (team RUBlevka): own GLACIER runner — clean-room implementation of the scoring "
                           "wrapper interface (MIT, see LICENSE and NOTICE.md); bundles ms-pred and LinSATNet (MIT) "
                           "and MIT spectral kernels of Ahmed Berat Özer. No model weights."}
    (top / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    if release:
        rel = {"manifest_sha256": sha256(d / "glr_manifest.json"), "facade_sha256": files["glr_facade.py"]["sha256"],
               "n_files": len(files), "bytes": sum(f["bytes"] for f in files.values()),
               "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
        RELEASE.write_text(json.dumps(rel, indent=1) + "\n")
    return top


# ---------------- replay-кернел ----------------

def n1_sources(nb: Path = C16_NB) -> dict[str, str]:
    """glb_core.py / glb_driver.py — строковые константы N1_CORE_SRC / N1_DRIVER_SRC ячейки c16 (sha как в ноутбуке)."""
    cells = json.loads(nb.read_text())["cells"]
    want = {"N1_CORE_SRC": ("glb_core.py", N1_CORE_SHA256), "N1_DRIVER_SRC": ("glb_driver.py", N1_DRIVER_SHA256)}
    got = {}
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "N1_DRIVER_SRC" not in src:
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "") in want:
                v = node.value
                if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "join":
                    text = "".join(ast.literal_eval(v.args[0]))
                else:
                    text = ast.literal_eval(v)
                fn, h = want[node.targets[0].id]
                if hashlib.sha256(text.encode("utf-8")).hexdigest() != h:
                    raise SystemExit(f"{fn}: sha не совпадает с закреплённым")
                got[fn] = text
    if set(got) != {"glb_core.py", "glb_driver.py"}:
        raise SystemExit(f"в {nb} не найдены N1_CORE_SRC / N1_DRIVER_SRC")
    return got


REPLAY = r'''"""casmi-glr replay (scripts/prepare_kaggle_glr.py): наш раннер GLACIER на входах эталонных прогонов обёртки."""
import glob, hashlib, importlib, importlib.util, json, math, os, platform, shutil, subprocess, sys, time, traceback

CFG = __CONFIG__
INPUT, WORK, OUT = "/kaggle/input", "/tmp/glr_replay", "/kaggle/working"
T0 = time.time()
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def find_all(pattern):
    return sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True), key=len)


def find(pattern):
    hits = find_all(pattern)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def glr_pkg():
    """casmi-glr (sha всех файлов по манифесту) → /tmp/glr_pkg/{gl_runner.py ← glr_facade.py, glr, ckpt/glacier.pt}."""
    man = find("casmi-glr/**/glr_manifest.json")
    d = os.path.dirname(man)
    files = json.load(open(man))["files"]
    bad = [r for r, h in files.items() if sha256(os.path.join(d, r)) != h["sha256"]]
    if bad:
        raise RuntimeError(f"casmi-glr: файлы не совпадают с манифестом: {bad[:5]}")
    ck = find("casmi-glacier-ckpt/**/ckpt/glacier.pt")
    pkg = "/tmp/glr_pkg"
    os.makedirs(os.path.join(pkg, "ckpt"), exist_ok=True)
    shutil.copyfile(os.path.join(d, "glr_facade.py"), os.path.join(pkg, "gl_runner.py"))
    for s, t in ((os.path.join(d, "glr"), os.path.join(pkg, "glr")), (ck, os.path.join(pkg, "ckpt", "glacier.pt"))):
        if not os.path.lexists(t):
            os.symlink(s, t)
    info = dict(manifest_sha256=sha256(man), n_files=len(files), facade_sha256=sha256(os.path.join(pkg, "gl_runner.py")),
                ckpt=ck, ckpt_sha256=sha256(ck))
    log("casmi-glr", info)
    return pkg, d, info


def ice_site():
    """site как в c16 (яч. 8 simulator_rdkit_wheel + яч. 25 _claw_preseed_site): колёса casmi26-iceberg, RDKit 2025.3.6
    под этот интерпретатор, маркер .ice_site_ok = имена всех колёс пакета через \n (без завершающего)."""
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    pkg = os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
    srcs = sorted(glob.glob(os.path.join(pkg, "wheels", "*.whl.ice")) + glob.glob(os.path.join(pkg, "wheels", "*.whl")))
    ok = set(sys_tags())
    rd = None
    for path in sorted(glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*"))):
        name = os.path.basename(path).removesuffix(".ice")
        _, ver, _, tags = parse_wheel_filename(name)
        if str(ver) == "2025.3.6" and ok.intersection(tags):
            rd = path
            break
    if rd is None:
        raise FileNotFoundError("RDKit 2025.3.6 под этот интерпретатор")
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")] + [rd]
    site = os.path.join(WORK, "ice_site")
    wd = os.path.join(site, ".wheels")
    os.makedirs(wd, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wd, os.path.basename(w).removesuffix(".ice"))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
                        "--disable-pip-version-check", "--upgrade", "--target", site] + whl,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise RuntimeError("site: pip " + (r.stdout or "")[-600:])
    shutil.rmtree(wd, ignore_errors=True)
    with open(os.path.join(site, ".ice_site_ok"), "w") as f:
        f.write("\n".join(os.path.basename(w) for w in srcs))
    log("site", site, "rdkit wheel", os.path.basename(rd))
    return site, pkg


def load_by_path(name, path, pkg_dir=None):
    kw = {"submodule_search_locations": [pkg_dir]} if pkg_dir else {}
    spec = importlib.util.spec_from_file_location(name, path, **kw)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def env_info(site):
    code = ("import json, platform, sys\n"
            "def v(m):\n"
            "    try:\n"
            "        mod = __import__(m); return getattr(mod, '__version__', '?')\n"
            "    except Exception as e:\n"
            "        return 'absent: ' + type(e).__name__\n"
            "print(json.dumps({m: v(m) for m in ('numpy', 'numba', 'llvmlite', 'torch', 'rdkit', 'pytorch_lightning', "
            "'einops', 'scipy')}))\n")
    base = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    with_site = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH=site)).stdout.strip()
    cpu = ""
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    info = dict(python=platform.python_version(), base=json.loads(base or "{}"), site=json.loads(with_site or "{}"),
                cpu=cpu, gpu=gpu)
    log("env", info)
    return info


def pairs(d):
    """Порядок ключей тоже поведение: сравнение вложенных словарей как списков пар."""
    return [(k, pairs(v) if isinstance(v, dict) else v) for k, v in d.items()]


def cmp_gl(ours, ref):
    n = exact = nulls = 0
    maxd, top1 = 0.0, 0
    for m, d in ref.items():
        o = ours.get(m) or {}
        for s, v in d.items():
            w = o.get(s)
            n += 1
            if v is None or w is None:
                if (v is None) != (w is None):
                    nulls += 1
                else:
                    exact += 1
                continue
            if w == v:
                exact += 1
            else:
                maxd = max(maxd, abs(w - v))
        rv = {s: v for s, v in d.items() if v is not None}
        ov = {s: w for s, w in o.items() if w is not None}
        if rv and ov and max(rv, key=rv.get) != max(ov, key=ov.get):
            top1 += 1
    return dict(n=n, exact=exact, nulls_mismatch=nulls, max_abs=maxd, top1_changed=top1,
                same_order=pairs(ours) == pairs(ref), equal=pairs(ours) == pairs(ref) and exact == n)


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def cmp_json(ours, ref):
    a, b = dict(leaves(ours)), dict(leaves(ref))
    diff, maxd = [], 0.0
    for p in sorted(set(a) | set(b)):
        x, y = a.get(p, "<absent>"), b.get(p, "<absent>")
        if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            continue
        diff.append(p)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            maxd = max(maxd, abs(x - y))
    return dict(n=len(b), n_diff=len(diff), max_abs=maxd, first=diff[:8], equal=not diff and ours == ref)


META_KEYS = ("status", "n_mols", "n_mols_scored", "n_mols_covered", "n_cands", "n_scored", "errors", "rdkit", "n_pred",
             "n_pred_fail", "n_feat_fail", "n_bad_smiles", "bs_final")


def run_variant(gl_fuse, pkg, site, wheels, items, tag, variant, extra=()):
    wd = os.path.join(WORK, tag)
    t = time.time()
    out = gl_fuse.run_gl(pkg, items, workdir=wd, device="cuda", budget_s=4000, site=site, wheels=wheels,
                         extra_args=["--any-rdkit", "--linsat", variant] + list(extra), log=lambda *a: None)
    meta = {}
    try:
        meta = json.load(open(os.path.join(wd, "gl_out.json.meta.json")))
    except Exception as e:
        log(tag, "meta unreadable", repr(e))
    return out, meta, os.path.join(wd, "gl_out.json"), time.time() - t


def gl_stage(gl_fuse, pkg, site, wheels, refs, variants, stage, res):
    for name, d in refs.items():
        items = json.load(open(os.path.join(d, "gl_in.json")))
        ref = json.load(open(os.path.join(d, "gl_out.json")))
        ref_meta = json.load(open(os.path.join(d, "gl_out.json.meta.json")))
        for v in variants:
            tag = f"{stage}_{name}_{v}"
            out, meta, fout, sec = run_variant(gl_fuse, pkg, site, wheels, items, tag, v)
            c = cmp_gl(out, ref)
            c.update(file_sha_equal=os.path.exists(fout) and sha256(fout) == sha256(os.path.join(d, "gl_out.json")),
                     meta_equal={k: meta.get(k) == ref_meta.get(k) for k in META_KEYS if k in ref_meta},
                     meta={k: meta.get(k) for k in META_KEYS + ("linsat", "ckpt_sha256", "numba", "pred_per_s", "seconds")},
                     ref_pred_per_s=ref_meta.get("pred_per_s"), seconds=round(sec, 1))
            res.setdefault(stage, {}).setdefault(name, {})[v] = c
            log(stage, name, v, {k: c[k] for k in ("equal", "exact", "n", "nulls_mismatch", "max_abs", "top1_changed",
                                                    "file_sha_equal")}, "status", meta.get("status"))
            with open(os.path.join(OUT, "glr_replay.json"), "w") as f:
                json.dump(res, f, indent=1, default=str)


def rank(stage_res):
    """Варианты по (число точных совпадений по всем эталонам, −несовпадения null, −max|Δ|)."""
    score = {}
    for name, per in stage_res.items():
        for v, c in per.items():
            s = score.setdefault(v, [0, 0, 0.0])
            s[0] += c["exact"]
            s[1] -= c["nulls_mismatch"]
            s[2] = max(s[2], c["max_abs"])
    return sorted(score, key=lambda v: (-score[v][0], -score[v][1], score[v][2]))


def n1_stage(pkg, site, wheels, refs, res):
    for fn, src in CFG["n1_src"].items():
        with open(os.path.join(WORK, fn), "w", encoding="utf-8") as f:
            f.write(src)
    for name, d in refs.items():
        fin = os.path.join(d, "n1_in.json")
        wd = os.path.join(WORK, f"n1_{name}")
        os.makedirs(wd, exist_ok=True)
        fout = os.path.join(wd, "n1_out.json")
        shutil.copyfile(fin, os.path.join(wd, "n1_in.json"))
        cmd = [sys.executable, os.path.join(WORK, "glb_driver.py"), pkg, os.path.join(wd, "n1_in.json"), fout,
               "--device", "cuda", "--budget", "1200.0", "--site", site, "--wheels", wheels]
        t = time.time()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=1800)
        tail = (r.stdout or "")[-1500:]
        try:
            ours, meta = json.load(open(fout)), json.load(open(fout + ".meta.json"))
        except Exception as e:
            res.setdefault("S4", {})[name] = dict(error=repr(e), tail=tail)
            log("S4", name, "no output", repr(e), tail[-600:])
            continue
        ref, ref_meta = json.load(open(os.path.join(d, "n1_out.json"))), json.load(open(os.path.join(d, "n1_out.json.meta.json")))
        c = cmp_json(ours, ref)
        keys = ("status", "n_mols", "n_mols_done", "n_spec", "n_spec_covered", "n_spec_merged", "n_jobs", "errors", "done",
                "rdkit", "n_pred", "n_pred_fail", "n_feat_fail", "bs_final", "n_bad_smiles")
        c.update(meta_equal={k: meta.get(k) == ref_meta.get(k) for k in keys if k in ref_meta},
                 meta={k: meta.get(k) for k in keys + ("pred_per_s", "gl_runner_sha256")},
                 ref_pred_per_s=ref_meta.get("pred_per_s"), seconds=round(time.time() - t, 1))
        res.setdefault("S4", {})[name] = c
        log("S4", name, {k: c[k] for k in ("equal", "n", "n_diff", "max_abs")}, "status", meta.get("status"))
        with open(os.path.join(OUT, "glr_replay.json"), "w") as f:
            json.dump(res, f, indent=1, default=str)


def main():
    res = {"cfg": {k: v for k, v in CFG.items() if k != "n1_src"}}
    pkg, glr_dir, res["glr"] = glr_pkg()
    site, ice_pkg = ice_site()
    wheels = os.path.join(ice_pkg, "wheels")
    res["env"] = env_info(site)
    gl_fuse = load_by_path("glr_fuse", os.path.join(glr_dir, "glr", "fuse.py"))
    variants = CFG["variants"]
    default = None
    try:
        glrp = load_by_path("_glr_pkg", os.path.join(glr_dir, "glr", "__init__.py"), os.path.join(glr_dir, "glr"))
        lin = importlib.import_module("_glr_pkg.linsat")
        default = getattr(importlib.import_module("_glr_pkg.api"), "DEFAULT_LINSAT", None)
        if not variants:
            variants = list(lin.VARIANTS)
    except Exception as e:
        log("variants from package failed:", repr(e))
    if not variants:
        variants = [default] if default else []
    if not variants:
        raise RuntimeError("нет вариантов LinSAT (CFG и пакет)")
    res["variants"], res["default_linsat"] = variants, default
    log("variants", variants, "default", default)
    refs, n1_refs = {}, {}
    for name, slug in CFG["gl_refs"].items():
        hits = find_all(f"{slug}/**/gl_work/gl_in.json")
        if hits:
            refs[name] = os.path.dirname(hits[0])
        else:
            log("нет эталона GL", name, slug)
    for name, slug in CFG["n1_refs"].items():
        hits = find_all(f"{slug}/**/n1_work/n1_in.json")
        if hits:
            n1_refs[name] = os.path.dirname(hits[0])
        else:
            log("нет эталона N1", name, slug)
    res["refs"], res["n1_refs"] = refs, n1_refs
    first = "c16" if "c16" in refs else sorted(refs)[0]
    gl_stage(gl_fuse, pkg, site, wheels, {first: refs[first]}, variants, "S1", res)
    order = rank(res["S1"])
    top = order[:CFG["top"]]
    res["S1_rank"] = order
    gl_stage(gl_fuse, pkg, site, wheels, {k: v for k, v in refs.items() if k != first}, top, "S2", res)
    allres = {}
    for st in ("S1", "S2"):
        for name, per in res.get(st, {}).items():
            for v, c in per.items():
                allres.setdefault(v, {})[name] = c
    exact_all = [v for v in top if len(allres.get(v, {})) == len(refs) and all(c["equal"] for c in allres[v].values())]
    best = exact_all[0] if exact_all else top[0]
    res["best"] = best
    items = json.load(open(os.path.join(refs[first], "gl_in.json")))
    ref = json.load(open(os.path.join(refs[first], "gl_out.json")))
    for tag, extra in (("S3_repeat", ()), ("S3_bs16", ("--bs", "16"))):
        out, meta, fout, sec = run_variant(gl_fuse, pkg, site, wheels, items, tag, best, extra)
        res.setdefault("S3", {})[tag] = dict(cmp_gl(out, ref), status=meta.get("status"), seconds=round(sec, 1))
        log(tag, res["S3"][tag])
    n1_stage(pkg, site, wheels, n1_refs, res)
    n1_ok = bool(n1_refs) and all(c.get("equal") for c in res.get("S4", {}).values())
    gl_ok = bool(exact_all)
    exact = sum(c["exact"] for c in allres[best].values())
    total = sum(c["n"] for c in allres[best].values())
    res["verdict"] = dict(gl=gl_ok, n1=n1_ok, best=best, default=default, default_is_best=default == best,
                          exact=exact, total=total, seconds=round(time.time() - T0))
    with open(os.path.join(OUT, "glr_replay.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    log(f"GLR REPLAY: {'PASS' if gl_ok and n1_ok and default == best else 'FAIL'} variant={best} default={default} "
        f"exact={exact}/{total} gl_refs={len(refs)} n1={'ok' if n1_ok else 'FAIL'} ({len(n1_refs)} refs)")


try:
    main()
except Exception:
    traceback.print_exc()
    print("GLR REPLAY: FAIL (exception)", flush=True)
'''


def replay_source(cfg: dict) -> str:
    src = REPLAY.replace("__CONFIG__", repr(cfg))
    compile(src, "run.py", "exec")
    return src


def build_replay(user: str, variants: list[str] | None = None, top: int = 2, out: Path | None = None) -> Path:
    cfg = {"variants": list(variants or []), "top": int(top), "gl_refs": GL_REFS, "n1_refs": N1_REFS,
           "n1_src": n1_sources(), "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    d = out or ROOT / "artifacts" / "kaggle" / "glr_replay"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(replay_source(cfg))
    ks = sorted({f"{user}/{s}" for s in list(GL_REFS.values()) + list(N1_REFS.values()) + [CKPT_KERNEL]})
    meta = {"id": f"{user}/{REPLAY_SLUG}", "title": REPLAY_SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [f"{user}/{SLUG}", ICEBERG_DS],
            "competition_sources": [], "kernel_sources": ks, "model_sources": [], "machine_shape": "NvidiaTeslaT4",
            "docker_image": GOOD_IMAGE}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return d


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("dataset")
    a1.add_argument("--user", required=True)
    a1.add_argument("--release", action="store_true", help="записать снимок в scripts/glr_release.json")
    a2 = sub.add_parser("replay")
    a2.add_argument("--user", required=True)
    a2.add_argument("--variants", nargs="*", default=None, help="по умолчанию — все VARIANTS пакета")
    a2.add_argument("--top", type=int, default=2)
    a = ap.parse_args(argv)
    d = build_dataset(a.user, release=a.release) if a.cmd == "dataset" else build_replay(a.user, a.variants, a.top)
    print(f"{a.cmd}: {d}")
    return d


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
