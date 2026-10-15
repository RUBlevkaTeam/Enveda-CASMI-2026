"""Kaggle-кернел smoke PubChem-канала на нашем FPNet (WP4, docs/compliance-2026-10-15.md; публикует оркестратор).

Кернел (script, CPU по умолчанию) запускает scripts/pc_channel_runner.py подпроцессом — так же, как его будет звать
ноутбук-форк, — на наборах:
1. коммит: 12 первых (по molecule_id) молекул видимого теста, как SMOKE в яч. 10 c10 — проверка интерфейса и того,
   что списки непустые у всех 12 (assert яч. 31);
2. псевдотест kratosyan/casmi-pseudo (pseudo_test.parquet, 141 молекула MassBank вне train) — сырые f·z для
   калибровки шкалы под гейт A+B (python -m casmi.pubchem_channel calibrate, эталон — pseudo_dump.json кернела E006);
   по умолчанию ещё раз с --taut-top 200 (биты каноничного таутомера у лучших 200 обеих сторон) — сравнение вариантов;
3. по --full-test — все 400 молекул видимого теста (замер времени для скрытого прогона).
Выход в /kaggle/working: pc_commit.json, pc_pseudo.json[, pc_pseudo_taut200.json, pc_test.json] — формат pc_runner;
рядом *.diag.json (сырые значения, диагностика окон) и pcchan_summary.json. Модуль casmi/pubchem_channel.py и раннер
встраиваются в run.py литералами на момент сборки (поверх пакета из kratosyan/casmi-code: кернел не зависит от того,
обновлён ли датасет кода); --no-embed — брать модуль из casmi-code.
Кернел падает (код 1, KernelWorkerStatus ERROR), если раннер упал или не уложился в срок, у коммита есть пустые
списки или выход не по интерфейсу; остальные наборы при этом всё равно прогоняются.

Входы: kratosyan/casmi-code (наш пакет), kratosyan/casmi-artifacts (fpnet_f0..f3.pt), kratosyan/rdkit-wheel,
kratosyan/casmi-pseudo; данные — ahmedberatozer/casmi26-v2-pool (pool_meta.parquet),
dmitriigluzdov/casmi26-pubchem-popularity-prior (pc_lsid/pc_lpmid и зеркало хранилища casmi26-pubchem-tier/pc_*.npy —
как в чистой сборке prepare_kaggle_e006.py --clean --pc-ours, PC_OURS_DROP); соревнование. --tier подключает
ahmedberatozer/casmi26-pubchem-tier и берёт хранилище из него.

  python scripts/prepare_kaggle_pcchan.py --user kratosyan [--gpu] [--full-test] [--calib pc_calib.json]
  python scripts/prepare_kaggle_pcchan.py --user kratosyan --selftest     # run.py на игрушечных входах локально
  kaggle kernels push -p artifacts/kaggle/pcchan_kernel
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import config

SLUG = "casmi-pcchan-smoke"
# проверенный образ (как GOOD_IMAGE в prepare_kaggle_fusion.py / prepare_kaggle_msnet.py): Python 3.12 + torch
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
DATA_DATASETS = ["ahmedberatozer/casmi26-v2-pool", "dmitriigluzdov/casmi26-pubchem-popularity-prior"]
TIER_DATASET = "ahmedberatozer/casmi26-pubchem-tier"   # только с --tier: в чистой сборке --pc-ours его нет
OWN_DATASETS = ["casmi-code", "casmi-artifacts", "rdkit-wheel", "casmi-pseudo"]
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

RUN = """\"\"\"PubChem-канал на нашем FPNet (WP4): коммит (12 молекул) + псевдотест (scripts/prepare_kaggle_pcchan.py).
Выход в рабочей папке: pc_commit.json, pc_pseudo*.json[, pc_test.json] (+ .diag.json), pcchan_summary.json.\"\"\"
import glob, json, os, shutil, signal, subprocess, sys, time
from importlib import metadata
from pathlib import Path

INPUT = os.environ.get("PCCHAN_INPUT", "/kaggle/input")
WORK = Path(os.environ.get("PCCHAN_WORK", "/kaggle/working"))
WORKERS = __WORKERS__
FULL_TEST = __FULL_TEST__
RUNNER_ARGS = __RUNNER_ARGS__
CALIB = __CALIB__
TIER = __TIER__                    # хранилище из ahmedberatozer/casmi26-pubchem-tier, а не из зеркала dmitriigluzdov
DEADLINE = __DEADLINE__            # с на прогон раннера (--deadline); коммит — не больше COMMIT_DEADLINE
PSEUDO_TAUT = __PSEUDO_TAUT__      # > 0: второй прогон псевдотеста с --taut-top N
MODULE_SRC = __MODULE_SRC__
RUNNER_SRC = __RUNNER_SRC__
SMOKE_N = 12
COMMIT_DEADLINE = 1800
KILL_GRACE = 900                   # жёсткий срок подпроцесса = DEADLINE + KILL_GRACE (логиты, запись выхода)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def find(pat, pred=None):
    \"\"\"Самый короткий путь среди совпадений, но сначала — удовлетворяющие pred (ожидаемый датасет).\"\"\"
    hits = sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True), key=len)
    pref = [h for h in hits if pred and pred(h)]
    return (pref or hits or [None])[0]


# 1. RDKit 2026.3.3 — ключи метрики считаются той же сборкой, что у скорера
try:
    have = metadata.version("rdkit")
except metadata.PackageNotFoundError:
    have = None
if have != "2026.3.3":
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
    assert whl, f"нет колеса RDKit 2026.3.3 под {tag} (есть {have})"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
log("rdkit", have, "->", metadata.version("rdkit"))

# 2. код: пакет casmi из kratosyan/casmi-code (ссылки на файлы) + pubchem_channel.py на момент сборки кернела
pkg = sorted({os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/pipeline.py", recursive=True)
              if os.path.exists(os.path.join(os.path.dirname(p), "fpnet_model.py"))}, key=len)
assert pkg, "нет пакета casmi (kratosyan/casmi-code)"
CODE = WORK / "pcchan_code"
shutil.rmtree(CODE, ignore_errors=True)
(CODE / "casmi").mkdir(parents=True)
for f in os.listdir(pkg[0]):
    if f != "__pycache__":
        os.symlink(os.path.join(pkg[0], f), CODE / "casmi" / f)
if MODULE_SRC:
    dst = CODE / "casmi" / "pubchem_channel.py"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.write_text(MODULE_SRC)
assert (CODE / "casmi" / "pubchem_channel.py").exists(), "в casmi-code нет pubchem_channel.py — соберите без --no-embed"
RUNNER = WORK / "pc_channel_runner.py"
RUNNER.write_text(RUNNER_SRC)
if CALIB:
    (WORK / "pc_calib.json").write_text(CALIB)
log("код:", pkg[0], "| встроенный модуль:", bool(MODULE_SRC), "| калибровка:", bool(CALIB))

# 3. входы: модели — наш casmi-artifacts; хранилище — зеркало dmitriigluzdov (как в чистой сборке --pc-ours) или tier
d = lambda p: os.path.dirname(p) if p else None
mirror = lambda h: "popularity-prior" in h
paths = dict(models=d(find("fpnet_f0.pt", lambda h: "casmi-artifacts" in h)), pool_meta=find("pool_meta.parquet"),
             pc_dir=d(find("pc_smiles.npy", (lambda h: not mirror(h)) if TIER else mirror)),
             pop_dir=d(find("pc_lsid.npy", mirror)))
log("входы:", paths)
assert all(paths.values()), paths
assert "casmi-artifacts" in paths["models"], f"модели не из kratosyan/casmi-artifacts: {paths['models']}"
assert mirror(paths["pc_dir"]) != TIER, \\
    f"хранилище PubChem не из {'tier' if TIER else 'зеркала dmitriigluzdov'}: {paths['pc_dir']}"
SUMMARY = dict(pc_dir=paths["pc_dir"], tier=TIER)
FAIL = []


def summarize(res, dg, secs):
    import numpy as np
    fields = ["pc", "pc_fz", "pc_keys", "fz_top", "S", "top_pop", "best_pool_fz", "target"]
    raw = {m: v["raw"] for m, v in dg["mols"].items()}
    rel = [r["fz_top"] - r["best_pool_fz"] for r in raw.values()
           if r["fz_top"] is not None and r["best_pool_fz"] == r["best_pool_fz"]]
    S = [r["S"] for r in raw.values() if r["pc"]]
    nw = [v["diag"].get("n_window", 0) for v in dg["mols"].values()]
    ms = [v["diag"].get("secs", 0.0) for v in dg["mols"].values()]
    q = lambda v: np.percentile(v, [10, 50, 90]).round(3).tolist() if len(v) else []
    meta = dg["meta"]
    return dict(n=len(res), nonempty=sum(bool(r["pc"]) for r in res.values()),
                interface_ok=all(list(r) == fields for r in res.values()), secs=round(secs, 1),
                window_q10_50_90=q(nw), window_max=max(nw) if nw else 0, mol_secs_q10_50_90=q(ms),
                rel_raw_q10_50_90=q(rel), S_raw_q10_50_90=q(S),
                no_pool=sum(r["best_pool_fz"] != r["best_pool_fz"] for r in raw.values()),
                errors=len(meta.get("errors", {})), skipped=len(meta.get("skipped", [])),
                inputs=meta.get("inputs"), model_sha256=meta.get("model_sha256"), cfg=meta.get("cfg"),
                calib_mismatch=meta.get("calib_mismatch"))


def run(label, test_path, extra=(), deadline=DEADLINE):
    out = WORK / f"pc_{label}.json"
    cmd = [sys.executable, str(RUNNER), "--code", str(CODE), "--input", INPUT, "--test", str(test_path),
           "--out", str(out), "--workers", str(WORKERS), "--models", paths["models"], "--pool-meta", paths["pool_meta"],
           "--pc-dir", paths["pc_dir"], "--pop-dir", paths["pop_dir"], "--deadline", str(deadline)] + \\
        (["--calib", str(WORK / "pc_calib.json")] if CALIB else []) + RUNNER_ARGS + list(extra)
    log(label, "$", " ".join(cmd[1:]))
    t = time.time()
    p = subprocess.Popen(cmd, start_new_session=True)       # вывод раннера — сразу в лог кернела
    try:
        rc = p.wait(timeout=deadline + KILL_GRACE)
    except subprocess.TimeoutExpired:                       # зависший раннер: убить вместе с процессами-обработчиками
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        raise RuntimeError(f"раннер {label} не уложился в {deadline + KILL_GRACE:.0f}s — убит")
    if rc != 0:
        raise RuntimeError(f"раннер {label} упал: код {rc}")
    res = json.loads(out.read_text())
    dg = json.loads(out.with_name(out.stem + ".diag.json").read_text())
    SUMMARY[label] = summarize(res, dg, time.time() - t)
    log(label, json.dumps(SUMMARY[label], ensure_ascii=False))
    return res


def attempt(label, *a, **kw):
    \"\"\"Прогон набора; сбой записывается и не мешает остальным наборам (кернел упадёт в конце).\"\"\"
    try:
        return run(label, *a, **kw)
    except Exception as e:  # noqa: BLE001
        FAIL.append(f"{label}: {e!r}")
        log("ОШИБКА", label, repr(e))
        return None


# 4. коммит: 12 первых молекул видимого теста (как SMOKE_N в яч. 10 c10)
import pandas as pd
comp = find("test.parquet", lambda h: "enveda" in h.lower())
assert comp, "нет test.parquet соревнования"
te = pd.read_parquet(comp)
keep = sorted(te.molecule_id.astype(str).unique())[:SMOKE_N]
te[te.molecule_id.astype(str).isin(keep)].to_parquet(WORK / "commit_test.parquet")
res = attempt("commit", WORK / "commit_test.parquet", deadline=min(DEADLINE, COMMIT_DEADLINE))
empty = [m for m in keep if not (res or {}).get(m, {}).get("pc")]
SUMMARY["commit_empty"] = empty
log("коммит: все 12 списков непустые" if not empty else f"коммит: пустые списки {empty}")

# 5. псевдотест (калибровка шкалы офлайн: python -m casmi.pubchem_channel calibrate)
pt = find("pseudo_test.parquet")
if pt:
    attempt("pseudo", pt)
    if PSEUDO_TAUT:
        attempt(f"pseudo_taut{PSEUDO_TAUT}", pt, ["--taut-top", str(PSEUDO_TAUT)])
else:
    log("нет pseudo_test.parquet (kratosyan/casmi-pseudo) — псевдотест пропущен")
if FULL_TEST:
    attempt("test", comp)
bad_iface = [k for k, v in SUMMARY.items() if isinstance(v, dict) and v.get("interface_ok") is False]
SUMMARY.update(failures=FAIL, interface_bad=bad_iface)
(WORK / "pcchan_summary.json").write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False))
shutil.rmtree(CODE, ignore_errors=True)
(WORK / "commit_test.parquet").unlink(missing_ok=True)
log("итог", json.dumps(SUMMARY, ensure_ascii=False))
if FAIL or empty or bad_iface:
    log(f"SMOKE_FAIL: сбои {FAIL}, пустые списки коммита {empty}, интерфейс {bad_iface}")
    sys.exit(1)
log("SMOKE_OK")
"""


def build_run(workers: int = 4, full_test: bool = False, runner_args: list[str] | None = None,
              calib: str | None = None, embed: bool = True, tier: bool = False, deadline: float = 10800.0,
              pseudo_taut: int = 200) -> str:
    root = config.PROJECT_ROOT
    module = (root / "src" / "casmi" / "pubchem_channel.py").read_text() if embed else None
    runner = (root / "scripts" / "pc_channel_runner.py").read_text()
    out = RUN
    for tok, val in [("__WORKERS__", repr(int(workers))), ("__FULL_TEST__", repr(bool(full_test))),
                     ("__RUNNER_ARGS__", repr(list(runner_args or []))), ("__CALIB__", repr(calib)),
                     ("__TIER__", repr(bool(tier))), ("__DEADLINE__", repr(float(deadline))),
                     ("__PSEUDO_TAUT__", repr(int(pseudo_taut))),
                     ("__MODULE_SRC__", repr(module)), ("__RUNNER_SRC__", repr(runner))]:
        assert out.count(tok) == 1, tok
        out = out.replace(tok, val)
    compile(out, "run.py", "exec")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Игрушечные входы в раскладке /kaggle/input (для --selftest и tests/test_pubchem_channel.py)
# ---------------------------------------------------------------------------------------------------------------------
# группы изомеров (одна масса) + посторонние; «плохой» SMILES — проверка пропуска неразборчивых строк хранилища
TOY_PUBCHEM = ["OCC(O)C(O)C(O)C(O)C=O", "OCC1OC(CO)(O)C(O)C1O", "OC1C(O)C(O)C(O)C(O)C1O", "OCC1OC(O)C(O)C(O)C1O",
               "OCC1(O)OC(CO)C(O)C1O", "C1CC(", "CC(=O)OC1=CC=CC=C1C(=O)O", "OC(=O)C=CC1=CC(O)=C(O)C=C1",
               "CC(=O)OC1=CC=C(C=C1)C(=O)O", "CC(=O)Oc1cccc(c1)C(=O)O", "COC(=O)C1=CC=CC=C1OC=O",
               "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC1=NC2=C(N1)C(=O)N(C)C(=O)N2C", "CCO", "CC(C)O", "CCCO"]
TOY_DELTA = ["OCC1(O)OCC(O)C(O)C1O", "OC(=O)C1=CC=CC=C1OC(=O)C"]       # вторая — тот же ключ, что у аспирина
TOY_POOL = ["OCC1OC(O)C(O)C(O)C1O", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CCCCCC"]
PROTON = 1.007276


def _mass(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smiles)
    return float(ExactMolWt(m)) if m is not None else 999.0


def _store(dst: Path, smiles: list[str], prefix: str, pop_dir: Path, rng) -> None:
    mass = np.array([_mass(s) for s in smiles])
    order = np.argsort(mass, kind="stable")
    raw = [smiles[i].encode() for i in order]
    off = np.concatenate([[0], np.cumsum([len(b) for b in raw])]).astype(np.int64)
    dst.mkdir(parents=True, exist_ok=True)
    pop_dir.mkdir(parents=True, exist_ok=True)
    np.save(dst / f"{prefix}mass.npy", mass[order])
    np.save(dst / f"{prefix}off.npy", off)
    np.save(dst / f"{prefix}smiles.npy", np.frombuffer(b"".join(raw), np.uint8))
    np.save(pop_dir / f"{prefix}lsid.npy", rng.uniform(0, 8, len(smiles)).astype(np.float16))
    np.save(pop_dir / f"{prefix}lpmid.npy", rng.uniform(0, 4, len(smiles)).astype(np.float16))


def _spectra(mid: str, smiles: str, adduct: str, rng, n: int = 2) -> list[dict]:
    m = _mass(smiles)
    pmz = m + PROTON if adduct.endswith("+") else m - PROTON
    rows = []
    for k in range(n):
        mz = np.sort(rng.uniform(40, pmz - 1, 12))
        rows.append(dict(molecule_id=mid, spectrum_id=f"{mid}_{k}", ms2_mzs=mz, ms2_normalized_intensities=rng.uniform(0.01, 1, 12),
                         adduct=adduct, ionization_mode="positive" if adduct.endswith("+") else "negative",
                         instrument_type="timsTOF", precursor_mz=pmz, collision_energy_ev=[20.0 * (k + 1)]))
    return rows


def make_toy_inputs(root: Path, n_test: int = 13, seed: int = 0) -> dict:
    """Игрушечное дерево /kaggle/input: код, крошечный FPNet со случайными весами, пул, хранилище PubChem,
    популярность (+ delta), test.parquet соревнования (n_test молекул) и псевдотест. → пути."""
    import torch

    from casmi.fpnet_model import FPNet, save_model
    from casmi.metric import metric_ik14
    rng = np.random.default_rng(seed)
    root = Path(root)
    ds = root / "datasets"
    shutil.copytree(config.PROJECT_ROOT / "src" / "casmi", ds / "kratosyan" / "casmi-code" / "casmi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pubchem_channel.py"))
    art = ds / "kratosyan" / "casmi-artifacts"
    art.mkdir(parents=True)
    torch.manual_seed(seed)
    for f in (0, 1):
        save_model(FPNet(dict(d=16, layers=1, heads=2, ff=32, head_hidden=32, n_fourier=8)), art / f"fpnet_f{f}.pt")
    pool = ds / "ahmedberatozer" / "casmi26-v2-pool"
    pool.mkdir(parents=True)
    pm = pd.DataFrame({"smiles": TOY_POOL, "mass": [_mass(s) for s in TOY_POOL],
                       "key": [metric_ik14(s) for s in TOY_POOL]}).sort_values("mass", kind="stable")
    pm.assign(pid=np.arange(len(pm)), formula="").to_parquet(pool / "pool_meta.parquet")
    pop = ds / "dmitriigluzdov" / "casmi26-pubchem-popularity-prior"
    mirror = pop / "casmi26-pubchem-tier"                   # зеркало хранилища (как в датасете dmitriigluzdov)
    _store(mirror, TOY_PUBCHEM, "pc_", pop, rng)
    shutil.copytree(mirror, ds / "ahmedberatozer" / "casmi26-pubchem-tier")   # сам tier (--tier): та же копия
    _store(pop, TOY_DELTA, "delta_pc_", pop, rng)
    truths = ["OCC(O)C(O)C(O)C(O)C=O", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CCO"]
    rows = []
    for i in range(n_test):
        rows += _spectra(f"m_{i:03d}", truths[i % len(truths)], "[M+H]+" if i % 3 else "[M-H]-", rng)
    comp = root / "competitions" / "enveda-casmi26-molecule-id-mass-spectra"
    comp.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(comp / "test.parquet")
    pseudo = ds / "kratosyan" / "casmi-pseudo"
    pseudo.mkdir(parents=True)
    prow = []
    for i, s in enumerate(truths[:3]):
        prow += _spectra(f"p_{i:03d}", s, "[M+H]+", rng, n=1)
    pd.DataFrame(prow).to_parquet(pseudo / "pseudo_test.parquet")
    return dict(root=str(root), code=str(ds / "kratosyan" / "casmi-code" / "casmi"), models=str(art),
                pool_meta=str(pool / "pool_meta.parquet"), pc_dir=str(mirror),
                tier_dir=str(ds / "ahmedberatozer" / "casmi26-pubchem-tier"), pop_dir=str(pop), test=str(comp / "test.parquet"), pseudo=str(pseudo / "pseudo_test.parquet"))


def run_toy(toy: dict, work: Path, timeout: float = 900, **build) -> subprocess.CompletedProcess:
    """run.py (build_run(**build)) на игрушечном дереве toy, рабочая папка work."""
    work.mkdir(parents=True, exist_ok=True)
    run_py = work / "run.py"
    run_py.write_text(build_run(**build))
    env = dict(os.environ, PCCHAN_INPUT=toy["root"], PCCHAN_WORK=str(work),
               PCCHAN_CODE_LINK_DIR=str(work.parent / f"link_{work.name}"))
    return subprocess.run([sys.executable, str(run_py)], env=env, cwd=str(work), capture_output=True, text=True,
                          timeout=timeout)


def selftest(workers: int = 2, keep: str | None = None) -> dict:
    """run.py на игрушечных входах (PCCHAN_INPUT / PCCHAN_WORK) → pcchan_summary.json."""
    tmp = Path(keep or tempfile.mkdtemp(prefix="pcchan_selftest_"))
    shutil.rmtree(tmp, ignore_errors=True)
    toy = make_toy_inputs(tmp / "input")
    work = tmp / "working"
    r = run_toy(toy, work, workers=workers, full_test=True, deadline=600.0)
    print(r.stdout[-6000:])
    print(r.stderr[-3000:])
    assert r.returncode == 0 and "SMOKE_OK" in r.stdout, "run.py упал на игрушечных входах"
    summary = json.loads((work / "pcchan_summary.json").read_text())
    assert summary["commit"]["n"] == 12 and summary["commit"]["interface_ok"], summary
    assert summary["pseudo"]["n"] == 3 and summary["pseudo_taut200"]["n"] == 3 and summary["test"]["n"] == 13, summary
    assert summary["pseudo_taut200"]["cfg"]["taut_top"] == 200 and summary["pseudo"]["cfg"]["taut_top"] == 0, summary
    assert not summary["commit_empty"] and not summary["failures"], summary
    assert "popularity-prior" in summary["pc_dir"] and summary["commit"]["inputs"]["n_store"] == [len(TOY_PUBCHEM)]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default=SLUG)
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/pcchan_kernel)")
    ap.add_argument("--gpu", action="store_true", help="T4 (FPNet быстрее; по умолчанию CPU — FPNet маленький)")
    ap.add_argument("--workers", type=int, default=4, help="процессы окон PubChem (CPU-кернел — 4 ядра)")
    ap.add_argument("--full-test", action="store_true", help="ещё все молекулы видимого теста (замер времени)")
    ap.add_argument("--calib", default=None, help="pc_calib.json: применить калибровку (иначе сырые f·z)")
    ap.add_argument("--delta", action="store_true", help="добавить delta_pc_* dmitriigluzdov")
    ap.add_argument("--taut-top", type=int, default=0)
    ap.add_argument("--instr", default=None)
    ap.add_argument("--no-embed", action="store_true", help="модуль канала — из kratosyan/casmi-code")
    ap.add_argument("--tier", action="store_true",
                    help=f"подключить {TIER_DATASET} и брать хранилище из него (по умолчанию — зеркало dmitriigluzdov)")
    ap.add_argument("--deadline", type=float, default=10800.0,
                    help="с на прогон раннера (псевдотест, полный тест; коммит — до 1800); жёсткий срок +900")
    ap.add_argument("--pseudo-taut", type=int, default=200,
                    help="второй прогон псевдотеста с --taut-top N; 0 — без него")
    ap.add_argument("--selftest", action="store_true", help="прогнать run.py на игрушечных входах локально")
    args = ap.parse_args()
    if args.selftest:
        print("selftest:", json.dumps(selftest(), ensure_ascii=False))
    runner_args = (["--delta"] if args.delta else []) + (["--taut-top", str(args.taut_top)] if args.taut_top else []) + \
        (["--instr", args.instr] if args.instr else [])
    calib = Path(args.calib).read_text() if args.calib else None
    k = Path(args.out) if args.out else config.artifacts_dir() / "kaggle" / "pcchan_kernel"
    shutil.rmtree(k, ignore_errors=True)
    k.mkdir(parents=True)
    (k / "run.py").write_text(build_run(args.workers, args.full_test, runner_args, calib, not args.no_embed,
                                        args.tier, args.deadline, args.pseudo_taut))
    meta = {"id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": bool(args.gpu), "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [f"{args.user}/{d}" for d in OWN_DATASETS] + DATA_DATASETS +
            ([TIER_DATASET] if args.tier else []),
            "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": [],
            "docker_image": GOOD_IMAGE}
    if args.gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"кернел: {k}  →  kaggle kernels push -p {k}" + ("  (GPU)" if args.gpu else "  (CPU)"))


if __name__ == "__main__":
    main()
