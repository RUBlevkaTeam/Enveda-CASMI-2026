"""Трек B: GPU-кернел дообучения GLACIER (G1 — F-cal + мини-V2 + ворота K1; G3/G4 — F2 / F1 с резюме;
docs/glacier-ft-plan.md §3, §5). Публикация — только по согласию пользователя.

Входы: <user>/casmi-train-code (пакет casmi с glft + scripts как casmi_scripts), <user>/rdkit-wheel, выход
<user>/casmi-glft-data (art/glft/data: элементы и бенч V2), ahmedberatozer/casmi26-glacier (ckpt/glacier.pt —
официальный MSG, старт и база мини-V2); для резюме — выход прошлого кернела (--resume-kernel; в нём ищется
glft/<--resume-run>/state.pt, по умолчанию имя этого прогона, «*» — любой прогон). Перед обучением из папки резюме в
/kaggle/working/glft/<run> переносятся export_best.pt, export_last.pt, summary.json и train.log прошлой сессии (лучший
экспорт не теряется, если в этой сессии val не улучшился). Шаги: python -m casmi.glft.train (бюджет --train-hours) →
glft_train.py v2mini (база против export_best.pt на --v2-n молекулах V2-A и V2-B) → glft_train.py k1. Продукты:
/kaggle/working/glft/<run>/ (export_best.pt, export_last.pt, state.pt, summary.json, v2mini.json, k1.json, train.log).

  python scripts/prepare_kaggle_glft_train.py --user kratosyan --run cal --mode cal --src AB --hours 1.75 --train-hours 1.0
  python scripts/prepare_kaggle_glft_train.py --user kartu72 --res-user kratosyan --run F2 --mode full --src AB \\
      --hours 11.5 --train-hours 9.5 [--resume-kernel kartu72/casmi-glft-train-f2 [--resume-run F2]]
  kaggle kernels push -p artifacts/kaggle/glft_train_<run>      # (по согласию; GPU T4)
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi import config  # noqa: E402

SLUG = "casmi-glft-train"
GLACIER_DS = "ahmedberatozer/casmi26-glacier"

KERNEL = r'''"""Трек B: дообучение GLACIER (scripts/prepare_kaggle_glft_train.py)."""
import glob, json, os, shutil, subprocess, sys, time

CFG = __CONFIG__
INPUT = os.environ.get("GLFT_INPUT", "/kaggle/input")
WORK = os.environ.get("GLFT_WORK", "/tmp/glft")
OUT = os.environ.get("GLFT_OUT", "/kaggle/working")
RDKIT = "2026.3.3"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def find_all(pattern):
    return sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True), key=len)


def find(pattern):
    hits = find_all(pattern)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def ensure_rdkit():
    from importlib import metadata
    try:
        have = metadata.version("rdkit")
    except metadata.PackageNotFoundError:
        have = None
    if have == RDKIT:
        return
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in find_all(f"rdkit-{RDKIT}-*.whl") if tag in os.path.basename(w)]
    if whl:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]],
                           capture_output=True, text=True)
        log("rdkit:", whl[0], "rc", r.returncode, r.stderr[-300:])


def main():
    os.makedirs(WORK, exist_ok=True)
    ensure_rdkit()
    pkg = sorted({os.path.dirname(p) for p in find_all("kaggle_art.py")}, key=len)
    scripts = sorted(glob.glob(os.path.join(INPUT, "**", "casmi_scripts"), recursive=True), key=len)
    assert pkg and scripts and os.path.isdir(os.path.join(pkg[0], "glft")), "нет casmi-train-code с glft"
    code = os.path.join(WORK, "casmi_code")
    os.makedirs(code, exist_ok=True)
    if not os.path.islink(os.path.join(code, "casmi")):
        os.symlink(pkg[0], os.path.join(code, "casmi"))
    env = dict(os.environ, PYTHONPATH=code)
    items = os.path.dirname(find("glft/data/manifest.json"))
    init = find("casmi26-glacier/**/ckpt/glacier.pt")
    out = os.path.join(OUT, "glft", CFG["run"])
    os.makedirs(out, exist_ok=True)
    resume = find_all(f"glft/{CFG.get('resume_run') or CFG['run']}/state.pt")
    if resume:                       # файлы прошлой сессии — в папку этой (лучший экспорт, сводка, журнал)
        rdir = os.path.dirname(resume[0])
        for f in ("export_best.pt", "export_last.pt", "summary.json", "train.log"):
            src, dst = os.path.join(rdir, f), os.path.join(out, f)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        log("резюме из", rdir, "файлы:", sorted(os.listdir(out)))
    cmd = [sys.executable, "-m", "casmi.glft.train", "--items", items, "--init", init, "--out", out,
           "--mode", CFG["mode"], "--src", CFG["src"], "--hours", str(CFG["train_hours"])] + CFG["train_args"]
    if resume:
        cmd += ["--resume", resume[0]]
    log("обучение:", " ".join(cmd[2:]))
    with open(os.path.join(out, "train.log"), "a") as f:
        p = subprocess.Popen(cmd, env=env, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            print(line, end="", flush=True)
        rc = p.wait()
    log("обучение rc", rc)
    best = os.path.join(out, "export_best.pt")
    if CFG["v2_n"] > 0 and os.path.exists(best):
        left = CFG["hours"] * 3600 - (time.time() - T0) - 600
        if left > 600:
            v = [sys.executable, os.path.join(scripts[0], "glft_train.py"), "v2mini", "--data", items, "--base", init,
                 "--new", best, "--n", str(CFG["v2_n"]), "--out", os.path.join(out, "v2mini.json"),
                 "--budget-min", str(round(left / 60 / 2.2, 1))]
            log("мини-V2:", " ".join(v[2:]))
            subprocess.run(v, env=env, cwd=WORK)
        else:
            log("мини-V2 пропущен: нет времени")
    if os.path.exists(os.path.join(out, "summary.json")):
        subprocess.run([sys.executable, os.path.join(scripts[0], "glft_train.py"), "k1", "--summary",
                        os.path.join(out, "summary.json"), "--v2mini", os.path.join(out, "v2mini.json"), "--out",
                        os.path.join(out, "k1.json")], env=env, cwd=WORK)
    k1 = json.load(open(os.path.join(out, "k1.json"))) if os.path.exists(os.path.join(out, "k1.json")) else {}
    log(f"GLFT TRAIN DONE rc {rc}; K1 {k1.get('verdict')} {k1.get('values')}")


if __name__ == "__main__":
    main()
'''


def kernel_config(run: str, mode: str, src: str, hours: float, train_hours: float, v2_n: int = 300,
                  train_args: list[str] = (), resume_run: str | None = None) -> dict:
    if mode not in ("cal", "dec", "full"):
        raise ValueError(f"режим {mode}: cal | dec | full")
    if train_hours > hours - 0.25:
        raise ValueError(f"обучение {train_hours} ч не оставляет времени в сессии {hours} ч (мини-V2, экспорт)")
    if hours > 11.8:
        raise ValueError("сессия Kaggle GPU — не больше 12 ч")
    from casmi.glft import train
    train.build_parser().parse_args(["--items", "x", "--init", "x", "--out", "x", "--mode", mode, "--src", src,
                                     *train_args])
    return {"run": run, "mode": mode, "src": src, "hours": float(hours), "train_hours": float(train_hours),
            "v2_n": int(v2_n), "train_args": list(train_args), "resume_run": resume_run,
            "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def kernel_source(cfg: dict) -> str:
    src = KERNEL.replace("__CONFIG__", repr(cfg))
    compile(src, "run.py", "exec")
    return src


def kernel_metadata(user: str, slug: str, resume_kernel: str | None, res_user: str | None = None,
                    image: str | None = None) -> dict:
    """user — владелец кернела (чья квота GPU), res_user — владелец кода, колёс и данных G2 (по умолчанию user;
    сокоманднику их заранее открывают через Share, docs/team-gpu.md)."""
    if image is None:
        from prepare_kaggle_fusion import GOOD_IMAGE
        image = GOOD_IMAGE
    r = res_user or user
    ks = [f"{r}/casmi-glft-data"]
    if resume_kernel:
        ks.append(resume_kernel if "/" in resume_kernel else f"{user}/{resume_kernel}")
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [f"{r}/casmi-train-code", f"{r}/rdkit-wheel", GLACIER_DS],
            "competition_sources": [], "kernel_sources": ks, "model_sources": [], "machine_shape": "NvidiaTeslaT4",
            "docker_image": image}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--res-user", default=None,
                    help="владелец casmi-train-code / rdkit-wheel / casmi-glft-data (по умолчанию --user)")
    ap.add_argument("--run", required=True, help="имя прогона (папка glft/<run>, слаг casmi-glft-train-<run>)")
    ap.add_argument("--mode", choices=["cal", "dec", "full"], required=True)
    ap.add_argument("--src", choices=["A", "AB"], default="AB")
    ap.add_argument("--hours", type=float, default=11.5, help="вся сессия")
    ap.add_argument("--train-hours", type=float, default=9.5, help="бюджет обучения внутри сессии")
    ap.add_argument("--v2-n", type=int, default=300)
    ap.add_argument("--resume-kernel", default=None)
    ap.add_argument("--resume-run", default=None,
                    help="прогон, чей state.pt продолжать (папка glft/<имя> в --resume-kernel; по умолчанию --run; «*» — любой)")
    ap.add_argument("--train-args", default="", help="доп. аргументы casmi.glft.train, например \"--lr 5e-5 --l2sp 1e-3\"")
    a = ap.parse_args(argv)
    cfg = kernel_config(a.run, a.mode, a.src, a.hours, a.train_hours, a.v2_n, shlex.split(a.train_args), a.resume_run)
    slug = f"{SLUG}-{a.run}".lower().replace("_", "-")
    d = config.artifacts_dir() / "kaggle" / f"glft_train_{a.run}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(kernel_source(cfg))
    meta = kernel_metadata(a.user, slug, a.resume_kernel, a.res_user)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"кернел {slug}: {d}")
    return d


if __name__ == "__main__":
    main()
