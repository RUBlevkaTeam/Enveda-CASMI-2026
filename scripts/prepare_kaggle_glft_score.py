"""Трек B: GPU-кернел скоринга GLACIER своим скорером (casmi.glft.score на ядре casmi.glr; docs/glacier-ft-plan.md
§4–5). Публикация — только по согласию пользователя.

Режимы:
  parity — G0 (≤ 0.5 T4-ч): parity_n молекул валидации (у которых есть официальные скоры шардов kartu72 bcsim), вход
           раннера строим сами из gl_queries (только [M+H]+). Скоры: (а) свой раннер, RDKit основного окружения;
           (б) свой раннер с site RDKit 2025.03 (колёса casmi26-iceberg, как у gl_runner); (в) gl_runner из
           casmi26-glacier на ТОМ ЖЕ входе (только диагностика, в пайплайн не идёт). Сравнения: (б)−(в) — паритет раннера,
           (а)−официальные шарды — паритет всего пути (вход + раннер + RDKit). → glft/parity/parity.json (вердикт
           PARITY_RUNNER / PARITY_PIPE: PASS | FAIL) и parity_pairs.parquet;
  valid  — G5: пары валидации V1 (bc/<bc_tag>/gl_cands.parquet, set = valid; шард k из n по crc32(molecule_id)) →
           art/bc/glft/<tag>/gl_scores_<k>of<n>.parquet (формат шардов bcsim: molecule_id, cand_smiles, set, split, fold,
           modes, build, gl, status, src, chunk) — слияние и оценка: prepare_kaggle_glft_eval.py --stage g5;
  v2     — G2 / G5: пары бенча V2 (glft/data/v2_cands.parquet) → art/glft/v2/<tag>/gl_scores_<k>of<n>.parquet.
Чекпойнт: official — ckpt/glacier.pt из ahmedberatozer/casmi26-glacier (официальный MSG, тензоры сверены, §28);
иначе — путь-шаблон внутри входов, например glft/run_F2/export_best.pt (выход кернела дообучения --ckpt-kernel).
Чанки по молекулам под бюджет (--hours), шард пишется после каждого чанка; вердикт в логе: GLFT SCORE OK | PARTIAL | FAIL.
Время: ~35 мин на шард из двух для V1 (139 755 пар, как bcsim), V2 ~0.5 ч на чекпойнт, parity ~15–25 мин.

  python scripts/prepare_kaggle_glft_score.py --user kratosyan --mode parity --parity-n 60
  python scripts/prepare_kaggle_glft_score.py --user kratosyan --mode valid --tag F2 --ckpt glft/run_F2/export_best.pt \\
      --ckpt-kernel casmi-glft-train-f2 --shards 2               # → папки glft_score_valid_F2_0of2, _1of2
  python scripts/prepare_kaggle_glft_score.py --user kratosyan --mode v2 --tag official --ckpt official
  kaggle kernels push -p artifacts/kaggle/<папка>                 # (по согласию)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi import config  # noqa: E402

SLUG = "casmi-glft-score"
GLACIER_DS = "ahmedberatozer/casmi26-glacier"     # официальный чекпойнт MSG (+ gl_runner — только паритет)
ICEBERG_DS = "ahmedberatozer/casmi26-iceberg"     # колёса (RDKit 2025.03) для site — только паритет / --site ice
GL_SHARDS = ["kartu72/casmi-train-bcsim0", "kartu72/casmi-train-bcsim1"]
WHEEL_SLUG = "rdkit-wheel"

KERNEL = r'''"""Трек B: скоринг GLACIER своим раннером (scripts/prepare_kaggle_glft_score.py)."""
import glob, json, os, shutil, subprocess, sys, time, traceback, zlib

import numpy as np
import pandas as pd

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
    if len(hits) > 1:
        log(f"{pattern}: {len(hits)} совпадений, берётся {hits[0]}")
    return hits[0]


def ensure_rdkit():
    from importlib import metadata
    try:
        have = metadata.version("rdkit")
    except metadata.PackageNotFoundError:
        have = None
    if have == RDKIT:
        return have
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in find_all(f"rdkit-{RDKIT}-*.whl") if tag in os.path.basename(w)]
    if not whl:
        log(f"RDKit {RDKIT} под {tag} не найден (в образе {have})")
        return have
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]],
                       capture_output=True, text=True)
    log("rdkit:", whl[0], "rc", r.returncode, r.stderr[-300:])
    return RDKIT if r.returncode == 0 else have


def code_dir():
    """Пакет casmi из датасета кода (casmi-train-code: папка с kaggle_art.py) → /tmp/casmi_code/casmi."""
    pkg = sorted({os.path.dirname(p) for p in find_all("kaggle_art.py")}, key=len)
    if not pkg or not os.path.isdir(os.path.join(pkg[0], "glft")):
        raise FileNotFoundError("нет пакета casmi с glft (датасет casmi-train-code не обновлён?)")
    code = os.path.join(WORK, "casmi_code")
    os.makedirs(code, exist_ok=True)
    if not os.path.islink(os.path.join(code, "casmi")):
        os.symlink(pkg[0], os.path.join(code, "casmi"))
    sys.path.insert(0, code)
    return code


def ice_site():
    """site с RDKit 2025.03 из колёс casmi26-iceberg (pip --target, как у ноутбука; код датасета не исполняется)."""
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    pkg = os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
    srcs = sorted(glob.glob(os.path.join(pkg, "wheels", "*.whl.ice")) + glob.glob(os.path.join(pkg, "wheels", "*.whl")))
    ok = set(sys_tags())
    keep, rd = [], None
    for w in srcs:
        name = os.path.basename(w).removesuffix(".ice")
        _, ver, _, tags = parse_wheel_filename(name)
        if name.lower().startswith("rdkit"):
            if rd is None and str(ver).startswith("2025.3") and ok.intersection(tags):
                rd = w                    # одно колесо RDKit 2025.03 под этот интерпретатор
            continue
        keep.append(w)
    if rd is None:
        raise FileNotFoundError("нет колеса RDKit 2025.03 под этот интерпретатор в casmi26-iceberg/wheels")
    keep.append(rd)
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
    log("ice site rc", r.returncode, (r.stdout or "")[-300:])
    if r.returncode != 0:
        raise RuntimeError("ice site: pip не удался")
    with open(os.path.join(site, ".ice_site_ok"), "w") as f:
        f.write("\n".join(os.path.basename(w) for w in srcs))
    return site, pkg


def ckpt_path():
    c = CFG["ckpt"]
    if c == "official":
        return find("casmi26-glacier/**/ckpt/glacier.pt")
    return find(c)


def run_ours(items, ckpt, tag, budget, site=None):
    os.makedirs(os.path.join(WORK, tag), exist_ok=True)
    inp, out = os.path.join(WORK, tag, "in.json"), os.path.join(WORK, tag, "out.json")
    with open(inp, "w") as f:
        json.dump(items, f)
    if os.path.exists(out + ".meta.json"):
        os.remove(out + ".meta.json")
    env = dict(os.environ, PYTHONPATH=CODE)
    cmd = [sys.executable, "-m", "casmi.glft.score", inp, out, "--ckpt", ckpt, "--device", DEVICE,
           "--budget", str(max(60.0, budget)), "--bs", str(CFG["bs"])] + (["--site", site] if site else [])
    r = subprocess.run(cmd, env=env, cwd=WORK, timeout=max(120.0, budget + 600))
    meta = json.load(open(out + ".meta.json")) if os.path.exists(out + ".meta.json") else {"status": f"rc {r.returncode}"}
    return (json.load(open(out)) if os.path.exists(out) else {}), meta


def run_gl_runner(items, site, pkg, budget):
    tag = "gl_runner"
    os.makedirs(os.path.join(WORK, tag), exist_ok=True)
    inp, out = os.path.join(WORK, tag, "in.json"), os.path.join(WORK, tag, "out.json")
    with open(inp, "w") as f:
        json.dump(items, f)
    gl_pkg = os.path.dirname(find("casmi26-glacier/**/gl_runner.py"))
    cmd = [sys.executable, os.path.join(gl_pkg, "gl_runner.py"), gl_pkg, inp, out, "--device", DEVICE,
           "--budget", str(max(60.0, budget)), "--site", site, "--wheels", os.path.join(pkg, "wheels"), "--any-rdkit"]
    r = subprocess.run(cmd, cwd=WORK, timeout=max(120.0, budget + 600))
    meta = json.load(open(out + ".meta.json")) if os.path.exists(out + ".meta.json") else {"status": f"rc {r.returncode}"}
    return (json.load(open(out)) if os.path.exists(out) else {}), meta


def shard_of(mols, k, n):
    return np.array([zlib.crc32(str(m).encode()) % n == k for m in mols], bool)


def load_pairs():
    """Пары и спектры режима → (кадр пар, кадр спектров, подпись сборки)."""
    if CFG["mode"] in ("valid", "parity"):
        cp = find(f"art/bc/{CFG['bc_tag']}/gl_cands.parquet")
        bdir = os.path.dirname(cp)
        c = pd.read_parquet(cp)
        c = c[c["set"] == "valid"].reset_index(drop=True)
        q = pd.read_parquet(os.path.join(bdir, "gl_queries.parquet"))
        info = json.load(open(os.path.join(bdir, "gl_inputs.json"))) if os.path.exists(
            os.path.join(bdir, "gl_inputs.json")) else {}
        return c, q, info.get("build_id")
    c = pd.read_parquet(find("glft/data/v2_cands.parquet"))
    q = pd.read_parquet(find("glft/data/v2_queries.parquet"))
    return c, q, "v2"


def parity(c, q, ckpt):
    """Паритет: свой раннер (основное окружение и site RDKit 2025.03) против gl_runner на том же входе и против
    официальных шардов bcsim."""
    from casmi.glft import score as gls
    off = pd.concat([pd.read_parquet(p) for p in find_all("art/bc/gl/gl_scores_*of*.parquet")], ignore_index=True)
    off = off[(off["set"] == "valid") & (off["status"] == "ok")]
    mols = np.array(sorted(set(off["molecule_id"].astype(str)) & set(c["molecule_id"].astype(str))))
    rng = np.random.default_rng(int(CFG["seed"]))
    pick = set(rng.choice(mols, min(int(CFG["parity_n"]), len(mols)), replace=False))
    cc = c[c["molecule_id"].astype(str).isin(pick)].reset_index(drop=True)
    items = gls.items_from_queries(cc, q)
    budget = float(CFG["hours"]) * 3600 / 4
    res = {"n_mols": len(pick), "n_pairs": int(len(cc))}
    sc = cc[["molecule_id", "cand_smiles", "split", "modes"]].copy()
    o = off.drop_duplicates(["molecule_id", "cand_smiles"]).set_index(["molecule_id", "cand_smiles"])["gl"]
    sc["official"] = o.reindex(list(zip(sc["molecule_id"], sc["cand_smiles"]))).to_numpy(np.float64)
    r_main, m_main = run_ours(items, ckpt, "ours_main", budget)
    sc["ours_main"] = gls.scores_frame(r_main, sc)["gl"].to_numpy()
    res["meta_ours_main"] = {k: m_main.get(k) for k in ("status", "rdkit", "pred_per_s", "seconds", "n_scored")}
    try:
        site, pkg = ice_site()
        r_site, m_site = run_ours(items, ckpt, "ours_site", budget, site=site)
        sc["ours_site"] = gls.scores_frame(r_site, sc)["gl"].to_numpy()
        res["meta_ours_site"] = {k: m_site.get(k) for k in ("status", "rdkit", "pred_per_s", "seconds", "n_scored")}
        r_gl, m_gl = run_gl_runner(items, site, pkg, budget)
        sc["gl_runner"] = gls.scores_frame(r_gl, sc)["gl"].to_numpy()
        res["meta_gl_runner"] = {k: m_gl.get(k) for k in ("status", "rdkit", "pred_per_s", "seconds", "n_scored")}
    except Exception as e:
        res["site_error"] = repr(e)[:500]
        log("site / gl_runner:", repr(e))

    def cmp(a, b):
        if a not in sc.columns or b not in sc.columns:
            return None
        x, y = sc[a].to_numpy(np.float64), sc[b].to_numpy(np.float64)
        both = np.isfinite(x) & np.isfinite(y)
        d = np.abs(x[both] - y[both])
        top = []
        for _, g in sc[both].groupby("molecule_id"):
            if len(g) >= 2:
                top.append(int(np.argmax(g[a].to_numpy()) == np.argmax(g[b].to_numpy())))
        cov = {"only_" + a: int((np.isfinite(x) & ~np.isfinite(y)).sum()), "only_" + b: int((~np.isfinite(x)
                                                                                             & np.isfinite(y)).sum())}
        return {"n": int(both.sum()), "max": float(d.max()) if len(d) else None,
                "q95": float(np.quantile(d, 0.95)) if len(d) else None, "median": float(np.median(d)) if len(d) else None,
                "top1_agree": float(np.mean(top)) if top else None, **cov}

    res["cmp"] = {f"{a}-{b}": cmp(a, b) for a, b in (("ours_site", "gl_runner"), ("ours_main", "official"),
                                                     ("ours_site", "official"), ("gl_runner", "official"),
                                                     ("ours_main", "ours_site"))}
    rr = res["cmp"].get("ours_site-gl_runner")
    pp = res["cmp"].get("ours_main-official")
    res["verdict"] = {
        "PARITY_RUNNER": None if not rr or rr["q95"] is None else ("PASS" if rr["q95"] <= CFG["tol_runner"]
                                                                   and rr["max"] <= 1e-3 else "FAIL"),
        "PARITY_PIPE": None if not pp or pp["q95"] is None else ("PASS" if pp["q95"] <= CFG["tol_pipe"]
                                                                 and (pp["top1_agree"] or 0) >= 0.99 else "FAIL")}
    d = os.path.join(OUT, "glft", "parity")
    os.makedirs(d, exist_ok=True)
    sc.to_parquet(os.path.join(d, "parity_pairs.parquet"), index=False)
    with open(os.path.join(d, "parity.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    log("ПАРИТЕТ:", json.dumps(res["cmp"], default=str))
    log(f"GLFT PARITY: runner {res['verdict']['PARITY_RUNNER']}, pipe {res['verdict']['PARITY_PIPE']}")
    return res


def score(c, q, build, ckpt):
    from casmi.glft import score as gls
    k, n = int(CFG["shard"]), int(CFG["n_shards"])
    c = c[shard_of(c["molecule_id"].astype(str), k, n)].reset_index(drop=True)
    sub = "bc/glft" if CFG["mode"] == "valid" else "glft/v2"
    out_dir = os.path.join(OUT, "art", sub, CFG["tag"])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"gl_scores_{k}of{n}.parquet")
    c = c.assign(build=build, gl=np.nan, status="todo", src="", chunk=-1)
    mols = list(dict.fromkeys(c["molecule_id"].astype(str)))
    chunks = [mols[i:i + int(CFG["chunk_mols"])] for i in range(0, len(mols), int(CFG["chunk_mols"]))]
    deadline = T0 + float(CFG["hours"]) * 3600 - 600
    log(f"шард {k}/{n}: {len(c)} пар, {len(mols)} молекул, {len(chunks)} чанков")
    for ci, ms in enumerate(chunks):
        budget = deadline - time.time()
        if budget < 300:
            log(f"бюджет: стоп на чанке {ci}")
            break
        sel = c["molecule_id"].astype(str).isin(set(ms)).to_numpy()
        items = gls.items_from_queries(c[sel], q)
        r, meta = run_ours(items, ckpt, f"chunk{ci}", budget)
        f = gls.scores_frame(r, c[sel])
        c.loc[sel, "gl"], c.loc[sel, "status"] = f["gl"].to_numpy(), f["status"].to_numpy()
        c.loc[sel, "src"], c.loc[sel, "chunk"] = "glft", ci
        c.to_parquet(out_path + ".tmp", index=False)
        os.replace(out_path + ".tmp", out_path)
        log(f"чанк {ci + 1}/{len(chunks)}: {meta.get('status')} {meta.get('n_scored')} скоров, "
            f"{meta.get('pred_per_s')} pred/s, {meta.get('seconds')} с")
    st = c["status"].value_counts().to_dict()
    left = int((c["status"] == "todo").sum()) + int((c["status"] == "missing").sum())
    verdict = "FAIL" if not (c["status"] == "ok").any() else ("PARTIAL" if left else "OK")
    with open(os.path.join(OUT, "glft_score_result.json"), "w") as f:
        json.dump({"verdict": verdict, "status": {str(a): int(b) for a, b in st.items()}, "cfg": CFG, "ckpt": ckpt,
                   "seconds": round(time.time() - T0)}, f, indent=1)
    log(f"GLFT SCORE {verdict}: {st} → {out_path}")


def main():
    global CODE, DEVICE
    os.makedirs(WORK, exist_ok=True)
    ensure_rdkit()
    CODE = code_dir()
    DEVICE = CFG.get("device") or ("cuda" if shutil.which("nvidia-smi") else "cpu")
    ckpt = ckpt_path()
    log("чекпойнт:", ckpt, "устройство:", DEVICE)
    c, q, build = load_pairs()
    if CFG["mode"] == "parity":
        parity(c, q, ckpt)
    else:
        score(c, q, build, ckpt)


CODE, DEVICE = None, None
if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("GLFT SCORE FAIL", flush=True)
        raise
'''


def kernel_config(mode: str, tag: str, ckpt: str, shard: int = 0, n_shards: int = 1, hours: float = 2.0,
                  chunk_mols: int = 400, bs: int = 32, parity_n: int = 60, seed: int = 0, bc_tag: str = "bc1",
                  tol_runner: float = 1e-5, tol_pipe: float = 1e-4, device: str | None = None) -> dict:
    if mode not in ("parity", "valid", "v2"):
        raise ValueError(f"режим {mode}: parity | valid | v2")
    if not 0 <= shard < n_shards:
        raise ValueError(f"шард {shard} из {n_shards}")
    return {"mode": mode, "tag": tag, "ckpt": ckpt, "shard": int(shard), "n_shards": int(n_shards),
            "hours": float(hours), "chunk_mols": int(chunk_mols), "bs": int(bs), "parity_n": int(parity_n),
            "seed": int(seed), "bc_tag": bc_tag, "tol_runner": float(tol_runner), "tol_pipe": float(tol_pipe),
            "device": device, "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def kernel_source(cfg: dict) -> str:
    src = KERNEL.replace("__CONFIG__", repr(cfg))
    compile(src, "run.py", "exec")
    return src


def kernel_metadata(user: str, slug: str, cfg: dict, ckpt_kernel: str | None, res_user: str | None = None,
                    image: str | None = None) -> dict:
    """user — владелец кернела (квота GPU), res_user — владелец кода, колёс, bccore и данных G2 (по умолчанию user)."""
    if image is None:
        from prepare_kaggle_fusion import GOOD_IMAGE
        image = GOOD_IMAGE
    r = res_user or user
    ds = [f"{r}/casmi-train-code", f"{r}/{WHEEL_SLUG}", GLACIER_DS]
    ks = []
    if cfg["mode"] == "parity":
        ds.append(ICEBERG_DS)
        ks += [f"{r}/casmi-train-bccore"] + GL_SHARDS
    elif cfg["mode"] == "valid":
        ks.append(f"{r}/casmi-train-bccore")
    else:
        ks.append(f"{r}/casmi-glft-data")
    if ckpt_kernel:
        ks.append(ckpt_kernel if "/" in ckpt_kernel else f"{user}/{ckpt_kernel}")
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": ds, "competition_sources": [], "kernel_sources": ks, "model_sources": [],
            "machine_shape": "NvidiaTeslaT4", "docker_image": image}


def build(user: str, mode: str, tag: str, ckpt: str, ckpt_kernel: str | None = None, shards: int = 1,
          only: list[int] | None = None, out: Path | None = None, res_user: str | None = None, **kw) -> list[Path]:
    if ckpt != "official" and not ckpt_kernel:
        raise SystemExit("чекпойнт не official — нужен --ckpt-kernel (кернел дообучения с этим файлом)")
    root = out or config.artifacts_dir() / "kaggle"
    done = []
    for k in (only if only is not None else range(shards if mode != "parity" else 1)):
        cfg = kernel_config(mode, tag, ckpt, k, shards if mode != "parity" else 1, **kw)
        name = "parity" if mode == "parity" else f"{mode}_{tag}_{k}of{cfg['n_shards']}"
        slug = f"{SLUG}-{name}".lower().replace("_", "-")
        d = root / f"glft_score_{name}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / "run.py").write_text(kernel_source(cfg))
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(user, slug, cfg, ckpt_kernel, res_user),
                                                           indent=1))
        done.append(d)
    return done


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--res-user", default=None, help="владелец кода / колёс / bccore / данных G2 (по умолчанию --user)")
    ap.add_argument("--mode", choices=["parity", "valid", "v2"], required=True)
    ap.add_argument("--tag", default="official", help="метка чекпойнта (папка шардов)")
    ap.add_argument("--ckpt", default="official", help="official или путь-шаблон в выходе кернела дообучения")
    ap.add_argument("--ckpt-kernel", default=None, help="кернел дообучения (slug своего аккаунта или owner/slug)")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--only", type=int, nargs="+", default=None)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--chunk-mols", type=int, default=400)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--parity-n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ds = build(a.user, a.mode, a.tag, a.ckpt, a.ckpt_kernel, a.shards, a.only, res_user=a.res_user, hours=a.hours,
               chunk_mols=a.chunk_mols, bs=a.bs, parity_n=a.parity_n, seed=a.seed)
    for d in ds:
        print(f"кернел: {d}")
    return ds


if __name__ == "__main__":
    main()
