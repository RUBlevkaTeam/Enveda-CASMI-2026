"""k7 casmi-c12r-dview: the D' view of the sim1x contexts (docs/c12r-runbook.md §3.8; deviation 9). Device = the device of
the k6 simulation recorded in the pins (k6 ran on CPU: fp32 logits, P-CPU, deviation 7 — so does k7; on GPU it would be
fp16 autocast on T4).

  1. sim1x assembly (rows / meta / ctx of the 6 shards from the pinned k6 outputs), ctx count = k6 shard reports;
  2. GV  — dview check with ahmed's D (K0 fe_D.pt) on the first 2 ctx files of each shard (2 processes): slot 2 of the
           stored contexts is reproduced, max |dz| <= 2 ulp fp16 (expected 0); the recomputed files are kept in tmp;
  3. GV2 — build_feats --fams model_views on those 12 stored files and on the 12 recomputed ones: features equal
           (max |dF| <= 1e-6);
  4. dview recompute with D' (k5 fe_Dp.pt) over all ctx files (2 processes, same basenames, mtime - 120 s) into tmp;
  5. build_feats --fams model_views --procs 3 on them -> out/feats_Dp/model_views/*.npz ('N ctx files' = all of them);
  6. tmp removed. GV or GV2 failed -> stop before step 4 (status FAIL).
dview.py runs as a subprocess (cwd R): FE_SIM before its imports, simulate_v1ctx imported first, Resources via __new__ with
EngineCfg(), ModelBank.logits_el_each defaults (bs 64), threads as the simulation (OMP 2 per process).
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import time

import c12r_driver as D
import featlib as F



def merge_stats(paths: list) -> dict:
    st = [D.read_json(p) for p in paths if os.path.isfile(p)]
    if len(st) != len(paths):
        return dict(ok=False, missing=len(paths) - len(st))
    out = dict(parts=len(st), files=sum(s["files"] for s in st), queries=sum(s["queries"] for s in st),
               max_abs_dz=max(s["max_abs_dz"] for s in st), max_abs_z=max(s["max_abs_z"] for s in st),
               n_over_2ulp=sum(s["n_over_2ulp"] for s in st), max_abs_del=max(s["max_abs_del"] for s in st),
               n_items_s=sum(s["n_items_s"] for s in st), n_items_m=sum(s["n_items_m"] for s in st),
               secs=max(s["secs"] for s in st), recipe=st[0].get("recipe"), device=st[0].get("device"),
               threads=st[0].get("threads"), file_names=sorted(f for s in st for f in s.get("file_names", [])))
    out["ok"] = all(s.get("ok") for s in st)
    return out


def dview_parallel(run: D.Run, cfg: dict, name: str, mode: str, model: str, out_ctx: str, extra: list,
                   timeout: float) -> dict:
    here = os.path.dirname(os.path.abspath(D.__file__))
    P = F.sim_paths()
    n = cfg["dview_procs"]
    gpu = cfg["device"] != "cpu"
    procs, outs = [], []
    for i in range(n):
        o = os.path.join(D.OUT, f"{name}_p{i}.json")
        env = dict(F.THREADS, MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        env["CUDA_VISIBLE_DEVICES"] = str(i % 2) if gpu else ""
        procs.append(D.Proc(run, f"{name}_p{i}", [sys.executable, os.path.join(here, "dview.py"), "--mode", mode,
                                                   "--rows", P["rows"], "--ctx", P["ctx"], "--model", model,
                                                   "--out_ctx", out_ctx, "--out", o, "--device",
                                                   "cuda" if gpu else "cpu", "--part", str(i), "--nparts", str(n),
                                                   "--expect_meta", str(cfg["g2_expect"]["queries"])] + extra,
                            env=env, timeout=timeout))
        outs.append(o)
        time.sleep(5)
    for p in procs:
        p.wait()
    rep = merge_stats(outs)
    rep.update(rc=[p.rc for p in procs], timed_out=[p.timed_out for p in procs])
    rep["ok"] = bool(rep.get("ok") and all(p.rc == 0 for p in procs))
    return rep


def compare_feats(a: str, b: str, fam: str = "model_views") -> dict:
    """GV2: per npz (same basenames) ug / n / names equal and max |F_a - F_b|. npz without pickle."""
    import numpy as np
    fa, fb = F.fam_files(a, fam), F.fam_files(b, fam)
    rep = dict(n_a=len(fa), n_b=len(fb), same_files=[os.path.basename(x) for x in fa] == [os.path.basename(x) for x in fb],
               max_abs=0.0, bad=[])
    if rep["same_files"]:
        for x, y in zip(fa, fb):
            with np.load(x, allow_pickle=False) as za, np.load(y, allow_pickle=False) as zb:
                if not (np.array_equal(za["ug"], zb["ug"]) and np.array_equal(za["n"], zb["n"])
                        and [str(s) for s in za["names"]] == [str(s) for s in zb["names"]]
                        and za["F"].shape == zb["F"].shape):
                    rep["bad"].append(os.path.basename(x)); continue
                if za["F"].size:
                    rep["max_abs"] = max(rep["max_abs"], float(np.abs(za["F"].astype(np.float64)
                                                                      - zb["F"].astype(np.float64)).max()))
    return rep


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    T = cfg["timeouts"]
    run.manifest["devices"] = dict(device=cfg["device"], dview_procs=cfg["dview_procs"],
                                   k6_devices=cfg.get("k6_devices"))
    asm = F.assemble(run, roots, cfg["k6"], with_ctx=True)
    run.gate("assembly", asm["ctx_ok"] and asm["parts_ok"], n_ctx=asm["n_ctx"], n_ctx_report=asm["n_ctx_report"],
             n_ctx_pinned=asm["n_ctx_pinned"])
    g2 = F.g2_sum(cfg["g2_expect"])
    run.gate("G2_sum", g2["ok"], **{k: v["got"] for k, v in g2["checks"].items()})
    if os.environ.get("C12R_DRY_RUN") == "1":                # local smoke tests: stop before ahmed's code
        F.write("dview_report.json", dict(assembly=asm, g2=g2, dry_run=True))
        run.gate("dry_run", False, note="C12R_DRY_RUN=1: stopped before ahmed's code")
        return "FAIL"
    if not (run.gates["assembly"]["ok"] and run.gates["G2_sum"]["ok"]):
        F.write("dview_report.json", dict(assembly=asm, g2=g2))
        return "FAIL"
    P = F.sim_paths()
    TMP = F.tmp("k7")                                        # kernel: /tmp/c12r/k7
    n_all = asm["n_ctx"]
    d_ref = os.path.join(roots["K0"], "out", "snap", "v4b", "fe_D.pt")
    d_new = os.path.join(roots["K5"], "out", "fe_Dp.pt")
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    sampler = D.Sampler()
    rep = dict(assembly=asm, g2=g2, device=cfg["device"])
    # GV: slot 2 with D on the first files of each shard
    gv_ctx = os.path.join(TMP, "gv_ctx_D")
    gv = dview_parallel(run, cfg, "gv", "check", d_ref, gv_ctx, ["--files_per_shard", str(cfg["gv_files_per_shard"])],
                        T["gv"])
    rep["gv"] = gv
    rep["gv"]["sampler"] = sampler.snapshot()
    n_gv = 6 * cfg["gv_files_per_shard"]
    run.gate("GV", gv["ok"] and gv.get("files") == n_gv and gv.get("n_over_2ulp") == 0 and gv.get("queries", 0) > 0,
             files=gv.get("files"), queries=gv.get("queries"), max_abs_dz=gv.get("max_abs_dz"),
             n_over_2ulp=gv.get("n_over_2ulp"), max_abs_del=gv.get("max_abs_del"), rc=gv.get("rc"))
    # GV2: model_views of the stored files = model_views of the recomputed ones
    orig = os.path.join(TMP, "gv_ctx_orig")
    os.makedirs(orig)
    for bn in gv.get("file_names") or []:
        F.link(run, os.path.join(P["ctx"], bn), os.path.join(orig, bn), "GV2 stored ctx")
    F.wait_old([os.path.join(orig, f) for f in os.listdir(orig)]
               + [os.path.join(gv_ctx, f) for f in (os.listdir(gv_ctx) if os.path.isdir(gv_ctx) else [])])
    fa, fb = os.path.join(TMP, "gv_feats_orig"), os.path.join(TMP, "gv_feats_D")
    ba = F.build_feats(run, "gv2_feats_orig", ["model_views"], fa, n_gv, T["gv2"], ctx=orig)
    bb = F.build_feats(run, "gv2_feats_D", ["model_views"], fb, n_gv, T["gv2"], ctx=gv_ctx) if os.path.isdir(gv_ctx) \
        else dict(ok=False, why="no recomputed ctx")
    cmp_ = compare_feats(fa, fb) if ba["ok"] and bb["ok"] else dict(same_files=False)
    rep["gv2"] = dict(build_orig=ba, build_D=bb, compare=cmp_)
    run.gate("GV2", bool(ba["ok"] and bb["ok"] and cmp_.get("same_files") and not cmp_.get("bad")
                         and cmp_.get("max_abs", 1.0) <= cfg["gv2_tol"]),
             max_abs=cmp_.get("max_abs"), bad=(cmp_.get("bad") or [])[:5], n=cmp_.get("n_a"), tol=cfg["gv2_tol"])
    F.write("gv.json", dict(GV=rep["gv"], GV2=rep["gv2"], tol_gv="2 ulp fp16", tol_gv2=cfg["gv2_tol"]))
    if not (run.gates["GV"]["ok"] and run.gates["GV2"]["ok"]):
        run.note("GV / GV2 failed: the D' view is not computed (docs/c12r-runbook.md §3.8: stop)")
        F.write("dview_report.json", rep)
        shutil.rmtree(TMP, ignore_errors=True)
        sampler.close()
        return "FAIL"
    # D' over all contexts
    sampler.reset()
    dp_ctx = os.path.join(TMP, "ctx_Dp")
    rc = dview_parallel(run, cfg, "dview_Dp", "recompute", d_new, dp_ctx, [], None)
    rc["sampler"] = sampler.snapshot()
    rep["recompute"] = rc
    files = sorted(glob.glob(os.path.join(dp_ctx, "ctx_s*_c[0-9][0-9][0-9].pkl")))
    run.gate("dview_Dp", rc["ok"] and rc.get("files") == n_all and len(files) == n_all, files=len(files),
             expect=n_all, queries=rc.get("queries"), rc=rc.get("rc"), secs=rc.get("secs"))
    if not run.gates["dview_Dp"]["ok"]:
        F.write("dview_report.json", rep)
        shutil.rmtree(TMP, ignore_errors=True)
        sampler.close()
        return "FAIL"
    F.wait_old(files)
    sampler.reset()
    bf = F.build_feats(run, "feats_Dp", ["model_views"], os.path.join(D.OUT, "feats_Dp"), n_all, T["feats"], ctx=dp_ctx)
    bf["sampler"] = sampler.snapshot()
    rep["feats_Dp"] = bf
    names = F.npz_names(F.fam_files(os.path.join(D.OUT, "feats_Dp"), "model_views")[0]) if bf["ok"] else None
    rep["model_views_names"] = names
    run.gate("feats_Dp", bf["ok"], n_ctx=bf.get("n_ctx"), npz=bf.get("npz"), expect=n_all, n_features=len(names or []))
    shutil.rmtree(TMP, ignore_errors=True)
    sampler.close()
    F.write("dview_report.json", rep)
    ok = all(run.gates[g]["ok"] for g in ("assembly", "G2_sum", "GV", "GV2", "dview_Dp", "feats_Dp"))
    return "PASS" if ok else "FAIL"
