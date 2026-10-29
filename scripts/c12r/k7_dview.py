"""k7 casmi-c12r-dview: the D' view of the sim1x contexts (docs/c12r-runbook.md §3.8; deviation 9). Device = the device of
the k6 simulation recorded in the pins (k6 ran on CPU: fp32 logits, P-CPU, deviation 7 — so does k7; on GPU it would be
fp16 autocast on T4).

  1. sim1x assembly (rows / meta / ctx of the 6 shards from the pinned k6 outputs), ctx count = k6 shard reports;
  2. GV   — dview check with ahmed's D (K0 fe_D.pt) on the first 2 ctx files of each shard (2 processes): slot 2 of the
            stored contexts is reproduced, |dz| <= 2 ulp fp16 at max(|z|, 1) (the numeric check, n_over_tol = 0; amended
            29.10 after k7 v1 — the old rule, 2 ulp at |z|, is reported as n_over_2ulp; n_dz_nonzero counts elements
            that are not bit-identical); the recomputed files are kept in tmp;
  3. GV2  — the writer: dview passthrough (no model) rewrites those 12 files with their STORED slot 2; build_feats
            --fams model_views on the 12 stored and the 12 rewritten files: same ug / n / names, max |dF| <= 1e-6;
     GV2_D — model_views of the 12 files recomputed with D vs the stored ones: a gate (<= 1e-6) only when GV found every
            element bit-identical (n_dz_nonzero = 0); otherwise a report (max |dF| of rank / other features, rows whose
            rank features changed): logits recomputed on another CPU type (AVX2 / AVX-512 kernels) differ in the last
            bits, and the rank features (fz*_rank, rank_spread, rank_worst, fzABD_rank, model_views.py:20–32) jump by
            1/(n-1) on a swapped near-tie, so an exact comparison would fail without a fault (review 28.10);
  4. dview recompute with D' (k5 fe_Dp.pt) over all ctx files (2 processes, same basenames, mtime - 120 s) into
     out/ctx_Dp (written as .part and renamed: every file there is complete);
  5. build_feats --fams model_views --procs cfg['build_procs'] (2, as k8a since its v1 OOM) on them
     -> out/feats_Dp/model_views/*.npz ('N ctx files' = all of them);
  6. PASS: out/ctx_Dp removed (7.6 GB; k8b needs only feats_Dp). GV / GV2 / GV2_D failed -> stop before step 4 (FAIL).
     Step 4 or 5 failed (budget, error) -> status PARTIAL with the finished out/ctx_Dp files: `build k7 --resume-from
     casmi-c12r-dview` (K7PREV, accept PARTIAL, same upstream run_ids) copies them back and recomputes only the rest
     (dview --skip_existing); GV / GV2 run again on the new host.
dview.py runs as a subprocess (cwd R): FE_SIM before its imports, simulate_v1ctx imported first, Resources via __new__ with
EngineCfg(), ModelBank.logits_el_each defaults (bs 64), threads as the simulation (OMP 2 per process). The CPU model and
its AVX flags are in manifest.json (versions: cpu_model, cpu_flags).
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import sys
import time

import c12r_driver as D
import featlib as F

CTX_GLOB = "ctx_s*_c[0-9][0-9][0-9].pkl"
STAGGER_S = 5.0                                              # pause between dview process starts
RX_RANK = re.compile(r"(^|_)(rank|top\d+)(_|$)")            # order features of model_views (ranks, sp_top3_frac)


def merge_stats(paths: list) -> dict:
    st = [D.read_json(p) for p in paths if os.path.isfile(p)]
    if len(st) != len(paths):
        return dict(ok=False, missing=len(paths) - len(st))
    tot = lambda k: sum(s.get(k, 0) for s in st)               # noqa: E731
    big = lambda k: max(s.get(k, 0.0) for s in st)             # noqa: E731
    out = dict(parts=len(st), files=tot("files"), queries=tot("queries"), max_abs_dz=big("max_abs_dz"),
               max_abs_z=big("max_abs_z"), n_over_2ulp=tot("n_over_2ulp"), n_over_tol=tot("n_over_tol"),
               n_dz_nonzero=tot("n_dz_nonzero"), n_elements=tot("n_elements"), n_nonfinite=tot("n_nonfinite"),
               max_ratio_tol=big("max_ratio_tol"), per_file=sorted((r for s in st for r in s.get("per_file") or []),
                                                                   key=lambda r: r["file"]),
               max_abs_z_over_2ulp=big("max_abs_z_over_2ulp"), tol_rule=st[0].get("tol_rule"),
               worst=sorted((w for s in st for w in s.get("worst") or []), key=lambda w: -w[1])[:8],
               max_abs_del=big("max_abs_del"), n_items_s=tot("n_items_s"), n_items_m=tot("n_items_m"),
               skipped=tot("skipped"), secs=big("secs"), recipe=st[0].get("recipe"), device=st[0].get("device"),
               threads=st[0].get("threads"), mode=st[0].get("mode"),
               file_names=sorted(f for s in st for f in s.get("file_names", [])))
    out["ok"] = all(s.get("ok") for s in st)
    return out


def dview_parallel(run: D.Run, cfg: dict, name: str, mode: str, model: str | None, out_ctx: str, extra: list,
                   timeout: float | None, nprocs: int | None = None) -> dict:
    here = os.path.dirname(os.path.abspath(D.__file__))
    P = F.sim_paths()
    n = nprocs or cfg["dview_procs"]
    gpu = cfg["device"] != "cpu"
    procs, outs = [], []
    for i in range(n):
        o = os.path.join(D.OUT, f"{name}_p{i}.json")
        env = dict(F.THREADS, MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        env["CUDA_VISIBLE_DEVICES"] = str(i % 2) if gpu else ""
        procs.append(D.Proc(run, f"{name}_p{i}", [sys.executable, os.path.join(here, "dview.py"), "--mode", mode,
                                                   "--rows", P["rows"], "--ctx", P["ctx"]]
                            + (["--model", model] if model else [])
                            + ["--out_ctx", out_ctx, "--out", o, "--device",
                               "cuda" if gpu else "cpu", "--part", str(i), "--nparts", str(n),
                               "--expect_meta", str(cfg["g2_expect"]["queries"])] + extra,
                            env=env, timeout=timeout))
        outs.append(o)
        time.sleep(STAGGER_S)
    for p in procs:
        p.wait()
    rep = merge_stats(outs)
    rep.update(rc=[p.rc for p in procs], timed_out=[p.timed_out for p in procs])
    rep["ok"] = bool(rep.get("ok") and all(p.rc == 0 for p in procs))
    return rep


def compare_feats(a: str, b: str, fam: str = "model_views") -> dict:
    """Per npz (same basenames): ug / n / names / shape equal (else 'bad'), max |F_a - F_b| overall, of the rank features
    and of the others, the features that differ and the rows whose rank features changed. npz without pickle."""
    import numpy as np
    fa, fb = F.fam_files(a, fam), F.fam_files(b, fam)
    rep = dict(n_a=len(fa), n_b=len(fb), same_files=[os.path.basename(x) for x in fa] == [os.path.basename(x) for x in fb],
               max_abs=0.0, max_abs_rank=0.0, max_abs_other=0.0, rows=0, rows_rank_changed=0, features_changed=[],
               bad=[])
    changed = set()
    if rep["same_files"]:
        for x, y in zip(fa, fb):
            with np.load(x, allow_pickle=False) as za, np.load(y, allow_pickle=False) as zb:
                names = [str(s) for s in za["names"]]
                if not (np.array_equal(za["ug"], zb["ug"]) and np.array_equal(za["n"], zb["n"])
                        and names == [str(s) for s in zb["names"]] and za["F"].shape == zb["F"].shape):
                    rep["bad"].append(os.path.basename(x)); continue
                rep["rows"] += int(za["F"].shape[0])
                if not za["F"].size:
                    continue
                d = np.abs(za["F"].astype(np.float64) - zb["F"].astype(np.float64))
                rank = np.array([bool(RX_RANK.search(nm)) for nm in names])
                rep["max_abs"] = max(rep["max_abs"], float(d.max()))
                if rank.any():
                    rep["max_abs_rank"] = max(rep["max_abs_rank"], float(d[:, rank].max()))
                    rep["rows_rank_changed"] += int((d[:, rank] > 0).any(1).sum())
                if (~rank).any():
                    rep["max_abs_other"] = max(rep["max_abs_other"], float(d[:, ~rank].max()))
                changed |= {nm for nm, c in zip(names, (d > 0).any(0)) if c}
    rep["features_changed"] = sorted(changed)
    return rep


def resume_ctx(run: D.Run, roots: dict, dp_ctx: str) -> dict:
    """k7-r: the finished D' ctx files of the PARTIAL k7 it mounts (pinned, same upstream run_ids) -> out/ctx_Dp
    (copies: the output must not hold links into /kaggle/input), mtime - 120 s."""
    up = F.resume_upstream(run, roots["K7PREV"])
    pin = run.cfg["inputs"]["K7PREV"]["pin"] or {}
    rels = sorted(r for r in pin.get("files", {}) if re.match(r"^out/ctx_Dp/ctx_s\d+_c\d{3}\.pkl$", r))
    for rel in rels:
        dst = os.path.join(dp_ctx, os.path.basename(rel))
        D.copy_hashed(os.path.join(roots["K7PREV"], rel), dst)
        t = time.time() - 120
        os.utime(dst, (t, t))
    run.note(f"resume from {run.cfg['inputs']['K7PREV']['ref']}: {len(rels)} D' ctx files copied")
    return dict(source=run.cfg["inputs"]["K7PREV"]["ref"], upstream=up, copied=len(rels))


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    T = cfg["timeouts"]
    NP = cfg.get("build_procs", 3)                    # build_feats --procs (2: k8a v1 OOM at 3)
    run.manifest["devices"] = dict(device=cfg["device"], dview_procs=cfg["dview_procs"],
                                   k6_devices=cfg.get("k6_devices"),
                                   cpu_model=run.manifest.get("versions", {}).get("cpu_model"))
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
    dp_ctx = os.path.join(D.OUT, "ctx_Dp")                   # in out/: kept on PARTIAL for a resumed k7
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    sampler = D.Sampler()
    rep = dict(assembly=asm, g2=g2, device=cfg["device"], cpu_model=run.manifest["devices"]["cpu_model"])
    if "K7PREV" in roots:                                    # fail fast on other upstream outputs (RESUME FAIL)
        F.resume_upstream(run, roots["K7PREV"])
    # GV: slot 2 with D on the first files of each shard
    gv_ctx = os.path.join(TMP, "gv_ctx_D")
    gv = dview_parallel(run, cfg, "gv", "check", d_ref, gv_ctx, ["--files_per_shard", str(cfg["gv_files_per_shard"])],
                        T["gv"])
    rep["gv"] = gv
    rep["gv"]["sampler"] = sampler.snapshot()
    n_gv = 6 * cfg["gv_files_per_shard"]
    run.gate("GV", gv["ok"] and gv.get("files") == n_gv and gv.get("n_over_tol") == 0 and gv.get("queries", 0) > 0,
             files=gv.get("files"), queries=gv.get("queries"), max_abs_dz=gv.get("max_abs_dz"),
             tol_rule=gv.get("tol_rule"), n_over_tol=gv.get("n_over_tol"), max_ratio_tol=gv.get("max_ratio_tol"),
             n_over_2ulp=gv.get("n_over_2ulp"), max_abs_z_over_2ulp=gv.get("max_abs_z_over_2ulp"),
             worst=gv.get("worst"), n_elements=gv.get("n_elements"), n_dz_nonzero=gv.get("n_dz_nonzero"),
             n_nonfinite=gv.get("n_nonfinite"), max_abs_del=gv.get("max_abs_del"), rc=gv.get("rc"),
             files_not_identical=[r["file"] for r in gv.get("per_file") or [] if r.get("n_dz_nonzero")])
    # GV2: the writer (stored slot 2 rewritten) and build_feats are faithful; GV2_D: D-recomputed vs stored
    pass_ctx = os.path.join(TMP, "gv_ctx_pass")
    gp = dview_parallel(run, cfg, "gv_pass", "passthrough", None, pass_ctx,
                        ["--files_per_shard", str(cfg["gv_files_per_shard"])], T["gv2"], nprocs=1)
    orig = os.path.join(TMP, "gv_ctx_orig")
    os.makedirs(orig)
    for bn in gv.get("file_names") or []:
        F.link(run, os.path.join(P["ctx"], bn), os.path.join(orig, bn), "GV2 stored ctx")
    ls = lambda d: [os.path.join(d, f) for f in (os.listdir(d) if os.path.isdir(d) else [])]   # noqa: E731
    F.wait_old(ls(orig) + ls(gv_ctx) + ls(pass_ctx))
    fa, fp, fb = (os.path.join(TMP, n) for n in ("gv_feats_orig", "gv_feats_pass", "gv_feats_D"))
    ba = F.build_feats(run, "gv2_feats_orig", ["model_views"], fa, n_gv, T["gv2"], ctx=orig, procs=NP)
    bp = F.build_feats(run, "gv2_feats_pass", ["model_views"], fp, n_gv, T["gv2"], ctx=pass_ctx, procs=NP) \
        if gp["ok"] and gp.get("files") == n_gv else dict(ok=False, why="passthrough failed")
    bb = F.build_feats(run, "gv2_feats_D", ["model_views"], fb, n_gv, T["gv2"], ctx=gv_ctx, procs=NP) \
        if os.path.isdir(gv_ctx) else dict(ok=False, why="no recomputed ctx")
    cmp_p = compare_feats(fa, fp) if ba["ok"] and bp["ok"] else dict(same_files=False)
    cmp_d = compare_feats(fa, fb) if ba["ok"] and bb["ok"] else dict(same_files=False)
    rep["gv2"] = dict(passthrough=gp, build_orig=ba, build_pass=bp, build_D=bb, compare_pass=cmp_p, compare_D=cmp_d)
    tol = cfg["gv2_tol"]
    run.gate("GV2", bool(ba["ok"] and bp["ok"] and cmp_p.get("same_files") and not cmp_p.get("bad")
                         and cmp_p.get("max_abs", 1.0) <= tol),
             max_abs=cmp_p.get("max_abs"), bad=(cmp_p.get("bad") or [])[:5], n=cmp_p.get("n_a"), tol=tol,
             queries=gp.get("queries"))
    exact = gv.get("n_dz_nonzero") == 0 and gv.get("max_abs_dz") == 0.0
    struct_ok = bool(bb["ok"] and cmp_d.get("same_files") and not cmp_d.get("bad"))
    run.gate("GV2_D", struct_ok and (cmp_d.get("max_abs", 1.0) <= tol if exact else True),
             mode="strict (GV bit-identical)" if exact else
             ("report (GV within tolerance, not bit-identical)" if run.gates["GV"]["ok"] else "report (GV failed)"),
             max_abs=cmp_d.get("max_abs"), max_abs_rank=cmp_d.get("max_abs_rank"),
             max_abs_other=cmp_d.get("max_abs_other"), rows=cmp_d.get("rows"),
             rows_rank_changed=cmp_d.get("rows_rank_changed"), features_changed=(cmp_d.get("features_changed") or [])[:12],
             bad=(cmp_d.get("bad") or [])[:5], n=cmp_d.get("n_a"), tol=tol)
    F.write("gv.json", dict(GV=rep["gv"], GV2=rep["gv2"], tol_gv=gv.get("tol_rule"), tol_gv2=tol,
                            gv2_d_mode=run.gates["GV2_D"]["mode"]))
    if not all(run.gates[g]["ok"] for g in ("GV", "GV2", "GV2_D")):
        run.note("GV / GV2 failed: the D' view is not computed (docs/c12r-runbook.md §3.8: stop)")
        F.write("dview_report.json", rep)
        shutil.rmtree(TMP, ignore_errors=True)
        sampler.close()
        return "FAIL"
    shutil.rmtree(TMP, ignore_errors=True)
    # D' over all contexts (out/ctx_Dp; a resumed kernel starts from the finished files of the previous one)
    os.makedirs(dp_ctx, exist_ok=True)
    if "K7PREV" in roots:
        rep["resume"] = resume_ctx(run, roots, dp_ctx)
    sampler.reset()
    rc = dview_parallel(run, cfg, "dview_Dp", "recompute", d_new, dp_ctx, ["--skip_existing"], None)
    rc["sampler"] = sampler.snapshot()
    rep["recompute"] = rc
    for p in glob.glob(os.path.join(dp_ctx, "*.part")):      # a file cut by the budget: recomputed by the resume
        os.remove(p)
    files = sorted(glob.glob(os.path.join(dp_ctx, CTX_GLOB)))
    run.gate("dview_Dp", rc["ok"] and rc.get("files", 0) + rc.get("skipped", 0) == n_all and len(files) == n_all,
             files=len(files), computed=rc.get("files"), skipped=rc.get("skipped"), expect=n_all,
             queries=rc.get("queries"), rc=rc.get("rc"), secs=rc.get("secs"),
             vs_D=dict(n_elements=rc.get("n_elements"), n_over_tol=rc.get("n_over_tol"),   # report: D' vs the stored D
                       n_dz_nonzero=rc.get("n_dz_nonzero"), max_abs_dz=rc.get("max_abs_dz"),
                       n_nonfinite=rc.get("n_nonfinite")))
    if not run.gates["dview_Dp"]["ok"]:
        run.note(f"dview_Dp incomplete: {len(files)} of {n_all} D' ctx files kept in out/ctx_Dp (status PARTIAL; "
                 f"resume: build k7 --resume-from {cfg['slug']})")
        F.write("dview_report.json", rep)
        sampler.close()
        return "PARTIAL" if files else "FAIL"
    F.wait_old(files)
    sampler.reset()
    bf = F.build_feats(run, "feats_Dp", ["model_views"], os.path.join(D.OUT, "feats_Dp"), n_all, T["feats"], ctx=dp_ctx,
                       procs=NP)
    bf["sampler"] = sampler.snapshot()
    rep["feats_Dp"] = bf
    names = F.npz_names(F.fam_files(os.path.join(D.OUT, "feats_Dp"), "model_views")[0]) if bf["ok"] else None
    rep["model_views_names"] = names
    run.gate("feats_Dp", bf["ok"], n_ctx=bf.get("n_ctx"), npz=bf.get("npz"), expect=n_all, n_features=len(names or []))
    sampler.close()
    if not run.gates["feats_Dp"]["ok"]:
        run.note(f"feats_Dp failed: the {n_all} D' ctx files are kept in out/ctx_Dp (status PARTIAL; resume: build k7 "
                 f"--resume-from {cfg['slug']} skips the D' recompute)")
        F.write("dview_report.json", rep)
        return "PARTIAL"
    shutil.rmtree(dp_ctx)                                    # PASS: k8b needs only feats_Dp
    F.write("dview_report.json", rep)
    ok = all(run.gates[g]["ok"] for g in ("assembly", "G2_sum", "GV", "GV2", "GV2_D", "dview_Dp", "feats_Dp"))
    return "PASS" if ok else "FAIL"
