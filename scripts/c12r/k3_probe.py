"""k3 casmi-c12r-probe (GPU, one 2×T4 session) and k4c casmi-c12r-probe-sim-cpu (CPU): probes of fe_D' training and of
the sim1x simulation (docs/c12r-runbook.md §3.5).

GPU (k3), lane F = GPU 0 (trainer), lane S = GPU 1 (simulation; S2 / S3 alternate GPUs 0 / 1):
  Ф1  P0 exact repeat of ahmed's probe_p60_bs128_ckpt; P1 recipe (300 steps, VAL at 300); P2 no grad_ckpt (not fatal);
  Ф2  S1 1 process 35 sids; S2 2 processes × 25; S3 3 processes × 20 (seeded random sids, not the shard head);
  Ф3  P1c (200 steps) on GPU 0 together with S1c (20 new sids) on GPU 1 (interference);
  Ф4  lane F: G1 harness control (A, B, D, A+B, A+B+D); lane S: B1 build_feats on S1, derivation self_test, GV probe
      (dview check of slot 2 with D on the S1 contexts).
CPU (k4c): S1 and S2 with 15 sids each, P-CPU (logits in fp32 on CPU, deviation 7).
Gates GP1 (lane F) and GP2 (lane S); decisions for k5 / k6 go to probe_summary.json.
"""
from __future__ import annotations

import glob
import math
import os
import re
import sys
import time

import c12r_driver as D
import simlane
import trainlog

TR = "work/analysis/dreams_ft/review_fixes/train_dreams_fp.py"
SELF_TEST = ("import sys; sys.path.insert(0, 'work/analysis/fe_v4'); import ctxlib; from fams import derivation; "
             "print('C12R SELF_TEST', derivation.self_test(), flush=True)")


def _lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def sim_phase(run, cfg, name, plan, gpus, probe_dir, cpu=False, timeout=None):
    """Run len(gpus) simulation processes on the sids of plan[name + suffix]; -> phase report."""
    specs = []
    for i, g in enumerate(gpus):
        key = name if len(gpus) == 1 else f"{name}{'abc'[i]}"
        specs.append(dict(name=f"{name.lower()}_p{i}", odir=os.path.join(probe_dir, f"{name.lower()}_p{i}"), gpu=g,
                          sids=plan[key], part_every=cfg["part_every"], cpu=cpu, timeout=timeout))
    t0 = time.time()
    procs = simlane.launch(run, specs)
    for p in procs:
        p.wait()
    wall = time.time() - t0
    rows = []
    for s, p in zip(specs, procs):
        pr = simlane.parse(p.lines)
        out = simlane.outputs(s["odir"], 0)
        ini = simlane.check_init(pr, cfg["sim_expect"], structures=len(s["sids"]))
        q = (pr["done"] or {}).get("queries")
        rows.append(dict(name=s["name"], gpu=s["gpu"], n_sids=len(s["sids"]), rc=p.rc, timed_out=p.timed_out,
                         init=ini, done=pr["done"], queries=q, secs=(pr["done"] or {}).get("secs"),
                         s_per_q=round(pr["done"]["secs"] / q, 3) if q else None, outputs=out))
    nq = sum(r["queries"] or 0 for r in rows)
    return dict(procs=rows, wall_s=round(wall, 1), queries=nq, q_per_h=round(nq / wall * 3600, 1) if wall else None,
                ok=all(r["rc"] == 0 and r["done"] and r["init"]["ok"] and r["outputs"]["parts"] == r["outputs"]["ctx"]
                       for r in rows))


def main(cfg: dict, run: D.Run) -> str:
    cpu = cfg["mode"] == "cpu"
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    py = sys.executable
    T = cfg["timeouts"]
    PR = cfg["probe_dir"]
    os.makedirs(PR, exist_ok=True)
    sampler = D.Sampler()
    shards = simlane.shard_sids(os.path.join(D.R, "work", "split.parquet"), cfg["folds"], 6)
    sizes = [int(len(s)) for s in shards]
    run.gate("shard_sizes", sizes == cfg["shard_sizes"], got=sizes, expect=cfg["shard_sizes"])
    plan = simlane.sample_plan(shards, [tuple(x) for x in cfg["sim_plan"]], cfg["sim_seed"])
    D.write_json(os.path.join(D.OUT, "sim_plan.json"), dict(seed=cfg["sim_seed"], plan=cfg["sim_plan"], sids=plan))
    sim = {}
    if cpu:
        sampler.reset(); sim["S1"] = sim_phase(run, cfg, "S1", plan, [None], PR, cpu=True, timeout=T["sim"])
        sim["S1"]["sampler"] = sampler.snapshot()
        sampler.reset(); sim["S2"] = sim_phase(run, cfg, "S2", plan, [None, None], PR, cpu=True, timeout=T["sim"])
        sim["S2"]["sampler"] = sampler.snapshot()
        for k, v in sim.items():
            v["r_N"] = v["q_per_h"]
        D.write_json(os.path.join(D.OUT, "probe_sim_cpu.json"), sim)
        ok = all(v["ok"] for v in sim.values())
        run.gate("GP2_cpu", ok, **{k: dict(ok=v["ok"], q_per_h=v["q_per_h"]) for k, v in sim.items()})
        sampler.close()
        return "PASS" if ok and run.gates["shard_sizes"]["ok"] else "FAIL"
    # ---- GPU (k3): pin of the DreaMS checkpoint, embedded (§1.2 p.4)
    ck = os.path.join(D.R, "data", "external", "dreams", "ssl_model.ckpt")
    if not run.gate("ssl_ckpt_pin", D.sha256_file(ck) == cfg["ssl_sha256"], pin=cfg["ssl_sha256"]):
        raise D.C12RFail("PIN FAIL ssl_model.ckpt")
    logs = os.path.join(D.R, "work", "analysis", "dreams_ft", "logs")
    refl = lambda rel: trainlog.parse(_lines(os.path.join(roots["K0"], "out", "snap", "tc", rel)))

    def trainer(name, args, gpu=0, check=True):
        sampler.reset()
        p = D.run_step(run, name, [py, TR] + args, env={"CUDA_VISIBLE_DEVICES": str(gpu)}, timeout=T[name],
                       check=check)
        return p, sampler.snapshot()

    def summary(nm):
        f = os.path.join(logs, f"{nm}_summary.json")
        return D.read_json(f) if os.path.isfile(f) else None

    # Ф1: lane F alone
    F = {}
    for key in ("P0", "P1", "P2"):                           # failures are gated below; the sim lane still runs
        p, smp = trainer(key.lower(), cfg["trainer_args"][key], check=False)
        nm = cfg["trainer_args"][key][cfg["trainer_args"][key].index("--name") + 1]
        F[key] = dict(rc=p.rc, timed_out=p.timed_out, parsed=trainlog.parse(p.lines), summary=summary(nm), sampler=smp,
                      oom=any("out of memory" in ln.lower() for ln in p.err_tail))
    # Ф2: lane S alone
    sampler.reset(); sim["S1"] = sim_phase(run, cfg, "S1", plan, [1], PR, timeout=T["sim"]); sim["S1"]["sampler"] = sampler.snapshot()
    sampler.reset(); sim["S2"] = sim_phase(run, cfg, "S2", plan, [0, 1], PR, timeout=T["sim"]); sim["S2"]["sampler"] = sampler.snapshot()
    sampler.reset(); sim["S3"] = sim_phase(run, cfg, "S3", plan, [1, 0, 1], PR, timeout=T["sim"]); sim["S3"]["sampler"] = sampler.snapshot()
    # Ф3: interference (P1c on GPU 0 with S1c on GPU 1)
    sampler.reset()
    pc = D.Proc(run, "p1c", [py, TR] + cfg["trainer_args"]["P1c"], env={"CUDA_VISIBLE_DEVICES": "0"}, timeout=T["p1c"])
    s1c = sim_phase(run, cfg, "S1c", plan, [1], PR, timeout=T["sim"])
    pc.wait()
    F["P1c"] = dict(rc=pc.rc, parsed=trainlog.parse(pc.lines), summary=summary("probe_p60_c"))
    sim["S1c"] = s1c; s1c["sampler"] = sampler.snapshot()
    # Ф4: lane F = G1 control; lane S = B1 build_feats + self_test + GV probe
    here = os.path.dirname(os.path.abspath(D.__file__))
    g1 = D.Proc(run, "g1_control", [py, os.path.join(here, "g1_eval.py"), "--out", os.path.join(D.OUT, "g1_control.json")]
                + sum((["--model", m] for m in cfg["g1_models"]), []) + ["--sets", ",".join(cfg["g1_sets"])],
                env={"CUDA_VISIBLE_DEVICES": "0"}, timeout=T["g1"])
    s1dir = os.path.join(PR, "s1_p0")
    ctxs = sorted(glob.glob(os.path.join(s1dir, "ctx", "ctx_s0_c[0-9][0-9][0-9].pkl")))
    t = time.time() - 120
    for f in ctxs:
        os.utime(f, (t, t))                                   # build_feats.py:69 skips ctx files younger than 60 s
    fe = dict(simlane.THREADS, FE_SIM=os.path.join(s1dir, "rows"), FE_CTX=os.path.join(s1dir, "ctx"),
              FE_FEATS=os.path.join(s1dir, "feats"))
    b1 = D.run_step(run, "b1_build_feats", [py, "work/analysis/fe_v4/build_feats.py", "--fams", cfg["fams"], "--procs", "3"],
                    env=fe, timeout=T["b1"], check=False)
    st = D.run_step(run, "b1_self_test", [py, "-c", SELF_TEST], timeout=T["self_test"], check=False)
    gv = D.run_step(run, "gv_probe", [py, os.path.join(here, "dview.py"), "--mode", "check", "--rows",
                                      os.path.join(s1dir, "rows"), "--ctx", os.path.join(s1dir, "ctx"), "--model",
                                      cfg["d_path"], "--out", os.path.join(D.OUT, "gv_probe.json")],
                    env=dict(simlane.THREADS, CUDA_VISIBLE_DEVICES="1"), timeout=T["gv"], check=False)
    g1.wait()
    sampler.close()
    # ---- gates GP1
    ref_p0, ref_pilot = refl(cfg["ref_logs"]["P0"]), refl(cfg["ref_logs"]["pilot"])
    a = trainlog.p0_parity(F["P0"]["parsed"], ref_p0, (F["P0"]["summary"] or {}).get("neg_stats"))
    run.gate("GP1_rc", F["P0"]["rc"] == 0 and F["P1"]["rc"] == 0, P0=F["P0"]["rc"], P1=F["P1"]["rc"],
             P2=F["P2"]["rc"], P1c=F["P1c"]["rc"], P2_oom=F["P2"]["oom"])
    run.gate("GP1_a_P0", a["ok"], **{k: v for k, v in a.items() if k != "ok"})
    a1 = trainlog.p1_parity(F["P1"]["parsed"], ref_pilot)
    run.gate("GP1_a1_P1", a1["ok"], **{k: v for k, v in a1.items() if k != "ok"})
    nf = F["P1"]["parsed"]["nonfinite"]
    fin = all(trainlog.finite_losses(F[k]["parsed"]) for k in ("P0", "P1"))
    # amended 28.10 (user): <= 3 skips per 1000 steps, none adjacent (was: <= 10 and none after step 100)
    run.gate("GP1_b_finite", fin and trainlog.skips_ok(nf), nonfinite_P1=nf,
             nonfinite_P0=F["P0"]["parsed"]["nonfinite"], rule="<=3 per 1000 steps, none adjacent")
    mm = (F["P1"]["summary"] or {}).get("maxmem_gb")
    run.gate("GP1_c_maxmem", mm is not None and mm <= 9.0, maxmem_gb=mm)
    g1r = D.read_json(os.path.join(D.OUT, "g1_control.json")) if os.path.isfile(os.path.join(D.OUT, "g1_control.json")) else None
    gd = {}
    for s, refs in cfg["g1_ref"].items():
        got = ((g1r or {}).get("sets") or {}).get(s, {})
        gd[s] = {k: dict(got=got.get(k), ref=v, ok=got.get(k) is not None and abs(got[k] - v) <= cfg["g1_tol"])
                 for k, v in refs.items()}
    hdr_ok = bool(g1r) and g1r.get("n_queries") == 15517 and g1r.get("n_windows") == 3247
    run.gate("GP1_d_control", g1.rc == 0 and hdr_ok and all(x["ok"] for v in gd.values() for x in v.values()),
             rc=g1.rc, header_ok=hdr_ok, sets=gd, tol=cfg["g1_tol"])
    # ---- gates GP2
    run.gate("GP2_a_b_sim", all(sim[k]["ok"] for k in ("S1", "S2", "S3", "S1c")),
             **{k: [dict(name=r["name"], rc=r["rc"], init_ok=r["init"]["ok"], done=bool(r["done"]),
                         parts=r["outputs"]["parts"], ctx=r["outputs"]["ctx"]) for r in v["procs"]] for k, v in sim.items()})
    m = next((re.match(r"^(\d+) ctx files", ln) for ln in b1.lines if re.match(r"^(\d+) ctx files", ln)), None)
    n_ctx = int(m.group(1)) if m else None
    ms = [float(x.group(1)) for ln in b1.lines for x in [re.search(r"\((\d+) ms/q\)", ln)] if x]
    stm = next((re.search(r"C12R SELF_TEST (-?\d+)", ln) for ln in st.lines if "C12R SELF_TEST" in ln), None)
    n_bad = int(stm.group(1)) if stm else None
    run.gate("GP2_c_b1", b1.rc == 0 and n_ctx == len(ctxs) and n_ctx > 0 and n_bad == 0, rc=b1.rc, n_ctx_files=n_ctx,
             expect=len(ctxs), self_test=n_bad, ms_per_q=ms)
    gvr = D.read_json(os.path.join(D.OUT, "gv_probe.json")) if os.path.isfile(os.path.join(D.OUT, "gv_probe.json")) else {}
    run.gate("GP2_d_gv", gv.rc == 0 and bool(gvr.get("ok")), rc=gv.rc,
             **{k: gvr.get(k) for k in ("queries", "max_abs_dz", "max_abs_z", "n_over_2ulp", "n_over_tol", "tol_rule",
                                        "max_ratio_tol", "max_abs_del")})
    # ---- decisions (§3.5)
    sp1, sp2 = trainlog.median_speed(F["P1"]["parsed"]), trainlog.median_speed(F["P2"]["parsed"])
    mm2 = (F["P2"]["summary"] or {}).get("maxmem_gb")
    no_ckpt = bool(F["P2"]["rc"] == 0 and sp1 and sp2 and sp2 >= 1.25 * sp1 and mm2 is not None and mm2 <= 12.0)
    r_f = sp2 if no_ckpt else sp1
    h5 = (20000 * 128 / r_f / 3600 + 0.6) if r_f else None
    spc = trainlog.median_speed(F["P1c"]["parsed"], from_step=100)
    slow_f = (1 - spc / sp1) if (spc and sp1) else None
    sq1, sq1c = sim["S1"]["procs"][0]["s_per_q"], sim["S1c"]["procs"][0]["s_per_q"]
    slow_s = (sq1c / sq1 - 1) if (sq1 and sq1c) else None
    shard_q = 15701 / 6
    pack = {}
    for n, k in ((1, "S1"), (2, "S2"), (3, "S3")):
        r = sim[k]["q_per_h"]
        if r:
            h = shard_q * n / r + 0.3
            pack[n] = dict(r_N=r, H_N=round(h, 2), kernels=math.ceil(6 / n), gpu_total_h=round(math.ceil(6 / n) * h, 2),
                           feasible=h <= 10)
    best = min((v["gpu_total_h"], n) for n, v in pack.items() if v["feasible"]) if any(
        v["feasible"] for v in pack.values()) else None
    decisions = dict(grad_ckpt=not no_ckpt, mem_cap_gb=14 if no_ckpt else 9, r_F=r_f, speed_P1=sp1, speed_P2=sp2,
                     maxmem_P2=mm2, P2_rc=F["P2"]["rc"], P2_oom=F["P2"]["oom"], H5_h=round(h5, 2) if h5 else None,
                     k5_sessions=(1 if h5 and h5 <= 11 else 2) if h5 else None,
                     interference=dict(slowdown_F=slow_f, slowdown_S=slow_s,
                                       joint_ok=bool(slow_f is not None and slow_s is not None and slow_f <= 0.15
                                                     and slow_s <= 0.30)),
                     sim_packing=pack, sim_best_N=best[1] if best else None,
                     g1_relative=not run.gates["GP1_d_control"]["ok"])
    D.write_json(os.path.join(D.OUT, "probe_summary.json"),
                 dict(F={k: dict(rc=v.get("rc"), head=v["parsed"]["head"], steps=v["parsed"]["steps"],
                                 val=v["parsed"]["val"], nonfinite=v["parsed"]["nonfinite"], done=v["parsed"]["done"],
                                 summary={x: y for x, y in (v.get("summary") or {}).items() if x != "hist"},
                                 sampler=v.get("sampler")) for k, v in F.items()},
                      p0_parity=a, p1_parity=a1, decisions=decisions))
    D.write_json(os.path.join(D.OUT, "probe_sim.json"), dict(sim=sim, b1=dict(n_ctx=n_ctx, ms_per_q=ms, rc=b1.rc)))
    D.write_json(os.path.join(D.OUT, "interference.json"), dict(P1_speed=sp1, P1c_speed=spc, S1_s_per_q=sq1,
                                                                S1c_s_per_q=sq1c, **decisions["interference"]))
    for f in sorted(glob.glob(os.path.join(logs, "*_summary.json"))) + [os.path.join(logs, "..", "runs.jsonl")]:
        if os.path.isfile(f):
            D.copy_hashed(f, os.path.join(D.OUT, "train_logs", os.path.basename(f)))
    gp1 = all(run.gates[g]["ok"] for g in ("GP1_rc", "GP1_a_P0", "GP1_a1_P1", "GP1_b_finite", "GP1_c_maxmem"))
    gp2 = all(run.gates[g]["ok"] for g in ("GP2_a_b_sim", "GP2_c_b1", "GP2_d_gv", "shard_sizes"))
    run.gate("GP1", gp1, control=run.gates["GP1_d_control"]["ok"])
    run.gate("GP2", gp2)
    return "PASS" if gp1 and gp2 else "FAIL"
