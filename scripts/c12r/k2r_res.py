"""k2r casmi-c12r-res (docs/c12r-runbook.md §3.4): family resources res/** rebuilt by ahmed's public scripts (README
§2.4–2.6), cwd = R, res = a new empty directory; compared with ahmed's res/ from the K0 snapshot (gates GR). CPU.

res_derivation.py is NOT run here: its parity check collects triples from simulation contexts
(ctxlib.load_meta_all / iter_views(ctx_files()[:12]), res_derivation.py:43–58) and k2r has none, so it would stop with
"No objects to concatenate" after the whole build. k2r does only its deterministic first part — the byte copy of
class3_v2/prior_tables.pkl to res/derivation/prior_tables.pkl (res_derivation.py:66–67; the only file the derivation
family reads, fams/derivation.py:107) — and parity_fixture.pkl + derivation.self_test() (GR(d)) move to k8, which has the
sim1x contexts (FE_SIM / FE_CTX of k6).
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

import c12r_driver as D
import res_cmp

FE = "work/analysis/fe_v4"
# README §2.4–2.6 order; every step needs only work/ (k2 + POOL) and res/ built by the previous steps
STEPS = (("r01_frag2_caps", [f"{FE}/res_frag2.py", "--step", "caps"]),
         ("r02_frag2_f1", [f"{FE}/res_frag2.py", "--step", "f1", "--procs", "4"]),
         ("r03_analog_rec", [f"{FE}/res_analog_struct.py", "--step", "rec"]),
         ("r04_analog_str", [f"{FE}/res_analog_struct.py", "--step", "str"]),
         ("r05_fragnet_rec", [f"{FE}/res_fragnet.py", "--step", "rec", "--procs", "4"]),
         ("r06_fragnet_sets", [f"{FE}/res_fragnet.py", "--step", "sets", "--nspec", "32000", "--seed", "0"]),
         ("r07_fragnet_countA", [f"{FE}/res_fragnet.py", "--step", "countA", "--procs", "4"]),
         ("r08_fragnet_featB", [f"{FE}/res_fragnet.py", "--step", "featB", "--procs", "4"]),
         ("r09_fragnet_fitA", [f"{FE}/res_fragnet.py", "--step", "fitA"]),
         ("r10_fragnet_fitB", [f"{FE}/res_fragnet.py", "--step", "fitB", "--procs", "4"]),
         ("r11_priors_build", ["work/analysis/class3_v2/priors_build.py", "build", "30000"]),
         ("r12_priors_tables", ["work/analysis/class3_v2/priors_build.py", "tables"]))
DEFERRED_K8 = ("derivation/parity_fixture.pkl",)          # res_derivation.py + self_test() run in k8 (contexts)


def last_match(lines, rx):
    m = None
    for ln in lines:
        m = re.search(rx, ln) or m
    return m


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    py = sys.executable
    T = cfg["timeouts"]
    res = os.path.join(D.R, FE, "res")
    if os.listdir(res):
        raise D.C12RFail(f"res is not empty before the build: {os.listdir(res)}")
    P = {}
    for name, args in STEPS:
        P[name] = D.run_step(run, name, [py] + args, timeout=T.get(name, T["default"]))
    # r13: the deterministic part of res_derivation.py (:66–67): byte copy of the priors tables (md5 as its log line)
    src = os.path.join(D.R, "work", "analysis", "class3_v2", "prior_tables.pkl")
    dst = os.path.join(res, "derivation", "prior_tables.pkl")
    if not os.path.isfile(src):
        raise D.C12RFail(f"STEP FAIL r13: no {src} (priors_build.py tables)")
    sha, nbytes = D.copy_hashed(src, dst)
    with open(dst, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    D.log(f"r13 tables {dst} md5 {md5} sha256 {sha[:12]} ({nbytes} bytes); parity_fixture.pkl + self_test -> k8")
    run.manifest["steps"].append(dict(name="r13_derivation_tables", op="copy class3_v2/prior_tables.pkl -> "
                                      "res/derivation/prior_tables.pkl (res_derivation.py:66-67)", md5=md5, sha256=sha))
    E = cfg["expect"]
    # GR(c): priors counters (priors_build.log / priors_tables.log of ahmed)
    mb = last_match(P["r11_priors_build"].lines, r"rows ([\d,]+) found ([\d,]+)")
    mp = last_match(P["r11_priors_build"].lines, r"parents ([\d,]+)\s+prep")
    mt = last_match(P["r12_priors_tables"].lines, r"rows ([\d,]+) -> ([\d,]+) after dropping holdout hits; parents ([\d,]+); "
                                                  r"found ([\d,]+)")
    num = lambda s: int(s.replace(",", "")) if s else None
    pri = dict(parents=num(mp.group(1)) if mp else None, rows=num(mb.group(1)) if mb else None,
               found=num(mb.group(2)) if mb else None, rows_after=num(mt.group(2)) if mt else None,
               parents_with_products=num(mt.group(3)) if mt else None, found_tables=num(mt.group(4)) if mt else None)
    run.gate("GR_c_priors", all(pri[k] == E["priors"][k] for k in E["priors"]), got=pri, expect=E["priors"])
    # fragnet V-set MRR (res_fragnet_fitB.log:4)
    mf = last_match(P["r10_fragnet_fitB"].lines, r"within-formula MRR fragnet\s+([0-9.]+)")
    fmrr = float(mf.group(1)) if mf else None
    run.gate("GR_b_fragnet_mrr", fmrr is not None and abs(fmrr - E["fragnet_mrr"]) <= E["fragnet_tol"], got=fmrr,
             expect=E["fragnet_mrr"], tol=E["fragnet_tol"])
    # outputs first: res/** (+ the priors csv of class3_v2) — a comparison error must not lose 1–3 CPU-h of builds
    for rel, v in sorted(D.hash_tree(res).items()):
        D.copy_hashed(os.path.join(res, rel), os.path.join(D.OUT, "res", rel))
    c3 = os.path.join(D.R, "work", "analysis", "class3_v2")
    for n in ("transform_found_rates.csv", "prior_scaffold_check.csv"):
        if os.path.isfile(os.path.join(c3, n)):
            D.copy_hashed(os.path.join(c3, n), os.path.join(D.OUT, "class3_v2", n))
    # GR(a) tables against ahmed's res (K0)
    ref = os.path.join(roots["K0"], "out", "snap", "v4b", "code", "fe_v4", "res")
    rep = res_cmp.compare(res, ref)
    rep.update(priors=pri, fragnet_mrr=fmrr, derivation_tables=dict(md5=md5, sha256=sha, bytes=nbytes),
               deferred_to_k8=dict(files=list(DEFERRED_K8), why="res_derivation.py needs simulation contexts; "
                                   "GR(d) self_test runs in k8 on the sim1x contexts"))
    D.write_json(os.path.join(D.OUT, "res_report.json"), rep)
    run.gate("GR_a_tables", rep["a_ok"], n=len(rep["a"]), not_equal=[k for k, v in rep["a"].items() if not v["equal"]],
             missing=[m for m in rep["missing"] if m not in DEFERRED_K8], extra=rep["extra"],
             deferred_to_k8=list(DEFERRED_K8))
    ok =all(run.gates[g]["ok"] for g in ("GR_a_tables", "GR_b_fragnet_mrr", "GR_c_priors"))
    run.gate("GR", ok, GR_d_self_test="deferred to k8 (parity_fixture.pkl needs the sim1x contexts)")
    return "PASS" if ok else "FAIL"
