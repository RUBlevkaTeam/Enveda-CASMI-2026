"""k2r casmi-c12r-res (docs/c12r-runbook.md §3.4): family resources res/** rebuilt by ahmed's public scripts (README
§2.4–2.6), cwd = R, res = a new empty directory; compared with ahmed's res/ from the K0 snapshot (gates GR). CPU.
"""
from __future__ import annotations

import os
import re
import sys

import c12r_driver as D
import res_cmp

SELF_TEST = ("import sys; sys.path.insert(0, 'work/analysis/fe_v4'); import ctxlib; from fams import derivation; "
             "print('C12R SELF_TEST', derivation.self_test(), flush=True)")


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
    fe = "work/analysis/fe_v4"
    T = cfg["timeouts"]
    res = os.path.join(D.R, fe, "res")
    if os.listdir(res):
        raise D.C12RFail(f"res is not empty before the build: {os.listdir(res)}")
    steps = [("r01_frag2_caps", [f"{fe}/res_frag2.py", "--step", "caps"]),
             ("r02_frag2_f1", [f"{fe}/res_frag2.py", "--step", "f1", "--procs", "4"]),
             ("r03_analog_rec", [f"{fe}/res_analog_struct.py", "--step", "rec"]),
             ("r04_analog_str", [f"{fe}/res_analog_struct.py", "--step", "str"]),
             ("r05_fragnet_rec", [f"{fe}/res_fragnet.py", "--step", "rec", "--procs", "4"]),
             ("r06_fragnet_sets", [f"{fe}/res_fragnet.py", "--step", "sets", "--nspec", "32000", "--seed", "0"]),
             ("r07_fragnet_countA", [f"{fe}/res_fragnet.py", "--step", "countA", "--procs", "4"]),
             ("r08_fragnet_featB", [f"{fe}/res_fragnet.py", "--step", "featB", "--procs", "4"]),
             ("r09_fragnet_fitA", [f"{fe}/res_fragnet.py", "--step", "fitA"]),
             ("r10_fragnet_fitB", [f"{fe}/res_fragnet.py", "--step", "fitB", "--procs", "4"]),
             ("r11_priors_build", ["work/analysis/class3_v2/priors_build.py", "build", "30000"]),
             ("r12_priors_tables", ["work/analysis/class3_v2/priors_build.py", "tables"]),
             ("r13_res_derivation", [f"{fe}/res_derivation.py"])]
    P = {}
    for name, args in steps:
        P[name] = D.run_step(run, name, [py] + args, timeout=T.get(name, T["default"]))
    st = D.run_step(run, "r14_self_test", [py, "-c", SELF_TEST], timeout=T["default"])
    m = last_match(st.lines, r"C12R SELF_TEST (-?\d+)")
    n_bad = int(m.group(1)) if m else None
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
    run.gate("GR_d_self_test", n_bad == 0, mismatches=n_bad)
    # GR(a) tables against ahmed's res (K0)
    ref = os.path.join(roots["K0"], "out", "snap", "v4b", "code", "fe_v4", "res")
    rep = res_cmp.compare(res, ref)
    rep.update(priors=pri, fragnet_mrr=fmrr, self_test=n_bad)
    D.write_json(os.path.join(D.OUT, "res_report.json"), rep)
    run.gate("GR_a_tables", rep["a_ok"], n=len(rep["a"]), not_equal=[k for k, v in rep["a"].items() if not v["equal"]],
             missing=rep["missing"], extra=rep["extra"])
    # outputs: res/** (+ the priors logs / csv of class3_v2)
    for rel, v in sorted(D.hash_tree(res).items()):
        D.copy_hashed(os.path.join(res, rel), os.path.join(D.OUT, "res", rel))
    c3 = os.path.join(D.R, "work", "analysis", "class3_v2")
    for n in ("transform_found_rates.csv", "prior_scaffold_check.csv"):
        if os.path.isfile(os.path.join(c3, n)):
            D.copy_hashed(os.path.join(c3, n), os.path.join(D.OUT, "class3_v2", n))
    ok = all(run.gates[g]["ok"] for g in ("GR_a_tables", "GR_b_fragnet_mrr", "GR_c_priors", "GR_d_self_test"))
    run.gate("GR", ok)
    return "PASS" if ok else "FAIL"
