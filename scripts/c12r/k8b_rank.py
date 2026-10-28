"""k8b casmi-c12r-rank-b (CPU): the part of k8 that needs D' (docs/c12r-runbook.md §3.9, k8 split 28.10).

  1. sim1x rows / meta of the 6 shards (pinned k6 outputs; no contexts: evalfe and train_v4_ranker read only rows and
     features), G2 sum;
  2. feats_OD = model_views from k7 (out/feats_Dp, D' view) + the other families of feats_O (k8a: rebuilt families from
     out/feats_O, the rest from out/feats_A per feats_O_links.json; k8a saves each feature set as one pack per family,
     unpacked here into /tmp/c12r/k8a/feats_{A,O}, featlib.unpack_feats); same npz files and ug vectors as feats_A,
     model_views feature names = feats_A's (view /tmp/c12r/fv_OD);
  3. v4b_OD = evalfe --bag 3 --threads 4 with the v4b list on feats_OD (base OOF cache copied from k8a: same groups ->
     same base); paired v4b_OD − v4b_O (k8a's _rr.parquet) >= −0.003;
  4. R1 = train_v4_ranker on feats_OD (README §2.3 step 4, --threads 4) -> out/ranker_R1.pkl (+ .json); expected
     'groups 11086 of 15701 … features 160';
  5. g4b: ranker_v4b (feats_A), R0 (k8a, feats_A) and R1 (feats_OD) on the same groups: MRR and top-1 agreement — the
     offline f-top1 of R1 against v4b for the c21 card (docs/c12r-runbook.md §3.10 step 6).
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

import c12r_driver as D
import featlib as F



def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    T = cfg["timeouts"]
    py = sys.executable
    rep = {}
    asm = F.assemble(run, roots, cfg["k6"], with_ctx=False)
    g2 = F.g2_sum(cfg["g2_expect"])
    run.gate("G2_sum", g2["ok"], **{k: v["got"] for k, v in g2["checks"].items()})
    rep.update(assembly=asm, g2=g2)
    a8 = os.path.join(roots["K8A"], "out")
    links = D.read_json(os.path.join(a8, "feats_O_links.json"))
    built = list(links["built"])
    feats_A, feats_O = F.tmp(os.path.join("k8a", "feats_A")), F.tmp(os.path.join("k8a", "feats_O"))
    shutil.rmtree(os.path.dirname(feats_A), ignore_errors=True)
    rep["unpacked"] = dict(feats_A=F.unpack_feats(os.path.join(a8, "feats_A"), feats_A, F.FAMS_BUILD),
                           feats_O=F.unpack_feats(os.path.join(a8, "feats_O"), feats_O, built))
    dp = os.path.join(roots["K7"], "out", "feats_Dp", "model_views")
    n_ctx = sum(int(v["report_ctx"] or 0) for v in asm["shards"].values())
    src_O = {f: os.path.join(feats_O if f in built else feats_A, f) for f in F.FAMS_BUILD}
    src_OD = dict(src_O, model_views=dp)
    chk_A = F.check_feats({f: os.path.join(feats_A, f) for f in F.FAMS_BUILD}, n_ctx)
    chk_OD = F.check_feats(src_OD, n_ctx)
    nA = F.npz_names(F.fam_files(feats_A, "model_views")[0]) if chk_A["ok"] else None
    nD = F.npz_names(F.fam_files(os.path.dirname(dp), "model_views")[0]) if chk_OD["ok"] else None
    run.gate("feats_OD_rows", chk_A["ok"] and chk_OD["ok"] and nA == nD and "model_views" not in built,
             n_A=chk_A["n"], n_OD=chk_OD["n"], ug_mismatch=chk_OD["ug_mismatch"][:5], names_equal=nA == nD,
             built_in_k8a=built)
    rep["feats"] = dict(A=chk_A, OD=chk_OD, links=links, model_views_names=nD)
    if os.environ.get("C12R_DRY_RUN") == "1":                # local smoke tests: stop before ahmed's code
        run.gate("dry_run", False, note="C12R_DRY_RUN=1: stopped before ahmed's code")
        F.write("k8b_report.json", dict(rep, dry_run=True))
        return "FAIL"
    if not (run.gates["G2_sum"]["ok"] and run.gates["feats_OD_rows"]["ok"]):
        F.write("k8b_report.json", rep)
        return "FAIL"
    F.view(run, F.tmp("fv_O"), src_O)
    fv_OD = F.view(run, F.tmp("fv_OD"), src_OD)
    # base OOF cache of k8a (same groups, base columns, rounds, seed, bag -> the same file name, evalfe.py:128–133)
    ev = os.path.join(D.OUT, "eval")
    for f in sorted(glob.glob(os.path.join(a8, "eval", "base_*.npy"))):
        D.copy_hashed(f, os.path.join(ev, os.path.basename(f)))
    v4b = F.only_list("v4b_only.txt")
    sampler = D.Sampler()
    e = F.evalfe(run, "v4b_OD", F.FAMS_V4B, v4b, fv_OD, T["evalfe"])
    e["sampler"] = sampler.snapshot()
    pr = (F.paired(os.path.join(a8, "eval", "v4b_O_rr.parquet"), os.path.join(ev, "v4b_OD_rr.parquet"))
          if e["ok"] else None)
    run.gate("G3_OD_minus_O", bool(pr and pr["same_groups"] and pr["d"] >= cfg["g3_paired_min"]),
             d=(pr or {}).get("d"), n=(pr or {}).get("n"), min=cfg["g3_paired_min"], mrr_O=(pr or {}).get("mrr_a"),
             mrr_OD=(pr or {}).get("mrr_b"), base_equal=(pr or {}).get("base_equal"))
    F.write("g3_od.json", dict(run=e, v4b_OD_minus_O=pr))
    rep["G3_OD"] = dict(run=e, paired=pr)
    sampler.reset()
    r1 = F.train_ranker(run, "ranker_R1", fv_OD, os.path.join(D.OUT, "ranker_R1.pkl"), v4b, T["ranker"])
    r1["sampler"] = sampler.snapshot()
    run.gate("R1", F.ranker_ok(r1, g2, cfg["n_features"]), **{k: r1.get(k) for k in ("rc", "groups", "queries", "rows",
                                                                                     "features", "secs")})
    rep["R1"] = r1
    here = os.path.dirname(os.path.abspath(D.__file__))
    v4b_pkl = os.path.join(roots["K0"], "out", "snap", "v4b", "ranker_v4b.pkl")
    g4p = D.run_step(run, "g4b", [py, os.path.join(here, "g4.py"), "--model", f"v4b={v4b_pkl}@{feats_A}",
                                  "--model", f"R0={os.path.join(a8, 'ranker_R0.pkl')}@{feats_A}",
                                  "--model", f"R1={os.path.join(D.OUT, 'ranker_R1.pkl')}@{fv_OD}", "--ref", "v4b",
                                  "--only", v4b, "--out", os.path.join(D.OUT, "g4b.json")],
                     env=F.fe_env(feats_A), timeout=T["g4"], check=False)
    sampler.close()
    g4 = D.read_json(os.path.join(D.OUT, "g4b.json")) if os.path.isfile(os.path.join(D.OUT, "g4b.json")) else {}
    p1 = (g4.get("pairs") or {}).get("R1") or {}
    run.gate("g4b_report", g4p.rc == 0 and bool(p1), rc=g4p.rc, R1_d_mrr=p1.get("d_mrr"),
             R1_top1_agree_v4b=p1.get("top1_agree"), R1_vs_R0=(g4.get("agree_matrix") or {}).get("R1", {}).get("R0"),
             f_top1_R1_vs_v4b=(1.0 - p1["top1_agree"]) if p1.get("top1_agree") is not None else None)
    rep["g4b"] = dict(pairs=g4.get("pairs"), agree=g4.get("agree_matrix"),
                      mrr={k: v.get("mrr") for k, v in (g4.get("models") or {}).items()})
    F.write("k8b_report.json", rep)
    gates = ("G2_sum", "feats_OD_rows", "G3_OD_minus_O", "R1", "g4b_report")
    return "PASS" if all(run.gates[g]["ok"] for g in gates) else "FAIL"
