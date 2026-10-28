"""k8a casmi-c12r-rank-a (CPU): the part of k8 that does not need D' (docs/c12r-runbook.md §3.9, k8 split 28.10).

  1. sim1x assembly from the pinned k6 outputs (rows / meta / ctx of 6 shards); ahmed's ctxlib.load_meta_all() = 15 701
     rows; ctx pkl = sum of the k6 shard reports; G2 sum (15 701 / 11 086 / 1 204 705, ±0.5%);
  2. GR(d): res -> our res (/tmp/c12r/res_O: k2r frag2 / analog_struct / fragnet linked, derivation a real dir with the k2r tables),
     class3_v2/prior_tables.pkl -> the k2r tables; res_derivation.py (parity of the prior port on the sim1x contexts,
     'mismatches 0', writes parity_fixture.pkl) and derivation.self_test() == 0; the fixture goes to out/res_O (k9);
  3. feats_A: res -> ahmed's (K0), build_feats --fams ids,derivation,frag2,analog_struct,model_views,fragnet
     (build_sim1x_loop.sh:5–6, :11) --procs cfg['build_procs'] (2 since k8a v1: at --procs 3 a worker was OOM-killed,
     RAM 32.2 of 32.9 GB, and Pool.map hung until the step timeout; featlib.build_feats restarts a stalled build with
     --procs 1) -> /tmp/c12r/feats_A, packs out/feats_A/*.c12rpack; 'N ctx files' = all;
  4. feats_O: res -> ours; only the families whose resources were rebuilt differently (derivation, fragnet; frag2 /
     analog_struct only if their k2r files differ from ahmed's) -> /tmp/c12r/feats_O, packs out/feats_O; the rest is
     taken from feats_A (out/feats_O_links.json; view /tmp/c12r/fv_O);
  5. R0 = train_v4_ranker on feats_A (README §2.3 step 4, --threads 4, absolute --out) -> out/ranker_R0.pkl; expected
     'groups 11086 of 15701 … features 160';
  6. G4: ranker_v4b.pkl (K0) vs R0 on the same feats_A rows (g4.py): |dMRR| <= 0.003, top-1 agreement >= 95%;
  7. G3: evalfe --bag 3 --threads 4: v1_all4_b3, v1_all5_b3 (eval_sim1x.sh:9–12) vs ahmed's v1fe_sim1x/eval (base 0.9051,
     new 0.9157 / 0.9171, ±0.003), v4b_A (feats_A) and v4b_O (feats_O view) with the v4b list (after_sim1x_d2.sh:15);
     paired v4b_O − v4b_A >= −0.003 (evalfe _rr.parquet by group).
Outputs kept for k8b / k9: feats_A, feats_O as packs out/feats_{A,O}/<family>.c12rpack (one file per family,
featlib.pack_feats; the sets are built in /tmp/c12r/feats_{A,O}: 138 ctx files x 8 families as single npz files would be
> 1 100 output files), feats_O_links.json, eval/ (base OOF cache, *_rr.parquet), ranker_R0, res_O fixture. The packs are
written right after each build, also when a later step fails.
Resume (review 28.10): `build k8a --resume-from <k8a slug>` mounts a FAIL / ERROR / PARTIAL k8a (K8APREV, pinned by
`release k8a --resume-input`); if it ran on the same upstream outputs (featlib.resume_upstream), its packs are unpacked
into /tmp/c12r/feats_{A,O} before the builds, and build_feats skips the npz files that exist (build_feats.py:34).
"""
from __future__ import annotations

import os
import shutil
import sys

import c12r_driver as D
import featlib as F



def set_res(run: D.Run, target: str, what: str) -> None:
    """R/work/analysis/fe_v4/res -> target (the families resolve res from their own __file__)."""
    F.link(run, target, os.path.join(D.R, F.FE, "res"), f"res = {what}")
    D.log(f"res -> {what} ({target})")


def res_ours(run: D.Run, k2r: str) -> str:
    """Our res tree: frag2 / analog_struct / fragnet = links to k2r; derivation = a real directory (res_derivation.py
    writes parity_fixture.pkl next to the tables) with a byte copy of the k2r prior tables."""
    res_o = F.tmp("res_O")
    shutil.rmtree(res_o, ignore_errors=True)
    os.makedirs(os.path.join(res_o, "derivation"))
    for fam in ("frag2", "analog_struct", "fragnet"):
        F.link(run, os.path.join(k2r, "out", "res", fam), os.path.join(res_o, fam), "k2r res")
    src = os.path.join(k2r, "out", "res", "derivation", "prior_tables.pkl")
    sha, n = D.copy_hashed(src, os.path.join(res_o, "derivation", "prior_tables.pkl"))
    # res_derivation.py:19 reads ROOT/work/analysis/class3_v2/prior_tables.pkl (its md5 must equal the res copy, :66)
    F.link(run, src, os.path.join(D.R, "work", "analysis", "class3_v2", "prior_tables.pkl"), "k2r prior tables")
    return sha


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    T = cfg["timeouts"]
    py = sys.executable
    rep = dict()
    # 1. assembly + G2
    asm = F.assemble(run, roots, cfg["k6"], with_ctx=True)
    run.gate("assembly", asm["ctx_ok"] and asm["parts_ok"], n_ctx=asm["n_ctx"], n_ctx_report=asm["n_ctx_report"],
             n_ctx_pinned=asm["n_ctx_pinned"])
    g2 = F.g2_sum(cfg["g2_expect"])
    run.gate("G2_sum", g2["ok"], **{k: v["got"] for k, v in g2["checks"].items()},
             exact={k: v["exact"] for k, v in g2["checks"].items()})
    rep.update(assembly=asm, g2=g2)
    F.write("g2.json", dict(assembly=asm, g2=g2))
    if os.environ.get("C12R_DRY_RUN") == "1":                # local smoke tests: stop before ahmed's code
        run.gate("dry_run", False, note="C12R_DRY_RUN=1: stopped before ahmed's code")
        F.write("k8a_report.json", dict(rep, dry_run=True))
        return "FAIL"
    if not (run.gates["assembly"]["ok"] and run.gates["G2_sum"]["ok"]):
        F.write("k8a_report.json", rep)
        return "FAIL"
    if "K8APREV" in roots:                                     # resume: same upstream outputs, else RESUME FAIL
        rep["resume"] = dict(source=cfg["inputs"]["K8APREV"]["ref"], upstream=F.resume_upstream(run, roots["K8APREV"]))
    P = F.sim_paths()
    feats_A, feats_O = F.tmp("feats_A"), F.tmp("feats_O")      # built in /tmp; out/ gets one pack per family
    for d in (feats_A, feats_O):
        shutil.rmtree(d, ignore_errors=True)
    ctx_files = sorted(os.path.join(P["ctx"], f) for f in os.listdir(P["ctx"]))
    rep["mtime"] = F.wait_old(ctx_files)
    mc = D.run_step(run, "meta_all", [py, "-c", F.META_SNIPPET], env=F.fe_env(feats_A),
                    timeout=T["meta"], check=False)
    m = F.parse_last(mc.lines, r"C12R META (\d+) (\d+)")
    n_meta = int(m.group(1)) if m else None
    run.gate("meta_all", n_meta == cfg["g2_expect"]["queries"], got=n_meta, expect=cfg["g2_expect"]["queries"],
             has_truth=int(m.group(2)) if m else None)
    if not run.gates["meta_all"]["ok"]:
        F.write("k8a_report.json", rep)
        return "FAIL"
    n_ctx = asm["n_ctx"]
    sampler = D.Sampler()
    # 2. GR(d) on our res
    k0res = os.path.join(roots["K0"], "out", "snap", "v4b", "code", "fe_v4", "res")
    tables_sha = res_ours(run, roots["K2R"])
    RES_O, FV_O = F.tmp("res_O"), F.tmp("fv_O")
    set_res(run, RES_O, "ours (k2r)")
    rd = D.run_step(run, "res_derivation", [py, f"{F.FE}/res_derivation.py"], env=F.fe_env(feats_A),
                    timeout=T["res_derivation"], check=False)
    st = D.run_step(run, "self_test", [py, "-c", F.SELF_TEST], env=F.fe_env(feats_A), timeout=T["self_test"],
                    check=False)
    mm = F.parse_last(rd.lines, r"mismatches (\d+)")
    mf = F.parse_last(rd.lines, r"^fixture .* (\d+) cases, rdkit (\S+)")
    ms = F.parse_last(st.lines, r"C12R SELF_TEST (-?\d+)")
    fx = os.path.join(RES_O, "derivation", "parity_fixture.pkl")
    grd = dict(rc=rd.rc, mismatches=int(mm.group(1)) if mm else None, fixture_cases=int(mf.group(1)) if mf else None,
               fixture_rdkit=mf.group(2) if mf else None, self_test_rc=st.rc, self_test=int(ms.group(1)) if ms else None,
               tables_sha256=tables_sha, parity_line=next((ln for ln in rd.lines if ln.startswith("parity:")), None))
    if os.path.isfile(fx):
        grd["fixture_sha256"], grd["fixture_bytes"] = D.copy_hashed(
            fx, os.path.join(D.OUT, "res_O", "derivation", "parity_fixture.pkl"))
    run.gate("GR_d", rd.rc == 0 and grd["mismatches"] == 0 and st.rc == 0 and grd["self_test"] == 0
             and os.path.isfile(fx), **{k: v for k, v in grd.items() if k != "parity_line"})
    F.write("gr_d.json", grd)
    rep["GR_d"] = grd
    # 3. feats_A (ahmed's res)
    if "K8APREV" in roots:                                     # npz of the previous run: build_feats skips them
        prev = os.path.join(roots["K8APREV"], "out")
        rep["resume"]["unpacked"] = dict(feats_A=F.unpack_feats(os.path.join(prev, "feats_A"), feats_A, F.FAMS_BUILD),
                                         feats_O=F.unpack_feats(os.path.join(prev, "feats_O"), feats_O, F.FAMS_BUILD))
        run.note(f"resume from {rep['resume']['source']}: unpacked {rep['resume']['unpacked']}")
    set_res(run, k0res, "ahmed (K0 V4B res)")
    sampler.reset()
    ba = F.build_feats(run, "feats_A", F.FAMS_BUILD, feats_A, n_ctx, T["feats_A"], procs=cfg.get("build_procs", 3))
    ba["sampler"] = sampler.snapshot()
    ba["packs"] = F.pack_feats(feats_A, os.path.join(D.OUT, "feats_A"), F.FAMS_BUILD)
    run.gate("feats_A", ba["ok"] and all(v["members"] == n_ctx for v in ba["packs"].values()),
             **{k: ba.get(k) for k in ("rc", "n_ctx", "done", "npz", "secs", "procs", "restarts")},
             packed={f: v["members"] for f, v in ba["packs"].items()})
    rep["feats_A"] = ba
    # 4. feats_O: rebuilt families on our res, the rest from feats_A
    eq = {fam: F.res_equal(os.path.join(roots["K2R"], "out", "res", fam), os.path.join(k0res, fam))
          for fam in ("frag2", "analog_struct")}
    fams_O = ["derivation", "fragnet"] + [fam for fam in ("frag2", "analog_struct") if not eq[fam]["equal"]]
    set_res(run, RES_O, "ours (k2r)")
    sampler.reset()
    bo = F.build_feats(run, "feats_O", fams_O, feats_O, n_ctx, T["feats_O"], procs=cfg.get("build_procs", 3))
    bo["sampler"] = sampler.snapshot()
    bo["packs"] = F.pack_feats(feats_O, os.path.join(D.OUT, "feats_O"), fams_O)
    links = dict(built=fams_O, from_feats_A=[f for f in F.FAMS_BUILD if f not in fams_O],
                 res_equal={k: dict(equal=v["equal"], diff=v["diff"][:10]) for k, v in eq.items()})
    F.write("feats_O_links.json", links)
    run.gate("feats_O", bo["ok"] and all(v["members"] == n_ctx for v in bo["packs"].values()), built=fams_O,
             **{k: bo.get(k) for k in ("rc", "n_ctx", "done", "npz", "secs", "procs", "restarts")},
             packed={f: v["members"] for f, v in bo["packs"].items()})
    rep["feats_O"] = dict(bo, links=links)
    fv_O = F.view(run, FV_O, {f: os.path.join(feats_O if f in fams_O else feats_A, f) for f in F.FAMS_BUILD})
    if not (run.gates["feats_A"]["ok"] and run.gates["feats_O"]["ok"]):
        sampler.close()
        F.write("k8a_report.json", rep)
        return "FAIL"
    chk = F.check_feats({f: os.path.join(fv_O, f) for f in F.FAMS_BUILD}, n_ctx)
    run.gate("feats_O_rows", chk["ok"], **{k: chk[k] for k in ("n", "same_files")}, ug_mismatch=chk["ug_mismatch"][:5])
    v4b = F.only_list("v4b_only.txt")
    v4 = F.only_list("v4_only.txt")
    # 5. R0 on feats_A
    sampler.reset()
    r0 = F.train_ranker(run, "ranker_R0", feats_A, os.path.join(D.OUT, "ranker_R0.pkl"), v4b, T["ranker"])
    r0["sampler"] = sampler.snapshot()
    run.gate("R0", F.ranker_ok(r0, g2, cfg["n_features"]), **{k: r0.get(k) for k in ("rc", "groups", "queries", "rows",
                                                                                     "features", "secs")})
    rep["R0"] = r0
    # 6. G4: ranker_v4b vs R0 on the feats_A rows
    here = os.path.dirname(os.path.abspath(D.__file__))
    v4b_pkl = os.path.join(roots["K0"], "out", "snap", "v4b", "ranker_v4b.pkl")
    g4p = D.run_step(run, "g4", [py, os.path.join(here, "g4.py"), "--model", f"v4b={v4b_pkl}@{feats_A}",
                                 "--model", f"R0={os.path.join(D.OUT, 'ranker_R0.pkl')}@{feats_A}", "--ref", "v4b",
                                 "--only", v4b, "--out", os.path.join(D.OUT, "g4.json")],
                     env=F.fe_env(feats_A), timeout=T["g4"], check=False)
    g4 = D.read_json(os.path.join(D.OUT, "g4.json")) if os.path.isfile(os.path.join(D.OUT, "g4.json")) else {}
    pr = (g4.get("pairs") or {}).get("R0") or {}
    run.gate("G4", g4p.rc == 0 and pr.get("d_mrr") is not None and abs(pr["d_mrr"]) <= cfg["g4"]["dmrr"]
             and pr.get("top1_agree", 0) >= cfg["g4"]["top1"], rc=g4p.rc, d_mrr=pr.get("d_mrr"),
             top1_agree=pr.get("top1_agree"), mrr_v4b=((g4.get("models") or {}).get("v4b") or {}).get("mrr"),
             mrr_R0=((g4.get("models") or {}).get("R0") or {}).get("mrr"), tol=cfg["g4"])
    # 7. G3: evalfe
    sampler.reset()
    fn_names = ",".join(f"fragnet:{n}" for n in F.npz_names(F.fam_files(feats_A, "fragnet")[0]))   # eval_sim1x.sh:10–12
    ev = {}
    ev["v1_all4_b3"] = F.evalfe(run, "v1_all4_b3", F.FAMS_V4, v4, feats_A, T["evalfe_base"])
    ev["v1_all5_b3"] = F.evalfe(run, "v1_all5_b3", F.FAMS_V4B, f"{v4},{fn_names}", feats_A, T["evalfe"])
    ev["v4b_A"] = F.evalfe(run, "v4b_A", F.FAMS_V4B, v4b, feats_A, T["evalfe"])
    ev["v4b_O"] = F.evalfe(run, "v4b_O", F.FAMS_V4B, v4b, fv_O, T["evalfe"])
    sampler_ev = sampler.snapshot()
    sampler.close()
    g3 = {t: F.g3_ref(ev[t], cfg["g3_ref"][t], cfg["g3_tol"]) for t in ("v1_all4_b3", "v1_all5_b3")}
    refs_k0 = {}                                              # the embedded references = ahmed's records in the snapshot
    for t in cfg["g3_ref"]:
        js = D.read_json(os.path.join(roots["K0"], "out", "snap", "tc", "v1fe_sim1x", "eval", f"{t}.json"))
        row = next(r for r in js["table"] if r["fold"] == "all" and r["regime"] == "ALL")
        refs_k0[t] = dict(base=row["base"], new=row["new"])
    ev_dir = os.path.join(D.OUT, "eval")
    pr_OA = (F.paired(os.path.join(ev_dir, "v4b_A_rr.parquet"), os.path.join(ev_dir, "v4b_O_rr.parquet"))
             if ev["v4b_A"]["ok"] and ev["v4b_O"]["ok"] else None)
    same5 = (F.paired(os.path.join(ev_dir, "v1_all5_b3_rr.parquet"), os.path.join(ev_dir, "v4b_A_rr.parquet"))
             if ev["v1_all5_b3"]["ok"] and ev["v4b_A"]["ok"] else None)
    run.gate("G3_ref", all(v["ok"] for v in g3.values()) and refs_k0 == cfg["g3_ref"],
             **{t: {k: v["got"] for k, v in g3[t]["checks"].items()} for t in g3}, tol=cfg["g3_tol"],
             refs_match_snapshot=refs_k0 == cfg["g3_ref"])
    run.gate("G3_O_minus_A", bool(pr_OA and pr_OA["same_groups"] and pr_OA["d"] >= cfg["g3_paired_min"]),
             d=(pr_OA or {}).get("d"), n=(pr_OA or {}).get("n"), min=cfg["g3_paired_min"],
             mrr_A=(pr_OA or {}).get("mrr_a"), mrr_O=(pr_OA or {}).get("mrr_b"))
    F.write("g3.json", dict(runs=ev, ref=g3, refs_snapshot=refs_k0, v4b_O_minus_A=pr_OA, v4b_A_vs_v1_all5_b3=same5,
                            sampler=sampler_ev,
                            note="v4b_A uses the same 66 features as v1_all5_b3 (V4 + the 14 fragnet names): "
                                 "v4b_A_vs_v1_all5_b3 shows the run-to-run noise of evalfe"))
    rep.update(G3=dict(ref=g3, v4b_O_minus_A=pr_OA, v4b_A_vs_v1_all5_b3=same5), G4=g4.get("pairs"),
               evalfe={k: {x: v.get(x) for x in ("rc", "secs", "all", "groups", "new_feats")} for k, v in ev.items()})
    F.write("k8a_report.json", rep)
    gates = ("assembly", "G2_sum", "meta_all", "GR_d", "feats_A", "feats_O", "feats_O_rows", "R0", "G4", "G3_ref",
             "G3_O_minus_A")
    return "PASS" if all(run.gates[g]["ok"] for g in gates) else "FAIL"
