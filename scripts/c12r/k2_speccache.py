"""k2 casmi-c12r-speccache (docs/c12r-runbook.md §3.3): train structures, spectrum cache, split and evaluation sets
rebuilt by ahmed's public scripts (cwd = R), then compared with SC / POOL / TC (gates GS). CPU, no internet.

  01_build_train_structs.py -> GS(a) train_structs = POOL by content (else the fallback path: POOL train_structs and
  fp_bits, 04 with P-SPLIT, deviation 11) -> 03_build_spec_cache.py -> 04_make_split.py -> np_split.py (P-ROOT-NS)
  -> evalsets.py (P-ROOT-ES) -> comparisons -> out/data/ (every downstream kernel takes these files).
"""
from __future__ import annotations

import os
import re
import shutil
import sys

import c12r_driver as D
import c12r_patch
import speccache_cmp as SC


def find_in(root: str, name: str) -> str | None:
    hits = []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        if name in fn:
            hits.append(os.path.join(dp, name))
    return sorted(hits, key=len)[0] if hits else None


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    E = cfg["expect"]
    py = sys.executable
    W = os.path.join(D.R, "work")
    k0 = lambda *p: os.path.join(roots["K0"], "out", "snap", *p)
    # SC (live dataset): its files must still be the pinned ones (scripts/ahmed_speccache_sha.json)
    if not cfg["pins_sc"]:
        raise D.C12RFail("PIN FAIL: no casmi26-spec-cache pins (scripts/ahmed_speccache_sha.json; draft build)")
    sc_bad = {}
    for rel, v in sorted(cfg["pins_sc"].items()):
        p = os.path.join(roots["SC"], rel)
        got = D.sha256_file(p) if os.path.isfile(p) else None
        if got != v["sha256"]:
            sc_bad[rel] = got
    run.gate("sc_pins", not sc_bad, n=len(cfg["pins_sc"]), bad=sc_bad)
    if sc_bad:
        raise D.C12RFail(f"PIN FAIL casmi26-spec-cache changed: {sorted(sc_bad)[:5]}")
    # 1. train structures (RDKit)
    p01 = D.run_step(run, "s01_train_structs", [py, "scripts/01_build_train_structs.py"], timeout=cfg["timeouts"]["s01"])
    ga = SC.compare(os.path.join(W, "train_structs.parquet"), k0("pool", "train_structs.parquet"))
    fallback = not ga["equal"]
    run.gate("GS_a_train_structs", ga["equal"], fallback=fallback, **{k: v for k, v in ga.items() if k != "equal"})
    if fallback:
        run.note("GS(a) failed: fallback path (deviation 11): train_structs.parquet and fp_bits.npy from POOL (K0), "
                 "04_make_split.py with P-SPLIT")
        os.replace(os.path.join(W, "train_structs.parquet"), os.path.join(W, "train_structs.ours.parquet"))
        shutil.copyfile(k0("pool", "train_structs.parquet"), os.path.join(W, "train_structs.parquet"))
        run.manifest["patches"].append(c12r_patch.patch_file(os.path.join(D.R, "scripts", "04_make_split.py"),
                                                             dict(cfg["patches"]["split_fallback"],
                                                                  variant="split_fallback"), D.log))
        shutil.copyfile(k0("pool", "fp_bits.npy"), os.path.join(W, "fp_bits.npy"))
    # 2. spectrum cache, split, evaluation sets
    p03 = D.run_step(run, "s03_spec_cache", [py, "scripts/03_build_spec_cache.py"], timeout=cfg["timeouts"]["s03"])
    D.run_step(run, "s04_split", [py, "scripts/04_make_split.py"], timeout=cfg["timeouts"]["s04"])
    pns = D.run_step(run, "s05_np_split", [py, "work/analysis/fpnet_v2/np_split.py"], timeout=cfg["timeouts"]["s05"])
    D.run_step(run, "s06_evalsets", [py, "work/analysis/fpnet_v2/evalsets.py"], timeout=cfg["timeouts"]["s06"])
    # 3. products -> out/data first (a comparison error must not lose the built files; every downstream kernel takes
    #    these under the pins, after GS)
    built = {n: os.path.join(W, n) for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet",
                                             "split.parquet", "train_structs.parquet", "fp_bits.npy", "train_fp_raw.npy")}
    built["np_split.parquet"] = os.path.join(W, "analysis", "fpnet_v2", "np_split.parquet")
    built["evalq.parquet"] = os.path.join(W, "analysis", "fpnet_v2", "evalq.parquet")
    for n, p in built.items():
        if os.path.isfile(p):
            D.copy_hashed(p, os.path.join(D.OUT, "data", n))
    # 4. comparisons
    rep = {"fallback": fallback, "GS_a": ga}
    rep["GS_b"] = SC.compare(built["fp_bits.npy"], k0("pool", "fp_bits.npy"))
    for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet", "split.parquet"):
        rep[n] = SC.compare(built[n], find_in(roots["SC"], n) or os.path.join(roots["SC"], n))
    for n in ("np_split.parquet", "evalq.parquet"):
        rep[n] = SC.compare(built[n], k0("tc", "fpnet_v2", n))
    run.gate("GS_b_fp_bits", rep["GS_b"]["equal"], fallback=fallback)
    run.gate("GS_c_npy", all(rep[n]["equal"] for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy")),
             **{n: rep[n].get("equal") for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy")})
    run.gate("GS_d_meta_split", all(rep[n]["equal"] for n in ("spec_meta.parquet", "split.parquet")),
             **{n: {k: rep[n].get(k) for k in ("equal", "pandas_equal", "sha_equal", "schema_equal", "schema_diff", "diff_columns")}
                for n in ("spec_meta.parquet", "split.parquet")})
    run.gate("GS_e_np_split_evalq", all(rep[n]["equal"] for n in ("np_split.parquet", "evalq.parquet")),
             **{n: {k: rep[n].get(k) for k in ("equal", "pandas_equal", "sha_equal", "schema_equal", "schema_diff", "diff_columns")}
                for n in ("np_split.parquet", "evalq.parquet")})
    # 5. counters
    import pandas as pd
    m = None
    for ln in p03.lines:
        m = re.search(r"spectra (\d+) peaks (\d+) sid<0: (\d+) nm nan: (\d+)", ln) or m
    cnt = dict(spectra=int(m.group(1)) if m else None, peaks=int(m.group(2)) if m else None,
               sid_neg=int(m.group(3)) if m else None, nm_nan=int(m.group(4)) if m else None)
    cnt["structures"] = int(len(pd.read_parquet(built["train_structs.parquet"], columns=["sid"])))
    folds = pd.read_parquet(built["split.parquet"], columns=["fold"]).fold.value_counts().to_dict()
    cnt["folds"] = {k: int(v) for k, v in sorted(folds.items())}
    q = pd.read_parquet(built["evalq.parquet"], columns=["qset", "level"])
    cnt["evalq"] = {f"{a}_{b}": int(v) for (a, b), v in q.groupby(["qset", "level"]).size().items()}
    cnt["evalq_total"] = int(len(q))
    nps = pd.read_parquet(built["np_split.parquet"], columns=["split"]).split.value_counts().to_dict()
    cnt["np_split"] = {k: int(v) for k, v in sorted(nps.items())}
    cnt["s01_lines"] = [ln for ln in p01.lines if ln.startswith(("spectra", "unique", "keys", "formula"))]
    cnt["np_split_lines"] = [ln for ln in pns.lines if ln.startswith(("np structures", "split sizes"))]
    ok_cnt = (cnt["spectra"] == E["spectra"] and cnt["peaks"] == E["peaks"] and cnt["nm_nan"] == E["nm_nan"]
              and cnt["structures"] == E["structures"] and all(cnt["folds"].get(k) == v for k, v in E["folds"].items())
              and cnt["evalq_total"] == E["evalq_total"] and cnt["np_split"] == E["np_split"])
    cnt["evalq_expect_report_only"] = E["evalq"]             # per-set counts: report (content = TC is gate GS(e))
    run.gate("GS_f_counters", ok_cnt, got=cnt, expect=E)
    rep["counters"] = cnt
    rep["sc_readme_sha"] = {}
    rd = find_in(roots["SC"], "README.md")
    if rd:
        ref = SC.readme_shas(rd)
        rep["sc_readme_sha"] = {n: dict(readme=ref.get(n), ours=D.sha256_file(p), equal=ref.get(n) == D.sha256_file(p))
                                for n, p in built.items() if n in ref and os.path.isfile(p)}
    D.write_json(os.path.join(D.OUT, "speccache_report.json"), rep)
    need =["GS_b_fp_bits", "GS_c_npy", "GS_d_meta_split", "GS_e_np_split_evalq", "GS_f_counters", "sc_pins"]
    ok = all(run.gates[g]["ok"] for g in need)
    run.gate("GS", ok, path="fallback" if fallback else "main")
    return "PASS" if ok else "FAIL"
