"""c12-R dview (docs/c12r-runbook.md §3.8; deviation 9): the model view of slot 2 (D) of the sim1x contexts, recomputed
with ahmed's own path V1FE.context -> model_views (v1engine.py:87–117), instead of ctx_addmodel.py (it imports the
unpublished engine_v6/simulate.py and writes slot 3, which model_views.py does not read).

  check     — recompute slot 2 with a checkpoint (D) and compare with the stored z_s[2] / z_m[2] (gates GV, GV-probe):
              |dz| <= 2 ulp of fp16 at max(|z|, 1) (amended 29.10 after k7 v1, gv_compare; the old rule — 2 ulp at |z| —
              is still counted as n_over_2ulp; per-file counts in per_file); with --out_ctx the recomputed files are
              written too (GV2: model_views of them = model_views of the stored files);
  recompute — write each ctx file (same basename) with slot 2 = the new checkpoint (D') into --out_ctx, mtime - 120 s;
              the same comparison with the stored slot 2 (D) is reported (how far D' is from D under the GV rule);
              with --skip_existing a file already in --out_ctx is not recomputed (resumed k7: files are written as
              .part and renamed, so an existing file is complete);
  passthrough — no model: write each ctx file through the same writer with the STORED slot 2 (gate GV2 of k7: the writer
              and build_feats on rewritten files are faithful, independent of numeric drift of the logits between CPU
              hosts; review 28.10). Imports no code of ahmed.
--device follows the simulation (k6): cuda (fp16 autocast, as simulate_v1ctx.py:29–31) or cpu (fp32, P-CPU, deviation
7); torch threads = OMP_NUM_THREADS as simulate_v1ctx.py:134. --part / --nparts split the (sorted) files between
processes (k7 runs two).

Run as a subprocess, cwd = R, C12R_ROOT = R, CUDA_VISIBLE_DEVICES set by the driver. Import order matters: FE_SIM first
(ctxlib reads it at import), then simulate_v1ctx as a module (it puts the v1 casmi first on sys.path and patches the
autocast dtype), only then ctxlib / v1engine. Resources are built as in the simulation (resources_from_engine), not with
ctxlib.Resources() (v6 Library signature). Logits with ModelBank.logits_el_each defaults (bs 64), as V1FE.model_views.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time

GV_FLOOR = 1.0          # GV: the fp16 ulp is taken at max(|z|, GV_FLOOR) — 2 ulp at 1.0 = 1.95e-3 for |z| < 1
GV_WORST = 8            # elements with the largest |dz| kept in the report
FP16_CLIP = 32768.0     # |z| is clipped here before the fp16 cast (the spacing of fp16 65504 is inf)
GV_SUM = ("n_elements", "n_over_2ulp", "n_over_tol", "n_dz_nonzero", "n_nonfinite")
GV_MAX = ("max_abs_dz", "max_abs_z", "max_ratio_tol", "max_abs_z_over_2ulp")


def gv_stat() -> dict:
    """Empty GV counters (gv_compare, gv_fold)."""
    return dict({k: 0 for k in GV_SUM}, **{k: 0.0 for k in GV_MAX}, worst=[])


def gv_compare(new, old, stat: dict) -> None:
    """GV of one logit array (docs/c12r-runbook.md §3.8, amended 29.10, §9.5): |dz| <= 2 ulp of fp16 at max(|z_old|, 1)
    -> n_over_tol (the gate). The rule before the amendment — 2 ulp of fp16 at |z_old| — is still counted (n_over_2ulp)
    with the largest |z_old| among its violations: near z = 0 its tolerance falls to the fp16 subnormal spacing (6e-8),
    while fp32 logits recomputed on another CPU type differ by summation order in absolute terms (k7 v1: shards 0–3
    bit-identical, the k6 shards 4–5 from another host type: max |dz| 6.1e-5, 528 elements over the old rule, no
    model_views rank changed). A wrong checkpoint or a wrong preprocessing moves logits by O(0.1–10), far above either
    tolerance. Non-finite values: the same NaN / inf on both sides counts as reproduced (n_nonfinite, report); a
    finite / non-finite mismatch is |dz| = inf, over both tolerances."""
    import numpy as np
    n, o = new.astype(np.float32), old.astype(np.float32)
    fin = np.isfinite(n) & np.isfinite(o)
    same = (n == o) | (np.isnan(n) & np.isnan(o))
    with np.errstate(invalid="ignore"):                     # inf - inf: replaced below
        d = np.where(fin, np.abs(n - o), np.where(same, np.float32(0), np.float32(np.inf)))
    a = np.where(np.isfinite(o), np.abs(o), np.float32(0))
    strict = 2.0 * np.spacing(np.minimum(a, FP16_CLIP).astype(np.float16)).astype(np.float32)
    tol = 2.0 * np.spacing(np.clip(a, GV_FLOOR, FP16_CLIP).astype(np.float16)).astype(np.float32)
    over = d > strict
    stat["n_elements"] += int(d.size)
    stat["n_nonfinite"] += int((~fin).sum())
    stat["max_abs_dz"] = max(stat["max_abs_dz"], float(d.max()))
    stat["max_abs_z"] = max(stat["max_abs_z"], float(a.max()))
    stat["n_over_2ulp"] += int(over.sum())
    stat["n_over_tol"] += int((d > tol).sum())
    stat["n_dz_nonzero"] += int((d > 0).sum())
    stat["max_ratio_tol"] = max(stat["max_ratio_tol"], float((d / tol).max()))
    if over.any():
        stat["max_abs_z_over_2ulp"] = max(stat["max_abs_z_over_2ulp"], float(a[over].max()))
    top = np.argsort(d, axis=None)[::-1][:GV_WORST]
    stat["worst"] = sorted(stat["worst"] + [[float(a.flat[i]), float(d.flat[i])] for i in top],
                           key=lambda w: -w[1])[:GV_WORST]


def gv_fold(stat: dict, part: dict) -> None:
    """Adds the GV counters of `part` (one file) to `stat`."""
    for k in GV_SUM:
        stat[k] += part[k]
    for k in GV_MAX:
        stat[k] = max(stat[k], part[k])
    stat["worst"] = sorted(stat["worst"] + part["worst"], key=lambda w: -w[1])[:GV_WORST]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "recompute", "passthrough"], required=True)
    ap.add_argument("--rows", required=True, help="FE_SIM prefix (…/rows)")
    ap.add_argument("--ctx", required=True, help="directory with ctx_s<shard>_cNNN.pkl")
    ap.add_argument("--model", default="", help="checkpoint (check / recompute)")
    ap.add_argument("--files_per_shard", type=int, default=0,
                    help="check / passthrough: first n files of each shard (0 = all)")
    ap.add_argument("--skip_existing", action="store_true", help="recompute: keep files already in --out_ctx")
    ap.add_argument("--expect_meta", type=int, default=0)
    ap.add_argument("--out_ctx", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args(argv)
    assert 0 <= a.part < a.nparts, (a.part, a.nparts)
    assert a.mode == "check" or a.out_ctx, "recompute / passthrough need --out_ctx"
    assert a.mode == "passthrough" or a.model, "check / recompute need --model"
    if a.mode == "passthrough":
        return passthrough(a)
    root = os.environ["C12R_ROOT"]
    os.environ["FE_SIM"] = a.rows
    os.chdir(root)
    sys.path.insert(0, os.path.join(root, "work", "analysis", "fe_v4"))
    import numpy as np
    import simulate_v1ctx as S                               # noqa: E402 (side effects: v1 casmi, autocast patch)
    import torch                                             # noqa: E402
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))   # as simulate_v1ctx.py:134
    import ctxlib                                            # noqa: E402
    import v1engine                                          # noqa: E402
    from casmi import fpnet6                                 # noqa: E402
    from casmi.engine import EngineCfg                       # noqa: E402
    from casmi.library import Library                        # noqa: E402
    from casmi.pool import Pool                              # noqa: E402
    assert "v1fe" in os.path.abspath(sys.modules["casmi"].__file__), sys.modules["casmi"].__file__
    t0 = time.time()
    L = Library("work"); P = Pool("work")
    cx = S.Ctx(L, P)
    res = ctxlib.Resources.__new__(ctxlib.Resources)
    res.cfg = EngineCfg(); res.cache = {}
    meta = ctxlib.load_meta_all()
    if a.expect_meta:
        assert len(meta) == a.expect_meta, (len(meta), a.expect_meta)
    qidx_of = {(int(s), int(g)): np.asarray(q, np.int64) for s, g, q in zip(meta["shard"].values, meta["gid"].values,
                                                                            meta["qidx"].values)}
    bank = fpnet6.ModelBank([a.model], device=a.device)
    files = select_files(a)
    skipped = []
    if a.out_ctx:
        os.makedirs(a.out_ctx, exist_ok=True)
        if a.mode == "recompute" and a.skip_existing:
            skipped = [f for f in files if os.path.isfile(os.path.join(a.out_ctx, os.path.basename(f)))]
            files = [f for f in files if f not in skipped]
    stat = dict(gv_stat(), files=len(files), queries=0, tol_rule=f"2 ulp fp16 at max(|z|, {GV_FLOOR})", per_file=[],
                max_abs_del=0.0, n_items_s=0, n_items_m=0, recipe=bank.describe(), device=a.device, part=a.part,
                nparts=a.nparts, threads=torch.get_num_threads(), file_names=[os.path.basename(f) for f in files],
                skipped=len(skipped), skipped_names=[os.path.basename(f) for f in skipped], mode=a.mode)
    for fn in files:
        with open(fn, "rb") as f:
            recs = pickle.load(f)
        fst = gv_stat()                          # check: GV of this file; recompute: the new slot vs the stored D (report)
        for rec in recs:
            q = qidx_of[(int(rec["shard"]), int(rec["gid"]))]
            prep = res.prepare(cx.spectra(q))
            items_s, items_m = v1engine.v6_items(prep)
            zs, es = bank.logits_el_each(items_s)
            zm, em = bank.logits_el_each(items_m)
            stat["queries"] += 1; stat["n_items_s"] += len(items_s); stat["n_items_m"] += len(items_m)
            for new, old in ((zs[0], rec["z_s"][2]), (zm[0], rec["z_m"][2])):
                if a.mode == "check":
                    assert new.shape == old.shape, (new.shape, old.shape)
                if new.size and new.shape == old.shape:
                    gv_compare(new, old, fst)
            if a.mode == "check":
                for new, old in ((es[0], rec["el_s"][2]), (em[0], rec["el_m"][2])):
                    if new.size:
                        stat["max_abs_del"] = max(stat["max_abs_del"], float(np.abs(new - old).max()))
            if a.out_ctx:
                put_slot2(rec, zs[0], es[0], zm[0], em[0])
        if a.out_ctx:
            write_ctx(recs, os.path.join(a.out_ctx, os.path.basename(fn)))
        gv_fold(stat, fst)
        stat["per_file"].append(dict({k: fst[k] for k in GV_SUM + ("max_abs_dz", "max_abs_z")},
                                     file=os.path.basename(fn), queries=len(recs)))
        print(f"[dview] {os.path.basename(fn)}: {len(recs)} queries, max|dz| {fst['max_abs_dz']:.4g} (file) / "
              f"{stat['max_abs_dz']:.4g}, over tol {stat['n_over_tol']}, over 2ulp at |z| {stat['n_over_2ulp']}, "
              f"non-identical {fst['n_dz_nonzero']} of {fst['n_elements']} ({time.time() - t0:.0f}s)", flush=True)
    stat["n_meta"] = int(len(meta))
    stat["secs"] = round(time.time() - t0, 1)
    stat["ok"] = bool(a.mode != "check" or (stat["queries"] > 0 and stat["n_over_tol"] == 0))
    with open(a.out, "w") as f:
        json.dump(stat, f, indent=1, sort_keys=True, default=str)
    print("[dview] done", json.dumps({k: v for k, v in stat.items() if k != "recipe"}, default=str), flush=True)
    return stat


def select_files(a) -> list:
    """Sorted ctx files of --ctx; check / passthrough with --files_per_shard: the first n of each shard; then this
    process's part (--part / --nparts, files[part::nparts])."""
    files = sorted(glob.glob(os.path.join(a.ctx, "ctx_s*_c[0-9][0-9][0-9].pkl")))
    if a.mode in ("check", "passthrough") and a.files_per_shard:
        by = {}
        for f in files:
            by.setdefault(re.search(r"ctx_s(\d+)_c", os.path.basename(f)).group(1), []).append(f)
        files = [f for s in sorted(by) for f in by[s][:a.files_per_shard]]
    return files[a.part::a.nparts]


def put_slot2(rec: dict, zs, es, zm, em) -> None:
    """Slot 2 (D) of z_s / el_s / z_m / el_m replaced (copies; float32 as V1FE.model_views, v1engine.py:87–95)."""
    import numpy as np
    z_s = np.array(rec["z_s"], copy=True); z_s[2] = zs
    el_s = np.array(rec["el_s"], copy=True); el_s[2] = es
    z_m = np.array(rec["z_m"], copy=True); z_m[2] = zm
    el_m = np.array(rec["el_m"], copy=True); el_m[2] = em
    rec.update(z_s=z_s.astype(np.float32), el_s=el_s.astype(np.float32), z_m=z_m.astype(np.float32),
               el_m=el_m.astype(np.float32))


def write_ctx(recs: list, dst: str) -> None:
    """ctx file as simulate_v1ctx.py:166–168 (pickle protocol 5), written as <dst>.part and renamed (an existing file is
    complete), mtime - 120 s (build_feats.py:69 skips files younger than 60 s)."""
    part = dst + ".part"
    with open(part, "wb") as f:
        pickle.dump(recs, f, protocol=5)
    os.replace(part, dst)
    t = time.time() - 120
    os.utime(dst, (t, t))


def passthrough(a) -> dict:
    """--mode passthrough: each selected ctx file rewritten by put_slot2 / write_ctx with its stored slot 2."""
    t0 = time.time()
    files = select_files(a)
    os.makedirs(a.out_ctx, exist_ok=True)
    stat = dict(files=len(files), queries=0, mode=a.mode, part=a.part, nparts=a.nparts,
                file_names=[os.path.basename(f) for f in files])
    for fn in files:
        with open(fn, "rb") as f:
            recs = pickle.load(f)
        for rec in recs:
            put_slot2(rec, rec["z_s"][2], rec["el_s"][2], rec["z_m"][2], rec["el_m"][2])
            stat["queries"] += 1
        write_ctx(recs, os.path.join(a.out_ctx, os.path.basename(fn)))
        print(f"[dview] passthrough {os.path.basename(fn)}: {len(recs)} queries ({time.time() - t0:.0f}s)", flush=True)
    stat["secs"] = round(time.time() - t0, 1)
    stat["ok"] = bool(stat["queries"] > 0)
    with open(a.out, "w") as f:
        json.dump(stat, f, indent=1, sort_keys=True, default=str)
    print("[dview] done", json.dumps({k: v for k, v in stat.items() if k != "file_names"}, default=str), flush=True)
    return stat


if __name__ == "__main__":
    main()
