"""c12-R dview (docs/c12r-runbook.md §3.8; deviation 9): the model view of slot 2 (D) of the sim1x contexts, recomputed
with ahmed's own path V1FE.context -> model_views (v1engine.py:87–117), instead of ctx_addmodel.py (it imports the
unpublished engine_v6/simulate.py and writes slot 3, which model_views.py does not read).

  check     — recompute slot 2 with a checkpoint (D) and compare with the stored z_s[2] / z_m[2] (gates GV, GV-probe):
              max |dz| <= 2 ulp of fp16 at the reference value; with --out_ctx the recomputed files are written too (GV2:
              model_views of them = model_views of the stored files);
  recompute — write each ctx file (same basename) with slot 2 = the new checkpoint (D') into --out_ctx, mtime - 120 s.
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


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "recompute"], required=True)
    ap.add_argument("--rows", required=True, help="FE_SIM prefix (…/rows)")
    ap.add_argument("--ctx", required=True, help="directory with ctx_s<shard>_cNNN.pkl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--files_per_shard", type=int, default=0, help="check: first n files of each shard (0 = all)")
    ap.add_argument("--expect_meta", type=int, default=0)
    ap.add_argument("--out_ctx", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args(argv)
    assert 0 <= a.part < a.nparts, (a.part, a.nparts)
    assert a.mode == "check" or a.out_ctx, "recompute needs --out_ctx"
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
    files = sorted(glob.glob(os.path.join(a.ctx, "ctx_s*_c[0-9][0-9][0-9].pkl")))
    if a.mode == "check" and a.files_per_shard:
        by = {}
        for f in files:
            by.setdefault(re.search(r"ctx_s(\d+)_c", os.path.basename(f)).group(1), []).append(f)
        files = [f for s in sorted(by) for f in by[s][:a.files_per_shard]]
    files = files[a.part::a.nparts]
    if a.out_ctx:
        os.makedirs(a.out_ctx, exist_ok=True)
    stat = dict(files=len(files), queries=0, max_abs_dz=0.0, max_abs_z=0.0, n_over_2ulp=0, max_abs_del=0.0,
                n_items_s=0, n_items_m=0, recipe=bank.describe(), device=a.device, part=a.part, nparts=a.nparts,
                threads=torch.get_num_threads(), file_names=[os.path.basename(f) for f in files])
    for fn in files:
        with open(fn, "rb") as f:
            recs = pickle.load(f)
        for rec in recs:
            q = qidx_of[(int(rec["shard"]), int(rec["gid"]))]
            prep = res.prepare(cx.spectra(q))
            items_s, items_m = v1engine.v6_items(prep)
            zs, es = bank.logits_el_each(items_s)
            zm, em = bank.logits_el_each(items_m)
            stat["queries"] += 1; stat["n_items_s"] += len(items_s); stat["n_items_m"] += len(items_m)
            if a.mode == "check":
                for new, old in ((zs[0], rec["z_s"][2]), (zm[0], rec["z_m"][2])):
                    assert new.shape == old.shape, (new.shape, old.shape)
                    if new.size == 0:
                        continue
                    d = np.abs(new.astype(np.float32) - old.astype(np.float32))
                    tol = 2.0 * np.spacing(np.abs(old).astype(np.float16)).astype(np.float32)
                    stat["max_abs_dz"] = max(stat["max_abs_dz"], float(d.max()))
                    stat["max_abs_z"] = max(stat["max_abs_z"], float(np.abs(old).max()))
                    stat["n_over_2ulp"] += int((d > tol).sum())
                for new, old in ((es[0], rec["el_s"][2]), (em[0], rec["el_m"][2])):
                    if new.size:
                        stat["max_abs_del"] = max(stat["max_abs_del"], float(np.abs(new - old).max()))
            if a.out_ctx:
                z_s = np.array(rec["z_s"], copy=True); z_s[2] = zs[0]
                el_s = np.array(rec["el_s"], copy=True); el_s[2] = es[0]
                z_m = np.array(rec["z_m"], copy=True); z_m[2] = zm[0]
                el_m = np.array(rec["el_m"], copy=True); el_m[2] = em[0]
                rec.update(z_s=z_s.astype(np.float32), el_s=el_s.astype(np.float32), z_m=z_m.astype(np.float32),
                           el_m=el_m.astype(np.float32))
        if a.out_ctx:
            dst = os.path.join(a.out_ctx, os.path.basename(fn))
            with open(dst, "wb") as f:
                pickle.dump(recs, f, protocol=5)
            t = time.time() - 120
            os.utime(dst, (t, t))
        print(f"[dview] {os.path.basename(fn)}: {len(recs)} queries, max|dz| {stat['max_abs_dz']:.4g}, "
              f"over 2ulp {stat['n_over_2ulp']} ({time.time() - t0:.0f}s)", flush=True)
    stat["n_meta"] = int(len(meta))
    stat["secs"] = round(time.time() - t0, 1)
    stat["ok"] = bool(a.mode != "check" or (stat["queries"] > 0 and stat["n_over_2ulp"] == 0))
    with open(a.out, "w") as f:
        json.dump(stat, f, indent=1, sort_keys=True, default=str)
    print("[dview] done", json.dumps({k: v for k, v in stat.items() if k != "recipe"}, default=str), flush=True)
    return stat


if __name__ == "__main__":
    main()
