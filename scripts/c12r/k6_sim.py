"""k6 casmi-c12r-sim-s{K}: sim1x simulation, N shards of 6 per kernel, D = ahmed's fe_D (docs/c12r-runbook.md §3.7).

Command per shard = launch_sim1x.sh:4–9 with our output paths (out/sim1x/rows, out/sim1x/ctx), P-E1DET, PYTHONHASHSEED=0;
processes 15 s apart, process i on GPU i mod 2 (CPU variant: P-CPU, C12R_DEVICE=cpu, deviation 7). A resumed kernel
(-r) first copies every COMMITTED part of the interrupted output (npz + part meta + ctx pkl whose sids are in
done_sids.txt; a part cut by the timeout is dropped and recomputed), done_sids.txt up to its last complete line, and
checks ctx = parts.
Gates G2 per shard: init lines and the full shard size, 'done shard', ctx-pkl = parts; queries of shards 3 / 4 against
ahmed's logs (2 607 / 2 595, ±0.5%). The sums (15 701 / 11 086 / 1 204 705) are checked in k8.
"""
from __future__ import annotations

import glob
import os
import time

import c12r_driver as D
import simlane


def done_count(odir: str, shard: int) -> int:
    """sids the resumed simulate_v1ctx.py will report as done (part metas ∪ done_sids.txt, :151–156)."""
    done = set()
    f = os.path.join(odir, f"rows_{shard}_done_sids.txt")
    if os.path.isfile(f):
        done |= {int(x) for x in open(f).read().split()}
    parts = sorted(glob.glob(os.path.join(odir, f"rows_{shard}_p[0-9][0-9][0-9]_meta.parquet")))
    if parts:
        import pandas as pd
        for p in parts:
            done |= set(int(x) for x in pd.read_parquet(p, columns=["sid"]).sid.tolist())
    return len(done)


def done_lines(src: str, shard: int) -> str:
    """done_sids.txt up to its last complete line (an append cut by SIGTERM must not mark a truncated sid as done)."""
    f = os.path.join(src, f"rows_{shard}_done_sids.txt")
    if not os.path.isfile(f):
        return ""
    with open(f) as fh:
        txt = fh.read()
    return txt[:txt.rfind("\n") + 1]


def committed_parts(src: str, shard: int) -> tuple[list, list]:
    """Parts of an interrupted shard that simulate_v1ctx.py committed completely. commit() (:161–170) writes the npz, the
    part meta, the ctx pkl and only then appends the part's sids to done_sids.txt; a SIGTERM (timeout) can land between
    them. A part is kept iff its npz, meta and ctx exist and every sid of its meta is in done_sids.txt; otherwise all
    three files are dropped (its sids are not done, so the resumed run recomputes them with their contexts).
    -> (kept [(npz, meta, ctx)], dropped [part names])."""
    import pandas as pd
    done = {int(x) for x in done_lines(src, shard).split()}
    kept, dropped = [], []
    for npz in sorted(glob.glob(os.path.join(src, f"rows_{shard}_p[0-9][0-9][0-9].npz"))):
        stem = npz[:-len(".npz")]
        meta, ctx = stem + "_meta.parquet", os.path.join(src, "ctx", f"ctx_s{shard}_c{stem[-3:]}.pkl")
        ok = os.path.isfile(meta) and os.path.isfile(ctx)
        if ok:
            try:
                ok = set(int(x) for x in pd.read_parquet(meta, columns=["sid"]).sid.tolist()) <= done
            except Exception:                                # noqa: BLE001 (a truncated meta = not committed)
                ok = False
        (kept.append((npz, meta, ctx)) if ok else dropped.append(os.path.basename(stem)))
    return kept, dropped


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.install_rdkit(roots["RDK"])
    D.layout(run, roots, cfg["layout"])
    cpu = cfg["device"] == "cpu"
    shards = simlane.shard_sids(os.path.join(D.R, "work", "split.parquet"), cfg["folds"], 6)
    sizes = [int(len(s)) for s in shards]
    run.gate("shard_sizes", sizes == cfg["shard_sizes"], got=sizes, expect=cfg["shard_sizes"])
    O = os.path.join(D.OUT, "sim1x")
    os.makedirs(os.path.join(O, "ctx"), exist_ok=True)
    pre = {}
    if cfg.get("resume_from"):
        src = os.path.join(roots["K6PREV"], "out", "sim1x")
        for s in cfg["shards"]:
            kept, dropped = committed_parts(src, s)
            for trio in kept:
                for f in trio:
                    D.copy_hashed(f, os.path.join(O, os.path.relpath(f, src)))
            if os.path.isfile(os.path.join(src, f"rows_{s}_done_sids.txt")):
                with open(os.path.join(O, f"rows_{s}_done_sids.txt"), "w") as fh:
                    fh.write(done_lines(src, s))
            if dropped:
                run.note(f"resume shard {s}: dropped uncommitted part(s) {dropped} (recomputed)")
            o = simlane.outputs(O, s)
            if o["parts"] != o["ctx"]:
                raise D.C12RFail(f"RESUME FAIL shard {s}: {o['parts']} parts but {o['ctx']} ctx files")
            pre[s] = dict(parts=o["parts"], done=done_count(O, s), dropped=dropped)
            D.log(f"resume shard {s}: {pre[s]}")
    budget = cfg["budget_h"] * 3600 - (time.time() - D.T0)
    specs = [dict(name=f"sim_s{s}", odir=O, gpu=None if cpu else i % 2, shard=s, nshard=6, cpu=cpu, timeout=budget)
             for i, s in enumerate(cfg["shards"])]
    run.manifest["devices"] = {sp["name"]: ("cpu" if cpu else f"cuda:{sp['gpu']}") for sp in specs}
    sampler = D.Sampler()
    procs = simlane.launch(run, specs)
    for p in procs:
        p.wait()
    sampler.close()
    rep = dict(shards={}, sampler=sampler.snapshot(), device=cfg["device"])
    partial = False
    for s, sp, p in zip(cfg["shards"], specs, procs):
        pr = simlane.parse(p.lines)
        out = simlane.outputs(O, s)
        ini = simlane.check_init(pr, cfg["sim_expect"], structures=sizes[s], done=pre.get(s, {}).get("done", 0), shard=s)
        row = dict(rc=p.rc, timed_out=p.timed_out, init=ini, done=pr["done"], progress_last=(pr["progress"] or [None])[-1],
                   outputs=out, resumed_from=pre.get(s))
        ref = cfg["shard_queries_ref"].get(str(s))
        q = out.get("queries")
        row["queries_ref"] = ref
        row["queries_ok"] = ref is None or (q is not None and abs(q - ref) <= 0.005 * ref)
        row["ok"] = bool(p.rc == 0 and pr["done"] and ini["ok"] and out["parts"] == out["ctx"] and out["merged"]
                         and row["queries_ok"])
        partial |= bool(p.timed_out)
        rep["shards"][str(s)] = row
        run.gate(f"G2_shard{s}", row["ok"], rc=p.rc, timed_out=p.timed_out, init_ok=ini["ok"], parts=out["parts"],
                 ctx=out["ctx"], queries=q, queries_ref=ref, has_truth=out.get("has_truth"),
                 rows_truth_groups=out.get("rows_truth_groups"))
    D.write_json(os.path.join(D.OUT, "shard_report.json"), rep)
    ok = run.gates["shard_sizes"]["ok"] and all(r["ok"] for r in rep["shards"].values())
    if partial and not ok:
        run.note("simulation interrupted by the time budget: resume with a -r kernel (copies parts + ctx)")
        return "PARTIAL"
    return "PASS" if ok else "FAIL"
