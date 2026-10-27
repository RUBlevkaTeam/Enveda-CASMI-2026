"""c12-R simulation lane (docs/c12r-runbook.md §3.5 lane S, §3.7 k6): launching ahmed's simulate_v1ctx.py exactly as
launch_sim1x.sh:4–9 (threads 2, PYTHONIOENCODING, plus PYTHONHASHSEED=0 and CUDA_VISIBLE_DEVICES per process), parsing its
log, counting parts / ctx files and summarising the merged meta (G2 counters)."""
from __future__ import annotations

import glob
import os
import re
import sys
import time

import c12r_driver as D

SIM = "work/analysis/fe_v4/simulate_v1ctx.py"
THREADS = {"NUMBA_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
INIT_PREFIX = ("[Library]", "[Pool]", "[Engine]")
HEAD = re.compile(r"^\[sim1x\] shard (\d+): (\d+) structures, (\d+) done, seed (\d+)")
DONE = re.compile(r"^\[sim1x\] done shard (\d+): (\d+) new queries (\d+)s")
PROG = re.compile(r"^\s+shard (\d+): (\d+)/(\d+) structs, (\d+) queries, (\d+)s \(([\d.]+)s/q")


def shard_sids(split_path: str, folds, nshard: int = 6) -> list:
    """== simulate_v1ctx.py:145–147: np.sort(split.sid[split.fold.isin(folds)])[s::nshard]."""
    import numpy as np
    import pandas as pd
    sp = pd.read_parquet(split_path, columns=["sid", "fold"])
    sids = np.sort(sp[sp.fold.isin(list(folds))].sid.values)
    return [sids[s::nshard] for s in range(nshard)]


def sample_plan(shards: list, plan: list, seed: int) -> dict:
    """plan = [(name, shard, n)] drawn in order from one numpy default_rng(seed), without replacement within a shard
    (a later draw excludes the earlier ones). -> {name: sorted list of sids}."""
    import numpy as np
    rng = np.random.default_rng(seed)
    used: dict = {}
    out = {}
    for name, s, n in plan:
        pool = np.array([x for x in shards[s] if int(x) not in used.setdefault(s, set())])
        pick = np.sort(rng.choice(pool, n, replace=False))
        used[s] |= {int(x) for x in pick}
        out[name] = [int(x) for x in pick]
    return out


def env(gpu, cpu: bool = False) -> dict:
    e = dict(THREADS)
    if cpu:
        e.update(C12R_DEVICE="cpu", CUDA_VISIBLE_DEVICES="")
    else:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return e


def start(run, name: str, odir: str, gpu, *, sids=None, shard: int = 0, nshard: int = 1, part_every=None,
          cpu: bool = False, timeout=None) -> D.Proc:
    os.makedirs(odir, exist_ok=True)
    cmd = [sys.executable, SIM, "--out", os.path.join(odir, "rows"), "--ctx", os.path.join(odir, "ctx")]
    if sids is not None:
        cmd += ["--sids", ",".join(str(s) for s in sids), "--shard", "0", "--nshard", "1"]
    else:
        cmd += ["--shard", str(shard), "--nshard", str(nshard)]
    if part_every:
        cmd += ["--part_every", str(part_every)]
    return D.Proc(run, name, cmd, env=env(gpu, cpu), timeout=timeout)


def launch(run, specs: list, stagger: float = 15.0) -> list:
    """specs: [dict(name, odir, gpu, **start kwargs)] -> started Procs, 15 s apart (launch_sim1x.sh:11)."""
    procs = []
    for i, s in enumerate(specs):
        if i:
            time.sleep(stagger)
        s = dict(s)
        procs.append(start(run, s.pop("name"), s.pop("odir"), s.pop("gpu"), **s))
    return procs


def parse(lines) -> dict:
    out = dict(init=[], head=None, heads=[], done=None, progress=[])
    for ln in lines:
        if ln.startswith(INIT_PREFIX):
            out["init"].append(ln.split(" (")[0])
        m = HEAD.match(ln)
        if m:
            h = dict(shard=int(m.group(1)), structures=int(m.group(2)), done=int(m.group(3)), seed=int(m.group(4)),
                     line=ln.split(", init")[0])
            out["heads"].append(h)
            out["head"] = out["head"] or h                   # first header (ahmed's logs hold restarts)
        m = DONE.match(ln)
        if m:
            out["done"] = dict(shard=int(m.group(1)), queries=int(m.group(2)), secs=int(m.group(3)))
        m = PROG.match(ln)
        if m:
            out["progress"].append(dict(done=int(m.group(2)), total=int(m.group(3)), queries=int(m.group(4)),
                                        secs=int(m.group(5)), s_per_q=float(m.group(6))))
    return out


def outputs(odir: str, shard: int) -> dict:
    """Parts, ctx files and the merged meta summary of one shard (G2(b)–(d))."""
    import pandas as pd
    rows = os.path.join(odir, "rows")
    parts = sorted(glob.glob(f"{rows}_{shard}_p[0-9][0-9][0-9].npz"))
    ctx = sorted(glob.glob(os.path.join(odir, "ctx", f"ctx_s{shard}_c[0-9][0-9][0-9].pkl")))
    rep = dict(parts=len(parts), ctx=len(ctx), merged=os.path.isfile(f"{rows}_{shard}_meta.parquet"))
    if rep["merged"]:
        m = pd.read_parquet(f"{rows}_{shard}_meta.parquet")
        rep.update(queries=int(len(m)), has_truth=int(m.has_truth.sum()),
                   rows_truth_groups=int(m.n_cand[m.has_truth == 1].sum()), rows=int(m.n_cand.sum()),
                   structures=int(m.sid.nunique()), t_query_mean=round(float(m.t_query.mean()), 3),
                   t_query_sum=round(float(m.t_query.sum()), 1))
    return rep


def check_init(p: dict, expect: dict, structures: int, done: int = 0, shard: int = 0) -> dict:
    """GP2(a) / G2(a): the three init lines (without timings) and the [sim1x] header."""
    want_head = f"[sim1x] shard {shard}: {structures} structures, {done} done, seed {expect['seed']}"
    ok = p["init"][:3] == expect["init"] and bool(p["head"]) and p["head"]["line"] == want_head
    return dict(ok=ok, init=p["init"][:3], head=(p["head"] or {}).get("line"), want_init=expect["init"],
                want_head=want_head)
