"""c12-R helpers shared by k7 (dview), k8a and k8b (ranker kernels), docs/c12r-runbook.md §3.8–§3.9. Embedded into their
run.py; stdlib only at module level (numpy / pandas inside functions). ahmed's code runs only in the subprocesses started
here (build_feats.py, evalfe.py, train_v4_ranker.py, res_derivation.py, ctxlib snippets), cwd = R, explicit env.

  sim1x assembly   R/work/analysis/v1fe/sim1x/{rows_<s>.npz, rows_<s>_meta.parquet, ctx/ctx_s<s>_cNNN.pkl} = links to the
                   PINNED files of the k6 kernels (only merged rows: ctxlib._shards takes `_(\\d+)\\.npz$`, ctxlib.py:278–283)
  G2 sums          queries / has_truth / rows of truth groups from the merged metas (pandas, our code)
  views            symlink directories (res of one side, feature sets assembled from several kernels)
  steps            build_feats (FE_SIM / FE_CTX / FE_FEATS, threads of build_sim1x_loop.sh:4), evalfe (--bag 3 --threads 4,
                   FE_EVAL), train_v4_ranker (README §2.3 step 4 with --threads 4 and an absolute --out)
  packs            a feature set is built in /tmp/c12r and saved as ONE file per family, out/<set>/<family>.c12rpack (an
                   uncompressed zip of its npz files, one per ctx file): 138 ctx files x 8 families would be > 1 100
                   output files, above the number of output files Kaggle is known to keep per notebook version (500);
                   k8b (and a resumed k8a) unpack them into /tmp/c12r (review 28.10)
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import sys
import time

import c12r_driver as D

FE = "work/analysis/fe_v4"
SIM_DIR = "work/analysis/v1fe/sim1x"
FAMS_BUILD = ("ids", "derivation", "frag2", "analog_struct", "model_views", "fragnet")   # build_sim1x_loop.sh:6
FAMS_V4 = ("derivation", "frag2", "analog_struct", "model_views")                     # eval_sim1x.sh:9
FAMS_V4B = ("derivation", "frag2", "analog_struct", "model_views", "fragnet")         # eval_sim1x.sh:10, README §2.3
THREADS = {"NUMBA_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}                          # build_sim1x_loop.sh:4
RX_NCTX = re.compile(r"^(\d+) ctx files, families")
RX_DONE = re.compile(r"^done (\d+)")
RX_MSQ = re.compile(r"\((\d+) ms/q\)")
RX_PROGRESS = re.compile(r"^\s*\[p\d+\] ctx_s\d+_c\d{3} \d+ queries")    # build_feats.py:57, one line per built ctx file
STALL_S = 2400.0     # longest gap between progress lines in k8a v1 (3 procs): 661 s (p1, ctx_s1_c008)
RX_GROUPS = re.compile(r"^groups (\d+) of (\d+) \(coverage (\d+)\), rows (\d+), features (\d+)")
RX_EVGROUPS = re.compile(r"^groups (\d+) rows (\d+) new feats (\d+)")
META_SNIPPET = ("import sys; sys.path.insert(0, 'work/analysis/fe_v4'); import ctxlib; m = ctxlib.load_meta_all(); "
                "print('C12R META', len(m), int(m.has_truth.sum()), flush=True)")
SELF_TEST = ("import sys; sys.path.insert(0, 'work/analysis/fe_v4'); import ctxlib; from fams import derivation; "
             "print('C12R SELF_TEST', derivation.self_test(), flush=True)")
CTX_RX = re.compile(r"^out/sim1x/ctx/ctx_s(\d+)_c(\d{3})\.pkl$")
PACK_EXT = ".c12rpack"                      # not an archive extension: a mounted kernel output is never unpacked by Kaggle
RX_FEAT_NPZ = re.compile(r"^ctx_s\d+_c\d{3}\.npz$")      # build_feats.py:33, :55 — {OUT}/{family}/{ctx basename}.npz
RX_FAMILY = re.compile(r"^[a-z][a-z0-9_]*$")
PACK_TIME = (1980, 1, 1, 0, 0, 0)           # fixed member timestamps: the same npz files give the same pack bytes


def tmp(name: str) -> str:
    """Scratch next to R (kernel: /tmp/c12r/<name>), never under /kaggle/working (links into the inputs)."""
    return os.path.join(os.path.dirname(D.R), name)


def sim_paths() -> dict:
    sim = os.path.join(D.R, SIM_DIR)
    return dict(dir=sim, rows=os.path.join(sim, "rows"), ctx=os.path.join(sim, "ctx"))


def link(run: D.Run, src: str, dst: str, what: str = "") -> None:
    """Symlink dst -> src (src must exist); recorded in the manifest layout."""
    if not os.path.exists(src):
        raise D.C12RFail(f"LAYOUT FAIL: link source {src} missing")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        if os.path.isdir(dst) and not os.path.islink(dst):
            raise D.C12RFail(f"LAYOUT FAIL: {dst} is a real directory")
        os.remove(dst)
    os.symlink(src, dst)
    run.manifest["layout"].append(dict(op="link", src=src, dst=os.path.relpath(dst, D.R) if dst.startswith(D.R) else dst,
                                       what=what))


def assemble(run: D.Run, roots: dict, k6: list, with_ctx: bool = True) -> dict:
    """sim1x of the 6 shards under R from the k6 kernels: merged rows / meta of every shard and (with_ctx) every ctx pkl of
    the PINNED file list (a file in the mounted output but not in the pin is not used). The pinned ctx set must equal the
    mounted one and the count in the k6 shard_report.json (parts = ctx). -> report."""
    P = sim_paths()
    os.makedirs(P["ctx"], exist_ok=True)
    shards, n_rep = {}, 0
    for spec in k6:
        name = spec["name"]
        root = roots[name]
        pin = run.cfg["inputs"][name].get("pin") or {}
        rep = D.read_json(os.path.join(root, "out", "shard_report.json"))
        for s in spec["shards"]:
            for n in (f"rows_{s}.npz", f"rows_{s}_meta.parquet"):
                link(run, os.path.join(root, "out", "sim1x", n), os.path.join(P["dir"], n), f"{name} shard {s}")
            r = (rep.get("shards") or {}).get(str(s)) or {}
            out = r.get("outputs") or {}
            pinned = sorted(rel for rel in (pin.get("files") or {}) if (m := CTX_RX.match(rel)) and int(m.group(1)) == s)
            mounted = sorted(os.path.relpath(p, root) for p in
                             glob.glob(os.path.join(root, "out", "sim1x", "ctx", f"ctx_s{s}_c[0-9][0-9][0-9].pkl")))
            if pinned != mounted:
                raise D.C12RFail(f"UPSTREAM FAIL {spec['ref']} shard {s}: ctx files differ from the pin "
                                 f"({len(pinned)} pinned, {len(mounted)} mounted)")
            if with_ctx:
                for rel in pinned:
                    link(run, os.path.join(root, rel), os.path.join(P["ctx"], os.path.basename(rel)), f"{name} ctx")
            shards[s] = dict(kernel=spec["ref"], ctx=len(pinned), report_ctx=out.get("ctx"), report_parts=out.get("parts"),
                             queries=out.get("queries"), has_truth=out.get("has_truth"),
                             rows_truth_groups=out.get("rows_truth_groups"), ok=bool(r.get("ok")))
            n_rep += int(out.get("ctx") or 0)
    if sorted(shards) != list(range(6)):
        raise D.C12RFail(f"ASSEMBLY FAIL: shards {sorted(shards)} != 0..5")
    n_ctx = len(glob.glob(os.path.join(P["ctx"], "ctx_s*_c[0-9][0-9][0-9].pkl")))
    return dict(shards={str(k): v for k, v in sorted(shards.items())}, n_ctx=n_ctx, n_ctx_report=n_rep,
                n_ctx_pinned=sum(v["ctx"] for v in shards.values()), with_ctx=with_ctx,
                ctx_ok=(not with_ctx) or (n_ctx == n_rep == sum(v["ctx"] for v in shards.values()) and n_ctx > 0),
                parts_ok=all(v["report_ctx"] == v["report_parts"] == v["ctx"] for v in shards.values()))


def g2_sum(expect: dict) -> dict:
    """G2 sum (docs/c12r-runbook.md §3.7): merged metas of the six shards (pandas)."""
    import pandas as pd
    P = sim_paths()
    per, tot = {}, dict(queries=0, has_truth=0, rows_truth_groups=0, rows=0)
    for s in range(6):
        m = pd.read_parquet(f"{P['rows']}_{s}_meta.parquet", columns=["has_truth", "n_cand"])
        row = dict(queries=int(len(m)), has_truth=int(m.has_truth.sum()),
                   rows_truth_groups=int(m.n_cand[m.has_truth == 1].sum()), rows=int(m.n_cand.sum()))
        per[str(s)] = row
        for k in tot:
            tot[k] += row[k]
    tol = expect["tol"]
    chk = {k: dict(got=tot[k], expect=expect[k], exact=tot[k] == expect[k],
                   ok=abs(tot[k] - expect[k]) <= tol * expect[k]) for k in ("queries", "has_truth", "rows_truth_groups")}
    return dict(total=tot, shards=per, checks=chk, tol=tol, ok=all(v["ok"] for v in chk.values()))


def wait_old(paths, min_age: float = 70.0, max_wait: float = 300.0) -> dict:
    """build_feats.py:69 (and ctxlib.ctx_files) silently skip ctx files modified < 60 s ago; links report the mtime of
    their target. Wait until every target is older than min_age (bounded); a file still too young -> C12RFail."""
    paths = list(paths)
    if not paths:
        return dict(n=0, waited=0.0)
    t0 = time.time()
    while True:
        newest = max(os.stat(p).st_mtime for p in paths)
        age = time.time() - newest
        if age > min_age:
            return dict(n=len(paths), waited=round(time.time() - t0, 1), newest_age_s=round(age, 1))
        if time.time() - t0 > max_wait:
            raise D.C12RFail(f"MTIME FAIL: a ctx file is only {age:.0f} s old after {max_wait:.0f} s")
        time.sleep(min(min_age - age + 5, 60))


def fe_env(feats: str, ctx: str | None = None, ev: str | None = None) -> dict:
    """FE_* env of every build_feats / evalfe / train_v4_ranker call (ctxlib.py:273–275 reads FE_SIM at import;
    evalfe.py:23 writes to FE_EVAL; eval_sim1x.sh:5)."""
    P = sim_paths()
    return dict(FE_SIM=P["rows"], FE_CTX=ctx or P["ctx"], FE_FEATS=feats, FE_EVAL=ev or os.path.join(D.OUT, "eval"))


def npz_names(path: str) -> list:
    """Feature names of a build_feats npz (a unicode array: no pickle)."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return [str(x) for x in z["names"]]


def fam_files(feats: str, fam: str) -> list:
    return sorted(glob.glob(os.path.join(feats, fam, "*.npz")))


def _clear_slots(feats: str) -> None:
    for sl in glob.glob(os.path.join(feats, ".slot[0-9]")):          # stale slot locks of a killed run (build_feats.py:79)
        os.remove(sl)


def drop_incomplete(feats: str, fams) -> list:
    """npz files of these families cut by a kill (not npz_ok) are removed, so that a restart rebuilds them
    (build_feats.py:34 skips every file that exists). -> removed paths relative to feats."""
    gone = []
    for f in fams:
        for p in fam_files(feats, f):
            if not npz_ok(p):
                os.remove(p)
                gone.append(os.path.relpath(p, feats))
    return gone


def build_feats(run: D.Run, name: str, fams, feats: str, n_expect: int, timeout: float, ctx: str | None = None,
                procs: int = 3, stall_s: float | None = None, max_restarts: int = 2) -> dict:
    """build_feats.py --fams <fams> --procs N (build_sim1x_loop.sh:11). OK: rc 0, 'N ctx files' = n_expect and one npz
    per ctx file and family.

    Stall watchdog (k8a v1 28.10): build_feats.py runs its workers in multiprocessing.Pool.map (build_feats.py:94–95);
    a worker killed by the kernel (OOM: RAM 32.2 of 32.9 GB at --procs 3) loses its task and map() waits forever, so
    the step ran into its timeout with one chunk unbuilt. No progress line ('[pK] ctx_… queries') for stall_s seconds,
    or a death by a signal that is not our timeout -> the process group is killed, cut npz are removed and build_feats
    restarts with --procs 1 (no pool; the finished npz are skipped, build_feats.py:34), at most max_restarts times,
    within the same step timeout. The features do not depend on --procs (each ctx file is built independently)."""
    import threading
    fams = list(fams)
    stall_s = float(stall_s if stall_s is not None else STALL_S)
    t_start = time.time()
    attempts, lines, n_procs, p = [], [], int(procs), None
    for k in range(max_restarts + 1):
        _clear_slots(feats)
        dropped = drop_incomplete(feats, fams)
        left = timeout - (time.time() - t_start)
        if k and left < 60:
            break
        last = [time.time()]

        def on_line(ln, last=last):
            if RX_PROGRESS.match(ln):
                last[0] = time.time()

        p = D.Proc(run, name if k == 0 else f"{name}_r{k}",
                   [sys.executable, f"{FE}/build_feats.py", "--fams", ",".join(fams), "--procs", str(n_procs)],
                   env=dict(THREADS, **fe_env(feats, ctx)), timeout=left, on_line=on_line)
        stalled, ended = threading.Event(), threading.Event()

        def watch(p=p, last=last, stalled=stalled, ended=ended, n=n_procs):
            while p.poll() is None and not ended.is_set():
                if time.time() - last[0] > stall_s:
                    stalled.set()
                    run.note(f"STALL {p.name}: no progress line for {stall_s:.0f}s (--procs {n}) -> kill, "
                             f"restart with --procs 1")
                    p.terminate(grace=30.0)
                    return
                ended.wait(min(30.0, max(0.2, stall_s / 20)))

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        p.wait()
        ended.set()
        th.join(60)
        lines += p.lines
        killed = p.rc is not None and p.rc < 0 and not p.timed_out           # e.g. -9: OOM killer, not our timeout
        attempts.append(dict(step=p.name, procs=n_procs, rc=p.rc, timed_out=p.timed_out, stalled=stalled.is_set(),
                             secs=round(time.time() - p.t0, 1), dropped_before=dropped[:20], n_dropped=len(dropped)))
        if not (stalled.is_set() or killed) or k == max_restarts:
            break
        n_procs = 1
    _clear_slots(feats)
    dropped = drop_incomplete(feats, fams)
    m = next((RX_NCTX.match(ln) for ln in lines if RX_NCTX.match(ln)), None)
    d = None
    for ln in lines:
        d = RX_DONE.match(ln) or d
    ms = sorted(int(x.group(1)) for ln in lines for x in [RX_MSQ.search(ln)] if x)
    npz = {f: len(fam_files(feats, f)) for f in fams}
    n_ctx = int(m.group(1)) if m else None
    rep = dict(rc=p.rc, timed_out=p.timed_out, n_ctx=n_ctx, n_expect=n_expect, done=int(d.group(1)) if d else None,
               npz=npz, secs=round(time.time() - t_start, 1), procs=int(procs), stall_s=stall_s, attempts=attempts,
               restarts=len(attempts) - 1, dropped_after=dropped[:20],
               ms_per_q_last=dict(min=ms[0], median=ms[len(ms) // 2], max=ms[-1]) if ms else None)
    rep["ok"] = bool(p.rc == 0 and n_ctx == n_expect and all(v == n_expect for v in npz.values()))
    return rep


def evalfe(run: D.Run, tag: str, fams, only: str, feats: str, timeout: float, threads: int = 4) -> dict:
    """evalfe.py --bag 3 --fams … --only … --tag … (eval_sim1x.sh:7–12, after_sim1x_d2.sh:15) --threads 4 (deviation 5).
    -> its 'all' rows (ALL / c1 / C2FAM / C3FAM) and the header numbers."""
    p = D.run_step(run, f"evalfe_{tag}", [sys.executable, f"{FE}/evalfe.py", "--bag", "3", "--fams", ",".join(fams),
                                          "--only", only, "--tag", tag, "--threads", str(threads)],
                   env=fe_env(feats), timeout=timeout, check=False)
    js = os.path.join(D.OUT, "eval", f"{tag}.json")
    rep = dict(rc=p.rc, timed_out=p.timed_out, secs=round(time.time() - p.t0, 1), json=os.path.relpath(js, D.OUT))
    m = next((RX_EVGROUPS.match(ln) for ln in p.lines if RX_EVGROUPS.match(ln)), None)
    if m:
        rep.update(groups=int(m.group(1)), rows=int(m.group(2)), new_feats=int(m.group(3)))
    if p.rc == 0 and os.path.isfile(js):
        rep.update(table_rows(D.read_json(js)))
    rep["ok"] = bool(p.rc == 0 and rep.get("all") is not None)
    return rep


def table_rows(js: dict) -> dict:
    tab = {(r["fold"], r["regime"]): r for r in js.get("table") or []}
    pick = lambda f, g: ({k: tab[(f, g)][k] for k in ("n", "base", "new", "d", "lo90", "hi90")} if (f, g) in tab else None)
    return dict(all=pick("all", "ALL"), all_c1=pick("all", "c1"), all_C2FAM=pick("all", "C2FAM"),
                all_C3FAM=pick("all", "C3FAM"), np_ALL=pick("np", "ALL"), nplib_ALL=pick("nplib", "ALL"),
                n_groups=js.get("n_groups"), n_new_feats=len(js.get("new_feats") or []), time_s=js.get("time_s"))


def g3_ref(rep: dict, ref: dict, tol: float) -> dict:
    a = rep.get("all") or {}
    chk = {k: dict(got=a.get(k), ref=ref[k], ok=a.get(k) is not None and abs(a[k] - ref[k]) <= tol) for k in ("base", "new")}
    return dict(checks=chk, tol=tol, ok=bool(rep.get("ok")) and all(v["ok"] for v in chk.values()))


def paired(rr_a: str, rr_b: str) -> dict:
    """Paired delta of evalfe's per-group reciprocal ranks (rr_new of b minus rr_new of a, same groups, by ug)."""
    import pandas as pd
    a = pd.read_parquet(rr_a, columns=["ug", "fold", "regime", "rr_base", "rr_new"])
    b = pd.read_parquet(rr_b, columns=["ug", "rr_base", "rr_new"])
    m = a.merge(b, on="ug", suffixes=("_a", "_b"), how="inner")
    d = m.rr_new_b - m.rr_new_a
    by = {str(k): dict(n=int(len(g)), d=float((g.rr_new_b - g.rr_new_a).mean())) for k, g in m.groupby("regime")}
    byf = {str(k): dict(n=int(len(g)), d=float((g.rr_new_b - g.rr_new_a).mean())) for k, g in m.groupby("fold")}
    return dict(n_a=int(len(a)), n_b=int(len(b)), n=int(len(m)), same_groups=bool(len(m) == len(a) == len(b)),
                mrr_a=float(m.rr_new_a.mean()), mrr_b=float(m.rr_new_b.mean()), d=float(d.mean()),
                base_equal=bool((m.rr_base_a == m.rr_base_b).all()), n_changed=int((d != 0).sum()), by_regime=by,
                by_fold=byf)


def train_ranker(run: D.Run, name: str, feats: str, out_pkl: str, only: str, timeout: float, threads: int = 4) -> dict:
    """README §2.3 step 4 (after_sim1x_d2.sh:16): --no_lock --fams derivation,…,fragnet --only "$(cat v4b_only.txt)"
    --rounds 500 --lr 0.03 --seeds 0,1,2,3, --threads 4 (deviation 5), absolute --out (else cwd-relative,
    train_v4_ranker.py:62–68). -> the 'groups … of … features …' line."""
    p = D.run_step(run, name, [sys.executable, f"{FE}/train_v4_ranker.py", "--no_lock", "--fams", ",".join(FAMS_V4B),
                               "--only", only, "--rounds", "500", "--lr", "0.03", "--seeds", "0,1,2,3", "--threads",
                               str(threads), "--out", out_pkl], env=fe_env(feats), timeout=timeout, check=False)
    m = next((RX_GROUPS.match(ln) for ln in p.lines if RX_GROUPS.match(ln)), None)
    rep = dict(rc=p.rc, timed_out=p.timed_out, secs=round(time.time() - p.t0, 1), out=os.path.relpath(out_pkl, D.OUT),
               exists=os.path.isfile(out_pkl) and os.path.isfile(out_pkl.replace(".pkl", ".json")))
    if m:
        rep.update(groups=int(m.group(1)), queries=int(m.group(2)), coverage=int(m.group(3)), rows=int(m.group(4)),
                   features=int(m.group(5)))
    if rep["exists"]:
        rep["sha256"] = D.sha256_file(out_pkl)
    return rep


def ranker_ok(rep: dict, g2: dict, n_features: int) -> bool:
    t = g2["total"]
    return bool(rep.get("rc") == 0 and rep.get("exists") and rep.get("groups") == t["has_truth"]
                and rep.get("queries") == t["queries"] and rep.get("rows") == t["rows_truth_groups"]
                and rep.get("features") == n_features)


def only_list(name: str) -> str:
    """Content of work/analysis/fe_v4/<name> (v4_only.txt / v4b_only.txt: one comma-separated line), as $(cat …)."""
    with open(os.path.join(D.R, FE, name), encoding="utf-8") as f:
        s = f.read().strip()
    if not s or any(c.isspace() for c in s):
        raise D.C12RFail(f"{name}: unexpected content")
    return s


def view(run: D.Run, vdir: str, mapping: dict) -> str:
    """A feature-set directory of links {family: source dir} (FE_FEATS of evalfe / train_v4_ranker / g4)."""
    os.makedirs(vdir, exist_ok=True)
    for fam, src in sorted(mapping.items()):
        link(run, src, os.path.join(vdir, fam), f"view {os.path.basename(vdir)}")
    return vdir


def check_feats(feats: dict, n_expect: int, ref_fam: str = "ids") -> dict:
    """Feature sets {family: dir}: same npz basenames in every family (= n_expect files), and per file the same ug
    vector as the reference family (rows of the same queries). npz read without pickle."""
    import numpy as np
    names = {f: sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.npz"))) for f, d in feats.items()}
    ref = names.get(ref_fam) or next(iter(names.values()))
    rep = dict(n={f: len(v) for f, v in names.items()}, same_files=all(v == ref for v in names.values()),
               n_expect=n_expect, ug_mismatch=[])
    if rep["same_files"]:
        for bn in ref:
            with np.load(os.path.join(feats[ref_fam], bn), allow_pickle=False) as z:
                u0 = z["ug"].copy()
            for f, d in feats.items():
                with np.load(os.path.join(d, bn), allow_pickle=False) as z:
                    if not np.array_equal(z["ug"], u0):
                        rep["ug_mismatch"].append(f"{f}/{bn}")
    rep["ok"] = bool(rep["same_files"] and len(ref) == n_expect and not rep["ug_mismatch"])
    return rep


def res_equal(ours: str, ref: str) -> dict:
    """A family's resource directory: every file equal (sha256; .txt equal after CRLF -> LF, since the families read
    them in text mode) — then its features equal ahmed's and are not rebuilt."""
    a, b = D.hash_tree(ours), D.hash_tree(ref)
    diff = []
    for rel in sorted(set(a) | set(b)):
        if rel not in a or rel not in b:
            diff.append(f"{rel}: only {'ours' if rel in a else 'ref'}")
        elif a[rel]["sha256"] != b[rel]["sha256"]:
            if rel.endswith(".txt"):
                with open(os.path.join(ours, rel), "rb") as fa, open(os.path.join(ref, rel), "rb") as fb:
                    if fa.read().replace(b"\r\n", b"\n") == fb.read().replace(b"\r\n", b"\n"):
                        continue
            diff.append(f"{rel}: differs")
    return dict(n=len(a), diff=diff, equal=not diff and bool(a))


def resume_upstream(run: D.Run, prev_root: str) -> dict:
    """A resumed kernel (k7 / k8a --resume-from) reuses products of the kernel it mounts only if that one ran on the same
    upstream outputs: run_id of every kernel input of ours (except the previous kernel itself) = the run_id in the
    previous manifest. -> {input: run_id}; a difference -> C12RFail ("RESUME FAIL")."""
    prev = (D.read_json(os.path.join(prev_root, "out", "manifest.json")).get("upstream") or {})
    ours = {n: v.get("run_id") for n, v in run.manifest["upstream"].items() if not n.endswith("PREV")}
    diff = {n: dict(prev=(prev.get(n) or {}).get("run_id"), ours=r) for n, r in sorted(ours.items())
            if (prev.get(n) or {}).get("run_id") != r}
    if diff or not ours:
        raise D.C12RFail(f"RESUME FAIL: the previous kernel ran on other upstream outputs: {diff}")
    return ours


def npz_ok(path: str) -> bool:
    """A build_feats npz written to the end (a kill mid-np.savez leaves a cut zip): ug / n / F / names readable without
    pickle, len(ug) = len(n), sum(n) = rows of F (2-d)."""
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            ug, n, Fm = z["ug"], z["n"], z["F"]
            z["names"]
            return bool(len(ug) == len(n) and Fm.ndim == 2 and int(n.sum()) == Fm.shape[0])
    except Exception:                                         # noqa: BLE001 (any unreadable file is just left out)
        return False


def pack_feats(feats: str, dst_dir: str, fams) -> dict:
    """Feature set feats/<family>/ctx_s<k>_c<NNN>.npz -> dst_dir/<family>.c12rpack, one file per family: a zip of the npz
    files, stored (no compression), fixed member timestamps; only complete npz files (npz_ok: a file cut by a timeout is
    left out and rebuilt by a resumed run, build_feats.py:34 skips the others). Written as .part, then renamed.
    -> {family: {file, members, skipped, bytes, sha256}}"""
    import zipfile
    os.makedirs(dst_dir, exist_ok=True)
    rep = {}
    for fam in fams:
        files = fam_files(feats, fam)
        good = [f for f in files if RX_FEAT_NPZ.match(os.path.basename(f)) and npz_ok(f)]
        dst = os.path.join(dst_dir, fam + PACK_EXT)
        part = dst + ".part"
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for f in good:
                info = zipfile.ZipInfo(os.path.basename(f), date_time=PACK_TIME)
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                info.file_size = os.path.getsize(f)
                with open(f, "rb") as fi, z.open(info, "w") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
        os.replace(part, dst)
        skipped = sorted(os.path.basename(f) for f in files if f not in good)
        rep[fam] = dict(file=os.path.relpath(dst, D.OUT) if dst.startswith(D.OUT) else dst, members=len(good),
                        skipped=skipped[:20], n_skipped=len(skipped), bytes=os.path.getsize(dst),
                        sha256=D.sha256_file(dst))
    return rep


def unpack_feats(pack_dir: str, dst: str, fams=None) -> dict:
    """<pack_dir>/<family>.c12rpack -> dst/<family>/<member> (fams: only these families). Members must be plain
    ctx_s<k>_c<NNN>.npz names, stored, without duplicates; the zip CRC of each member is checked while it is read.
    -> {family: number of npz files}. A bad pack -> C12RFail ("PACK FAIL")."""
    import zipfile
    rep = {}
    for p in sorted(glob.glob(os.path.join(pack_dir, "*" + PACK_EXT))):
        fam = os.path.basename(p)[:-len(PACK_EXT)]
        if fams is not None and fam not in fams:
            continue
        if not RX_FAMILY.match(fam):
            raise D.C12RFail(f"PACK FAIL {p}: family name {fam!r}")
        out = os.path.join(dst, fam)
        os.makedirs(out, exist_ok=True)
        try:
            with zipfile.ZipFile(p) as z:
                infos = z.infolist()
                names = [i.filename for i in infos]
                bad = [n for i, n in zip(infos, names) if i.is_dir() or not RX_FEAT_NPZ.match(n)
                       or i.compress_type != zipfile.ZIP_STORED]
                if bad or len(set(names)) != len(names):
                    raise D.C12RFail(f"PACK FAIL {p}: members {bad[:5]} (duplicates {len(names) - len(set(names))})")
                for i in infos:
                    with z.open(i) as fi, open(os.path.join(out, i.filename), "wb") as fo:
                        shutil.copyfileobj(fi, fo, 1 << 22)
        except zipfile.BadZipFile as e:
            raise D.C12RFail(f"PACK FAIL {p}: {e}") from e
        rep[fam] = len(infos)
    return rep


def write(name: str, obj) -> str:
    p = os.path.join(D.OUT, name)
    D.write_json(p, obj)
    return p


def parse_last(lines, rx: str):
    m = None
    for ln in lines:
        m = re.search(rx, ln) or m
    return m
