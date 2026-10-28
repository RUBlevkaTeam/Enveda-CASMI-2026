"""c12-R G4 (docs/c12r-runbook.md §3.9): RankerBags (engine_v6 casmi.ranker, ahmed's RankerBag.load — a pickle of booster
strings, loaded only here inside the kernel) scored on the same feature rows, MRR and top-1 agreement.

Rows are built exactly as train_v4_ranker.py:24–48 (meta + base rows of the sim1x shards, families from FE_FEATS, groups
= queries covered by ids and every family with a truth, base features + '<fam>__<feat>' columns kept by --only); MRR per
group = evalfe.rr_groups (average ties, 0 beyond rank 25, evalfe.py:45–54). Each model is NAME=RANKER_PKL@FEATS_DIR; models
on different feature dirs must cover the same groups (same ug order) — then the top-1 row of a group is comparable.

  python g4.py --model v4b=…/ranker_v4b.pkl@…/feats_A --model R0=…/ranker_R0.pkl@…/feats_A --ref v4b --only "…" --out g4.json

Run as a subprocess, cwd = R, C12R_ROOT = R, FE_SIM set by the driver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

FAMS = "derivation,frag2,analog_struct,model_views,fragnet"


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rows(evalfe, ctxlib, meta, base, feats: str, fams: list, only: set):
    """== train_v4_ranker.py:24–48 (no --drop / --base_drop): X, y, group sizes, names, the groups' meta."""
    import numpy as np
    evalfe.FE = feats                                          # evalfe.load_family reads the module global FE
    FD = {f: evalfe.load_family(f) for f in fams}
    ids, _ = evalfe.load_family("ids")
    cov = set(ids)
    for f in fams:
        cov &= set(FD[f][0])
    m = meta[meta.ug.isin(cov) & (meta.has_truth > 0)].sort_values("ug")
    bcols = list(range(len(base.features)))
    names = [base.features[i] for i in bcols]
    sel = []
    for f in fams:
        for j, n in enumerate(FD[f][1]):
            if only and f"{f}:{n}" not in only and n not in only:
                continue
            sel.append((f, j)); names.append(f"{f}__{n}")
    Xs, ys, gs = [], [], []
    for u in m.ug.values:
        X, y = base.get(u)
        Xs.append(np.concatenate([X[:, bcols]] + [FD[f][0][u][:, [j]] for f, j in sel], 1)); ys.append(y)
        gs.append(len(y))
    X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys).astype(np.float32); gsz = np.array(gs)
    return X, y, gsz, names, m.reset_index(drop=True), len(cov)


def top1(score, starts, ends):
    import numpy as np
    first = np.empty(len(starts), np.int64); ties = 0
    for i, (a, b) in enumerate(zip(starts, ends)):
        s = score[a:b]; k = int(np.argmax(s)); first[i] = k
        ties += int((s == s[k]).sum() > 1)
    return first, ties


def breakdown(rr, m) -> dict:
    out = {}
    for col in ("fold", "regime"):
        out[col] = {str(k): dict(n=int(len(ix)), mrr=float(rr[ix].mean())) for k, ix in m.groupby(col).indices.items()}
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=RANKER_PKL@FEATS_DIR")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--fams", default=FAMS)
    ap.add_argument("--only", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = os.environ["C12R_ROOT"]
    os.chdir(root)
    sys.path.insert(0, os.path.join(root, "work", "analysis", "fe_v4"))
    import numpy as np
    import ctxlib                                            # noqa: E402 (puts engine_v6/code first: casmi.ranker)
    import evalfe                                            # noqa: E402
    from casmi.ranker import RankerBag                       # noqa: E402
    t0 = time.time()
    models = []
    for spec in a.model:
        name, rest = spec.split("=", 1)
        pkl, feats = rest.rsplit("@", 1)
        models.append((name, pkl, feats))
    assert a.ref in [m[0] for m in models], (a.ref, models)
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    fams = [f for f in a.fams.split(",") if f]
    only = set(x for x in a.only.split(",") if x)
    data = {}
    for feats in dict.fromkeys(m[2] for m in models):
        X, y, gsz, names, m, ncov = rows(evalfe, ctxlib, meta, base, feats, fams, only)
        data[feats] = dict(X=X, y=y, gsz=gsz, names=names, m=m, coverage=ncov)
        print(f"[g4] {feats}: groups {len(m)} rows {len(y)} features {len(names)} ({time.time() - t0:.0f}s)", flush=True)
    ref_feats = next(m[2] for m in models if m[0] == a.ref)
    R = data[ref_feats]
    for feats, d in data.items():
        assert np.array_equal(d["m"].ug.values, R["m"].ug.values) and np.array_equal(d["gsz"], R["gsz"]), feats
        assert np.array_equal(d["y"], R["y"]), feats
    ends = np.cumsum(R["gsz"]); starts = np.r_[0, ends[:-1]]
    rep = dict(models={}, ref=a.ref, fams=fams, only=sorted(only), n_groups=int(len(R["m"])), rows=int(len(R["y"])),
               coverage=R["coverage"], pairs={})
    scores, firsts = {}, {}
    for name, pkl, feats in models:
        d = data[feats]
        rb = RankerBag.load(pkl)                             # ahmed's loader (pickle of booster strings)
        miss = [f for f in rb.features if f not in d["names"]]
        assert not miss, (name, miss[:5])
        rb.params["num_threads"] = a.threads                 # prediction threads only (deviation 5)
        s = rb.predict(d["X"], d["names"])
        rr = evalfe.rr_groups(s, d["y"], starts, ends)
        f1, ties = top1(s, starts, ends)
        scores[name], firsts[name] = rr, f1
        rep["models"][name] = dict(pkl=pkl, feats=feats, sha256=_sha(pkl), n_boosters=len(rb.boosters),
                                   n_features=len(rb.features), features_equal_rows=rb.features == d["names"],
                                   mrr=float(rr.mean()), top1_ties=ties, **breakdown(rr, d["m"]))
        print(f"[g4] {name}: MRR {rr.mean():.5f} ({len(rb.boosters)} boosters, {len(rb.features)} features)", flush=True)
    for name in scores:
        if name == a.ref:
            continue
        rep["pairs"][name] = dict(vs=a.ref, d_mrr=float(scores[name].mean() - scores[a.ref].mean()),
                                  top1_agree=float((firsts[name] == firsts[a.ref]).mean()),
                                  n_top1_differ=int((firsts[name] != firsts[a.ref]).sum()))
    names_ = list(scores)
    rep["agree_matrix"] = {x: {y: float((firsts[x] == firsts[y]).mean()) for y in names_} for x in names_}
    rep["secs"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
    print("[g4] done", json.dumps(rep["pairs"]), flush=True)
    return rep


if __name__ == "__main__":
    main()
