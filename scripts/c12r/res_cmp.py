"""c12-R k2r: rebuilt family resources (res/**) against ahmed's res/ in the K0 snapshot (docs/c12r-runbook.md §3.4, GR).

GR(a) tables (frag2/*, analog_struct/*, fragnet/rec_*): sha256 equal, or for .npy equal values (np.load with
allow_pickle=False; rec_bond.npy was re-saved as uint8 by ahmed, so values are compared, not dtypes); .txt text equal.
GR(b) fragnet sets.pkl / countsA.npz / featB.npz / stageA.npz / stageB.txt: report only (sha; npz arrays without pickle
where possible; stageB.txt differing lines). Pickles are never loaded here.
"""
from __future__ import annotations

import os

import c12r_driver as D

TABLES_A = ("frag2/", "analog_struct/", "fragnet/rec_")
REPORT_B = ("fragnet/sets.pkl", "fragnet/countsA.npz", "fragnet/featB.npz", "fragnet/stageA.npz", "fragnet/stageB.txt")


def npy_values_equal(a: str, b: str) -> dict:
    import numpy as np
    try:
        x, y = np.load(a, allow_pickle=False, mmap_mode="r"), np.load(b, allow_pickle=False, mmap_mode="r")
    except ValueError as e:                                  # object array (needs pickle): not comparable here
        return dict(values_equal=False, error=f"not comparable without pickle: {e}")
    same_shape = x.shape == y.shape
    eq = bool(same_shape and np.array_equal(np.asarray(x), np.asarray(y)))
    return dict(values_equal=eq, shape_ours=list(x.shape), shape_ref=list(y.shape), dtype_ours=str(x.dtype),
                dtype_ref=str(y.dtype))


def npz_report(a: str, b: str) -> dict:
    import numpy as np
    try:
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            ka, kb = sorted(x.files), sorted(y.files)
            same = {k: bool(np.array_equal(x[k], y[k])) for k in ka if k in kb}
            return dict(keys_equal=ka == kb, arrays_equal=same, all_equal=ka == kb and all(same.values()))
    except ValueError as e:                                  # object arrays need pickle: report sha only
        return dict(error=f"not comparable without pickle: {e}")


def txt_report(a: str, b: str) -> dict:
    with open(a, encoding="utf-8", errors="replace") as f:
        la = f.read().splitlines()
    with open(b, encoding="utf-8", errors="replace") as f:
        lb = f.read().splitlines()
    nd = sum(1 for x, y in zip(la, lb) if x != y) + abs(len(la) - len(lb))
    return dict(lines_ours=len(la), lines_ref=len(lb), lines_differing=nd, equal=nd == 0)


def compare(ours_root: str, ref_root: str) -> dict:
    ours = D.hash_tree(ours_root)
    ref = D.hash_tree(ref_root)
    rep = dict(a={}, b={}, missing=sorted(set(ref) - set(ours)), extra=sorted(set(ours) - set(ref)))
    for rel in sorted(set(ref) & set(ours)):
        a, b = os.path.join(ours_root, rel), os.path.join(ref_root, rel)
        row = dict(sha_equal=ours[rel]["sha256"] == ref[rel]["sha256"], bytes_ours=ours[rel]["bytes"],
                   bytes_ref=ref[rel]["bytes"])
        if rel.startswith(TABLES_A):
            if not row["sha_equal"]:
                if rel.endswith(".npy"):
                    row.update(npy_values_equal(a, b))
                elif rel.endswith(".txt"):
                    row.update(txt_report(a, b))
            row["equal"] = bool(row["sha_equal"] or row.get("values_equal") or row.get("equal"))
            rep["a"][rel] = row
        elif rel in REPORT_B:
            if not row["sha_equal"]:
                if rel.endswith(".npz"):
                    row.update(npz_report(a, b))
                elif rel.endswith(".txt"):
                    row.update(txt_report(a, b))
            rep["b"][rel] = row
        else:
            rep.setdefault("other", {})[rel] = row
    rep["a_ok"] = bool(rep["a"]) and all(r["equal"] for r in rep["a"].values()) and not [
        m for m in rep["missing"] if m.startswith(TABLES_A)]
    return rep
