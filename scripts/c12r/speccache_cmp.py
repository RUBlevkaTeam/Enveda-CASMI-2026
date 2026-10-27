"""c12-R k2: comparison of rebuilt files with the reference copies (docs/c12r-runbook.md §3.3, gates GS).

.npy -> byte equality (sha256); .parquet -> content: pandas DataFrame.equals after reading both (pyarrow Table.equals
if pandas cannot compare nested values); the arrow schema without metadata and the parquet sha (created_by / pandas
metadata, string vs large_string) are reported only. numpy / pandas /
pyarrow are imported inside the functions.
"""
from __future__ import annotations

import os
import re

import c12r_driver as D


def npy_same(a: str, b: str) -> dict:
    sa, sb = D.sha256_file(a), D.sha256_file(b)
    return dict(kind="npy", equal=sa == sb, sha_ours=sa, sha_ref=sb, bytes_ours=os.path.getsize(a),
                bytes_ref=os.path.getsize(b))


def parquet_same(a: str, b: str, max_cols: int = 10) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq
    sa, sb = D.sha256_file(a), D.sha256_file(b)
    ta, tb = pq.read_schema(a).remove_metadata(), pq.read_schema(b).remove_metadata()
    da, db = pd.read_parquet(a), pd.read_parquet(b)
    rep = dict(kind="parquet", sha_equal=sa == sb, sha_ours=sa, sha_ref=sb, schema_equal=ta.equals(tb),
               rows_ours=len(da), rows_ref=len(db), cols_ours=list(da.columns), cols_ref=list(db.columns))
    if not rep["schema_equal"]:                              # e.g. string vs large_string: report, content decides
        rep["schema_diff"] = {f.name: [str(f.type), str(tb.field(f.name).type) if f.name in tb.names else None]
                              for f in ta if f.name not in tb.names or not f.type.equals(tb.field(f.name).type)}
    try:
        pd_eq = bool(da.equals(db))
    except Exception as e:                                   # noqa: BLE001 (nested values): arrow decides
        pd_eq, rep["pandas_error"] = None, repr(e)
    rep["pandas_equal"] = pd_eq
    if pd_eq is None:
        rep["arrow_equal"] = bool(pq.read_table(a).equals(pq.read_table(b)))
    eq = bool(pd_eq if pd_eq is not None else rep["arrow_equal"])
    rep["equal"] = eq
    if not eq and list(da.columns) == list(db.columns) and len(da) == len(db):
        diff = {}
        for c in da.columns:
            x, y = da[c], db[c]
            if not x.equals(y):
                try:
                    ne = ~((x == y) | (x.isna() & y.isna()))
                    diff[c] = dict(n_diff=int(ne.sum()), first_rows=[int(i) for i in ne.values.nonzero()[0][:5]])
                except Exception as e:                       # noqa: BLE001 (object columns of lists etc.)
                    diff[c] = dict(n_diff=None, error=type(e).__name__)
            if len(diff) >= max_cols:
                break
        rep["diff_columns"] = diff
    return rep


def compare(ours: str, ref: str) -> dict:
    if not os.path.isfile(ref):
        return dict(equal=False, error=f"no reference {ref}")
    if not os.path.isfile(ours):
        return dict(equal=False, error=f"not built: {ours}")
    return parquet_same(ours, ref) if ours.endswith(".parquet") else npy_same(ours, ref)


SHA_LINE = re.compile(r"\b([0-9a-f]{64})\b\s+\**`?([\w./-]+)`?")


def readme_shas(path: str) -> dict:
    """sha256 list of casmi26-spec-cache/docs/README.md ('<sha>  <file>' lines) -> {basename: sha} (report only)."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            for m in SHA_LINE.finditer(ln):
                out[os.path.basename(m.group(2))] = m.group(1)
    return out
