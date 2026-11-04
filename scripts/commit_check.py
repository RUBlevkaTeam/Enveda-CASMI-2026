"""Commit check of a c-line (e006) kernel output: log markers + top-1 / list changes on the smoke molecules.

  python -I scripts/commit_check.py OUT --ref REF --preset {a0,b0,g5,e1mix} --sub NAME=SUBMISSION.csv [--sub …]
        [--param k=v …] [--name NEW] [--style detail|compact] [--ids hash|raw] [--spec checks.json]

Generalizes the committed checkers docs/c12r-records/c21/g5_check.py (G5 of c21, EXPERIMENTS §51) and
docs/c12r-records/c21r0/e1mix_check.py (c21r0 / c21o / c21od, §52) with the same log parser and error scan:
  - preset g5   reproduces docs/c12r-records/c21/g5_check.txt
                (`OUT=c21_v1 --ref c19_v2 --sub c19=c19_v2/submission.csv --ids raw`);
  - preset e1mix (--param fe3=… ranker=… res=bundle|v4b) reproduces docs/c12r-records/{c21o,c21od,c21r0}/check.txt
                (`--sub c19=c19_v2/submission.csv --sub c21=c21_v1/submission.csv --ids raw`);
  - presets a0 / b0: the markers of the A0 / B0 card (EXPERIMENTS §54).
OUT is the downloaded output (kernel *.log, submission.csv); REF supplies the smoke ids (keys of REF/eng_lists.json).
Each --sub is a reference submission: f12 = smoke molecules whose top-1 changed, smoke lists changed, non-smoke rows
changed. Molecule ids are printed as sha256(id)[:10] (--ids hash, default: what may go into git) or raw (--ids raw,
needed only to reproduce the old records, which predate the hashed-id rule).
Exit code 0 iff every check passes (f12 is reported, not gated: the cards allow ±1 molecule).

Check kinds (--spec JSON list, or the presets): {"name", "find": regex, "contains": [str], "regex": [regex],
"endswith": str} — the first log record matching `find` must exist and satisfy the rest; {"name", "absent": regex};
{"name", "order": [regex_a, regex_b]} — both present, a first; {"name", "errors": true} — the error scan.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys

LOG_RE = re.compile(r'"stream_name":"(\w+)","time":([0-9.]+),"data":"((?:[^"\\]|\\.)*)"')
ERR_RE = re.compile(r"Traceback|Error\b|FAILED|status': 'error|UPSTREAM FAIL")
ERR_SKIP = "error_ppm"
E1_DET = "d914bf9d5eb5"
V4B_MANIFEST, V4B_RUN = "d393162faa93", "db00d425"
OWN_ICE, OWN_GL = "c3474e9c079be665", "4e0199a82f6e3f83"     # casmi-icr / casmi-glr manifest sha256 (c19–c21)


def g5_checks() -> list:
    return [dict(name="guard_armed", find=r"V4B-OWN GUARD armed"),
            dict(name="ahmed_sha_93", find=r"AHMED-SHA OK", contains=["AHMED-SHA OK: 93 files"]),
            dict(name="guard_before_ahmed_sha", order=[r"V4B-OWN GUARD armed", r"AHMED-SHA OK"]),
            dict(name="e1_det", find=r"E1-DET", contains=[E1_DET]),
            dict(name="bundle", find=r"V4B-OWN: bundle", contains=[V4B_MANIFEST, V4B_RUN]),
            dict(name="engine1", find=r"V4B-OWN: Engine 1 on", contains=["fe_Dp.pt", "ranker_R1.pkl"],
                 regex=[r"violations\s+0\b"]),
            dict(name="no_guard_violation_lines", absent=r"V4B-OWN GUARD violation"),
            dict(name="no_errors", errors=True)]


def e1mix_checks(fe3: str, ranker: str, res: str) -> list:
    if res not in ("bundle", "v4b"):
        raise ValueError(f"e1mix res must be bundle or v4b, not {res!r}")
    want_res = "v4b_own/res" if res == "bundle" else "fe_v4/res"
    return [dict(name="ahmed_sha_95", find=r"AHMED-SHA OK", contains=["AHMED-SHA OK: 95 files"]),
            dict(name="e1_det", find=r"E1-DET", contains=[E1_DET]),
            dict(name="mix_setup", find=r"E1-MIX: \{", contains=[f"'{fe3}'", f"/{ranker}", want_res]),
            dict(name="mix_engine", find=r"E1-MIX: Engine 1 on", contains=[f"'{fe3}'", f"+ {ranker}"]),
            dict(name="derivation_self_test_0", find=r"derivation prior self-test mismatches", endswith=": 0"),
            dict(name="no_v4b_own_lines", absent=r"V4B-OWN"),
            dict(name="no_errors", errors=True)]


def a4r_checks() -> list:
    """c20 / A0 / B0: OURS = A4R from the Kaggle-trained casmi-train-a4ptrain, own ICE / GL as in c19–c21."""
    return [dict(name="ours_input_a4ptrain", find=r"ours input:", contains=["casmi-train-a4ptrain"]),
            dict(name="model_a4r", find=r"\| model: A4", contains=["| model: A4R"]),
            dict(name="own_ice", find=r"^OWN-ICE ", contains=["'kind': 'own'", OWN_ICE]),
            dict(name="own_gl", find=r"^OWN-GL ", contains=["'kind': 'own'", OWN_GL])]


def a0_checks() -> list:
    return [dict(name="ahmed_sha_95", find=r"AHMED-SHA OK", contains=["AHMED-SHA OK: 95 files"]),
            dict(name="e1_det", find=r"E1-DET", contains=[E1_DET])] + a4r_checks() + [
            dict(name="no_v4b_own_lines", absent=r"V4B-OWN"),
            dict(name="no_e1_mix_lines", absent=r"E1-MIX"),
            dict(name="no_errors", errors=True)]


def b0_checks() -> list:
    g5 = g5_checks()
    return g5[:-1] + a4r_checks() + [dict(name="no_e1_mix_lines", absent=r"E1-MIX"), g5[-1]]


# name -> (checks(params), style, verdict label, default NEW name, required params)
PRESETS = {
    "g5": (lambda p: g5_checks(), "detail", "G5", "c21", ()),
    "e1mix": (lambda p: e1mix_checks(p["fe3"], p["ranker"], p["res"]), "compact", "G", "new", ("fe3", "ranker", "res")),
    "a0": (lambda p: a0_checks(), "compact", "A0", "a0", ()),
    "b0": (lambda p: b0_checks(), "compact", "B0", "b0", ()),
}


def read_log(out: str) -> list:
    """[(stream, time, text)] of the first *.log in OUT (the kaggle CLI JSON-array log)."""
    logs = [os.path.join(out, f) for f in sorted(os.listdir(out)) if f.endswith(".log")]
    if not logs:
        raise SystemExit(f"no *.log in {out}")
    lines = []
    with open(logs[0], encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            for m in LOG_RE.finditer(raw):
                lines.append((m.group(1), float(m.group(2)), json.loads('"' + m.group(3) + '"')))
    return lines


def first(text: list, pat: str):
    for i, t in enumerate(text):
        if re.search(pat, t):
            return i, t.strip()[:400]
    return None, None


def error_lines(text: list) -> list:
    return [t.strip()[:300] for t in text if ERR_RE.search(t) and ERR_SKIP not in t]


def run_checks(text: list, checks: list) -> dict:
    """-> {name: (ok, info)} in check order."""
    res = {}
    for c in checks:
        name = c["name"]
        if c.get("errors"):
            bad = error_lines(text)
            res[name] = (not bad, bad[:8])
        elif "absent" in c:
            _, t = first(text, c["absent"])
            res[name] = (t is None, t)
        elif "order" in c:
            ia, _ = first(text, c["order"][0])
            ib, _ = first(text, c["order"][1])
            res[name] = (ia is not None and ib is not None and ia < ib, f"{ia} < {ib}")
        elif "find" in c:
            _, t = first(text, c["find"])
            ok = (t is not None and all(s in t for s in c.get("contains", ()))
                  and all(re.search(r, t) is not None for r in c.get("regex", ()))
                  and ("endswith" not in c or t.endswith(c["endswith"])))
            res[name] = (ok, t)
        else:
            raise ValueError(f"check {name!r}: no find / absent / order / errors")
    return res


def read_sub(path: str) -> dict:
    with open(path, newline="") as fh:
        return {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(fh)}


def hid(m: str) -> str:
    return hashlib.sha256(m.encode()).hexdigest()[:10]


def report(out: str, ref: str, checks: list, subs: list, *, style: str = "compact", label: str = "G",
           new_name: str = "new", ids: str = "hash") -> tuple[list, bool]:
    """-> (output lines, all checks passed)."""
    show = (lambda m: m) if ids == "raw" else hid
    lines_log = read_log(out)
    text = [t for _, _, t in lines_log]
    res = run_checks(text, checks)
    lines = [("PASS " if ok else "FAIL ") + k + " | " + str(info) for k, (ok, info) in res.items()]
    smoke = list(json.load(open(os.path.join(ref, "eng_lists.json"))))
    b = read_sub(os.path.join(out, "submission.csv"))
    bases = [(n, read_sub(p)) for n, p in subs]
    for n, a in bases:
        if set(a) != set(b):
            raise SystemExit(f"molecule ids differ: {n} {len(a)} vs new {len(b)} "
                             f"(only in {n} {len(set(a) - set(b))}, only in new {len(set(b) - set(a))})")
    if style == "detail":
        lines.append(f"log end t = {round(lines_log[-1][1]) if lines_log else None} s")
        for n, a in bases:
            if len(bases) > 1:
                lines.append(f"== vs {n}")
            lines.append(f"smoke ids: {len(smoke)}")
            f12 = [show(m) for m in smoke if a[m][0] != b[m][0]]
            lists = [show(m) for m in smoke if a[m] != b[m]]
            lines.append(f"f12 (top-1 changed on smoke): {len(f12)} {f12}")
            lines.append(f"smoke lists changed: {len(lists)} {lists}")
            for m in smoke:
                ra, rb = a[m], b[m]
                pos = [rb.index(x) + 1 if x in rb else None for x in ra[:3]]
                lines.append(f"  {show(m)}: {n} top1..3 -> {new_name} ranks {pos}; len {len(ra)}->{len(rb)}")
            other = [m for m in a if m not in smoke and a[m] != b[m]]
            lines.append(f"non-smoke rows changed: {len(other)}")
    elif style == "compact":
        for n, a in bases:
            f12 = [show(m) for m in smoke if a[m][0] != b[m][0]]
            lists = [m for m in smoke if a[m] != b[m]]
            other = [m for m in a if m not in smoke and a[m] != b[m]]
            lines.append(f"vs {n}: f12 {len(f12)} {f12}; smoke lists changed {len(lists)}; "
                         f"non-smoke rows changed {len(other)}")
    else:
        raise ValueError(f"style {style!r}")
    ok = all(v for v, _ in res.values())
    lines.append(f"{label}: " + ("PASS" if ok else "FAIL"))
    return lines, ok


def _kv(items: list, what: str) -> list:
    out = []
    for x in items:
        if "=" not in x:
            raise SystemExit(f"{what} must be NAME=VALUE: {x!r}")
        k, v = x.split("=", 1)
        out.append((k, v))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="downloaded kernel output (kernel *.log, submission.csv)")
    ap.add_argument("--ref", required=True, help="reference output: smoke ids = keys of REF/eng_lists.json")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--spec", default=None, help="JSON list of checks instead of the preset's")
    ap.add_argument("--sub", action="append", default=[], help="NAME=path of a reference submission.csv (repeatable)")
    ap.add_argument("--param", action="append", default=[], help="preset parameter k=v (e1mix: fe3, ranker, res)")
    ap.add_argument("--name", default=None, help="name of OUT in the detail lines (default: the preset's)")
    ap.add_argument("--style", choices=("detail", "compact"), default=None)
    ap.add_argument("--label", default=None, help="verdict label (default: the preset's)")
    ap.add_argument("--ids", choices=("hash", "raw"), default="hash")
    a = ap.parse_args(argv)
    if not a.preset and not a.spec:
        ap.error("--preset or --spec")
    params = dict(_kv(a.param, "--param"))
    style, label, name = "compact", "G", "new"
    checks = None
    if a.preset:
        fn, style, label, name, need = PRESETS[a.preset]
        miss = [k for k in need if k not in params]
        if miss:
            ap.error(f"preset {a.preset} needs --param {', '.join(f'{k}=…' for k in miss)}")
        checks = fn(params)
    if a.spec:
        with open(a.spec, encoding="utf-8") as fh:
            checks = json.load(fh)
    lines, ok = report(a.out, a.ref, checks, _kv(a.sub, "--sub"), style=a.style or style, label=a.label or label,
                       new_name=a.name or name, ids=a.ids)
    for ln in lines:
        print(ln)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
