"""A/A comparison of two c-line (e006) commit outputs: REF (e.g. artifacts/aa_refs/c19_v2) against NEW.

  python -I scripts/compare_aa.py REF NEW [--expect-diff F[,F…]] [--must-equal F[,F…]] [--with-csv] [--width N]

Restored 04.11 (the scratchpad original was lost on 31.10) from the committed records; with the defaults and
`--width 260` / `--width 200` it reproduces docs/c12r-records/{c21,c21o,c21od,c21r0}/aa_vs_c19v2.txt byte for byte
(those records were cut with `| cut -c1-260` / `-c1-200`; the output is ASCII, so characters = bytes).

Output, one line per file present on both sides (*.json, *.txt; *.csv only with --with-csv), sorted by path:
  SAME f | SAME-CONTENT f (JSON equal, bytes differ: key order) | DIFF f <tag>
  tag = "(MUST BE EQUAL)" for MUST-EQUAL files, "(EXPECTED)" for files matched by --expect-diff, else empty.
  Under a JSON DIFF: the differing leaves as sorted paths /a/b[i] with repr cut to 90 chars, the first 12, then
  "... N leaves differ". Files that hold test candidate SMILES / scores (e004_candidate_inputs, gl/ice/n1 in/out,
  *_lists.json, *.csv) never print leaves or content.
Then LOG lines: for each of 10 markers, the first log record of NEW containing it (raw JSON text, literal \\n -> " | "),
and "MUST-EQUAL violations: [...]" (MUST-EQUAL files that DIFF and are not expected).
Exit code 0 iff there are no violations and no file is only on one side; else 1.

MUST-EQUAL default (runbook §4 p.6): e004_candidate_inputs, experiment_audit_factorial, eng_lists, gl/n1 in/out,
ours_lists(_conf), pc_lists; with --with-csv also submission.csv and submission_e006.csv.
--expect-diff takes names or fnmatch patterns (ours_lists*.json): their DIFF is expected and not a violation; expected
files that came out SAME are listed in an extra "EXPECTED DIFF but SAME" line (only when --expect-diff is given).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys

MUST = ("e004_candidate_inputs.json", "experiment_audit_factorial.json", "eng_lists.json", "gl_work/gl_in.json",
        "gl_work/gl_out.json", "n1_work/n1_in.json", "n1_work/n1_out.json", "ours_lists.json", "ours_lists_conf.json",
        "pc_lists.json")
MUST_CSV = ("submission.csv", "submission_e006.csv")
SECRET = re.compile(r"(^|/)(e004_candidate_inputs\.json|(gl|ice|n1)_(in|out)\.json|[^/]*_lists\.json|[^/]*\.csv)$")
MARKERS = ("E004_PREFLIGHT", "OWN-GL ", "[N1] code:", "N1A:", "GL rerank stats", "CLAW STAGE SCORED",
           '\\"submission_sha256\\"', "{'experiment': 'metric_identity_fusion'", "E004_VERIFICATION",
           "FACTORIAL_VERIFICATION")
REPR_W, NLEAF = 90, 12
SEGMENT = re.compile(r'"data":"((?:[^"\\]|\\.)*)"')


def files(d: str, with_csv: bool = False) -> set:
    ext = (".json", ".txt", ".csv") if with_csv else (".json", ".txt")
    out = set()
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.relpath(os.path.join(r, f), d).replace(os.sep, "/")
            if p.endswith(ext):
                out.add(p)
    return out


def leaves(x, path=""):
    if isinstance(x, dict):
        for k in x:
            yield from leaves(x[k], f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def short(v) -> str:
    return repr(v)[:REPR_W]


def matches(f: str, pats) -> bool:
    return any(f == p or fnmatch.fnmatchcase(f, p) for p in pats)


def log_lines(new: str, markers=MARKERS) -> list:
    """First record of the NEW kernel log (the first *.log in sorted order) containing each marker."""
    logs = [os.path.join(new, x) for x in sorted(os.listdir(new)) if x.endswith(".log")]
    if not logs:
        return []
    with open(logs[0], encoding="utf-8", errors="replace") as fh:
        segs = SEGMENT.findall(fh.read())
    out = []
    for m in markers:
        for seg in segs:
            if m in seg:
                out.append("LOG " + seg.replace("\\n", " | "))
                break
    return out


def compare(ref: str, new: str, expect=(), must=MUST, with_csv: bool = False) -> tuple[list, dict]:
    """-> (output lines, summary {only_ref, only_new, same, same_content, diff, violations, expected_diff,
    expected_same})."""
    must = set(must) | (set(MUST_CSV) if with_csv else set())
    a, b = files(ref, with_csv), files(new, with_csv)
    lines = [f"only in ref: {sorted(a - b)}", f"only in new: {sorted(b - a)}"]
    s = dict(only_ref=sorted(a - b), only_new=sorted(b - a), same=[], same_content=[], diff=[], violations=[],
             expected_diff=[], expected_same=[])
    for f in sorted(a & b):
        with open(os.path.join(ref, f), "rb") as fa, open(os.path.join(new, f), "rb") as fb:
            ra, rb = fa.read(), fb.read()
        exp = matches(f, expect)
        tag = "(EXPECTED)" if exp else ("(MUST BE EQUAL)" if f in must else "")
        if ra == rb:
            lines.append(f"SAME {f}")
            s["same"].append(f)
            if exp:
                s["expected_same"].append(f)
            continue
        ja = jb = None
        if f.endswith(".json"):
            ja, jb = json.loads(ra), json.loads(rb)
            if ja == jb:
                lines.append(f"SAME-CONTENT {f} (key order differs: worker completion order)")
                s["same_content"].append(f)
                if exp:
                    s["expected_same"].append(f)
                continue
        s["diff"].append(f)
        if exp:
            s["expected_diff"].append(f)
        elif f in must:
            s["violations"].append(f)
        lines.append(f"DIFF {f} {tag}")
        if ja is None:
            continue
        if SECRET.search(f):
            lines.append("    (leaf diffs omitted: test candidate SMILES / scores)")
            continue
        la, lb = dict(leaves(ja)), dict(leaves(jb))
        d = sorted(k for k in set(la) | set(lb) if la.get(k, "<absent>") != lb.get(k, "<absent>"))
        for k in d[:NLEAF]:
            lines.append(f"    {k} {short(la.get(k, '<absent>'))} -> {short(lb.get(k, '<absent>'))}")
        if len(d) > NLEAF:
            lines.append(f"    ... {len(d)} leaves differ")
    lines += log_lines(new)
    if expect:
        lines.append(f"EXPECTED DIFF but SAME: {s['expected_same']}")
    lines.append(f"MUST-EQUAL violations: {s['violations']}")
    return lines, s


def _csv_list(x: str | None) -> list:
    return [p for p in (x or "").split(",") if p]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--expect-diff", action="append", default=[],
                    help="file names or fnmatch patterns whose DIFF is expected (comma-separated, repeatable)")
    ap.add_argument("--must-equal", default=None, help="replace the MUST-EQUAL list (comma-separated)")
    ap.add_argument("--with-csv", action="store_true", help="also compare *.csv (SAME / DIFF only, never content)")
    ap.add_argument("--width", type=int, default=0, help="cut every output line to N characters (records: 260 / 200)")
    a = ap.parse_args(argv)
    for d in (a.ref, a.new):
        if not os.path.isdir(d):
            ap.error(f"not a directory: {d}")
    expect = [p for x in a.expect_diff for p in _csv_list(x)]
    must = _csv_list(a.must_equal) if a.must_equal is not None else MUST
    lines, s = compare(a.ref, a.new, expect, must, a.with_csv)
    for ln in lines:
        print(ln[: a.width] if a.width > 0 else ln)
    return 0 if not s["violations"] and not s["only_ref"] and not s["only_new"] else 1


if __name__ == "__main__":
    sys.exit(main())
