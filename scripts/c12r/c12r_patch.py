"""c12-R: byte-level patches of ahmed's files (docs/c12r-runbook.md §2.1). Stdlib only; runs inside the Kaggle kernels
(embedded into run.py by scripts/prepare_kaggle_c12r.py) and in tests/test_prepare_c12r.py on the local text copy.

A patch set is applied to the ORIGINAL bytes of one file:
  1. sha256(original) must equal the pin, else PatchError ("PATCH FAIL");
  2. every anchor `old` is one line fragment without EOL and occurs exactly once in the original bytes;
  3. the EOL of the line holding the anchor (b'\\r\\n' or b'\\n') joins the lines of `new` (a list of lines);
     a multi-line `new` requires the anchor to end at that EOL (whole-line or line-tail anchors only);
  4. the expected 1-based line number of each anchor (counted in the original) must match;
  5. the result must parse (ast) as UTF-8 Python and its sha256 must equal the pinned `sha_after`.
Nothing here imports or executes the patched code.
"""
from __future__ import annotations

import ast
import hashlib


class PatchError(Exception):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def locate(data: bytes, old: str) -> dict:
    """Anchor `old` in `data`: count must be 1. -> {pos, end, line (1-based), eol (bytes)}."""
    ob = old.encode("utf-8")
    if not ob or b"\n" in ob or b"\r" in ob:
        raise PatchError(f"anchor must be one non-empty line fragment: {old!r}")
    n = data.count(ob)
    if n != 1:
        raise PatchError(f"anchor count {n} != 1: {old[:80]!r}")
    pos = data.index(ob)
    end = pos + len(ob)
    nl = data.find(b"\n", end)
    if nl < 0:
        eol, line_end = b"", len(data)
    elif nl > 0 and data[nl - 1:nl] == b"\r":
        eol, line_end = b"\r\n", nl - 1
    else:
        eol, line_end = b"\n", nl
    return dict(pos=pos, end=end, line=data[:pos].count(b"\n") + 1, eol=eol, line_end=line_end)


def apply(data: bytes, spec: dict, check_sha_after: bool = True) -> tuple[bytes, list[dict]]:
    """Apply one file's patch set `spec` = {file, orig_sha, sha_after, patches: [{id, line, old, new: [lines]}]} to the
    original bytes `data`. -> (patched bytes, report rows {id, file, line, eol}). Raises PatchError."""
    fn = spec["file"]
    got = sha256_bytes(data)
    if got != spec["orig_sha"]:
        raise PatchError(f"PATCH FAIL {fn}: sha256 {got[:16]} != pin {spec['orig_sha'][:16]}")
    hits = []
    for p in spec["patches"]:
        try:
            loc = locate(data, p["old"])
        except PatchError as e:
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: {e}") from None
        if p.get("line") is not None and loc["line"] != p["line"]:
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: anchor at line {loc['line']} != {p['line']}")
        new = p["new"]
        if isinstance(new, str) or not new:
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: new must be a non-empty list of lines")
        if len(new) > 1 and loc["end"] != loc["line_end"]:
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: multi-line new needs an anchor that ends its line")
        if len(new) > 1 and not loc["eol"]:
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: multi-line new on the last line without EOL")
        if any(("\n" in s or "\r" in s) for s in new):
            raise PatchError(f"PATCH FAIL {p['id']} {fn}: new lines must not contain EOL characters")
        rep = loc["eol"].join(s.encode("utf-8") for s in new)
        hits.append((loc["pos"], loc["end"], rep, p["id"], loc))
    hits.sort()
    for a, b in zip(hits, hits[1:]):
        if a[1] > b[0]:
            raise PatchError(f"PATCH FAIL {fn}: anchors {a[3]} and {b[3]} overlap")
    out, last = [], 0
    for pos, end, rep, _, _ in hits:
        out.append(data[last:pos]); out.append(rep); last = end
    out.append(data[last:])
    res = b"".join(out)
    try:
        ast.parse(res.decode("utf-8"), filename=fn)
    except (SyntaxError, UnicodeDecodeError) as e:
        raise PatchError(f"PATCH FAIL {fn}: patched file does not parse: {e}") from None
    after = sha256_bytes(res)
    if check_sha_after and after != spec["sha_after"]:
        raise PatchError(f"PATCH FAIL {fn}: sha256 after {after[:16]} != pin {str(spec['sha_after'])[:16]}")
    rows = [dict(id=pid, file=fn, line=loc["line"], eol="CRLF" if loc["eol"] == b"\r\n" else "LF")
            for _, _, _, pid, loc in hits]
    return res, rows


def patch_file(path: str, spec: dict, log=print) -> dict:
    """In-place byte patch of a copied file (never a link into /kaggle/input). -> manifest row."""
    with open(path, "rb") as f:
        data = f.read()
    res, rows = apply(data, spec)
    with open(path, "wb") as f:
        f.write(res)
    for r in rows:
        log(f"PATCH {r['id']} {r['file']}:{r['line']} ({r['eol']}) {spec['orig_sha'][:12]} -> {spec['sha_after'][:12]}")
    return dict(file=spec["file"], variant=spec.get("variant", ""), path=path, sha_before=spec["orig_sha"],
                sha_after=sha256_bytes(res), patches=[r["id"] for r in rows],
                lines={r["id"]: r["line"] for r in rows})
