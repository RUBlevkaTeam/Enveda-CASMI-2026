"""c12-R: parsers of ahmed's DreamsFP trainer stdout (train_dreams_fp.py:243–255, :260–262, :240, :307–308) and the
probe gates GP1 (docs/c12r-runbook.md §3.5). Pure text processing, stdlib only; tested on ahmed's own logs."""
from __future__ import annotations

import json
import math
import re
import statistics

STEP = re.compile(r"^step (\d+) bce (\S+) ctr (\S+) top1 (\S+) el (\S+) gn (\S+) lr (\S+)/(\S+) (\d+)s (\d+) spec/s "
                  r"maxmem ([\d.]+)/([\d.]+) GB$")
VAL = re.compile(r"^\s+VAL step (\d+): (\S+) ([\d.]+) \S+-merged ([\d.]+) nplib ([\d.]+)")
NONFIN = re.compile(r"^non-finite grad at step (\d+), skipped")
DONE = re.compile(r"^\[dfp\] done (\{.*\})$")
HEAD_PREFIX = ("[Data]", "[dfp]", "[dreams]")


def _f(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return float("nan")


def parse(lines) -> dict:
    """-> {head: first header lines (before the first step line), steps: [{step, bce, ctr, top1, el, gn, secs, spec_s,
    maxmem, reserved}], val: [{step, np, np_merged, nplib}], nonfinite: [steps], done: dict | None, stop: [lines]}."""
    out = dict(head=[], steps=[], val=[], nonfinite=[], done=None, stop=[], evaluator=[])
    for ln in (x.rstrip("\r\n") for x in lines):
        m = STEP.match(ln)
        if m:
            out["steps"].append(dict(step=int(m.group(1)), bce=_f(m.group(2)), ctr=_f(m.group(3)), top1=_f(m.group(4)),
                                     el=_f(m.group(5)), gn=_f(m.group(6)), secs=int(m.group(9)),
                                     spec_s=int(m.group(10)), maxmem=float(m.group(11)), reserved=float(m.group(12))))
            continue
        m = VAL.match(ln)
        if m:
            out["val"].append(dict(step=int(m.group(1)), tag=m.group(2), np=float(m.group(3)),
                                   np_merged=float(m.group(4)), nplib=float(m.group(5))))
            continue
        m = NONFIN.match(ln)
        if m:
            out["nonfinite"].append(int(m.group(1)))
            continue
        m = DONE.match(ln)
        if m:
            out["done"] = json.loads(m.group(1))
            continue
        if ln.startswith(("kill rule:", "max_minutes")):
            out["stop"].append(ln)
        elif ln.startswith("[Evaluator]"):
            out["evaluator"].append(ln)
        elif ln.startswith(HEAD_PREFIX) and not out["steps"] and not ln.startswith("[dfp] done"):
            out["head"].append(ln)
    return out


def median_speed(p: dict, from_step: int = 100):
    v = [s["spec_s"] for s in p["steps"] if s["step"] >= from_step]
    return float(statistics.median(v)) if v else None


def finite_losses(p: dict) -> bool:
    return all(math.isfinite(s[k]) for s in p["steps"] for k in ("bce", "ctr", "el"))


def skips_ok(steps, window: int = 1000, max_per_window: int = 3) -> bool:
    """GP1(б), amended 28.10 by the user: GradScaler skips are allowed (the first overflow comes as gn grows on warmup,
    k3 v1: one at step 213), but at most `max_per_window` in any `window` consecutive steps and never on adjacent steps."""
    s = sorted(steps)
    if any(b - a <= 1 for a, b in zip(s, s[1:])):
        return False
    return all(sum(1 for y in s[i:] if y < x + window) <= max_per_window for i, x in enumerate(s))


def p0_parity(ours: dict, ref: dict, neg_stats, tol=(0.01, 0.03, 0.03)) -> dict:
    """GP1(a): header lines 1–5 verbatim; neg_stats exact for 43 drawn batches (else sum in 8064·[40, 44], [1] == 0);
    steps 10–40 within |Δbce| ≤ 0.01, |Δctr| ≤ 0.03, |Δel| ≤ 0.03 when there were no skipped steps (else report)."""
    head_ok = ours["head"][:5] == ref["head"][:5] and len(ours["head"]) >= 5
    ns = [int(x) for x in (neg_stats or [])]
    per = 128 * 63
    if ns and sum(ns) == per * 43:
        neg_ok = ns == [206916, 0, 139836]
    else:
        neg_ok = bool(ns) and per * 40 <= sum(ns) <= per * 44 and sum(ns) % per == 0 and ns[1] == 0
    rs = {s["step"]: s for s in ref["steps"]}
    deltas = {}
    for s in ours["steps"]:
        r = rs.get(s["step"])
        if r:
            deltas[s["step"]] = dict(bce=s["bce"] - r["bce"], ctr=s["ctr"] - r["ctr"], el=s["el"] - r["el"])
    loss_ok = (set(deltas) == set(rs) and all(abs(d["bce"]) <= tol[0] and abs(d["ctr"]) <= tol[1]
                                               and abs(d["el"]) <= tol[2] for d in deltas.values()))
    skipped = len(ours["nonfinite"])
    ok = head_ok and neg_ok and (loss_ok or skipped > 0)
    return dict(ok=ok, head_ok=head_ok, head_ours=ours["head"][:5], head_ref=ref["head"][:5], neg_stats=ns,
                neg_ok=neg_ok, loss_ok=loss_ok, loss_checked=skipped == 0, deltas=deltas, skipped=skipped)


def p1_parity(ours: dict, ref: dict) -> dict:
    """GP1(a′): header lines 1–4 = pilot_d1.txt:1–4; line 5 the same except 'attn fp32 True' (ours) / False (ahmed);
    the mean of the 50-step windows up to step 200 against pilot_d1.txt:6 (report, tolerances as P0)."""
    h, r = ours["head"], ref["head"]
    head_ok = (len(h) >= 5 and len(r) >= 5 and h[:4] == r[:4] and "attn fp32 True" in h[4]
               and h[4].replace("attn fp32 True", "attn fp32 False") == r[4])
    win = [s for s in ours["steps"] if s["step"] <= 200]
    r200 = next((s for s in ref["steps"] if s["step"] == 200), None)
    mean = {k: (sum(s[k] for s in win) / len(win)) if win else None for k in ("bce", "ctr", "top1", "el")}
    delta = {k: (mean[k] - r200[k]) if (r200 and mean[k] is not None) else None for k in mean}
    within = bool(r200 and win and abs(delta["bce"]) <= 0.01 and abs(delta["ctr"]) <= 0.03 and abs(delta["el"]) <= 0.03)
    return dict(ok=head_ok, head_ok=head_ok, head_ours=h[:5], head_ref=r[:5], window_steps=[s["step"] for s in win],
                mean_to_200=mean, ref_200=r200, delta=delta, within_p0_tolerances=within)
