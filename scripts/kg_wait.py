"""The single Kaggle waiter of a session (docs/c12r-runbook.md §5.3). Every `kaggle` call goes through one lock with
>= 30 s between calls; 429 / Too Many Requests -> random pause 60–120 s and retry; a kernel is polled at most every
120 s; the terminal state is only the regex KernelWorkerStatus.(COMPLETE|ERROR|CANCEL…) (never a bare "ERROR").

  python scripts/kg_wait.py add-kernel kratosyan/casmi-c12r-snap --out <new dir>    # queue a kernel
  python scripts/kg_wait.py add-kernel kratosyan/casmi26-e006-a0 --out artifacts/aa_refs/a0_v1 --cline   # c-line commit
  python scripts/kg_wait.py add-submission "c20 " --out <new dir>                   # queue a submission score
  python scripts/kg_wait.py call -- kernels push -p <folder>                        # one serialized kaggle call
  python scripts/kg_wait.py run          # (run_in_background) poll until the queue is empty, one summary line per ref
State (queue.json, kaggle.lock) in --state / $KG_WAIT_DIR, default artifacts/kg_wait (gitignored, survives reboots;
one shared state dir for all agents of a session, so the >= 30 s rule holds across them).

After COMPLETE: `kernels output <ref> -p <out> --file-pattern SMALL` with up to 5 attempts until manifest.json and
gates.json are there (errors are printed, never swallowed); after ERROR / CANCEL only the log. c-line (e006) commits
write neither: `--cline` = `--pattern CLINE --require submission.csv,run_manifest.json` (top-level json / csv / txt and
gl|ice|n1_work/*.json — the A/A set of scripts/compare_aa.py, not the ice_site wheels). The listing is paged with
--page-size 200 (the CLI default 20 took > 500 s for the c19 listing, 200 took 24 s, 04.11); CLI 2.2.4 follows
next_page_token itself when no --page-token is given (kaggle_api_extended.py
kernels_output: `while token and page_token is None`); should a CLI print "Next page token: …" instead, the token is
followed here (output_pages), so manifest / gates are found however long the listing is. The access token is never
read or printed here (the kaggle CLI reads it itself).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
STATE = Path(os.environ.get("KG_WAIT_DIR") or ROOT / "artifacts" / "kg_wait")   # queue / lock (runbook: $S/c12r)
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
TERMINAL = re.compile(r"KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL\w*)")
RATE = re.compile(r"Too Many Requests|\b429 Client Error|HTTP Error 429|status[_ ]code[ :=]+429|\(429\)", re.I)
# small records of our kernels (kernels output matches with re.search on the published path, e.g. out/manifest.json).
# k0 release needs tc_sha / sc_sha / a4r_sha; k3 / k4c decisions need probe_sim / probe_sim_cpu / interference; k7–k9:
# gv / gv2 / g2 / gr_d / g3 / g3_od / g4 / g4b, *_report, feats_O_links, the evalfe tables eval/<tag>.json (not the base OOF
# cache .npy or *_rr.parquet), ranker_R0 / R1 .json and the bundle's MANIFEST.json (k9 out/v4b_own/). Never fetched: the
# k0 snapshot (out/snap/**: ahmed's 363 files, including his own *_summary.json / *.log / *.txt) and data text files under
# res/** (fragnet stageB.txt, frag2 caps.txt).
SMALL = (r"^(?!(?:out/)?snap/)(?:.*/)?(?:manifest|MANIFEST|gates|[^/]*_summary|[^/]*_report|[^/]*_sha|zenodo_record|"
         r"record|g1|g1_control|meta_cmp|gv_probe|sim_plan|watchdog|probe_sim|probe_sim_cpu|interference|gv|gv_p\d|gv_pass_p\d|"
         r"g2|gr_d|g3|g3_od|g4|g4b|feats_O_links|ranker_R\d|dview_Dp_p\d)\.json$"
         r"|^(?:out/)?eval/[^/]+\.json$"
         r"|^(?!(?:out/)?(?:snap|res|v4b_own/res)/)(?:.*/)?[^/]+\.(?:log|txt)$")
# c-line commit outputs (scripts/compare_aa.py, scripts/commit_check.py); the kernel log is written by the CLI itself
CLINE = r"^(?:[^/]+\.(?:json|csv|txt)|(?:gl|ice|n1)_work/[^/]+\.json)$"
CLINE_REQUIRE = ("submission.csv", "run_manifest.json")
PAGE_SIZE = 200                                   # the API maximum
MIN_GAP, POLL_GAP = 30.0, 120.0
NEXT_PAGE = re.compile(r"Next page token: (\S+)")
MAX_PAGES = 100


def paths(state: Path = STATE):
    state.mkdir(parents=True, exist_ok=True)
    return state / "queue.json", state / "kaggle.lock", state / "kaggle.last"


def kaggle(args: list, state: Path = STATE, retries: int = 5, kaggle_bin: str = KAGGLE) -> subprocess.CompletedProcess:
    """One kaggle CLI call under the session lock, >= MIN_GAP s after the previous one; 429 -> pause and retry."""
    _, lock, last = paths(state)
    for attempt in range(retries):
        with open(lock, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                prev = float(last.read_text()) if last.is_file() else 0.0
            except ValueError:
                prev = 0.0
            gap = time.time() - prev
            if gap < MIN_GAP:
                time.sleep(MIN_GAP - gap)
            r = subprocess.run([kaggle_bin] + list(args), capture_output=True, text=True)
            last.write_text(str(time.time()))
            fcntl.flock(lf, fcntl.LOCK_UN)
        if RATE.search(r.stdout + r.stderr):
            pause = random.uniform(60, 120)
            print(f"[kg_wait] 429 on {' '.join(args[:2])}: pause {pause:.0f}s (attempt {attempt + 1})", flush=True)
            time.sleep(pause)
            continue
        return r
    return r


def load_queue(state: Path = STATE) -> list:
    q, _, _ = paths(state)
    return json.loads(q.read_text()) if q.is_file() else []


def save_queue(items: list, state: Path = STATE) -> None:
    q, lock, _ = paths(state)
    tmp = q.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1))
    tmp.replace(q)


def add(item: dict, state: Path = STATE) -> list:
    _, lock, _ = paths(state)
    with open(str(lock) + ".q", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        items = load_queue(state)
        if any(i.get("ref") == item.get("ref") and i.get("prefix") == item.get("prefix") for i in items):
            raise SystemExit(f"already queued: {item}")
        items.append(dict(item, added=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), last_poll=0.0))
        save_queue(items, state)
    return items


def terminal_status(text: str):
    m = TERMINAL.search(text)
    return m.group(1) if m else None


def fresh_dir(out: str) -> Path:
    p = Path(out)
    if p.exists() and any(p.iterdir()):
        k = 2
        while Path(f"{out}-{k}").exists():
            k += 1
        p = Path(f"{out}-{k}")
    p.mkdir(parents=True, exist_ok=True)              # an empty dir (an interrupted fetch) is reused
    return p


def fetch_output(ref: str, status: str, out: str, state: Path = STATE, pattern: str | None = None,
                 require=("manifest.json", "gates.json")) -> dict:
    """pattern / require: for kernels without manifest / gates (c-line commits: logs, json, submission.csv)."""
    d = fresh_dir(out)
    pat = (pattern or SMALL) if status == "COMPLETE" else r".*\.log$"
    for attempt in range(5):
        output_pages(ref, d, pat, state)
        have = {p.name for p in d.rglob("*") if p.is_file()}
        if status != "COMPLETE" or set(require) <= have:
            break
        time.sleep(60)
    gates = next(iter(d.rglob("gates.json")), None)
    g = json.loads(gates.read_text()).get("status") if gates else None
    return dict(dir=str(d), files=sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())[:50], gates=g)


def output_pages(ref: str, d: Path, pat: str, state: Path = STATE, call=None) -> int:
    """`kernels output` of every page: one call (CLI 2.2.4 pages by itself), then — only if the CLI printed a next page
    token — one call per further page with --page-token (bounded). -> number of calls."""
    call = call or kaggle
    tok, n = None, 0
    while n < MAX_PAGES:
        r = call(["kernels", "output", ref, "-p", str(d), "--file-pattern", pat, "--page-size", str(PAGE_SIZE)]
                 + (["--page-token", tok] if tok else []), state)
        n += 1
        if r.returncode != 0:
            print(f"[kg_wait] output {ref} rc {r.returncode}: {(r.stderr or r.stdout)[-500:]}", flush=True)
            break
        m = NEXT_PAGE.search(r.stdout or "")
        if not m or m.group(1) == tok:
            break
        tok = m.group(1)
    return n


def submission_row(text: str, prefix: str):
    lines = text.splitlines(keepends=True)          # CLI-предупреждения («outdated kaggle version») идут до заголовка CSV
    head = next((i for i, ln in enumerate(lines) if ln.startswith("ref,")), 0)
    rows = list(csv.DictReader(io.StringIO("".join(lines[head:]))))
    hits = [r for r in rows if (r.get("description") or "").startswith(prefix)]
    return hits[0] if hits else None


def run(state: Path = STATE, max_hours: float = 30.0) -> None:
    t_end = time.time() + max_hours * 3600
    while time.time() < t_end:
        items = load_queue(state)
        if not items:
            print("[kg_wait] queue empty", flush=True)
            return
        for it in items:
            if time.time() - it.get("last_poll", 0.0) < POLL_GAP:
                continue
            done = None
            if it["kind"] == "kernel":
                r = kaggle(["kernels", "status", it["ref"]], state)
                st = terminal_status(r.stdout + r.stderr)
                if st:
                    res = fetch_output(it["ref"], st, it["out"], state, it.get("pattern"),
                                       it.get("require", ("manifest.json", "gates.json")))
                    done = f"KG_WAIT {it['ref']} {st} -> {res['dir']} (gates {res['gates']}; {len(res['files'])} files)"
            else:
                r = kaggle(["competitions", "submissions", it.get("competition", COMPETITION), "-v"], state)
                row = submission_row(r.stdout, it["prefix"])
                if row and (row.get("status") or "").lower().split(".")[-1] in ("complete", "error"):
                    Path(it["out"]).mkdir(parents=True, exist_ok=True)
                    (Path(it["out"]) / "submission_row.json").write_text(json.dumps(row, indent=1))
                    done = f"KG_WAIT submission {it['prefix']!r}: {row.get('status')} public {row.get('publicScore')}"
            _, lock, _ = paths(state)
            with open(str(lock) + ".q", "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                cur = load_queue(state)
                for c in cur:
                    if c.get("ref") == it.get("ref") and c.get("prefix") == it.get("prefix"):
                        c["last_poll"] = time.time()
                if done:
                    cur = [c for c in cur if not (c.get("ref") == it.get("ref") and c.get("prefix") == it.get("prefix"))]
                    print(done, flush=True)
                save_queue(cur, state)
        time.sleep(15)
    print("[kg_wait] max_hours reached; queue:", json.dumps(load_queue(state)), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", default=str(STATE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("add-kernel"); k.add_argument("ref"); k.add_argument("--out", required=True)
    k.add_argument("--pattern", default=None, help="kernels output --file-pattern (default: SMALL records)")
    k.add_argument("--require", default=None, help="files that end the output retries (default manifest.json,gates.json)")
    k.add_argument("--cline", action="store_true",
                   help=f"c-line commit: --pattern CLINE --require {','.join(CLINE_REQUIRE)}")
    s = sub.add_parser("add-submission"); s.add_argument("prefix"); s.add_argument("--out", required=True)
    s.add_argument("--competition", default=COMPETITION)
    c = sub.add_parser("call"); c.add_argument("args", nargs=argparse.REMAINDER)
    r = sub.add_parser("run"); r.add_argument("--max-hours", type=float, default=30.0)
    a = ap.parse_args(argv)
    st = Path(a.state)
    if a.cmd == "add-kernel":
        if a.cline and (a.pattern or a.require):
            ap.error("--cline sets --pattern and --require itself")
        item = dict(kind="kernel", ref=a.ref, out=a.out)
        pattern = CLINE if a.cline else a.pattern
        if pattern:
            item["pattern"] = pattern
        req = ",".join(CLINE_REQUIRE) if a.cline else (a.require or "manifest.json,gates.json")
        item["require"] = [x for x in req.split(",") if x]
        add(item, st)
    elif a.cmd == "add-submission":
        add(dict(kind="submission", prefix=a.prefix, out=a.out, competition=a.competition), st)
    elif a.cmd == "call":
        args = a.args[1:] if a.args[:1] == ["--"] else a.args
        res = kaggle(args, st)
        sys.stdout.write(res.stdout); sys.stderr.write(res.stderr)
        raise SystemExit(res.returncode)
    else:
        run(st, a.max_hours)


if __name__ == "__main__":
    main()
