"""Read-only snapshot / check of the attached inputs against scripts/inputs_provenance.json: the pre-push gate of the hygiene
bases A0 / B0 (EXPERIMENTS §54). Kaggle mounts datasets and kernel outputs without a version, so before a push every
current version must equal the JSON that cell 0 of the notebook renders (prepare_kaggle_e006.py --provenance).

  python scripts/kg_provenance.py snapshot [--out FILE]   # versions, dates, run dates, competition files; report, exit 0
  python scripts/kg_provenance.py check                   # the same reads without run dates; exit 1 if anything moved

Only reads: GetDataset, GetKernel, kernels_list(mine), ListDataFiles of the competition. The CLI shows no dataset version
(`datasets list` has no version number, `datasets status` fails on other people's datasets), hence kagglesdk.
GetKernel.last_run_time is unusable (the same 2026-11-01 08:1x for every kernel), run dates come from kernels_list(mine),
whose current_version_number is 0: versions come from GetKernel, dates from the list.
Every call goes through the lock of scripts/kg_wait.py (one state dir for all agents, >= 30 s between calls, docs/c12r-runbook.md
§5.3); HTTP 429 -> 120 s pause and retry. About 25 calls = about 13 min: run it in the background right before the push.
The access token is read by the kaggle package itself, never here.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import kg_wait

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "scripts" / "inputs_provenance.json"
BACKOFF_429, RETRIES = 120.0, 5
MAX_LIST_PAGES, LIST_PAGE = 5, 100


def _is_429(e: Exception) -> bool:
    return getattr(getattr(e, "response", None), "status_code", None) == 429 or bool(kg_wait.RATE.search(repr(e)))


def paced(fn, state: Path = kg_wait.STATE):
    """fn() under the kg_wait lock, >= MIN_GAP s after the previous Kaggle call of any agent; 429 -> pause and retry."""
    _, lock, last = kg_wait.paths(state)
    for attempt in range(RETRIES):
        with open(lock, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                prev = float(last.read_text()) if last.is_file() else 0.0
            except ValueError:
                prev = 0.0
            gap = time.time() - prev
            if gap < kg_wait.MIN_GAP:
                time.sleep(kg_wait.MIN_GAP - gap)
            try:
                return fn()
            except Exception as e:
                if not _is_429(e) or attempt == RETRIES - 1:
                    raise
            finally:
                last.write_text(str(time.time()))
                fcntl.flock(lf, fcntl.LOCK_UN)
        print(f"[kg_provenance] 429: pause {BACKOFF_429:.0f}s (attempt {attempt + 1})", flush=True)
        time.sleep(BACKOFF_429)
    raise RuntimeError("unreachable")


def _minute(x) -> str:
    return str(x)[:16]


class Kaggle:
    """The read calls; authenticate() also makes one call (token introspection), so it is paced too."""

    def __init__(self, state: Path = kg_wait.STATE):
        from kaggle.api.kaggle_api_extended import KaggleApi
        self.api = KaggleApi()
        paced(self.api.authenticate, state)

    def dataset(self, ref: str) -> dict:
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        r = ApiGetDatasetRequest()
        r.owner_slug, r.dataset_slug = ref.split("/", 1)
        with self.api.build_kaggle_client() as kg:
            d = kg.datasets.dataset_api_client.get_dataset(r)
        v = next((x for x in d.versions or [] if x.version_number == d.current_version_number), None)
        return dict(version=d.current_version_number, date_utc=_minute(v.creation_date if v else d.last_updated),
                    notes=((v.version_notes if v else "") or "")[:300])

    def kernel(self, ref: str) -> dict:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        r = ApiGetKernelRequest()
        r.user_name, r.kernel_slug = ref.split("/", 1)
        with self.api.build_kaggle_client() as kg:
            return dict(version=kg.kernels.kernels_api_client.get_kernel(r).metadata.current_version_number)

    def run_dates(self, page: int) -> dict:
        return {k.ref: _minute(k.last_run_time)
                for k in self.api.kernels_list(mine=True, page=page, page_size=LIST_PAGE, sort_by="dateRun") or []}

    def competition_files(self, competition: str) -> dict:
        res = self.api.competition_list_files(competition, page_size=200)
        return {f.name: _minute(f.creation_date) for f in res.files or []}


def read_all(prov: dict, reader, with_run_dates: bool, state: Path = kg_wait.STATE) -> dict:
    """{ref: what Kaggle says now}, or {ref: {"error": ...}}; one paced call per ref (+ list pages for the run dates)."""
    snap = {}
    for ref, want in prov["inputs"].items():
        kind = want["kind"]
        fn = {"dataset": lambda: reader.dataset(ref), "kernel": lambda: reader.kernel(ref),
              "competition": lambda: dict(files=reader.competition_files(ref))}[kind]
        try:
            snap[ref] = dict(kind=kind, **paced(fn, state))
        except Exception as e:
            snap[ref] = dict(kind=kind, error=repr(e)[:200])
        print(f"[kg_provenance] {ref}: {json.dumps(snap[ref], ensure_ascii=False)[:160]}", flush=True)
    if with_run_dates:
        missing = {r for r, v in snap.items() if v["kind"] == "kernel"}
        for page in range(1, MAX_LIST_PAGES + 1):
            got = paced(lambda: reader.run_dates(page), state)
            for r in missing & set(got):
                snap[r]["date_utc"] = got[r]
            missing -= set(got)
            if not missing or not got:
                break
        for r in sorted(missing):
            snap[r]["error"] = "no run date in kernels_list(mine)"
    return snap


def compare(prov: dict, snap: dict) -> list:
    """What moved: every read that failed and every field the snapshot has and the JSON states differently."""
    out = []
    for ref, want in prov["inputs"].items():
        got = snap.get(ref, {"error": "not read"})
        if "error" in got:
            out.append(f"{ref}: read failed: {got['error']}")
        for k in ("version", "date_utc", "files"):
            if k in got and got[k] != want.get(k):
                out.append(f"{ref}: {k} {want.get(k)!r} -> {got[k]!r}")
    return out


def run(cmd: str, prov_path: Path, out: Path, state: Path, reader=None) -> int:
    prov = json.loads(Path(prov_path).read_text(encoding="utf-8"))
    reader = reader or Kaggle(state)
    snap = read_all(prov, reader, with_run_dates=cmd == "snapshot", state=state)
    moved = compare(prov, snap)
    stamp = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(dict(snapshot_utc=stamp, inputs=snap, moved=moved), indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    for m in moved:
        print(f"MOVED {m}", flush=True)
    print(f"{cmd.upper()} {stamp} UTC: {len(snap)} inputs, {len(moved)} differences from {Path(prov_path).name} -> {out}",
          flush=True)
    return 1 if cmd == "check" and moved else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("snapshot", "check"))
    ap.add_argument("--json", default=str(PROVENANCE))
    ap.add_argument("--state", default=str(kg_wait.STATE))
    ap.add_argument("--out", default=None, help="report file (default <state>/inputs_snapshot.json)")
    a = ap.parse_args(argv)
    state = Path(a.state)
    return run(a.cmd, Path(a.json), Path(a.out) if a.out else state / "inputs_snapshot.json", state)


if __name__ == "__main__":
    sys.exit(main())
