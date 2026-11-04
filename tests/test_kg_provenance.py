"""scripts/kg_provenance.py: pacing through the kg_wait lock, 429 back-off, what counts as moved, exit codes. No Kaggle
calls: the reader is a fake."""
from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kg_provenance as KP  # noqa: E402
import kg_wait as KW  # noqa: E402

PROV = {"format": 1, "snapshot_utc": "2026-11-04", "inputs": {
    "comp": dict(kind="competition", version=None, date_utc=None, text="t", files={"train.parquet": "2026-09-01 10:00"}),
    "a/ds": dict(kind="dataset", version=13, date_utc="2026-10-27 17:07", text="t"),
    "k/ker": dict(kind="kernel", version=1, date_utc="2026-10-15 10:42", text="t")}}


class Reader:
    def __init__(self, ds=13, ker=1, run="2026-10-15 10:42", files=None, fail=None):
        self.ds, self.ker, self.run, self.fail = ds, ker, run, fail
        self.files = files or {"train.parquet": "2026-09-01 10:00"}
        self.calls = []

    def dataset(self, ref):
        self.calls.append(("dataset", ref))
        if self.fail == ref:
            raise RuntimeError("404 Client Error")
        return dict(version=self.ds, date_utc="2026-10-27 17:07", notes="")

    def kernel(self, ref):
        self.calls.append(("kernel", ref))
        return dict(version=self.ker)

    def run_dates(self, page):
        self.calls.append(("run_dates", page))
        return {"k/ker": self.run} if page == 2 else {"k/other": "2026-11-01 00:00"}

    def competition_files(self, comp):
        self.calls.append(("competition", comp))
        return self.files


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(KW, "MIN_GAP", 0.0)
    p = tmp_path / "prov.json"
    p.write_text(json.dumps(PROV))
    return p, tmp_path / "out.json", tmp_path / "state"


def test_check_passes_and_reads_each_ref_once(env):
    p, out, st = env
    r = Reader()
    assert KP.run("check", p, out, st, r) == 0
    assert r.calls == [("competition", "comp"), ("dataset", "a/ds"), ("kernel", "k/ker")]     # no run dates in check
    assert json.loads(out.read_text())["moved"] == []


@pytest.mark.parametrize("reader, word", [(Reader(ds=14), "version 13 -> 14"), (Reader(ker=2), "version 1 -> 2"),
                                          (Reader(files={"train.parquet": "2026-11-01 00:00"}), "files"),
                                          (Reader(fail="a/ds"), "read failed")])
def test_check_fails_when_anything_moved(env, reader, word, capsys):
    p, out, st = env
    assert KP.run("check", p, out, st, reader) == 1
    assert word in " ".join(json.loads(out.read_text())["moved"]) and "MOVED" in capsys.readouterr().out


def test_snapshot_reports_but_exits_zero_and_pages_run_dates(env):
    p, out, st = env
    r = Reader(ds=14, run="2026-10-16 00:00")
    assert KP.run("snapshot", p, out, st, r) == 0
    assert [c for c in r.calls if c[0] == "run_dates"] == [("run_dates", 1), ("run_dates", 2)]   # stops when all are found
    rep = json.loads(out.read_text())
    assert rep["inputs"]["k/ker"]["date_utc"] == "2026-10-16 00:00" and len(rep["moved"]) == 2
    assert json.loads(p.read_text()) == PROV                                                     # the JSON is never rewritten


def test_snapshot_kernel_without_run_date_is_a_difference(env, monkeypatch):
    p, out, st = env
    monkeypatch.setattr(KP, "MAX_LIST_PAGES", 1)
    assert KP.run("snapshot", p, out, st, Reader()) == 0
    assert "no run date" in " ".join(json.loads(out.read_text())["moved"])


def test_paced_waits_on_429_and_shares_kg_wait_state(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(KW, "MIN_GAP", 0.0)
    monkeypatch.setattr(KP.time, "sleep", sleeps.append)
    n = []

    def flaky():
        n.append(1)
        if len(n) < 3:
            raise RuntimeError("429 Client Error: Too Many Requests for url")
        return "ok"

    assert KP.paced(flaky, tmp_path) == "ok" and len(n) == 3 and sleeps == [KP.BACKOFF_429] * 2
    assert float((tmp_path / "kaggle.last").read_text()) > 0                                     # kg_wait sees this call


def test_paced_keeps_30_s_gap_after_the_previous_call(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(KP.time, "sleep", sleeps.append)
    monkeypatch.setattr(KP.time, "time", lambda: 1000.0)
    (tmp_path / "kaggle.last").write_text("990.0")
    assert KP.paced(lambda: 1, tmp_path) == 1 and sleeps == [KW.MIN_GAP - 10.0]


def test_paced_does_not_retry_other_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(KW, "MIN_GAP", 0.0)
    with pytest.raises(ValueError):
        KP.paced(lambda: (_ for _ in ()).throw(ValueError("no")), tmp_path)


def test_only_read_calls_in_the_source():
    src = (ROOT / "scripts" / "kg_provenance.py").read_text(encoding="utf-8")
    code = src.split('"""', 2)[2]
    assert not re.search(r"push|create|delete|upload|submit|access_token", code)
