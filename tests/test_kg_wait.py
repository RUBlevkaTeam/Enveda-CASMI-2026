"""scripts/kg_wait.py: c-line waiting (--cline), --page-size 200, default state dir (04.11). No Kaggle calls: the CLI
call is replaced by fakes."""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kg_wait as KW  # noqa: E402

# the published paths of a c-line commit output (c19 v2 listing, 04.11) and what must never be fetched
CLINE_FILES = ["baseline_submission.csv", "candidate_audit.csv", "candidate_audit.json", "e004_candidate_inputs.json",
               "e004_verification.json", "eng_lists.json", "experiment_audit.csv", "experiment_audit.json",
               "experiment_audit_factorial.csv", "experiment_audit_factorial.json", "experiment_verification.json",
               "gl_work/gl_in.json", "gl_work/gl_out.json", "gl_work/gl_out.json.meta.json", "ice_work/ice_in.json",
               "ice_work/ice_out.json", "ice_work/ice_out.json.meta.json", "n1_work/n1_in.json", "n1_work/n1_out.json",
               "n1_work/n1_out.json.meta.json", "ours_lists.json", "ours_lists_conf.json", "pc_lists.json",
               "probe_applied.txt", "pubchem_promotion_audit.csv", "run_manifest.json", "submission.csv",
               "submission_e004_control.csv", "submission_e006.csv", "submission_reference.csv"]
CLINE_NEVER = ["ice_site/rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl", "ice_site/dgl/__init__.py",
               "ice_work/cache/x.json", "gl_work/tmp/a.json", "gl_work/ckpt.pt", "notes.md", "pc_cache.parquet",
               "e2/rows.npz", "work/submission.csv"]


def test_cline_pattern_selects_the_aa_set():
    p = re.compile(KW.CLINE)
    assert [f for f in CLINE_FILES if not p.search(f)] == []
    assert [f for f in CLINE_NEVER if p.search(f)] == []
    assert set(KW.CLINE_REQUIRE) <= set(CLINE_FILES)


def test_output_pages_passes_page_size_200(tmp_path):
    calls = []

    def fake(args, state):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")
    assert KW.output_pages("kratosyan/x", tmp_path, KW.CLINE, tmp_path, call=fake) == 1
    a = calls[0]
    assert a[:3] == ["kernels", "output", "kratosyan/x"]
    assert a[a.index("--page-size") + 1] == "200" and a[a.index("--file-pattern") + 1] == KW.CLINE
    assert "--page-token" not in a
    calls.clear()
    outs = iter(["Next page token: T1\n", "done\n"])
    KW.output_pages("kratosyan/x", tmp_path, "p", tmp_path,
                    call=lambda a, s: calls.append(a) or subprocess.CompletedProcess(a, 0, next(outs), ""))
    assert all(c[c.index("--page-size") + 1] == "200" for c in calls) and calls[1][-2:] == ["--page-token", "T1"]


def test_add_kernel_cline(tmp_path):
    st = tmp_path / "st"
    KW.main(["--state", str(st), "add-kernel", "kratosyan/casmi26-e006-a0", "--out", str(tmp_path / "a0"), "--cline"])
    (it,) = KW.load_queue(st)
    assert it["pattern"] == KW.CLINE and it["require"] == ["submission.csv", "run_manifest.json"]
    KW.main(["--state", str(st), "add-kernel", "kratosyan/k", "--out", str(tmp_path / "k")])
    it2 = KW.load_queue(st)[1]
    assert "pattern" not in it2 and it2["require"] == ["manifest.json", "gates.json"]       # default unchanged
    KW.main(["--state", str(st), "add-kernel", "kratosyan/k2", "--out", str(tmp_path / "k2"), "--pattern", "x",
             "--require", "a.json,b.json"])
    it3 = KW.load_queue(st)[2]
    assert it3["pattern"] == "x" and it3["require"] == ["a.json", "b.json"]
    for extra in (["--pattern", "x"], ["--require", "a.json"]):
        with pytest.raises(SystemExit):
            KW.main(["--state", str(st), "add-kernel", "kratosyan/k3", "--out", str(tmp_path / "k3"), "--cline"] + extra)
    assert len(KW.load_queue(st)) == 3


def test_fetch_output_cline_stops_on_required(tmp_path, monkeypatch):
    """A c-line COMPLETE: one listing pass when submission.csv and run_manifest.json arrived (no 60 s retries); the
    pattern and page size reach the CLI; after ERROR only the log pattern is used."""
    seen = []

    def fake_kaggle(args, state):
        seen.append(args)
        d = pathlib.Path(args[args.index("-p") + 1])
        for f in ("submission.csv", "run_manifest.json", "gl_work/gl_out.json"):
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text("{}")
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(KW, "kaggle", fake_kaggle)
    monkeypatch.setattr(KW.time, "sleep", lambda s: pytest.fail("no retry sleep expected"))
    res = KW.fetch_output("kratosyan/c", "COMPLETE", str(tmp_path / "o"), tmp_path, KW.CLINE, KW.CLINE_REQUIRE)
    assert len(seen) == 1 and seen[0][seen[0].index("--file-pattern") + 1] == KW.CLINE
    assert seen[0][seen[0].index("--page-size") + 1] == "200"
    assert res["dir"] == str(tmp_path / "o") and "gl_work/gl_out.json" in res["files"] and res["gates"] is None
    seen.clear()
    KW.fetch_output("kratosyan/c", "ERROR", str(tmp_path / "e"), tmp_path, KW.CLINE, KW.CLINE_REQUIRE)
    assert len(seen) == 1 and seen[0][seen[0].index("--file-pattern") + 1] == r".*\.log$"


def test_fetch_output_default_require_retries(tmp_path, monkeypatch):
    """Without --cline a c-line output (no manifest / gates) costs 5 passes with sleeps — the reason for --cline."""
    n, sleeps = [], []
    monkeypatch.setattr(KW, "kaggle", lambda a, s: n.append(a) or subprocess.CompletedProcess(a, 0, "", ""))
    monkeypatch.setattr(KW.time, "sleep", lambda s: sleeps.append(s))
    KW.fetch_output("kratosyan/c", "COMPLETE", str(tmp_path / "o"), tmp_path, KW.CLINE)
    assert len(n) == 5 and sleeps == [60] * 5


def test_default_state_dir():
    code = "import kg_wait; print(kg_wait.STATE)"
    env = {k: v for k, v in os.environ.items() if k != "KG_WAIT_DIR"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "scripts", env=env, capture_output=True, text=True,
                         check=True).stdout.strip()
    assert pathlib.Path(out) == ROOT / "artifacts" / "kg_wait"
    assert "$S/c12r" not in KW.__doc__


def test_submission_prefix_must_be_unique():
    """add-submission matches the description by prefix: 'c21 ' would not catch 'c21od …', but 'c21' would."""
    text = ("ref,fileName,date,description,status,publicScore,privateScore\n"
            "1,submission.csv,2026-10-30,c21od = c19 + e1-mix,SubmissionStatus.COMPLETE,0.430,\n"
            "2,submission.csv,2026-10-29,c21 = c19 + v4b-own,SubmissionStatus.COMPLETE,0.427,\n")
    assert KW.submission_row(text, "c21 ")["publicScore"] == "0.427"
    assert KW.submission_row(text, "c21")["publicScore"] == "0.430"
    assert json.dumps(KW.submission_row(text, "B0 = ")) == "null"


def test_submission_row_skips_cli_warning_before_header():
    """Kaggle CLI 2.2.4 prints an 'outdated kaggle version' line before the CSV; the waiter then never saw a finished row."""
    text = ("Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.4), please upgrade\n"
            "ref,fileName,date,description,status,publicScore,privateScore\n"
            "1,submission.csv,2026-11-04,B0 = c21 + A4R,SubmissionStatus.COMPLETE,0.427,\n")
    assert KW.submission_row(text, "B0 ")["publicScore"] == "0.427"
