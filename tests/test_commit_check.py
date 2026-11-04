"""scripts/commit_check.py — commit check of a c-line output (log markers, f12). Synthetic outputs; golden tests re-create
docs/c12r-records/c21/g5_check.txt and docs/c12r-records/{c21o,c21od,c21r0}/check.txt from the archived reference
outputs ($CASMI_AA_REFS, else artifacts/aa_refs) and skip without them."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import commit_check as CC  # noqa: E402

SMOKE = ["m_a1", "m_a2", "m_a3"]
G5_LOG = [
    "ROBUST: PYTHONHASHSEED = 0\n",
    "V4B-OWN GUARD armed: ('fe_D.pt', 'ranker_v4b.pkl')\n",
    "AHMED-SHA OK: 93 files, 10691383797 bytes, 81.4 s (pins fc6fd76abdc7)\n",
    "E1-DET: adduct tie-break = first max in row order (file sha d914bf9d5eb5)\n",
    "V4B-OWN: bundle /x/v4b_own (MANIFEST d393162faa93, run_id db00d425-b215); fe_models ['fe_Dp.pt'] | ranker ranker_R1.pkl\n",
    "V4B-OWN: Engine 1 on ['fe_A.pt', 'fe_B.pt', 'fe_Dp.pt'] + ranker_R1.pkl | guard violations 0\n",
    "precursor_error_ppm Error check skipped\n",
]
A4R_LOG = [
    "ours input: ['casmi-artifacts', 'casmi-code', 'casmi-static', 'casmi-train-a4ptrain', 'rdkit-wheel']\n",
    "BaselineParams(ppm=5.0) | external: ['coconut'] | model: A4R\n",
    "OWN-ICE casmi-icr /k {'kind': 'own', 'manifest_sha256': 'c3474e9c079be665a1721c812f9e36e7'}\n",
    "OWN-GL casmi-glr /k {'kind': 'own', 'manifest_sha256': '4e0199a82f6e3f83c4661ef9493d53be'}\n",
]


def _log(records: list) -> str:
    return "[" + "\n,".join(json.dumps(dict(stream_name="stdout", time=10.0 * (i + 1), data=t), separators=(",", ":"))
                            for i, t in enumerate(records)) + "]"


def _sub(path: pathlib.Path, lists: dict):
    path.write_text("molecule_id,smiles\n" + "".join(f"{m},{';'.join(v)}\n" for m, v in lists.items()))


def _base():
    return {"m_a1": ["A", "B", "C"], "m_a2": ["D", "E", "F"], "m_a3": ["G", "H"], "m_x9": ["Z"]}


@pytest.fixture
def mk(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "eng_lists.json").write_text(json.dumps({m: [] for m in SMOKE}))
    _sub(ref / "submission.csv", _base())

    def make(records, lists=None, name="o"):
        out = tmp_path / name
        out.mkdir()
        (out / "casmi26-e006-x.log").write_text(_log(records))
        _sub(out / "submission.csv", lists or _base())
        return out
    return ref, make


def test_g5_detail_report(mk):
    ref, make = mk
    new = _base()
    new["m_a1"] = ["B", "A", "C"]                       # top-1 changed
    new["m_a2"] = ["D", "F", "E"]                       # list changed, top-1 same
    new["m_x9"] = ["Y"]                                 # non-smoke row
    out = make(G5_LOG, new)
    lines, ok = CC.report(str(out), str(ref), CC.g5_checks(), [("c19", str(ref / "submission.csv"))],
                          style="detail", label="G5", new_name="c21", ids="raw")
    assert ok and [x.split(" |")[0] for x in lines[:8]] == [
        "PASS guard_armed", "PASS ahmed_sha_93", "PASS guard_before_ahmed_sha", "PASS e1_det", "PASS bundle",
        "PASS engine1", "PASS no_guard_violation_lines", "PASS no_errors"]
    assert lines[2] == "PASS guard_before_ahmed_sha | 1 < 2" and lines[7] == "PASS no_errors | []"
    assert lines[6] == "PASS no_guard_violation_lines | None"
    assert lines[8:] == ["log end t = 70 s", "smoke ids: 3", "f12 (top-1 changed on smoke): 1 ['m_a1']",
                         "smoke lists changed: 2 ['m_a1', 'm_a2']",
                         "  m_a1: c19 top1..3 -> c21 ranks [2, 1, 3]; len 3->3",
                         "  m_a2: c19 top1..3 -> c21 ranks [1, 3, 2]; len 3->3",
                         "  m_a3: c19 top1..3 -> c21 ranks [1, 2]; len 2->2",
                         "non-smoke rows changed: 1", "G5: PASS"]


def test_hashed_ids_by_default(mk):
    ref, make = mk
    new = _base()
    new["m_a3"] = ["H", "G"]
    out = make(G5_LOG, new)
    lines, _ = CC.report(str(out), str(ref), CC.g5_checks(), [("c19", str(ref / "submission.csv"))], style="detail")
    txt = "\n".join(lines)
    assert not any(m in txt for m in SMOKE)
    h = hashlib.sha256(b"m_a3").hexdigest()[:10]
    assert CC.hid("m_a3") == h and f"f12 (top-1 changed on smoke): 1 ['{h}']" in lines
    lines, _ = CC.report(str(out), str(ref), CC.g5_checks(), [("c19", str(ref / "submission.csv"))])
    assert lines[-2] == f"vs c19: f12 1 ['{h}']; smoke lists changed 1; non-smoke rows changed 0"


def test_g5_failures(mk):
    ref, make = mk
    recs = [G5_LOG[2], G5_LOG[1]] + G5_LOG[3:5] + [
        "V4B-OWN: Engine 1 on ['fe_A.pt', 'fe_B.pt', 'fe_Dp.pt'] + ranker_R1.pkl | guard violations 3\n",
        "V4B-OWN GUARD violation: fe_D.pt opened\n",
        "Traceback (most recent call last):\n", "ValueError: boom\n"]
    out = make(recs)
    res = CC.run_checks([t for _, _, t in CC.read_log(str(out))], CC.g5_checks())
    assert not res["guard_before_ahmed_sha"][0] and res["guard_before_ahmed_sha"][1] == "1 < 0"
    assert not res["engine1"][0] and not res["no_guard_violation_lines"][0]
    assert res["no_guard_violation_lines"][1] == "V4B-OWN GUARD violation: fe_D.pt opened"
    assert res["no_errors"] == (False, ["Traceback (most recent call last):", "ValueError: boom"])
    assert res["guard_armed"][0] and res["bundle"][0]
    lines, ok = CC.report(str(out), str(ref), CC.g5_checks(), [], style="compact", label="G5")
    assert not ok and lines[-1] == "G5: FAIL"


def test_error_scan_rules():
    text = ["error_ppm Error ignored", "FAILED x", "status': 'error'", "UPSTREAM FAIL y", "Errors are fine",
            "KeyError: 1", "x" * 400 + " Error"]
    bad = CC.error_lines(text)
    assert bad[:4] == ["FAILED x", "status': 'error'", "UPSTREAM FAIL y", "KeyError: 1"]
    assert len(bad) == 5 and len(bad[4]) == 300


def test_e1mix_checks(mk):
    ref, make = mk
    recs = ["AHMED-SHA OK: 95 files, 1 bytes\n", "E1-DET: file sha d914bf9d5eb5\n",
            "E1-MIX: {'res': 'O', 'd': 'Dp'} | fe ['fe_A.pt', 'fe_B.pt', 'fe_Dp.pt'] | ranker /k/ranker_v4b.pkl | "
            "res /k/v4b_own/res | pins {}\n",
            "E1-MIX: Engine 1 on ['fe_A.pt', 'fe_B.pt', 'fe_Dp.pt'] + ranker_v4b.pkl | res /k/v4b_own/res\n",
            "derivation prior self-test mismatches: 0\n"]
    out = make(recs)
    text = [t for _, _, t in CC.read_log(str(out))]
    assert all(ok for ok, _ in CC.run_checks(text, CC.e1mix_checks("fe_Dp.pt", "ranker_v4b.pkl", "bundle")).values())
    r = CC.run_checks(text, CC.e1mix_checks("fe_D.pt", "ranker_v4b.pkl", "v4b"))
    assert not r["mix_setup"][0] and not r["mix_engine"][0] and r["derivation_self_test_0"][0]
    with pytest.raises(ValueError):
        CC.e1mix_checks("fe_D.pt", "ranker_v4b.pkl", "O")
    with pytest.raises(SystemExit):                                        # preset parameters are required
        CC.main([str(out), "--ref", str(ref), "--preset", "e1mix", "--param", "fe3=fe_D.pt"])


def test_a0_b0_presets(mk, capsys):
    ref, make = mk
    a0 = make(["AHMED-SHA OK: 95 files\n", "E1-DET d914bf9d5eb5\n"] + A4R_LOG, name="a0")
    rc = CC.main([str(a0), "--ref", str(ref), "--preset", "a0", "--sub", f"c20={ref / 'submission.csv'}"])
    out = capsys.readouterr().out.splitlines()
    assert rc == 0 and out[-1] == "A0: PASS" and out[-2] == "vs c20: f12 0 []; smoke lists changed 0; non-smoke rows changed 0"
    assert [x.split(" |")[0] for x in out[:-2]] == [
        "PASS ahmed_sha_95", "PASS e1_det", "PASS ours_input_a4ptrain", "PASS model_a4r", "PASS own_ice", "PASS own_gl",
        "PASS no_v4b_own_lines", "PASS no_e1_mix_lines", "PASS no_errors"]
    # A4P instead of A4R, a V4B-OWN line: A0 fails
    bad = make(["AHMED-SHA OK: 95 files\n", "E1-DET d914bf9d5eb5\n", "V4B-OWN GUARD armed\n",
                A4R_LOG[0].replace(", 'casmi-train-a4ptrain'", ""), A4R_LOG[1].replace("A4R", "A4P")] + A4R_LOG[2:],
               name="bad")
    assert CC.main([str(bad), "--ref", str(ref), "--preset", "a0"]) == 1
    out = capsys.readouterr().out
    assert "FAIL ours_input_a4ptrain" in out and "FAIL model_a4r" in out and "FAIL no_v4b_own_lines" in out
    b0 = make(G5_LOG + A4R_LOG, name="b0")
    assert CC.main([str(b0), "--ref", str(ref), "--preset", "b0", "--sub", f"c21={ref / 'submission.csv'}"]) == 0
    out = capsys.readouterr().out.splitlines()
    names = [c["name"] for c in CC.b0_checks()]
    assert names[:7] == [c["name"] for c in CC.g5_checks()][:7] and names[-1] == "no_errors"
    assert {"ours_input_a4ptrain", "model_a4r", "own_ice", "own_gl", "no_e1_mix_lines"} <= set(names)
    assert out[-1] == "B0: PASS"
    assert CC.main([str(make(G5_LOG, name="c21like")), "--ref", str(ref), "--preset", "b0"]) == 1   # c21 is not B0
    capsys.readouterr()


def test_spec_file_and_id_mismatch(mk, tmp_path, capsys):
    ref, make = mk
    out = make(["hello world 42\n"])
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps([dict(name="hello", find="hello", regex=[r"\b42$"]), dict(name="no_bye", absent="bye"),
                                dict(name="tail", find="world", endswith="42")]))
    assert CC.main([str(out), "--ref", str(ref), "--spec", str(spec), "--label", "X"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "X: PASS"
    lists = _base()
    del lists["m_x9"]
    out2 = make(["x\n"], lists, name="o2")
    with pytest.raises(SystemExit, match="molecule ids differ"):
        CC.report(str(out2), str(ref), [], [("c19", str(ref / "submission.csv"))])
    with pytest.raises(ValueError):
        CC.run_checks(["x"], [dict(name="bad")])


def _refs():
    for p in (os.environ.get("CASMI_AA_REFS"), str(ROOT / "artifacts" / "aa_refs")):
        if p and all((pathlib.Path(p) / k / "submission.csv").is_file()
                     for k in ("c19_v2", "c21_v1", "c21o_v1", "c21od_v1", "c21r0_v1")):
            return pathlib.Path(p)
    return None


needs_refs = pytest.mark.skipif(_refs() is None, reason="нет архива эталонных выходов ($CASMI_AA_REFS / artifacts/aa_refs)")


def _run(args):
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "commit_check.py")] + args, capture_output=True)


@needs_refs
def test_golden_g5():
    R = _refs()
    r = _run([str(R / "c21_v1"), "--ref", str(R / "c19_v2"), "--preset", "g5", "--sub",
              f"c19={R / 'c19_v2' / 'submission.csv'}", "--ids", "raw"])
    assert r.returncode == 0
    assert r.stdout == (ROOT / "docs" / "c12r-records" / "c21" / "g5_check.txt").read_bytes()


@needs_refs
@pytest.mark.parametrize("line,fe3,ranker,res", [("c21o", "fe_D.pt", "ranker_v4b.pkl", "bundle"),
                                                  ("c21od", "fe_Dp.pt", "ranker_v4b.pkl", "bundle"),
                                                  ("c21r0", "fe_D.pt", "ranker_R0.pkl", "v4b")])
def test_golden_e1mix(line, fe3, ranker, res):
    R = _refs()
    r = _run([str(R / f"{line}_v1"), "--ref", str(R / "c19_v2"), "--preset", "e1mix", "--param", f"fe3={fe3}",
              "--param", f"ranker={ranker}", "--param", f"res={res}", "--sub", f"c19={R / 'c19_v2' / 'submission.csv'}",
              "--sub", f"c21={R / 'c21_v1' / 'submission.csv'}", "--ids", "raw"])
    assert r.returncode == 0
    assert r.stdout == (ROOT / "docs" / "c12r-records" / line / "check.txt").read_bytes()


@needs_refs
def test_c20_passes_a0_markers():
    """A0 = c20 + markdown cell 0: the c20 v1 commit already carries every A0 marker."""
    R = _refs()
    if not (R / "c20_v1" / "submission.csv").is_file():
        pytest.skip("нет c20_v1")
    r = _run([str(R / "c20_v1"), "--ref", str(R / "c19_v2"), "--preset", "a0", "--sub",
              f"c19={R / 'c19_v2' / 'submission.csv'}"])
    assert r.returncode == 0 and r.stdout.decode().splitlines()[-2:] == [
        "vs c19: f12 0 []; smoke lists changed 1; non-smoke rows changed 0", "A0: PASS"]
