"""scripts/compare_aa.py — A/A comparison of two c-line commit outputs (restored 04.11). Synthetic dirs; the golden test
re-creates docs/c12r-records/{c21,c21o,c21od,c21r0}/aa_vs_c19v2.txt from the archived reference outputs
($CASMI_AA_REFS, else artifacts/aa_refs: c19_v2, c21_v1, c21o_v1, c21od_v1, c21r0_v1) and skips without them."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_aa as CA  # noqa: E402

SMI = "SMI_SECRET_1"                     # stand-ins for candidate SMILES that must never be printed


def _w(d: pathlib.Path, rel: str, obj=None, raw: str | None = None):
    p = d / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(raw if raw is not None else json.dumps(obj))


def _log(records: list) -> str:
    """The kaggle CLI kernel log: a JSON array, one record per line."""
    return "[" + "\n,".join(json.dumps(dict(stream_name="stdout", time=float(i), data=t), separators=(",", ":"))
                            for i, t in enumerate(records)) + "]"


@pytest.fixture
def pair(tmp_path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    for d in (ref, new):
        _w(d, "eng_lists.json", {"m1": [SMI], "m2": ["SMI_SECRET_2"]})
        _w(d, "probe_applied.txt", raw="none\n")
    # SAME-CONTENT: equal JSON, other key order
    _w(ref, "pc_lists.json", {"m1": [SMI], "m2": ["SMI_SECRET_3"]})
    _w(new, "pc_lists.json", {"m2": ["SMI_SECRET_3"], "m1": [SMI]})
    # DIFF, not MUST: volatile timings
    _w(ref, "candidate_audit.json", {"runtime_seconds": 1768.2, "stages": {"gl": {"n": 748}}})
    _w(new, "candidate_audit.json", {"runtime_seconds": 1175.8, "stages": {"gl": {"n": 747}}})
    # DIFF, MUST, leaves printed
    _w(ref, "experiment_audit_factorial.json", {"rows": [{"c": i} for i in range(20)], "sha": "a" * 200})
    _w(new, "experiment_audit_factorial.json", {"rows": [{"c": i + 1} for i in range(20)], "sha": "b" * 200})
    # DIFF, MUST, secret: test SMILES never printed
    _w(ref, "ours_lists.json", {"m1": [SMI, "SMI_SECRET_2"]})
    _w(new, "ours_lists.json", {"m1": ["SMI_SECRET_2", SMI]})
    _w(ref, "gl_work/gl_in.json", {"m1": [SMI]})
    _w(new, "gl_work/gl_in.json", {"m1": [SMI, "SMI_SECRET_4"]})
    # DIFF, secret, not MUST
    _w(ref, "ice_work/ice_out.json", {"m1": {SMI: 0.1}})
    _w(new, "ice_work/ice_out.json", {"m1": {SMI: 0.2}})
    # only on one side; non-compared extensions
    _w(ref, "old_only.json", {})
    _w(new, "new_only.txt", raw="x")
    for d in (ref, new):
        _w(d, "submission.csv", raw="molecule_id,smiles\nm1," + SMI + "\n")
        _w(d, "notes.md", raw="ignored")
    _w(new, "submission.csv", raw="molecule_id,smiles\nm1,SMI_SECRET_2;" + SMI + "\n")
    _w(new, "casmi26-e006-x.log", raw=_log([
        "E004_PREFLIGHT {\"python\": \"3.12.13\", \"gpu\": \"Tesla T4\nTesla T4\"}\n",
        "OWN-GL casmi-glr {'kind': 'own'}\n",
        "  \"submission_sha256\": \"abc\",\n",
        "unrelated\n"]))
    return ref, new


def test_lines_and_tags(pair):
    ref, new = pair
    lines, s = CA.compare(str(ref), str(new))
    assert lines[0] == "only in ref: ['old_only.json']" and lines[1] == "only in new: ['new_only.txt']"
    assert "SAME eng_lists.json" in lines and "SAME probe_applied.txt" in lines
    assert "SAME-CONTENT pc_lists.json (key order differs: worker completion order)" in lines
    assert "DIFF candidate_audit.json " in lines                                 # empty tag keeps the trailing space
    assert "DIFF experiment_audit_factorial.json (MUST BE EQUAL)" in lines
    assert "DIFF ice_work/ice_out.json " in lines
    i = lines.index("DIFF candidate_audit.json ")
    assert lines[i + 1:i + 3] == ["    /runtime_seconds 1768.2 -> 1175.8", "    /stages/gl/n 748 -> 747"]
    # files are listed in sorted path order; csv / md are not compared by default
    body = [ln.split()[1] for ln in lines if ln.split()[0] in ("SAME", "SAME-CONTENT", "DIFF")]
    assert body == sorted(body) and not any(x.endswith((".csv", ".md")) for x in body)
    assert s["violations"] == ["experiment_audit_factorial.json", "gl_work/gl_in.json", "ours_lists.json"]
    assert lines[-1] == "MUST-EQUAL violations: ['experiment_audit_factorial.json', 'gl_work/gl_in.json', 'ours_lists.json']"


def test_secret_files_never_print_leaves(pair):
    ref, new = pair
    lines, _ = CA.compare(str(ref), str(new), with_csv=True)
    out = "\n".join(lines)
    assert SMI not in out and "SMI_SECRET_2" not in out and "SMI_SECRET_4" not in out
    for f in ("ours_lists.json (MUST BE EQUAL)", "gl_work/gl_in.json (MUST BE EQUAL)", "ice_work/ice_out.json "):
        i = lines.index("DIFF " + f)
        assert lines[i + 1] == "    (leaf diffs omitted: test candidate SMILES / scores)"
    i = lines.index("DIFF submission.csv (MUST BE EQUAL)")
    assert not lines[i + 1].startswith("    ")
    assert CA.SECRET.search("pc_lists.json") and CA.SECRET.search("n1_work/n1_out.json")
    assert not CA.SECRET.search("n1_work/n1_out.json.meta.json") and not CA.SECRET.search("run_manifest.json")


def test_leaf_limit_sort_and_repr_cut(pair):
    ref, new = pair
    lines, _ = CA.compare(str(ref), str(new))
    i = lines.index("DIFF experiment_audit_factorial.json (MUST BE EQUAL)")
    leaf = lines[i + 1:i + 1 + 13]
    # 21 differing leaves: /rows[0..19]/c and /sha; sorted as strings, the first 12 shown, then the count
    assert leaf[0] == "    /rows[0]/c 0 -> 1" and leaf[1] == "    /rows[10]/c 10 -> 11"
    assert leaf[12] == "    ... 21 leaves differ" and len([x for x in leaf if x.startswith("    /")]) == 12
    sha = [x for x in lines if x.startswith("    /sha ")]
    assert sha == []                                                             # /sha sorts after /rows[9]
    assert CA.short("x" * 200) == repr("x" * 200)[:90] and len(CA.short("x" * 200)) == 90


def test_absent_leaves(tmp_path):
    ref, new = tmp_path / "r", tmp_path / "n"
    _w(ref, "run_manifest.json", {"a": 1, "gone": [1, 2], "long": "p" * 100})
    _w(new, "run_manifest.json", {"a": 1, "added": {"k": None}, "long": "q" * 100})
    lines, s = CA.compare(str(ref), str(new))
    assert lines == ["only in ref: []", "only in new: []", "DIFF run_manifest.json ",
                     "    /added/k '<absent>' -> None", "    /gone[0] 1 -> '<absent>'", "    /gone[1] 2 -> '<absent>'",
                     "    /long '" + "p" * 89 + " -> '" + "q" * 89, "MUST-EQUAL violations: []"]
    assert s["violations"] == [] and s["diff"] == ["run_manifest.json"]


def test_log_markers(pair):
    ref, new = pair
    logl = CA.log_lines(str(new))
    assert logl[0] == 'LOG E004_PREFLIGHT {\\"python\\": \\"3.12.13\\", \\"gpu\\": \\"Tesla T4 | Tesla T4\\"} | '
    assert logl[1] == "LOG OWN-GL casmi-glr {'kind': 'own'} | "
    assert logl[2] == 'LOG   \\"submission_sha256\\": \\"abc\\", | '
    assert len(logl) == 3                                    # markers absent from the log print nothing
    assert CA.log_lines(str(ref)) == []                      # no *.log


def test_expect_diff_and_exit_codes(pair, capsys):
    ref, new = pair
    (ref / "old_only.json").unlink()
    (new / "new_only.txt").unlink()
    assert CA.main([str(ref), str(new)]) == 1
    capsys.readouterr()
    rc = CA.main([str(ref), str(new), "--expect-diff", "ours_lists*.json,experiment_audit_factorial.json",
                  "--expect-diff", "gl_work/gl_in.json", "--expect-diff", "eng_lists.json"])
    out = capsys.readouterr().out.splitlines()
    assert rc == 0
    assert "DIFF experiment_audit_factorial.json (EXPECTED)" in out and "DIFF ours_lists.json (EXPECTED)" in out
    assert out[-2] == "EXPECTED DIFF but SAME: ['eng_lists.json']" and out[-1] == "MUST-EQUAL violations: []"
    # a file only on one side fails even without violations
    _w(new, "extra.json", {})
    assert CA.main([str(ref), str(new), "--expect-diff", "*"]) == 1
    capsys.readouterr()
    # --must-equal replaces the list
    (new / "extra.json").unlink()
    assert CA.main([str(ref), str(new), "--must-equal", "eng_lists.json"]) == 0


def test_with_csv_and_width(pair, capsys):
    ref, new = pair
    for f in ("old_only.json", ):
        (ref / f).unlink()
    (new / "new_only.txt").unlink()
    rc = CA.main([str(ref), str(new), "--with-csv", "--width", "30", "--expect-diff",
                  "ours_lists.json,experiment_audit_factorial.json,gl_work/gl_in.json"])
    out = capsys.readouterr().out.splitlines()
    assert rc == 1 and max(len(x) for x in out) <= 30
    assert "DIFF submission.csv (MUST BE EQUAL)"[:30] in out and "MUST-EQUAL violations: ['submission.csv']"[:30] in out
    assert not any("notes.md" in x for x in out)
    rc = CA.main([str(ref), str(new), "--with-csv", "--expect-diff",
                  "ours_lists.json,experiment_audit_factorial.json,gl_work/gl_in.json,submission.csv"])
    out = capsys.readouterr().out
    assert rc == 0 and SMI not in out and "DIFF submission.csv (EXPECTED)" in out


def _refs():
    for p in (os.environ.get("CASMI_AA_REFS"), str(ROOT / "artifacts" / "aa_refs")):
        if p and all((pathlib.Path(p) / k / "eng_lists.json").is_file()
                     for k in ("c19_v2", "c21_v1", "c21o_v1", "c21od_v1", "c21r0_v1")):
            return pathlib.Path(p)
    return None


@pytest.mark.skipif(_refs() is None, reason="нет архива эталонных выходов ($CASMI_AA_REFS / artifacts/aa_refs)")
@pytest.mark.parametrize("line,width", [("c21", 260), ("c21o", 200), ("c21od", 200), ("c21r0", 200)])
def test_golden_records(line, width):
    """Побайтно как docs/c12r-records/<line>/aa_vs_c19v2.txt (утраченный compare_aa.py | cut -c1-<width>)."""
    refs = _refs()
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "compare_aa.py"), str(refs / "c19_v2"),
                        str(refs / f"{line}_v1"), "--width", str(width)], capture_output=True)
    assert r.returncode == 1                                   # the records carry MUST-EQUAL violations (GL / N1 lists)
    assert r.stdout == (ROOT / "docs" / "c12r-records" / line / "aa_vs_c19v2.txt").read_bytes()
