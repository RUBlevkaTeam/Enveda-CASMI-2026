"""Neural tail rule: the leader never moves, the same candidates stay, nothing happens without a usable score."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_neural_tail as T

NS = {}
exec(T.CORE, NS)
order, lists = NS["nt_order"], NS["nt_lists"]


def test_leader_fixed_and_same_set():
    toks = list("abcde")
    new = order(toks, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert new[0] == "a" and sorted(new) == toks


def test_neural_first_lifts_to_second():
    assert order(list("abcd"), [0.0, 1.0, 2.0, 9.0])[1] == "d"


def test_agreeing_score_changes_nothing():
    toks = list("abcd")
    assert order(toks, [4.0, 3.0, 2.0, 1.0]) == toks


def test_no_scores_or_short_list():
    assert order(list("abc"), [-math.inf] * 3) == list("abc") and order(list("ab"), [0.0, 1.0]) == list("ab")


def test_invalid_candidate_goes_after_scored():
    assert order(list("abcd"), [1.0, -math.inf, 2.0, 3.0]).index("b") > 1


def test_lists_keep_fillers_and_skip_missing_spectra():
    sc = SimpleNamespace(score_candidates=lambda s, c: [0.0, 1.0, 9.0])
    out, st = lists({"m1": ["a", "b", "c", "CCO"], "m2": ["a", "b", "c"], "m3": ["a", "CCO"]}, sc, {"m1": [{}]})
    assert out["m1"] == ["a", "c", "b", "CCO"] and out["m2"] == ["a", "b", "c"] and out["m3"] == ["a", "CCO"]
    assert st == dict(rows=3, no_spectra=1, short=1, changed=1, second_changed=1)
