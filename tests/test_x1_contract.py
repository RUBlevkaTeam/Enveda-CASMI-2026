"""X1: отчётный контракт scripts/x1_gate.py (GPT-аудит 04.11, разделы 3.2, 3.3 и 6) — только синтетика, без меток.

Ранги ответа и события, полная парная разность d_i, кластерный бутстреп и его веса, разбивка по источникам, A/A при
выключенном правиле, проверки файла решений, контроль K и предложенная поправка к GO. Вердикт и пороги GO не меняются.
"""
from __future__ import annotations

import json
import pathlib
import sys
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from casmi import fragleader as fl
from casmi.glft.evaluate import boot_mean

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import x1_gate as xg  # noqa: E402

CFG = "C2"


def mol(mid, n=6, gate_open=True):
    return dict(final=[f"{mid}_S{i}" for i in range(n)], mkeys=[f"K_{mid}_{i}" for i in range(n)],
                gate=dict(open=gate_open, reason=None if gate_open else "lib", n_spectra=4, lib_max=0.5),
                signals={k: [None] * n for k in xg.SIGNALS})


def fired(w):
    return dict(status="fired", winner=w, contenders=[dict(pos=w, ok=True)])


def synth(cases, n=6):
    """cases: (позиция ответа с 0 или None, победитель или None, гейт открыт). → (файл решений, ответы)."""
    res = dict(mols={}, decisions={CFG: {}}, control={})
    truth = {}
    for i, (t, w, gate_open) in enumerate(cases):
        mid = f"mol{i:03d}"
        m = res["mols"][mid] = mol(mid, n, gate_open)
        res["decisions"][CFG][mid] = fired(w) if w else dict(status="not_fired" if gate_open else "gate_closed",
                                                             winner=None, contenders=[])
        res["control"][mid] = (dict(status="fired", winner=1) if gate_open
                               else dict(status="gate_closed", winner=None))
        truth[mid] = {m["mkeys"][t]} if t is not None else {f"ABSENT_{mid}"}
    return res, truth


COUNTEREXAMPLE = [(2, 2, True)] * 5 + [(0, 1, True)] * 2 + [(1, 2, True)] * 15     # 3→1, 1→2, 2→3


# ------------------------------------------------------------------------------------------- ранги и события ----
def test_rank_of_matches_rr_of():
    ks = ["a", None, "b", "b"]
    assert xg.rank_of(ks, {"b"}) == 3 and xg.rr_of(ks, {"b"}) == pytest.approx(1 / 3)
    assert xg.rank_of(["x"] * 25 + ["b"], {"b"}) is None and xg.rr_of(["x"] * 25 + ["b"], {"b"}) == 0.0


@pytest.mark.parametrize("old,new,want", [(3, 1, "leader_fix"), (None, 1, "leader_fix"), (1, 2, "leader_break"),
                                          (1, None, "leader_break"), (2, 3, "intermediate"), (3, 2, "intermediate"),
                                          (25, None, "intermediate"), (None, 25, "intermediate"), (1, 1, "no_effect"),
                                          (4, 4, "no_effect"), (None, None, "no_effect")])
def test_event_of(old, new, want):
    assert xg.event_of(old, new) == want


@pytest.mark.parametrize("r", range(2, 7))
def test_audit_formula_for_promotion_from_rank_r(r):
    """Аудит 3.2: ответ на r — выигрыш 1 − 1/r; на j < r — потеря 1/(j(j+1)); ниже r — ноль. На apply_decision."""
    ks = [f"k{i}" for i in range(10)]
    moved = fl.apply_decision(ks, r - 1)
    for j in range(1, 11):
        old, new = xg.rank_of(ks, {ks[j - 1]}), xg.rank_of(moved, {ks[j - 1]})
        d = Fraction(1, new) - Fraction(1, old)
        want = 1 - Fraction(1, r) if j == r else -Fraction(1, j * (j + 1)) if j < r else Fraction(0)
        assert d == want and old == j


def test_pure_top2_swap_equals_fix_minus_brk():
    """Аудит 3.2: при обмене первых двух мест Σd = (fix − brk)/2, поэтому fix / brk там достаточно."""
    res, truth = synth([(1, 1, True)] * 4 + [(0, 1, True)] * 1 + [(3, 1, True)] * 2)
    p = xg.run_score(res, truth)["configs"][CFG]["paired"]
    assert p["events"]["leader_fix"] == 4 and p["events"]["leader_break"] == 1 and p["events"]["intermediate"] == 0
    assert Fraction(p["total_exact"]) == Fraction(4 - 1, 2)


# -------------------------------------------------------------------------------------------- полная разность ----
def test_per_molecule_table_covers_all_and_is_zero_outside_gate():
    cases = [(2, 2, True), (0, 1, True), (1, 2, True), (4, 2, True), (0, None, True), (None, None, True),
             (0, None, False), (3, None, False)]
    res, truth = synth(cases)
    truth["mol_missing"] = {"X"}                                # ответ есть, в решениях молекулы нет
    rep = xg.run_score(res, truth)
    r = rep["configs"][CFG]
    rows = r["per_mol"]
    assert len(rows) == rep["N"] == 9 and r["paired"]["n"] == 9
    got = [(x["old_rank"], x["new_rank"], x["event"], x["pos"]) for x in rows[:8]]
    assert got == [(3, 1, "leader_fix", 3), (1, 2, "leader_break", 2), (2, 3, "intermediate", 3),
                   (5, 5, "no_effect", 3), (1, 1, "no_effect", None), (None, None, "no_effect", None),
                   (1, 1, "no_effect", None), (4, 4, "no_effect", None)]
    assert all(x["d"] == 0 for x in rows if x["status"] != "fired") and r["outside_nonzero"] == 0
    assert rows[8]["status"] == "missing" and rows[8]["old_rank"] is None and not rows[8]["gate_open"]
    assert r["d_matches_diff"] and r["paired"]["mean"] == pytest.approx(r["dmrr"])
    assert r["paired"]["mrr_old"] == pytest.approx(r["mrr_before"])
    assert r["paired"]["mrr_new"] == pytest.approx(r["mrr_after"])
    assert r["paired"]["fired"] == r["F"] == 4 and r["paired"]["fired_no_effect"] == 1
    assert r["paired"]["n_nonzero"] == 3
    x = r["paired"]["rr"]
    assert (x["fix_gain"], x["brk_loss"], x["int_gain"], x["int_loss"]) == pytest.approx((2 / 3, -1 / 2, 0, -1 / 6))
    assert x["fix_gain"] + x["brk_loss"] + x["int_gain"] + x["int_loss"] == pytest.approx(x["total"])
    assert x["total"] == pytest.approx(r["dmrr_mol"])
    d = np.array([q["d"] for q in rows])
    assert r["paired"]["se_iid"] == pytest.approx(d.std(ddof=1) / 3.0)
    assert r["paired"]["sd"] == pytest.approx(d.std(ddof=1))
    assert rep["base_ranks"] == {"1": 3, "2-6": 4, "7-25": 0, "absent": 2}


def test_intermediate_gain_is_reported_when_it_exists():
    """У apply_decision выигрышей промежуточных рангов нет, но сводка считает их отдельно от потерь."""
    rows = [dict(event="intermediate", d=1 / 3 - 1 / 4, status="fired", old_rank=4, new_rank=3, rr_old=1 / 4,
                 rr_new=1 / 3, cluster="a"),
            dict(event="intermediate", d=1 / 4 - 1 / 3, status="fired", old_rank=3, new_rank=4, rr_old=1 / 3,
                 rr_new=1 / 4, cluster="b")]
    p = xg.paired_summary(rows)
    assert p["rr"]["int_gain"] == pytest.approx(1 / 12) and p["rr"]["int_loss"] == pytest.approx(-1 / 12)
    assert p["total_exact"] == "0"


def test_new_tables_have_hashed_ids_only():
    res, truth = synth([(2, 2, True), (0, None, False)])
    rep = xg.run_score(res, truth, sources={m: "src" for m in truth})
    text = json.dumps(rep["configs"][CFG]["per_mol"]) + json.dumps(rep["configs"][CFG]["by_source"])
    assert "mol000" not in text and "mol001" not in text
    assert rep["configs"][CFG]["per_mol"][0]["id"] == xg.hid("mol000") and len(xg.hid("mol000")) == 10


def test_fix_by_winner_key_without_rank_change_is_visible():
    """Победитель — та же структура, что лидер (дубль ключа): старый счётчик пишет fix, RR не меняется."""
    res, truth = synth([(0, 2, True)])
    m = res["mols"]["mol000"]
    m["mkeys"][2] = m["mkeys"][0]
    r = xg.run_score(res, truth)["configs"][CFG]
    assert r["fix"] == 1 and r["paired"]["events"]["leader_fix"] == 0 and r["fix_not_by_rank"] == 1
    assert r["paired"]["events"]["no_effect"] == 1 and r["dmrr_mol"] == 0


# ------------------------------------------------------------------------------- контрпример аудита и поправка ----
def test_counterexample_passes_current_rule_with_negative_total():
    res, truth = synth(COUNTEREXAMPLE)
    r = xg.run_score(res, truth)["configs"][CFG]
    assert (r["F"], r["fix"], r["brk"], r["neutral"], r["net"]) == (22, 5, 2, 15, 3)
    assert r["verdict"].startswith("проходит")                   # действующий вердикт не меняется
    p = r["paired"]
    assert p["events"] == dict(leader_fix=5, leader_break=2, intermediate=15, no_effect=0)
    assert 5 * Fraction(2, 3) - 2 * Fraction(1, 2) - 15 * Fraction(1, 6) == Fraction(-1, 6)
    assert Fraction(p["total_exact"]) == Fraction(-1, 6)
    assert p["rr"]["fix_gain"] == pytest.approx(10 / 3) and p["rr"]["brk_loss"] == pytest.approx(-1)
    assert p["rr"]["int_loss"] == pytest.approx(-5 / 2) and r["dmrr_mol"] == pytest.approx(-1 / 6)
    assert r["amendment"] == dict(verdict="NO-GO (Σd < 0)", total_ge_0=False, recorded=True)


def test_amendment_compares_exact_zero():
    """3 фикса 2→1 и 9 сдвигов 2→3: Σd ровно 0, поправка пропускает; сравнение не зависит от округления дробей."""
    res, truth = synth([(1, 1, True)] * 3 + [(1, 2, True)] * 9)
    r = xg.run_score(res, truth)["configs"][CFG]
    assert r["paired"]["total_exact"] == "0" and r["amendment"]["verdict"].startswith("проходит")
    res, truth = synth([(1, 1, True)] * 3 + [(1, 2, True)] * 10)      # минимальный случай, где поправка меняет вердикт
    r = xg.run_score(res, truth)["configs"][CFG]
    assert r["F"] == 13 and r["verdict"].startswith("проходит") and r["amendment"]["verdict"].startswith("NO-GO")


def test_amendment_is_stricter_only():
    """На всех наборах из небольшой сетки: поправка пропускает только то, что пропускает действующий вердикт."""
    kinds = [(1, 1, True), (2, 2, True), (0, 1, True), (1, 2, True), (0, 2, True), (5, 2, True)]
    rng = np.random.default_rng(0)
    for _ in range(300):
        cases = [kinds[i] for i in rng.integers(0, len(kinds), rng.integers(1, 30))]
        res, truth = synth(cases)
        for mid in list(res["mols"])[:rng.integers(0, 3)]:            # дубль ключа: fix по ключу без смены ранга
            res["mols"][mid]["mkeys"][2] = res["mols"][mid]["mkeys"][0]
        r = xg.run_score(res, truth)["configs"][CFG]
        if r["amendment"]["verdict"].startswith("проходит"):
            assert r["verdict"].startswith("проходит")


@pytest.mark.parametrize("fix,brk,inter", [(f, b, i) for f in range(3, 8) for b in range(0, 4) for i in range(0, 13)])
def test_amendment_cannot_bind_below_13_firings(fix, brk, inter):
    """Худший случай: все fix 2→1 (+1/2), все промежуточные 2→3 (−1/6). Правило проходит и F ≤ 12 → Σd ≥ 0."""
    if fix >= 2 * brk and fix - brk >= 3 and fix + brk + inter <= 12:
        assert Fraction(fix, 2) - Fraction(brk, 2) - Fraction(inter, 6) >= 0


# --------------------------------------------------------------------------------------------------- бутстреп ----
def test_metric_clusters_connected_components():
    c = xg.metric_clusters(dict(a={"X"}, b={"X", "Y"}, c={"Y"}, d={"Z"}, e=set()))
    assert c["a"] == c["b"] == c["c"] and len({c["a"], c["d"], c["e"]}) == 3


def test_cluster_boot_singletons_equal_row_bootstrap():
    d = np.random.default_rng(3).normal(size=40)
    b = xg.cluster_boot(d, list(range(40)))
    lo, hi = xg.bootstrap_ci(d)
    assert b["n_clusters"] == 40 and (b["row"]["lo"], b["row"]["hi"]) == pytest.approx((lo, hi))
    assert b["cluster"] == pytest.approx(b["row"])


def test_cluster_boot_row_weights_equal_glft_boot_mean():
    rng = np.random.default_rng(4)
    d, cl = rng.normal(size=60), rng.integers(0, 17, 60)
    b = xg.cluster_boot(d, cl, n_boot=1000, seed=0, level=0.95)
    assert (b["row"]["mean"], b["row"]["lo"], b["row"]["hi"]) == pytest.approx(boot_mean(d, cl, 1000, 0))


def test_cluster_boot_weights_and_whole_cluster_resampling():
    b = xg.cluster_boot([1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"])
    assert b["row"]["mean"] == pytest.approx(0.75) and b["cluster"]["mean"] == pytest.approx(0.5)
    b = xg.cluster_boot([1.0, 1.0, 0.0, 0.0], ["a", "a", "b", "b"])     # кластер ресэмплится целиком: только 0, 1/2, 1
    assert (b["row"]["lo"], b["row"]["hi"]) == (0.0, 1.0)
    b = xg.cluster_boot([], [])
    assert b["n_clusters"] == 0 and b["row"]["mean"] is None


def test_report_clusters_repeated_structures_and_states_weights():
    res, truth = synth([(2, 2, True), (2, 2, True), (1, 2, True)])
    k = next(iter(truth["mol000"]))
    res["mols"]["mol001"]["mkeys"][2] = k                       # та же структура под двумя molecule_id
    truth["mol001"] = {k}
    rep = xg.run_score(res, truth)
    p = rep["configs"][CFG]["paired"]
    assert rep["n_clusters"] == 2 and p["boot"]["n_clusters"] == 2
    assert p["boot"]["row"]["mean"] == pytest.approx((2 / 3 + 2 / 3 - 1 / 6) / 3)
    assert p["boot"]["cluster"]["mean"] == pytest.approx((2 / 3 - 1 / 6) / 2)
    assert {"cluster_key", "resample", "row", "cluster"} == set(rep["weights"])
    rows = rep["configs"][CFG]["per_mol"]
    assert rows[0]["cluster"] == rows[1]["cluster"] != rows[2]["cluster"]


# -------------------------------------------------------------------------------------------------- источники ----
def test_by_source_adds_up():
    res, truth = synth(COUNTEREXAMPLE + [(0, None, False)])
    mids = sorted(truth)
    src = {m: ("A" if i % 3 else "B") for i, m in enumerate(mids)}
    r = xg.run_score(res, truth, sources=src)["configs"][CFG]
    s = r["by_source"]
    assert sorted(s) == ["A", "B"] and sum(v["n"] for v in s.values()) == len(mids)
    assert sum(Fraction(v["total_exact"]) for v in s.values()) == Fraction(r["paired"]["total_exact"])
    assert sum(v["fired"] for v in s.values()) == r["F"]
    assert xg.run_score(res, truth)["configs"][CFG]["by_source"] is None


def test_truth_sources_and_weights():
    a = pd.DataFrame(dict(molecule_id=["p1", "p2", "p3"], smiles=["CCO", "CCC", "*CC |$R1$|"],
                          contributor=["EAWAG", None, "MLU"], source_split=["npx", "pcl", "npx"],
                          weight=[1.0, 0.0, 1.0]))
    assert xg.truth_sources(a) == ("source_split", {"p1": "npx", "p2": "pcl"})      # без маркушевой структуры
    assert xg.truth_sources(a.drop(columns="source_split")) == ("contributor", {"p1": "EAWAG", "p2": "NA"})
    assert xg.truth_sources(a, "none") == (None, {})
    assert xg.truth_sources(a[["molecule_id", "smiles"]]) == (None, {})
    with pytest.raises(ValueError, match="колонки источника"):
        xg.truth_sources(a, "nope")
    assert xg.answer_weights(a) == dict(col=True, n_ne_1=1)
    assert xg.answer_weights(a.drop(columns="weight")) == dict(col=False, n_ne_1=0)


# ------------------------------------------------------------------------------------- A/A и проверки файла ----
def test_aa_rule_off_identical():
    res, truth = synth(COUNTEREXAMPLE + [(0, None, False), (None, None, True)])
    rep = xg.run_score(res, truth)
    aa, r = rep["aa"], rep["configs"][CFG]
    assert aa == dict(ok=True, n=24, list_diff=0, rr_diff=0, mrr_off=pytest.approx(r["mrr_before"]))
    assert rep["contract"]["ok"] and rep["contract"]["fired"] == {CFG: 22, xg.CONTROL: 23}


def test_aa_detects_rule_that_is_not_off(monkeypatch):
    """Подмена: при winner None список всё равно переставляется. A/A обязан это увидеть построчно."""
    res, truth = synth([(0, None, True), (1, None, True)])
    real = fl.apply_decision
    monkeypatch.setattr(xg.fl, "apply_decision", lambda f, w: real(f, 1) if w is None else real(f, w))
    aa = xg.run_score(res, truth)["aa"]
    assert not aa["ok"] and aa["list_diff"] == 2 and aa["rr_diff"] == 2
    assert xg.contract_check(res)["errors"]["off_list"] > 0


@pytest.mark.parametrize("edit,tag", [
    (lambda r: r["mols"]["mol000"]["gate"].update(open=False), "moved_closed_gate"),
    (lambda r: r["decisions"][CFG]["mol001"].update(winner=2), "moved_not_fired"),
    (lambda r: r["decisions"][CFG]["mol000"].update(winner=6), "bad_winner"),
    (lambda r: r["decisions"][CFG]["mol000"]["contenders"][0].update(ok=False), "not_passed"),
    (lambda r: r["control"]["mol000"].update(status="no_contender", winner=None), "outside_region"),
    (lambda r: r["mols"]["mol000"]["mkeys"].pop(), "keys_misaligned"),
])
def test_contract_check_catches_violations(edit, tag):
    res, _ = synth([(2, 2, True), (0, None, True)], n=8)
    assert xg.contract_check(res)["ok"]
    edit(res)
    chk = xg.contract_check(res)
    assert not chk["ok"] and chk["errors"][tag] >= 1


def test_official_check_on_real_smiles():
    smis = ["CCOC(=O)c1ccccc1", "CC(=O)OCc1ccccc1", "COC(=O)Cc1ccccc1"]             # один состав
    keys = [xg._canon(s) for s in smis]
    sig = {k: [None] * 3 for k in xg.SIGNALS}
    res = dict(mols=dict(p1=dict(final=smis, mkeys=keys, gate=dict(open=True), signals=sig),
                         p2=dict(final=smis, mkeys=keys, gate=dict(open=True), signals=sig)),
               decisions={CFG: dict(p1=fired(1), p2=dict(status="not_fired", winner=None, contenders=[]))},
               control=dict(p1=dict(status="fired", winner=1), p2=dict(status="fired", winner=1)))
    answers = pd.DataFrame(dict(molecule_id=["p1", "p2", "p3"], smiles=[smis[1], smis[2], "c1ccccc1"]))
    truth = xg.truth_keys(answers, spot=0)
    rep = xg.run_score(res, truth)
    chk = xg.official_check(res, answers, rep)
    assert chk["ok"] and chk["scores"]["base"]["official"] == pytest.approx((1 / 2 + 1 / 3) / 3)
    assert chk["scores"][CFG]["official"] == pytest.approx((1 + 1 / 3) / 3)
    res["mols"]["p2"]["mkeys"] = list(reversed(keys))           # неверные ключи файла решений
    assert not xg.official_check(res, answers, xg.run_score(res, truth))["ok"]
    bad = pd.DataFrame(dict(molecule_id=["p1"], smiles=["not a molecule"]))
    assert xg.official_check(res, bad, rep) == dict(ok=False, error="HostVisibleError", scores=None)


# ---------------------------------------------------------------------------------------------------- контроль ----
def test_control_is_fourth_and_last_configuration():
    assert len(fl.CONFIGS) + 1 <= xg.MAX_CONFIGS == 4 and xg.CONTROL not in fl.CONFIGS


def test_control_picks_nearest_same_formula_contender():
    def inp(forms):
        final = [fl.Cand(smiles=f"S{i}", formula=f) for i, f in enumerate(forms)]
        return fl.MolInput(mid="m", final=final, lib_max=0.5, spectra=[])
    mols = dict(a=inp(["F", "G", "F", "F"]), b=inp(["F", "G", "G"]), c=inp(["F", "F"]),
                d=inp(["F", "G", "G", "G", "G", "G", "F"]))
    gates = dict(a=(True, None, []), b=(True, None, []), c=(False, "lib", []), d=(True, None, []))
    got = xg.control_decisions(mols, gates, fl.CONFIGS["C0"])
    assert got == dict(a=dict(status="fired", winner=2), b=dict(status="no_contender", winner=None),
                       c=dict(status="gate_closed", winner=None), d=dict(status="no_contender", winner=None))


def test_control_for_third_gate_ignores_fragment_thresholds():
    def v(*fails, status="not_fired"):
        return dict(status=status, winner=None, contenders=[dict(pos=i + 1, fail=list(f)) for i, f in enumerate(fails)])
    dec = dict(a=v(["e1_gap"], ["margin_new", "chunks"], []),        # 1-й не прошёл гейт, 2-й прошёл, фрагменты не важны
               b=v(["frag"], ["e1_top"]),                            # без фрагментов гейт не считался: не берём
               c=v([], status="fired"),
               d=dict(status="unscored", reason="e1_tau", winner=None, contenders=[]),
               e=dict(status="gate_closed", reason="lib", winner=None, contenders=[]))
    assert xg.control_for(dec, fl.CONFIGS["C2"]) == dict(
        a=dict(status="fired", winner=2), b=dict(status="third_gate_closed", winner=None),
        c=dict(status="fired", winner=1), d=dict(status="unscored", winner=None),
        e=dict(status="gate_closed", winner=None))
    assert all(set(g) <= set(xg.THIRD_GATE[fl.CONFIGS[c].gate]) for c, g in (("C2", ("e1_top", "e1_gap")),
                                                                            ("C1", ("n_zmargin",))))


def test_score_compares_config_with_its_own_control():
    # K по C0 берёт 2-е место, K по C2 — 3-е (2-е не прошло гейт): на срабатывании C2 контроль совпадает с правилом
    res, truth = synth([(2, 2, True), (0, None, True)])
    res["decisions"]["C0"] = {m: dict(v) for m, v in res["decisions"]["C2"].items()}
    res["control_by_config"] = dict(C2=dict(mol000=dict(status="fired", winner=2),
                                            mol001=dict(status="third_gate_closed", winner=None)))
    assert xg.contract_check(res)["regions"] == {"K": 2, "K:C2": 1} and xg.contract_check(res)["ok"]
    rep = xg.run_score(res, truth)
    assert rep["configs"]["C2"]["control"]["same_winner"] == 1 and rep["configs"]["C0"]["control"]["same_winner"] == 0
    assert rep["configs"]["C2"]["control"]["region_n"] == 1 and rep["configs"]["C0"]["control"]["region_n"] == 2
    assert set(rep["control"]["regions"]) == {"K", "K:C2"}
    xg.print_score(rep)
    res["control_by_config"]["C2"]["mol000"] = dict(status="third_gate_closed", winner=None)
    assert xg.contract_check(res)["errors"]["outside_region"] == 1


def test_control_compare_same_firings_and_region():
    # правило поднимает ответ с 3-го места; K поднимает ближайшего (2-е), ответ не двигается: d_K = 0
    cases = [(2, 2, True), (2, 2, True), (0, None, True), (0, None, True), (1, None, True), (0, None, False)]
    res, truth = synth(cases)
    rep = xg.run_score(res, truth)
    k = rep["configs"][CFG]["control"]
    assert (k["F"], k["same_winner"], k["region_n"]) == (2, 0, 5)
    assert k["sum_rule"] == pytest.approx(4 / 3) and k["sum_control"] == 0
    reg = [0, 0, -1 / 2, -1 / 2, 1 / 2]
    assert k["region_mean"] == pytest.approx(np.mean(reg)) and k["expect_F"] == pytest.approx(2 * np.mean(reg))
    assert k["expect_F_sd"] == pytest.approx(np.std(reg, ddof=1) * np.sqrt(2 * (1 - 2 / 5)))
    assert k["rule_minus_expect"] == pytest.approx(4 / 3 - 2 * np.mean(reg))
    c = rep["control"]
    assert c["name"] == "K" and "GO" in c["verdict"] and "K" not in rep["configs"]
    assert c["regions"]["K"]["n"] == 5
    assert c["regions"]["K"]["events"]["leader_break"] == 2 and c["regions"]["K"]["events"]["leader_fix"] == 1


def test_control_same_winner_means_no_information_on_firings():
    res, truth = synth([(1, 1, True), (0, 1, True)])
    k = xg.run_score(res, truth)["configs"][CFG]["control"]
    assert k["same_winner"] == 2 and k["sum_rule"] == k["sum_control"] == 0


def test_score_without_control_block_old_decisions_file():
    res, truth = synth([(2, 2, True)])
    res.pop("control")
    rep = xg.run_score(res, truth)
    assert rep["control"] is None and rep["configs"][CFG]["control"] is None and rep["aa"]["ok"]
    xg.print_score(rep)


def test_empty_answers_do_not_crash(capsys):
    res, _ = synth([(2, 2, True)])
    rep = xg.run_score(res, {})
    assert rep["N"] == 0 and rep["configs"][CFG]["paired"]["n"] == 0 and rep["configs"][CFG]["paired"]["mean"] is None
    assert rep["aa"]["ok"]


def test_print_score_reports_everything(capsys):
    res, truth = synth(COUNTEREXAMPLE)
    rep = xg.run_score(res, truth, sources={m: "A" for m in truth})
    xg.print_score(rep)
    out = capsys.readouterr().out
    for s in ("промежуточные 15", "Σd -1/6", "A/A: ok", "бутстреп", "источник A", "контроль K",
              "GO §60 (по рангам, Σd ≥ 0): NO-GO", "GO X1 (только C2): нет"):
        assert s in out


# --------------------------------------------------------------------------------------------------- CLI ----
def test_cli_report_end_to_end(tmp_path):
    """Настоящие маленькие SMILES: decide кладёт контроль и контракт в файл решений, score — всё новое в отчёт."""
    smis = ["CCOC(=O)c1ccccc1", "CC(=O)OCc1ccccc1", "COC(=O)Cc1ccccc1", "Cc1ccc(C(=O)OC)cc1"]   # C9H10O2
    rng = np.random.default_rng(1)
    rows, tab = [], {}
    for s in smis:
        tab[s] = dict(key="K" + s, formula="C9H10O2", ident=[xg._canon(s), [["C", 9]]])
    for k in range(4):
        rows.append(dict(molecule_id="p1", ms2_mzs=np.sort(rng.uniform(50, 150, 12)),
                         ms2_normalized_intensities=rng.uniform(0.1, 1, 12), adduct="[M+H]+", precursor_mz=151.075,
                         collision_energy_ev=np.array([10.0 * (k + 1)])))
    pd.DataFrame(rows).to_parquet(tmp_path / "pt.parquet", index=False)
    dump = dict(lists={"base_tail": {"p1": smis}, "engine": {"p1": []}, "pubchem": {"p1": []},
                       "submission.csv": {"p1": smis}}, smiles=tab, ice={}, gl={}, lib_max={"p1": 0.2},
                base_e1={"p1": dict(keys=list(smis), scores=[2.0, 1.5, 1.0, 0.5], forms=["C9H10O2"] * 4)},
                meta=dict(keys_mode="offline", keys_filled=True))
    json.dump(dump, open(tmp_path / "pseudo_dump.json", "w"))
    json.dump(dict(lists=dict(final={"p1": smis})), open(tmp_path / "pseudo_dump_final.json", "w"))
    out = tmp_path / "dec.json"
    xg.main(["decide", "--dump", str(tmp_path / "pseudo_dump.json"), "--spectra", str(tmp_path / "pt.parquet"),
             "--configs", "C0,C2", "--out", str(out)])
    res = json.load(open(out))
    assert res["control"]["p1"] == dict(status="fired", winner=1)
    assert list(res["control_by_config"]) == ["C2"] and res["meta"]["contract"]["checks"]["regions"]["K"] == 1
    c = res["meta"]["contract"]
    assert c["metric_key"]["n_missing"] == 0 and c["metric_key"]["keys_filled"] is True and c["checks"]["ok"]
    assert c["metric_key"]["rdkit"] and c["support"]["n_short"] == 1 and c["go"]["net"] == xg.GO_NET
    assert c["configs"] == dict(rule=["C0", "C1", "C2"], control="K", n=4, limit=4)
    pd.DataFrame(dict(molecule_id=["p1"], smiles=[smis[1]], metric_key=[xg._canon(smis[1])], contributor=["EAWAG"],
                      weight=[1.0])).to_csv(tmp_path / "a.csv", index=False)
    sc = ["score", "--decisions", str(out), "--answers", str(tmp_path / "a.csv"), "--expect-sha", xg.sha256_file(out)]
    xg.main(sc + ["--json", str(tmp_path / "rep.json")])
    rep = json.load(open(tmp_path / "rep.json"))
    assert rep["aa"]["ok"] and rep["contract"]["ok"] and rep["official"]["ok"] and rep["source_col"] == "contributor"
    assert rep["provenance"] == dict(code_same=True, final_source="final", final_ok=True, contract_recorded=True)
    assert rep["answer_weights"] == dict(col=True, n_ne_1=0) and rep["control"]["regions"]["K"]["n"] == 1
    r = rep["configs"]["C0"]
    assert r["per_mol"][0]["old_rank"] == 2 and list(r["by_source"]) == ["EAWAG"]
    xg.main(sc + ["--source-col", "none", "--no-official", "--json", str(tmp_path / "rep2.json")])
    rep2 = json.load(open(tmp_path / "rep2.json"))
    assert "official" not in rep2 and rep2["source_col"] is None and rep2["configs"]["C0"]["by_source"] is None


def _cli_dump(tmp_path, meta, final_extra):
    """Минимальный дамп для отказов decide: до фрагментов дело не доходит."""
    smis = ["CCOC(=O)c1ccccc1", "CC(=O)OCc1ccccc1"]
    tab = {s: dict(key="K" + s, formula="C9H10O2", ident=[s, [["C", 9]]]) for s in smis}
    pd.DataFrame([dict(molecule_id="p1", ms2_mzs=np.array([50.0]), ms2_normalized_intensities=np.array([1.0]),
                       adduct="[M+H]+", precursor_mz=151.075, collision_energy_ev=np.array([10.0]))]
                 ).to_parquet(tmp_path / "pt.parquet", index=False)
    json.dump(dict(lists={"base_tail": {"p1": smis}, "engine": {"p1": []}, "pubchem": {"p1": []},
                          "submission.csv": {"p1": smis}}, smiles=tab, ice={}, gl={}, lib_max={"p1": 0.2},
                   base_e1={"p1": dict(keys=list(smis), scores=[2.0, 1.5], forms=["C9H10O2"] * 2)}, meta=meta),
              open(tmp_path / "pseudo_dump.json", "w"))
    json.dump(dict(lists=dict(final={"p1": smis}), **final_extra), open(tmp_path / "pseudo_dump_final.json", "w"))
    return ["decide", "--dump", str(tmp_path / "pseudo_dump.json"), "--spectra", str(tmp_path / "pt.parquet"),
            "--configs", "C0,C2", "--out", str(tmp_path / "dec.json")]


@pytest.mark.parametrize("meta, final_extra, text", [
    (dict(keys_mode="offline"), dict(rank2_applied=True), "не дозаполнен"),
    (dict(keys_mode="offline", keys_filled=True), dict(rank2_applied=False), "rank2_applied"),
])
def test_decide_refuses(tmp_path, capsys, meta, final_extra, text):
    with pytest.raises(SystemExit):
        xg.main(_cli_dump(tmp_path, meta, final_extra))
    assert text in capsys.readouterr().err and not (tmp_path / "dec.json").exists()


def test_score_ready_refuses_before_answers():
    """Отказ — до чтения ответов, поэтому проверяется сам сторож, без шага score."""
    code = {p.name: xg.sha256_file(p) for p in (pathlib.Path(fl.__file__), pathlib.Path(xg.__file__))}
    good = dict(meta=dict(code_sha256=code, final_source="final", contract={}), decisions={}, mols={})
    assert xg.score_ready(good, "s")["code_same"] is True
    bad = [(good, None), (dict(good, meta=dict(good["meta"], code_sha256={})), "s"),
           (dict(good, meta=dict(good["meta"], final_source="submission.csv (до rank2)")), "s"),
           (dict(good, meta={k: v for k, v in good["meta"].items() if k != "contract"}), "s")]
    for res, sha in bad:
        with pytest.raises(SystemExit, match="не открываю"):
            xg.score_ready(res, sha)
    broken = dict(good, mols={"m": dict(final=["a", "b"], mkeys=["x", "y"], gate=dict(open=False))},
                  decisions={"C0": {"m": dict(status="fired", winner=1, contenders=[dict(pos=1, ok=True)])}})
    with pytest.raises(SystemExit, match="не открываю"):
        xg.score_ready(broken, "s")
