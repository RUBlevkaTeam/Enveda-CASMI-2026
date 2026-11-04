"""X1: правило лидера «проверка фрагментов» (casmi.fragleader) и офлайн-гейт scripts/x1_gate.py — синтетика, без меток.

Решения правила проверяются на подставных наборах фрагментов (без RDKit): каждый порог по очереди сдвигается на
величину своего показателя — на самом показателе правило срабатывает (сравнение ≥), чуть выше — нет и пишет нужную
причину отказа. Скоринг гейта (fix / brk / ΔMRR / доли сигналов / вердикт) — на синтетическом файле решений.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from casmi import fragleader as fl
from casmi.e1 import chem as e1chem

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import x1_gate as xg  # noqa: E402

P = e1chem.PROTON
MASSES = [100.0, 130.0, 160.0, 190.0, 220.0, 250.0, 280.0, 310.0, 340.0, 370.0]   # 10 «фрагментов» запроса


def spec(masses=MASSES, it=None, adduct="[M+H]+", ce=20.0, prec=500.0):
    mz = np.array(masses) + P
    return dict(mz=mz, it=np.ones(len(mz)) if it is None else np.asarray(it, float), adduct=adduct, ce=ce, prec=prec)


def spectra4():
    return [spec(ce=ce) for ce in (20.0, 40.0, 60.0, 80.0)]


def fs(n, extra=()):
    """Набор фрагментов, объясняющий первые n масс запроса (+ лишние массы); d1 = d2."""
    a = np.array(sorted(list(MASSES[:n]) + list(extra)))
    return a, a.copy()


def store_of(frags):
    return fl.FragStore(fragmenter=lambda s: frags.get(s), deltas=lambda a: [P])


def mol(final, lib_max=0.5, spectra=None):
    return fl.MolInput(mid="m", final=final, lib_max=lib_max, spectra=spectra4() if spectra is None else spectra)


def cands(n=6, form="C10H10O2", **over):
    out = [fl.Cand(smiles=f"S{i}", formula=form, ranks=dict(e1=i + 1, e2=None, pubchem=None)) for i in range(n)]
    for i, kw in over.items():
        for k, v in kw.items():
            setattr(out[int(i[1:])], k, v)
    return out


def base_case(**kw):
    """Лидер объясняет 3 из 10 пиков, претендент на 3-м месте — 8 из 10: срабатывает при C0."""
    frags = {f"S{i}": fs(3) for i in range(6)}
    frags["S2"] = fs(8)
    c = cands()
    return mol(c, **kw), store_of(frags)


C0 = fl.CONFIGS["C0"]


# ------------------------------------------------------------------------------------------------- примитивы ----
def test_h_mass_matches_chem():
    assert fl.H_MASS == e1chem.MASS["H"]


def test_explained_asymmetric_h_shift_and_tolerance():
    frag = np.array([100.0])
    H = fl.H_MASS
    mz = np.array([100.0 + 3 * H, 100.0 - 3 * H, 100.0 - 2 * H, 100.004, 100.006])
    d = fl.DEFAULT_CFG
    ok = fl.explained(frag, mz, [0.0], d.h_lo, d.h_hi, d.tol_da, d.tol_ppm)
    assert ok.tolist() == [True, False, True, True, False]
    b = fl.BASELINE_CFG                                     # H ±2, 0.01 Да / 15 ppm
    ok = fl.explained(frag, mz, [0.0], b.h_lo, b.h_hi, b.tol_da, b.tol_ppm)
    assert ok.tolist() == [False, False, True, True, True]
    big = np.array([1000.0])                                # 15 ppm от 1000 = 0.015 Да > 0.01
    assert fl.explained(big, np.array([1000.012]), [0.0], -2, 2, 0.01, 15.0).tolist() == [True]
    assert fl.explained(big, np.array([1000.012]), [0.0], -2, 3, 0.005, 0.0).tolist() == [False]
    assert fl.explained(np.zeros(0), mz, [0.0], -2, 3, 0.005, 0.0).sum() == 0


def test_spectrum_score_depth_credit_and_weights():
    d1, d2 = np.array([100.0]), np.array([100.0, 200.0])
    mz, it = np.array([100.0, 200.0]), np.array([1.0, 1.0])
    assert fl.spectrum_score((d1, d2), mz, it, [0.0], fl.DEFAULT_CFG) == pytest.approx((1 + 0.6) / 2)
    assert fl.spectrum_score((d1, d2), mz, it, [0.0], fl.BASELINE_CFG) == pytest.approx(1.0)
    one = np.array([200.0])
    it2 = np.array([1.0, 0.25])
    lin = dataclasses.replace(fl.DEFAULT_CFG, w2=None)
    assert fl.spectrum_score((one, one), mz, it2, [0.0], lin) == pytest.approx(0.25 / 1.25)
    assert fl.spectrum_score((one, one), mz, it2, [0.0], fl.BASELINE_CFG) == pytest.approx(0.5 / 1.5)
    with pytest.raises(ValueError):
        fl.spectrum_score((one, one), mz, it2, [0.0], dataclasses.replace(lin, weight="log"))


def test_baseline_equals_e1_frag_features_on_real_smiles():
    """BASELINE (0.01 Да / 15 ppm, H ±2, sqrt, набор глубины 2) = доля интенсивности frag_features E1 по спектру."""
    from casmi.e1 import frag as e1frag
    s = "CC(=O)Oc1ccccc1C(=O)O"
    sets = fl.fragment_sets(s)
    assert sets is not None and set(sets[0]) <= set(sets[1]) and len(sets[1]) > len(sets[0])
    rng = np.random.default_rng(0)
    mz = np.sort(np.concatenate([sets[1][rng.choice(len(sets[1]), 6, replace=False)] + P + 0.003,
                                 rng.uniform(50, 180, 8)]))
    it = rng.uniform(0.05, 1.0, len(mz))
    got = fl.spectrum_score(sets, mz, it, fl.ion_deltas("[M+H]+"), fl.BASELINE_CFG)
    ref = e1frag.frag_features(sets[1], [(mz, it, "[M+H]+")])[0]
    assert got == pytest.approx(float(ref), abs=1e-5) and got > 0.2
    assert fl.fragment_sets("*CC") is None


def test_clean_peaks_precursor_floor_topk():
    mz = np.array([50.0, 100.0, 300.005, 300.02, 80.0, 90.0])
    it = np.array([0.001, 10.0, 5.0, 100.0, np.nan, 0.0])
    m, i = fl.clean_peaks(mz, it, prec=300.0)
    assert m.tolist() == [100.0, 300.005] and i.tolist() == [1.0, 0.5]   # выше прекурсора и < 0.2% — прочь
    m, i = fl.clean_peaks(np.arange(200.0), np.arange(1.0, 201.0), prec=None, topk=128)
    assert len(m) == 128 and m[0] == 72.0 and i.max() == 1.0 and np.all(np.diff(m) > 0)


def test_ce_bucket():
    assert [fl.ce_bucket(x) for x in (25.0, 24.9, [20, 40, 60], None, float("nan"), [], "x")] == [3, 2, 4, None, None,
                                                                                                    None, None]


def test_select_spectra_buckets_and_caps():
    few = spec(masses=MASSES[:4])                           # 4 пика — негоден
    same = [spec(ce=20.0, it=np.r_[np.ones(9), 0.005]) for _ in range(3)]
    sel = fl.select_spectra(same + [few], C0)
    assert len(sel) == 2                                    # одна корзина → 2 спектра
    sel = fl.select_spectra([spec(ce=20.0), spec(ce=20.0, adduct="[M+Na]+"), spec(ce=21.0), spec(ce=26.0)], C0)
    assert [s.idx for s in sel] == [0, 1, 2, 3] and sel[3].bucket == ("[M+H]+", 3)
    # в корзине — больше значимых пиков лучше (≥ 1% базового), затем сумма
    weak = spec(ce=20.0, it=np.r_[1.0, np.full(9, 0.005)])
    sel = fl.select_spectra([weak, spec(ce=20.0), spec(ce=20.0)], C0)
    assert [s.idx for s in sel] == [1, 2]
    many = [spec(ce=10.0 * k, adduct=a) for k in range(8) for a in ("[M+H]+", "[M+Na]+")]
    assert len(fl.select_spectra(many, C0)) == 12


def test_tau_and_gap():
    assert fl.e1_gap([0.1, 0.9, 0.5]) == pytest.approx(0.4)
    assert fl.e1_gap([1.0]) is None
    assert fl.tau_from_gaps([0.1, None, 0.5, float("nan"), 0.3]) == pytest.approx(0.3)
    assert fl.tau_from_gaps([]) is None


def test_apply_decision():
    assert fl.apply_decision(list("abcde"), 3) == list("dabce")
    assert fl.apply_decision(list("abcde"), 1) == list("bacde")
    assert fl.apply_decision(list("abc"), None) == list("abc")
    with pytest.raises(ValueError):
        fl.apply_decision(list("abc"), 3)


# ----------------------------------------------------------------------------------------------------- правило ----
def test_base_case_fires_and_audit():
    m, st = base_case()
    d = fl.decide(m, C0, st)
    assert d["status"] == "fired" and d["winner"] == 2 and d["n_spectra"] == 4
    a = next(x for x in d["contenders"] if x["pos"] == 2)
    assert a["frag_new"] == pytest.approx(0.8) and a["margin_new"] == pytest.approx(0.5)
    assert a["margin_old"] == pytest.approx(0.5) and a["chunk_share"] == 1.0 and a["support_channels"] == ["e1"]
    assert [x["pos"] for x in d["contenders"]] == [1, 2, 3, 4, 5]          # места 2–6, позиция 6 (7-е) — нет
    assert all("margin_new" in x["fail"] for x in d["contenders"] if x["pos"] != 2)


@pytest.mark.parametrize("field,stat,tag", [("frag_new_min", "frag_new", "frag_new"),
                                            ("margin_new_min", "margin_new", "margin_new"),
                                            ("margin_old_min", "margin_old", "margin_old"),
                                            ("chunk_share", "chunk_share", "chunks")])
def test_threshold_mutations(field, stat, tag):
    """Порог = показатель → срабатывает (≥); порог чуть выше → нет, причина — этот порог."""
    m, st = base_case()
    a = next(x for x in fl.decide(m, C0, st)["contenders"] if x["pos"] == 2)
    at = dataclasses.replace(C0, **{field: a[stat]})
    above = dataclasses.replace(C0, **{field: a[stat] + 1e-9})
    assert fl.decide(m, at, st)["status"] == "fired"
    d = fl.decide(m, above, st)
    assert d["status"] == "not_fired" and next(x for x in d["contenders"] if x["pos"] == 2)["fail"] == [tag]


def test_frozen_v17_thresholds():
    c = fl.CONFIGS["C0"]
    assert (c.lib_gate, c.min_spectra, c.min_peaks, c.per_bucket, c.max_spectra, c.contenders_upto) == (
        0.87, 3, 5, 2, 12, 6)
    assert (c.frag_new_min, c.margin_new_min, c.margin_old_min) == (0.27, 0.095, 0.028)
    assert (c.chunk_size, c.chunk_margin, c.chunk_share, c.support_rank, c.vote_drop, c.veto_vote) == (
        2, 0.025, 0.70, 5, 0.35, -1)
    assert (c.n_zmargin, c.n_cos_delta, c.n_fp_delta, c.w_nmargin, c.w_supports) == (0.23, 0.003, 0.012, 0.05, 0.01)
    assert {k: v.gate for k, v in fl.CONFIGS.items()} == {"C0": "none", "C1": "neural", "C2": "e1"}
    assert dataclasses.astuple(fl.DEFAULT_CFG)[1:] == (0.005, 0.0, -2, 3, 0.6, "linear")
    assert dataclasses.astuple(fl.BASELINE_CFG)[1:] == (0.01, 15.0, -2, 2, None, "sqrt")
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.lib_gate = 0.9


def test_chunk_votes_strict_margin():
    """Чанки по 2 спектра: 3 спектра → 2 чанка; голос — медиана чанка > chunk_margin (строго)."""
    m, st = base_case(spectra=spectra4()[:3])
    assert fl.decide(m, C0, st)["status"] == "fired"
    cfg = dataclasses.replace(C0, chunk_margin=0.5)        # маржа ровно 0.5 → голос «нет» во всех чанках
    d = fl.decide(m, cfg, st)
    assert d["status"] == "not_fired" and next(x for x in d["contenders"] if x["pos"] == 2)["chunk_share"] == 0.0


def test_one_bad_spectrum_breaks_chunk_share():
    """В одном чанке из двух претендент не лучше лидера → доля голосов 0.5 < 0.7."""
    sp = spectra4()
    sp[2] = spec(masses=[400.0, 410.0, 420.0, 430.0, 440.0, 450.0], ce=60.0)
    sp[3] = spec(masses=[400.0, 410.0, 420.0, 430.0, 440.0, 451.0], ce=80.0)
    m, st = base_case(spectra=sp)
    d = fl.decide(m, C0, st)
    a = next(x for x in d["contenders"] if x["pos"] == 2)
    assert a["chunk_share"] == 0.5 and "chunks" in a["fail"]


def test_gates_lib_spectra_and_list():
    m, st = base_case(lib_max=0.87)
    assert fl.decide(m, C0, st)["reason"] == "lib"
    m, st = base_case(lib_max=0.8699)
    assert fl.decide(m, C0, st)["status"] == "fired"
    m, st = base_case(lib_max=None)
    assert fl.decide(m, C0, st)["reason"] == "lib_missing"
    m, st = base_case(spectra=spectra4()[:2])
    assert fl.decide(m, C0, st)["reason"] == "spectra"
    m, st = base_case(spectra=[spec(ce=20.0)] * 4)          # одна корзина → 2 спектра
    assert fl.decide(m, C0, st)["reason"] == "spectra"
    m, st = base_case()
    m.final = m.final[:1]
    assert fl.decide(m, C0, st)["reason"] == "short_list"


def test_contenders_formula_and_window():
    m, st = base_case()
    m.final[2].formula = "C11H12O2"
    assert fl.decide(m, C0, st)["status"] == "not_fired"
    for c in m.final[1:]:
        c.formula = "C11H12O2"
    assert fl.decide(m, C0, st)["status"] == "no_contender"
    frags = {f"S{i}": fs(3) for i in range(8)}
    frags["S6"] = fs(9)                                    # лучший — на 7-м месте: вне окна 2–6
    m = mol(cands(8))
    assert fl.decide(m, C0, store_of(frags))["status"] == "not_fired"


def test_frag_failures_unscored():
    m, st = base_case()
    st.put("S0", None)
    assert fl.decide(m, C0, st)["reason"] == "leader_frag"
    m, st = base_case()
    st.put("S2", None)
    d = fl.decide(m, C0, st)
    assert d["status"] == "not_fired" and next(x for x in d["contenders"] if x["pos"] == 2)["fail"] == ["frag"]


def test_support_and_veto():
    m, st = base_case()
    m.final[2].ranks = dict(e1=6, e2=None, pubchem=None)   # нет поддержки каналов
    d = fl.decide(m, C0, st)
    assert next(x for x in d["contenders"] if x["pos"] == 2)["fail"] == ["support"]
    m.final[2].sims, m.final[0].sims = dict(gl=0.6), dict(gl=0.5)       # голос GL +1 — поддержка
    assert fl.decide(m, C0, st)["status"] == "fired"
    m.final[2].ranks = dict(e1=1, e2=2, pubchem=3)
    m.final[2].sims, m.final[0].sims = dict(ice=0.5, gl=0.6), dict(ice=0.86, gl=0.5)  # ICE −1, GL +1 → 0: не вето
    assert fl.decide(m, C0, st)["status"] == "fired"
    m.final[2].sims, m.final[0].sims = dict(ice=0.5, gl=0.2), dict(ice=0.86, gl=0.5)  # ICE −1, GL 0 → вето
    d = fl.decide(m, C0, st)
    assert next(x for x in d["contenders"] if x["pos"] == 2)["fail"] == ["veto"]
    m.final[2].sims = dict(ice=0.51, gl=0.2)                # 0.51 ≥ 0.86 − 0.35: голос 0
    assert fl.decide(m, C0, st)["status"] == "fired"


def test_selection_margin_then_supports_then_position():
    frags = {f"S{i}": fs(3) for i in range(6)}
    frags["S2"], frags["S4"] = fs(8), fs(9)
    m = mol(cands())
    assert fl.decide(m, C0, store_of(frags))["winner"] == 4          # большая маржа
    frags["S4"] = fs(8)
    m = mol(cands())
    m.final[4].ranks = dict(e1=5, e2=1, pubchem=None)                 # равные маржи, у S4 две поддержки
    assert fl.decide(m, C0, store_of(frags))["winner"] == 4
    m = mol(cands())
    assert fl.decide(m, C0, store_of(frags))["winner"] == 2          # всё равно — меньшая позиция


def neural_list(n=6, comb=None, cos=None, fp=None):
    comb = comb or [0.0] * n
    cos = cos or [0.5] * n
    fp = fp or [0.5] * n
    return [dict(ok=True, combined=comb[i], cos=cos[i], fp=fp[i]) for i in range(n)]


def test_neural_gate_c1():
    c1 = fl.CONFIGS["C1"]
    m, st = base_case()
    nl = neural_list(comb=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], cos=[0.5, 0.5, 0.503, 0.5, 0.5, 0.5],
                     fp=[0.5, 0.5, 0.488, 0.5, 0.5, 0.5])
    for c, v in zip(m.final, nl):
        c.neural = v
    d = fl.decide(m, c1, st)
    a = next(x for x in d["contenders"] if x["pos"] == 2)
    sd = float(np.std([0, 0, 1, 0, 0, 0]))
    assert d["status"] == "fired" and a["nmargin"] == pytest.approx(1.0 / sd)
    assert a["sel"] == pytest.approx(a["margin_new"] + 0.05 * a["nmargin"] + 0.01 * a["supports"])
    m.final[2].neural = dict(nl[2], cos=0.5029)
    assert next(x for x in fl.decide(m, c1, st)["contenders"] if x["pos"] == 2)["fail"] == ["n_cos"]
    m.final[2].neural = dict(nl[2], fp=0.4879)
    assert next(x for x in fl.decide(m, c1, st)["contenders"] if x["pos"] == 2)["fail"] == ["n_fp"]
    m.final[2].neural = nl[2]
    hi = dataclasses.replace(c1, n_zmargin=a["nmargin"] + 1e-9)
    assert next(x for x in fl.decide(m, hi, st)["contenders"] if x["pos"] == 2)["fail"] == ["n_zmargin"]
    m.final[5].neural = dict(nl[5], ok=False)              # у одного кандидата списка нет скора → вся молекула
    assert fl.decide(m, c1, st)["reason"] == "neural"
    m.final[5].neural = None
    assert fl.decide(m, c1, st)["reason"] == "neural"
    for c in m.final:
        c.neural = dict(ok=True, combined=0.3, cos=0.5, fp=0.5)
    assert fl.decide(m, c1, st)["reason"] == "neural_sd"


def test_e1_gate_c2():
    c2 = fl.CONFIGS["C2"]
    m, st = base_case()
    m.final[0].e1, m.final[2].e1 = 1.0, 0.8
    assert fl.decide(m, c2, st)["reason"] == "e1_tau"
    assert fl.decide(m, c2, st, tau_e1=0.2 + 1e-12)["status"] == "fired"
    d = fl.decide(m, c2, st, tau_e1=0.1)
    a = next(x for x in d["contenders"] if x["pos"] == 2)
    assert a["fail"] == ["e1_gap"] and a["e1_gap"] == pytest.approx(0.2)
    m.final[2].ranks = dict(e1=6, e2=1, pubchem=None)      # поддержка есть (E2), но в топ-5 E1 нет
    assert next(x for x in fl.decide(m, c2, st, tau_e1=1.0)["contenders"] if x["pos"] == 2)["fail"] == ["e1_top"]
    m.final[2].ranks = dict(e1=3, e2=None, pubchem=None)
    m.final[0].e1 = None                                    # лидера нет в E1 — E1 не возражает
    assert fl.decide(m, c2, st, tau_e1=0.0)["status"] == "fired"


def test_unknown_gate_raises():
    m, st = base_case()
    with pytest.raises(ValueError):
        fl.decide(m, dataclasses.replace(C0, gate="magic"), st)


# ----------------------------------------------------------------------------------------------- x1_gate ----
def synth_dump():
    """Мини-дамп: 4 молекулы, список из 6 одинаковых по формуле кандидатов; m1–m3 срабатывают, m4 — гейт закрыт."""
    mids = ["m1", "m2", "m3", "m4"]
    smiles, lists, final = {}, {k: {} for k in ("base_tail", "engine", "pubchem")}, {}
    for m in mids:
        fin = [f"{m}_S{i}" for i in range(6)]
        final[m] = fin
        for i, s in enumerate(fin):
            smiles[s] = dict(key=f"K_{s}", formula="C10H10O2", ident=[f"MK_{s}", [["C", 10]]])
        lists["base_tail"][m] = list(fin)
        lists["engine"][m] = []
        lists["pubchem"][m] = []
    dump = dict(lists=lists, smiles=smiles, ice={m: {} for m in mids}, gl={m: {} for m in mids},
                lib_max={"m1": 0.5, "m2": 0.5, "m3": 0.5, "m4": 0.95},
                base_e1={m: dict(keys=[f"K_{m}_S{i}" for i in range(6)], scores=[1.0, 0.9, 0.85, 0.5, 0.4, 0.3],
                                 forms=["C10H10O2"] * 6) for m in mids})
    frags = {s: fs(3) for s in smiles}
    frags["m1_S2"] = frags["m2_S2"] = frags["m3_S2"] = fs(8)
    spectra = {m: spectra4() for m in mids}
    return dump, final, spectra, frags


def synth_decisions(configs=("C0", "C2")):
    dump, final, spectra, frags = synth_dump()
    mols, extra = xg.build_inputs(dump, final, spectra)
    st = store_of(frags)
    return xg.run_decide(mols, extra, list(configs), st, log=lambda *a, **k: None)


def test_build_inputs_ranks_and_e1():
    dump, final, spectra, _ = synth_dump()
    dump["lists"]["engine"]["m1"] = ["other", "m1_S2"]     # E2: ранг 2
    dump["smiles"]["other"] = dict(key="K_other", formula="C1", ident=None)
    dump["gl"]["m1"] = {"m1_S2": 0.4, "m1_S0": None}
    mols, extra = xg.build_inputs(dump, final, spectra)
    c = mols["m1"].final[2]
    assert c.ranks == dict(e1=3, e2=2, pubchem=None) and c.e1 == 0.85 and c.sims == dict(ice=None, gl=0.4)
    assert mols["m1"].final[0].sims["gl"] is None and extra["m1"]["mkeys"][2] == "MK_m1_S2"
    bad = dict(dump, base_e1={"m1": dict(scores=[1.0])})
    with pytest.raises(ValueError, match="не выровнены"):
        xg.build_inputs(bad, final, spectra)


def test_run_decide_tau_and_statuses():
    res = synth_decisions()
    assert res["tau_e1"]["tau"] == pytest.approx(0.1) and res["tau_e1"]["n"] == 3     # m4: гейт закрыт
    st = {m: v["status"] for m, v in res["decisions"]["C0"].items()}
    assert st == dict(m1="fired", m2="fired", m3="fired", m4="gate_closed")
    # C2: отрыв E1 лидер − претендент 0.15 > τ 0.1 (медиана #1 − #2) → не срабатывает
    st = {m: v["status"] for m, v in res["decisions"]["C2"].items()}
    assert st == dict(m1="not_fired", m2="not_fired", m3="not_fired", m4="gate_closed")
    assert next(x for x in res["decisions"]["C2"]["m1"]["contenders"] if x["pos"] == 2)["fail"] == ["e1_gap"]
    dump, final, spectra, frags = synth_dump()
    mols, extra = xg.build_inputs(dump, final, spectra)
    res2 = xg.run_decide(mols, extra, ["C2"], store_of(frags), tau_e1=0.16, log=lambda *a, **k: None)
    assert res2["tau_e1"] == dict(source="--tau-e1", n=None, tau=0.16)
    assert {m: v["status"] for m, v in res2["decisions"]["C2"].items()}["m1"] == "fired"
    sig = res["mols"]["m1"]["signals"]
    assert sig["frag_default"][2] == pytest.approx(0.8) and sig["e1"][:3] == [1.0, 0.9, 0.85]
    assert res["mols"]["m4"]["gate"] == dict(open=False, reason="lib", n_spectra=4, lib_max=0.95)


def test_score_fix_brk_neutral_and_mrr():
    res = synth_decisions(("C0",))
    truth = {"m1": {"MK_m1_S2"}, "m2": {"MK_m2_S0"}, "m3": {"MK_m3_S4"}, "m4": {"MK_m4_S0"}, "m5": {"X"}}
    rep = xg.run_score(res, truth)
    r = rep["configs"]["C0"]
    assert (r["F"], r["fix"], r["brk"], r["neutral"], r["net"], r["top1_changes"]) == (3, 1, 1, 1, 0, 3)
    # m1: 1/3 → 1; m2: 1 → 1/2; m3: 1/5 → 1/5; m4: 1 → 1; m5 нет в решениях: 0 → 0
    assert r["mrr_before"] == pytest.approx((1 / 3 + 1 + 1 / 5 + 1 + 0) / 5)
    assert r["dmrr"] == pytest.approx((2 / 3 - 1 / 2) / 5) and r["dmrr_mol"] == pytest.approx(2 / 3 - 1 / 2)
    assert r["verdict"].startswith("NO-GO") and rep["N"] == 5
    assert {x["mid"]: x["outcome"] for x in r["firings"]} == dict(m1="fix", m2="brk", m3="neutral")
    sh = rep["shares"]["gate_open"]
    # frag_default ставит первым S2 (0.8) во всех трёх открытых: ответ первым только у m1; финал — только у m2
    assert sh["frag_default"] == dict(n=3, share=1 / 3, final_share=1 / 3, beats_final=True)
    assert sh["e1"] == dict(n=3, share=1 / 3, final_share=1 / 3, beats_final=True) and sh["neural"]["n"] == 0
    assert rep["shares"]["all"]["frag_default"]["n"] == 4


@pytest.mark.parametrize("F,fix,brk,want", [(2, 2, 0, "NO-GO (непроверяемо"), (3, 3, 0, "проходит"),
                                            (5, 4, 1, "проходит"), (5, 3, 2, "NO-GO"), (6, 4, 2, "NO-GO"),
                                            (7, 6, 3, "проходит"), (7, 5, 3, "NO-GO")])
def test_verdict_month_plan(F, fix, brk, want):
    assert xg.verdict(F, fix, brk, "e1").startswith(want)
    if want == "проходит":
        assert "C0 — контроль" in xg.verdict(F, fix, brk, "none")


def test_rr_of_and_bootstrap():
    assert xg.rr_of(["a", None, "b"], {"b"}) == pytest.approx(1 / 3)
    assert xg.rr_of(["x"] * 25 + ["b"], {"b"}) == 0.0
    lo, hi = xg.bootstrap_ci(np.array([0.0, 0.0, 1.0]))
    assert 0.0 <= lo <= hi <= 1.0


def test_frag_cache_roundtrip(tmp_path):
    st = fl.FragStore(fragmenter=lambda s: None)
    st.put("A", (np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])))
    st.put("B", None)
    st.put("C", (np.array([5.0]), np.array([5.0])))
    p = tmp_path / "f.npz"
    xg.save_frag_cache(p, st)
    st2 = fl.FragStore(fragmenter=lambda s: pytest.fail("кэш не прочитан"))
    assert xg.load_frag_cache(p, st2) == 3
    assert st2.get("B") is None and st2.get("A")[1].tolist() == [1.0, 2.0, 3.0] and st2.get("C")[0].tolist() == [5.0]


def test_safe_sources_never_uses_embedded():
    dump = dict(sources=dict(gl_fuse="raise SystemExit('embedded')", ice_fuse="raise SystemExit('embedded')"))
    d, same = xg.safe_sources(dump)
    assert d["sources"]["gl_fuse"] == (ROOT / "src/casmi/glr/fuse.py").read_text(encoding="utf-8")
    assert d["sources"]["ice_fuse"] == (ROOT / "src/casmi/icr/fuse.py").read_text(encoding="utf-8")
    assert same["gl_fuse"] is False and same["ice_fuse"] is False and same["gl_covered_cell"] is None
    assert dump["sources"]["gl_fuse"] == "raise SystemExit('embedded')"        # исходный дамп не тронут


def test_cli_decide_and_score_end_to_end(tmp_path):
    """CLI на настоящих маленьких SMILES (фрагменты — RDKit): decide пишет файл решений и sha, score сверяет sha."""
    smis = ["CCOC(=O)c1ccccc1", "CC(=O)OCc1ccccc1", "COC(=O)Cc1ccccc1", "Cc1ccc(C(=O)OC)cc1"]   # C9H10O2
    rng = np.random.default_rng(1)
    rows, smi_tab = [], {}
    for s in smis:
        smi_tab[s] = dict(key="K" + s, formula="C9H10O2", ident=["MK" + s, [["C", 9]]])
    for k in range(4):
        mz = np.sort(rng.uniform(50, 150, 12))
        rows.append(dict(molecule_id="p1", ms2_mzs=mz, ms2_normalized_intensities=rng.uniform(0.1, 1, 12),
                         adduct="[M+H]+", precursor_mz=151.075, collision_energy_ev=np.array([10.0 * (k + 1)])))
    pd.DataFrame(rows).to_parquet(tmp_path / "pt.parquet", index=False)
    dump = dict(lists={"base_tail": {"p1": smis}, "engine": {"p1": []}, "pubchem": {"p1": []},
                       "submission.csv": {"p1": smis}}, smiles=smi_tab, ice={}, gl={}, lib_max={"p1": 0.2},
                base_e1={"p1": dict(keys=list(smis), scores=[2.0, 1.5, 1.0, 0.5], forms=["C9H10O2"] * 4)})
    json.dump(dump, open(tmp_path / "pseudo_dump.json", "w"))
    json.dump(dict(lists=dict(final={"p1": smis})), open(tmp_path / "pseudo_dump_final.json", "w"))
    out = tmp_path / "dec.json"
    xg.main(["decide", "--dump", str(tmp_path / "pseudo_dump.json"), "--spectra", str(tmp_path / "pt.parquet"),
             "--configs", "C0,C2", "--out", str(out), "--frag-cache", str(tmp_path / "fc.npz"), "--share-min", "0.3"])
    res = json.load(open(out))
    assert res["meta"]["final_source"] == "final" and res["meta"]["share_min"] == 0.3
    assert res["mols"]["p1"]["gate"]["open"] and res["tau_e1"]["tau"] == pytest.approx(0.5)
    assert set(res["decisions"]) == {"C0", "C2"} and res["mols"]["p1"]["signals"]["frag_default"][3] is not None
    assert (tmp_path / "fc.npz").is_file()
    pd.DataFrame(dict(molecule_id=["p1"], smiles=[smis[1]], metric_key=["MK" + smis[1]])).to_csv(tmp_path / "a.csv",
                                                                                                 index=False)
    with pytest.raises(SystemExit, match="sha256"):
        xg.main(["score", "--decisions", str(out), "--answers", str(tmp_path / "a.csv"), "--expect-sha", "0" * 64,
                 "--spot", "0"])
    xg.main(["score", "--decisions", str(out), "--answers", str(tmp_path / "a.csv"), "--expect-sha",
             xg.sha256_file(out), "--spot", "0", "--json", str(tmp_path / "rep.json")])
    rep = json.load(open(tmp_path / "rep.json"))
    assert rep["N"] == 1 and rep["configs"]["C0"]["mrr_before"] == pytest.approx(0.5)
    with pytest.raises(SystemExit):                         # C2 без base_e1 — отказ
        dump.pop("base_e1")
        json.dump(dump, open(tmp_path / "pseudo_dump.json", "w"))
        xg.main(["decide", "--dump", str(tmp_path / "pseudo_dump.json"), "--spectra", str(tmp_path / "pt.parquet"),
                 "--configs", "C2", "--out", str(out)])


def test_truth_keys_spot_check():
    a = pd.DataFrame(dict(molecule_id=["p1", "p2"], smiles=["CCO", "*CC |$R1$|"], metric_key=["LFQSCWFLJHTTHZ", "x"]))
    assert xg.truth_keys(a, spot=1) == {"p1": {"LFQSCWFLJHTTHZ"}}            # R-группа — прочь, сверка RDKit
    with pytest.raises(ValueError, match="не совпал"):
        xg.truth_keys(a.assign(metric_key=["WRONGKEYXXXXXX", "x"]), spot=1)


def test_real_c2_chain_own_k_and_contract():
    """Настоящий fl.decide: авто-τ, срабатывание C2, свой K, контракт, JSON. 2-е место закрыто гейтом E1, 3-е открыто."""
    dump, final, spectra, frags = synth_dump()
    for m in ("m1", "m2", "m3"):
        dump["base_e1"][m]["scores"] = [1.0, 0.5, 0.95, 0.4, 0.3, 0.2]
    mols, extra = xg.build_inputs(dump, final, spectra)
    res = json.loads(json.dumps(xg.run_decide(mols, extra, ["C0", "C2"], store_of(frags), log=lambda *a, **k: None)))
    assert res["tau_e1"]["tau"] == pytest.approx(0.05) and res["tau_e1"]["n"] == 3
    assert res["decisions"]["C2"]["m1"]["winner"] == 2 and res["control"]["m1"]["winner"] == 1
    assert res["control_by_config"]["C2"]["m1"] == dict(status="fired", winner=2)
    assert next(a for a in res["decisions"]["C2"]["m1"]["contenders"] if a["pos"] == 1)["fail"].count("e1_gap") == 1
    chk = xg.contract_check(res)
    assert chk["ok"] and chk["fired"]["C2"] == 3 and chk["regions"]["K:C2"] == 3
    r = xg.run_score(res, {m: {f"MK_{m}_S2"} for m in ("m1", "m2", "m3")})
    assert r["configs"]["C2"]["paired"]["events"]["leader_fix"] == 3 and r["go"] == dict(config="C2", passed=True)
    assert r["configs"]["C2"]["control"]["same_winner"] == 3


def test_real_c2_leader_absent_from_e1_skips_gap_check():
    """D13: лидера нет в списке E1 — проверка отрыва не действует (τ = 0), остаётся только топ-5 E1."""
    dump, final, spectra, frags = synth_dump()
    for m in ("m1", "m2", "m3"):
        dump["lists"]["base_tail"][m] = dump["lists"]["base_tail"][m][1:]
        dump["base_e1"][m]["scores"] = dump["base_e1"][m]["scores"][1:]
    mols, extra = xg.build_inputs(dump, final, spectra)
    res = xg.run_decide(mols, extra, ["C2"], store_of(frags), tau_e1=0.0, log=lambda *a, **k: None)
    assert mols["m1"].final[0].e1 is None and res["decisions"]["C2"]["m1"]["status"] == "fired"
