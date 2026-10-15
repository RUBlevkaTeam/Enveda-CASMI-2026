"""BlockGate+ (casmi.blockgate): слоты, перестановка, пустой проход, паритет признаков обучения и ноутбука,
монотонность, NaN у непокрытых, двойной сдвиг массы электрона, I/O моделей, CLI predict."""
import inspect
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from casmi import blockgate as bg
from casmi import config, fragments, ltr
from casmi.adducts import ELECTRON, PROTON

SMI = {0: ["CCCO", "CC(C)O", "CCOC"], 1: ["CCO", "COC"], 2: ["CCCCO", "CC(C)CO", "CCOCC", "CC(C)(C)O"]}
HAS_MH = {"m1": 1, "m2": 0}


def toy_frame(mols=("m1", "m2"), seed=0, drop=()):
    """Кадр признаков как после featurize + fp + prior + frag: три формулы (изомеры C3H8O, C2H6O, C4H10O)."""
    rng = np.random.default_rng(seed)
    rows = [dict(molecule_id=m, cand_key=f"K:{s}", cand_smiles=s, _form=fm)
            for m in mols for fm, smis in SMI.items() for s in smis if s not in drop]
    f = pd.DataFrame(rows)
    n = len(f)
    for c in bg.DELTA_SRC + bg.FRANK_SRC + ["q_nspec", "q_frac_neg", "q_mass", "q_ncand", "has_train", "pmid_log"]:
        f[c] = rng.random(n)
    f["cos_max"] *= 0.8                                    # без библиотечного гарда
    f.loc[f.index % 4 == 1, ["cos_max", "cos_mean", "ent_max", "nl_max"]] = np.nan   # нет спектров в библиотеке
    f["label"] = (f["cand_smiles"] == "CCCCO").astype(np.int8)
    score = rng.normal(size=n)
    peaks = {}
    for m in mols:
        a = fragments.fragment_masses("CC(C)(C)O")[0][:3] + PROTON
        b = fragments.fragment_masses("CCCCO")[0][-3:] + PROTON
        mz = np.r_[a, b, 77.0]
        it = rng.random(len(mz)) + 0.1
        peaks[m] = (mz, it / it.sum(), np.ones(len(mz), np.int8))
    return f, score, peaks


class FixedP(bg.BCModel):
    """Модель-заглушка: p по «молекула/SMILES» кандидата (по умолчанию 0)."""

    def __init__(self, p: dict, delta=0.1, tau=0.3, **meta):
        super().__init__("fixed", [], meta={"delta": delta, "tau": tau, **meta})
        self.p = p

    def predict(self, rows):
        return (rows["molecule_id"].astype(str) + "/" + rows["cand_smiles"]).map(self.p).fillna(0.0).to_numpy(float)


# ---------------- explain_mask ----------------

def test_explain_mask_matches_explain():
    assert fragments.FRAG_VERSION == "f1"
    rng = np.random.default_rng(1)
    for smi in ("CCO", "CCCCO", "CC(C)(C)O", "c1ccccc1O", "OCC(O)CO"):
        fm = fragments.fragment_masses(smi)[0]
        mz = np.r_[fm[: min(4, len(fm))] + PROTON, fm[0] + PROTON + 2 * fragments.H, rng.uniform(50, 200, 5)]
        it = rng.random(len(mz))
        w, k = fragments.explain_mask(smi, mz, it, 1)
        fi, fn, fw = fragments.explain(smi, mz, it, 1)
        assert fi == pytest.approx(it[w > 0].sum() / it.sum())
        assert fn == pytest.approx((w > 0).mean())
        assert fw == pytest.approx((it * w).sum() / it.sum())
        assert ((k >= 0) == (w > 0)).all() and k.max() <= 2
    assert fragments.explain_mask("not_a_smiles", np.array([50.0]), np.array([1.0]), 1) is None


def test_explain_mask_weight_then_small_h_shift():
    m, ncut = fragments.fragment_masses("CCO")                             # CH2 (2 разреза), CH3, OH, … (1 разрез)
    ch2, ch3 = m[0] + PROTON, m[1] + PROTON
    assert ncut[0] == 2 and ncut[1] == 1
    w, k = fragments.explain_mask("CCO", np.array([ch3, ch2, 300.0]), np.ones(3), 1)
    assert w[0] == 1 and k[0] == 0                                         # точное совпадение одним разрезом
    assert w[1] == 1 and k[1] == 1                                         # вес важнее |k|: CH3 − H лучше CH2
    assert w[2] == 0 and k[2] == -1


# ---------------- гейт ----------------

def test_gate_slot_preservation():
    ids = ["a0", "a1", "b0", "a2", "a3", "b1", "c0"]
    forms = ["A", "A", "B", "A", "A", "B", "C"]
    p = {"a0": 0.1, "a1": 0.2, "a2": 0.3, "a3": 0.9, "b0": 0.5, "b1": 0.4, "c0": 0.9}
    o, a = bg.gate(ids, forms, p, delta=0.2, tau=0.5)
    assert [ids[i] for i in o] == ["a3", "a0", "b0", "a1", "a2", "b1", "c0"]   # c* на слот L, сдвиг по слотам блока
    assert a["bc_changed"] == 1 and a["bc_changed_top1"] == 1 and a["bc_blocks"] == 2
    # член без строки BC неподвижен: слоты переноса — только члены с p
    q = {k: v for k, v in p.items() if k != "a1"}
    o, _ = bg.gate(ids, forms, q, delta=0.2, tau=0.5)
    assert [ids[i] for i in o] == ["a3", "a1", "b0", "a0", "a2", "b1", "c0"]
    # второй блок (первый блок другой формулы) тоже решается, третий — никогда
    p2 = {**p, "b1": 0.95, "c0": 0.0}
    o, a = bg.gate(ids, forms, p2, delta=0.2, tau=0.5)
    assert [ids[i] for i in o] == ["a3", "a0", "b1", "a1", "a2", "b0", "c0"] and a["bc_changed"] == 2
    # c* — только среди мест 2–5 блока
    ids6 = [f"a{i}" for i in range(7)]
    p6 = {x: 0.1 for x in ids6} | {"a5": 0.99}
    o, _ = bg.gate(ids6, ["A"] * 7, p6, delta=0.1, tau=0.3)
    assert o == list(range(7))
    # L1: лидер второго блока на 4-м месте окна — вне lead_pos_max = 3
    o, a = bg.gate(["a0", "a1", "a2", "b0", "b1"], ["A", "A", "A", "B", "B"], {"a0": .5, "a1": .5, "a2": .5,
                   "b0": 0.0, "b1": 0.9}, delta=0.2, tau=0.5, lead_pos_max=3)
    assert o == list(range(5)) and a["bc_blocks"] == 1


def test_gate_guards_and_vetoes():
    ids, forms = ["a0", "a1", "b0"], ["A", "A", "B"]
    p = {"a0": 0.1, "a1": 0.9}
    o, a = bg.gate(ids, forms, p, delta=0.2, tau=0.5, lib={"a0": 0.95})
    assert o == [0, 1, 2] and a["bc_lib_guard"] == 1
    o, a = bg.gate(ids, forms, {"a1": 0.9}, delta=0.2, tau=0.5)
    assert o == [0, 1, 2] and a["bc_leader_uncovered"] == 1
    o, a = bg.gate(ids, forms, p, delta=0.2, tau=0.5, vetoes={"eng": bg.veto_rank({"a0": 0, "a1": 3})})
    assert o == [0, 1, 2] and a["bc_veto_eng"] == 1
    o, _ = bg.gate(ids, forms, p, delta=0.2, tau=0.5, vetoes={"eng": bg.veto_rank({"a1": 0, "a0": 3})})
    assert o == [1, 0, 2]
    assert bg.veto_rank({"a0": 0})("a0", "a1") and not bg.veto_rank({"a1": 0})("a0", "a1")
    o, a = bg.gate(ids, forms, p, delta=0.2, tau=0.5, vetoes={"gl": bg.veto_gl({"a0": 0.5, "a1": 0.4})})
    assert o == [0, 1, 2] and a["bc_veto_gl"] == 1
    o, _ = bg.gate(ids, forms, p, delta=0.2, tau=0.5, vetoes={"gl": bg.veto_gl({"a0": 0.5})})   # c* без GL — нет вето
    assert o == [1, 0, 2]


def test_gate_output_is_permutation():
    rng = np.random.default_rng(0)
    for _ in range(400):
        n = int(rng.integers(1, 30))
        forms = rng.integers(0, 4, n).tolist()
        ids = [f"c{i}" for i in range(n)]
        p = {x: float(rng.random()) for x in ids if rng.random() < 0.8}
        o, a = bg.gate(ids, forms, p, delta=float(rng.uniform(0, 0.4)), tau=float(rng.uniform(0, 0.6)),
                       lead_pos_max=int(rng.integers(1, 6)) if rng.random() < 0.5 else None)
        assert sorted(o) == list(range(n))
        moved = [i for i in range(n) if o[i] != i]
        assert all(forms[o[i]] == forms[i] for i in range(n))            # слоты блоков сохранены
        assert all(ids[i] in p for i in moved)                             # без строки BC — неподвижны
        assert len({forms[i] for i in moved}) <= 2 and a["bc_changed"] <= 2
        for fm in {forms[i] for i in moved}:                               # один обмен на блок: новый лидер — c*
            pos = [i for i in range(n) if forms[i] == fm]
            assert o[pos[0]] in pos[1:5] and p[ids[o[pos[0]]]] >= max(p[ids[j]] for j in pos[1:5] if ids[j] in p)


def test_gate_noop_without_p_or_low_p():
    ids, forms = ["a0", "a1", "a2"], ["A", "A", "A"]
    assert bg.gate(ids, forms, {}, delta=0.1, tau=0.3)[0] == [0, 1, 2]
    assert bg.gate(ids, forms, None, delta=0.1, tau=0.3)[0] == [0, 1, 2]
    assert bg.gate(ids, forms, {"a0": 0.1, "a1": 0.25}, delta=0.1, tau=0.3)[0] == [0, 1, 2]   # ниже τ
    assert bg.gate(ids, forms, {"a0": 0.5, "a1": 0.55}, delta=0.1, tau=0.3)[0] == [0, 1, 2]   # отрыв меньше δ
    assert bg.gate(ids, forms, {"a0": 0.5, "a1": float("nan")}, delta=0.1, tau=0.3)[0] == [0, 1, 2]


def test_gate_is_embeddable():
    ns = {}
    exec(inspect.getsource(bg.gate), ns)                                   # как встраивание в ноутбук
    kw = bg.gate.__kwdefaults__
    assert kw["lib_tau"] == bg.LIB_TAU and kw["max_blocks"] == bg.MAX_BLOCKS and kw["cand_ranks"] == bg.CAND_RANKS
    o, _ = ns["gate"](["a", "b"], [0, 0], {"a": 0.1, "b": 0.9}, delta=0.2, tau=0.5)
    assert o == [1, 0]


def test_tripwire():
    assert not bg.tripwire(10, 400, 0.05) and bg.tripwire(41, 400, 0.05) and bg.tripwire(81, 400, 0.1)
    assert not bg.tripwire(80, 400, 0.1) and not bg.tripwire(0, 0)


# ---------------- L1 ----------------

def test_apply_ours_noop_without_model_or_low_p(tmp_path):
    f, s, peaks = toy_frame()
    aud = {}
    out = bg.apply_ours(f, s, None, peaks, HAS_MH, audit=aud, log=lambda *_: None)
    assert np.array_equal(out, s) and aud["bc_status"] == "no model" and aud["bc_error"] == 1
    out = bg.apply_ours(f, s, tmp_path / "missing.json", peaks, HAS_MH, log=lambda *_: None)
    assert np.array_equal(out, s)
    aud = {}
    rp = tmp_path / "rows.parquet"
    out = bg.apply_ours(f, s, FixedP({}), peaks, HAS_MH, rows_out=rp, audit=aud, top1_ref=1.0, log=lambda *_: None)
    assert np.array_equal(out, s) and aud["bc_status"] == "ok" and aud["bc_changed"] == 0
    assert len(pd.read_parquet(rp))
    d = FixedP({}).to_dict() | {"kind": "clogit", "bg_version": "bg0"}
    (tmp_path / "old.json").write_text(json.dumps(d))
    aud = {}
    out = bg.apply_ours(f, s, tmp_path / "old.json", peaks, HAS_MH, audit=aud, log=lambda *_: None)
    assert np.array_equal(out, s) and aud["bc_error"] == 1


def test_apply_ours_swaps_scores_between_slots(tmp_path):
    f, s, peaks = toy_frame()
    win = bg.select_blocks(f, s)
    g = win[(win["molecule_id"] == "m2") & (win["_sel"])]
    top = g[g["_wrank"] == 1]
    blk = g[g["_bk"] == top["_bk"].iloc[0]].sort_values("r_blk")
    c_smi = blk["_row"].map(f["cand_smiles"]).iloc[-1]                     # последний член блока лидера m2
    model = FixedP({f"m2/{c_smi}": 0.9})
    aud = {}
    rp = tmp_path / "rows.parquet"
    new = bg.apply_ours(f, s, model, peaks, HAS_MH, rows_out=rp, audit=aud, top1_ref=1.0, log=lambda *_: None)
    assert aud["bc_changed_top1"] == 1 and aud["bc_changed"] >= 1
    for m in ("m1", "m2"):                                                 # перестановка значений скоров молекулы
        sel = (f["molecule_id"] == m).to_numpy()
        assert sorted(new[sel]) == sorted(s[sel])
    before = ltr.rank_top(f, s)["m2"]
    after = ltr.rank_top(f, new)["m2"]
    assert after[0] == c_smi
    form_of = dict(zip(f["cand_smiles"], f["_form"]))
    assert [form_of[x] for x in after] == [form_of[x] for x in before]   # слоты формул на местах
    others = [x for x in before if form_of[x] != form_of[c_smi]]
    assert [x for x in after if form_of[x] != form_of[c_smi]] == others
    assert ltr.rank_top(f, new)["m1"] == ltr.rank_top(f, s)["m1"]          # у m1 p = 0 — порядок прежний
    rows = pd.read_parquet(rp)
    assert (rows.loc[rows["cand_smiles"] == c_smi, "bc_action"] == "swap").any()
    assert rows.loc[(rows["cand_smiles"] == c_smi) & (rows["molecule_id"] == "m2"), "bc_new_wrank"].iloc[0] == 1
    # предохранитель на прогон: 1 из 2 молекул со сменой топ-1 > max(2 × 0.01, 10%)
    aud = {}
    new = bg.apply_ours(f, s, model, peaks, HAS_MH, audit=aud, top1_ref=0.01, log=lambda *_: None)
    assert np.array_equal(new, s) and aud["bc_tripwire"] == 1


# ---------------- признаки ----------------

def test_features_train_path_equals_notebook_path(tmp_path):
    f, s, peaks = toy_frame()
    rp = tmp_path / "rows.parquet"
    bg.apply_ours(f, s, FixedP({}), peaks, {"m1": 1, "m2": 0}, rows_out=rp, top1_ref=1.0, log=lambda *_: None)
    nb = pd.read_parquet(rp)
    nb = nb[nb["bc_row"] == 1]                                             # строки BC (bc_row = 0 — только карта гарда)
    # путь обучения: _qid = молекула|режим, у режима c другой набор кандидатов и другой (OOF) скор
    f_c, s_c, _ = toy_frame(seed=5, drop=("CCCO", "CCOCC"))
    tr = pd.concat([f.assign(_qid=f["molecule_id"] + "|a", _fold=0, _mode="a"),
                    f_c.assign(_qid=f_c["molecule_id"] + "|c", _fold=0, _mode="c")], ignore_index=True)
    rows = bg.core_features(tr, np.r_[s, s_c], peaks, "_qid", {"m1": 1, "m2": 0})
    ra = rows[rows["_qid"].str.endswith("|a")]
    key = ["molecule_id", "cand_key"]
    a = ra.set_index(key).sort_index()
    b = nb.set_index(key).sort_index()
    assert a.index.equals(b.index) and len(a) >= 10
    for c in bg.CORE_FEATURES + bg.NANBLIND_FEATURES:
        np.testing.assert_allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-12, err_msg=c)
    assert (rows["_bg_version"] == bg.BG_VERSION).all()
    assert set(rows.loc[rows["_qid"].str.endswith("|c"), "cand_smiles"]).isdisjoint({"CCCO", "CCOCC"})
    # float32 (load_train_lean) — тот же смысл в пределах точности
    tr32 = tr.copy()
    num = [c for c in bg.DELTA_SRC + bg.FRANK_SRC if c in tr32.columns]
    tr32[num] = tr32[num].astype(np.float32)
    r32 = bg.core_features(tr32, np.r_[s, s_c], peaks, "_qid", {"m1": 1, "m2": 0})
    np.testing.assert_allclose(r32[bg.CORE_FEATURES].to_numpy(float), rows[bg.CORE_FEATURES].to_numpy(float),
                               rtol=1e-5, atol=1e-6)


def test_feature_lists_exclude_provenance():
    assert not set(bg.CORE_FEATURES) & bg.EXCLUDED and not set(bg.SIM_FEATURES) & bg.EXCLUDED
    assert len(set(bg.CORE_FEATURES)) == len(bg.CORE_FEATURES)
    assert set(bg.MONO_CORE) <= set(bg.CORE_FEATURES) and set(bg.MONO_SIM) <= set(bg.SIM_FEATURES)
    assert set(bg.CLOGIT_FEATURES) <= set(bg.CORE_FEATURES)
    assert not any(c.startswith(("co_", "pmid", "pp_")) for c in bg.CORE_FEATURES)


def test_select_blocks_rules():
    f, s, _ = toy_frame(mols=("m1",))
    s = np.arange(len(f))[::-1].astype(float)                            # порядок строк = порядок A4R
    f.loc[0, "cos_max"] = 0.95                                             # лидер блока формулы 0 — гард
    win = bg.select_blocks(f, s)
    assert win["_wrank"].tolist() == list(range(1, len(f) + 1))
    assert not win.loc[win["_form"] == 0, "_sel"].any() and win.attrs["n_lib_guard"] == 1
    assert win.loc[win["_form"] == 2, "_sel"].sum() == 4
    # окно 6: формула 0 (гард), формула 1 (2 члена, лидер на 4-м месте), формула 2 — один член в окне (не блок)
    win = bg.select_blocks(f, s, top_n=6, members=1)
    assert len(win) == 6 and win.loc[win["_form"] == 1, "blk_lead_rank"].tolist() == [4, 4]
    assert win.loc[win["_form"] == 1, "_sel"].tolist() == [True, False]   # члены — топ-members блока
    assert not win.loc[win["_form"] == 2, "_sel"].any() and (win.loc[win["_form"] == 2, "_blk"] == -1).all()
    win = bg.select_blocks(f, s, lead_max=3)                               # лидеры формул 1 и 2 на 4-м и 6-м местах
    assert not win.loc[win["_form"] == 1, "_sel"].any() and not win.loc[win["_form"] == 2, "_sel"].any()


def test_core_features_nan_for_uncovered():
    f, s, peaks = toy_frame(mols=("m1",))
    f.loc[f["cand_smiles"] == "CCOCC", "cand_smiles"] = "not_a_smiles"
    rows = bg.core_features(f, s, peaks)
    raw = f["cos_max"].to_numpy()[rows["_row"].to_numpy()]
    lead_raw = pd.Series(np.where(rows["is_lead"] == 1, raw, np.nan)).groupby(rows["_blk"].to_numpy()).transform("max")
    expect_nan = np.isnan(raw) | np.isnan(lead_raw.to_numpy())             # нет спектров у члена или у L — NaN, не 0
    assert expect_nan.any() and (rows["d_cos_max"].isna().to_numpy() == expect_nan).all()
    bad = rows["cand_smiles"] == "not_a_smiles"
    if bad.any():
        assert rows.loc[bad, bg.D_FEATURES].isna().all().all()
        assert rows.loc[~bad, "iso_own_int"].notna().all()
    lead = rows[rows["is_lead"] == 1]
    assert (lead[["dz", "iso_lead_plus", "iso_lead_minus", "disc_w"]].fillna(0) == 0).all().all()
    np.testing.assert_allclose(rows.groupby("_blk")["p_soft"].sum(), 1.0)
    r2 = bg.core_features(f, s, {}, has_mh=None)                          # нет пиков — D и n_raw_peaks NaN
    assert r2[bg.D_FEATURES + ["n_raw_peaks", "has_mh"]].isna().all().all()


def test_sim_features_nan_for_uncovered():
    rows = pd.DataFrame({"_blk": [1, 1, 1, 2, 2, 3, 3], "is_lead": [1, 0, 0, 1, 0, 1, 0],
                         "q_lib": 0.5, "blk_size": [3, 3, 3, 2, 2, 2, 2]})
    p = np.array([0.5, 0.3, 0.2, 0.6, 0.4, 0.5, 0.5])
    gl = np.array([0.4, np.nan, 0.6, np.nan, 0.7, 0.3, np.nan])
    sf = bg.sim_features(rows, p, gl)
    assert np.isnan(sf["gl_z"].iloc[[1, 3, 4, 5, 6]]).all()                # непокрытые и одиночное покрытие — NaN
    assert sf["gl_z"].iloc[2] > 0 > sf["gl_z"].iloc[0]
    assert np.isnan(sf["gl_gap"].iloc[[1, 3, 4, 6]]).all() and sf["gl_gap"].iloc[2] == pytest.approx(0.2)
    assert np.isnan(sf["gl_rank"].iloc[1]) and sf["gl_rank"].iloc[2] == 1
    assert sf["n_gl"].tolist() == [2, 2, 2, 1, 1, 1, 1] and sf["gl_cov"].iloc[0] == pytest.approx(2 / 3)
    assert sf["dlp"].iloc[0] == 0 and sf["dlp"].iloc[1] < 0
    blk = rows["_blk"].to_numpy()
    assert np.isnan(bg.coverage_dropout(gl, blk, p_block=1.0)).all()
    np.testing.assert_array_equal(bg.coverage_dropout(gl, blk, p_block=0.0), gl)
    d = bg.coverage_dropout(np.ones(4000), np.repeat(np.arange(1000), 4), seed=1)
    assert 0.1 < np.isnan(d).mean() < 0.2 and (pd.Series(np.isnan(d)).groupby(np.repeat(np.arange(1000), 4)).nunique() == 1).all()


def test_double_electron_shift_caught():
    pk = {"e1": (np.array([100.0, 200.0]), np.array([0.5, 0.5]), np.array([1, -1], np.int8)),
          "n1": (np.array([150.0]), np.array([1.0]), np.array([1], np.int8))}
    once = bg.shift_electron(pk, ["e1"])
    assert once["e1"][0][0] == pytest.approx(100.0 - ELECTRON) and once["e1"][0][1] == 200.0   # минус — не трогаем
    assert once["n1"] is pk["n1"] and pk["e1"][0][0] == 100.0                # исходный словарь не изменён
    with pytest.raises(ValueError, match="двойной сдвиг"):
        bg.shift_electron(once, ["e1"])
    twice_other = bg.shift_electron(once, ["n1"])                           # другая молекула — можно
    assert twice_other["n1"][0][0] == pytest.approx(150.0 - ELECTRON)
    mz, it, pol = once["e1"]                                                # распаковка как у query_raw_peaks
    assert len(mz) == 2
    f, s, peaks = toy_frame(mols=("m1",))
    r = bg.core_features(f, s, bg.shift_electron(peaks, ["m1"]))
    assert r["iso_own_int"].notna().any()
    assert bg.electron_effect(r, peaks, ["m1"]) == 0.0                     # пики в центре допуска — статус не меняется
    edge = fragments.fragment_masses("CCO")[0][1] + PROTON + fragments.TOL_DA - ELECTRON / 2   # у края допуска
    pk = {"m1": (np.array([edge]), np.array([1.0]), np.array([1], np.int8))}
    rr = pd.DataFrame({"molecule_id": ["m1"], "cand_smiles": ["CCO"]})
    assert bg.electron_effect(rr, pk, ["m1"]) == 0.0
    pk = {"m1": (np.array([edge + ELECTRON]), np.array([1.0]), np.array([1], np.int8))}   # за краем; сдвиг возвращает
    assert bg.electron_effect(rr, pk, ["m1"]) == 1.0


# ---------------- модели ----------------

def synth_rows(n_blk=600, seed=0):
    """Блоки по 4 члена: ответ — член с наибольшим dz − iso_lead_minus + шум (в 70% блоков ответ есть)."""
    rng = np.random.default_rng(seed)
    blk = np.repeat(np.arange(n_blk), 4)
    rows = pd.DataFrame({"_blk": blk, "_q": blk // 2, "_fold": (blk // 2) % 4,
                         "is_lead": np.tile([1, 0, 0, 0], n_blk), "r_blk": np.tile([1, 2, 3, 4], n_blk)})
    rows["dz"] = np.where(rows["is_lead"] == 1, 0.0, -rng.random(len(rows)))
    rows["iso_lead_minus"] = np.where(rows["is_lead"] == 1, 0.0, rng.random(len(rows)) * 0.5)
    rows["p_soft"] = rng.random(len(rows))
    u = 3 * rows["dz"] - 4 * rows["iso_lead_minus"] + rng.normal(0, 0.5, len(rows))
    best = u.groupby(blk).transform("max") == u
    rows["label"] = (best & np.repeat(rng.random(n_blk) < 0.7, 4)).astype(np.int8)
    return rows


def test_monotonicity():
    rows = synth_rows()
    feats = ["dz", "iso_lead_minus", "p_soft"]
    m, oof = bg.train_bc(rows, feats, kind="core", seeds=(0,), n_rounds=60,
                         params={"min_data_in_leaf": 5, "num_leaves": 7, "learning_rate": 0.1}, verbose=False)
    assert len(m.boosters) == 4 and len(oof) == len(rows)
    grid = pd.DataFrame({"dz": np.linspace(-1, 0, 41), "iso_lead_minus": 0.2, "p_soft": 0.5, "_blk": 0})
    for fn in (m.raw, m.predict):
        assert (np.diff(fn(grid)) >= -1e-12).all()
    grid2 = pd.DataFrame({"dz": -0.3, "iso_lead_minus": np.linspace(0, 0.5, 26), "p_soft": 0.5, "_blk": 0})
    assert (np.diff(m.predict(grid2)) <= 1e-12).all()
    ix, iy = m.iso_x, m.iso_y
    assert (np.diff(ix) > 0).all() and (np.diff(iy) >= 0).all()
    sim = pd.DataFrame({"lp": rows["dz"] * 3, "gl_z": rows["iso_lead_minus"], "_fold": rows["_fold"],
                        "label": rows["label"], "_blk": rows["_blk"]})
    ms, _ = bg.train_bc(sim, ["lp", "gl_z"], kind="sim", seeds=(0,), n_rounds=40,
                        params={"min_data_in_leaf": 5}, verbose=False)
    g = pd.DataFrame({"lp": np.linspace(-3, 0, 31), "gl_z": 0.1})
    assert (np.diff(ms.predict(g)) >= -1e-12).all()


def test_fit_isotonic():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    y = np.array([0, 1, 0, 1, 1])
    ix, iy = bg.fit_isotonic(x, y)
    np.testing.assert_allclose(np.interp(x, ix, iy), [0, 0.5, 0.5, 1, 1])
    ix, iy = bg.fit_isotonic(x, y, w=np.array([1, 1, 3, 1, 1]))
    np.testing.assert_allclose(np.interp(x, ix, iy), [0, 0.25, 0.25, 1, 1])


def test_model_roundtrip_and_clogit(tmp_path):
    rows = synth_rows(300)
    feats = ["dz", "iso_lead_minus", "p_soft"]
    m, _ = bg.train_bc(rows, feats, seeds=(0, 1), n_rounds=30, params={"min_data_in_leaf": 5}, verbose=False)
    m.meta.update(delta=0.1, tau=0.3)
    m.save(tmp_path / "BCC.json")
    m2 = bg.BCModel.load(tmp_path / "BCC.json")
    np.testing.assert_allclose(m2.predict(rows), m.predict(rows), atol=1e-12)
    assert m2.meta["delta"] == 0.1 and len(m2.boosters) == 8
    c, oof = bg.train_clogit(rows, feats)
    assert c.kind == "clogit" and c.clogit["coef"][0] > 0 > c.clogit["coef"][1]   # dz ↑, iso_lead_minus ↓
    np.testing.assert_allclose(pd.Series(oof).groupby(rows["_blk"].to_numpy()).sum(), 1.0)
    c.save(tmp_path / "BCC_cl.json")
    np.testing.assert_allclose(bg.BCModel.load(tmp_path / "BCC_cl.json").predict(rows), c.predict(rows), atol=1e-12)
    d = json.loads((tmp_path / "BCC.json").read_text()) | {"bg_version": "bg0"}
    (tmp_path / "old.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="версии"):
        bg.BCModel.load(tmp_path / "old.json")


def test_select_thresholds():
    f, s, _ = toy_frame(mols=("m1", "m2"))
    win = bg.select_blocks(f, s)
    rows = win[win["_sel"]]
    lab = win.set_index("_row")["label"]
    p = pd.Series(np.where(lab.reindex(rows["_row"]).to_numpy() == 1, 0.8, 0.1), index=rows["_row"].to_numpy())
    d, t, tab = bg.select_thresholds(win, p, lead_pos_max=None)
    assert len(tab) == len(bg.DELTA_GRID) * len(bg.TAU_GRID)
    if tab["gain"].max() > 0:
        row = tab[(tab.delta == d) & (tab.tau == t)].iloc[0]
        assert row["gain"] >= 0.8 * tab["gain"].max() and row["brk"] == 0
    r = bg.simulate(win, p, 0.05, 0.2, lead_pos_max=None)
    assert (r["rr1"] >= r["rr0"]).all()


# ---------------- L2/L3: CLI ----------------

def _cli_inputs(tmp_path):
    f, s, peaks = toy_frame()
    rp = tmp_path / "rows.parquet"
    bg.apply_ours(f, s, FixedP({}), peaks, HAS_MH, rows_out=rp, apply=False, top1_ref=1.0, log=lambda *_: None)
    rows = pd.read_parquet(rp)
    bc = rows[rows["bc_row"] == 1]
    win = bg.select_blocks(f, s)
    windows, target = {}, {}
    for m, g in win.groupby("molecule_id"):
        smis = g["_row"].map(f["cand_smiles"]).tolist()
        windows[m] = {"ids": smis, "forms": [f"F{x}" for x in g["_form"]]}
        lead_form = g["_form"].iloc[0]
        blk = [x for x, fm in zip(smis, g["_form"]) if fm == lead_form]
        if len(blk) >= 2 and blk[1] in set(bc.loc[bc["molecule_id"] == m, "cand_smiles"]):
            target[m] = (blk[0], blk[1])
    cl = bg.BCModel("clogit", ["dz"], clogit={"mean": [0.0], "std": [1.0], "coef": [0.0]},
                    meta={"delta": 0.2, "tau": 0.5, "top1_rate_valid": 1.0})
    return rows, windows, target, cl


def test_predict_cli(tmp_path):
    rows, windows, target, cl = _cli_inputs(tmp_path)
    assert target
    m, (lead, cand) = next(iter(target.items()))
    rows["p_core"] = np.where((rows["molecule_id"] == m) & (rows["cand_smiles"] == cand), 0.9,
                              np.where(rows["molecule_id"] == m, 0.1, 0.0))
    rp = tmp_path / "rows_p.parquet"
    rows.to_parquet(rp)
    (tmp_path / "win.json").write_text(json.dumps(windows))
    (tmp_path / "eng.json").write_text(json.dumps({m: [lead, cand]}))
    (tmp_path / "gl.json").write_text(json.dumps({m: {lead: 0.1, cand: 0.5}}))
    out = tmp_path / "out.json"
    args = ["predict", "--rows", str(rp), "--windows", str(tmp_path / "win.json"), "--delta", "0.2", "--tau", "0.5",
            "--top1-ref", "1.0", "--out", str(out)]
    assert bg.main(args) == 0
    res = json.loads(out.read_text())
    assert res["status"] == "ok" and set(res["orders"]) == {m}
    o = res["orders"][m]
    ids = windows[m]["ids"]
    assert sorted(o) == list(range(len(ids))) and ids[o[0]] == cand
    forms = windows[m]["forms"]
    assert [forms[i] for i in o] == forms
    assert res["p"][m][cand] == pytest.approx(0.9) and res["src"][m] == "core"
    # вето ENG (ENG ставит L выше c*) — обмена нет; вето только сокращает число обменов
    assert bg.main(args + ["--eng", str(tmp_path / "eng.json")]) == 0
    res = json.loads(out.read_text())
    assert res["orders"] == {} and res["audit"]["bc_veto_eng"] == 1
    # GL у молекулы есть, BC-sim нет → p из BC-core, вето GL не срабатывает (GL за c*)
    assert bg.main(args + ["--gl", str(tmp_path / "gl.json")]) == 0
    assert set(json.loads(out.read_text())["orders"]) == {m}
    # ошибка (нет модели) → status error, пустые orders, код 1
    assert bg.main(args + ["--core", str(tmp_path / "missing.json")]) == 1
    res = json.loads(out.read_text())
    assert res["status"].startswith("error") and res["orders"] == {} and res["audit"]["bc_error"] == 1


def test_predict_sim_level(tmp_path):
    rows, windows, target, _ = _cli_inputs(tmp_path)
    m, (lead, cand) = next(iter(target.items()))
    rows["p_core"] = 0.3
    gl = {m: {lead: 0.1, cand: 0.9}}
    sim = FixedP({}, delta=0.2, tau=0.5)
    sim.predict = lambda r: np.where(r["gl_gap"].fillna(0) > 0.5, 0.95, 0.2)   # p_sim растёт с отрывом GL
    res = bg.predict(rows, FixedP({}, delta=0.2, tau=0.5), sim, gl, windows, top1_ref=1.0)
    assert res["src"][m] == "sim" and all(v == "core" for k, v in res["src"].items() if k != m)
    assert m in res["orders"] and windows[m]["ids"][res["orders"][m][0]] == cand


def test_predict_module_subprocess(tmp_path):
    rows, windows, _, _ = _cli_inputs(tmp_path)
    rp = tmp_path / "rows_p.parquet"
    rows.assign(p_core=0.0).to_parquet(rp)
    (tmp_path / "win.json").write_text(json.dumps(windows))
    out = tmp_path / "out.json"
    r = subprocess.run([sys.executable, "-m", "casmi.blockgate", "predict", "--rows", str(rp), "--windows",
                        str(tmp_path / "win.json"), "--delta", "0.2", "--tau", "0.5", "--out", str(out)],
                       capture_output=True, text=True, cwd=config.PROJECT_ROOT, timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads(out.read_text())
    assert res["status"] == "ok" and res["orders"] == {} and "BC predict: ok" in r.stdout


# ---------------- правки ревью: NaN-провенанс, NaN-формулы, опора tripwire, гард L2/L3, входы, ik14 ----------------

def prov_frame():
    """Игрушечный кадр, где NaN библиотечных колонок = has_train 0, NaN np_likeness = in_coconut 0 (как в features)."""
    f, s, peaks = toy_frame(mols=("m1", "m2"))
    f["has_train"] = f["cos_max"].notna().astype(np.int8)
    f["in_coconut"] = (np.arange(len(f)) % 3 != 0).astype(np.int8)
    f["np_likeness"] = np.where(f["in_coconut"] == 1, f["np_likeness"], np.nan)
    f["cos_max_frank"] = f.groupby(["molecule_id", "_form"])["cos_max"].rank(ascending=False, method="min")
    return f, s, peaks


def test_provenance_nan_features_reproduce_has_train_in_coconut():
    f, s, peaks = prov_frame()
    rows = bg.core_features(f, s, peaks, has_mh=HAS_MH)
    pf = bg.provenance_features(rows, f)
    assert list(pf.columns) == bg.PROV_ONLY_FEATURES and pf.index.equals(rows.index)
    pos = rows["_row"].to_numpy()
    ht, ic = f["has_train"].to_numpy()[pos], f["in_coconut"].to_numpy()[pos]
    assert 0 < ht.mean() < 1 and 0 < ic.mean() < 1
    np.testing.assert_array_equal(pf["na_cos_max"], 1 - ht)                 # NaN cos_max ≡ has_train = 0
    np.testing.assert_array_equal(pf["na_np_likeness"], 1 - ic)             # NaN np_likeness ≡ in_coconut = 0
    np.testing.assert_array_equal(pf["na_cos_max_frank"], 1 - ht)           # ранг наследует NaN
    np.testing.assert_array_equal(pf["has_train"], ht)
    lead = rows["is_lead"].to_numpy() == 1
    blk = rows["_blk"].to_numpy()
    lead_ht = pd.Series(np.where(lead, ht, np.nan)).groupby(blk).transform("max").to_numpy()
    np.testing.assert_array_equal(pf["L_has_train"], lead_ht)
    np.testing.assert_array_equal(pf["na_L_cos_max"], 1 - lead_ht)
    assert pf["co_annot"].isna().all() and (pf["na_an_ws"] == 0).all()     # колонки нет — NaN, а не флаг
    # канал утечки, ради которого тест: NaN дельты члена ≡ has_train = 0 у члена или у L
    np.testing.assert_array_equal(rows["d_cos_max"].isna().to_numpy(), (ht == 0) | (lead_ht == 0))
    np.testing.assert_array_equal(rows["d_np_likeness"].isna().to_numpy(),
                                  (pf["na_np_likeness"] == 1).to_numpy() | (pf["na_L_np_likeness"] == 1).to_numpy())


def test_nanblind_features():
    f, s, peaks = prov_frame()
    rows = bg.core_features(f, s, peaks, has_mh=HAS_MH)
    blk = rows["_blk"].to_numpy()
    for c in bg.NANBLIND_SRC:
        db, d = rows[f"db_{c}"], rows[f"d_{c}"]
        assert (db.isna().groupby(blk).nunique() == 1).all(), c          # NaN — свойство блока, а не члена
        clean = ~d.isna().groupby(blk).transform("any").to_numpy()
        np.testing.assert_array_equal(db.to_numpy()[clean], d.to_numpy()[clean])
        assert db.isna().to_numpy()[~clean].all()
    assert rows["db_cos_max"].isna().any() and rows["db_cos_max"].notna().any()
    nb = bg.CORE_FEATURES_NANBLIND
    assert "cos_max_frank" not in nb and set(bg.NANBLIND_FEATURES) <= set(nb)
    assert not {f"d_{c}" for c in bg.NANBLIND_SRC} & set(nb)
    assert set(bg.MONO_CORE) <= set(nb) and set(bg.CLOGIT_FEATURES_NANBLIND) <= set(nb)
    assert not set(nb) & bg.EXCLUDED and len(nb) == len(bg.CORE_FEATURES) - 1
    m, _ = bg.train_bc(synth_rows(200).assign(db_cos_max=np.nan), ["dz", "db_cos_max"], seeds=(0,), n_rounds=10,
                       params={"min_data_in_leaf": 5}, verbose=False)                # набор обучается как обычный
    assert len(m.boosters) == 4


def test_gate_nan_and_none_forms():
    o, a = bg.gate(["a", "b", "c"], json.loads("[NaN, NaN, NaN]"), {"a": .1, "b": .9, "c": .9}, delta=.1, tau=.3)
    assert o == [0, 1, 2] and a["bc_blocks"] == 0                            # неизвестные формулы — одиночки
    o, _ = bg.gate(["a", "b", "c", "d"], [None, "F", None, "F"], {"a": .1, "b": .1, "c": .9, "d": .9},
                   delta=.1, tau=.3)
    assert o == [0, 3, 2, 1]                                                 # None не объединяются; блок F решается
    with pytest.raises(ValueError, match="формул"):
        bg.gate(["a", "b"], ["F"], {}, delta=.1, tau=.3)


def test_predict_rolls_back_only_broken_molecule(tmp_path):
    rows, windows, target, _ = _cli_inputs(tmp_path)
    m, (lead, cand) = next(iter(target.items()))
    other = next(x for x in windows if x != m)
    rows["p_core"] = np.where((rows["molecule_id"] == m) & (rows["cand_smiles"] == cand), 0.9, 0.1)
    bad = dict(windows)
    bad[other] = {"ids": windows[other]["ids"], "forms": windows[other]["forms"][:-1]}   # длины не совпадают
    res = bg.predict(rows, None, windows=bad, delta=0.2, tau=0.5, top1_ref=1.0)
    assert set(res["orders"]) == {m} and res["audit"]["bc_error"] == 1
    assert res["decisions"][other][0]["action"].startswith("error")
    nanw = dict(windows)
    nanw[other] = {"ids": windows[other]["ids"], "forms": json.loads(json.dumps([float("nan")] *
                                                                                len(windows[other]["ids"])))}
    res = bg.predict(rows, None, windows=nanw, delta=0.2, tau=0.5, top1_ref=1.0)
    assert set(res["orders"]) == {m} and res["audit"]["bc_error"] == 0


def test_predict_tripwire_reference_is_level_specific(tmp_path):
    rows, windows, target, _ = _cli_inputs(tmp_path)
    m, (lead, cand) = next(iter(target.items()))
    rows["p_core"] = np.where((rows["molecule_id"] == m) & (rows["cand_smiles"] == cand), 0.9, 0.1)
    assert len(windows) == 2                                                 # 1 смена топ-1 из 2 молекул = 50%
    core = FixedP({}, delta=0.2, tau=0.5, top1_rate_valid=1.0)              # доля L1 не годится для L2/L3
    core.predict = lambda r: r["p_core"].to_numpy(float)
    res = bg.predict(rows, core, windows=windows)
    assert res["top1_ref"] == {"value": bg.TOP1_REF, "source": "default"} and res["audit"]["bc_tripwire"] == 1
    core.meta["top1_rate_l23"] = 0.3
    res = bg.predict(rows, core, windows=windows)
    assert res["top1_ref"]["source"] == "core.meta" and res["orders"] and not res["audit"]["bc_tripwire"]
    res = bg.predict(rows, core, windows=windows, top1_ref=0.01)
    assert res["top1_ref"]["source"] == "cli" and res["audit"]["bc_tripwire"] == 1
    sim = FixedP({}, delta=0.2, tau=0.5, top1_rate_l23=0.01)
    sim.predict = lambda r: np.where(r["gl_gap"].fillna(0) > 0.5, 0.95, 0.2)
    res = bg.predict(rows, core, sim, {m: {lead: 0.1, cand: 0.9}}, windows)
    assert res["src"][m] == "sim" and res["top1_ref"] == {"value": 0.01, "source": "sim.meta"}
    assert res["audit"]["bc_tripwire"] == 1


def test_predict_lib_guard_from_window_rows(tmp_path):
    f, s, peaks = toy_frame()
    win = bg.select_blocks(f, s)
    w1 = win[win["molecule_id"] == "m1"]
    lead_row = int(w1["_row"].iloc[0])
    f.loc[lead_row, "cos_max"] = 0.95                                        # блок 1-го слота m1 — под гардом
    rp = tmp_path / "rows.parquet"
    aud = {}
    bg.apply_ours(f, s, FixedP({}), peaks, HAS_MH, rows_out=rp, audit=aud, apply=False, log=lambda *_: None)
    assert aud["bc_lib_guard_blocks"] >= 1
    rows = pd.read_parquet(rp)
    lib = rows[rows["bc_row"] == 0]
    assert (lib["_blk"] == -1).all() and lib["p_core"].isna().all()
    assert lead_row in set(lib["_row"]) and lead_row not in set(rows.loc[rows["bc_row"] == 1, "_row"])
    assert len(rows) == len(win) and rows["is_lead"].dtype == np.int8
    smi = f["cand_smiles"].to_numpy()
    windows = {m: {"ids": [smi[r] for r in g["_row"]], "forms": g["_form"].tolist()}
               for m, g in bg.select_blocks(f, s).groupby("molecule_id")}
    res = bg.predict(rows, None, windows=windows, delta=0.2, tau=0.5, top1_ref=1.0)
    assert res["audit"]["bc_lib_guard"] >= 1
    old = bg.predict(rows[rows["bc_row"] == 1].drop(columns="bc_row"), None, windows=windows, delta=0.2, tau=0.5,
                     top1_ref=1.0)                                           # без карты гарда лидер — «непокрыт»
    assert old["audit"]["bc_leader_uncovered"] == res["audit"]["bc_leader_uncovered"] + res["audit"]["bc_lib_guard"]
    assert res["audit"]["bc_win_matched"] == res["audit"]["bc_win_ids"] == len(win)
    assert 0 <= res["audit"]["bc_lead_cov"] <= 1
    w3 = dict(windows, m3={"ids": ["x", "y"], "forms": ["A", "A"]})       # молекула без строк BC — в счётчиках
    r3 = bg.predict(rows, None, windows=w3, delta=0.2, tau=0.5, top1_ref=1.0)
    assert r3["audit"]["bc_leader_uncovered"] == res["audit"]["bc_leader_uncovered"] + 1
    assert "m3" not in r3["orders"] and r3["audit"]["bc_error"] == 0 and r3["audit"]["bc_lead_cov"] < 1


def test_apply_ours_fails_closed_on_missing_inputs(tmp_path):
    f, s, peaks = toy_frame()
    for kw in ({"has_mh": None}, {"peaks": {}}, {"f": f.drop(columns="fp_cos")}, {"f": f.drop(columns="cos_max")}):
        a = {"f": f, "peaks": peaks, "has_mh": HAS_MH} | kw
        aud = {}
        out = bg.apply_ours(a["f"], s, FixedP({}), a["peaks"], a["has_mh"], audit=aud, top1_ref=1.0,
                            log=lambda *_: None)
        assert np.array_equal(out, s) and aud["bc_error"] == 1 and aud["bc_status"].startswith("error"), kw
    aud, logs = {}, []
    bg.apply_ours(f.drop(columns="an_mod"), s, FixedP({}), {"m1": peaks["m1"]}, {"m1": 1}, audit=aud,
                  top1_ref=1.0, log=logs.append)
    assert aud["bc_status"] == "ok" and aud["bc_missing_src"] == ["an_mod"]
    assert aud["bc_no_peaks"] == 0.5 and aud["bc_no_has_mh"] == 0.5 and "нет колонок an_mod" in logs[-1]
    rows = bg.core_features(f.drop(columns="an_mod"), s, peaks, has_mh=HAS_MH)
    assert rows.attrs["bc_missing_src"] == ["an_mod"] and rows["d_an_mod"].isna().all()
    with pytest.raises(ValueError, match="an_mod"):
        bg.core_features(f.drop(columns="an_mod"), s, peaks, has_mh=HAS_MH, strict=True)
    with pytest.raises(ValueError, match="_form"):
        bg.core_features(f.drop(columns="_form"), s, peaks)
    assert set(bg.SRC_COLUMNS) <= set(bg.INPUT_COLUMNS) and set(bg.REQUIRED_SRC) <= set(bg.SRC_COLUMNS)


def test_predict_by_ik14(tmp_path):
    rows, windows, target, _ = _cli_inputs(tmp_path)
    m, (lead, cand) = next(iter(target.items()))
    assert rows["cand_ik14"].tolist() == bg.ik14(rows["cand_smiles"].tolist())
    assert rows["cand_ik14"].str.len().eq(14).all() and bg.ik14(["not_a_smiles", None]) == [None, None]
    rows["p_core"] = np.where((rows["molecule_id"] == m) & (rows["cand_smiles"] == cand), 0.9, 0.1)
    by_smi = bg.predict(rows, None, windows=windows, delta=0.2, tau=0.5, top1_ref=1.0)
    win_ik = {k: {"ids": bg.ik14(w["ids"]), "forms": w["forms"]} for k, w in windows.items()}
    by_ik = bg.predict(rows, None, windows=win_ik, id_col="cand_ik14", delta=0.2, tau=0.5, top1_ref=1.0)
    assert by_ik["orders"] == by_smi["orders"] and set(by_ik["orders"]) == {m}
    assert by_ik["audit"]["bc_win_matched"] == by_ik["audit"]["bc_win_ids"] > 0
    miss = bg.predict(rows, None, windows={k: {"ids": [x + "X" for x in w["ids"]], "forms": w["forms"]}
                                           for k, w in windows.items()}, delta=0.2, tau=0.5, top1_ref=1.0)
    assert miss["orders"] == {} and miss["audit"]["bc_win_matched"] == 0     # чужие id — видно в аудите
    with pytest.raises(ValueError, match="колонки"):
        bg.predict(rows.drop(columns="cand_ik14"), None, windows=win_ik, id_col="cand_ik14", delta=0.2, tau=0.5)


def test_cmd_predict_out_path(tmp_path):
    rows, windows, _, _ = _cli_inputs(tmp_path)
    rp = tmp_path / "rows_p.parquet"
    rows.assign(p_core=0.0).to_parquet(rp)
    (tmp_path / "win.json").write_text(json.dumps(windows))
    args = ["predict", "--rows", str(rp), "--windows", str(tmp_path / "win.json"), "--delta", "0.2", "--tau", "0.5"]
    out = tmp_path / "new" / "dir" / "out.json"
    assert bg.main(args + ["--out", str(out)]) == 0 and json.loads(out.read_text())["status"] == "ok"
    (tmp_path / "is_dir").mkdir()
    assert bg.main(args + ["--out", str(tmp_path / "is_dir")]) == 1          # не записать — код 1, без исключения


def test_crossfit_isotonic_and_simulate_cache():
    raw = np.tile(np.linspace(0, 1, 50), 4)
    fold = np.repeat(np.arange(4), 50)
    y = (raw > 0.5).astype(float)
    y[fold == 3] = 1 - y[fold == 3]                                          # фолд 3 противоречит остальным
    p = bg.crossfit_isotonic(raw, y, fold)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert p[(fold == 3) & (raw > 0.9)].min() == 1.0                          # калибровка фолда 3 — без его меток
    ix, iy = bg.fit_isotonic(raw, y)
    assert np.interp(0.95, ix, iy) < 1.0                                      # in-sample таблица видит фолд 3
    f, s, _ = toy_frame(mols=("m1", "m2"))
    win = bg.select_blocks(f, s)
    rows = win[win["_sel"]]
    pp = pd.Series(np.where(win.set_index("_row")["label"].reindex(rows["_row"]).to_numpy() == 1, 0.8, 0.1),
                   index=rows["_row"].to_numpy())
    a = bg.simulate(win, pp, 0.05, 0.2, lead_pos_max=None).sort_values("_q").reset_index(drop=True)
    b = bg.simulate(None, pp.to_dict(), 0.05, 0.2, lead_pos_max=None, cache=bg._sim_cache(win))
    pd.testing.assert_frame_equal(a, b.sort_values("_q").reset_index(drop=True))
