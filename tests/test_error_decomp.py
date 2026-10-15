"""Разложение ошибки (scripts/error_decomp.py) на синтетических кандидатах: классы, места, оракулы, сводки."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import error_decomp as ed  # noqa: E402
import prepare_kaggle_train  # noqa: E402

from casmi import io, ltr, validation  # noqa: E402

FX, FY = "C6H12O6", "C7H16O5"      # формула ответа и «чужая» формула
Q = 180.07                          # нейтральная масса запроса (окно в тесте не важно)
FORM_ID = {FX: 0, FY: 1}


def cand(mol, formula, score, label=0):
    m, comp = ed.formula_signature(formula)
    return {"molecule_id": mol, "label": label, "_form": FORM_ID[formula], "ppm": (m - Q) / Q * 1e6, "q_mass": Q,
            **comp, "s": score}


def world():
    rows = [cand("m1", FX, 0.9, 1), cand("m1", FX, 0.5), cand("m1", FY, 0.3),          # R1
            cand("m2", FX, 0.9), cand("m2", FX, 0.8, 1), cand("m2", FY, 0.7),           # ISO, место 2
            cand("m3", FY, 0.9), cand("m3", FX, 0.8), cand("m3", FX, 0.7, 1),           # FORM, место 3
            cand("m4", FX, 0.99)] + [cand("m4", FY, 0.9 - 0.01 * i) for i in range(25)] + [
            cand("m4", FX, 0.5, 1),                                                     # DEEP, место 27
            cand("m5", FY, 0.9), cand("m5", FX, 0.5),                                   # ABSENT, формула есть
            cand("m7", FY, 0.9)]                                                        # ABSENT, формула неизвестна
    df = pd.DataFrame(rows)
    answers = {m: "C" for m in ("m1", "m2", "m3", "m4", "m5", "m6", "m7")}           # m6: окно пустое
    ans_formula = {m: FX for m in ("m1", "m2", "m3", "m4", "m5", "m6")}
    return df.drop(columns="s"), df["s"].to_numpy(), answers, ans_formula


def test_classes_ranks_oracles():
    f, s, answers, ans_f = world()
    m = ed.decompose(f, s, answers, ans_f)
    assert m["cls"].to_dict() == {"m1": "R1", "m2": "ISO", "m3": "FORM", "m4": "DEEP", "m5": "ABSENT",
                                  "m6": "ABSENT", "m7": "ABSENT"}
    ref = ltr.evaluate_scores(f, s, answers)
    assert np.allclose(m["rr"].to_numpy(), [ref[x] for x in m.index])
    assert m.loc["m3", "rank"] == 3 and m.loc["m4", "rank"] == 27 and np.isnan(m.loc["m5", "rank"])
    # оракул изомеров: место лучшего члена блока; оракул формулы: место внутри блока
    assert m["rr_iso"].to_dict() == pytest.approx({"m1": 1, "m2": 1, "m3": 0.5, "m4": 1, "m5": 0, "m6": 0, "m7": 0})
    assert m["rr_form"].to_dict() == pytest.approx({"m1": 1, "m2": 0.5, "m3": 0.5, "m4": 0.5, "m5": 0, "m6": 0,
                                                    "m7": 0})
    assert m.loc["m3", "form_rank"] == 2 and m.loc["m5", "form_rank"] == 2 and m.loc["m2", "form_rank"] == 1
    assert m.loc["m4", "block"] == 2 and m.loc["m4", "n_cand"] == 27 and m.loc["m4", "n_form"] == 2
    assert m.loc["m4", "top1_iso"] == 1 and m.loc["m3", "top1_iso"] == 0
    # ABSENT: формула ответа среди кандидатов (m5), окно пустое (m6), формула неизвестна (m7)
    assert m.loc["m5", "form_present"] == 1 and m.loc["m5", "block"] == 1
    assert m.loc["m6", "form_present"] == 0 and m.loc["m6", "block"] == 0 and m.loc["m6", "n_cand"] == 0
    assert np.isnan(m.loc["m7", "form_present"]) and np.isnan(m.loc["m7", "top1_iso"])
    # сверка формулы по массе/составу с блоком позитива
    assert m.loc[["m1", "m2", "m3", "m4"], "form_check"].eq(1).all() and np.isnan(m.loc["m5", "form_check"])


def test_fallback_without_form_column_and_row_order():
    f, s, answers, ans_f = world()
    base = ed.decompose(f, s, answers, ans_f)
    perm = np.random.default_rng(0).permutation(len(f))     # порядок строк не влияет (кроме ничьих)
    alt = ed.decompose(f.drop(columns="_form").iloc[perm].reset_index(drop=True), s[perm], answers, ans_f)
    pd.testing.assert_frame_equal(base, alt.loc[base.index])


def test_without_answer_formulas():
    f, s, answers, _ = world()
    m = ed.decompose(f, s, answers)
    assert m.loc["m5", "cls"] == "ABSENT" and np.isnan(m.loc["m5", "form_present"])
    assert m.loc["m3", "form_present"] == 1 and m.loc["m3", "top1_iso"] == 0      # у найденных формула — по позитиву
    assert m["form_check"].isna().all()


def test_empty_frame_all_absent():
    m = ed.decompose(pd.DataFrame(), np.zeros(0), {"a": "C", "b": "C"}, {"a": FX})
    assert (m["cls"] == "ABSENT").all() and (m["n_cand"] == 0).all()
    assert m.loc["a", "form_present"] == 0 and np.isnan(m.loc["b", "form_present"])
    s = ed.summarize(m)
    assert s["mrr"] == 0 and s["share"]["ABSENT"] == 1 and s["detail"]["absent_no_cand"] == 1


def random_world(seed, n_mol=60):
    rng = np.random.default_rng(seed)
    forms = [FX, FY, "C8H10N4O2", "C7H8N4O2"]
    rows, answers, ans_f = [], {}, {}
    for i in range(n_mol):
        mol = f"r{i:03d}"
        answers[mol] = "C"
        n = int(rng.integers(0, 45))
        fid = rng.integers(0, len(forms), n)
        pos = int(rng.integers(0, n)) if n and rng.random() < 0.8 else -1
        for j in range(n):
            m, comp = ed.formula_signature(forms[fid[j]])
            rows.append({"molecule_id": mol, "label": int(j == pos), "_form": int(fid[j]), "ppm": (m - Q) / Q * 1e6,
                         "q_mass": Q, **comp, "s": float(np.round(rng.random(), 1))})   # округление → ничьи
        if pos >= 0:
            ans_f[mol] = forms[fid[pos]]
        elif rng.random() < 0.5:
            ans_f[mol] = forms[int(rng.integers(0, len(forms)))]
    df = pd.DataFrame(rows)
    return df.drop(columns="s"), df["s"].to_numpy(), answers, ans_f


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_invariants(seed):
    f, s, answers, ans_f = random_world(seed)
    m = ed.decompose(f, s, answers, ans_f)
    ref = ltr.evaluate_scores(f, s, answers)                 # ничьи разрешаются так же
    assert np.allclose(m["rr"].to_numpy(), [ref[x] for x in m.index])
    rr, found = m["rr"].to_numpy(), m["found"].to_numpy(float)
    assert (rr <= m["rr_iso"] + 1e-12).all() and (m["rr_iso"] <= found).all()
    assert (rr <= m["rr_form"] + 1e-12).all() and (m["rr_form"] <= found).all()
    fnd = m[m["found"]]
    assert (fnd["block_best"] <= fnd["rank"]).all() and (fnd["iso_rank"] <= fnd["block"]).all()
    assert (fnd["form_rank"] <= fnd["n_form"]).all() and (fnd["form_check"] == 1).all()
    assert (m.loc[m["cls"] == "ISO", "top1_iso"] == 1).all() and (m.loc[m["cls"] == "FORM", "top1_iso"] == 0).all()
    assert ((m["cls"] == "R1") == (rr == 1)).all() and ((m["cls"] == "ABSENT") == ~m["found"]).all()
    sm = ed.summarize(m)
    assert sum(sm["share"].values()) == pytest.approx(1)
    assert sum(sm["loss"].values()) == pytest.approx(1 - sm["mrr"])
    assert sm["mrr"] == pytest.approx(rr.mean()) and sm["oracle"]["ceiling"] == pytest.approx(found.mean())


def test_calib_summary_and_markdown():
    f, s, answers, ans_f = world()
    r1 = ed.summarize(ed.decompose(f, s, answers, ans_f))
    r2 = ed.summarize(ed.decompose(*random_world(5)))
    res = {"x": {"a": r1}, "y": {"c": r2}}
    cs = ed.calib_summary(res, {"x_a": 0.2, "y_c": 0.3, "z_c": 0.1})
    assert cs["missing"] == ["z_c"] and cs["sum_w"] == pytest.approx(0.5)
    assert cs["unfindable"] == pytest.approx(0.4)
    assert cs["lb"]["mrr"] == pytest.approx(0.2 * r1["mrr"] + 0.3 * r2["mrr"])
    assert cs["findable"]["mrr"] == pytest.approx(cs["lb"]["mrr"] / 0.5)
    full = ed.calib_summary(res, {"x_a": 0.2, "y_c": 0.3})
    assert sum(full["lb"]["loss"].values()) == pytest.approx(1 - full["lb"]["mrr"])   # потери + ненаходимые
    txt = ed.md_tables(res) + ed.md_calib(full, res)
    assert "| x | a |" in txt and "ненаходимые" in txt and "UNFINDABLE" not in txt
    js = json.loads(json.dumps(ed._clean({"r": r1, "nan": float("nan"), "i": np.int64(3)})))
    assert js["nan"] is None and js["i"] == 3


def test_answer_formulas_structures_and_rdkit():
    q = pd.DataFrame({io.C_MOL: ["a", "a", "b"], "metric_key": ["K1", "K1", "K2"]})
    sp = validation.Split("t", q, {"a": "OCC1OC(O)C(O)C(O)C1O", "b": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"})
    st = pd.DataFrame({"metric_key": ["K1"], io.C_FORMULA: ["C6H12O6"]})
    assert ed.answer_formulas(sp, st) == {"a": "C6H12O6", "b": "C8H10N4O2"}   # b — RDKit по SMILES
    assert ed.answer_formulas(sp, None)["a"] == "C6H12O6"
    assert ed.formula_signature("[C26H31N2O4]+")[1]["n_N"] == 2 and ed.formula_signature("Xx2") is None


def test_diag_stage():
    st = prepare_kaggle_train.STAGES["diag"]
    assert st["after"] == ["base", "feat", "a4pfeat", "a4ptrain"] and st["products"] == ["results"] and not st["gpu"]
    assert st["cmds"][0] == ["-c", prepare_kaggle_train.CALIB_WEIGHTS] and st["cmds"][1][0] == "error_decomp.py"
    cmd = st["cmds"][1]
    assert cmd[cmd.index("--name") + 1] == "A4R" and cmd[cmd.index("--tag") + 1] == "rec2fpFP"
