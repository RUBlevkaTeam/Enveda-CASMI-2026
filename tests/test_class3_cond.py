"""Трек A (класс 3): условие FRIGID из логитов нашей FPNet (casmi.gen3.cond) и чистая выборка (casmi.gen3.clean)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi.gen3 import clean, cond  # noqa: E402

MOLS = ["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "CCCCCCCCCCCCCCCC(=O)O", "C[C@H](N)C(=O)O", "c1ccc2[nH]ccc2c1"]


def test_frigid_condition_bits_equal_e1_ecfp4_block():
    """Условие FRIGID (AllChem.GetMorganFingerprintAsBitVect r2 4096) = блок ecfp4 Engine 1 (MorganGenerator)."""
    for s in MOLS:
        a, b = cond.ecfp4_true(s), cond.ecfp4_e1(s)
        assert a == b and 0 < len(a) <= cond.FRIGID_MAX_BITS, s
    assert cond.ecfp4_true("not a smiles") is None


def test_ecfp4_map_logits_and_coverage():
    fp_bits = np.array([5000, 3, 4095, 4096, 10, 9000], np.int32)
    j, e = cond.ecfp4_map(fp_bits)
    assert j.tolist() == [1, 4, 2] and e.tolist() == [3, 10, 4095]
    z = np.array([[9.0, 1.0, -2.0, 7.0, 0.5, 3.0]], np.float32)
    z4 = cond.ecfp4_logits(z, fp_bits)
    assert z4.shape == (1, 4096) and z4[0, 3] == 1.0 and z4[0, 10] == 0.5 and z4[0, 4095] == -2.0
    assert np.isneginf(z4[0, 0]) and np.isfinite(z4).sum() == 3
    cov = cond.coverage(fp_bits, [[3, 10, 11], [4095], []])
    assert cov["n_sel_ecfp4"] == 3 and cov["n_mol"] == 2 and cov["total"] == pytest.approx(3 / 4)
    assert cov["mean"] == pytest.approx((2 / 3 + 1) / 2)


def test_cond_bits_rules():
    z4 = np.full(4096, -np.inf, np.float32)
    z4[:300] = np.linspace(5, -5, 300)
    thr = cond.cond_bits(z4, thr=0.0)
    assert (z4[thr] >= 0).all() and len(thr) == int((z4[:300] >= 0).sum())
    top = cond.cond_bits(z4, thr=None, topn=40)
    assert len(top) == 40 and top.tolist() == list(range(40))
    assert len(cond.cond_bits(z4, thr=-10)) == cond.FRIGID_MAX_BITS          # предел 256 — по убыванию логита
    assert cond.cond_bits(z4, thr=-10).tolist() == list(range(256))
    assert len(cond.cond_bits(z4, thr=100, min_bits=8)) == 8                 # добор лучших
    d = cond.dense([1, 5])
    assert d.shape == (4096,) and d.sum() == 2 and d[5] == 1
    assert cond.tanimoto_sets([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5) and cond.tanimoto_sets([], []) == 0.0
    Z4 = np.stack([z4, z4])
    q = cond.threshold_grid_quality(Z4, [list(range(40)), list(range(10))], thrs=(0.0, 3.0), topns=(40,))
    assert set(q) == {"thr=0", "thr=3", "top=40"} and q["top=40"]["nbits_med"] == 40
    best = cond.best_rule(q)
    assert cond.parse_rule(best)["thr"] is not None or cond.parse_rule(best)["topn"] == 40
    assert cond.parse_rule("thr=-1.5") == {"thr": -1.5, "topn": None} and cond.parse_rule("top=64")["topn"] == 64


def test_formula_vector_and_support():
    v = cond.formula_vector("C15H10O7")
    assert v.shape == (30,) and v[0] == 15 and v[1] == 10 and v[3] == 7 and v.sum() == 32
    assert cond.formula_vector("C12H19N2O2+")[2] == 2                       # заряд отбрасывается
    assert cond.formula_supported("C6H5ClNaO") and not cond.formula_supported("C6H5Ge")
    assert cond.hill("H2OC") == "CH2O" and cond.hill("ClC6H5") == "C6H5Cl" and cond.hill("C12H19N2O2+") == "C12H19N2O2"


def test_clean_ik14_membership_and_tanimoto(tmp_path):
    ik = clean.std_ik14("CC(=O)Oc1ccccc1C(=O)O")
    assert ik == "BSYNRYMUTXBXSQ"                                            # аспирин, стандартный InChIKey
    assert clean.std_ik14("C[C@H](N)C(=O)O") == clean.std_ik14("CC(N)C(=O)O")   # первый блок не зависит от стерео
    p = tmp_path / "ex.csv"
    pd.DataFrame({"inchi": [ik, "XXXXXXXXXXXXXX"]}).to_csv(p, index=False)
    ex = clean.load_exclude(p)
    m = clean.frigid_member(["CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CCO"], [None, None, "XXXXXXXXXXXXXX"], ex)
    assert m.tolist() == [True, False, True]
    rng = np.random.default_rng(0)
    M = rng.integers(0, 256, (1000, 17), dtype=np.uint8)
    q = M[7].copy()
    t = clean.tanimoto_packed(q, M, chunk=128)
    ub = np.unpackbits(M, axis=1).astype(float)
    uq = np.unpackbits(q).astype(float)
    inter = ub @ uq
    want = inter / (ub.sum(1) + uq.sum() - inter)
    assert np.allclose(t, want, atol=1e-6) and t[7] == pytest.approx(1.0)
    best, i = clean.nearest_neighbor(q, M, skip=[7])
    assert i != 7 and best == pytest.approx(np.sort(want)[-2], abs=1e-6)
