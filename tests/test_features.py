import numpy as np
import pandas as pd
import pytest

from casmi import features, io, metric
from casmi.adducts import ELECTRON, MONOISOTOPIC, PROTON, formula_mass
from test_validation import WORLD, build_world


def _world_with_keys():
    cache, keys, split = build_world()
    cache.rows["metric_key"] = keys
    cache.rows[io.C_CE] = "40"
    cache.rows[io.C_INSTR] = "timsTOF"
    split.queries[io.C_CE] = "40"
    split.queries[io.C_INSTR] = "timsTOF"
    return cache, keys, split


def test_identical_spectrum_scores_one():
    cache, keys, split = _world_with_keys()
    pool = features.build_pool(cache, None, None)
    meta = features.RowMeta.from_cache(cache)
    df = features.featurize(split.queries, pool, cache, meta)
    true = df[df.label == 1].iloc[0]
    assert true.cos_max == pytest.approx(1.0) and true.ent_max == pytest.approx(1.0)
    assert true.fq_max == pytest.approx(1.0) and true.cos_same_adduct == pytest.approx(1.0)
    assert true.cos_same_ce == pytest.approx(1.0) and true.n_qhit == 1
    assert df.label.sum() == 1 and df.cand_key.is_unique


def test_candidates_without_spectra_have_nan_library_features():
    cache, keys, split = _world_with_keys()
    removed = pd.Series(keys).isin(split.holdout_keys).to_numpy()
    r = cache.rows[removed]
    extra = pd.DataFrame({"metric_key": keys[removed], "smiles": r[io.C_SMILES].to_numpy(),
                          "formula": r[io.C_FORMULA].to_numpy()})
    pool = features.build_pool(cache, ~removed, extra)
    df = features.featurize(split.queries, pool, cache, features.RowMeta.from_cache(cache))
    true = df[df.label == 1].iloc[0]
    assert np.isnan(true.cos_max) and true.n_spec == 0 and true.has_train == 0
    assert (df[df.label == 0].n_spec > 0).all()


def test_subformula_explained():
    formula = "C7H8N4O2"  # теобромин
    frag = MONOISOTOPIC["C"] * 5 + MONOISOTOPIC["H"] * 5 + MONOISOTOPIC["N"] * 2 + MONOISOTOPIC["O"] + PROTON  # [C5H5N2O+H]+
    impossible = formula_mass("C9H3") + PROTON          # 9 углеродов нет в формуле
    frac_int, frac_pk = features.subformula_explained(formula, np.array([frag, impossible]), np.array([0.75, 0.25]), 1)
    assert frac_int == pytest.approx(0.75) and frac_pk == pytest.approx(0.5)
    neg = formula_mass("C5H5N2O") - PROTON
    assert features.subformula_explained(formula, np.array([neg]), np.array([1.0]), -1)[0] == 1.0
    radical = formula_mass("C5H5N2O") - ELECTRON
    assert features.subformula_explained(formula, np.array([radical]), np.array([1.0]), 1)[0] == 1.0


def test_entropy_similarity_formula_matches_definition():
    """S = 1 − (2H(PQ) − H(P) − H(Q)) / ln 4 (Li et al., 2021) против формулы только по общим бинам."""
    rng = np.random.default_rng(0)
    p = rng.random(8); p /= p.sum()
    q = rng.random(8); q[[1, 5]] = 0; q /= q.sum()
    H = lambda x: -np.sum(x[x > 0] * np.log(x[x > 0]))
    ref = 1 - (2 * H((p + q) / 2) - H(p) - H(q)) / np.log(4)
    m = (p > 0) & (q > 0)
    pm, qm = p[m], q[m]
    fast = np.sum((pm + qm) * np.log(pm + qm) - pm * np.log(pm) - qm * np.log(qm)) / (2 * np.log(2))
    assert fast == pytest.approx(ref)


def test_timstof_offset_is_removed_from_target():
    from casmi.config import BaselineParams
    cache, keys, split = _world_with_keys()
    meta = features.RowMeta.from_cache(cache)
    g = split.queries.copy()
    true_mass = formula_mass(WORLD["theobromine"][1])
    shifted = (true_mass * (1 + features.TIMSTOF_PPM_ADDUCT["[M+H]+"] * 1e-6)) + PROTON   # как меряет timsTOF
    g[io.C_PMZ] = shifted
    q = features.make_query("t_0", g.assign(**{io.C_INSTR: "timsTOF"}), meta, BaselineParams())
    assert abs(q.target - true_mass) / true_mass * 1e6 < 0.05
    q2 = features.make_query("t_0", g.assign(**{io.C_INSTR: "Orbitrap"}), meta, BaselineParams())
    assert abs(q2.target - true_mass) / true_mass * 1e6 == pytest.approx(features.TIMSTOF_PPM_ADDUCT["[M+H]+"], abs=0.05)


def test_subformula_uses_each_peak_polarity():
    formula = "C7H8N4O2"
    pos = formula_mass("C5H5N2O") + PROTON
    neg = formula_mass("C5H5N2O") - PROTON
    mz, it = np.array([pos, neg]), np.array([0.5, 0.5])
    assert features.subformula_explained(formula, mz, it, np.array([1, -1]))[0] == 1.0
    # скаляр и массив одной полярности эквивалентны (обратная совместимость)
    assert features.subformula_explained(formula, mz, it, 1) == features.subformula_explained(formula, mz, it, np.array([1, 1]))
