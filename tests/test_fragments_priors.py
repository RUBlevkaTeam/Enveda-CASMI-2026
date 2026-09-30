import numpy as np
import pandas as pd
import pytest

from casmi import fragments, priors
from casmi.adducts import MONOISOTOPIC, PROTON

H, C, O = MONOISOTOPIC["H"], MONOISOTOPIC["C"], MONOISOTOPIC["O"]


def test_fragment_masses_ethanol():
    m, ncut = fragments.fragment_masses("CCO")
    ch3, ch2oh, oh, ch3ch2 = C + 3 * H, C + 2 * H + O + H, O + H, 2 * C + 5 * H
    for x in (ch3, ch2oh, oh, ch3ch2):
        assert np.isclose(m, round(x, 4), atol=2e-4).any()
    assert ncut[np.argmin(abs(m - ch3))] == 1


def test_ring_needs_two_cuts():
    m, ncut = fragments.fragment_masses("C1CCCCC1")    # циклогексан: фрагменты только из двойных разрезов
    assert len(m) and (ncut == 2).all()


def test_explain_positive_mode():
    smi = "CCO"
    ion = C + 2 * H + O + H + PROTON                    # [CH2OH + H]+
    fi, fn, fw = fragments.explain(smi, np.array([ion, 500.0]), np.array([3.0, 1.0]), 1)
    assert fi == pytest.approx(0.75) and fn == pytest.approx(0.5) and fw == pytest.approx(0.75)


def test_trivial_names():
    t = priors.is_trivial_name
    assert t("quercetin") and t("N-acetyltyramine")
    assert not t("AKOS032428190") and not t("TG(12:0/a-21:0)") and not t(None) and not t("CHEMBL123")


def test_prior_features_relative():
    table = pd.DataFrame({c: [0] * 2 for c in priors.PRIOR_COLUMNS}, index=["k1", "k2"])
    table["co_annot"] = [5, 2]
    df = pd.DataFrame({"molecule_id": ["q"] * 3, "cand_key": ["k1", "k2", "x"], "_form": [0, 0, 0]})
    f = priors.prior_features(df, table)
    assert f["co_annot"].tolist()[:2] == [5, 2] and np.isnan(f["co_annot"].iloc[2])
    assert f["co_annot_fgap"].tolist()[:2] == [0, -3] and f["co_annot_frank"].iloc[0] == 1
