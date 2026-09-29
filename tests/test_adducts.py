import numpy as np
import pytest

from casmi.adducts import BASELINE_ADDUCTS, PROTON, formula_mass, neutral_mass, neutral_masses

CAFFEINE = 194.0803756  # C8H10N4O2


def test_formula_mass():
    assert formula_mass("C8H10N4O2") == pytest.approx(CAFFEINE, abs=1e-6)
    assert formula_mass("CH4") == pytest.approx(16.0313001, abs=1e-6)
    assert formula_mass("C2H3Cl3") == pytest.approx(2 * 12 + 3 * 1.00782503207 + 3 * 34.96885268)


def test_formula_mass_ignores_charge_suffix():
    assert formula_mass("C5H14NO+") == formula_mass("C5H14NO")
    assert formula_mass("C12H30N2+2") == formula_mass("C12H30N2")
    assert formula_mass("C30H60N3O3+3") == formula_mass("C30H60N3O3")
    assert formula_mass("C7H5O2-") == formula_mass("C7H5O2")
    assert formula_mass("[C53H61N4O7S2]+") == formula_mass("C53H61N4O7S2")
    assert formula_mass("[C22H26N6O2S2]2+") == formula_mass("C22H26N6O2S2")
    assert formula_mass("[C5H14NO]+2") == formula_mass("C5H14NO")


@pytest.mark.parametrize("bad", ["", "c8h10", "C8H10N4O2x", "Xx2"])
def test_formula_mass_rejects_garbage(bad):
    with pytest.raises((ValueError, KeyError)):
        formula_mass(bad)


def test_neutral_mass_protonated():
    assert neutral_mass(CAFFEINE + PROTON, "[M+H]+") == pytest.approx(CAFFEINE, abs=1e-9)
    assert neutral_mass(CAFFEINE - PROTON, "[M-H]-") == pytest.approx(CAFFEINE, abs=1e-9)
    assert neutral_mass(2 * CAFFEINE + PROTON, "[2M+H]+") == pytest.approx(CAFFEINE, abs=1e-9)


def test_neutral_mass_unknown_and_whitespace():
    assert np.isnan(neutral_mass(100.0, "[M+CH2O2-H]-"))  # нет в таблице бейзлайна
    assert np.isnan(neutral_mass(100.0, None))
    assert neutral_mass(101.0, " [M+H]+ ") == neutral_mass(101.0, "[M+H]+")


def test_vectorized_is_bitwise_identical():
    rng = np.random.default_rng(0)
    adducts = list(BASELINE_ADDUCTS) + ["[2M+Na]+", "nan", "[M-H2O+H]+"]
    a = np.array([adducts[i] for i in rng.integers(len(adducts), size=500)] + [None, np.nan], dtype=object)
    pmz = rng.uniform(50, 1500, size=len(a))
    pmz[3] = np.nan
    ref = np.array([neutral_mass(p, x) for p, x in zip(pmz, a)])
    assert np.array_equal(neutral_masses(pmz, a), ref, equal_nan=True)


def test_parser_reproduces_baseline_table():
    from casmi.adducts import parse_adduct
    for a, (mult, shift) in BASELINE_ADDUCTS.items():
        pm, ps = parse_adduct(a)
        assert pm == mult and ps == pytest.approx(shift, abs=5e-6), a


@pytest.mark.parametrize("adduct, ion_mass", [
    ("[2M+Na]+", 2 * CAFFEINE + 22.98976928 - 0.00054858),
    ("[M+CH2O2-H]-", CAFFEINE + 46.0054792 - 1.00782503 + 0.00054858),
    ("[M-2H2O+H]+", CAFFEINE - 2 * 18.0105647 + 1.00782503 - 0.00054858),
    ("[M+2H]2+", (CAFFEINE + 2 * 1.00782503 - 2 * 0.00054858) / 2),
    ("[M]-", CAFFEINE + 0.00054858),
])
def test_parsed_adducts_invert_to_neutral_mass(adduct, ion_mass):
    assert neutral_mass(ion_mass, adduct, table=None) == pytest.approx(CAFFEINE, abs=2e-6)


@pytest.mark.parametrize("bad", ["[Cat]2+", "[M+Xx]+", "M+H", "[M+H]", None])
def test_unparseable_adduct_is_nan(bad):
    assert np.isnan(neutral_mass(200.0, bad, table=None))


@pytest.mark.parametrize("raw, canon", [
    ("[C26H31N2O4]+", "C26H31N2O4"), ("C26H31N2O4+", "C26H31N2O4"), ("C22H32N4+2", "C22H32N4"),
    ("C6Cl6", "C6Cl6"), ("CO2", "CO2"), ("H2O", "H2O"), ("C2H3Cl3", "C2H3Cl3"), ("BrC6H5", "C6H5Br"),
])
def test_canonical_formula(raw, canon):
    from casmi.adducts import canonical_formula
    assert canonical_formula(raw) == canon
