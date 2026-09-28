from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from casmi import io
from casmi.adducts import PROTON, neutral_mass
from casmi.library import build_baseline_library
from casmi.spectrum import prep_spectrum
from helpers import make_cache


def legacy_build(rows: pd.DataFrame, peaks):
    """Дословная логика ячейки 4 исходного ноутбука (эталон)."""
    best, smiles_of, mass_of = {}, {}, defaultdict(list)
    for i, (smi, key, add, pmz) in enumerate(zip(rows[io.C_SMILES], rows[io.C_IK14], rows[io.C_ADDUCT], rows[io.C_PMZ])):
        m = neutral_mass(pmz, add)
        if np.isnan(m):
            continue
        k14 = str(key)[:14]
        smiles_of.setdefault(k14, smi)
        mass_of[k14].append(m)
        mz, it = peaks[i]
        npk = len(mz)
        if (k14, add) not in best or npk > best[(k14, add)][0]:
            best[(k14, add)] = (npk, prep_spectrum(mz, it, pmz))
    spectra = defaultdict(list)
    for (k14, _), (_, s) in best.items():
        if s is not None:
            spectra[k14].append(s)
    keys = np.array(list(smiles_of))
    masses = np.array([np.median(mass_of[k]) for k in keys])
    order = np.argsort(masses)
    return keys[order], masses[order], smiles_of, spectra


def random_world(seed: int, n_rows: int = 400, n_keys: int = 50):
    rng = np.random.default_rng(seed)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[2M+Na]+", "[M+CH2O2-H]-", "[2M+H]+"]
    key_mass = rng.uniform(100, 600, n_keys)
    key_mass[5] = key_mass[6]  # изобары: равные массы проверяют устойчивость порядка
    rows, peaks = [], []
    for _ in range(n_rows):
        k = rng.integers(n_keys)
        add = adducts[rng.integers(len(adducts))]
        pmz = key_mass[k] + PROTON + rng.normal(0, 1e-4)
        n = rng.integers(0, 6)  # мало пиков → много равенств по числу пиков
        mz = rng.uniform(40, pmz + 20, n).round(4)  # часть пиков выше прекурсора → бывают пустые спектры
        rows.append({io.C_IK14: f"KEY{k:011d}", io.C_SMILES: f"C{'C' * k}O", io.C_ADDUCT: add, io.C_PMZ: pmz,
                     io.C_FORMULA: "CH4O"})
        peaks.append((list(mz), list(rng.uniform(0, 1, n))))
    return pd.DataFrame(rows), peaks


@pytest.mark.parametrize("seed", range(5))
def test_matches_legacy_notebook_logic(seed):
    rows, peaks = random_world(seed)
    keys, masses, smiles_of, spectra = legacy_build(rows, peaks)
    lib = build_baseline_library(make_cache(rows, peaks))
    assert np.array_equal(lib.keys, keys)
    assert np.array_equal(lib.masses, masses)
    assert lib.smiles_of == smiles_of
    assert set(lib.spectra) == set(spectra)
    for k in spectra:
        assert len(lib.spectra[k]) == len(spectra[k])
        for a, b in zip(lib.spectra[k], spectra[k]):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_mask_and_extra_pool():
    rows, peaks = random_world(0)
    cache = make_cache(rows, peaks)
    mask = (rows[io.C_IK14] != "KEY00000000003").to_numpy()
    extra = pd.DataFrame({io.C_IK14: ["KEY00000000003", "KEY00000000004"], "smiles": ["X3", "X4"], "mass": [123.0, 1.0]})
    lib = build_baseline_library(cache, mask, extra)
    assert lib.smiles_of["KEY00000000003"] == "X3"            # новый ключ добавлен без спектров
    assert "KEY00000000003" not in lib.spectra
    assert lib.smiles_of["KEY00000000004"] != "X4"            # существующий ключ не перезаписан
    assert np.all(np.diff(lib.masses) >= 0)
    assert lib.masses[list(lib.keys).index("KEY00000000003")] == 123.0


def test_pool_by_metric_key_and_formula_mass():
    import dataclasses
    from casmi.adducts import formula_mass
    from casmi.config import BaselineParams
    rows, peaks = random_world(1)
    rows[io.C_FORMULA] = "C8H10N4O2"
    rows["metric_key"] = rows[io.C_IK14].str[:-1]  # сливает пары ключей, отличающихся последней цифрой
    cache = make_cache(rows, peaks)
    base = build_baseline_library(cache)
    lib = build_baseline_library(cache, params=dataclasses.replace(BaselineParams(), pool_key="metric_key",
                                                                    pool_mass="formula"))
    assert len(lib.keys) == rows["metric_key"][~np.isnan(
        [neutral_mass(p, a) for p, a in zip(rows[io.C_PMZ], rows[io.C_ADDUCT])])].nunique() < len(base.keys)
    assert np.all(lib.masses == formula_mass("C8H10N4O2"))
    assert sum(map(len, lib.spectra.values())) <= sum(map(len, base.spectra.values()))


def test_hash_tie_order_is_independent_of_insertion_order():
    import dataclasses
    from casmi.config import BaselineParams
    rows, peaks = random_world(2)
    cache = make_cache(rows, peaks)
    params = dataclasses.replace(BaselineParams(), tie_order="hash")
    extra = pd.DataFrame({io.C_IK14: [f"EXT{i:011d}" for i in range(30)], "smiles": [f"S{i}" for i in range(30)],
                          "mass": [250.0] * 30})  # 30 изобар: порядок решает только тай-брейк
    a = build_baseline_library(cache, None, extra, params)
    b = build_baseline_library(cache, None, extra.iloc[::-1], params)
    assert list(a.keys) == list(b.keys)
