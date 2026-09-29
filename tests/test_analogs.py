import numpy as np
import pytest

from casmi.analogs import SpectralIndex, tanimoto
from casmi.similarity import cosine
from helpers import make_cache
from test_library import random_world


def test_tanimoto_matches_rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = ["CCO", "CCCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bitvecs = [gen.GetFingerprint(m) for m in mols]
    packed = np.stack([np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="little").view(np.uint64)
                       for m in mols])
    T = tanimoto(packed, packed)
    for i in range(len(smiles)):
        for j in range(len(smiles)):
            assert T[i, j] == pytest.approx(DataStructs.TanimotoSimilarity(bitvecs[i], bitvecs[j]))


def test_index_search_equals_direct_cosine_and_respects_mask():
    rows, peaks = random_world(3, n_rows=300)
    cache = make_cache(rows, peaks)
    idx = SpectralIndex.build(cache.store)
    nonempty = [i for i in range(len(rows)) if cache.store.get(i) is not None]
    q = cache.store.get(nonempty[0])
    r, s = idx.search(q[0], q[1], None, top=50)
    for ri, si in zip(r, s):
        assert si == pytest.approx(cosine(q, cache.store.get(ri)), abs=1e-6)
    assert r[0] == nonempty[0] and s[0] == pytest.approx(1.0, abs=1e-6)
    allowed = np.ones(len(rows), bool)
    allowed[nonempty[0]] = False
    r2, _ = idx.search(q[0], q[1], allowed, top=50)
    assert nonempty[0] not in set(r2)


def test_analog_features_prefer_structural_neighbours():
    """Кандидат, похожий на спектрального соседа, получает больший an_ws; без фингерпринта — NaN."""
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from casmi.analogs import AnalogContext, analog_features
    rows, peaks = random_world(4, n_rows=200)
    cache = make_cache(rows, peaks)
    idx = SpectralIndex.build(cache.store)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    smiles = ["CCCCCCO", "CCCCCCCO", "c1ccc2ccccc2c1"]  # сосед, его гомолог, непохожая структура
    fps = np.stack([np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.uint8),
                                bitorder="little").view(np.uint64) for s in smiles])
    row_fp = np.full(len(rows), 0)             # все строки библиотеки — структура 0
    from casmi.adducts import formula_mass
    masses = np.array([formula_mass("C6H14O"), formula_mass("C7H16O"), formula_mass("C10H8")])
    ctx = AnalogContext(idx, fps, masses, row_fp, pd.Index(["A", "B", "C"]))
    ctx = ctx.for_pool(np.array(["B", "C", "Z"]), None)   # Z — нет фингерпринта
    q = [s for s in (cache.store.get(i) for i in range(len(rows))) if s is not None][:2]
    f = analog_features(q, np.arange(3), ctx)
    assert f["an_ws"][0] > f["an_ws"][1] and np.isnan(f["an_ws"][2])
    assert f["an_mod"][0] > 0 and f["an_mod"][1] == 0   # гептанол − гексанол = CH2; нафталин — не модификация


def test_popcount_fallback_matches_numpy():
    from casmi import analogs
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2**63, size=(7, 32), dtype=np.uint64)
    fast = analogs._popcount(x)
    b = x.view(np.uint8)
    assert np.array_equal(fast, analogs._POP8[b].sum(-1, dtype=np.int64))


def test_analog_search_respects_polarity():
    import pandas as pd
    from casmi.analogs import AnalogContext, analog_features
    rows, peaks = random_world(5, n_rows=120)
    cache = make_cache(rows, peaks)
    idx = SpectralIndex.build(cache.store)
    fps = np.ones((1, 32), np.uint64)
    row_pos = np.zeros(len(rows), bool)            # все строки библиотеки — отрицательные
    ctx = AnalogContext(idx, fps, np.array([100.0]), np.zeros(len(rows), int), pd.Index(["A"])).with_polarity(row_pos)
    ctx = ctx.for_pool(np.array(["A"]), None)
    q = [s for s in (cache.store.get(i) for i in range(len(rows))) if s is not None][:1]
    f_pos = analog_features(q, np.arange(1), ctx, np.array([1]))
    f_neg = analog_features(q, np.arange(1), ctx, np.array([-1]))
    assert np.isnan(f_pos["an_s1"][0])             # положительному спектру соседей нет
    assert f_neg["an_s1"][0] > 0
