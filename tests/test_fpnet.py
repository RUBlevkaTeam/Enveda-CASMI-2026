import numpy as np
import pandas as pd
import pytest

from casmi import fpnet


def test_top_peaks_filters_sorts_normalizes():
    mz = np.array([50.0, 100.0, 150.0, 300.6, 120.0, 80.0])
    it = np.array([10.0, 40.0, 0.0, 99.0, 20.0, 5.0])
    a, b = fpnet.top_peaks(mz, it, pmz=300.0, k=3)
    assert a.tolist() == [100.0, 120.0, 50.0]          # выше прекурсора + 0.5 и нулевые — выброшены
    assert b.dtype == np.float16 and b[0] == 1.0 and b[1] == pytest.approx(0.5, abs=1e-3)


def test_adduct_and_instrument_codes():
    assert fpnet.is_single_adduct("[M+H]+") and fpnet.is_single_adduct("[M+CH2O2-H]-")
    assert not fpnet.is_single_adduct("[2M+Na]+") and not fpnet.is_single_adduct("[M+2H]2+")
    assert fpnet.adduct_code(" [M-H]- ") == 1
    assert fpnet.adduct_code("[M+Br]-") == fpnet.ADDUCT_OTHER[-1]
    assert fpnet.adduct_code("[M+Li]+") == fpnet.ADDUCT_OTHER[1]
    names = {s: fpnet.INSTRUMENTS[fpnet.instrument_code(s)] for s in
             ["timsTOF", "Orbitrap", "LC-ESI-ITFT", "Hybrid FT", "qTof", "LC-ESI-QQ", "Linear Ion Trap", None]}
    assert names == {"timsTOF": "timsTOF", "Orbitrap": "orbitrap", "LC-ESI-ITFT": "orbitrap", "Hybrid FT": "orbitrap",
                     "qTof": "qtof", "LC-ESI-QQ": "qqq", "Linear Ion Trap": "iontrap", None: "other"}


def test_ce_features():
    assert fpnet.ce_features([20.0, 40.0, 60.0]).tolist() == pytest.approx([0.4, 0.2, 0.6, 1.0])
    assert fpnet.ce_features([-40.0]).tolist() == pytest.approx([0.4, 0.4, 0.4, 1.0])
    assert fpnet.ce_features(None).tolist() == [0, 0, 0, 0]


def _pack(bits: np.ndarray) -> np.ndarray:  # как scripts/build_fingerprints.py
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="little").view(np.uint64)


def test_unpack_roundtrip():
    rng = np.random.default_rng(0)
    bits = rng.random((5, fpnet.N_BITS)) < 0.03
    assert np.array_equal(fpnet.unpack_bits(_pack(bits)), bits.astype(np.float32))


def test_candidate_features_match_bruteforce():
    rng = np.random.default_rng(1)
    bits = rng.random((6, fpnet.N_BITS)) < 0.05
    bits[5] = False                                     # кандидат без фингерпринта → NaN
    lg = rng.normal(-3, 2, fpnet.N_BITS)
    df = pd.DataFrame({"molecule_id": ["q1"] * 4 + ["q2"] * 2, "_form": [0, 0, 1, 1, 0, 0]})
    fps = _pack(bits)
    rows = fpnet.fp_rows(["k0", "k1", "k2", "k3", "k4", "zz"], pd.Series(range(6), index=[f"k{i}" for i in range(6)]))
    assert rows[-1] == -1
    rows[4] = 5                                         # q2: без логитов в любом случае
    f = fpnet.candidate_features(df, {"q1": lg}, rows, fps)
    p = 1 / (1 + np.exp(-lg))
    ll = [(np.log(p) * b + np.log(1 - p) * (1 - b)).sum() for b in bits[:4].astype(float)]
    assert f["fp_ll"].iloc[:4].to_numpy() == pytest.approx(ll, rel=1e-9)
    t = [(p * b).sum() / (b.sum() + p.sum() - (p * b).sum()) for b in bits[:4].astype(float)]
    assert f["fp_tani"].iloc[:4].to_numpy() == pytest.approx(t, rel=1e-9)
    assert f["fp_ll"].iloc[4:].isna().all()             # нет логитов для q2
    best = int(np.argmax(ll))
    assert f["fp_ll_rank"].iloc[best] == 1 and f["fp_ll_gap"].iloc[best] == 0
    assert set(f["fp_ll_frank"].iloc[:4]) == {1.0, 2.0}  # ранги внутри двух формул


def test_model_forward_and_padding_invariance():
    torch = pytest.importorskip("torch")
    from casmi.fpnet_model import FPNet
    torch.manual_seed(0)
    m = FPNet({"d": 32, "layers": 1, "heads": 4, "ff": 64, "head_hidden": 64}).eval()
    mz = torch.tensor([[100.05, 150.1, 0.0, 0.0]])
    it = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    args = (torch.tensor([300.2]), torch.tensor([0]), torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 4))
    a = m(mz, it, *args)
    b = m(mz[:, :2], it[:, :2], *args)                  # паддинг не влияет на выход
    assert a.shape == (1, fpnet.N_BITS) and torch.allclose(a, b, atol=1e-5)
