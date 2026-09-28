import numpy as np
import pytest

from casmi.config import BaselineParams
from casmi.similarity import cosine
from casmi.spectrum import prep_spectrum


def test_precursor_and_above_removed():
    s = prep_spectrum([50.0, 99.6, 100.0, 150.0], [1, 1, 1, 1], pmz=100.0)
    assert list(s[0]) == [5000]  # только 50.0; 99.6 >= pmz - 0.5


def test_empty_after_filter_is_none():
    assert prep_spectrum([100.0, 120.0], [1, 1], pmz=100.0) is None
    assert prep_spectrum([], [], pmz=100.0) is None
    assert prep_spectrum([50.0], [0.0], pmz=100.0) is None  # нулевая норма


def test_top_peaks_and_normalization():
    mz = np.arange(1, 101) * 1.0
    it = np.arange(1, 101) * 1.0
    s = prep_spectrum(mz, it, pmz=500.0, params=BaselineParams(top_peaks=10))
    assert len(s[0]) == 10 and s[0].min() == 9100  # оставлены 10 самых интенсивных (91..100)
    assert np.linalg.norm(s[1]) == pytest.approx(1.0)
    assert np.all(np.diff(s[0]) > 0)


def test_peaks_in_same_bin_are_summed():
    s = prep_spectrum([50.001, 50.002, 60.0], [1.0, 1.0, 4.0], pmz=100.0)
    assert len(s[0]) == 2
    np.testing.assert_allclose(s[1], np.array([2.0, 2.0]) / np.sqrt(8))


def test_cosine_properties():
    a = prep_spectrum([50.0, 60.0, 70.0], [1.0, 0.5, 0.2], pmz=200.0)
    b = prep_spectrum([50.0, 65.0], [1.0, 1.0], pmz=200.0)
    c = prep_spectrum([80.0, 90.0], [1.0, 1.0], pmz=200.0)
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, c) == 0.0
    assert cosine(a, b) == pytest.approx(cosine(b, a))
    assert 0 < cosine(a, b) < 1
    assert cosine(a, None) == 0.0 and cosine(None, None) == 0.0
