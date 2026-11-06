"""timsTOF pseudotest: electron mass off positive m/z only, energies without sign."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_pseudotest_e180 as E


def row(adduct):
    return SimpleNamespace(mzs=[200.0, 100.0, 150.0], intensities=[1.0, 2.0, 4.0], adduct=adduct, title="t", pepmass="300.0", collision_energies="-40")


def test_positive_gets_electron_mass_and_sorted_peaks():
    r = E.spectrum_row("m", row("[M+H]+"), "K")
    assert np.allclose(r["ms2_mzs"], [100 - E.ELECTRON, 150 - E.ELECTRON, 200 - E.ELECTRON]) and abs(r["precursor_mz"] - 300 + E.ELECTRON) < 1e-9
    assert r["ms2_normalized_intensities"].max() == 1.0 and list(r["collision_energy_ev"]) == [40.0]


def test_negative_stays():
    r = E.spectrum_row("m", row("[M-H]-"), "K")
    assert r["ionization_mode"] == "negative" and r["precursor_mz"] == 300.0 and r["ms2_mzs"][0] == 100.0


def test_too_few_peaks():
    x = row("[M+H]+")
    x.mzs, x.intensities = [100.0], [1.0]
    assert E.spectrum_row("m", x, "K") is None
