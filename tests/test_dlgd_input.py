"""DualLGD input: elements the model covers, adduct order, .ms layout of the msg files."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dlgd_input as D


def test_supported():
    assert D.supported("C10H12ClNO2") and not D.supported("C10H12BrNO2") and not D.supported("C8H11BN2O3S")


def test_pick_prefers_protonated_then_peaks():
    t = pd.DataFrame(dict(adduct=["[M+Na]+", "[M+H]+", "[M+H]+", "[M-H]-"], ms2_mzs=[[1] * 9, [1], [1, 2], [1] * 20]))
    assert D.pick(t).adduct == "[M+H]+" and len(D.pick(t).ms2_mzs) == 2
    assert D.pick(t[t.adduct == "[M-H]-"]) is None


def test_ms_text_has_msg_fields():
    x = D.ms_text("S1", "C2H6O", 47.0491, "[M+H]+", "LFQSCWFLJHTTHZ", "CCO", [31.0], [1.0]).split("\n")
    assert x[0] == ">compound S1" and x[3] == ">ionization [M+H]+" and x[10] == ">ms2peaks" and x[11] == "31.0000 1.000000"
