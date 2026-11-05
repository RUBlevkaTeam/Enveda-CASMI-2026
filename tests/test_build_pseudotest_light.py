"""Light pseudotest filters: precursor must fit the adduct, GNPS adduct comes from the end of the name."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_pseudotest_light as L


def test_fits():
    assert L.fits(300.0, "[M+H]+", 301.007) and not L.fits(300.0, "[M+H]+", 323.0)


def test_gnps_adduct():
    assert L.gnps_adduct("Compound M+H") == "[M+H]+" and L.gnps_adduct("Compound M-H") == "[M-H]-"
    assert L.gnps_adduct("Compound") is None and L.gnps_adduct("Compound M+2H") is None


def test_sources_in_order():
    assert min(("gnps", "msnlib"), key=L.SOURCE_ORDER.get) == "msnlib" and min(("msnlib", "massbank"), key=L.SOURCE_ORDER.get) == "massbank"
