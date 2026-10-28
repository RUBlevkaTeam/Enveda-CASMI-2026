"""GP1(б) of the c12-R probe k3, amended 28.10: <= 3 GradScaler skips per 1000 steps, none on adjacent steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "c12r"))

import trainlog  # noqa: E402


def test_k3_v1_single_skip_passes():
    assert trainlog.skips_ok([213])                     # k3 v1 P1 (and P2): the only skip


def test_no_skips_pass():
    assert trainlog.skips_ok([])


def test_adjacent_skips_fail():
    assert not trainlog.skips_ok([213, 214])
    assert not trainlog.skips_ok([5000, 213, 214])     # order of the log does not matter


def test_window_limit():
    assert trainlog.skips_ok([100, 400, 900])           # 3 in one window
    assert not trainlog.skips_ok([100, 400, 900, 1099])  # 4 within 1000 steps
    assert trainlog.skips_ok([100, 400, 900, 1100])     # the 4th falls outside the window of the 1st
    assert trainlog.skips_ok([213, 2000, 4000, 6000, 8000, 10000, 12000, 14000])   # one per scale growth


def test_k3_gate_uses_amended_rule():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "c12r" / "k3_probe.py").read_text()
    assert "trainlog.skips_ok(nf)" in src
    assert "not [s for s in nf if s >= 100]" not in src
