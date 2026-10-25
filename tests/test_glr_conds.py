"""Условия спектра раннера GLACIER (casmi.glr.conds) — таблицы docs/glr-spec.md §2.2–2.5.

Покрытие (режим и аддукт), семейство и токен прибора, CE спектра (правило наличия ключей, разбор NCE) и корзина CE
(numpy-округление половины к чётному, python float на выходе).
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from casmi.glr import conds as C

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/casmi/glr/conds.py"
NAN = float("nan")


def _same(a, b) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


# --------------------------------------------------------------------------------------------- модуль, константы ----
def test_imports_stdlib_numpy_only():
    """Фасад грузит модуль в процессе ноутбука: только stdlib и numpy, без casmi.* (§1.9)."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            assert n.level == 0 and n.module == "__future__", ast.unparse(n)
    assert mods <= {"math", "re", "numpy"}, mods


def test_constants():
    assert C.COV == ("[M+H]+", "[M+Na]+")
    assert C.SUM_CE == (20.0, 40.0, 60.0) and all(type(x) is float for x in C.SUM_CE)
    assert isinstance(C.SUM_CE, tuple)


# ------------------------------------------------------------------------------------------------- is_covered ----
@pytest.mark.parametrize("mode", ["positive", "Positive", "POSITIVE", "POS", "pos", "Pos", "+", "1", 1, 1.0, True,
                                  np.int64(1), np.float64(1.0), np.bool_(True)])
@pytest.mark.parametrize("adduct", ["[M+H]+", "[M+Na]+"])
def test_covered_positive(mode, adduct):
    r = C.is_covered({"mode": mode, "adduct": adduct})
    assert r is True


@pytest.mark.parametrize("mode", [" positive", "positive ", "positive mode", "positive\n", "negative", "neg", "-",
                                  "0", "1.0", "+1", "", -1, 0, 0.0, 2, 1.5, False, None, "missing"])
def test_not_positive_mode(mode):
    sp = {"adduct": "[M+H]+"} if mode == "missing" else {"mode": mode, "adduct": "[M+H]+"}
    assert C.is_covered(sp) is False


@pytest.mark.parametrize("adduct", ["[M+NH4]+", "[M+H]+ ", " [M+H]+", "[m+h]+", "[M+h]+", "[M+H]", "M+H", "[M+K]+",
                                    "[M-H]-", "[M+Na]", "[M+NA]+", "[2M+H]+", "", None, "missing"])
def test_adduct_exact_match(adduct):
    sp = {"mode": "positive"} if adduct == "missing" else {"mode": "positive", "adduct": adduct}
    assert C.is_covered(sp) is False


def test_covered_ignores_other_fields():
    sp = dict(mz=[1.0], it=[1.0], prec=None, adduct="[M+H]+", mode="positive", instrument="weird", ce="abc")
    assert C.is_covered(sp) is True
    assert C.is_covered({}) is False


# -------------------------------------------------------------------------------------- instr_family / token ----
FAMILY_TABLE = [
    ("timsTOF", 0), ("Bruker TIMSTOF Pro", 0), ("timstof-orbitrap", 0),
    ("Orbitrap Exploris", 1), ("Q Exactive HF", 1), ("LC-ESI-ITFT", 1), ("ESI-QFT", 1), ("FTMS", 1),
    ("Hybrid FT", 1), ("FT-ICR", 1), ("FTICR", 1), ("orbitrap tof", 1),
    ("LC-ESI-QTOF", 2), ("Maxis II HD Q-TOF", 2), ("TOF", 2), ("QTOF trap", 2),
    ("Ion Trap", 3), ("QIT", 3), ("LIT", 3), ("ESI-IT trap", 3), ("split", 3),
    ("QqQ", 4), ("Quattro", 4), ("triple quad", 4),
    ("", 5), ("other", 5), ("IT", 5), ("nan", 5), (None, 5), (NAN, 5), (np.float64("nan"), 5), (1.0, 5), (0, 5),
]


@pytest.mark.parametrize("s,fam", FAMILY_TABLE)
def test_instr_family_table(s, fam):
    assert C.instr_family(s) == fam
    assert type(C.instr_family(s)) is int


def test_instr_family_equals_e1():
    """Поведение совпадает с instr_family из casmi/e1/build.py (MIT, ahmedberatozer; §2.3)."""
    from casmi.e1.build import instr_family as e1_family

    subs = ["timstof", "orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr", "tof", "trap",
            "qit", "lit", "qq", "quattro", "triple", "esi", "lc", "-", " ", "x", "Q", "T", "F"]
    rng = np.random.default_rng(0)
    names = [s for s, _ in FAMILY_TABLE]
    for _ in range(3000):
        k = int(rng.integers(0, 4))
        parts = [str(rng.choice(subs)) for _ in range(k)]
        s = "".join(parts)
        if rng.random() < 0.5:
            s = s.upper() if rng.random() < 0.5 else s.title()
        names.append(s)
    for s in names:
        assert C.instr_family(s) == e1_family(s), s


@pytest.mark.parametrize("instrument,tok", [
    ("timsTOF", "QTOF"), ("LC-ESI-QTOF", "QTOF"), ("Maxis II HD Q-TOF", "QTOF"), ("missing", "QTOF"), (None, "QTOF"),
    ("Orbitrap Exploris", "Orbitrap"), ("Q Exactive HF", "Orbitrap"), ("LC-ESI-ITFT", "Orbitrap"),
    ("ESI-QFT", "Orbitrap"), ("FTMS", "Orbitrap"), ("Ion Trap", "QTOF"), ("QqQ", "QTOF"), (NAN, "QTOF"),
])
def test_instr_token_by_instrument(instrument, tok):
    sp = {} if instrument == "missing" else {"instrument": instrument}
    r = C.instr_token(sp)
    assert r == tok and type(r) is str


@pytest.mark.parametrize("instr,instrument,tok", [
    ("Orbitrap", "timsTOF", "Orbitrap"), ("QTOF", "Orbitrap Exploris", "QTOF"), ("QTOF", None, "QTOF"),
    ("orbitrap", "timsTOF", "QTOF"), ("qtof", "Q Exactive", "Orbitrap"), ("Orbitrap ", "timsTOF", "QTOF"),
    ("TOF", "FTMS", "Orbitrap"), (None, "FTMS", "Orbitrap"), ("", "timsTOF", "QTOF"), (1, "FTMS", "Orbitrap"),
])
def test_instr_token_override(instr, instrument, tok):
    """Поле instr переопределяет токен, только если оно ровно 'Orbitrap' или 'QTOF'."""
    r = C.instr_token({"instr": instr, "instrument": instrument})
    assert r == tok and type(r) is str


# ------------------------------------------------------------------------------------------------ spectrum_ce ----
NCE_TABLE = [
    ("35", 35.0), ("NCE=30,40,50", 40.0), ("30.5 NCE", 30.5), ("20-40", 30.0), ("1e2", 1.5), (".5", 5.0),
    ("5.", 5.0), ("1.2.3", 2.1), (None, NAN), ("stepped", NAN), ("NCE 30", 30.0), ("30,40", 35.0),
    ("-20", 20.0), ("+15", 15.0), ("", NAN), ("NCE", NAN), (35, 35.0), (35.5, 35.5), ([20, 40], 30.0),
    ("10 20 30 40 50 60 70 80 90", 50.0), ("007", 7.0), ("2.50", 2.5), ("stepped 20,40,60", 40.0), ("20.40.60", 40.2),
    # только цифры ASCII 0–9: арабско-индийские, полноширинные, деванагари — не числа (у эталона NaN → путь SUM_CE)
    ("\u0663\u0665", NAN), ("\uff13\uff15", NAN), ("\u0969\u0966", NAN), ("NCE \u0663\u0665, 30", 30.0),
    ("3\uff15.5", 4.0),
]


@pytest.mark.parametrize("orig,val", NCE_TABLE)
def test_nce_parser(orig, val):
    r = C.nce_value(orig)
    assert type(r) is float and _same(r, val), (orig, r)
    sp = {"ce_units": "NCE", "ce_orig": orig, "ce_ev": [20.0, 40.0, 60.0]}  # ce_ev при NCE не участвует
    assert _same(C.spectrum_ce(sp), val)


def test_nce_mean_is_numpy():
    """Среднее NCE — np.mean (при ≥ 8 числах — попарное суммирование numpy), не sum / n."""
    xs = [0.1] * 9
    orig = "NCE " + ",".join(repr(x) for x in xs)
    r = C.nce_value(orig)
    loop = 0.0
    for x in xs:
        loop += x
    assert r == float(np.mean(xs)) == 0.1 and loop / len(xs) != r   # попарная сумма numpy ≠ последовательной


SPEC_CE_TABLE = [
    (dict(ce_units="eV", ce_ev=[20, 40, 60]), 40.0),
    (dict(ce_units="eV", ce_ev=[20.0, 40.0, 60.0], ce_orig="20,40,60"), 40.0),
    (dict(ce_units="eV", ce_ev=[]), NAN),
    (dict(ce_ev=[20.0, NAN]), NAN),
    (dict(ce_ev=[30.0]), 30.0),
    (dict(ce_ev=(10, 20)), 15.0),
    (dict(ce_units=None, ce=35), NAN),           # ключ ce_units есть — ветка 1, ce игнорируется
    (dict(ce_ev=None, ce=35), NAN),
    (dict(ce_units="eV", ce_ev=None, ce=35), NAN),
    (dict(ce_units="nce", ce_ev=[20, 40, 60], ce_orig="35"), 40.0),   # регистр важен: 'nce' — не NCE
    (dict(ce_units="NCE", ce_orig="35"), 35.0),
    (dict(ce_units="NCE"), NAN),
    (dict(ce=35.0), 35.0),
    (dict(ce=35), 35.0),
    (dict(ce="20"), 20.0),
    (dict(ce=None), NAN),
    (dict(ce=float("inf")), NAN),
    (dict(ce=-float("inf")), NAN),
    (dict(ce=NAN), NAN),
    (dict(ce="nan"), NAN),
    (dict(ce=True), 1.0),
    ({}, NAN),
    (dict(ce_orig="35", ce=12.0), 12.0),          # ce_orig без ce_units / ce_ev — не ключ ветки 1
]


@pytest.mark.parametrize("sp,val", SPEC_CE_TABLE)
def test_spectrum_ce_table(sp, val):
    r = C.spectrum_ce(sp)
    assert type(r) is float, type(r)
    assert _same(r, val), (sp, r)


@pytest.mark.parametrize("sp,exc", [
    (dict(ce_ev=40), TypeError),                        # скаляр: у числа нет len
    (dict(ce_units="eV", ce_ev=40.0), TypeError),
    (dict(ce_ev=["20", "40"]), TypeError),              # строки в ce_ev: np.mean падает
    (dict(ce_ev=[20.0, None]), TypeError),              # None внутри списка
    (dict(ce="abc"), ValueError),                       # нечисловой ce
    (dict(ce=[20.0]), TypeError),
])
def test_spectrum_ce_raises(sp, exc):
    with pytest.raises(exc):
        C.spectrum_ce(sp)


# ------------------------------------------------------------------------------------------------- ce_bucket ----
BUCKET_TABLE = [
    (0.0, 5.0), (2.4, 5.0), (2.5, 5.0), (-10.0, 5.0), (-0.0, 5.0), (7.5, 10.0), (12.5, 10.0), (17.5, 20.0),
    (22.5, 20.0), (27.5, 30.0), (37.4, 35.0), (37.5, 40.0), (62.5, 60.0), (20.0, 20.0), (40.0, 40.0), (60.0, 60.0),
    (35.0, 35.0), (32.4, 30.0), (32.6, 35.0), (1e6, 1e6), (5, 5.0), (23, 25.0),
    (NAN, NAN), (float("inf"), NAN), (-float("inf"), NAN),
]


@pytest.mark.parametrize("ce,b", BUCKET_TABLE)
def test_ce_bucket_table(ce, b):
    r = C.ce_bucket(ce)
    assert type(r) is float, type(r)
    assert _same(r, b), (ce, r)


def test_ce_bucket_half_even():
    """Половина к чётному — от float-результата деления (rint), как np.round; результат — python float."""
    for ce in (2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5, 52.5, 57.5, 62.5):
        q = ce / 5.0
        assert C.ce_bucket(ce) == max(5.0, float(np.rint(q) * 5.0))
    assert C.ce_bucket(np.float64(22.5)) == 20.0 and type(C.ce_bucket(np.float64(22.5))) is float
    assert C.ce_bucket(np.float64("nan")) != C.ce_bucket(np.float64("nan"))
    assert type(C.ce_bucket(np.float64("nan"))) is float


@pytest.mark.parametrize("bad", [None, "20", [20.0]])
def test_ce_bucket_none_raises(bad):
    with pytest.raises(TypeError):
        C.ce_bucket(bad)


def test_bucket_of_spectrum_ce_selftest_shapes():
    """То, что проверяет selftest драйвера N1 без модели (§1.8): timsTOF ce_ev=[20,40,60] → ('[M+H]+', 'QTOF', 40.0),
    ce_bucket(0.0) == 5.0, пустой ce_ev → NaN (путь SUM_CE), negative / [M+NH4]+ не покрыты."""
    sp = dict(mz=[50.0, 80.0, 120.0, 150.5], it=[0.2, 1.0, 0.5, 0.3], prec=151.0, adduct="[M+H]+", mode="positive",
              instrument="timsTOF", ce_ev=[20.0, 40.0, 60.0], ce_orig="20,40,60", ce_units="eV")
    assert C.is_covered(sp)
    assert (sp["adduct"], C.instr_token(sp), C.ce_bucket(C.spectrum_ce(sp))) == ("[M+H]+", "QTOF", 40.0)
    assert C.ce_bucket(0.0) == 5.0
    assert math.isnan(C.ce_bucket(C.spectrum_ce(dict(sp, ce_ev=[]))))
    assert not C.is_covered(dict(sp, mode="negative")) and not C.is_covered(dict(sp, adduct="[M+NH4]+"))
    # NCE идёт в корзину как есть, как будто это эВ
    assert C.ce_bucket(C.spectrum_ce(dict(sp, ce_units="NCE", ce_orig="NCE=30,40,50"))) == 40.0
    assert C.ce_bucket(C.spectrum_ce(dict(sp, ce_units="NCE", ce_orig="22.5"))) == 20.0
