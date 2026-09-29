"""Аддукты и массы: пересчёт precursor m/z в нейтральную массу, масса по брутто-формуле."""
from __future__ import annotations

import re

import numpy as np

PROTON = 1.007276
ELECTRON = 0.000548579909

# Таблица из исходного бейзлайна (без изменений, ради паритета).
# adduct: (множитель M, сдвиг массы иона). Названия аддуктов в данных частично другие
# ('[M-H2O+H]+', '[M+CH2O2-H]-', '[2M+Na]+' ...) — такие строки дают NaN и выпадают.
BASELINE_ADDUCTS: dict[str, tuple[int, float]] = {
    '[M+H]+': (1, PROTON), '[M+Na]+': (1, 22.989218), '[M+K]+': (1, 38.963158),
    '[M+NH4]+': (1, 18.033823), '[M+H-H2O]+': (1, PROTON - 18.010565),
    '[M]+': (1, -0.000549), '[2M+H]+': (2, PROTON),
    '[M-H]-': (1, -PROTON), '[M+Cl]-': (1, 34.969402),
    '[M+FA-H]-': (1, 44.998201), '[M+HCOO]-': (1, 44.998201),
    '[M-H-H2O]-': (1, -PROTON - 18.010565), '[2M-H]-': (2, -PROTON),
}


def _lookup(adduct, table: dict[str, tuple[int, float]] | None) -> tuple[int, float] | None:
    if table is None:
        return parse_adduct(adduct)
    return table.get(str(adduct).replace(' ', ''))


def neutral_mass(pmz: float, adduct, table: dict[str, tuple[int, float]] | None = BASELINE_ADDUCTS) -> float:
    """(pmz - сдвиг) / множитель; table=None — разбор строки аддукта (parse_adduct)."""
    a = _lookup(adduct, table)
    if a is None:
        return np.nan
    mult, shift = a
    return (pmz - shift) / mult


def neutral_masses(pmz: np.ndarray, adducts: np.ndarray,
                   table: dict[str, tuple[int, float]] | None = BASELINE_ADDUCTS) -> np.ndarray:
    """Векторная версия neutral_mass (значения совпадают побитово)."""
    uniq, inv = np.unique(np.asarray(adducts, dtype=object).astype(str), return_inverse=True)
    mult = np.full(len(uniq), np.nan)
    shift = np.full(len(uniq), np.nan)
    for i, a in enumerate(uniq):
        hit = _lookup(a, table)
        if hit is not None:
            mult[i], shift[i] = hit
    return (np.asarray(pmz, dtype=np.float64) - shift[inv]) / mult[inv]


# Моноизотопные массы элементов из molecular_formula train и аддуктов (Na, K, Li, Ca)
MONOISOTOPIC = {
    'H': 1.00782503207, 'Li': 7.0160034, 'B': 11.0093054, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956,
    'F': 18.99840322, 'Na': 22.9897692809, 'Si': 27.9769265325, 'P': 30.97376163,
    'S': 31.97207100, 'Cl': 34.96885268, 'K': 38.96370668, 'Ca': 39.9625909, 'As': 74.9215965,
    'Se': 79.9165213, 'Br': 78.9183371, 'Sn': 119.9021947, 'I': 126.904473,
}
_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
_CHARGE = re.compile(r'[+-]\d*$')
_BRACKETED = re.compile(r'^\[(.+)\](?:\d*[+-]|[+-]\d*)?$')  # COCONUT: '[C53H61N4O7S2]+', '[C22H26N6O2S2]2+'


def formula_mass(formula: str) -> float:
    """Моноизотопная масса по брутто-формуле; заряд в конце ('+', '-', '+2') и скобки '[...]+' игнорируются.

    Для постоянно заряженных молекул ('C12H19N2O2+') это масса нейтрального набора атомов,
    то есть та же конвенция, что у сдвига '[M]+' в BASELINE_ADDUCTS (M = pmz + e).
    """
    m = _BRACKETED.match(formula)
    body = m.group(1) if m else _CHARGE.sub('', formula)
    pos = 0
    mass = 0.0
    for m in _TOKEN.finditer(body):
        if m.start() != pos:
            raise ValueError(f"не разобрана формула {formula!r}")
        mass += MONOISOTOPIC[m.group(1)] * (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    if pos != len(body) or pos == 0:
        raise ValueError(f"не разобрана формула {formula!r}")
    return mass


# Разбор произвольной записи аддукта: '[2M+Na]+', '[M-2H2O+H]+', '[M+CH2O2-H]-', '[M+2H]2+', '[M]+'
_ADDUCT = re.compile(r'^\[(\d*)M((?:[+-]\d*[A-Z][A-Za-z0-9]*)*)\](\d*)([+-])$')
_GROUP = re.compile(r'([+-])(\d*)([A-Z][A-Za-z0-9]*)')
_ALIASES = {'FA': 'CH2O2', 'HCOO': 'CHO2', 'ACN': 'C2H3N'}


def parse_adduct(adduct) -> tuple[float, float] | None:
    """Аддукт → (множитель, сдвиг) в смысле neutral = (pmz - сдвиг) / множитель; None, если не разобран.

    Масса иона = n·M + Σ(знак·k·масса группы) − z·mₑ, m/z = масса иона / |z|. Сдвиг и множитель
    приводятся к шкале m/z: множитель = n/|z|, сдвиг = (Σ − z·mₑ)/|z|.
    """
    m = _ADDUCT.match(str(adduct).replace(' ', ''))
    if m is None:
        return None
    n = int(m.group(1) or 1)
    z = int(m.group(3) or 1) * (1 if m.group(4) == '+' else -1)
    delta = 0.0
    for sign, count, formula in _GROUP.findall(m.group(2)):
        try:
            gm = formula_mass(_ALIASES.get(formula, formula))
        except (ValueError, KeyError):
            return None
        delta += (1 if sign == '+' else -1) * int(count or 1) * gm
    shift = (delta - z * ELECTRON) / abs(z)
    return n / abs(z), shift


def formula_counts(formula: str) -> dict[str, int]:
    """Брутто-формула → {элемент: число}; заряд и скобки игнорируются, как в formula_mass."""
    m = _BRACKETED.match(formula)
    body = m.group(1) if m else _CHARGE.sub('', formula)
    counts: dict[str, int] = {}
    pos = 0
    for t in _TOKEN.finditer(body):
        if t.start() != pos or t.group(1) not in MONOISOTOPIC:
            raise ValueError(f"не разобрана формула {formula!r}")
        counts[t.group(1)] = counts.get(t.group(1), 0) + (int(t.group(2)) if t.group(2) else 1)
        pos = t.end()
    if pos != len(body) or pos == 0:
        raise ValueError(f"не разобрана формула {formula!r}")
    return counts


def canonical_formula(formula: str) -> str:
    """Единая запись состава: без скобок и заряда, порядок Хилла (C, H, затем по алфавиту).
    '[C26H31N2O4]+' и 'C26H31N2O4+' → 'C26H31N2O4' — иначе один изомерный набор рвётся на группы."""
    c = formula_counts(formula)
    head = [e for e in ("C", "H") if e in c] if "C" in c else []
    order = head + sorted(e for e in c if e not in head)
    return "".join(f"{e}{c[e] if c[e] != 1 else ''}" for e in order)
