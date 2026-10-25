"""Условия спектра раннера GLACIER (docs/glr-spec.md §2.2–2.5): покрытие, токен прибора, энергия соударений и её корзина.

Только stdlib и numpy: модуль импортирует фасад gl_runner.py в процессе ноутбука (§1.9). Спектр — словарь из in.json
(§1.2); функции от спектра читают поля через .get, отсутствующий ключ = None (кроме правила наличия ключей в
spectrum_ce).
"""
from __future__ import annotations

import math
import re

import numpy as np

COV = ('[M+H]+', '[M+Na]+')                  # покрываемые аддукты: точное равенство, без strip и смены регистра
SUM_CE = (20.0, 40.0, 60.0)                  # корзины объединённого предсказания, когда CE неизвестна (корзина NaN)
POS_MODES = ('positive', 'pos', '+', '1')    # строковый положительный режим: после lower(), без strip
INSTR_TOKENS = ('Orbitrap', 'QTOF')          # токены прибора модели; поле instr переопределяет только ими
# Число в ce_orig: цифры, необязательная точка, цифры (без знака и экспоненты). Цифры — только ASCII 0–9: \d в str-
# шаблоне ловил бы и арабско-индийские, полноширинные и прочие цифры Юникода, а у эталона такая строка — NaN.
NCE_RE = re.compile(r'[0-9]+\.?[0-9]*')
CE_STEP = 5.0                                # шаг корзины CE, эВ
CE_MIN = 5.0                                 # нижняя корзина
# Семейство прибора по подстрокам str(s).lower(): срабатывает первое правило, иначе 5. Поведение совпадает с
# instr_family в casmi/e1/build.py (MIT, ahmedberatozer) — сверка в tests/test_glr_conds.py.
FAMILIES = ((0, ('timstof',)),
            (1, ('orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive', 'ft-icr', 'fticr')),
            (2, ('tof',)),
            (3, ('trap', 'qit', 'lit')),
            (4, ('qq', 'quattro', 'triple')))
FAMILY_OTHER = 5
FAMILY_ORBITRAP = 1


def is_positive(mode) -> bool:
    """Положительный режим: mode == 1 (1, 1.0, True) или строка, равная после lower() одному из POS_MODES."""
    return bool(mode == 1 or (isinstance(mode, str) and mode.lower() in POS_MODES))


def is_covered(sp) -> bool:
    """Спектр покрыт ⇔ положительный режим и аддукт ровно '[M+H]+' или '[M+Na]+' (§2.2)."""
    return bool(is_positive(sp.get('mode')) and sp.get('adduct') in COV)


def instr_family(s) -> int:
    """Семейство прибора 0–5 по сырому названию; None и float-NaN (вкл. подклассы float) → 5 (§2.3)."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return FAMILY_OTHER
    t = str(s).lower()
    for fam, subs in FAMILIES:
        if any(x in t for x in subs):
            return fam
    return FAMILY_OTHER


def instr_token(sp) -> str:
    """Токен прибора модели: поле instr, если это 'Orbitrap' / 'QTOF'; иначе по семейству поля instrument (§2.3)."""
    v = sp.get('instr')
    if v in INSTR_TOKENS:
        return 'Orbitrap' if v == 'Orbitrap' else 'QTOF'
    return 'Orbitrap' if instr_family(sp.get('instrument')) == FAMILY_ORBITRAP else 'QTOF'


def nce_value(s) -> float:
    """NCE из строкового представления ce_orig: среднее (np.mean) всех чисел NCE_RE (цифры ASCII); чисел нет (в т.ч.
    None, только цифры не-ASCII) → NaN."""
    xs = [float(x) for x in NCE_RE.findall(str(s))]
    return float(np.mean(xs)) if xs else math.nan


def spectrum_ce(sp) -> float:
    """CE спектра, python float (§2.4). Ветка — по наличию КЛЮЧЕЙ ce_units / ce_ev, а не по их значениям:
    есть любой → NCE из ce_orig (ce_units == 'NCE') или среднее ce_ev (пусто / None → NaN); нет обоих → поле ce
    (None или не конечно → NaN). Скалярный ce_ev, строки и None внутри ce_ev, нечисловой ce — исключение."""
    if 'ce_units' in sp or 'ce_ev' in sp:
        if sp.get('ce_units') == 'NCE':
            return nce_value(sp.get('ce_orig'))
        ev = sp.get('ce_ev')
        if ev is not None and len(ev) > 0:
            return float(np.mean(ev))
        return math.nan
    ce = sp.get('ce')
    if ce is not None:
        f = float(ce)
        if math.isfinite(f):
            return f
    return math.nan


def ce_bucket(ce) -> float:
    """Корзина CE, python float (§2.5): numpy-округление ce / 5 (половина к чётному) · 5, не меньше 5; не конечная
    ce → NaN; None — исключение (math.isfinite)."""
    if not math.isfinite(ce):
        return math.nan
    b = float(np.round(ce / CE_STEP) * CE_STEP)
    if b < CE_MIN:
        b = CE_MIN
    return b
