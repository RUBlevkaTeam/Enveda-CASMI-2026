"""Слой «замена лидера по атласу ICEBERG» (EXPERIMENTS §117): первый по косинусу с предсказанным спектром атласа становится лидером.

Хранилище — формат casmi.isdb.Store (scripts/build_atlas_store.py): по режиму ключи (первый блок InChIKey), смещения, m/z и
sqrt-интенсивности с нормой 1; спектр структуры — максимум по энергиям атласа. Скор кандидата — средний по режимам молекулы косинус
слитого спектра запроса ([M+H]+ / [M-H]-) с его спектром атласа.
Правило: если первый по скору кандидат — не лидер и его z-отрыв от второго по скору ≥ GAP2, он становится лидером, прежний лидер — вторым,
остальные сохраняют порядок. Список с библиотечным лидером (library_max ≥ LIB_TAU), список без скора у лидера (REQUIRE_LEAD) и список,
где скор есть меньше чем у MIN_SCORED кандидатов, не меняются. Состав списка не меняется. Зависит только от numpy / pandas / rdkit.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from . import isdb

GAP2 = 0.5
LIB_TAU = 0.90
MIN_SCORED = 3


def scores(lst, rows_by_mode, store: isdb.Store, cache: dict) -> np.ndarray:
    """Средний по режимам косинус для каждого кандидата списка; NaN — спектра нет ни в одном режиме."""
    acc = [[] for _ in lst]
    for mode, rows in rows_by_mode.items():
        q = isdb.query_spectrum(rows)
        if not len(q[0]):
            continue
        for i, s in enumerate(lst):
            k = isdb.raw_key(s, cache)
            p = store.get(mode, k) if k else None
            if p is not None:
                acc[i].append(isdb.cosine(q, p))
    return np.array([float(np.mean(v)) if v else np.nan for v in acc])


def decide(cos: np.ndarray, gap2: float = GAP2, min_scored: int = MIN_SCORED, require_lead: bool = True):
    """(индекс нового лидера или None, отчёт)."""
    ok = np.isfinite(cos)
    if ok.sum() < min_scored or (require_lead and not ok[0]):
        return None, dict(scored=int(ok.sum()))
    z = (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-9)
    top = int(np.nanargmax(cos))
    second = float(np.sort(z[ok])[-2])
    gap = float(z[top] - second)
    rep = dict(scored=int(ok.sum()), top=top, gap2=round(gap, 3), cos_top=round(float(cos[top]), 4))
    return (top if (top != 0 and gap >= gap2) else None), rep


def apply_layer(sub, test, store: isdb.Store, lib_max: Optional[Dict[str, float]] = None, strong_ids: Sequence[str] = (), gap2: float = GAP2,
                lib_tau: float = LIB_TAU, min_scored: int = MIN_SCORED, require_lead: bool = True, log=print):
    """sub: DataFrame molecule_id, smiles; test: спектры (molecule_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities).
    Возвращает (новый sub, отчёт со строками по молекулам: molecule_id, swapped, top, gap2, scored)."""
    lib_max = lib_max or {}
    strong = {str(m) for m in strong_ids} | {str(m) for m, v in lib_max.items() if float(v) >= lib_tau}
    te = test[test["adduct"].isin(list(isdb.MODES))]
    groups = {}
    for (m, ad), g in te.groupby([te["molecule_id"].astype(str), "adduct"]):
        groups.setdefault(m, {})[isdb.MODES[str(ad)]] = g.to_dict("records")
    cache, out, rows = {}, [], []
    n_sw = n_sc = 0
    for m, v in zip(sub["molecule_id"].astype(str), sub["smiles"]):
        lst = [x for x in str(v).split(";") if x]
        new = None
        if m not in strong and m in groups and len(lst) >= min_scored:
            cos = scores(lst, groups[m], store, cache)
            new, rep = decide(cos, gap2, min_scored, require_lead)
            n_sc += rep.get("scored", 0) >= min_scored
            rows.append(dict(molecule_id=m, swapped=new is not None, **rep))
        if new is None:
            out.append(v)
        else:
            n_sw += 1
            out.append(";".join([lst[new], lst[0]] + [x for i, x in enumerate(lst) if i not in (0, new)]))
    res = sub.copy()
    res["smiles"] = out
    assert list(res["molecule_id"]) == list(sub["molecule_id"])
    assert all(sorted(a.split(";")) == sorted(str(b).split(";")) for a, b in zip(res["smiles"], sub["smiles"]) if str(b))
    rep = dict(molecules=len(sub), strong=len(strong & set(sub["molecule_id"].astype(str))), with_spectra=len(groups), scored_lists=int(n_sc), swapped=int(n_sw),
               gap2=gap2, rows=rows)
    log(f"ALEAD molecules {rep['molecules']} strong {rep['strong']} scored lists {rep['scored_lists']} leader swapped {rep['swapped']} (gap2 ≥ {gap2})")
    return res, rep
