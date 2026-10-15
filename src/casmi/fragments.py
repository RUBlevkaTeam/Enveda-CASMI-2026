"""Фрагментация in silico (упрощённый MetFrag): какие пики спектра объясняются фрагментами именно этой структуры.

Признаки подформул (features.subformula_explained) одинаковы у всех изомеров формулы, а A3 теряет почти всё именно
на выборе изомера (формула верна в ≥95% случаев). Здесь кандидат режется по одной или двум связям (любым, включая
кольцевые: раскрытие кольца требует двух разрывов), фрагменты — компоненты связности, масса — сумма атомов с их
водородами. Пик объяснён, если m/z = фрагмент ± протон (по полярности) + k·H, k ∈ [−2, 2] (перенос водородов),
в допуске max(10 ppm, 3 мДа). Все разрезы считаются разом: блочно-диагональный граф из копий молекулы без
разрезанных связей → одна scipy.sparse.csgraph.connected_components.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from casmi.adducts import MONOISOTOPIC, PROTON

H = MONOISOTOPIC["H"]
H_SHIFTS = np.arange(-2, 3)
TOL_PPM, TOL_DA = 10.0, 0.003
MAX_ATOMS = 120          # крупнее — только одиночные разрезы (пар слишком много)
FRAG_FEATURES = ["frag_int", "frag_npk", "frag_w"]


@lru_cache(maxsize=200_000)
def fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """→ (массы фрагментов, минимальное число разрезов для каждой) по уникальным массам; None — не разобран."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    n = mol.GetNumAtoms()
    try:
        am = np.array([MONOISOTOPIC[a.GetSymbol()] + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    except KeyError:
        return None
    ed = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int64).reshape(-1, 2)
    E = len(ed)
    if E == 0:
        return None
    cuts = [(i,) for i in range(E)]
    if n <= MAX_ATOMS:
        cuts += list(combinations(range(E), 2))
    P = len(cuts)
    keep = np.ones((P, E), bool)
    ncut = np.array([len(c) for c in cuts])
    for p, c in enumerate(cuts):
        keep[p, list(c)] = False
    pp, ee = np.nonzero(keep)
    src, dst = ed[ee, 0] + pp * n, ed[ee, 1] + pp * n
    g = csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(P * n, P * n))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab)
    mass = np.bincount(lab, weights=np.tile(am, P))
    comp_cut = np.zeros(len(size), np.int64)
    comp_cut[lab] = np.repeat(ncut, n)
    frag = size < n
    m, c = np.round(mass[frag], 4), comp_cut[frag]
    order = np.lexsort((c, m))
    m, c = m[order], c[order]
    first = np.r_[True, m[1:] != m[:-1]]
    return m[first], c[first]


def explain(smiles: str, mz: np.ndarray, inten: np.ndarray, polarity) -> tuple[float, float, float]:
    """(доля интенсивности, доля пиков, взвешенная доля: вес 1 для одного разреза, 0.5 для двух) пиков, объяснённых
    фрагментами; polarity — ±1 для всех пиков или массив по пикам."""
    fm = fragment_masses(smiles)
    if fm is None or len(mz) == 0:
        return np.nan, np.nan, np.nan
    frag, ncut = fm
    pol = np.broadcast_to(np.asarray(polarity), np.shape(mz)).astype(float)
    neutral = mz - pol * PROTON                                   # нейтральная масса пика
    tol = np.maximum(TOL_DA, mz * TOL_PPM * 1e-6)
    best_w = np.zeros(len(mz))
    for k in H_SHIFTS:                                            # фрагмент + k·H ≈ нейтральная масса пика
        t = neutral - k * H
        lo = np.searchsorted(frag, t - tol)
        hi = np.searchsorted(frag, t + tol)
        hit = hi > lo
        if hit.any():
            w = np.zeros(len(mz))
            for i in np.flatnonzero(hit):
                w[i] = 1.0 / ncut[lo[i]:hi[i]].min()
            best_w = np.maximum(best_w, w)
    ex = best_w > 0
    s = inten.sum()
    return float(inten[ex].sum() / s), float(ex.mean()), float((inten * best_w).sum() / s)


def explain_mask(smiles: str, mz: np.ndarray, inten: np.ndarray, polarity) -> tuple[np.ndarray, np.ndarray] | None:
    """Попиковая версия explain для парных признаков изомеров (casmi.blockgate): по каждому пику — лучший вес
    1 / (минимум разрезов) (0 — пик не объяснён) и |k| сдвига водородов у лучшего совпадения (−1 — не объяснён).
    Тот же кэш fragment_masses и тот же допуск max(10 ppm, 3 мДа), k ∈ [−2, 2]; при равном весе — меньший |k|.
    Сводки explain получаются из маски: frag_int = Σ I·[w > 0] / ΣI, frag_npk = доля w > 0, frag_w = Σ I·w / ΣI.
    inten для маски не нужен (сигнатура как у explain). None — структура не разобрана."""
    fm = fragment_masses(smiles)
    if fm is None:
        return None
    frag, ncut = fm
    mz = np.asarray(mz, float)
    pol = np.broadcast_to(np.asarray(polarity), mz.shape).astype(float)
    neutral = mz - pol * PROTON
    tol = np.maximum(TOL_DA, mz * TOL_PPM * 1e-6)
    best_w, best_k = np.zeros(len(mz)), np.full(len(mz), -1, np.int8)
    for k in sorted(H_SHIFTS, key=abs):                           # 0, ±1, ±2: при равном весе остаётся меньший |k|
        t = neutral - k * H
        lo = np.searchsorted(frag, t - tol)
        hi = np.searchsorted(frag, t + tol)
        for i in np.flatnonzero(hi > lo):
            w = 1.0 / ncut[lo[i]:hi[i]].min()
            if w > best_w[i]:
                best_w[i], best_k[i] = w, abs(int(k))
    return best_w, best_k


FRAG_VERSION = "f1"


def _work(item):
    mol, (mz, it, pol), cands = item
    return [(i, *explain(smi, mz, it, pol)) for i, smi in cands]


def frag_features(df: pd.DataFrame, peaks: dict, sel: np.ndarray, qcol: str = "molecule_id",
                  n_jobs: int = 1) -> pd.DataFrame:
    """Признаки frag_* для строк df с sel=True (топ-K кандидатов запроса), остальным NaN; плюс отставание/ранг
    внутри запроса и внутри формулы и z-оценка по посчитанным кандидатам запроса.
    peaks: {molecule_id → (mz, intensity, polarity)} — features.query_raw_peaks."""
    idx = np.flatnonzero(sel)
    mols = df["molecule_id"].to_numpy()[idx]
    smiles = df["cand_smiles"].to_numpy()[idx]
    order = np.argsort(mols, kind="stable")
    items, start = [], 0
    for end in np.r_[np.flatnonzero(mols[order][1:] != mols[order][:-1]) + 1, len(order)]:
        grp = order[start:end]
        m = mols[grp[0]]
        if m in peaks and len(peaks[m][0]):
            items.append((m, peaks[m], [(int(idx[j]), smiles[j]) for j in grp]))
        start = end
    if n_jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(n_jobs) as p:
            res = [x for part in p.map(_work, items, chunksize=8) for x in part]
    else:
        res = [x for it in items for x in _work(it)]
    out = pd.DataFrame(np.nan, index=df.index, columns=FRAG_FEATURES)
    if res:
        r = np.array(res, float)
        out.iloc[r[:, 0].astype(int), :] = r[:, 1:]
    q = df[qcol].to_numpy()
    form = df["_form"].to_numpy() if "_form" in df.columns else np.zeros(len(df), int)
    for col in ("frag_w", "frag_int"):
        v = out[col]
        g = v.groupby(q)
        out[f"{col}_gap"] = v - g.transform("max")
        gf = v.groupby([q, form])
        out[f"{col}_frank"] = gf.rank(ascending=False, method="min")
        out[f"{col}_fgap"] = v - gf.transform("max")
        out[f"{col}_z"] = (v - g.transform("mean")) / (g.transform("std") + 1e-6)
    return out


# ---------------- v2: веса связей (MetFrag-подобно), штраф переноса H, вес пика (m/z)^0.6·I ----------------

H_SHIFT_W = {0: 1.0, 1: 0.8, -1: 0.8, 2: 0.5, -2: 0.5}


def _bond_weight(b) -> float:
    """Лёгкость разрыва: C–гетероатом 1.0, C–C одинарная 0.6, кольцевая одинарная ×0.8, двойная 0.2, ароматическая 0.1."""
    from rdkit import Chem
    if b.GetIsAromatic():
        return 0.1
    if b.GetBondType() != Chem.BondType.SINGLE:
        return 0.2
    hetero = b.GetBeginAtom().GetSymbol() != "C" or b.GetEndAtom().GetSymbol() != "C"
    w = 1.0 if hetero else 0.6
    return w * (0.8 if b.IsInRing() else 1.0)


@lru_cache(maxsize=200_000)
def fragment_masses_w(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """→ (массы фрагментов, лучший вес образования: произведение весов разрезанных связей) по уникальным массам."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    n = mol.GetNumAtoms()
    try:
        am = np.array([MONOISOTOPIC[a.GetSymbol()] + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    except KeyError:
        return None
    bonds = list(mol.GetBonds())
    ed = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds], np.int64).reshape(-1, 2)
    bw = np.array([_bond_weight(b) for b in bonds])
    E = len(ed)
    if E == 0:
        return None
    cuts = [(i,) for i in range(E)]
    if n <= MAX_ATOMS:
        cuts += list(combinations(range(E), 2))
    P = len(cuts)
    keep = np.ones((P, E), bool)
    wcut = np.ones(P)
    for p, c in enumerate(cuts):
        keep[p, list(c)] = False
        wcut[p] = np.prod(bw[list(c)])
    pp, ee = np.nonzero(keep)
    g = csr_matrix((np.ones(len(pp), np.int8), (ed[ee, 0] + pp * n, ed[ee, 1] + pp * n)), shape=(P * n, P * n))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab)
    mass = np.bincount(lab, weights=np.tile(am, P))
    comp_w = np.zeros(len(size))
    comp_w[lab] = np.repeat(wcut, n)
    frag = size < n
    m, w = np.round(mass[frag], 4), comp_w[frag]
    order = np.lexsort((-w, m))
    m, w = m[order], w[order]
    first = np.r_[True, m[1:] != m[:-1]]
    return m[first], w[first]


def explain_v2(smiles: str, mz: np.ndarray, inten: np.ndarray, polarity) -> tuple[float, float]:
    """(взвешенная доля: Σ вес_пика·лучший_вес_фрагмента·штраф_H / Σ вес_пика, та же без весов связей);
    вес пика = (m/z)^0.6 · интенсивность (MetFrag)."""
    fm = fragment_masses_w(smiles)
    if fm is None or len(mz) == 0:
        return np.nan, np.nan
    frag, fw = fm
    pol = np.broadcast_to(np.asarray(polarity), np.shape(mz)).astype(float)
    neutral = mz - pol * PROTON
    tol = np.maximum(TOL_DA, mz * TOL_PPM * 1e-6)
    best, best_nb = np.zeros(len(mz)), np.zeros(len(mz))
    for k in H_SHIFTS:
        t = neutral - k * H
        lo, hi = np.searchsorted(frag, t - tol), np.searchsorted(frag, t + tol)
        for i in np.flatnonzero(hi > lo):
            hw = H_SHIFT_W[int(k)]
            best[i] = max(best[i], fw[lo[i]:hi[i]].max() * hw)
            best_nb[i] = max(best_nb[i], hw)
    pw = np.power(mz, 0.6) * inten
    s = pw.sum()
    return float((pw * best).sum() / s), float((pw * best_nb).sum() / s)
