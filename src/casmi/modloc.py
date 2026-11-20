"""Локализация правки у аналога с измеренным спектром (EXPERIMENTS §153; идея — ModiFinder, Shahneh et al. 2024).

Неизвестная молекула Q отличается от известного родителя P одной правкой со сдвигом массы Δ. У P есть измеренный спектр. Пик P,
который есть и у Q на том же m/z, — фрагмент без места правки; пик, который у Q сдвинут на Δ, — фрагмент с местом правки. Фрагменты P
(разрезы одной-двух связей, состав по атомам) объясняют пики P, и каждый атом получает балл: плюс за сдвинутые пики фрагментов, в
которые он входит, минус за несдвинутые. Позиционные варианты правки (`variants`: продукты правил casmi.gen3.edits с тем же Δ, для
каждого — атомы родителя, у которых правка сделана) ранжируются по баллу своих атомов.

Модуль зависит только от casmi.e1.chem и casmi.gen3.edits.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from casmi.e1 import chem
from casmi.gen3 import edits

H = chem.MASS["H"]
PROTON = chem.PROTON
TOL_DA, TOL_PPM = 0.003, 10.0      # фрагмент против пика
TOL_PEAK = 0.005                   # пик родителя против пика запроса
H_SHIFTS = (0, -1, 1, -2, 2)
MAX_PAIR_ATOMS = 70                # крупнее — только одиночные разрезы
POLARITY = {"[M+H]+": 1, "[M-H]-": -1}


def parent_fragments(mol) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Фрагменты родителя: (состав bool [K, n], масса [K], минимум разрезов [K]); разрезы одной и двух любых связей."""
    n = mol.GetNumAtoms()
    try:
        am = np.array([chem.MASS[a.GetSymbol()] + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    except KeyError:
        return None
    ed = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int64).reshape(-1, 2)
    E = len(ed)
    if n < 3 or E == 0:
        return None
    cuts = [(i,) for i in range(E)]
    if n <= MAX_PAIR_ATOMS:
        cuts += list(combinations(range(E), 2))
    P = len(cuts)
    keep = np.ones((P, E), bool)
    ncut = np.array([len(c) for c in cuts])
    for p, c in enumerate(cuts):
        keep[p, list(c)] = False
    pp, ee = np.nonzero(keep)
    g = csr_matrix((np.ones(len(pp), np.int8), (ed[ee, 0] + pp * n, ed[ee, 1] + pp * n)), shape=(P * n, P * n))
    k, lab = connected_components(g, directed=False)
    M = np.zeros((k, n), bool)
    M[lab, np.tile(np.arange(n), P)] = True
    cc = np.zeros(k, np.int64)
    cc[lab] = np.repeat(ncut, n)
    ok = M.sum(1) < n
    M, cc = M[ok], cc[ok]
    packed = np.packbits(M, axis=1)
    _, first, inv = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    best = np.full(len(first), 9, np.int64)
    np.minimum.at(best, inv.ravel(), cc)
    M = M[first]
    return M, M @ am, best


def _annotate(fmass: np.ndarray, mz: np.ndarray, pol: int) -> List[np.ndarray]:
    """Для каждого пика — индексы фрагментов, объясняющих его: m/z = фрагмент + pol·протон + k·H, k ∈ [−2, 2]."""
    order = np.argsort(fmass)
    fm = fmass[order]
    tol = np.maximum(TOL_DA, mz * TOL_PPM * 1e-6)
    out: List[list] = [[] for _ in mz]
    for k in H_SHIFTS:
        t = mz - pol * PROTON - k * H
        lo, hi = np.searchsorted(fm, t - tol), np.searchsorted(fm, t + tol)
        for i in np.flatnonzero(hi > lo):
            out[i].extend(order[lo[i]:hi[i]].tolist())
    return [np.unique(np.array(x, np.int64)) for x in out]


def _match(mz: np.ndarray, w: np.ndarray, target: np.ndarray, tol: float = TOL_PEAK) -> np.ndarray:
    """Вес самого сильного пика (mz, w) в окне ±tol вокруг каждого target; 0 — пика нет. mz по возрастанию."""
    lo, hi = np.searchsorted(mz, target - tol), np.searchsorted(mz, target + tol)
    return np.array([w[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi)])


def atom_scores(mol, pairs: Sequence[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]], delta: float, pol: int,
                lam: float = 1.0, by_size: bool = False, frags=None) -> Optional[Tuple[np.ndarray, dict]]:
    """Баллы атомов родителя по парам спектров (родитель, запрос) одной энергии: спектр = (m/z по возрастанию, веса).
    by_size — вклад пика делится на размер фрагмента (малый сдвинутый фрагмент указывает место точнее)."""
    fr = frags if frags is not None else parent_fragments(mol)
    if fr is None:
        return None
    M, fmass, ncut = fr
    s = np.zeros(M.shape[1])
    info = dict(shifted=0, unshifted=0, both=0, annotated=0, peaks=0)
    for (pmz, pw), (qmz, qw) in pairs:
        if len(pmz) == 0 or len(qmz) == 0:
            continue
        ann = _annotate(fmass, pmz, pol)
        un = _match(qmz, qw, pmz)
        sh = _match(qmz, qw, pmz + delta)
        info["peaks"] += len(pmz)
        for i, idx in enumerate(ann):
            if len(idx) == 0 or (un[i] == 0 and sh[i] == 0):
                continue
            info["annotated"] += 1
            info["shifted"] += sh[i] > 0
            info["unshifted"] += un[i] > 0
            info["both"] += (sh[i] > 0) and (un[i] > 0)
            wt = 1.0 / ncut[idx]
            Mi = M[idx].astype(float)
            if by_size:
                Mi = Mi / Mi.sum(1, keepdims=True)
            frac = (Mi * wt[:, None]).sum(0) / wt.sum()
            s += (np.sqrt(pw[i] * sh[i]) - lam * np.sqrt(pw[i] * un[i])) * frac
    return s, info


def site_atoms(parent, prod) -> frozenset:
    """Атомы родителя, у которых сделана правка: соседи добавленных атомов, удалённые атомы и их соседи; если состав не
    менялся (гидрирование, сдвиг связи) — атомы шаблона реакции."""
    have, mapped = {}, set()
    for a in prod.GetAtoms():
        if a.HasProp("react_atom_idx"):
            r = a.GetIntProp("react_atom_idx")
            have[a.GetIdx()] = r
            if a.HasProp("old_mapno"):
                mapped.add(r)
    new_nb = {have[b.GetIdx()] for a in prod.GetAtoms() if a.GetIdx() not in have for b in a.GetNeighbors() if b.GetIdx() in have}
    removed = set(range(parent.GetNumAtoms())) - set(have.values())
    rem_nb = {b.GetIdx() for r in removed for b in parent.GetAtomWithIdx(r).GetNeighbors() if b.GetIdx() not in removed}
    return frozenset((new_nb | removed | rem_nb) or mapped)


def variants(smiles: str, delta: float, tol: float = 0.004, rules: Dict = edits.R1, keyfn=None) -> Tuple[object, List[dict]]:
    """Позиционные варианты одной правки со сдвигом Δ: (mol родителя, [{smiles, key, rules, sites: [frozenset атомов родителя]}]).
    Дубли по ключу (симметричные места) сливаются, места копятся."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    keyfn = keyfn or chem.raw_key
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []
    std0 = chem.standardize_smiles(Chem.MolToSmiles(mol))
    me = keyfn(std0) if std0 else None
    target = CalcExactMolWt(mol) + delta
    out: Dict[str, dict] = {}
    cache: Dict[str, Optional[Tuple[str, str]]] = {}
    for name in sorted(rules):
        if abs(edits.delta_mass(rules[name][1]) - delta) > tol:
            continue
        try:
            prods = edits._rxn(rules[name][0]).RunReactants((mol,))
        except Exception:
            continue
        for p in prods[:400]:
            m = p[0]
            site = site_atoms(mol, m)
            try:
                Chem.SanitizeMol(m)
                s = Chem.MolToSmiles(m)
                if abs(CalcExactMolWt(m) - target) > tol:
                    continue
            except Exception:
                continue
            if s not in cache:
                std = chem.standardize_smiles(s)
                k = keyfn(std) if std else None
                cache[s] = (std, k) if k else None
            if cache[s] is None or cache[s][1] == me or not site:
                continue
            std, k = cache[s]
            d = out.setdefault(k, dict(smiles=std, key=k, rules=set(), sites=[]))
            d["rules"].add(name)
            if site not in d["sites"]:
                d["sites"].append(site)
    return mol, list(out.values())


def rank_variants(vs: Sequence[dict], scores: np.ndarray, how: str = "mean") -> List[float]:
    """Балл варианта: лучший из его мест, место = среднее (или максимум) баллов атомов."""
    f = np.mean if how == "mean" else np.max
    return [max(float(f(scores[list(st)])) for st in v["sites"]) for v in vs]
