"""Чистая выборка класса 3 для оценки FRIGID без утечки (трек A, docs/class3-plan.md §2).

Декодер FRIGID обучен на SAFE-GPT (ZINC + UniChem ⊃ PubChem): почти всё из train и PubChem он видел без условия.
Исключены только структуры тест/вал NPLIB1 и MassSpecGym — список IK14 `data/exclude_inchikeys.csv` репозитория FRIGID
(40 884 ключа, колонка `inchi`). Исключение в обучении — нулевая маска внимания (молекула не даёт вклада в потерю,
src/dlm/model.py training_step), ключ — первый блок стандартного InChIKey RDKit (`MolToInchiKey(mol).split('-')[0]`,
без канонизации таутомера). Чистая выборка = структуры этого списка ∩ (отложенный фолд H ∪ split_holdout; val_* — нет)
∩ не виденные ранкером E1-lite (ключи групп casmi-e1sim-s*) ∩ пригодные запросы симуляции (как casmi.e1.sim.universe).
Контроли классов 1–2 — та же вселенная вне списка (FRIGID мог их видеть — для контролей это не утечка оценки p1).

Здесь же: Tanimoto по упакованным отобранным битам (popcount, по кускам) и ближайший сосед истинной в train
(для пессимистичного варианта поправки на домен — только структуры с соседом ≤ 0.7).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def std_ik14(smiles: str) -> str | None:
    """Первый блок стандартного InChIKey (как collator FRIGID при исключении)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        ik = Chem.MolToInchiKey(m)
        return ik.split("-")[0] if ik else None
    except Exception:
        return None


def load_exclude(path) -> frozenset:
    df = pd.read_csv(path)
    col = "inchi" if "inchi" in df.columns else df.columns[0]
    return frozenset(df[col].dropna().astype(str).str.strip().str.upper())


def frigid_member(smiles: Iterable[str], ik14_col: Iterable | None, excl: frozenset) -> np.ndarray:
    """Структура в exclude-list FRIGID: стандартный IK14 по SMILES или колонка inchikey14 train (если есть)."""
    smiles = list(smiles)
    col = list(ik14_col) if ik14_col is not None else [None] * len(smiles)
    out = np.zeros(len(smiles), bool)
    for i, (s, c) in enumerate(zip(smiles, col)):
        if c is not None and str(c).upper() in excl:
            out[i] = True
            continue
        k = std_ik14(s)
        out[i] = k is not None and k in excl
    return out


# ------------------------------------------------------------------------------------------------ Tanimoto
def popcount_rows(A: np.ndarray) -> np.ndarray:
    """Число единиц в строках упакованной матрицы uint8."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(A).sum(1, dtype=np.int64)
    return _POP[A].sum(1, dtype=np.int64)


def tanimoto_packed(q: np.ndarray, M: np.ndarray, chunk: int = 50000) -> np.ndarray:
    """Tanimoto упакованного вектора q (nbytes,) со строками M (n, nbytes), по кускам (память ~chunk·nbytes)."""
    q = np.asarray(q, np.uint8)
    nq = int(popcount_rows(q[None])[0])
    out = np.empty(len(M), np.float32)
    for a in range(0, len(M), chunk):
        B = M[a:a + chunk]
        inter = popcount_rows(B & q)
        nb = popcount_rows(B)
        den = nq + nb - inter
        out[a:a + chunk] = np.where(den > 0, inter / np.maximum(den, 1), 0.0)
    return out


def nearest_neighbor(q: np.ndarray, M: np.ndarray, skip: Iterable[int] = (), chunk: int = 50000) -> tuple[float, int]:
    """(лучший Tanimoto, номер строки) по M без строк skip (сама структура и её таутомерные дубли)."""
    t = tanimoto_packed(q, M, chunk)
    skip = np.asarray(list(skip), np.int64)
    if len(skip):
        t[skip[(skip >= 0) & (skip < len(t))]] = -1.0
    if not len(t):
        return 0.0, -1
    i = int(np.argmax(t))
    return float(max(t[i], 0.0)), i


# ------------------------------------------------------------------------------------------------ вселенная
def universe(W, split: pd.DataFrame | None, holdout_folds, excl_keys: set, seen_keys: set,
             use_split_holdout: bool = True) -> tuple[np.ndarray, dict]:
    """Маска структур train_structs, пригодных для запросов трека A (до деления на чистые/контроли и шарды).

    Как casmi.e1.sim.universe, но: split_holdout разрешён (наши сплиты — оценка, не обучение), исключены ключи групп
    симуляции E1 (на них обучен ранкер E1-lite) и --exclude-keys (псевдотест)."""
    from casmi.fpnet import fold_of

    n = W.n_st
    if split is not None:
        sp = split.set_index("sid").reindex(np.arange(n))
        assert sp["key"].astype(str).to_numpy(object).tolist() == W.st_key.tolist(), \
            "e1_split.parquet: ключи не совпадают с train_structs (другой пул?)"
        fold = sp["fold"].fillna(-1).to_numpy(np.int64)
        split_hold = sp["split_holdout"].fillna(False).to_numpy(bool) if "split_holdout" in sp else np.zeros(n, bool)
        vcols = [c for c in sp.columns if c.startswith("val_")]
        val = sp[vcols].fillna(False).to_numpy(bool).any(1) if vcols else np.zeros(n, bool)
    else:
        fold = fold_of(W.st_key).astype(np.int64)
        split_hold = np.zeros(n, bool)
        val = np.zeros(n, bool)
    assert W.elig is not None, "сначала set_eligible"
    has_q = np.bincount(W.L.sid[W.elig], minlength=n)[:n] > 0
    in_pool = np.array([k in W.P.key2pid for k in W.st_key], bool)
    excl = np.array([k in excl_keys for k in W.st_key], bool)
    seen = np.array([k in seen_keys for k in W.st_key], bool)
    hold = np.isin(fold, np.asarray(list(holdout_folds), np.int64)) | (split_hold & use_split_holdout)
    ok = hold & ~val & ~excl & ~seen & has_q & in_pool
    stats = dict(n_structs=int(n), hold=int(hold.sum()), split_holdout=int((hold & split_hold).sum()),
                 val=int((hold & val).sum()), excl_keys=int((hold & excl).sum()), seen_e1sim=int((hold & seen).sum()),
                 no_query_spectra=int((hold & ~has_q).sum()), not_in_pool=int((hold & ~in_pool).sum()),
                 eligible=int(ok.sum()))
    return ok, stats
