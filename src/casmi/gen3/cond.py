"""Условие FRIGID из логитов нашей FPNet Engine 1 (трек A, docs/class3-plan.md §3).

FRIGID-base обусловлен формулой и множеством активных битов Morgan r2 4096 (`AllChem.GetMorganFingerprintAsBitVect(mol,
2, 4096)`, ≤ 256 индексов). Это первый блок `ecfp4` сырого фингерпринта Engine 1 (casmi.e1.chem.FP_BLOCKS: биты 0–4095,
MorganGenerator r2 4096 — совпадает побитово, проверка на 141 молекуле и в tests/test_class3_cond.py). FPNet выдаёт логиты
только для отобранных битов fp_bits.npy (индексы в сыром векторе, 10 226 у пула v2): ecfp4-биты условия — те позиции j, где
fp_bits[j] < 4096. Биты ecfp4 вне отбора предсказать нельзя — доля их среди истинных активных битов (покрытие) — критерий
K3 (< 0.6 → запасная голова ecfp4-4096).

Функции: отображение логитов на ecfp4, условие по порогу логита или top-N (предел 256), плотный вектор 4096 для
Sampler.unified_conditioned_generation, Tanimoto множеств, покрытие отбора, формула → 30 счётчиков FormulaEncoder FRIGID.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

ECFP4_BITS = 4096
FRIGID_MAX_BITS = 256
# FormulaEncoder.ATOM_VOCAB FRIGID (src/dlm/utils/formula_encoder.py, порядок — позиции вектора)
FRIGID_ATOMS = ['C', 'H', 'N', 'O', 'F', 'S', 'P', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As', 'Al', 'Sn', 'Li', 'Na', 'K',
                'Mg', 'Ca', 'Fe', 'Zn', 'Cu', 'Mn', 'Co', 'Ni', 'Pt', 'Pd', 'Au']
_EL = re.compile(r"([A-Z][a-z]?)(\d*)")


# ------------------------------------------------------------------------------------------------ отбор битов
def ecfp4_map(fp_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(позиции j в векторе отобранных битов, их индексы ecfp4) для fp_bits[j] < 4096, по возрастанию индекса ecfp4."""
    b = np.asarray(fp_bits, np.int64)
    j = np.flatnonzero(b < ECFP4_BITS)
    o = np.argsort(b[j], kind="stable")
    return j[o], b[j][o]


def coverage(fp_bits: np.ndarray, true_sets: Iterable[Sequence[int]]) -> dict:
    """Покрытие отбора: доля истинных активных битов ecfp4, у которых есть логит (по молекулам и суммарно)."""
    have = np.zeros(ECFP4_BITS, bool)
    have[ecfp4_map(fp_bits)[1]] = True
    per, n_all, n_cov = [], 0, 0
    for s in true_sets:
        s = np.asarray(list(s), np.int64)
        if not len(s):
            continue
        c = int(have[s].sum())
        per.append(c / len(s))
        n_all += len(s)
        n_cov += c
    per = np.asarray(per, np.float64)
    return dict(n_sel_ecfp4=int(have.sum()), n_mol=int(len(per)), mean=float(per.mean()) if len(per) else float("nan"),
                p10=float(np.percentile(per, 10)) if len(per) else float("nan"),
                total=float(n_cov / n_all) if n_all else float("nan"),
                share_mol_ge_090=float((per >= 0.9).mean()) if len(per) else float("nan"))


# ------------------------------------------------------------------------------------------------ условие
def ecfp4_logits(z: np.ndarray, fp_bits: np.ndarray) -> np.ndarray:
    """Логиты (…, nbits) → (…, 4096): ecfp4-биты отбора; биты вне отбора — −inf (никогда не активны)."""
    z = np.asarray(z, np.float32)
    j, e = ecfp4_map(fp_bits)
    out = np.full(z.shape[:-1] + (ECFP4_BITS,), -np.inf, np.float32)
    out[..., e] = z[..., j]
    return out


def cond_bits(z4: np.ndarray, thr: float | None = 0.0, topn: int | None = None, cap: int = FRIGID_MAX_BITS,
              min_bits: int = 8) -> np.ndarray:
    """Индексы ecfp4 условия по логитам одной молекулы (4096): логит ≥ thr (или top-N), не больше cap (по убыванию
    логита), не меньше min_bits (добор лучших). Результат отсортирован по индексу."""
    z4 = np.asarray(z4, np.float64)
    fin = np.isfinite(z4)
    order = np.flatnonzero(fin)[np.argsort(-z4[fin], kind="stable")]
    if topn is not None:
        sel = order[:topn]
    else:
        sel = order[z4[order] >= thr]
    if len(sel) < min_bits:
        sel = order[:min_bits]
    sel = sel[:cap]
    return np.sort(sel).astype(np.int64)


def dense(bits: Sequence[int], n: int = ECFP4_BITS) -> np.ndarray:
    v = np.zeros(n, np.float32)
    v[np.asarray(list(bits), np.int64)] = 1.0
    return v


def tanimoto_sets(a: Iterable[int], b: Iterable[int]) -> float:
    a, b = set(int(x) for x in a), set(int(x) for x in b)
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def threshold_grid_quality(Z4: np.ndarray, true_sets: Sequence[Sequence[int]], thrs: Sequence[float],
                           topns: Sequence[int] = ()) -> dict:
    """Средний Tanimoto(условие, истинный ecfp4) по правилам условия: {'thr=…'/'top=…': (mean, median n_bits)}."""
    out = {}
    rules = [("thr", t) for t in thrs] + [("top", n) for n in topns]
    for kind, v in rules:
        tans, nb = [], []
        for z, s in zip(Z4, true_sets):
            c = cond_bits(z, thr=v if kind == "thr" else None, topn=v if kind == "top" else None)
            tans.append(tanimoto_sets(c, s))
            nb.append(len(c))
        out[f"{kind}={v:g}"] = dict(tan_mean=float(np.mean(tans)) if tans else float("nan"),
                                    nbits_med=float(np.median(nb)) if nb else float("nan"))
    return out


def best_rule(quality: dict) -> str:
    return max(quality, key=lambda k: quality[k]["tan_mean"])


def parse_rule(rule: str) -> dict:
    kind, v = rule.split("=")
    return {"thr": float(v), "topn": None} if kind == "thr" else {"thr": None, "topn": int(v)}


# ------------------------------------------------------------------------------------------------ истинный FP
def ecfp4_true(smiles: str) -> list[int] | None:
    """Активные биты Morgan r2 4096 так, как их строит FRIGID (`AllChem.GetMorganFingerprintAsBitVect`)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return sorted(int(b) for b in AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=ECFP4_BITS).GetOnBits())


def ecfp4_e1(smiles: str) -> list[int] | None:
    """Активные биты блока ecfp4 Engine 1 (casmi.e1.chem.raw_fingerprint, MorganGenerator r2 4096)."""
    from casmi.e1 import chem

    fp = chem.raw_fingerprint(smiles)
    if fp is None:
        return None
    return np.flatnonzero(fp[:ECFP4_BITS]).astype(int).tolist()


# ------------------------------------------------------------------------------------------------ формула
def formula_counts(formula: str) -> dict:
    """'C10H12O5' → {'C': 10, 'H': 12, 'O': 5}; знак заряда в конце (+, -, +2) отбрасывается."""
    f = re.sub(r"[+-]\d*$", "", str(formula or ""))
    out: dict = {}
    for el, n in _EL.findall(f):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def formula_vector(formula: str) -> np.ndarray:
    """30 счётчиков в порядке FormulaEncoder.ATOM_VOCAB FRIGID."""
    c = formula_counts(formula)
    return np.array([c.get(a, 0) for a in FRIGID_ATOMS], np.int64)


def formula_supported(formula: str) -> bool:
    """Все элементы формулы есть в словаре FRIGID (иначе условие по формуле теряет элементы)."""
    c = formula_counts(formula)
    return bool(c) and all(e in FRIGID_ATOMS for e in c)


def hill(formula: str) -> str:
    """Формула в порядке Хилла без заряда (как normalize_formula FRIGID и CalcMolFormula RDKit для нейтральных)."""
    c = formula_counts(formula)
    keys = (["C"] + (["H"] if "H" in c else []) + sorted(k for k in c if k not in ("C", "H"))) if "C" in c else sorted(c)
    return "".join(f"{k}{c[k] if c[k] != 1 else ''}" for k in keys if c.get(k, 0) > 0)
