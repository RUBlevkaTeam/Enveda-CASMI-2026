"""Модель «спектр → фингерпринт» (FPNet): numpy-часть — кодирование спектров и признаки кандидатов.

Сеть (casmi.fpnet_model, torch) по пикам спектра предсказывает вероятности 2048 бит Morgan (r=2)
каноничного таутомера структуры (artifacts/fp/morgan2048_taut.npy — SMILES train уже канонизированы
организаторами, COCONUT/PubChem — нет; без канонизации у 16% структур биты цели и кандидата расходятся).

Обучение — по фолдам LTR (crc32(ключ метрики) % 4): модель k не видела структур фолда k, поэтому признак
обучающего запроса фолда k считается моделью k (out-of-fold), а запросы сплитов/теста — средним логитом
всех моделей (структуры сплитов исключены из обучения всех моделей).

Признаки кандидата (group FP): правдоподобие его битов под предсказанием (fp_ll), мягкий Tanimoto,
косинус; ранги/отставания внутри запроса и внутри формулы (решение принимается среди изомеров).
"""
from __future__ import annotations

import os
import re
import zlib

import numpy as np
import pandas as pd

FP_VERSION = "fp1"            # смысл признаков FP: модель + цели (Morgan r2 2048 каноничного таутомера)
N_BITS = 2048
K_PEAKS = 128                # пиков на спектр (топ по интенсивности)
N_FOLDS = 4
ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M+Cl]-", "[M-H2O+H]+", "[M+K]+",
           "[M]+", "[M+C2H4O2-H]-", "[M-2H2O+H]+"]
ADDUCT_OTHER = {1: len(ADDUCTS), -1: len(ADDUCTS) + 1}   # прочие одномерные аддукты по полярности
INSTRUMENTS = ["timsTOF", "orbitrap", "qtof", "qqq", "iontrap", "other"]
_SINGLE = re.compile(r"^\[M[^\]]*\][+-]$")               # [M…]+ / [M…]− (без 2M и зарядов 2+)


def fold_of(keys) -> np.ndarray:
    """Фолд структуры — как в casmi.ltr (crc32 ключа метрики % 4)."""
    return np.array([zlib.crc32(str(k).encode()) % N_FOLDS for k in keys], np.int8)


def is_single_adduct(adduct) -> bool:
    return bool(_SINGLE.match(str(adduct).replace(" ", "")))


def adduct_code(adduct) -> int:
    a = str(adduct).replace(" ", "")
    if a in ADDUCTS:
        return ADDUCTS.index(a)
    return ADDUCT_OTHER[-1 if a.endswith("-") else 1]


def instrument_code(instr) -> int:
    s = str(instr).lower()
    if "tims" in s:
        return 0
    if "orbitrap" in s or "ft" in s or "exactive" in s or "qehf" in s or "lumos" in s:
        return 1
    if "tof" in s:
        return 2
    if "qq" in s or "triple" in s:
        return 3
    if "it" in s.split("-")[-1] or "trap" in s:
        return 4
    return 5


def ce_features(ev) -> np.ndarray:
    """collision_energy_ev (список энергий; у суммарного спектра [20, 40, 60]) → [среднее, мин, макс, есть]/100."""
    if ev is None:
        return np.array([0, 0, 0, 0], np.float32)
    v = np.abs(np.asarray(ev, float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.array([0, 0, 0, 0], np.float32)
    return np.array([v.mean() / 100, v.min() / 100, v.max() / 100, 1.0], np.float32)


def top_peaks(mz: np.ndarray, inten: np.ndarray, pmz: float, k: int = K_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    """Топ-k пиков по интенсивности (m/z ≤ прекурсор + 0.5), по убыванию; интенсивность / максимум."""
    mz = np.asarray(mz, float)
    it = np.asarray(inten, float)
    ok = (it > 0) & (mz > 0) & (mz <= pmz + 0.5) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[ok], it[ok]
    if len(mz) > k:
        sel = np.argpartition(-it, k - 1)[:k]
        mz, it = mz[sel], it[sel]
    order = np.argsort(-it, kind="stable")
    mz, it = mz[order], it[order]
    if len(it):
        it = it / it[0]
    return mz.astype(np.float32), it.astype(np.float16)


def encode_rows(df: pd.DataFrame, k: int = K_PEAKS) -> dict[str, np.ndarray]:
    """Строки со спектрами (колонки как в test.parquet) → паддированные массивы входа модели."""
    n = len(df)
    mz = np.zeros((n, k), np.float32)
    it = np.zeros((n, k), np.float16)
    ce = np.zeros((n, 4), np.float32)
    evs = df["collision_energy_ev"] if "collision_energy_ev" in df.columns else [None] * n
    instr = df["instrument_type"] if "instrument_type" in df.columns else [None] * n
    for i, (m, x, p, ev) in enumerate(zip(df["ms2_mzs"], df["ms2_normalized_intensities"], df["precursor_mz"], evs)):
        a, b = top_peaks(m, x, p, k)
        mz[i, :len(a)], it[i, :len(b)] = a, b
        ce[i] = ce_features(ev)
    adducts = df["adduct"].astype(str).str.strip()
    # CASMI_FPNET_INSTR=other: токен прибора для всех строк (инференс). В train метка timsTOF стоит только у синтетики
    # enveda-180, и сеть выучила «timsTOF = синтетика»; для NP-запросов timsTOF токен other даёт npx_c 0.844 → 0.882
    # (2026-10-07, гипотеза H12). Обучающие данные собираются без этой переменной.
    override = os.environ.get("CASMI_FPNET_INSTR")
    if override:
        print(f"FPNet: instrument token override -> {override} ({n} spectra)", flush=True)
        instr = [override] * n
    return {"mz": mz, "it": it, "pmz": df["precursor_mz"].to_numpy(np.float64),
            "adduct": np.array([adduct_code(a) for a in adducts], np.int64),
            "instr": np.array([instrument_code(s) for s in instr], np.int64),
            "pol": np.array([0 if a.endswith("-") else 1 for a in adducts], np.int64), "ce": ce}


# ---------------- признаки кандидатов ----------------

def unpack_bits(fps: np.ndarray) -> np.ndarray:
    """Упакованные биты (uint64 [n, 32], packbits little) → float32 [n, 2048]."""
    return np.unpackbits(np.ascontiguousarray(fps).view(np.uint8), axis=1, bitorder="little").astype(np.float32)


FP_FEATURES = ["fp_ll", "fp_tani", "fp_cos"]


def fp_rows(cand_keys, fp_keys: pd.Series) -> np.ndarray:
    """Строка матрицы фингерпринтов для каждого ключа кандидата (−1 — нет). fp_keys: ключ → номер строки."""
    r = fp_keys.reindex(np.asarray(cand_keys, dtype=object)).to_numpy()
    return np.where(np.isnan(r), -1, r).astype(np.int64)


def candidate_features(df: pd.DataFrame, logits: dict[str, np.ndarray], rows: np.ndarray, fps: np.ndarray,
                       qcol: str = "molecule_id", prefix: str = "fp") -> pd.DataFrame:
    """Признаки FP для кадра признаков LTR (строка = пара запрос–кандидат).

    logits: {molecule_id → логиты [2048]} (среднее по спектрам молекулы и моделям);
    rows: строка fps для каждой строки df (fp_rows; −1 — нет фингерпринта); fps: упакованные биты uint64 [N, 32].
    Запрос — группа по qcol (в обучающем кадре — _qid: одна молекула в разных режимах).
    """
    n = len(df)
    out = {c: np.full(n, np.nan) for c in FP_FEATURES}
    mol = df["molecule_id"].to_numpy()
    has_fp = rows >= 0
    order = np.argsort(mol, kind="stable")
    bounds = np.flatnonzero(np.r_[True, mol[order][1:] != mol[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        lg = logits.get(mol[idx[0]])
        if lg is None:
            continue
        idx = idx[has_fp[idx]]
        if len(idx) == 0:
            continue
        lg = lg.astype(np.float64)
        logp, log1mp = -np.logaddexp(0, -lg), -np.logaddexp(0, lg)
        p = np.exp(logp)
        B = unpack_bits(fps[rows[idx]]).astype(np.float64)
        keep = B.any(axis=1)                            # пустой фингерпринт (SMILES не разобран) — NaN
        idx, B = idx[keep], B[keep]
        dot = B @ p
        nb = B.sum(1)
        out["fp_ll"][idx] = B @ (logp - log1mp) + log1mp.sum()
        out["fp_tani"][idx] = dot / np.maximum(nb + p.sum() - dot, 1e-9)
        out["fp_cos"][idx] = dot / np.maximum(np.sqrt(nb) * np.linalg.norm(p), 1e-9)
    f = pd.DataFrame(out, index=df.index)
    q = df[qcol].to_numpy()
    form = df["_form"].to_numpy() if "_form" in df.columns else np.zeros(n, int)
    for col in FP_FEATURES:
        v = f[col]
        g = v.groupby(q)
        f[f"{col}_gap"] = v - g.transform("max")
        f[f"{col}_rank"] = g.rank(ascending=False, method="min")
        gf = v.groupby([q, form])
        f[f"{col}_frank"] = gf.rank(ascending=False, method="min")
        f[f"{col}_fgap"] = v - gf.transform("max")
        sd = g.transform("std")
        f[f"{col}_z"] = (v - g.transform("mean")) / (sd + 1e-6)
    if prefix != "fp":   # второй набор моделей (например, крупная сеть): те же признаки с префиксом
        f.columns = [prefix + c[2:] if c.startswith("fp_") else c for c in f.columns]
    return f
