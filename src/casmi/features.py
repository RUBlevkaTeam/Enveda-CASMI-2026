"""Признаки пар «запрос–кандидат» для learning-to-rank (итерация 1: группы A, C, F, G).

Пул кандидатов = структуры train (со спектрами из строк библиотеки по маске) ∪ внешние базы
(без спектров). Ключ — ключ метрики, масса — по формуле, порядок при равных массах — crc32 ключа.

Группы признаков:
  A — совпадение со спектрами кандидата в библиотеке: косинус, spectral entropy, косинус нейтральных
      потерь, доля совпавшей интенсивности; отдельно при совпадении аддукта/энергии/прибора;
  C — масса и формула: ошибка ppm, число изомеров в окне, доля интенсивности запроса, объяснимая
      подформулами формулы кандидата, состав и DBE;
  F — априорные признаки кандидата: число спектров/библиотек, есть ли в enveda-180 / публичных
      библиотеках / COCONUT, NP-likeness;
  G — контекст запроса и относительные признаки внутри запроса (ранг и отставание от лучшего).
Для кандидатов без спектров признаки группы A — NaN (LightGBM обрабатывает пропуски сам).
"""
from __future__ import annotations

import multiprocessing as mp
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from casmi import io
from casmi.adducts import (ELECTRON, MONOISOTOPIC, PROTON, canonical_formula, formula_counts, formula_mass,
                           neutral_mass, neutral_masses)
from casmi.config import BaselineParams
from casmi.library import RowCache
from casmi.spectrum import prep_spectrum

WINDOW_PPM = 10.0
MAX_SPEC_PER_CAND = 30       # спектров кандидата для сравнения (с наибольшим числом пиков)
SUBF_TOP_PEAKS = 30          # пиков запроса для проверки подформул
SUBF_TOL_PPM, SUBF_TOL_DA = 10.0, 0.002
MAX_BIN = 500_000            # бины 0.01 Да → m/z до 5000
LN2x2 = 2 * np.log(2)
HALOGENS = ("F", "Cl", "Br", "I")
# Систематический сдвиг массы прекурсора timsTOF: медиана (масса по аддукту − масса формулы) на enveda-180
# (2026-09-29; np-examples совпадает): +1.90 ppm в положительной, +0.63 ppm в отрицательной моде.
# У публичных библиотек 0. Нейтральную массу timsTOF-спектров делим на (1 + δ·1e-6).
TIMSTOF_PPM = {1: 1.90, -1: 0.63}
# по аддуктам (сдвиг зависит от m/z/аддукта; ревью 2026-09-29): для аддуктов вне таблицы — по полярности
TIMSTOF_PPM_ADDUCT = {"[M+H]+": 2.22, "[M-H]-": 0.80, "[M+CH2O2-H]-": 0.35, "[M+Na]+": 1.03,
                      "[M+NH4]+": 1.49, "[M+Cl]-": -0.15, "[M+K]+": 0.25}
# версия смысла признаков: модель обучена на признаках этой версии; ноутбук сверяет её перед инференсом
FEATURE_VERSION = "2026-09-29-rec2"


@dataclass
class Pool:
    keys: np.ndarray          # ключи метрики, по возрастанию (масса, crc32)
    smiles: np.ndarray
    formula: np.ndarray
    mass: np.ndarray
    ik14: np.ndarray          # стандартный InChIKey14 (метки кандидатов PubChem, дедуп)
    prior: pd.DataFrame       # априорные признаки, построчно выровнены с keys
    row_off: np.ndarray       # CSR: строки библиотеки кандидата i — row_ids[row_off[i]:row_off[i+1]]
    row_ids: np.ndarray


@dataclass
class RowMeta:
    """Метаданные строк кэша в кодах (для признаков «совпадает аддукт/энергия/прибор»)."""
    adduct: np.ndarray
    ce: np.ndarray
    instr: np.ndarray
    pmz: np.ndarray
    vocab: dict[str, dict[str, int]]

    @classmethod
    def from_cache(cls, cache: RowCache) -> RowMeta:
        r = cache.rows
        vocab, codes = {}, {}
        for name, col in (("adduct", io.C_ADDUCT), ("ce", io.C_CE), ("instr", io.C_INSTR)):
            c, u = pd.factorize(r[col].astype(object).fillna("").to_numpy(), sort=False)
            codes[name] = c.astype(np.int32)
            vocab[name] = {v: i for i, v in enumerate(u)}
        return cls(codes["adduct"], codes["ce"], codes["instr"], r[io.C_PMZ].to_numpy(np.float64), vocab)

    def code(self, name: str, value) -> int:
        return self.vocab[name].get("" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value), -2)


def build_pool(cache: RowCache, lib_mask: np.ndarray | None, extra: pd.DataFrame | None,
               struct_meta: pd.DataFrame | None = None) -> Pool:
    """Пул: структуры строк библиотеки (lib_mask, валидный аддукт) ∪ extra (без спектров).

    cache.rows должен содержать колонку metric_key. struct_meta: индекс — ключ метрики,
    колонки in_coconut, np_likeness (свойства структуры, не зависящие от маски).
    """
    rows = cache.rows
    idx = np.arange(len(rows)) if lib_mask is None else np.flatnonzero(lib_mask)
    nm = neutral_masses(rows[io.C_PMZ].to_numpy()[idx], rows[io.C_ADDUCT].to_numpy()[idx], None)
    idx = idx[~np.isnan(nm)]
    r = pd.DataFrame({"key": rows["metric_key"].to_numpy()[idx], "row": idx, "ik14": rows[io.C_IK14].to_numpy()[idx],
                      "smiles": rows[io.C_SMILES].to_numpy()[idx], "formula": rows[io.C_FORMULA].to_numpy()[idx],
                      "lib": rows[io.C_LIB].to_numpy()[idx], "npk": rows["n_peaks"].to_numpy()[idx]})
    lib = r["lib"].astype(str)
    r["is_env"] = (lib == "enveda-180").to_numpy(np.int8)
    r["is_pub"] = (~lib.str.startswith("enveda")).to_numpy(np.int8)
    train = r.groupby("key", sort=False).agg(smiles=("smiles", "first"), formula=("formula", "first"), ik14=("ik14", "first"),
                                             n_spec=("row", "size"), n_libs=("lib", "nunique"),
                                             has_enveda=("is_env", "max"), has_public=("is_pub", "max"))
    train["has_train"] = np.int8(1)
    parts = [train]
    if extra is not None and len(extra):
        e = extra[~extra["metric_key"].isin(train.index)].drop_duplicates("metric_key")
        if "inchikey14" in e.columns:  # дубликаты по стандартному InChIKey14 (PubChem ↔ train/COCONUT) — первый
            ik = e["inchikey14"].astype(object)
            dup = ik.isin(set(train["ik14"])) | (ik.notna() & ik.duplicated())
            e = e[~dup.to_numpy()]
        parts.append(pd.DataFrame({"smiles": e["smiles"].to_numpy(), "formula": e["formula"].to_numpy(),
                                   "ik14": (e["inchikey14"] if "inchikey14" in e.columns else pd.Series(None, index=e.index)).to_numpy(),
                                   "n_spec": 0, "n_libs": 0, "has_enveda": np.int8(0), "has_public": np.int8(0),
                                   "has_train": np.int8(0)}, index=pd.Index(e["metric_key"].to_numpy(), name="key")))
    pool = pd.concat(parts)
    canon = {f: canonical_formula(f) for f in pool["formula"].unique()}
    pool["formula"] = pool["formula"].map(canon)
    fm = {f: formula_mass(f) for f in pool["formula"].unique()}
    pool["mass"] = pool["formula"].map(fm).to_numpy(np.float64)
    meta_cols = ["in_coconut", "np_likeness", "pmid", "is_lit"]
    if struct_meta is not None:
        pool = pool.join(struct_meta[[c for c in meta_cols if c in struct_meta.columns]], how="left")
    for c in meta_cols:
        if c not in pool.columns:
            pool[c] = np.nan
    for c in ("in_coconut", "is_lit"):
        pool[c] = pool[c].fillna(0).astype(np.int8)
    pool["pmid_log"] = np.log1p(pool["pmid"].fillna(0).to_numpy(np.float64))
    crc = np.fromiter((zlib.crc32(str(k).encode()) for k in pool.index), np.int64, len(pool))
    order = np.lexsort((crc, pool["mass"].to_numpy()))
    pool = pool.iloc[order]

    # строки библиотеки по кандидатам: только с непустым спектром, до MAX_SPEC_PER_CAND с наибольшим числом пиков
    pos = pd.Series(np.arange(len(pool)), index=pool.index)
    nonempty = np.diff(cache.store.offsets)[r["row"].to_numpy()] > 0
    rr = r[nonempty].assign(cand=lambda d: pos.reindex(d["key"].to_numpy()).to_numpy())
    rr = rr.sort_values(["cand", "npk"], ascending=[True, False], kind="stable")
    rr = rr[rr.groupby("cand").cumcount() < MAX_SPEC_PER_CAND]
    counts = np.bincount(rr["cand"].to_numpy(), minlength=len(pool))
    row_off = np.concatenate([[0], np.cumsum(counts)])
    prior = pool[["n_spec", "n_libs", "has_enveda", "has_public", "has_train", "in_coconut", "np_likeness",
                  "pmid_log", "is_lit"]].reset_index(drop=True)
    return Pool(pool.index.to_numpy(), pool["smiles"].to_numpy(), pool["formula"].to_numpy(),
                pool["mass"].to_numpy(), pool["ik14"].astype(object).to_numpy(), prior, row_off,
                rr["row"].to_numpy(np.int64))


# ---------------- подформулы ----------------

@lru_cache(maxsize=4096)
def _heavy_combos(formula: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Все подформулы по тяжёлым атомам: (масса, «RDBE без H» = C + 1 + N/2 − X/2 + ...) и макс. число H."""
    c = formula_counts(formula)
    h_max = c.pop("H", 0)
    elems = sorted(c)
    grids = np.indices([c[e] + 1 for e in elems]).reshape(len(elems), -1) if elems else np.zeros((0, 1), int)
    mass = sum(grids[i] * MONOISOTOPIC[e] for i, e in enumerate(elems)) if elems else np.zeros(1)
    n_c = grids[elems.index("C")] if "C" in elems else 0
    n_n = grids[elems.index("N")] if "N" in elems else 0
    n_x = sum(grids[elems.index(e)] for e in HALOGENS if e in elems) if elems else 0
    rdbe0 = n_c + 1 + (n_n - n_x) / 2.0
    keep = mass > 0
    return np.asarray(mass, float)[keep], np.asarray(rdbe0 + 0 * mass, float)[keep], h_max


def subformula_explained(formula: str, mz: np.ndarray, inten: np.ndarray, polarity) -> tuple[float, float]:
    """Доля интенсивности и доля пиков, объяснимых подформулой формулы кандидата
    (ионы [f+H]+ / f+• для положительной моды, [f−H]− / f−• для отрицательной).
    polarity — ±1 для всех пиков или массив по пикам (молекула снята в обеих полярностях)."""
    if len(mz) == 0:
        return np.nan, np.nan
    heavy, rdbe0, h_max = _heavy_combos(formula)
    hm = MONOISOTOPIC["H"]
    pol = np.broadcast_to(np.asarray(polarity), np.shape(mz))
    explained = np.zeros(len(mz), bool)
    for sign in (1, -1):
        sel = pol == sign
        if not sel.any():
            continue
        m = mz[sel]
        ex = np.zeros(len(m), bool)
        for adj in ((PROTON, -ELECTRON) if sign > 0 else (-PROTON, ELECTRON)):
            nm = (m - adj)[:, None]                            # peaks × combos
            h = np.rint((nm - heavy[None, :]) / hm)
            tol = np.maximum(SUBF_TOL_DA, m[:, None] * SUBF_TOL_PPM * 1e-6)
            ok = (h >= 0) & (h <= h_max + 1) & (np.abs(nm - heavy[None, :] - h * hm) <= tol) & (rdbe0[None, :] - h / 2 >= -0.5)
            ex |= ok.any(axis=1)
        explained[sel] = ex
    return float(inten[explained].sum() / inten.sum()), float(explained.mean())


# ---------------- запросы ----------------

@dataclass
class Query:
    mol: str
    target: float
    polarity: int
    specs: list          # [(bins, w)] обработанные спектры (без None)
    spec_pmz: np.ndarray
    spec_codes: np.ndarray   # [n_spec, 3]: коды аддукта, энергии, прибора
    raw_mz: np.ndarray       # топ-пики всех спектров для подформул
    raw_int: np.ndarray
    spec_pol: np.ndarray     # ±1 по спектрам
    raw_pol: np.ndarray      # ±1 по пикам raw_mz


def spectrum_polarity(adduct) -> int:
    return -1 if str(adduct).strip().endswith("-") else 1


def query_neutral_masses(g: pd.DataFrame) -> list[float]:
    """Нейтральные массы спектров запроса (аддукт → масса, поправка timsTOF), без NaN."""
    nm = []
    for p, a, ins in zip(g[io.C_PMZ], g[io.C_ADDUCT], g[io.C_INSTR] if io.C_INSTR in g.columns else [None] * len(g)):
        x = neutral_mass(p, a, None)
        if ins == "timsTOF":  # систематический сдвиг прибора (TIMSTOF_PPM_ADDUCT / TIMSTOF_PPM)
            x /= 1 + TIMSTOF_PPM_ADDUCT.get(str(a).strip(), TIMSTOF_PPM[spectrum_polarity(a)]) * 1e-6
        nm.append(x)
    return [x for x in nm if not np.isnan(x)]


def raw_peaks(mz: np.ndarray, it: np.ndarray, pmz: float, params: BaselineParams) -> tuple[np.ndarray, np.ndarray]:
    """Топ-SUBF_TOP_PEAKS пиков спектра ниже прекурсора, интенсивность нормирована на сумму (подформулы, фрагменты)."""
    keep = mz < pmz - params.precursor_margin
    m, i = mz[keep], it[keep]
    top = np.argsort(i)[-SUBF_TOP_PEAKS:]
    return m[top], i[top] / max(i[top].sum(), 1e-12)


def query_raw_peaks(g: pd.DataFrame, params: BaselineParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Пики всех спектров запроса, как raw_mz/raw_int/raw_pol в make_query (спектры с пустой предобработкой — мимо)."""
    mzs, its, pols = [], [], []
    for _, row in g.iterrows():
        mz, it = np.asarray(row[io.C_MZ], float), np.asarray(row[io.C_INT], float)
        if prep_spectrum(mz, it, row[io.C_PMZ], params) is None:
            continue
        m, i = raw_peaks(mz, it, row[io.C_PMZ], params)
        mzs.append(m); its.append(i)
        pols.append(np.full(len(m), spectrum_polarity(row[io.C_ADDUCT]), np.int8))
    if not mzs:
        return np.zeros(0), np.zeros(0), np.zeros(0, np.int8)
    return np.concatenate(mzs), np.concatenate(its), np.concatenate(pols)


def make_query(mol: str, g: pd.DataFrame, meta: RowMeta, params: BaselineParams) -> Query | None:
    nm = query_neutral_masses(g)
    if not nm:
        return None
    specs, pmzs, codes, raw_mz, raw_int, spec_pol, raw_pol = [], [], [], [], [], [], []
    for _, row in g.iterrows():
        mz = np.asarray(row[io.C_MZ], float)
        it = np.asarray(row[io.C_INT], float)
        s = prep_spectrum(mz, it, row[io.C_PMZ], params)
        if s is None:
            continue
        specs.append(s)
        pmzs.append(row[io.C_PMZ])
        codes.append((meta.code("adduct", row[io.C_ADDUCT]), meta.code("ce", row.get(io.C_CE)),
                      meta.code("instr", row.get(io.C_INSTR))))
        m, i = raw_peaks(mz, it, row[io.C_PMZ], params)
        raw_mz.append(m)
        raw_int.append(i)
        sp = spectrum_polarity(row[io.C_ADDUCT])
        spec_pol.append(sp)
        raw_pol.append(np.full(len(m), sp, np.int8))
    pols = np.array(spec_pol, np.int8) if spec_pol else np.array([spectrum_polarity(g[io.C_ADDUCT].iloc[0])], np.int8)
    polarity = -1 if (pols < 0).mean() > 0.5 else 1   # преобладающая полярность
    return Query(mol, float(np.median(nm)), polarity, specs, np.array(pmzs, float),
                 np.array(codes, np.int32).reshape(-1, 3),
                 np.concatenate(raw_mz) if raw_mz else np.zeros(0),
                 np.concatenate(raw_int) if raw_int else np.zeros(0),
                 np.array(spec_pol, np.int8), np.concatenate(raw_pol) if raw_pol else np.zeros(0, np.int8))


# ---------------- признаки ----------------

A_FEATURES = ["cos_max", "cos_mean", "ent_max", "ent_mean", "nl_max", "fq_max", "nmatch_max",
              "cos_same_adduct", "cos_same_ce", "cos_same_instr", "n_qhit"]


def _library_features(q: Query, pool: Pool, cands: np.ndarray, cache: RowCache, meta: RowMeta,
                      bw: float, dense: np.ndarray) -> dict[str, np.ndarray]:
    n = len(cands)
    out = {f: np.full(n, np.nan) for f in A_FEATURES}
    lo, hi = pool.row_off[cands], pool.row_off[cands + 1]
    nrows = hi - lo
    if nrows.sum() == 0 or not q.specs:
        return out
    rows = np.concatenate([pool.row_ids[a:b] for a, b in zip(lo, hi)])
    row_cand = np.repeat(np.arange(n), nrows)
    offs = cache.store.offsets
    st, ln = offs[rows], offs[rows + 1] - offs[rows]
    seg = np.repeat(np.arange(len(rows)), ln)
    pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(st, ln)
    lb = np.asarray(cache.store.bins[pos])
    lw = np.asarray(cache.store.weights[pos])
    l_nl = np.rint(meta.pmz[rows] / bw).astype(np.int64)[seg] - lb
    valid_b = lb < MAX_BIN
    valid_nl = (l_nl > 0) & (l_nl < MAX_BIN)
    nr = len(rows)
    S = len(q.specs)
    cos = np.zeros((S, nr)); ent = np.zeros((S, nr)); nl = np.zeros((S, nr)); fq = np.zeros((S, nr)); nmt = np.zeros((S, nr))
    for s, (qb, qw) in enumerate(q.specs):
        qb = qb[qb < MAX_BIN]
        qw = qw[: len(qb)]
        dense[qb] = qw
        qv = np.where(valid_b, dense[np.where(valid_b, lb, 0)], 0.0)
        dense[qb] = 0.0
        m = qv > 0
        a, b_ = qv[m], lw[m]
        p, r2 = a * a, b_ * b_
        cos[s] = np.bincount(seg[m], weights=a * b_, minlength=nr)
        h = (p + r2) * np.log(p + r2) - p * np.log(p) - r2 * np.log(np.maximum(r2, 1e-300))
        ent[s] = np.bincount(seg[m], weights=h, minlength=nr) / LN2x2
        fq[s] = np.bincount(seg[m], weights=p, minlength=nr)
        nmt[s] = np.bincount(seg[m], minlength=nr)
        q_nl = np.rint(q.spec_pmz[s] / bw).astype(np.int64) - qb
        okq = (q_nl > 0) & (q_nl < MAX_BIN)
        dense[q_nl[okq]] = qw[okq]
        qv2 = np.where(valid_nl, dense[np.where(valid_nl, l_nl, 0)], 0.0)
        dense[q_nl[okq]] = 0.0
        m2 = qv2 > 0
        nl[s] = np.bincount(seg[m2], weights=qv2[m2] * lw[m2], minlength=nr)

    def per_cand_max(vals: np.ndarray) -> np.ndarray:  # vals: [nr] → [n]
        res = np.full(n, -np.inf)
        np.maximum.at(res, row_cand, vals)
        res[nrows == 0] = np.nan
        return res

    has = nrows > 0
    out["cos_max"] = per_cand_max(cos.max(0))
    out["ent_max"] = per_cand_max(ent.max(0))
    out["nl_max"] = per_cand_max(nl.max(0))
    out["fq_max"] = per_cand_max(fq.max(0))
    out["nmatch_max"] = per_cand_max(nmt.max(0))
    best_cos = np.stack([per_cand_max(cos[s]) for s in range(S)])      # [S, n]
    best_ent = np.stack([per_cand_max(ent[s]) for s in range(S)])
    out["cos_mean"] = np.where(has, best_cos.mean(0), np.nan)
    out["ent_mean"] = np.where(has, best_ent.mean(0), np.nan)
    out["n_qhit"] = np.where(has, (best_cos >= 0.7).sum(0), np.nan)
    for name, col in (("cos_same_adduct", meta.adduct), ("cos_same_ce", meta.ce), ("cos_same_instr", meta.instr)):
        same = (col[rows][None, :] == q.spec_codes[:, [("adduct", "ce", "instr").index(name.split("_")[-1])]])
        v = np.where(same, cos, -np.inf).max(0)
        res = per_cand_max(v)
        res[~np.isfinite(res)] = np.nan
        out[name] = res
    return out


def query_features(q: Query, pool: Pool, cache: RowCache, meta: RowMeta, params: BaselineParams,
                   dense: np.ndarray, true_key: str | None = None, analog=None,
                   true_ik14: set | None = None) -> pd.DataFrame | None:
    tol = q.target * WINDOW_PPM * 1e-6
    lo, hi = np.searchsorted(pool.mass, [q.target - tol, q.target + tol])
    if hi <= lo:
        return None
    cands = np.arange(lo, hi)
    f = pd.DataFrame({"molecule_id": q.mol, "cand_key": pool.keys[cands], "cand_smiles": pool.smiles[cands]})
    ppm = (pool.mass[cands] - q.target) / q.target * 1e6
    f["ppm"], f["abs_ppm"] = ppm, np.abs(ppm)
    lib = _library_features(q, pool, cands, cache, meta, params.bin_width, dense)
    for k, v in lib.items():
        f[k] = v
    if analog is not None:
        from casmi.analogs import analog_features
        for k, v in analog_features(q.specs, cands, analog, q.spec_pol).items():
            f[k] = v
    formulas = pool.formula[cands]
    uniq, inv = np.unique(formulas, return_inverse=True)
    sub = np.array([subformula_explained(fm, q.raw_mz, q.raw_int, q.raw_pol) for fm in uniq]).reshape(-1, 2)
    f["subf_int"], f["subf_npk"] = sub[inv, 0], sub[inv, 1]
    f["n_isomers"] = np.bincount(inv)[inv]
    f["_form"] = inv   # служебная (не признак): группа формулы внутри запроса
    comp = [formula_counts(fm) for fm in uniq]
    for el in ("C", "H", "N", "O", "S", "P"):
        f[f"n_{el}"] = np.array([c.get(el, 0) for c in comp])[inv]
    f["n_hal"] = np.array([sum(c.get(e, 0) for e in HALOGENS) for c in comp])[inv]
    f["dbe"] = f["n_C"] - (f["n_H"] + f["n_hal"]) / 2 + f["n_N"] / 2 + 1
    for c in pool.prior.columns:
        f[c] = pool.prior[c].to_numpy()[cands]
    # контекст запроса и относительные признаки
    f["q_nspec"], f["q_polarity"], f["q_mass"], f["q_ncand"] = len(q.specs), q.polarity, q.target, len(cands)
    f["q_frac_neg"] = float((q.spec_pol < 0).mean()) if len(q.spec_pol) else float(q.polarity < 0)
    f["form_share"] = f["n_isomers"] / len(cands)
    f["pubchem_only"] = ((f["has_train"] == 0) & (f["in_coconut"] == 0)).astype(np.int8)
    for col in ("cos_max", "ent_max", "cos_mean", "subf_int", "pmid_log"):
        v = f[col].to_numpy()
        best = np.nanmax(v) if np.isfinite(v).any() else np.nan
        f[f"q_best_{col}"] = best
        f[f"{col}_gap"] = v - best
        f[f"{col}_rank"] = pd.Series(v).rank(ascending=False, method="min").to_numpy()
    # решение принимается среди изомеров одной формулы: ранги/отставания внутри формулы и z-оценки в запросе
    for col in ("an_ws", "an_tmax", "an_wmean", "cos_max", "pmid_log"):
        if col not in f.columns:
            continue
        v = f[col]
        g_f = v.groupby(inv)
        f[f"{col}_frank"] = g_f.rank(ascending=False, method="min").to_numpy()
        f[f"{col}_fgap"] = (v - g_f.transform("max")).to_numpy()
        sd = v.std()
        f[f"{col}_z"] = ((v - v.mean()) / (sd + 1e-6)).to_numpy() if np.isfinite(sd) else np.nan
    if true_key is not None:
        lab = f["cand_key"].to_numpy() == true_key
        if true_ik14:
            lab |= np.isin(pool.ik14[cands].astype(str), list(true_ik14))
        f["label"] = lab.astype(np.int8)
    return f


# ---------------- пакетный расчёт ----------------

_CTX: dict = {}


def _featurize_group(item):
    mol, g = item
    c = _CTX
    q = make_query(mol, g, c["meta"], c["params"])
    if q is None:
        return None
    true_key = g["metric_key"].iloc[0] if "metric_key" in g.columns else None
    true_ik14 = c["true_ik14"].get(true_key) if c.get("true_ik14") is not None and true_key is not None else None
    return query_features(q, c["pool"], c["cache"], c["meta"], c["params"], c["dense"], true_key, c.get("analog"),
                          true_ik14)


def featurize(queries: pd.DataFrame, pool: Pool, cache: RowCache, meta: RowMeta,
              params: BaselineParams = BaselineParams(), n_jobs: int = 1, analog=None,
              true_ik14: dict | None = None) -> pd.DataFrame:
    """Признаки для всех молекул queries (колонки как в test.parquet; metric_key → метка label).

    analog: casmi.analogs.AnalogContext, подготовленный под этот пул и маску (for_pool) — группа B.
    """
    groups = list(queries.groupby(io.C_MOL, sort=True))
    _CTX.update(pool=pool, cache=cache, meta=meta, params=params, dense=np.zeros(MAX_BIN), analog=analog,
                true_ik14=true_ik14)
    try:
        if n_jobs <= 1:
            parts = [_featurize_group(it) for it in groups]
        else:
            with mp.get_context("fork").Pool(n_jobs) as p:
                parts = p.map(_featurize_group, groups, chunksize=8)
    finally:
        _CTX.clear()
    parts = [p for p in parts if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


FEATURES_EXCLUDE = {"molecule_id", "cand_key", "cand_smiles", "label"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURES_EXCLUDE and not c.startswith("_")]


def structure_meta(structures: pd.DataFrame, coconut: pd.DataFrame | None, lit: pd.DataFrame | None,
                   pmid_by_ik14: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    """Метаданные структур (не зависят от маски) и внешний пул — одинаково для обучения и Kaggle-инференса.

    structures: metric_key, inchikey14 (train); coconut: metric_key, inchikey14, smiles, formula, mass, np_likeness;
    lit: литературный слой PubChem (metric_key «PC:<ik14>», inchikey14, smiles, formula, mass, pmid, in_coconut).
    → (struct_meta [in_coconut, np_likeness, pmid, is_lit], внешний пул COCONUT ∪ lit без дублей COCONUT,
       {ключ метрики → множество стандартных InChIKey14} для меток).
    """
    pm = pmid_by_ik14 if pmid_by_ik14 is not None else pd.Series(dtype=float)
    parts = [pd.DataFrame({"pmid": structures.assign(pmid=structures["inchikey14"].map(pm))
                           .groupby("metric_key")["pmid"].max()})]
    ext_parts = []
    if coconut is not None:
        parts.append(pd.DataFrame({"in_coconut": 1, "np_likeness": coconut["np_likeness"].to_numpy(),
                                   "pmid": coconut["inchikey14"].map(pm).to_numpy()},
                                  index=coconut["metric_key"].to_numpy()))
        ext_parts.append(coconut)
    if lit is not None:
        parts.append(pd.DataFrame({"pmid": lit["pmid"].to_numpy(), "is_lit": 1}, index=lit["metric_key"].to_numpy()))
        ext_parts.append(lit.loc[lit["in_coconut"] == 0, ["metric_key", "inchikey14", "smiles", "formula", "mass"]])
    meta = pd.concat(parts)
    for c in ("in_coconut", "np_likeness", "pmid", "is_lit"):  # без COCONUT/PubChem колонок может не быть
        if c not in meta.columns:
            meta[c] = np.nan
    meta = meta.groupby(level=0).agg({"in_coconut": "max", "np_likeness": "first", "pmid": "max", "is_lit": "max"})
    meta["is_lit"] = meta["is_lit"].fillna(0).where(meta["pmid"].fillna(0) < 1, 1)
    external = pd.concat(ext_parts, ignore_index=True) if ext_parts else None
    true_ik14 = structures.groupby("metric_key")["inchikey14"].agg(set).to_dict()
    return meta, external, true_ik14

