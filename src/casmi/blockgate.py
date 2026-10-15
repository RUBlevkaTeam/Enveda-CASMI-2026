"""BlockGate+: калиброванный арбитр лидера блока формулы (docs/isomer-combiner-plan.md, §1–§4).

Блок — кандидаты одной формулы (_form) в окне топ-60 запроса по скору A4R. Лидер L — лучший член блока по A4R
(и на обучении, и на финальном проходе — смысл признаков один). Модель BC-core оценивает p(c — ответ) для членов
блока (топ-12 блока, лидер на местах 1–10 окна); BC-sim доучивается поверх logit p_core на скорах GLACIER.
Гейт (одно правило для всех уровней) меняет не больше одного лидера на блок и только при калиброванном отрыве:
c* = argmax p среди членов на местах 2–5 блока со строкой BC; обмен, если p(c*) − p(L) ≥ δ и p(c*) ≥ τ;
c* встаёт на слот L, члены между ними сдвигаются на следующий слот блока; остальные позиции не меняются.

Уровни (флаги ноутбука — фаза интеграции):
  L1    — apply_ours: OURS-раннер между ltr.predict_ensemble и ltr.rank_top; скоры переставляются между слотами блока;
  L2/L3 — `python -m casmi.blockgate predict`: подпроцесс финального прохода (обходит конфликт имени casmi у форка);
          p из BC-sim, если у молекулы есть GL, иначе из BC-core; ENG и GL — только вето.

Признаки (core_features / sim_features) считаются одной функцией на обучении (qcol = _qid, OOF-скор) и в ноутбуке
(qcol = molecule_id, среднее ансамбля); скор входит только рангом, z внутри окна и дельтами против L. Провенанс и
популярность исключены (EXCLUDED): они действуют только через скор A4R. NaN библиотечных дельт кодирует has_train /
in_coconut — абляция CORE_FEATURES_NANBLIND и модель «только провенанс» (provenance_features) решают это на OOF.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BG_VERSION = "bg1"
TOP_N = 60               # окно запроса по A4R
LEAD_MAX = 10            # блоки с лидером на местах 1–10 окна
MEMBERS = 12             # члены блока — топ-12 по A4R
MIN_MEMBERS = 2
LIB_TAU = 0.9            # библиотечный гард: cos_max(L) ≥ LIB_TAU → блок заморожен (и исключён из обучения)
L1_LEAD_POS = 3          # решения L1 — только для лидеров на местах 1–3
CAND_RANKS = (2, 5)      # c* — среди членов на местах 2–5 блока в текущем порядке
MAX_BLOCKS = 2           # блок 1-го слота и первый блок другой формулы
GL_VETO_MARGIN = 0.02    # вето GL: GL_L > GL_c* + 0.02, когда покрыты оба
TRIP_MIN = 0.10          # предохранитель на прогон: доля смен топ-1 > max(2 × доля на валидации, 10%)
TOP1_REF = 0.05          # доля смен топ-1 на эмуляции валидации, если модель её не хранит
BLOCK_DROPOUT = 0.15     # BC-sim: доля блоков, у которых все GL-признаки — NaN
N_FOLDS = 4              # фолд = crc32(metric_key) % 4, как у A4R / FPNet (casmi.ltr.N_FOLDS)
DELTA_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
TAU_GRID = (0.2, 0.3, 0.4, 0.5, 0.6)
AUDIT_KEYS = ("bc_blocks", "bc_changed", "bc_changed_top1", "bc_veto_eng", "bc_veto_gl", "bc_lib_guard",
              "bc_leader_uncovered", "bc_tripwire", "bc_error")

# ---------------- списки признаков ----------------

A_FEATURES = ["q_lib", "q_nspec", "q_frac_neg", "q_mass", "q_ncand", "has_mh", "n_raw_peaks", "a4r_margin"]
B_FEATURES = ["blk_size", "blk_lead_rank", "blk_share10", "blk_zsd", "n_blocks10"]
DELTA_SRC = ["fp_cos", "fp_ll", "fp_tani", "frag_int", "frag_npk", "frag_w", "cos_max", "cos_mean", "ent_max",
             "nl_max", "an_ws", "an_tmax", "an_wmean", "an_mod", "np_likeness"]
FRANK_SRC = ["fp_cos_frank", "fp_ll_frank", "fp_tani_frank", "frag_w_frank", "frag_int_frank", "cos_max_frank",
             "an_ws_frank", "an_tmax_frank", "an_wmean_frank"]
C_FEATURES = ["is_lead", "r_blk", "dz", "p_soft"] + [f"d_{c}" for c in DELTA_SRC] + FRANK_SRC
D_FEATURES = ["iso_own_int", "iso_uniq_int", "iso_uniq_npk", "iso_lead_plus", "iso_lead_minus", "disc_int", "disc_w",
              "iso_cut1_share", "iso_hshift2_share", "iso_top5_d", "iso_top10_d"]
CORE_FEATURES = A_FEATURES + B_FEATURES + C_FEATURES + D_FEATURES
SIM_FEATURES = ["lp", "dlp", "gl_z", "gl_gap", "gl_rank", "n_gl", "gl_cov", "q_lib", "blk_size"]
# NaN-паттерн как провенанс: cos_max/cos_mean/ent_max/nl_max — NaN ровно у кандидатов без спектров в библиотеке по
# маске (features.per_cand_max, ≈ has_train = 0; в режиме c у ответа — всегда), np_likeness — только у COCONUT
# (≈ in_coconut), cos_max_frank наследует NaN cos_max. LightGBM ведёт NaN своей веткой, то есть дельты d_* с NaN
# у члена — флаг присутствия. Абляция CORE_FEATURES_NANBLIND: без cos_max_frank, дельты db_* — NaN у всего блока,
# если значения нет хоть у одного члена BC (NaN больше не указывает на член). Выбор CORE_FEATURES или
# CORE_FEATURES_NANBLIND — только по OOF вместе с тестом «только провенанс» (§2.4, §6.3), до валидации.
NANBLIND_SRC = ["cos_max", "cos_mean", "ent_max", "nl_max", "np_likeness"]
NANBLIND_FEATURES = [f"db_{c}" for c in NANBLIND_SRC]


def nanblind(feats: list[str]) -> list[str]:
    """Список признаков без NaN-паттерна члена: без cos_max_frank, d_<x> → db_<x> для x из NANBLIND_SRC."""
    rep = {f"d_{c}": f"db_{c}" for c in NANBLIND_SRC}
    return [rep.get(c, c) for c in feats if c != "cos_max_frank"]


CORE_FEATURES_NANBLIND = nanblind(CORE_FEATURES)
# провенанс и популярность (действуют только через s1 = A4R); модель «только провенанс» — тест утечки (§2.4)
PROVENANCE_FEATURES = ["has_train", "pubchem_only", "is_lit", "in_coconut", "n_spec", "has_enveda", "has_public",
                       "n_libs", "pmid_log", "pmid_log_gap", "pmid_log_rank", "pmid_log_frank", "pmid_log_fgap",
                       "pmid_log_z", "q_best_pmid_log", "co_annot", "co_named", "co_trivial", "co_trivial_fshare",
                       "co_n_entries", "co_annot_frank", "co_annot_fgap", "co_n_entries_frank", "co_n_entries_fgap"]
PROV_L_SRC = ["has_train", "pubchem_only", "is_lit", "in_coconut", "n_spec", "pmid_log"]   # их значения у L
# колонки, NaN которых кодирует провенанс: библиотека (has_train), np_likeness (in_coconut), an_* / fp_* (нет
# фингерпринта структуры — покрытие таблиц фингерпринтов зависит от источника)
PROV_NAN_SRC = ["cos_max", "cos_mean", "ent_max", "nl_max", "np_likeness", "an_ws", "fp_cos"]
PROV_NAN_FEATURES = ([f"na_{c}" for c in PROV_NAN_SRC] + [f"na_L_{c}" for c in PROV_NAN_SRC]
                     + ["na_cos_max_frank"])
# модель «только провенанс» (bc-train, тест §2.4): провенанс члена, провенанс L и NaN-паттерн библиотечных колонок
PROV_ONLY_FEATURES = PROVENANCE_FEATURES + [f"L_{c}" for c in PROV_L_SRC] + PROV_NAN_FEATURES
EXCLUDED = set(PROV_ONLY_FEATURES) | {"in_msg", "q_polarity"}
# монотонность (+1 — рост признака не уменьшает p): BC-core — по z A4R и парной фрагментации, BC-sim — по p_core и GL
MONO_CORE = {"dz": 1, "d_fp_cos": 1, "d_fp_ll": 1, "d_frag_int": 1, "d_frag_w": 1, "disc_int": 1, "disc_w": 1,
             "iso_lead_plus": 1, "iso_lead_minus": -1}
MONO_SIM = {"lp": 1, "dlp": 1, "gl_z": 1, "gl_gap": 1}
# запасная модель: conditional logit на ~20 стандартизованных признаках
CLOGIT_FEATURES = ["dz", "p_soft", "r_blk", "d_fp_cos", "d_fp_ll", "d_fp_tani", "d_frag_int", "d_frag_w", "d_frag_npk",
                   "d_cos_max", "d_an_ws", "d_an_tmax", "d_np_likeness", "iso_own_int", "iso_uniq_int", "iso_lead_plus",
                   "iso_lead_minus", "disc_int", "disc_w", "iso_cut1_share", "iso_hshift2_share", "iso_top5_d"]
CLOGIT_FEATURES_NANBLIND = nanblind(CLOGIT_FEATURES)
# входы f для core_features: без SRC_COLUMNS признаки молча NaN (rows.attrs['bc_missing_src']; strict — ошибка);
# без REQUIRED_SRC L1 не применяется (гард cos_max и источники монотонных признаков)
SRC_COLUMNS = list(dict.fromkeys(["cos_max", "q_nspec", "q_frac_neg", "q_mass", "q_ncand"] + DELTA_SRC + FRANK_SRC))
REQUIRED_SRC = ["cos_max", "fp_cos", "fp_ll", "frag_int", "frag_w"]
# колонки train.parquet для bc-build (явный список: load_train_lean отбрасывает _form и строки); для модели
# «только провенанс» — ещё PROVENANCE_FEATURES и PROV_NAN_SRC
INPUT_COLUMNS = (["_qid", "_fold", "_pop", "_mode", "label", "molecule_id", "_form", "cand_key", "cand_smiles"]
                 + SRC_COLUMNS)
CORE_PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 300,
               "lambda_l2": 10.0, "feature_fraction": 0.7, "verbose": -1, "num_threads": 4}
SIM_PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 4, "min_data_in_leaf": 200,
              "verbose": -1, "num_threads": 4}
CORE_ROUNDS, SIM_ROUNDS, EARLY_STOP = 800, 300, 50


# ---------------- пики запроса ----------------

class Peaks(tuple):
    """(mz, intensity, polarity) запроса (features.query_raw_peaks) с пометкой поправки на массу электрона."""
    e_shift = False


def shift_electron(peaks: dict, mols) -> dict:
    """Положительные m/z молекул mols сдвигаются на −ELECTRON (строки enveda-180 в train не исправлены, в скрытом
    тесте сдвинуты). Сдвиг применяется ровно один раз: повторный по той же молекуле — ValueError."""
    from casmi.adducts import ELECTRON
    out = dict(peaks)
    for m in mols:
        if m not in out:
            continue
        v = out[m]
        if getattr(v, "e_shift", False):
            raise ValueError(f"двойной сдвиг массы электрона: {m}")
        mz, it, pol = (np.asarray(x) for x in v[:3])
        new = Peaks((np.where(pol > 0, mz - ELECTRON, mz), it, pol))
        new.e_shift = True
        out[m] = new
    return out


def electron_effect(rows: pd.DataFrame, peaks: dict, mols) -> float:
    """Доля пар (пик, член блока) запросов mols, у которых статус «объяснён» (explain_mask) меняется от сдвига
    положительных m/z на −ELECTRON (§2.4: > 1% — bc-build сдвигает пики E)."""
    from casmi.fragments import explain_mask
    shifted = shift_electron({m: peaks[m] for m in mols if m in peaks}, mols)
    n = changed = 0
    for m, smi in rows.loc[rows["molecule_id"].isin(set(shifted)), ["molecule_id", "cand_smiles"]].drop_duplicates()\
            .itertuples(index=False):
        a = explain_mask(smi, *peaks[m][:3])
        b = explain_mask(smi, *shifted[m][:3])
        if a is None or b is None:
            continue
        n += len(a[0])
        changed += int(((a[0] > 0) != (b[0] > 0)).sum())
    return changed / n if n else 0.0


def has_mh_map(queries: pd.DataFrame) -> dict:
    """{molecule_id → 1, если у запроса есть спектр [M+H]+ (GLACIER работает только на них), иначе 0}."""
    from casmi import io
    has = queries[io.C_ADDUCT].astype(str).str.strip().eq("[M+H]+").groupby(queries[io.C_MOL].to_numpy()).any()
    return {m: int(v) for m, v in has.items()}


def ik14(smiles) -> list:
    """Связность кандидата: RDKit MolToInchiKey[:14] (None, если SMILES не разобран) — ключ сопоставления окон,
    GL и ENG форка с нашими строками BC (--id-col cand_ik14) независимо от записи SMILES."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cache: dict = {}
    out = []
    for s in smiles:
        if s not in cache:
            mol = Chem.MolFromSmiles(str(s)) if isinstance(s, str) and s else None
            key = Chem.MolToInchiKey(mol)[:14] if mol is not None else ""
            cache[s] = key or None
        out.append(cache[s])
    return out


# ---------------- блоки и признаки ----------------

def _col(f: pd.DataFrame, c: str, pos: np.ndarray) -> np.ndarray:
    return f[c].to_numpy(np.float64)[pos] if c in f.columns else np.full(len(pos), np.nan)


def _lead_values(codes: np.ndarray, is_lead: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Значение лидера блока для каждой строки (NaN, если у блока нет строки лидера)."""
    lv = np.full(codes.max() + 1 if len(codes) else 0, np.nan)
    lv[codes[is_lead]] = x[is_lead]
    return lv[codes]


def select_blocks(f: pd.DataFrame, score, qcol: str = "molecule_id", *, top_n: int = TOP_N, lead_max: int = LEAD_MAX,
                  members: int = MEMBERS, lib_tau: float = LIB_TAU) -> pd.DataFrame:
    """Окно топ-top_n запроса по скору (порядок и ничьи — как в ltr.rank_top: скор по убыванию, затем порядок строк)
    и блоки BC. → кадр окна в порядке (запрос, место): _row (позиция строки в f), _q, molecule_id, _wrank, _form,
    _s (скор), _cos_max, _bk (блок окна, уникален по кадру), r_blk, blk_size (членов в окне), blk_lead_rank,
    _blk (= _bk у отобранных блоков, иначе −1), _sel (строка BC: член топ-members отобранного блока), _guard (блок
    заморожен гардом), label если есть.
    Отбор: лидер на местах 1–lead_max, ≥ 2 членов, cos_max лидера < lib_tau (иначе блок заморожен —
    attrs['n_lib_guard'])."""
    n = len(f)
    s = np.asarray(score, np.float64)
    qv = f[qcol].to_numpy()
    qc = pd.factorize(qv)[0]
    order = np.lexsort((np.arange(n), -s, qc))
    qo = qc[order]
    new = np.r_[True, qo[1:] != qo[:-1]] if n else np.zeros(0, bool)
    wrank = np.arange(n) - np.maximum.accumulate(np.where(new, np.arange(n), 0)) + 1
    keep = wrank <= top_n
    w = order[keep]
    win = pd.DataFrame({"_row": w, "_q": qv[w], "molecule_id": f["molecule_id"].to_numpy()[w], "_wrank": wrank[keep],
                        "_form": f["_form"].to_numpy()[w], "_s": s[w], "_cos_max": _col(f, "cos_max", w)})
    if "label" in f.columns:
        win["label"] = f["label"].to_numpy()[w]
    bk = pd.DataFrame({"q": qc[w], "f": win["_form"].to_numpy()}).groupby(["q", "f"], sort=False).ngroup().to_numpy()
    r_blk = pd.Series(bk).groupby(bk).cumcount().to_numpy() + 1
    size = np.bincount(bk)[bk] if len(bk) else np.zeros(0, int)
    first = r_blk == 1
    lead_rank = _lead_values(bk, first, win["_wrank"].to_numpy(np.float64)).astype(np.int64) if len(bk) else size
    lead_cos = _lead_values(bk, first, win["_cos_max"].to_numpy())
    ok = (lead_rank <= lead_max) & (size >= MIN_MEMBERS)
    guard = ok & (np.nan_to_num(lead_cos, nan=-np.inf) >= lib_tau)
    win["_bk"], win["r_blk"], win["blk_size"], win["blk_lead_rank"] = bk, r_blk, size, lead_rank
    win["_blk"] = np.where(ok & ~guard, bk, -1)
    win["_sel"] = ok & ~guard & (r_blk <= members)
    win["_guard"] = guard
    win.attrs["n_lib_guard"] = int((guard & first).sum())
    return win


def core_features(f: pd.DataFrame, score, peaks: dict, qcol: str = "molecule_id", has_mh: dict | None = None, *,
                  n_jobs: int = 1, win: pd.DataFrame | None = None, strict: bool = False) -> pd.DataFrame:
    """Строки BC (члены отобранных блоков) с признаками CORE_FEATURES (и NANBLIND_FEATURES для абляции) — одна
    функция для обучения (qcol = _qid, OOF-скор) и ноутбука (qcol = molecule_id, среднее ансамбля).
    f — кадр после featurize + fp + prior + frag (нужны molecule_id, cand_smiles, _form; cand_key — желательно);
    peaks: {molecule_id → (mz, intensity, polarity)} (features.query_raw_peaks); has_mh: {molecule_id → 0/1}.
    Колонки SRC_COLUMNS, которых нет в f, дают NaN-признаки: их список — rows.attrs['bc_missing_src'];
    strict=True (bc-build) — ValueError.
    Порядок строк: запрос, блок по месту лидера, член по месту в блоке."""
    base = [c for c in ("molecule_id", "cand_smiles", "_form", qcol) if c not in f.columns]
    if base:
        raise ValueError(f"core_features: в кадре нет колонок {base}")
    missing = [c for c in SRC_COLUMNS if c not in f.columns]
    if strict and missing:
        raise ValueError(f"core_features: в кадре нет источников признаков {missing}")
    if win is None:
        win = select_blocks(f, score, qcol)
    s = win["_s"].to_numpy()
    gq = win.groupby("_q", sort=False)
    mu = gq["_s"].transform("mean").to_numpy()
    sd = np.sqrt(pd.Series((s - mu) ** 2).groupby(win["_q"].to_numpy(), sort=False).transform("mean").to_numpy())
    z = (s - mu) / (sd + 1e-9)                                       # z скора внутри окна запроса
    wr = win["_wrank"].to_numpy()
    q_all = win["_q"].to_numpy()
    z1 = pd.Series(z[wr == 1], index=q_all[wr == 1])
    z2 = pd.Series(z[wr == 2], index=q_all[wr == 2])
    margin = (z1 - z2.reindex(z1.index)).reindex(q_all).to_numpy()
    q_lib = gq["_cos_max"].transform("max").to_numpy()
    nwin = gq["_wrank"].transform("size").to_numpy()
    bk = win["_bk"].to_numpy()
    t10 = wr <= 10
    share10 = np.bincount(bk[t10], minlength=bk.max() + 1 if len(bk) else 0)[bk] / np.minimum(10, nwin)
    nb10 = pd.Series(win["_form"].to_numpy()[t10]).groupby(q_all[t10]).nunique().reindex(q_all).to_numpy()

    sel = win["_sel"].to_numpy()
    o = np.flatnonzero(sel)
    o = o[np.lexsort((win["r_blk"].to_numpy()[o], bk[o]))]           # блоки по порядку первого появления, члены по месту
    rows = win.iloc[o].reset_index(drop=True)
    pos = rows["_row"].to_numpy()
    codes = pd.factorize(rows["_blk"].to_numpy())[0]
    is_lead = rows["r_blk"].to_numpy() == 1
    zr = z[o]
    out = {"a4r_margin": margin[o], "q_lib": q_lib[o]}
    for c in ("q_nspec", "q_frac_neg", "q_mass", "q_ncand"):
        out[c] = _col(f, c, pos)
    mol = rows["molecule_id"].to_numpy()
    out["has_mh"] = np.array([np.nan if has_mh is None or m not in has_mh else float(has_mh[m]) for m in mol])
    out["n_raw_peaks"] = np.array([float(len(peaks[m][0])) if m in peaks else np.nan for m in mol])
    out["blk_share10"], out["n_blocks10"] = share10[o], nb10[o]
    e = np.exp(zr - _lead_values(codes, is_lead, zr))                # лидер — максимум z в блоке
    out["p_soft"] = e / np.bincount(codes, e)[codes]
    cnt = np.bincount(codes)
    zm = np.bincount(codes, zr) / cnt
    out["blk_zsd"] = np.sqrt(np.bincount(codes, (zr - zm[codes]) ** 2) / cnt)[codes]
    out["is_lead"], out["dz"] = is_lead.astype(np.int8), zr - _lead_values(codes, is_lead, zr)
    for c in DELTA_SRC:   # NaN у любого из двух (нет спектров в библиотеке, нет фингерпринта) → NaN без флагов
        x = _col(f, c, pos)
        out[f"d_{c}"] = x - _lead_values(codes, is_lead, x)
        if c in NANBLIND_SRC:   # абляция: NaN у всего блока, если значения нет хоть у одного члена BC
            blk_na = np.bincount(codes, np.isnan(x).astype(np.float64), minlength=len(cnt))[codes] > 0
            out[f"db_{c}"] = np.where(blk_na, np.nan, out[f"d_{c}"])
    for c in FRANK_SRC:
        out[c] = _col(f, c, pos)
    svc = {"cand_key": f["cand_key"].to_numpy()[pos] if "cand_key" in f.columns else np.full(len(pos), None),
           "cand_smiles": f["cand_smiles"].to_numpy()[pos]}
    for c in ("_qid", "_fold", "_pop", "_mode"):
        if c in f.columns:
            svc[c] = f[c].to_numpy()[pos]
    rows = rows.drop(columns=["_sel", "_bk", "_guard"], errors="ignore").assign(**svc)
    rows = pd.concat([rows, pd.DataFrame(out, index=rows.index)], axis=1)
    d = pair_frag(rows, peaks, n_jobs)
    rows = pd.concat([rows, d], axis=1)
    rows["_bg_version"] = BG_VERSION
    rows.attrs = {"bc_missing_src": missing}
    return rows


def provenance_nan_features(rows: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """NaN-паттерн колонок PROV_NAN_SRC (≈ has_train, in_coconut, покрытие фингерпринтами) у члена и у L и
    isna(cos_max_frank) — PROV_NAN_FEATURES (0/1; колонки нет в f — NaN). f — тот же кадр, что у core_features
    (строки BC ссылаются на него позицией _row). Только для модели «только провенанс», не признаки BC."""
    pos = rows["_row"].to_numpy()
    codes = pd.factorize(rows["_blk"].to_numpy())[0]
    is_lead = rows["is_lead"].to_numpy() == 1
    out = {}
    for c in PROV_NAN_SRC + ["cos_max_frank"]:
        na = f[c].isna().to_numpy()[pos].astype(np.float64) if c in f.columns else np.full(len(pos), np.nan)
        out[f"na_{c}"] = na
        if c in PROV_NAN_SRC:
            out[f"na_L_{c}"] = _lead_values(codes, is_lead, na)
    return pd.DataFrame(out, index=rows.index)[PROV_NAN_FEATURES]


def provenance_features(rows: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Признаки модели «только провенанс» (PROV_ONLY_FEATURES, тест утечки §2.4): провенанс и популярность члена,
    провенанс L (PROV_L_SRC → L_<x>) и provenance_nan_features."""
    pos = rows["_row"].to_numpy()
    codes = pd.factorize(rows["_blk"].to_numpy())[0]
    is_lead = rows["is_lead"].to_numpy() == 1
    out = {c: _col(f, c, pos) for c in PROVENANCE_FEATURES}
    for c in PROV_L_SRC:
        out[f"L_{c}"] = _lead_values(codes, is_lead, out[c])
    return pd.concat([pd.DataFrame(out, index=rows.index), provenance_nan_features(rows, f)], axis=1)


# ---------------- парная фрагментация (группа D) ----------------

def _block_pair(members: list, masks: list, it: np.ndarray, tot: float, top5: np.ndarray, top10: np.ndarray) -> list:
    """Признаки D членов одного блока (лидер первым) по маскам explain_mask."""
    nan = [np.nan] * len(D_FEATURES)
    if tot <= 0 or len(it) == 0:
        return [(p, *nan) for p, _ in members]
    ex = [m[0] > 0 for m in masks if m is not None]
    n_expl = np.sum(ex, axis=0) if ex else np.zeros(len(it))
    lead = masks[0]
    out = []
    for (p, _), m in zip(members, masks):
        if m is None:
            out.append((p, *nan))
            continue
        w, k = m
        e = w > 0
        uniq = e & (n_expl == 1)
        ex_int = it[e].sum()
        v = [(it * e / np.maximum(n_expl, 1)).sum() / tot,             # iso_own_int: делёжка пика между членами блока
             it[uniq].sum() / tot, float(uniq.mean()),                 # iso_uniq_int, iso_uniq_npk
             np.nan, np.nan, np.nan, np.nan,                           # против лидера — ниже
             it[w >= 1].sum() / ex_int if ex_int > 0 else np.nan,      # iso_cut1_share: экономность разрывов
             it[e & (k == 2)].sum() / ex_int if ex_int > 0 else np.nan,  # iso_hshift2_share: перенос двух H
             np.nan, np.nan]
        if lead is not None:
            wl = lead[0]
            el = wl > 0
            v[3] = it[e & ~el].sum() / tot                             # iso_lead_plus: объяснён мной, но не лидером
            v[4] = it[el & ~e].sum() / tot                             # iso_lead_minus: лидером, но не мной
            v[5] = (it * (e.astype(float) - el)).sum() / tot           # disc_int
            v[6] = (it * (w - wl)).sum() / tot                         # disc_w
            v[9] = (e[top5].sum() - el[top5].sum()) / len(top5)       # iso_top5_d: разность покрытия топ-5 пиков
            v[10] = (e[top10].sum() - el[top10].sum()) / len(top10)   # iso_top10_d
        out.append((p, *map(float, v)))
    return out


def _pair_work(item):
    """(молекула, пики, блоки [[(позиция строки, SMILES)], лидер первым]) → [(позиция, признаки D…)]."""
    from casmi.fragments import explain_mask
    _, (mz, it, pol), blocks = item
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    tot = float(it.sum())
    top = np.argsort(-it, kind="stable")
    cache, out = {}, []
    for members in blocks:
        for _, smi in members:
            if smi not in cache:
                cache[smi] = explain_mask(smi, mz, it, pol) if len(mz) else None
        out += _block_pair(members, [cache[smi] for _, smi in members], it, tot, top[:5], top[:10])
    return out


def pair_frag(rows: pd.DataFrame, peaks: dict, n_jobs: int = 1) -> pd.DataFrame:
    """Признаки D (fragments.explain_mask) для строк BC: блоки — _blk, лидер — is_lead/r_blk == 1, пики — по
    molecule_id (у обучающего запроса молекула одна в режимах a и c: маски SMILES считаются один раз)."""
    out = pd.DataFrame(np.nan, index=rows.index, columns=D_FEATURES)
    if not len(rows):
        return out
    mol, blk = rows["molecule_id"].to_numpy(), rows["_blk"].to_numpy()
    smi, rb = rows["cand_smiles"].to_numpy(), rows["r_blk"].to_numpy()
    items: dict = {}
    for i in np.lexsort((rb, blk)):
        m = mol[i]
        if m not in peaks:
            continue
        blocks = items.setdefault(m, {})
        blocks.setdefault(blk[i], []).append((int(i), str(smi[i])))
    work = [(m, tuple(np.asarray(x) for x in peaks[m][:3]), list(b.values())) for m, b in items.items()]
    if n_jobs > 1 and len(work) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(n_jobs) as p:
            res = [x for part in p.map(_pair_work, work, chunksize=4) for x in part]
    else:
        res = [x for it in work for x in _pair_work(it)]
    if res:
        r = np.array(res, np.float64)
        out.iloc[r[:, 0].astype(int), :] = r[:, 1:]
    return out


# ---------------- BC-sim ----------------

def gl_lookup(rows: pd.DataFrame, gl: dict, id_col: str = "cand_smiles") -> np.ndarray:
    """Скор GLACIER строк BC из {molecule_id → {SMILES или ключ → скор}}; нет скора / не число — NaN."""
    out = np.full(len(rows), np.nan)
    for i, (m, a, b) in enumerate(zip(rows["molecule_id"].astype(str), rows[id_col], rows["cand_key"])):
        d = gl.get(m)
        if not d:
            continue
        v = d.get(a, d.get(b))
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        out[i] = v if math.isfinite(v) else np.nan
    return out


def coverage_dropout(gl: np.ndarray, blk: np.ndarray, seed: int = 0, p_block: float = BLOCK_DROPOUT,
                     p_member: float = 0.0) -> np.ndarray:
    """Покрытие GL как на тесте (обучение BC-sim): в доле p_block блоков все скоры → NaN, у доли p_member членов
    (измеряется на дампе Ч-мин --pseudo) — тоже."""
    rng = np.random.default_rng(seed)
    out = np.asarray(gl, np.float64).copy()
    codes, uniq = pd.factorize(np.asarray(blk))
    drop_blk = rng.random(len(uniq)) < p_block
    out[drop_blk[codes]] = np.nan
    out[rng.random(len(out)) < p_member] = np.nan
    return out


def sim_features(rows: pd.DataFrame, p_core, gl) -> pd.DataFrame:
    """Признаки BC-sim (SIM_FEATURES) для строк BC: lp = logit p_core, dlp против лидера A4R; gl_z / gl_rank — только
    среди членов блока со скором GL (у непокрытых NaN, не 0; gl_z — при ≥ 2 покрытых), gl_gap против L (NaN, если
    у L или у члена нет скора), n_gl, gl_cov; q_lib, blk_size — из строк BC."""
    p = np.clip(np.asarray(p_core, np.float64), 1e-6, 1 - 1e-6)
    g = np.asarray(gl, np.float64)
    codes = pd.factorize(rows["_blk"].to_numpy())[0]
    is_lead = rows["is_lead"].to_numpy() == 1
    lp = np.log(p / (1 - p))
    cov = np.isfinite(g)
    gz = np.where(cov, g, 0.0)
    n_gl = np.bincount(codes, cov.astype(float))
    mean = np.bincount(codes, gz) / np.maximum(n_gl, 1)
    sd = np.sqrt(np.bincount(codes, np.where(cov, (g - mean[codes]) ** 2, 0.0)) / np.maximum(n_gl, 1))
    ok = cov & (n_gl[codes] >= 2)
    out = pd.DataFrame({
        "lp": lp, "dlp": lp - _lead_values(codes, is_lead, lp),
        "gl_z": np.where(ok, (g - mean[codes]) / (sd[codes] + 1e-6), np.nan),
        "gl_gap": g - _lead_values(codes, is_lead, g),
        "gl_rank": pd.Series(g).groupby(codes).rank(ascending=False, method="min").to_numpy(),
        "n_gl": n_gl[codes], "gl_cov": n_gl[codes] / np.bincount(codes)[codes],
        "q_lib": rows["q_lib"].to_numpy(np.float64), "blk_size": rows["blk_size"].to_numpy(np.float64)},
        index=rows.index)
    return out


# ---------------- правило решения ----------------

def gate(ids, forms, p, *, delta, tau, lib=None, lib_tau=0.9, lead_pos_max=None, max_blocks=2, cand_ranks=(2, 5),
         vetoes=None):
    """Правило решения BlockGate (одно для всех уровней) на упорядоченном окне одной молекулы.

    ids — идентификаторы кандидатов в текущем порядке; forms — их формулы (блок = одна формула); p — {id → p}
    калиброванной модели (только строки BC; кандидаты без p неподвижны); lib — {id → cos_max} (гард);
    lead_pos_max — решения только для лидеров на местах 1..lead_pos_max (L1: 3; None — без ограничения);
    vetoes — {имя → f(L, c*) → True, если источник ставит L выше c*} (только сокращают число обменов).
    Блоки: блок 1-го слота и первый блок другой формулы (max_blocks), не больше одного обмена на блок.
    Формула None / NaN (неизвестна) — отдельный блок из одного кандидата (не объединяется с другими).
    → (order, audit): на месте i окна встаёт ids[order[i]]; audit — счётчики bc_* и решения.
    Самодостаточна (без numpy и констант модуля): исходник можно встроить в ноутбук через inspect.getsource."""
    n = len(ids)
    if len(forms) != n:
        raise ValueError(f"gate: {n} кандидатов, {len(forms)} формул")
    order = list(range(n))
    audit = {k: 0 for k in ("bc_blocks", "bc_changed", "bc_changed_top1", "bc_veto_eng", "bc_veto_gl",
                            "bc_lib_guard", "bc_leader_uncovered", "bc_tripwire", "bc_error")}
    audit["decisions"] = []

    def pv(x):
        v = p.get(x) if p else None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v == v else None

    keys = [fm if fm is not None and fm == fm else ("__nan__", i) for i, fm in enumerate(forms)]
    first = {}
    for i, fm in enumerate(keys):
        first.setdefault(fm, i)
    for fm in sorted(first, key=first.get)[:max_blocks]:
        pos = [i for i in range(n) if keys[i] == fm]
        if len(pos) < 2 or (lead_pos_max is not None and pos[0] >= lead_pos_max):
            continue
        lead = pos[0]
        audit["bc_blocks"] += 1
        L = ids[lead]
        lc = lib.get(L) if lib else None
        if lc is not None and lc == lc and lc >= lib_tau:
            audit["bc_lib_guard"] += 1
            continue
        pl = pv(L)
        if pl is None:
            audit["bc_leader_uncovered"] += 1
            continue
        cands = [i for i in pos[cand_ranks[0] - 1:cand_ranks[1]] if pv(ids[i]) is not None]
        if not cands:
            continue
        c = max(cands, key=lambda i: (pv(ids[i]), -i))
        pc = pv(ids[c])
        dec = {"form": fm, "lead": L, "cand": ids[c], "p_lead": pl, "p_cand": pc, "action": "keep"}
        if pc - pl >= delta and pc >= tau:
            vetoed = [name for name, fn in (vetoes or {}).items() if fn(L, ids[c])]
            if vetoed:
                for name in vetoed:
                    audit[f"bc_veto_{name}"] = audit.get(f"bc_veto_{name}", 0) + 1
                dec["action"] = "veto:" + ",".join(vetoed)
            else:   # перенос по слотам: c* — на слот L, члены со строкой BC между ними — на следующий слот блока
                slots = [i for i in pos if i <= c and (i == lead or pv(ids[i]) is not None)]
                for s, src in zip(slots, [c] + [i for i in slots if i != c]):
                    order[s] = src
                audit["bc_changed"] += 1
                audit["bc_changed_top1"] += int(lead == 0)
                dec["action"] = "swap"
        audit["decisions"].append(dec)
    if sorted(order) != list(range(n)):   # runtime-assert: выход — перестановка окна, иначе откат молекулы
        audit["bc_error"] += 1
        return list(range(n)), audit
    return order, audit


def veto_rank(rank: dict):
    """Вето источника-списка: {id → место}; L выше c* (c* нет в списке, а L есть — тоже выше)."""
    inf = float("inf")
    return lambda L, c: rank.get(L, inf) < rank.get(c, inf)


def veto_gl(gl: dict, margin: float = GL_VETO_MARGIN):
    """Вето GL (L2 с BC-core): GL_L > GL_c* + margin, когда покрыты оба."""
    def fn(L, c):
        a, b = gl.get(L), gl.get(c)
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            return False
        return math.isfinite(a) and math.isfinite(b) and a > b + margin
    return fn


def tripwire(n_top1: int, n_mol: int, top1_ref: float = TOP1_REF) -> bool:
    """Предохранитель на прогон: доля молекул со сменой топ-1 больше max(2 × доля на валидации, 10%)."""
    return n_mol > 0 and n_top1 / n_mol > max(2 * top1_ref, TRIP_MIN)


def _merge_audit(total: dict, a: dict) -> None:
    for k, v in a.items():
        if k != "decisions":
            total[k] = total.get(k, 0) + v


# ---------------- модель ----------------

def feature_matrix(rows: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.column_stack([rows[c].to_numpy(np.float64) if c in rows.columns else np.full(len(rows), np.nan)
                            for c in feats]) if feats else np.zeros((len(rows), 0))


def fit_isotonic(x, y, w=None) -> tuple[np.ndarray, np.ndarray]:
    """Изотоническая регрессия (PAV, неубывающая) → таблица (xs, ys) для np.interp (за краями — крайние значения)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)
    ux, inv = np.unique(x, return_inverse=True)
    sw = np.bincount(inv, w, len(ux))
    sy = np.bincount(inv, w * y, len(ux))
    vals, wts, lo, hi = [], [], [], []
    for i in range(len(ux)):
        v, ww, a = sy[i] / max(sw[i], 1e-300), sw[i], i
        while vals and vals[-1] >= v:
            pv_, pw = vals.pop(), wts.pop()
            v = (pv_ * pw + v * ww) / max(pw + ww, 1e-300)
            ww += pw
            a = lo.pop()
            hi.pop()
        vals.append(v); wts.append(ww); lo.append(a); hi.append(i)
    xs, ys = [], []
    for v, a, b in zip(vals, lo, hi):
        xs += [ux[a]] if a == b else [ux[a], ux[b]]
        ys += [v] if a == b else [v, v]
    return np.array(xs), np.array(ys)


def _softmax_blocks(u: np.ndarray, blk) -> np.ndarray:
    codes = pd.factorize(np.asarray(blk))[0]
    if not len(u):
        return u
    m = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(m, codes, u)
    e = np.exp(u - m[codes])
    return e / np.bincount(codes, e)[codes]


def _standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((X - mean) / std, nan=0.0)


def _fit_clogit_core(Z: np.ndarray, y: np.ndarray, blk: np.ndarray, w: np.ndarray, l2: float) -> np.ndarray:
    """Conditional logit (softmax по блоку) на блоках с ответом: L-BFGS по взвешенной −log-правдоподобию + L2."""
    from scipy.optimize import minimize
    codes = pd.factorize(blk)[0]
    ysum = np.bincount(codes, y)
    keep = ysum[codes] > 0
    Z, y, codes, w = Z[keep], y[keep], pd.factorize(codes[keep])[0], w[keep]
    if not len(Z):
        return np.zeros(Z.shape[1])
    t = y / np.bincount(codes, y)[codes]                                # целевое распределение в блоке
    wb = np.zeros(codes.max() + 1)
    wb[codes] = w
    wr = wb[codes] / wb.sum()

    def fun(beta):
        u = Z @ beta
        m = np.full(codes.max() + 1, -np.inf)
        np.maximum.at(m, codes, u)
        e = np.exp(u - m[codes])
        s = np.bincount(codes, e)
        logp = u - m[codes] - np.log(s[codes])
        loss = -(wr * t * logp).sum() + 0.5 * l2 * beta @ beta
        grad = Z.T @ (wr * (np.exp(logp) - t)) + l2 * beta
        return loss, grad

    return minimize(fun, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x


@dataclass
class BCModel:
    """Модель BlockGate: LightGBM binary (бустеры фолдов × сидов, среднее вероятностей) или conditional logit
    (softmax по блоку), + изотоническая калибровка на OOF. meta: delta, tau, top1_rate_valid, bc (core | sim), …"""
    kind: str
    features: list
    boosters: list = field(default_factory=list)
    clogit: dict | None = None
    iso_x: np.ndarray | None = None
    iso_y: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def raw(self, rows: pd.DataFrame) -> np.ndarray:
        if not len(rows):
            return np.zeros(0)
        X = feature_matrix(rows, self.features)
        if self.kind == "lgb":
            return np.mean([b.predict(X, num_iteration=b.best_iteration or None) for b in self.boosters], axis=0)
        if self.kind == "clogit":
            c = self.clogit
            Z = _standardize(X, np.asarray(c["mean"]), np.asarray(c["std"]))
            return _softmax_blocks(Z @ np.asarray(c["coef"]), rows["_blk"].to_numpy())
        raise ValueError(f"неизвестный вид модели {self.kind}")

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        r = self.raw(rows)
        return np.interp(r, self.iso_x, self.iso_y) if self.iso_x is not None and len(self.iso_x) else r

    def to_dict(self) -> dict:
        return {"bg_version": BG_VERSION, "kind": self.kind, "features": list(self.features),
                "boosters": [b.model_to_string(num_iteration=b.best_iteration or None) for b in self.boosters],
                "clogit": self.clogit,
                "iso_x": None if self.iso_x is None else np.asarray(self.iso_x).tolist(),
                "iso_y": None if self.iso_y is None else np.asarray(self.iso_y).tolist(), "meta": self.meta}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_dict(cls, d: dict) -> "BCModel":
        if d.get("bg_version") != BG_VERSION:
            raise ValueError(f"модель BC версии {d.get('bg_version')}, код считает признаки {BG_VERSION}")
        boosters = []
        if d["kind"] == "lgb":
            import lightgbm as lgb
            boosters = [lgb.Booster(model_str=s) for s in d["boosters"]]
        iso = (lambda v: None if v is None else np.asarray(v, np.float64))
        return cls(d["kind"], d["features"], boosters, d.get("clogit"), iso(d.get("iso_x")), iso(d.get("iso_y")),
                   d.get("meta") or {})

    @classmethod
    def load(cls, path) -> "BCModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def block_weights(rows: pd.DataFrame, qweight) -> np.ndarray:
    """Вес строки = вес запроса (ltr.mixture_weights) / число блоков запроса."""
    nb = rows.groupby("_q", sort=False)["_blk"].transform("nunique").to_numpy()
    return np.asarray(qweight, np.float64) / nb


def train_bc(rows: pd.DataFrame, feats: list[str], weight=None, kind: str = "core", seeds=(0, 1, 2),
             params: dict | None = None, n_rounds: int | None = None, verbose: bool = True) -> tuple[BCModel, np.ndarray]:
    """LightGBM binary по фолдам _fold (модель k: обучение на фолдах ≠ k, ранняя остановка на k) × seeds,
    монотонность MONO_CORE / MONO_SIM; изотоника на объединённом OOF (OOF строки фолда k — модели с valid_fold = k).
    → (BCModel, OOF-вероятность до калибровки)."""
    import lightgbm as lgb
    mono = MONO_CORE if kind == "core" else MONO_SIM
    p = {**(CORE_PARAMS if kind == "core" else SIM_PARAMS), **(params or {})}
    p["monotone_constraints"] = [mono.get(c, 0) for c in feats]
    n_rounds = n_rounds or (CORE_ROUNDS if kind == "core" else SIM_ROUNDS)
    X = feature_matrix(rows, feats)
    y = rows["label"].to_numpy(np.float64)
    fold = rows["_fold"].to_numpy()
    w = np.ones(len(rows)) if weight is None else np.asarray(weight, np.float64)
    oof, cnt, boosters = np.zeros(len(rows)), np.zeros(len(rows)), []
    for sd in seeds:
        for k in sorted(set(fold.tolist())):
            tr, va = fold != k, fold == k
            dtr = lgb.Dataset(X[tr], y[tr], weight=w[tr], free_raw_data=False)
            dva = lgb.Dataset(X[va], y[va], weight=w[va], reference=dtr)
            b = lgb.train({**p, "seed": sd, "feature_fraction_seed": sd, "bagging_seed": sd}, dtr, n_rounds,
                          valid_sets=[dva], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            boosters.append(b)
            oof[va] += b.predict(X[va], num_iteration=b.best_iteration or None)
            cnt[va] += 1
            if verbose:
                print(f"  BC-{kind} seed {sd} fold {k}: {b.best_iteration} итераций", flush=True)
    oof = oof / np.maximum(cnt, 1)
    ix, iy = fit_isotonic(oof, y, w)
    meta = {"bc": kind, "seeds": list(seeds), "iterations": [b.best_iteration for b in boosters], "params": p}
    return BCModel("lgb", list(feats), boosters, None, ix, iy, meta), oof


def train_clogit(rows: pd.DataFrame, feats: list[str] = CLOGIT_FEATURES, weight=None,
                 l2_grid=(0.01, 0.1, 1.0, 10.0)) -> tuple[BCModel, np.ndarray]:
    """Запасная модель: conditional logit, L2 — по OOF −log-правдоподобию блоков с ответом; финальная — на всех
    данных; изотоника на OOF. → (BCModel, OOF softmax-вероятность)."""
    X = feature_matrix(rows, feats)
    y = rows["label"].to_numpy(np.float64)
    blk = rows["_blk"].to_numpy()
    fold = rows["_fold"].to_numpy()
    w = np.ones(len(rows)) if weight is None else np.asarray(weight, np.float64)

    def stats(M):
        import warnings
        with warnings.catch_warnings():   # колонка целиком NaN → среднее 0, разброс 1
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(M, axis=0) if len(M) else np.zeros(M.shape[1])
            sd = np.nanstd(M, axis=0) if len(M) else np.ones(M.shape[1])
        return np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 1e-12, np.nan_to_num(sd), 1.0)

    best = None
    for l2 in l2_grid:
        oof = np.zeros(len(rows))
        for k in sorted(set(fold.tolist())):
            tr, va = fold != k, fold == k
            mu, sd = stats(X[tr])
            beta = _fit_clogit_core(_standardize(X[tr], mu, sd), y[tr], blk[tr], w[tr], l2)
            oof[va] = _softmax_blocks(_standardize(X[va], mu, sd) @ beta, blk[va])
        pos = y > 0
        ll = float((w[pos] * np.log(np.clip(oof[pos], 1e-12, 1))).sum())
        if best is None or ll > best[0]:
            best = (ll, l2, oof)
    _, l2, oof = best
    mu, sd = stats(X)
    beta = _fit_clogit_core(_standardize(X, mu, sd), y, blk, w, l2)
    ix, iy = fit_isotonic(oof, y, w)
    cl = {"mean": mu.tolist(), "std": sd.tolist(), "coef": beta.tolist(), "l2": l2}
    return BCModel("clogit", list(feats), [], cl, ix, iy, {"bc": "core", "l2": l2}), oof


# ---------------- эмуляция и выбор порогов (OOF train) ----------------

def crossfit_isotonic(raw, y, fold, w=None) -> np.ndarray:
    """Калибровка OOF без оптимизма in-sample: p строк фолда k — изотоника, обученная на OOF фолдов ≠ k
    (для выбора δ/τ; финальная таблица модели — fit_isotonic на всём OOF)."""
    raw, y, fold = np.asarray(raw, np.float64), np.asarray(y, np.float64), np.asarray(fold)
    w = np.ones(len(raw)) if w is None else np.asarray(w, np.float64)
    out = np.full(len(raw), np.nan)
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        if not tr.any():
            continue
        ix, iy = fit_isotonic(raw[tr], y[tr], w[tr])
        out[va] = np.interp(raw[va], ix, iy)
    return out


def _sim_cache(win: pd.DataFrame, k: int = 25) -> list:
    """Окна запросов для simulate — один раз на сетку: (запрос, ids, формулы, метки, lib, rr до гейта)."""
    rows, forms = win["_row"].to_numpy(), win["_form"].to_numpy()
    lab, cos = win["label"].to_numpy(), win["_cos_max"].to_numpy(np.float64)
    out = []
    for q, ix in win.groupby("_q", sort=False).indices.items():
        ix = np.sort(ix)                                                    # порядок окна (кадр select_blocks)
        ids = rows[ix].tolist()
        lq = lab[ix]
        r0 = np.flatnonzero(lq[:k] > 0)
        out.append((q, ids, forms[ix].tolist(), lq, dict(zip(ids, cos[ix].tolist())),
                    1.0 / (r0[0] + 1) if len(r0) else 0.0))
    return out


def simulate(win: pd.DataFrame | None, p, delta: float, tau: float, *, lead_pos_max: int | None = L1_LEAD_POS,
             k: int = 25, cache: list | None = None) -> pd.DataFrame:
    """Эмуляция L1 на окнах select_blocks (с label): по запросам rr@k до и после гейта, смена топ-1, обмены.
    p — калиброванный p по _row (строки BC; Series или dict); cache — _sim_cache(win) (сетка порогов)."""
    pmap = p.to_dict() if isinstance(p, pd.Series) else p
    out = []
    for q, ids, forms, lab, lib, rr0 in (cache if cache is not None else _sim_cache(win, k)):
        o, a = gate(ids, forms, pmap, delta=delta, tau=tau, lib=lib, lead_pos_max=lead_pos_max)
        r1 = np.flatnonzero(lab[o][:k] > 0)
        out.append((q, rr0, 1.0 / (r1[0] + 1) if len(r1) else 0.0, a["bc_changed_top1"], a["bc_changed"]))
    return pd.DataFrame(out, columns=["_q", "rr0", "rr1", "top1", "swaps"])


def select_thresholds(win: pd.DataFrame, p: pd.Series, qweight: pd.Series | None = None, deltas=DELTA_GRID,
                      taus=TAU_GRID, frac: float = 0.8, lead_pos_max: int | None = L1_LEAD_POS) -> tuple[float, float, pd.DataFrame]:
    """δ, τ по OOF train: самая осторожная точка сетки (меньше всего обменов; при равенстве — больше δ, τ), которая
    даёт ≥ frac максимального взвешенного ΔRR. → (δ, τ, таблица: gain, swaps, top1_rate, fix, brk, precision).
    p лучше кросс-фитный (crossfit_isotonic): изотоника на том же OOF даёт лёгкий оптимизм порогов."""
    cache, pmap = _sim_cache(win), p.to_dict()
    tab = []
    for d in deltas:
        for t in taus:
            r = simulate(None, pmap, d, t, lead_pos_max=lead_pos_max, cache=cache)
            w = np.ones(len(r)) if qweight is None else qweight.reindex(r["_q"]).fillna(0).to_numpy()
            fix = int(((r.rr0 < 1) & (r.rr1 == 1)).sum())
            brk = int(((r.rr0 == 1) & (r.rr1 < 1)).sum())
            tab.append({"delta": d, "tau": t, "gain": float((w * (r.rr1 - r.rr0)).sum() / max(w.sum(), 1e-12)),
                        "swaps": int(r.swaps.sum()), "top1_rate": float(r.top1.mean()) if len(r) else 0.0,
                        "fix": fix, "brk": brk, "precision": fix / (fix + brk) if fix + brk else np.nan})
    tab = pd.DataFrame(tab)
    best = tab["gain"].max()
    ok = tab[tab["gain"] >= frac * best] if best > 0 else tab.iloc[0:0]
    if not len(ok):   # прироста нет — самая осторожная точка сетки (гейт почти выключен)
        return float(max(deltas)), float(max(taus)), tab
    pick = ok.sort_values(["swaps", "delta", "tau"], ascending=[True, False, False]).iloc[0]
    return float(pick["delta"]), float(pick["tau"]), tab


# ---------------- L1: применение в OURS-раннере ----------------

def _write_rows(rows: pd.DataFrame, win: pd.DataFrame, f: pd.DataFrame, path) -> None:
    """ours_bc_rows.parquet: строки BC (bc_row = 1) + остальные строки окна (bc_row = 0, _blk = −1, p_core NaN —
    только cos_max для гарда L2/L3), у всех cand_ik14."""
    lib = win.loc[~win["_sel"].to_numpy()].drop(columns=["_sel", "_bk", "_guard"])
    lp = lib["_row"].to_numpy()
    lib = lib.assign(_blk=-1, is_lead=(lib["r_blk"].to_numpy() == 1).astype(np.int8),
                     cand_key=f["cand_key"].to_numpy()[lp] if "cand_key" in f.columns else None,
                     cand_smiles=f["cand_smiles"].to_numpy()[lp], bc_action="",
                     bc_new_wrank=lib["_wrank"].to_numpy(np.int64), p_core=np.nan, _bg_version=BG_VERSION)
    out = pd.concat([rows.assign(bc_row=np.int8(1)), lib.assign(bc_row=np.int8(0))], ignore_index=True)
    out["cand_ik14"] = ik14(out["cand_smiles"].tolist())
    out.attrs = {}
    out.to_parquet(path)


def apply_ours(f: pd.DataFrame, score, model, peaks: dict, has_mh: dict | None = None, *, rows_out=None,
               audit: dict | None = None, n_jobs: int = 1, apply: bool = True, delta: float | None = None,
               tau: float | None = None, top1_ref: float | None = None, log=print) -> np.ndarray:
    """L1: BC-core меняет лидера блока формулы в списке A4R (между ltr.predict_ensemble и ltr.rank_top).
    Скоры переставляются между слотами блока (z скоров в перестановке BASE остаётся согласованным).
    model — BCModel или путь к BCC.json; нет модели / не та версия / исключение → исходный скор (bc_error).
    Закрыто при неполных входах (исходный скор, bc_error): has_mh не передан, пиков нет, в f нет REQUIRED_SRC;
    недостающие SRC_COLUMNS и доли молекул без пиков / без has_mh — в аудите и в строке лога «BC L1:».
    rows_out — путь ours_bc_rows.parquet для L2/L3 и дампа: строки BC (bc_row = 1: признаки, p_core, решения) и
    остальные строки окна топ-60 (bc_row = 0, _blk = −1, без признаков и p — только карта cos_max для гарда);
    у всех строк cand_ik14 (ik14) для сопоставления с окнами форка (--id-col cand_ik14).
    apply=False — только строки и p, порядок не меняется. Предохранитель на прогон: доля смен топ-1 >
    max(2 × top1_ref, 10%) → гейт выключается целиком (BC TRIPWIRE)."""
    score = np.asarray(score, np.float64)
    aud = audit if audit is not None else {}
    aud.update({k: 0 for k in AUDIT_KEYS})
    t0 = time.time()
    try:
        if model is None or (not isinstance(model, BCModel) and not Path(model).exists()):
            aud["bc_status"] = "no model"
            aud["bc_error"] = 1
            log("BC L1: модели нет — порядок A4R без изменений")
            return score
        m = model if isinstance(model, BCModel) else BCModel.load(model)
        d = m.meta["delta"] if delta is None else delta
        t = m.meta["tau"] if tau is None else tau
        ref = m.meta.get("top1_rate_valid", TOP1_REF) if top1_ref is None else top1_ref
        if has_mh is None:
            raise ValueError("has_mh не передан (blockgate.has_mh_map(test))")
        if not peaks:
            raise ValueError("нет пиков запросов (features.query_raw_peaks)")
        req = [c for c in REQUIRED_SRC if c not in f.columns]
        if req:
            raise ValueError(f"в кадре нет обязательных источников признаков {req}")
        mols = pd.unique(f["molecule_id"])
        n_mol = len(mols)
        aud["bc_no_peaks"] = float(np.mean([mm not in peaks for mm in mols])) if n_mol else 0.0
        aud["bc_no_has_mh"] = float(np.mean([mm not in has_mh for mm in mols])) if n_mol else 0.0
        win = select_blocks(f, score, "molecule_id")
        rows = core_features(f, score, peaks, "molecule_id", has_mh, n_jobs=n_jobs, win=win)
        aud["bc_missing_src"] = list(rows.attrs.get("bc_missing_src", []))
        rows["p_core"] = m.predict(rows)
        pmap = dict(zip(rows["_row"].tolist(), rows["p_core"].tolist()))
        new = score.copy()
        changes, acts = [], {}
        for _, g in win.groupby("_q", sort=False):
            ids = g["_row"].tolist()
            try:
                o, a = gate(ids, g["_form"].tolist(), pmap, delta=d, tau=t,
                            lib=dict(zip(ids, g["_cos_max"].tolist())), lead_pos_max=L1_LEAD_POS)
            except Exception:   # noqa: BLE001 — откат только этой молекулы
                aud["bc_error"] += 1
                continue
            _merge_audit(aud, a)
            for dec in a["decisions"]:
                acts[dec["cand"]] = dec["action"]
                acts.setdefault(dec["lead"], "lead")
            if o != list(range(len(ids))):
                changes.append((np.array(ids), o))
        aud["bc_lib_guard_blocks"] = win.attrs.get("n_lib_guard", 0)   # все блоки (лидер 1–10), снятые гардом
        if apply and changes and tripwire(aud["bc_changed_top1"], n_mol, ref):
            aud["bc_tripwire"] = 1
            log(f"BC TRIPWIRE: смена топ-1 у {aud['bc_changed_top1']} из {n_mol} молекул — гейт L1 выключен")
            changes = []
        new_rank = {}
        if apply:
            for ids, o in changes:
                new[ids[o]] = score[ids]
                real = np.lexsort((ids, -new[ids]))                       # порядок rank_top: скор ↓, затем строка
                if list(real) != list(o):                                 # ничьи скоров: откат молекулы
                    new[ids] = score[ids]
                    aud["bc_error"] += 1
                    continue
                new_rank.update({int(ids[src]): slot + 1 for slot, src in enumerate(o)})
        rows["bc_action"] = rows["_row"].map(acts).fillna("")
        rows["bc_new_wrank"] = rows["_row"].map(new_rank).fillna(rows["_wrank"]).astype(np.int64)
        if rows_out is not None:
            _write_rows(rows, win, f, rows_out)
        aud["bc_status"] = "ok"
        miss = ",".join(aud["bc_missing_src"]) or "-"
        log(f"BC L1: блоков {aud['bc_blocks']}, обменов {aud['bc_changed']}, топ-1 {aud['bc_changed_top1']} из "
            f"{n_mol}, гард {aud['bc_lib_guard']}, лидер без строки {aud['bc_leader_uncovered']}, "
            f"tripwire {aud['bc_tripwire']}, ошибок {aud['bc_error']}; строк BC {len(rows)}; без пиков "
            f"{aud['bc_no_peaks']:.1%}, без has_mh {aud['bc_no_has_mh']:.1%}, нет колонок {miss}; "
            f"{time.time() - t0:.0f}s")
        return new
    except Exception as e:   # noqa: BLE001 — любая ошибка → исходный порядок
        aud["bc_error"] = aud.get("bc_error", 0) + 1
        aud["bc_status"] = f"error: {type(e).__name__}: {e}"
        log(f"BC L1 ERROR (порядок A4R без изменений): {type(e).__name__}: {e}")
        return score


# ---------------- L2/L3: CLI для подпроцесса ноутбука ----------------

def _top1_ref(src: pd.Series, core: BCModel | None, sim: BCModel | None, top1_ref: float | None) -> tuple[float, str]:
    """Опора предохранителя L2/L3: --top1-ref; иначе доля смен топ-1 на эмуляции M2 того же уровня
    (meta['top1_rate_l23'] от bc-eval): BC-sim, если у какой-то молекулы p из него, иначе BC-core; иначе TOP1_REF.
    Доля L1 (top1_rate_valid) сюда не годится — это другой уровень."""
    if top1_ref is not None:
        return float(top1_ref), "cli"
    if sim is not None and (src == "sim").any() and sim.meta.get("top1_rate_l23") is not None:
        return float(sim.meta["top1_rate_l23"]), "sim.meta"
    if core is not None and core.meta.get("top1_rate_l23") is not None:
        return float(core.meta["top1_rate_l23"]), "core.meta"
    return TOP1_REF, "default"


def predict(rows: pd.DataFrame, core: BCModel | None, sim: BCModel | None = None, gl: dict | None = None,
            windows: dict | None = None, eng: list[dict] | None = None, *, id_col: str = "cand_smiles",
            gl_veto: bool = True, delta: float | None = None, tau: float | None = None,
            top1_ref: float | None = None) -> dict:
    """L2/L3 на слитых окнах. rows — ours_bc_rows.parquet (apply_ours: строки BC с bc_row = 1 и p_core, строки
    окна вне BC с bc_row = 0 — только cos_max для гарда); core — BC-core (None — p_core из строк); sim — BC-sim
    (L3: p из него у молекул с GL); gl — {молекула → {id/ключ → скор GL}}; windows — {молекула → {"ids": [...],
    "forms": [...]}} (окно после финального прохода; ids — значения колонки id_col: cand_smiles или cand_ik14);
    eng — списки ENG {молекула → [ids]} (вето). Ошибка в окне молекулы → откат только её (bc_error).
    → {"orders": {молекула → перестановка окна, только изменённые}, "p", "src", "decisions", "audit", "top1_ref"};
    audit: счётчики гейта + bc_win_ids / bc_win_matched (id окон, найденные в строках) и bc_lead_cov (доля
    лидеров рассмотренных блоков вне гарда со строкой BC — коридор ≥ 60%)."""
    gl = gl or {}
    rows = rows.reset_index(drop=True)
    rows["molecule_id"] = rows["molecule_id"].astype(str)
    bad = set(rows["_bg_version"].unique()) - {BG_VERSION} if "_bg_version" in rows.columns else set()
    if bad:
        raise ValueError(f"строки BC версии {bad}, код {BG_VERSION}")
    if "bc_row" in rows.columns:
        lib_rows = rows[rows["bc_row"].to_numpy() == 0]
        rows = rows[rows["bc_row"].to_numpy() == 1].reset_index(drop=True)
    else:
        lib_rows = rows.iloc[0:0]
    if id_col not in rows.columns:
        raise ValueError(f"в строках BC нет колонки {id_col}")
    p_core = core.predict(rows) if core is not None else rows["p_core"].to_numpy(np.float64)
    glv = gl_lookup(rows, gl, id_col)
    mols = rows["molecule_id"].to_numpy()
    has_gl = pd.Series(np.isfinite(glv)).groupby(mols).any()
    p = p_core.copy()
    src = pd.Series("core", index=has_gl.index)
    if sim is not None and has_gl.any():
        p_sim = sim.predict(pd.concat([rows[["_blk", "molecule_id"]], sim_features(rows, p_core, glv)], axis=1))
        use = has_gl.reindex(mols).to_numpy()
        p = np.where(use, p_sim, p_core)
        src[has_gl.to_numpy()] = "sim"
    thr = {}
    for s, mdl in (("core", core), ("sim", sim)):
        if not (src == s).any():
            continue
        meta = mdl.meta if mdl is not None else {}
        cm = core.meta if core is not None else {}
        dt = (delta if delta is not None else meta.get("delta", cm.get("delta")),
              tau if tau is not None else meta.get("tau", cm.get("tau")))
        if dt[0] is None or dt[1] is None:
            raise ValueError(f"у модели {s} нет порогов δ/τ")
        thr[s] = dt
    ref, ref_src = _top1_ref(src, core, sim, top1_ref)
    out = {"p": {}, "src": src.to_dict(), "orders": {}, "decisions": {},
           "audit": {k: 0 for k in AUDIT_KEYS} | {"bc_win_ids": 0, "bc_win_matched": 0},
           "top1_ref": {"value": ref, "source": ref_src}}

    def keyed(d, val):   # (молекула, id, ключ, значение); пустые id / ключи не сопоставляются ни с чем
        k = d["cand_key"] if "cand_key" in d.columns else pd.Series(None, index=d.index, dtype=object)
        return pd.DataFrame({"m": d["molecule_id"].astype(str).to_numpy(), "id": d[id_col].to_numpy(object),
                             "key": k.to_numpy(object), "v": val})

    def as_map(g):
        out_ = {}
        for c in ("key", "id"):   # id важнее ключа
            ok = g[c].notna().to_numpy()
            out_.update(zip(g[c].to_numpy()[ok].astype(str), g["v"].to_numpy()[ok]))
        return out_

    lib_all = pd.concat([keyed(d, d["_cos_max"].to_numpy(np.float64)) for d in (rows, lib_rows)], ignore_index=True)
    lib_by = {m: as_map(g) for m, g in lib_all.groupby("m", sort=False)}
    by_mol = {}
    for m, g in keyed(rows, p).groupby("m", sort=False):
        by_mol[m] = as_map(g)
        ok = g["id"].notna().to_numpy()
        out["p"][m] = dict(zip(g["id"].to_numpy()[ok].astype(str), g["v"].to_numpy()[ok].round(6)))
    changes = {}
    for m, w in (windows or {}).items():
        m = str(m)
        pm, lm = by_mol.get(m, {}), lib_by.get(m, {})   # молекула без строк BC — только счётчики (лидер «непокрыт»)
        try:
            ids, forms = list(w["ids"]), list(w["forms"])
            out["audit"]["bc_win_ids"] += len(ids)
            out["audit"]["bc_win_matched"] += sum(x in lm for x in ids)
            s = src.get(m, "core")
            dt = thr.get(s, (math.inf, math.inf)) if pm else (math.inf, math.inf)
            vetoes = {}
            lists = [e[m] for e in (eng or []) if e.get(m)]
            if lists:
                ranks = [veto_rank({x: i for i, x in enumerate(lst)}) for lst in lists]
                vetoes["eng"] = lambda L, c, _r=ranks: any(r(L, c) for r in _r)
            if s == "core" and gl_veto and gl.get(m):
                vetoes["gl"] = veto_gl(gl[m])
            o, a = gate(ids, forms, pm, delta=dt[0], tau=dt[1], lib=lm, vetoes=vetoes)
        except Exception as e:   # noqa: BLE001 — откат только этой молекулы
            out["audit"]["bc_error"] += 1
            out["decisions"][m] = [{"action": f"error: {type(e).__name__}: {e}"}]
            continue
        _merge_audit(out["audit"], a)
        if a["decisions"]:
            out["decisions"][m] = a["decisions"]
        if o != list(range(len(o))):
            changes[m] = o
    au = out["audit"]
    open_blk = au["bc_blocks"] - au["bc_lib_guard"]
    au["bc_lead_cov"] = (open_blk - au["bc_leader_uncovered"]) / open_blk if open_blk > 0 else float("nan")
    n_top1 = sum(o[0] != 0 for o in changes.values())
    if changes and tripwire(n_top1, len(windows or {}), ref):
        au["bc_tripwire"] = 1
        changes = {}
    out["orders"] = changes
    return out


def _load_json(path):
    return json.loads(Path(path).read_text()) if path else None


def cmd_predict(args) -> int:
    """Подпроцесс L2/L3: любая ошибка → status error и пустые orders (ноутбук оставляет исходный порядок; файла
    out нет или он не читается — тоже исходный порядок)."""
    out = {"status": "error", "bg_version": BG_VERSION, "orders": {}, "p": {}, "src": {}, "decisions": {},
           "audit": {k: 0 for k in AUDIT_KEYS}}
    t0 = time.time()
    try:
        rows = pd.read_parquet(args.rows)
        core = BCModel.load(args.core) if args.core else None
        sim = BCModel.load(args.sim) if args.sim else None
        res = predict(rows, core, sim, _load_json(args.gl), _load_json(args.windows),
                      [_load_json(e) for e in (args.eng or [])], id_col=args.id_col, gl_veto=not args.no_gl_veto,
                      delta=args.delta, tau=args.tau, top1_ref=args.top1_ref)
        out.update(res, status="ok")
    except Exception as e:   # noqa: BLE001
        out["audit"]["bc_error"] = 1
        out["status"] = f"error: {type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
    try:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, default=float))
    except Exception as e:   # noqa: BLE001
        out["status"] = f"error: запись {args.out}: {type(e).__name__}: {e}"
        print(f"BC predict ERROR: {out['status']}", file=sys.stderr, flush=True)
    a = out["audit"]
    ref = out.get("top1_ref") or {}
    nid = a.get("bc_win_ids", 0)
    cov = a.get("bc_lead_cov", float("nan"))
    print(f"BC predict: {out['status']}; блоков {a.get('bc_blocks', 0)}, обменов {a.get('bc_changed', 0)}, "
          f"топ-1 {a.get('bc_changed_top1', 0)}, вето eng {a.get('bc_veto_eng', 0)} / gl {a.get('bc_veto_gl', 0)}, "
          f"гард {a.get('bc_lib_guard', 0)}, лидер без строки {a.get('bc_leader_uncovered', 0)}, "
          f"лидеров со строкой BC {cov:.0%}, id окон найдено {a.get('bc_win_matched', 0)}/{nid}, "
          f"ошибок {a.get('bc_error', 0)}, tripwire {a.get('bc_tripwire', 0)} (опора {ref.get('value')} из "
          f"{ref.get('source')}); {time.time() - t0:.1f}s", flush=True)
    if a.get("bc_tripwire"):
        print("BC TRIPWIRE: гейт L2/L3 выключен на весь прогон", flush=True)
    return 0 if out["status"] == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m casmi.blockgate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict", help="L2/L3: гейт лидеров на слитых окнах (подпроцесс ноутбука)")
    pr.add_argument("--rows", required=True, help="ours_bc_rows.parquet (apply_ours rows_out)")
    pr.add_argument("--core", default=None, help="BCC.json; без него — p_core из строк")
    pr.add_argument("--sim", default=None, help="BCS.json (L3: p из BC-sim у молекул с GL)")
    pr.add_argument("--gl", default=None, help="{молекула: {SMILES: скор GL}}")
    pr.add_argument("--windows", default=None, help="{молекула: {ids: [...], forms: [...]}} — окно финального прохода")
    pr.add_argument("--eng", action="append", default=None, help="{молекула: [ids]} — список ENG (вето); можно несколько")
    pr.add_argument("--id-col", default="cand_smiles", help="колонка строк BC, сопоставляемая с ids окна и ключами GL")
    pr.add_argument("--no-gl-veto", action="store_true", help="без вето GL у молекул с p из BC-core")
    pr.add_argument("--delta", type=float, default=None)
    pr.add_argument("--tau", type=float, default=None)
    pr.add_argument("--top1-ref", type=float, default=None, help="доля смен топ-1 на эмуляции валидации (tripwire)")
    pr.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
