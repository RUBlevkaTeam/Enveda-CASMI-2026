"""Разложение ошибки LTR-модели на локальной валидации: где теряется MRR (этап diag на Kaggle CPU).

  python scripts/error_decomp.py --name A4R --tag rec2fpFP --splits enveda npx nph pcl npo --modes a b c

Ранжирование — полный список кандидатов окна каждой молекулы по скору модели (порядок и ничьи — как в
casmi.ltr.evaluate_scores, rr сверяется с ним; попадание — по меткам признаков, как в ltr.py evaluate). Ответ —
кандидат с label == 1 (лучший по месту); формула кандидата — служебная колонка _form (группа формулы внутри
запроса, features.query_features), без неё — состав n_* и точная масса. Класс исхода молекулы:
  R1     — ответ на 1-м месте;
  ISO    — ответ на 2–25 месте, на 1-м — изомер (та же формула): провал различения изомеров;
  FORM   — ответ на 2–25 месте, на 1-м — другая формула: провал выбора формулы (масса/аддукт);
  DEEP   — ответ среди кандидатов, но глубже 25-го места;
  ABSENT — ответа среди кандидатов нет: провал полноты пула / окна по массе.
Оракулы (верхние границы MRR): iso — ответ на первом месте своего блока формулы (блоки на своих местах);
form — блок формулы ответа поднят наверх (порядок внутри блока прежний); ceiling — доля молекул с ответом в окне.
Формула ответа (для ABSENT: «есть ли формула ответа среди кандидатов») — из structures.parquet по ключу метрики,
иначе RDKit по SMILES ответа; сопоставляется с кандидатами по точной массе и составу (сверка — form_check).
Сводка CALIB — по точечным весам калибровки LB (EXPERIMENTS.md §7); остаток публичной смеси (~63%) —
«ненаходимые» молекулы (нет в train/COCONUT/литслое PubChem), у этих моделей скор на них ≈ 0.
Выход: results/error_decomp_<name>.json (сводки) и results/error_decomp_<name>_mol.parquet (по молекулам).

Второй этап (--bc models/BCC.json, комбинатор изомеров BlockGate+, docs/isomer-combiner-plan.md §6.2): скор A4R
переставляется гейтом L1 (casmi.blockgate.apply_ours, как в ноутбуке, без предохранителя на прогон), и классы
сравниваются до и после (transitions): ISO→R1 — починки, R1→ISO — поломки, точность смен = починки / (починки +
поломки). Выход — ключ second_stage в JSON и колонки cls_bc / rr_bc в _mol.parquet.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import calib, config, io, validation
from casmi import ltr as cltr
from casmi.adducts import canonical_formula, formula_counts, formula_mass
from casmi.features import HALOGENS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltr as ltr_cli  # noqa: E402  scripts/ltr.py: load_model, score_model, nomh_molecules

K = 25
CLASSES = ("R1", "ISO", "FORM", "DEEP", "ABSENT")
COMP = ("n_C", "n_H", "n_N", "n_O", "n_S", "n_P", "n_hal")      # состав кандидата (features.query_features)
BASE_COLS = ("molecule_id", "label", "_form", "ppm", "q_mass", *COMP)
MASS_TOL = 1e-5        # Да: масса кандидата из ppm и q_mass восстанавливается с ошибкой ~1e-12
# точечные веса калибровки LB (EXPERIMENTS.md §7, как CALIB_WEIGHTS в prepare_kaggle_train.py)
POINT_WEIGHTS = {"npx_a": 0.036, "pcl_a": 0.093, "nph_c": 0.128, "npo_c": 0.111}
ORACLES = ("iso", "form", "ceiling")


# ---------------- разложение по молекулам ----------------

def cand_mass(f: pd.DataFrame) -> np.ndarray:
    """Точная масса кандидата: ppm = (масса − q_mass) / q_mass · 1e6 (features.query_features)."""
    if "ppm" not in f.columns or "q_mass" not in f.columns:
        return np.full(len(f), np.nan)
    return f["q_mass"].to_numpy(np.float64) * (1.0 + f["ppm"].to_numpy(np.float64) * 1e-6)


def formula_groups(f: pd.DataFrame) -> np.ndarray:
    """Номер блока формулы каждой строки, уникальный по всему кадру (0..G-1): _form внутри молекулы,
    без неё — точная масса и состав n_* (у одной формулы масса одна и та же)."""
    keys = {"m": f["molecule_id"].to_numpy()}
    if "_form" in f.columns:
        keys["g"] = f["_form"].to_numpy()
    else:
        keys["mass"] = np.round(cand_mass(f), 6)
        keys.update({c: f[c].to_numpy() for c in COMP if c in f.columns})
    return pd.DataFrame(keys).groupby(list(keys), sort=False, dropna=False).ngroup().to_numpy()


def formula_signature(formula: str) -> tuple[float, dict[str, int]] | None:
    """Формула → (точная масса, состав в колонках n_*) в записи пула (canonical_formula); None — не разобрана."""
    try:
        cf = canonical_formula(str(formula))
        c = formula_counts(cf)
        mass = formula_mass(cf)
    except (ValueError, KeyError):
        return None
    comp = {f"n_{e}": c.get(e, 0) for e in ("C", "H", "N", "O", "S", "P")}
    comp["n_hal"] = sum(c.get(e, 0) for e in HALOGENS)
    return mass, comp


def answer_formulas(split: validation.Split, structures: pd.DataFrame | None) -> dict[str, str]:
    """molecule_id → формула ответа: по ключу метрики из structures.parquet (molecular_formula), иначе RDKit по SMILES."""
    out: dict[str, str] = {}
    if structures is not None and io.C_FORMULA in structures.columns and "metric_key" in structures.columns:
        key_of = split.queries.groupby(io.C_MOL)["metric_key"].first()
        fk = structures.dropna(subset=[io.C_FORMULA]).groupby("metric_key")[io.C_FORMULA].first()
        got = fk.reindex(key_of.to_numpy())
        out = {m: f for m, f in zip(key_of.index, got.to_numpy()) if isinstance(f, str)}
    missing = [m for m in split.answers if m not in out]
    if missing:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog("rdApp.*")
        for m in missing:
            mol = Chem.MolFromSmiles(str(split.answers[m]).split(",")[0])
            if mol is not None:
                out[m] = CalcMolFormula(mol)
    return out


def _match_formula(d: pd.DataFrame, ans_formula: dict[str, str]) -> tuple[pd.Series, set]:
    """Блок формулы ответа по точной массе и составу → (molecule_id → grp лучшего по месту совпавшего кандидата,
    молекулы с разобранной формулой ответа). Без масс кандидатов сопоставление невозможно — ничего не известно."""
    sig = {m: formula_signature(fm) for m, fm in ans_formula.items()}
    sig = {m: s for m, s in sig.items() if s is not None}
    if not sig or not d["mass"].notna().any():
        return pd.Series(dtype=float), set()
    a = pd.DataFrame({"molecule_id": list(sig), "_am": [s[0] for s in sig.values()],
                      **{f"_a{c}": [s[1][c] for s in sig.values()] for c in COMP}})
    mm = d.merge(a, on="molecule_id", how="inner")
    ok = (mm["mass"] - mm["_am"]).abs().to_numpy() <= MASS_TOL
    for c in COMP:
        if c in d.columns:
            ok &= (mm[c] == mm[f"_a{c}"]).to_numpy()
    hit = mm[ok].sort_values("rank", kind="stable").drop_duplicates("molecule_id")
    return hit.set_index("molecule_id")["grp"].astype(float), set(sig)


def _take(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """values[idx] с NaN в idx → NaN."""
    out = np.full(len(idx), np.nan)
    ok = ~np.isnan(idx)
    out[ok] = values[idx[ok].astype(np.int64)]
    return out


def decompose(f: pd.DataFrame, score: np.ndarray, answers: dict[str, str],
              ans_formula: dict[str, str] | None = None, k: int = K) -> pd.DataFrame:
    """Исход каждой молекулы answers (индекс molecule_id). Колонки:
    n_cand, n_form — кандидатов и формул в окне; found, rank — ответ среди кандидатов и его место в полном списке;
    rr; cls — R1/ISO/FORM/DEEP/ABSENT; top1_iso — на 1-м месте формула ответа; form_present — формула ответа есть
    среди кандидатов; block — размер блока формулы ответа (0 — формулы нет); block_best — лучшее место блока;
    form_rank — место блока среди блоков (по лучшему члену); iso_rank — место ответа внутри блока; rr_iso, rr_form —
    оракулы изомеров и формулы; form_check — формула ответа по массе/составу указала на блок позитива.
    top1_iso/form_present/block без известной формулы ответа (ABSENT без ans_formula) — NaN."""
    mols = pd.Index(list(answers), name="molecule_id")
    score = np.asarray(score, np.float64)
    if len(f):
        keep = f["molecule_id"].isin(mols).to_numpy()
        f, score = f[keep], score[keep]
    if len(f):
        d = pd.DataFrame({"molecule_id": f["molecule_id"].to_numpy(), "label": f["label"].to_numpy(), "_s": score,
                          "grp": formula_groups(f), "mass": cand_mass(f)})
        for c in COMP:
            if c in f.columns:
                d[c] = f[c].to_numpy()
        d = d.sort_values(["molecule_id", "_s"], ascending=[True, False], kind="stable")   # как evaluate_scores
        d["rank"] = d.groupby("molecule_id", sort=False).cumcount() + 1
        d["grank"] = d.groupby("grp", sort=False).cumcount() + 1                           # место внутри блока
        g = d.groupby("molecule_id", sort=False)
        per = pd.DataFrame({"n_cand": g.size(), "n_form": g["grp"].nunique(), "top1_grp": g["grp"].first()})
        pos = d[d["label"] == 1].drop_duplicates("molecule_id").set_index("molecule_id")  # лучший позитив
        per["rank"], per["ans_grp"], per["iso_rank"] = pos["rank"], pos["grp"], pos["grank"]
        f_grp, known = _match_formula(d, ans_formula) if ans_formula else (pd.Series(dtype=float), set())
        per["f_grp"] = f_grp
        gt = d.groupby("grp", sort=True).agg(gmin=("rank", "min"), gsize=("rank", "size"), mol=("molecule_id", "first"))
        assert np.array_equal(gt.index.to_numpy(), np.arange(len(gt))), "номера блоков формул не подряд"
        gt["form_rank"] = gt.groupby("mol")["gmin"].rank(method="min")
    else:
        per = pd.DataFrame(columns=["n_cand", "n_form", "top1_grp", "rank", "ans_grp", "iso_rank", "f_grp"], dtype=float)
        gt = pd.DataFrame({"gmin": [], "gsize": [], "form_rank": []}, dtype=float)
        known = {m for m, fm in (ans_formula or {}).items() if formula_signature(fm) is not None}
    o = per.reindex(mols)
    rank = o["rank"].to_numpy(np.float64)
    found = ~np.isnan(rank)
    known_f = found | mols.isin(list(known))
    ans_grp, f_grp_v = o["ans_grp"].to_numpy(np.float64), o["f_grp"].to_numpy(np.float64)
    blk = np.where(found, ans_grp, f_grp_v)
    present = ~np.isnan(blk)
    gmin = _take(gt["gmin"].to_numpy(np.float64), blk)
    iso_rank = o["iso_rank"].to_numpy(np.float64)
    top1_iso = o["top1_grp"].to_numpy(np.float64) == blk
    res = pd.DataFrame(index=mols)
    res["n_cand"] = o["n_cand"].fillna(0).to_numpy(np.int64)
    res["n_form"] = o["n_form"].fillna(0).to_numpy(np.int64)
    res["found"] = found
    res["rank"] = rank
    with np.errstate(divide="ignore", invalid="ignore"):
        res["rr"] = np.where(found & (rank <= k), 1.0 / rank, 0.0)
        res["cls"] = np.select([~found, rank == 1, rank > k, top1_iso], ["ABSENT", "R1", "DEEP", "ISO"], "FORM")
        res["top1_iso"] = np.where(known_f, top1_iso.astype(float), np.nan)
        res["form_present"] = np.where(known_f, present.astype(float), np.nan)
        res["block"] = np.where(present, _take(gt["gsize"].to_numpy(np.float64), blk), np.where(known_f, 0.0, np.nan))
        res["block_best"] = gmin
        res["form_rank"] = _take(gt["form_rank"].to_numpy(np.float64), blk)
        res["iso_rank"] = iso_rank
        res["rr_iso"] = np.where(found & (gmin <= k), 1.0 / gmin, 0.0)
        res["rr_form"] = np.where(found & (iso_rank <= k), 1.0 / iso_rank, 0.0)
        res["form_check"] = np.where(found & mols.isin(list(known)), (f_grp_v == ans_grp).astype(float), np.nan)
    return res


def transitions(m0: pd.DataFrame, m1: pd.DataFrame) -> dict:
    """Переходы классов исхода между двумя скорами одних молекул (decompose до и после второго этапа):
    таблица {класс до → {класс после → число}}, fix — ISO→R1 (починки), brk — R1→ISO (поломки), fix_all / brk_all —
    любые переходы в R1 / из R1, precision = fix / (fix + brk) (None без смен), changed — молекул со сменой класса."""
    a = m0["cls"]
    b = m1["cls"].reindex(m0.index)
    tab = pd.crosstab(a, b).reindex(index=list(CLASSES), columns=list(CLASSES), fill_value=0)
    fix, brk = int(tab.loc["ISO", "R1"]), int(tab.loc["R1", "ISO"])
    rr0 = m0["rr"].to_numpy(np.float64)
    rr1 = m1["rr"].reindex(m0.index).to_numpy(np.float64)
    return {"n_mol": int(len(m0)), "table": {c: {d: int(tab.loc[c, d]) for d in CLASSES} for c in CLASSES},
            "fix": fix, "brk": brk, "fix_all": int(((a != "R1") & (b == "R1")).sum()),
            "brk_all": int(((a == "R1") & (b != "R1")).sum()), "changed": int((a != b).sum()),
            "precision": fix / (fix + brk) if fix + brk else None,
            "mrr0": float(rr0.mean()) if len(rr0) else 0.0, "mrr1": float(rr1.mean()) if len(rr1) else 0.0,
            "d_mrr": float((rr1 - rr0).mean()) if len(rr0) else 0.0}


def second_stage_score(f: pd.DataFrame, score: np.ndarray, model, peaks: dict, has_mh: dict,
                       n_jobs: int = 1) -> tuple[np.ndarray, dict]:
    """Скор второго этапа: гейт L1 BlockGate+ (blockgate.apply_ours — путь ноутбука) поверх скора A4R; скоры
    переставляются между слотами блоков формулы. Предохранитель на прогон выключен (top1_ref = 1: на валидации
    доля смен топ-1 — измеряемая величина). Ошибка гейта или недостающие колонки-источники признаков (bc-build строит
    строки валидации strict) — исключение (на валидации тихий откат и молча NaN-признаки недопустимы).
    Откат молекулы при ничьих скоров (apply_ours считает его в bc_error) — законное поведение L1 (его же эмулирует
    bc-eval): допускается не больше молекул, у которых в блоке формулы окна есть равные скоры (bc_tie_mols)."""
    from casmi import blockgate
    audit: dict = {}
    s2 = blockgate.apply_ours(f, score, model, peaks, has_mh, audit=audit, n_jobs=n_jobs, top1_ref=1.0,
                              log=lambda *_: None)
    if audit.get("bc_status") != "ok":
        raise RuntimeError(f"второй этап BlockGate: {audit.get('bc_status')}, ошибок {audit.get('bc_error')}")
    win = blockgate.select_blocks(f, score, "molecule_id")
    n_tie = int(win.loc[win.duplicated(["_q", "_form", "_s"], keep=False), "_q"].nunique()) if len(win) else 0
    audit["bc_tie_mols"] = n_tie
    if audit.get("bc_error", 0) > n_tie:
        raise RuntimeError(f"второй этап BlockGate: ошибок {audit['bc_error']} больше, чем молекул с ничьими скоров "
                           f"в блоке формулы ({n_tie})")
    if audit.get("bc_missing_src"):
        raise RuntimeError(f"второй этап BlockGate: в кадре нет колонок признаков {audit['bc_missing_src']}")
    return np.asarray(s2, np.float64), {k: v for k, v in audit.items() if k != "decisions"}


# ---------------- сводки ----------------

def _mean(x) -> float | None:
    x = np.asarray(x, np.float64)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else None


def _med(x) -> float | None:
    x = np.asarray(x, np.float64)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else None


def summarize(m: pd.DataFrame) -> dict:
    """Сводка по молекулам: доли классов, потери (вклад класса в 1 − MRR: Σ потерь = 1 − MRR), оракулы, детали."""
    n = len(m)
    if not n:
        return {"n_mol": 0}
    cls = m["cls"].to_numpy()
    is_ = {c: cls == c for c in CLASSES}
    lost = 1.0 - m["rr"].to_numpy(np.float64)
    found = m["found"].to_numpy(bool)
    blk = m["block"].to_numpy(np.float64)[found]
    fr = m["form_rank"].to_numpy(np.float64)

    def col(c, name):
        return m[name].to_numpy(np.float64)[is_[c]]

    return {
        "n_mol": n, "mrr": float(m["rr"].mean()),
        "share": {c: float(is_[c].mean()) for c in CLASSES},
        "loss": {c: float(lost[is_[c]].sum() / n) for c in CLASSES},
        "oracle": {"iso": float(m["rr_iso"].mean()), "form": float(m["rr_form"].mean()), "ceiling": float(found.mean())},
        "detail": {
            "form_at1": _mean(m["top1_iso"]),                                          # на 1-м месте формула ответа
            "form_top3": _mean(np.where(np.isnan(m["form_present"].to_numpy(np.float64)), np.nan, fr <= 3)),
            "form_present": _mean(m["form_present"]),                                  # формула ответа в окне
            "iso_block_med": _med(col("ISO", "block")), "iso_rank_med": _med(col("ISO", "iso_rank")),
            "form_rank2": _mean(col("FORM", "form_rank") == 2) if is_["FORM"].any() else None,
            "form_rank_med": _med(col("FORM", "form_rank")),
            "deep_top1_iso": _mean(col("DEEP", "top1_iso")),
            "absent_form_present": _mean(col("ABSENT", "form_present")),
            "absent_no_cand": _mean(col("ABSENT", "n_cand") == 0) if is_["ABSENT"].any() else None,
            "block_1": _mean(blk == 1) if len(blk) else None,
            "block_2_5": _mean((blk >= 2) & (blk <= 5)) if len(blk) else None,
            "block_6_25": _mean((blk >= 6) & (blk <= 25)) if len(blk) else None,
            "block_gt25": _mean(blk > 25) if len(blk) else None,
            "n_cand_med": _med(m["n_cand"]), "n_form_med": _med(m["n_form"]),
            "form_check": _mean(m["form_check"]),
        }}


def calib_summary(res: dict[str, dict[str, dict]], weights: dict[str, float]) -> dict:
    """Σ w·x по сценариям «сплит_режим» (единицы LB публичной смеси) и среднее по находимой части (÷ Σw).
    Остаток 1 − Σ весов — «ненаходимые» (скор ≈ 0): вся их доля — потеря UNFINDABLE.
    Σ потерь (классы + UNFINDABLE) = 1 − MRR смеси, если все сценарии посчитаны (иначе — missing)."""
    used, missing = {}, []
    for scen, w in weights.items():
        s, mode = scen.rsplit("_", 1)
        r = res.get(s, {}).get(mode)
        if w > 0 and r and r.get("n_mol"):
            used[scen] = (w, r)
        elif w > 0:
            missing.append(scen)
    sw = float(sum(w for w, _ in used.values()))

    def ws(get) -> float:
        return float(sum(w * get(r) for w, r in used.values()))

    lb = {"mrr": ws(lambda r: r["mrr"]),
          "share": {c: ws(lambda r, c=c: r["share"][c]) for c in CLASSES},
          "loss": {c: ws(lambda r, c=c: r["loss"][c]) for c in CLASSES},
          "oracle": {o: ws(lambda r, o=o: r["oracle"][o]) for o in ORACLES}}
    unf = 1.0 - float(sum(w for w in weights.values() if w > 0))
    lb["loss"]["UNFINDABLE"] = unf
    lb["share"]["UNFINDABLE"] = unf
    norm = {"mrr": lb["mrr"] / sw if sw else None,
            "share": {c: lb["share"][c] / sw if sw else None for c in CLASSES},
            "loss": {c: lb["loss"][c] / sw if sw else None for c in CLASSES},
            "oracle": {o: lb["oracle"][o] / sw if sw else None for o in ORACLES}}
    return {"weights": {s: w for s, (w, _) in used.items()}, "sum_w": sw, "unfindable": unf, "missing": missing,
            "lb": lb, "findable": norm}


# ---------------- печать ----------------

def _f(x, pct: bool = False, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.1f}" if pct else f"{x:.{nd}f}"


def md_tables(res: dict[str, dict[str, dict]]) -> str:
    """Три таблицы по сплит×режим: классы и оракулы; потери MRR по классам; детали (формула, блоки, ABSENT)."""
    rows = [(s, mode, r) for s, by in res.items() for mode, r in by.items() if r.get("n_mol")]
    out = ["| сплит | реж | n | MRR | R1 % | ISO % | FORM % | DEEP % | ABSENT % | MRR iso* | MRR form* | потолок |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, mode, r in rows:
        out.append(f"| {s} | {mode} | {r['n_mol']} | {_f(r['mrr'])} | "
                   + " | ".join(_f(r["share"][c], True) for c in CLASSES) + " | "
                   + " | ".join(_f(r["oracle"][o]) for o in ORACLES) + " |")
    out += ["", "Потери MRR (вклад класса в 1 − MRR) и приросты оракулов:", "",
            "| сплит | реж | ISO | FORM | DEEP | ABSENT | 1 − MRR | Δ iso* | Δ form* | Δ потолок |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for s, mode, r in rows:
        out.append(f"| {s} | {mode} | " + " | ".join(_f(r["loss"][c]) for c in CLASSES[1:]) + f" | {_f(1 - r['mrr'])} | "
                   + " | ".join(f"{r['oracle'][o] - r['mrr']:+.3f}" for o in ORACLES) + " |")
    out += ["", "Детали: формула@1 / в топ-3 блоков / в окне; ISO — медианы блока и места в блоке; FORM — доля с блоком "
            "ответа 2-м; DEEP — на 1-м изомер; ABSENT — формула ответа в окне / окно пустое; размер блока ответа "
            "(найденные); медианы кандидатов/формул в окне; сверка формулы позитива по массе:", "",
            "| сплит | реж | ф@1 % | ф@3 % | ф в окне % | ISO блок | ISO место | FORM 2-я % | DEEP изомер % | "
            "ABSENT ф в окне % | ABSENT пусто % | блок 1 % | 2–5 % | 6–25 % | >25 % | канд. | формул | сверка % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, mode, r in rows:
        d = r["detail"]
        out.append(f"| {s} | {mode} | " + " | ".join([
            _f(d["form_at1"], True), _f(d["form_top3"], True), _f(d["form_present"], True),
            _f(d["iso_block_med"], nd=0), _f(d["iso_rank_med"], nd=0), _f(d["form_rank2"], True),
            _f(d["deep_top1_iso"], True), _f(d["absent_form_present"], True), _f(d["absent_no_cand"], True),
            _f(d["block_1"], True), _f(d["block_2_5"], True), _f(d["block_6_25"], True), _f(d["block_gt25"], True),
            _f(d["n_cand_med"], nd=0), _f(d["n_form_med"], nd=0), _f(d["form_check"], True)]) + " |")
    return "\n".join(out)


def md_calib(cs: dict, res: dict[str, dict[str, dict]]) -> str:
    """Сводка CALIB: сценарии с весами, Σ w·x (единицы LB), находимая часть (÷ Σw), ненаходимые, куда уходит MRR."""
    head = ("| сценарий | вес | n | MRR | R1 % | ISO % | FORM % | DEEP % | ABSENT % | iso* | form* | потолок |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")
    out = [head]
    for scen, w in cs["weights"].items():
        s, mode = scen.rsplit("_", 1)
        r = res[s][mode]
        out.append(f"| {scen} | {w:.3f} | {r['n_mol']} | {_f(r['mrr'])} | "
                   + " | ".join(_f(r["share"][c], True) for c in CLASSES) + " | "
                   + " | ".join(_f(r["oracle"][o]) for o in ORACLES) + " |")
    lb, fd, unf = cs["lb"], cs["findable"], cs["unfindable"]
    out.append(f"| находимая часть (÷ Σw) | {cs['sum_w']:.3f} | | {_f(fd['mrr'])} | "
               + " | ".join(_f(fd["share"][c], True) for c in CLASSES) + " | "
               + " | ".join(_f(fd["oracle"][o]) for o in ORACLES) + " |")
    out.append(f"| ненаходимые (1 − Σw) | {unf:.3f} | | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 |")
    out.append(f"| **вся публичная смесь (Σ w·x)** | 1 | | **{_f(lb['mrr'])}** | "
               + " | ".join(_f(lb["share"][c] + (unf if c == "ABSENT" else 0.0), True) for c in CLASSES) + " | "
               + " | ".join(_f(lb["oracle"][o]) for o in ORACLES) + " |")
    total = sum(lb["loss"].values())
    names = {"ISO": "ISO — изомер на 1-м месте", "FORM": "FORM — другая формула на 1-м месте",
             "DEEP": "DEEP — ответ глубже 25-го места", "ABSENT": "ABSENT — ответа нет в окне (находимые сценарии)",
             "UNFINDABLE": "ненаходимые: нет в train/COCONUT/литслое, скор ≈ 0"}
    out += ["", "Куда уходит MRR публичной смеси (единицы LB; Σ = 1 − CALIB):", "",
            "| источник потерь | потеря | доля потерь % |", "|---|---|---|"]
    for c in ("ISO", "FORM", "DEEP", "ABSENT", "UNFINDABLE"):
        out.append(f"| {names[c]} | {lb['loss'][c]:.4f} | {100 * lb['loss'][c] / total:.1f} |" if total else
                   f"| {names[c]} | {lb['loss'][c]:.4f} | — |")
    out.append(f"| **итого** | **{total:.4f}** | 100 |")
    out += ["", f"CALIB = {lb['mrr']:.4f}; оракул изомеров +{lb['oracle']['iso'] - lb['mrr']:.4f}, оракул формулы "
            f"+{lb['oracle']['form'] - lb['mrr']:.4f}, потолок ранжирования (находимые) "
            f"+{lb['oracle']['ceiling'] - lb['mrr']:.4f} → {lb['oracle']['ceiling']:.4f}.",
            f"Остаток {unf:.1%} публичной смеси — «ненаходимые» молекулы (EXPERIMENTS.md §7: нет в train/COCONUT/"
            "литслое PubChem): для этих моделей их скор ≈ 0, это потеря полноты кандидатов, а не ранжирования."]
    if cs["missing"]:
        out.append(f"Нет сценариев {cs['missing']} — их вес не учтён в Σ w·x (сумма потерь < 1 − CALIB).")
    return "\n".join(out)


def md_transitions(tr: dict[str, dict[str, dict]]) -> str:
    """Переходы классов по сплит × режим: починки ISO→R1, поломки R1→ISO, точность смен, ΔMRR."""
    out = ["| сплит | реж | n | ISO→R1 | R1→ISO | в R1 всего | из R1 всего | точность смен | MRR | MRR 2-й этап | ΔMRR |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, by in tr.items():
        for mode, t in by.items():
            out.append(f"| {s} | {mode} | {t['n_mol']} | {t['fix']} | {t['brk']} | {t['fix_all']} | {t['brk_all']} | "
                       f"{_f(t['precision'], nd=2)} | {_f(t['mrr0'], nd=4)} | {_f(t['mrr1'], nd=4)} | {t['d_mrr']:+.4f} |")
    return "\n".join(out)


def _clean(x):
    """NaN/inf → None, numpy-скаляры → python (валидный JSON)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ---------------- запуск ----------------

def model_features(models, feats) -> list[str]:
    """Признаки модели (у смеси — объединение признаков частей, как в ltr.py score_model)."""
    if isinstance(models, str) and models == "blend":
        return list(dict.fromkeys(c for _, ft, _ in feats for c in ft))
    return list(feats)


def read_eval(path: Path, feats: list[str], extra: list[str] = ()) -> pd.DataFrame:
    """Только нужные колонки eval-набора: признаки модели + служебные для разложения (+ extra — входы второго этапа)."""
    names = set(pq.read_schema(path).names)
    need = list(dict.fromkeys([*BASE_COLS, *feats, *extra]))
    return pd.read_parquet(path, columns=[c for c in need if c in names])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="A4R", help="модель LTR (artifacts/models/<name>.json)")
    ap.add_argument("--tag", default=None, help="набор признаков (по умолчанию — тот, на котором обучена модель)")
    ap.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    ap.add_argument("--modes", nargs="+", default=["a", "b", "c"])
    ap.add_argument("--bc", default=None, help="второй этап: модель BlockGate+ BC-core (имя в models/ или путь .json)")
    ap.add_argument("--e-shift", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                    help="второй этап: сдвиг положительных пиков enveda-180 на массу электрона; auto — как решил "
                         "bc-build (meta e_shift модели --bc); флаг без значения — on")
    ap.add_argument("--jobs", type=int, default=1, help="второй этап: процессов для explain_mask")
    args = ap.parse_args(argv)
    t_all = time.time()
    art = config.artifacts_dir()
    models, feats, own_tag = ltr_cli.load_model(art, args.name)
    tag = args.tag or own_tag
    fcols = model_features(models, feats)
    sp_path = art / "structures.parquet"
    structures = None
    if sp_path.exists():
        cols = [c for c in ("metric_key", io.C_FORMULA) if c in pq.read_schema(sp_path).names]
        structures = pd.read_parquet(sp_path, columns=cols)
    try:
        weights = calib.load_weight_sets(art / "results")["point"]
    except FileNotFoundError:
        weights = POINT_WEIGHTS
    print(f"модель {args.name}, признаки {tag}, веса CALIB {weights}", flush=True)
    res: dict[str, dict] = {"all": {}, "nomh": {}}
    parts = []
    bc_model, bc_cols, tr, e_shift = None, [], {}, False
    if args.bc:
        from casmi import blockgate
        bc_path = ltr_cli._model_path(art, args.bc)
        bc_model = blockgate.BCModel.load(bc_path)
        bc_cols = [c for c in blockgate.INPUT_COLUMNS if not c.startswith("_") or c == "_form"]
        e_shift = bool(bc_model.meta.get("e_shift")) if args.e_shift == "auto" else args.e_shift == "on"
        src = (f"auto: meta модели {bc_model.meta.get('e_shift')}" if args.e_shift == "auto" else "--e-shift")
        print(f"второй этап: {bc_path.name} ({bc_model.kind}, δ {bc_model.meta.get('delta')} τ "
              f"{bc_model.meta.get('tau')}), сдвиг пиков E: {e_shift} ({src})", flush=True)
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        ans_f = answer_formulas(sp, structures)
        nomh = ltr_cli.nomh_molecules(sp.queries)
        if bc_model is not None:
            from casmi import blockgate
            peaks, has_mh = ltr_cli.bc_peaks(sp.queries, e_shift), blockgate.has_mh_map(sp.queries)
        for mode in args.modes:
            t0 = time.time()
            f = read_eval(art / "ltr" / tag / f"eval_{s}_{mode}.parquet", fcols, bc_cols)
            score = ltr_cli.score_model(models, feats, f)
            m = decompose(f, score, sp.answers, ans_f)
            ref = pd.Series(cltr.evaluate_scores(f, score, sp.answers)).reindex(m.index).to_numpy(np.float64)
            assert np.allclose(m["rr"].to_numpy(), ref, atol=1e-12), f"rr расходится с ltr.evaluate_scores ({s}/{mode})"
            m["nomh"] = m.index.isin(nomh)
            if bc_model is not None and len(f):
                s2, aud = second_stage_score(f, score, bc_model, peaks, has_mh, args.jobs)
                m2 = decompose(f, s2, sp.answers, ans_f)
                tr.setdefault(s, {})[mode] = {**transitions(m, m2), "audit": aud}
                m["cls_bc"], m["rr_bc"] = m2["cls"].reindex(m.index).to_numpy(), m2["rr"].reindex(m.index).to_numpy()
            res["all"].setdefault(s, {})[mode] = summarize(m)
            res["nomh"].setdefault(s, {})[mode] = summarize(m[m["nomh"].to_numpy()])
            parts.append(m.reset_index().assign(split=s, mode=mode))
            r = res["all"][s][mode]
            print(f"  {s}/{mode}: n={r['n_mol']} MRR={r['mrr']:.4f} "
                  + " ".join(f"{c}={r['share'][c]:.3f}" for c in CLASSES)
                  + f" iso*={r['oracle']['iso']:.4f} form*={r['oracle']['form']:.4f} "
                  f"потолок={r['oracle']['ceiling']:.4f} ({len(f)} строк, {time.time() - t0:.0f}s)", flush=True)
            del f, score
    cs = {sub: calib_summary(res[sub], weights) for sub in res}
    for sub, title in (("all", "все молекулы"), ("nomh", "nomh — молекулы без [M+H]+")):
        print(f"\n## Разложение ошибки {args.name} ({tag}): {title}\n\n{md_tables(res[sub])}\n\n"
              f"### CALIB (точечные веса), {title}\n\n{md_calib(cs[sub], res[sub])}", flush=True)
    out = art / "results"
    out.mkdir(exist_ok=True)
    summary = {"name": args.name, "tag": tag, "k": K, "weights": weights, "classes": CLASSES,
               "splits": res["all"], "nomh": res["nomh"], "calib": cs["all"], "calib_nomh": cs["nomh"]}
    if bc_model is not None:
        summary["second_stage"] = {"model": args.bc, "delta": bc_model.meta.get("delta"), "tau": bc_model.meta.get("tau"),
                                   "e_shift": e_shift, "splits": tr}
        print(f"\n## Второй этап {args.bc}: переходы классов\n\n{md_transitions(tr)}", flush=True)
    (out / f"error_decomp_{args.name}.json").write_text(json.dumps(_clean(summary), indent=1))
    mol = pd.concat(parts, ignore_index=True)
    mol.to_parquet(out / f"error_decomp_{args.name}_mol.parquet")
    print(f"\nсохранено: results/error_decomp_{args.name}.json, _mol.parquet ({len(mol)} строк), "
          f"{time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
