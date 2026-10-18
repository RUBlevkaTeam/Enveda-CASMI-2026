"""Подбор констант финального слияния E006 переигровкой дампа бенчмарка (BM5, docs/benchmark-plan.md §2;
docs/benchmark/research-replay.md §5). Переигровка — pseudo_eval.Replay (контракт K4): вся цепочка, список после rank2.

Цель — взвешенный MRR@25 итогового списка (Replay.final + Replay.rr): молекула класса c весит долю класса
(--class-weights по answers.cls) × answers.weight / сумму weight класса (в пределах набора молекул); без колонки cls —
один класс. Рядом — невзвешенный MRR и MRR по стратам (--strata: колонки answers и branch — ветка финальной
перестановки при θ0, с окном θ0).

0. Утечки масок по ключу метрики (ident[0] кандидата; контроль кернела BENCH сверяет ключи движков): ответ молекулы
   класса 3 — в Engine 2, OURS или PubChem, класса 2b — в Engine 2 (с --mask bench_mask.json — ещё и Replay.mask_check
   по ключам масок). Утечка — код выхода 3 (--force — продолжить, рекомендации всё равно не будет).
1. Ворота до подбора: переигровка обязана повторить знаки известных эффектов LB — g1: OURS во всех строках β 1.0 против
   без OURS (c5 − ours0 −0.016, стоп плана), g1b: то же против только пробелов (c5 − c3 −0.023), g2: OURS в пробелах
   (c3 +0.007), g3: rank2 (+0.002 ×2), g4: OURS во всех строках β 0.39 (b039 −0.005). Эффект LB >= 0.01 (правило §18
   EXPERIMENTS.md) — строгие ворота (провал — неверный знак точечной Δ), меньше — мягкие (провал — только если 95% ДИ
   целиком с неверной стороны, иначе предупреждение). Провал — код выхода 3 (--force — продолжить без рекомендации).
2. Пространство: этап A — ранговые константы K4 (alpha, krr, gl_lam_final, ice_lam_fallback, beta_gap, beta_ice,
   beta_gl, window, rank2_mode, gl_without_ice, covered), θ0 — проба 0; параметр, ветка которого короче --min-branch
   молекул, заморожен на θ0 (beta_ice при OURS в пробелах действует только на ветку ice; λ с pc_raw дампа — ICE_LAM /
   GL_LAM ноутбука целиком, и на списки PubChem; варианты covered, которые различает лишь короткая ветка, слиты). Этап B
   (гейт PubChem) — только с --allow-stage-b: его пороги — в сырых f·z пары моделей канала, с моделями holdout на
   продакшн не переносятся; LIB_TAU при ICE_PC не переигрывается точно — заморожен.
3. Вложенная проверка: --repeats разбиений на две половины (страты source_split × ветка × полярность); на каждой
   половине — своё исследование Optuna (TPE multivariate + group, n_startup 100, свой seed) в отдельном процессе;
   θ* — лучшая проба и медиана параметров лучших 5% проб; вариант θ* и сжатие к θ0 (s ∈ 0.25 / 0.5 / 0.75 / 1)
   выбираются по Δ на другой половине (--options). Затем исследование на всех молекулах; Δ вне выборки по молекулам
   (среднее по повторам) — парный стратифицированный бутстрап, нижняя граница — с поправкой Бонферрони на выбор из
   --options. Параметр итогового θ, возврат которого к θ0 меняет итоговый список меньше чем у --min-branch молекул,
   возвращается к θ0 (на бенчмарке его действие не измерено). Рекомендация — только если нижняя граница > 0, выигрыш
   >= --min-gain, страта npx (timsTOF) не теряет (rule_pass), а ещё: ворота пройдены, утечек нет, итоговое θ лучше θ0
   на всех молекулах (сжатие параметров по отдельности может перейти границу оптимума), Δ >= 0 при других долях классов
   (--alt-class-weights), дамп годится (бенчмарк на моделях holdout, Engine 2 на наших строках, контроль масок кернела
   чист, lists.final сверен).

Выход: JSON (--out) и отчёт markdown (--report, по умолчанию рядом); при тех же входах и seed — побайтно те же.

  python scripts/fusion_tune.py --dump pseudo_dump.json --answers bench_answers.csv --out tune.json
      [--final-dump pseudo_dump_final.json] [--rank2 rank2] [--trials 800] [--repeats 10] [--procs 8] [--seed 0]
      [--stage A | --stage B --allow-stage-b] [--force]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import pseudo_eval as pe  # noqa: E402

CLASS_WEIGHTS = "1=0.15,2=0.45,2b=0.10,3=0.30"
ALT_CLASS_WEIGHTS = "1=0.30,2=0.40,2b=0.10,3=0.20;1=0.05,2=0.45,2b=0.15,3=0.35"   # устойчивость (план §2): через ';'
STRATA = ("cls", "source_split", "polarity", "branch")
SPLIT_STRATA = ("source_split", "branch", "polarity")
BOOT_STRATA = ("cls", "source_split")
SHRINKS = (0.25, 0.5, 0.75, 1.0)
SELECTORS = ("median", "best")          # порядок предпочтения при равных Δ вне выборки: меньшее s, медиана лучших
OPTIONS = tuple(f"{sel}@{s}" for s in SHRINKS for sel in SELECTORS)
# пространство: вид (float | log | ordinal — целое, сжимается округлением | cat — категория), границы или варианты
# (θ0 добавляется всегда), ветка (молекулы, на которые параметр действует; ветки при θ0 — Replay.branches)
SPACE = {
    "A": {"alpha": ("log", (0.2, 2.0), "engine"), "krr": ("log", (1.0, 30.0), "engine"),
          "gl_lam_final": ("float", (0.0, 4.0), "glacier"), "ice_lam_fallback": ("float", (0.0, 4.0), "ice"),
          "beta_gap": ("float", (0.0, 3.0), "gap"), "beta_ice": ("float", (0.0, 1.5), "nogl"),
          "beta_gl": ("float", (0.0, 1.0), "gl"), "window": ("ordinal", (25, 40, 60, 80), "engine"),
          "rank2_mode": ("cat", ("off", "rank2", "rank3", "rank2_ident"), "engine"),
          "gl_without_ice": ("cat", (False, True), "unrescored"), "covered": ("cat", ("final", "gl", "none"), "rescored")},
    "B": {"lib_tau": ("float", (0.7, 1.0), "pubchem"), "rel_th": ("float", (0.0, 2000.0), "pubchem"),
          "rel_promo": ("float", (0.0, 800.0), "pubchem"), "s_tau": ("float", (3.0, 10.0), "pubchem"),
          "pop_tau": ("float", (0.0, 20.0), "pubchem"), "slots": ("cat", tuple(pe.SLOT_SCHEDULES), "pubchem")}}
BRANCHES = {"engine": ("glacier", "ice", "gap", "unrescored"), "glacier": ("glacier",), "ice": ("ice",),
            "gap": ("gap",), "nogl": ("ice", "gap"), "gl": ("glacier", "unrescored"), "unrescored": ("unrescored",),
            "rescored": ("glacier", "ice"), "pubchem": (), "ice_lam": ("ice", "pc_ice"), "gl_lam": ("glacier", "pc_gl")}
REF_PARAMS = ("alpha", "krr", "gl_lam_final")    # меняют опорный список (ячейки 30 + 33): нужен его пересчёт
# λ = ICE_LAM / GL_LAM ноутбука целиком (Replay, K4): с pc_raw дампа (supports['pc_reorder']) они переставляют и список
# PubChem (ячейка ICEBERG) — действуют через гейт, ветка — ещё и молекулы с этой перестановкой (pc_ice / pc_gl)
LAM_PARAMS = {"ice_lam_fallback": "ice_lam", "gl_lam_final": "gl_lam"}
LB_TIE = 0.01                                    # правило §18 EXPERIMENTS.md: разница LB < 0.01 — ничья
# ворота: (имя, что сравнивается, LB, Δ LB, θ варианта, θ базы) — поверх θ0; нужный знак — знак Δ LB, строгость — по
# LB_TIE: эффект LB >= 0.01 — строгие (провал при неверном знаке точечной Δ), меньше — мягкие (провал, только если 95% ДИ
# целиком с неверной стороны; неверный знак точечной Δ — предупреждение)
_NO_OURS = dict(beta_gl=0.0, beta_ice=0.0, beta_gap=0.0)
GATES = (
    ("g1", "OURS во всех строках β 1.0 против без OURS", "c5 − ours0: −0.016", -0.016,
     dict(beta_gl=1.0, beta_ice=1.0, beta_gap=0.0), _NO_OURS),
    ("g1b", "OURS во всех строках β 1.0 против только пробелов β 1.0", "c5 − c3: −0.023", -0.023,
     dict(beta_gl=1.0, beta_ice=1.0, beta_gap=1.0), dict(beta_gl=0.0, beta_ice=0.0, beta_gap=1.0)),
    ("g2", "OURS в пробелах β 1.0 против без OURS", "c3 − ours0: +0.007", 0.007,
     dict(beta_gl=0.0, beta_ice=0.0, beta_gap=1.0), _NO_OURS),
    ("g3", "rank2 против без rank2", "E006 → + rank2: +0.002 ×2", 0.002, dict(rank2_mode="rank2"),
     dict(rank2_mode="off")),
    ("g4", "OURS во всех строках β 0.39 против без OURS", "b039 − ours0: −0.005 (там и кандидаты OURS во входе ICE / GL)",
     -0.005, dict(beta_gl=0.39, beta_ice=0.39, beta_gap=0.0), _NO_OURS))
# маски бенчмарка (K1 bench_mask.json) по классам ответа: где ответа быть не должно — жёстко (c3 — нигде, c2b — вне
# Engine 2: PubChem и литслой OURS у него остаются); справка — списки, где ответ законен или источник не различить
# (Engine 1 — base_tail: сгенерированные кандидаты законны; с полем дампа base_gen — ключи сгенерированных BASE по
# молекулам — base_tail жёстко без них), итоговый список θ0
LEAK_HARD = {"3": ("engine", "ours", "pubchem", "pc_raw"), "2b": ("engine",)}
LEAK_INFO = {"3": ("base_tail", "final"), "2b": ("ours", "pubchem", "base_tail", "final")}
STAGE_B_WARNING = ("ЭТАП B: пороги гейта PubChem (LIB_TAU, REL_TH, продвижение rel, S_TAU, POP_TAU, слоты) — в сырых f·z "
                   "пары моделей канала; подобранные на моделях holdout (H) на продакшн (S0+S1) не переносятся")


# ---- цель ----------------------------------------------------------------------------------------------------------------
def parse_weights(s: str) -> dict:
    """'1=0.15,2=0.45,2b=0.10,3=0.30' → {'1': 0.15, ...}."""
    out = {}
    for part in (p.strip() for p in s.split(",") if p.strip()):
        k, _, v = part.partition("=")
        if not _ or float(v) < 0:
            raise ValueError(f"--class-weights: {part!r} (нужно класс=доля, доля >= 0)")
        out[k.strip()] = float(v)
    return out


class Objective:
    """Взвешенный MRR: молекула класса c весит share_c · mult_i / Σ mult класса в пределах набора молекул; сумма делится
    на доли представленных классов (у половины / ресэмпла бутстрапа доли классов те же, что у целого)."""

    def __init__(self, cls, mult, shares: dict):
        self.levels = sorted(set(cls))
        pos = {c: k for k, c in enumerate(self.levels)}
        self.code = np.array([pos[c] for c in cls], dtype=int)
        self.mult = np.asarray(mult, dtype=float)
        if (self.mult < 0).any() or not np.isfinite(self.mult).all():
            raise ValueError("answers.weight: нужны конечные веса >= 0")
        self.share = np.array([float(shares.get(c, 0.0)) for c in self.levels])
        live = [self.share[k] > 0 and self.mult[self.code == k].sum() > 0 for k in range(len(self.levels))]
        if not any(live):
            raise ValueError(f"нет класса с долей > 0 и весом молекул > 0: классы {self.levels}, доли {shares}")

    def many(self, d, idx) -> np.ndarray:
        """Цель вектора d по наборам молекул: строки idx — индексы (с повторами) → вектор длины len(idx)."""
        d = np.asarray(d, dtype=float)
        idx = np.atleast_2d(np.asarray(idx, dtype=int))
        md, m, c = (self.mult * d)[idx], self.mult[idx], self.code[idx]
        num, tot = np.zeros(len(idx)), np.zeros(len(idx))
        for k, sh in enumerate(self.share):
            if sh <= 0:
                continue
            mask = c == k
            den = (m * mask).sum(1)
            ok = den > 0
            num[ok] += sh * (md * mask).sum(1)[ok] / den[ok]
            tot[ok] += sh
        return np.divide(num, tot, out=np.full(len(idx), np.nan), where=tot > 0)

    def __call__(self, d, idx=None) -> float:
        idx = np.arange(len(self.code)) if idx is None else np.asarray(idx, dtype=int)
        return float(self.many(d, idx[None, :])[0]) if len(idx) else float("nan")

    def weights(self, idx=None) -> np.ndarray:
        """Веса молекул набора idx (сумма 1; вне набора 0): цель = weights @ rr."""
        idx = np.arange(len(self.code)) if idx is None else np.asarray(idx, dtype=int)
        w = np.zeros(len(self.code))
        tot = 0.0
        for k, sh in enumerate(self.share):
            sel = idx[self.code[idx] == k]
            den = self.mult[sel].sum()
            if sh > 0 and den > 0:
                w[sel] = sh * self.mult[sel] / den
                tot += sh
        return w / tot if tot > 0 else w


def codes_of(df: pd.DataFrame, cols) -> np.ndarray:
    """Страта молекулы — склейка значений колонок (нет колонок — одна страта)."""
    cols = [c for c in cols if c in df]
    if not cols:
        return np.array(["all"] * len(df), dtype=object)
    return df[cols].astype(str).agg("|".join, axis=1).to_numpy(dtype=object)


def boot(d, obj: Objective, codes, idx=None, n_boot: int = 10000, seed: int = 0, n_sel: int = 1) -> dict:
    """Парный стратифицированный бутстрап цели вектора d (Δ по молекулам): молекулы ресэмплируются внутри страт codes,
    веса классов пересчитываются на ресэмпле → Δ, 95% ДИ, доля ресэмплов > 0; lo_sel — нижняя граница с поправкой
    Бонферрони на выбор лучшего из n_sel вариантов по тем же Δ (перцентиль 2.5 / n_sel; n_sel 1 — lo)."""
    idx = np.arange(len(d)) if idx is None else np.asarray(idx, dtype=int)
    point = obj(d, idx)
    out = dict(delta=point, lo=None, hi=None, lo_sel=None, n_sel=int(n_sel), p_pos=None, n=int(len(idx)))
    if n_boot <= 0 or not len(idx):
        return out
    rng = np.random.default_rng(seed)
    codes = np.asarray(codes, dtype=object)[idx]
    cells = [idx[codes == c] for c in sorted(set(codes))]
    stats = []
    for start in range(0, n_boot, 1000):
        b = min(1000, n_boot - start)
        sample = np.concatenate([cell[rng.integers(0, len(cell), size=(b, len(cell)))] for cell in cells], axis=1)
        stats.append(obj.many(d, sample))
    s = np.concatenate(stats)
    lo, hi, lo_sel = np.percentile(s, [2.5, 97.5, 2.5 / max(1, int(n_sel))])
    return dict(out, lo=float(lo), hi=float(hi), lo_sel=float(lo_sel), p_pos=float((s > 0).mean()))


def halves(codes, repeats: int, seed: int) -> list[np.ndarray]:
    """repeats разбиений на две половины (метка 0 / 1), стратифицированных по codes: внутри страты — перемешивание и
    чередование; порядок страт и половина первого лишнего члена — свои у каждого повтора (иначе молекула страты из
    одной молекулы всегда в той же половине), у нечётных страт первая половина дальше чередуется (размеры половин
    отличаются не больше чем на 1)."""
    codes = np.asarray(codes, dtype=object)
    levels = sorted(set(codes))
    out = []
    for r in range(repeats):
        rng = np.random.default_rng([seed, r])
        lab, flip = np.zeros(len(codes), dtype=int), int(rng.integers(2))
        for c in (levels[i] for i in rng.permutation(len(levels))):
            ids = np.flatnonzero(codes == c)
            ids = ids[rng.permutation(len(ids))]
            lab[ids] = (np.arange(len(ids)) + flip) % 2
            flip ^= len(ids) % 2
        out.append(lab)
    return out


# ---- θ и пространство поиска --------------------------------------------------------------------------------------------
def slot_name(slots) -> str:
    t = tuple(tuple(int(p) for p in s) for s in slots)
    return next((k for k, v in pe.SLOT_SCHEDULES.items() if tuple(tuple(s) for s in v) == t), "theta0")


def params_of(theta: dict) -> dict:
    """θ → значения параметров Optuna (covered None → 'none', слоты → имя расписания pseudo_eval.SLOT_SCHEDULES)."""
    p = dict(theta)
    p["covered"] = theta["covered"] or "none"
    p["slots"] = slot_name(theta["slots"])
    p["window"] = int(theta["window"])
    p["gl_without_ice"] = bool(theta["gl_without_ice"])
    return p


def to_theta(p: dict, theta0: dict) -> dict:
    """Значения параметров → θ для Replay.final."""
    th = dict(theta0)
    th.update(p)
    th["covered"] = None if th["covered"] in (None, "none") else th["covered"]
    if isinstance(th["slots"], str):
        sl = theta0["slots"] if th["slots"] == "theta0" else pe.SLOT_SCHEDULES[th["slots"]]
        th["slots"] = [list(s) for s in sl]
    return th


def pc_reordered(R) -> dict:
    """{mid: {'pc_ice'[, 'pc_gl']}} — молекулы, чей список PubChem при θ0 переставляет ICE (и GLACIER): ячейка ICEBERG,
    ветка PubChem (Replay.pc_row: список раннера, скоры ICE, ICE_PC, lib_max < LIB_TAU). Без pc_raw в дампе
    (supports['pc_reorder'] False) λ список PubChem не трогают — никого."""
    if not R.supports.get("pc_reorder"):
        return {}
    tau, out = float(R.c["LIB_TAU"]), {}
    for m in R.mids:
        lm = (R.d.get("lib_max") or {}).get(m)
        if (R._pc_raw(m) and (R.d["ice"].get(m) or {}) and getattr(R, "ice_pc", True) and lm is not None
                and float(lm) < tau):
            out[m] = {"pc_ice", "pc_gl"} if R.d["gl"].get(m) else {"pc_ice"}
    return out


def branch_counts(R, br: dict, answers: pd.DataFrame, live) -> dict:
    """Молекул на ветку (молекулы answers с весом > 0, которые есть в дампе; br — Replay.branches: ветка финальной
    перестановки при θ0 с окном θ0); ветки λ — ещё и молекулы с перестановкой списка PubChem (pc_reordered)."""
    mids = [m for m, ok in zip(answers.molecule_id, live) if ok and m in br]
    pc = {m for m in R.mids if (R.L.get("pubchem") or {}).get(m) and (R.d.get("pc_meta") or {}).get(m) is not None}
    pcr = pc_reordered(R)
    out = {name: sum(br[m] in members or bool(pcr.get(m, set()) & set(members)) for m in mids)
           for name, members in BRANCHES.items()}
    out["pubchem"] = sum(m in pc for m in mids)
    return out


def branch_of(name: str, branch: str, p0: dict, supports: dict) -> str:
    """Ветка параметра при θ0: beta_ice при OURS в пробелах (beta_gap > 0) действует только на строки с конечным ICE —
    у пробелов слияние beta_gap перекрывает его голос (Replay.row); λ с pc_raw — ещё и на списки PubChem."""
    if name == "beta_ice" and float(p0.get("beta_gap") or 0) > 0:
        return "ice"
    return LAM_PARAMS[name] if name in LAM_PARAMS and supports.get("pc_reorder") else branch


def merge_covered(choices, c0, counts: dict, min_branch: int) -> tuple[list, str | None]:
    """covered: 'gl' и 'final' различаются только запасным ICE (ветка ice), 'none' и 'gl' — только строками GLACIER;
    варианты, которые различает лишь короткая ветка, сливаются в тот, что ведёт себя на ней как θ0 (иначе подбор
    выбирает между ними шум, а в продакшне он действует на строки без замера). → (варианты, пояснение или None)."""
    out, notes = list(choices), []
    for pair, br, keep in ((("gl", "final"), "ice", "final" if c0 == "final" else "gl"),
                           (("none", "gl"), "glacier", "none" if c0 == "none" else "gl")):
        n = int(counts.get(br, 0))
        if n < min_branch and all(c in out for c in pair):
            out = [c for c in out if c not in pair or c == keep]
            notes.append(f"{' ≡ '.join(pair)} (ветка {br}: {n} < {min_branch}) → {keep}")
    return out, "; ".join(notes) or None


def build_space(stage: str, p0: dict, counts: dict, supports: dict, *, min_branch: int = 30, only=None) -> list[dict]:
    """Параметры этапа: вид, диапазон (с θ0 внутри), ветка и её размер, причина заморозки (None — подбирается)."""
    out = []
    for name, (kind, rng, branch) in SPACE[stage].items():
        v0, spec, merged = p0[name], {}, None
        branch = branch_of(name, branch, p0, supports)
        lam_pc = name in LAM_PARAMS and bool(supports.get("pc_reorder"))
        if kind in ("float", "log"):
            lo, hi = min(rng[0], float(v0)), max(rng[1], float(v0))
            kind = "float" if kind == "log" and lo <= 0 else kind
            spec = dict(lo=lo, hi=hi)
        else:
            ch = list(rng) + ([v0] if not any(type(c) is type(v0) and c == v0 for c in rng) else [])
            if name == "covered":
                ch, merged = merge_covered(ch, v0, counts, min_branch)
            spec = dict(choices=sorted(ch) if kind == "ordinal" else ch)
        n = int(counts.get(branch, 0))
        frozen = ("нет в --params" if only and name not in only
                  else f"ветка {branch}: {n} < {min_branch} молекул" if n < min_branch
                  else f"варианты слиты в θ0: {merged}" if "choices" in spec and len(spec["choices"]) < 2
                  else "LIB_TAU не переигрывается точно: при ICE_PC порог решает и вход ICE / GLACIER списка PubChem, "
                       "скоров по другую сторону в дампе нет (supports['lib_tau'])"
                  if name == "lib_tau" and not supports.get("lib_tau", True)
                  else "дамп без опорного списка (fusion_overflow / base_tail / pubchem)"
                  if (name in REF_PARAMS or stage == "B" or lam_pc) and not supports["reference"]
                  else "гейт PubChem этого дампа не повторяется" + (", а λ переставляют список PubChem" if lam_pc else "")
                  if (stage == "B" or lam_pc) and not supports["gate"] else None)
        out.append(dict(name=name, kind=kind, **spec, branch=branch, n_branch=n, theta0=v0, merged=merged,
                        frozen=frozen))
    return out


def suggest(trial, space) -> dict:
    out = {}
    for sp in space:
        if sp["frozen"]:
            continue
        n = sp["name"]
        if sp["kind"] in ("float", "log"):
            out[n] = trial.suggest_float(n, sp["lo"], sp["hi"], log=sp["kind"] == "log")
        else:
            out[n] = trial.suggest_categorical(n, sp["choices"])
    return out


def select(trials, space, p0: dict, top_frac: float = 0.05) -> tuple[dict, dict]:
    """(лучшая проба, медиана параметров лучших top_frac проб). trials — (номер, параметры, значение); при равенстве —
    меньший номер (θ0 — проба 0); медиана log-параметров — в логарифме, категорий — мода (при равенстве θ0 или первая
    среди лучших); замороженные — θ0."""
    order = sorted(trials, key=lambda t: (-t[2], t[0]))
    best = {**p0, **order[0][1]}
    top = order[:max(1, math.ceil(top_frac * len(order)))]
    med = dict(p0)
    for sp in space:
        n = sp["name"]
        if sp["frozen"]:
            continue
        vals = [t[1][n] for t in top]
        if sp["kind"] == "log":                               # нечётное число — само значение (без exp(log(x)) ≠ x)
            v, k = sorted(vals), len(vals)
            med[n] = float(v[k // 2]) if k % 2 else float(math.sqrt(v[k // 2 - 1] * v[k // 2]))
        elif sp["kind"] == "float":
            med[n] = float(np.median(vals))
        elif sp["kind"] == "ordinal":
            med[n] = int(round(float(np.median(vals))))
        else:
            cnt = Counter(json.dumps(v) for v in vals)
            mx = max(cnt.values())
            tied = [v for v in vals if cnt[json.dumps(v)] == mx]
            med[n] = p0[n] if json.dumps(p0[n]) in {json.dumps(v) for v in tied} else tied[0]
    return best, med


def shrink(p: dict, p0: dict, s: float, space) -> dict:
    """θ0 + s·(θ* − θ0): float — линейно, log — в логарифме, ordinal — с округлением; категория — θ* при s >= 0.5,
    иначе θ0; замороженные — θ0."""
    out = dict(p)
    for sp in space:
        n = sp["name"]
        a, b = p0[n], p[n]
        if sp["frozen"] or b == a:
            out[n] = a
        elif s == 1:
            out[n] = b
        elif sp["kind"] == "float":
            out[n] = float(a + s * (b - a))
        elif sp["kind"] == "log":
            out[n] = float(math.exp(math.log(a) + s * (math.log(b) - math.log(a))))
        elif sp["kind"] == "ordinal":
            out[n] = int(round(a + s * (b - a)))
        else:
            out[n] = b if s >= 0.5 else a
    return out


def subset(R, mids) -> "pe.Replay":
    """Replay только на молекулах mids (строки независимы: тот же итог, что у целого, на этих молекулах)."""
    mids = set(mids)
    sub = copy.copy(R)
    sub.mids = [m for m in R.mids if m in mids]
    sub._memo = {}
    return sub


def impact(R, p: dict, p0: dict, theta0: dict, space, live_mids, min_branch: int) -> tuple[dict, dict]:
    """Действие каждого параметра θ, отличного от θ0 (по одному, в порядке пространства): у скольких молекул (с весом
    > 0) меняется итоговый список, если вернуть его к θ0. Меньше min_branch — параметр возвращается к θ0: на бенчмарке
    его действие не измерено (плоский параметр получает от подбора произвольное значение, а в продакшне оно действует
    на строки без замера). → (θ после возвратов, {параметр: {n_changed, reset}})."""
    q, out = dict(p), {}
    for sp in space:
        n = sp["name"]
        if sp["frozen"] or q[n] == p0[n]:
            continue
        f1 = R.final(to_theta(q, theta0))
        f0 = R.final(to_theta({**q, n: p0[n]}, theta0))
        k = sum(f1.get(m) != f0.get(m) for m in live_mids)
        out[n] = dict(n_changed=int(k), reset=bool(k < min_branch))
        if k < min_branch:
            q[n] = p0[n]
    return q, out


# ---- исследование Optuna (в процессе-исполнителе или в основном) -------------------------------------------------------
class Tuner:
    """Переигровка + ответы + цель; одинаково строится в основном процессе и в исполнителях (spawn) из ctx."""

    def __init__(self, ctx: dict, R=None):
        if R is None:
            R = pe.Replay.from_path(ctx["dump"], ctx["final_dump"], rank2_mode=ctx["rank2"])
            pe.KEY_CACHE.update(ctx["answer_keys"])         # ключи ответов посчитаны в основном процессе
            R.answer_key_col = ctx["answer_key_col"]
        self.R, self.ctx = R, ctx
        self.ans = ctx["answers"]
        self.obj = Objective(self.ans["cls"], self.ans["weight"], ctx["shares"])
        self.space, self.p0, self.theta0 = ctx["space"], ctx["p0"], ctx["theta0"]
        self._sub: dict = {}

    def rr(self, p: dict, idx) -> np.ndarray:
        """RR@25 строк answers idx при значениях параметров p (вся цепочка, после rank2)."""
        idx = np.asarray(idx, dtype=int)
        key = idx.tobytes()
        if key not in self._sub:
            if len(self._sub) > 4:
                self._sub.clear()
            ans = self.ans.iloc[idx]
            self._sub[key] = (subset(self.R, ans.molecule_id), ans)
        sub, ans = self._sub[key]
        return sub.rr(sub.final(to_theta(p, self.theta0)), ans)

    def study(self, train, test, seed: int, n_trials: int) -> dict:
        """Исследование на молекулах train (θ0 — проба 0) → θ* (лучшая, медиана лучших), их сжатия к θ0 со значением
        на train и RR на test (test None — только θ*)."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
        train = np.asarray(train, dtype=int)
        act = [sp for sp in self.space if not sp["frozen"]]
        w = self.obj.weights(train)[train]

        def f(trial):
            return float(w @ self.rr({**self.p0, **suggest(trial, act)}, train))

        sampler = optuna.samplers.TPESampler(seed=int(seed), multivariate=True, group=True,
                                             n_startup_trials=int(self.ctx["n_startup"]))
        st = optuna.create_study(direction="maximize", sampler=sampler)
        st.enqueue_trial({sp["name"]: self.p0[sp["name"]] for sp in act})
        st.optimize(f, n_trials=n_trials)
        trials = [(t.number, dict(t.params), float(t.value)) for t in st.trials]
        assert all(trials[0][1][sp["name"]] == self.p0[sp["name"]] for sp in act), "проба 0 — не θ0"
        best, med = select(trials, self.space, self.p0, self.ctx["top_frac"])
        out = dict(seed=int(seed), n_trials=len(trials), value0=trials[0][2], best_value=max(t[2] for t in trials),
                   best=best, median=med, options={})
        if test is not None:
            test = np.asarray(test, dtype=int)
            for o in OPTIONS:
                sel, s = o.split("@")
                q = shrink(best if sel == "best" else med, self.p0, float(s), self.space)
                out["options"][o] = dict(params=q, train=float(w @ self.rr(q, train)), rr_test=self.rr(q, test).tolist())
        return out


_W: dict = {}


def _init(ctx: dict) -> None:
    _W["tuner"] = Tuner(ctx)


def _task(t: dict):
    return t["key"], _W["tuner"].study(t["train"], t["test"], t["seed"], t["n"])


def run_tasks(ctx: dict, tasks: list, procs: int, tuner: Tuner) -> dict:
    """Исследования по процессам (spawn; потоки Optuna n_jobs упираются в GIL); procs <= 1 — в этом процессе."""
    if procs <= 1 or len(tasks) <= 1:
        _W["tuner"] = tuner
        try:
            return dict(_task(t) for t in tasks)
        finally:
            _W.pop("tuner", None)
    with ProcessPoolExecutor(max_workers=min(procs, len(tasks)), mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(ctx,)) as ex:
        return dict(ex.map(_task, tasks))


def study_seed(seed: int, *key) -> int:
    return int(np.random.SeedSequence([seed, *key]).generate_state(1)[0])


# ---- проверки дампа: утечки масок, происхождение, ворота, решение -------------------------------------------------------
def mkey(R, s):
    """Ключ метрики кандидата: ident[0] дампа, вне таблицы — KEY_CACHE / e006_key (как Replay.rr)."""
    if s in R._mk:
        return R._mk[s]
    if s not in pe.KEY_CACHE:
        pe.KEY_CACHE[s] = pe.e006_key(s)
    return pe.KEY_CACHE[s]


def leak_table(R, answers: pd.DataFrame, acc: list, final0: dict) -> dict:
    """Утечки масок бенчмарка по ключу метрики (ident[0] кандидата), а не по ключу движка: контроль кернела BENCH сверяет
    ключи движков, и таутомер / стереоизомер маскированной структуры под другим ключом пула его проходит, а Replay.rr
    засчитает его как ответ (подбор потянет вес протекающего движка вверх). acc — множества ключей ответов
    (Replay.accept). → {hard / info: {класс: {список: [mid]}}, n_hard, e1_gen}."""
    gen = R.d.get("base_gen", R.d.get("e1_gen"))     # поле дампа B — base_gen (e1_gen — прежнее имя)
    lists = {"engine": R.L.get("engine") or {}, "ours": R.L.get("ours") or {}, "pubchem": R.L.get("pubchem") or {},
             "pc_raw": R.d.get("pc_raw") or {}, "base_tail": R.L.get("base_tail") or {}, "final": final0}
    hard, info = {}, {}
    for mid, c, a in zip(answers.molecule_id, answers.cls, acc):
        for name in LEAK_HARD.get(c, ()) + LEAK_INFO.get(c, ()):
            cands = [s for s in (lists[name].get(mid) or []) if s and s != "CCO"]
            strict = name in LEAK_HARD.get(c, ())
            if name == "base_tail" and gen is not None:          # сгенерированные Engine 1 законны (как mask_check)
                g = set(gen.get(mid) or ())
                cands, strict = [s for s in cands if R.key(s) not in g and mkey(R, s) not in g], True
            if any(mkey(R, s) in a for s in cands):
                (hard if strict else info).setdefault(c, {}).setdefault(name, []).append(mid)
    return dict(hard=hard, info=info, n_hard=sum(len(v) for d in hard.values() for v in d.values()),
                e1_gen=gen is not None)


def provenance(R, verify_rep: dict | None, manifest_path, run_path) -> dict:
    """Годится ли дамп для рекомендации (docs/benchmark-plan.md §1): бенчмарк (meta.bench) на моделях holdout
    (meta.holdout_models; PubChem-канал — только H: S0 / S1 видели весь train), Engine 2 — на наших строках
    (run_manifest.json: e2_nofp_ours или e2_own_fp; строки megayak содержат все структуры npx), контроль масок кернела
    без утечек (pseudo_dump_run.json: bench.leaks), итоговый список сверен (Replay.verify: lists.final).
    → {проверка: {ok, note}}."""
    def load(p):
        try:
            return json.load(open(p)) if p and Path(p).is_file() else None
        except (OSError, ValueError):
            return None

    meta, out = R.meta, {}
    out["bench"] = dict(ok=meta.get("bench") is True, note=f"meta.bench {meta.get('bench')}")
    out["holdout_models"] = dict(ok=meta.get("holdout_models") is True,
                                 note=f"meta.holdout_models {meta.get('holdout_models')}")
    h = pe._builder().HOLDOUT_FILE
    models = (R.c.get("PC_E1") or {}).get("models") or {}
    if not any((R.L.get("pubchem") or {}).values()):
        out["pubchem_h"] = dict(ok=True, note="канала PubChem нет")
    else:
        files = sorted({str(m.get("file")) for m in models.values()})
        out["pubchem_h"] = dict(ok=bool(models) and files == [h], note=f"модели PC_E1: {files or '—'} (нужна только {h})")
    man = load(manifest_path)
    if not any((R.L.get("engine") or {}).values()):
        out["engine2_rows"] = dict(ok=True, note="Engine 2 нет")
    elif man is None:
        out["engine2_rows"] = dict(ok=False, note=f"нет {Path(manifest_path).name} рядом с дампом (--run-manifest)")
    else:
        own = [k for k in ("e2_nofp_ours", "e2_own_fp") if man.get(k)]
        out["engine2_rows"] = dict(ok=bool(own), note=f"run_manifest: {', '.join(own) or 'нет e2_nofp_ours / e2_own_fp'}")
    run = load(run_path)
    leaks = ((run or {}).get("bench") or {}).get("leaks")
    out["kernel_mask_check"] = dict(ok=isinstance(leaks, dict) and not any(leaks.values()),
                                    note=f"bench.leaks {leaks}" if run is not None
                                    else f"нет {Path(run_path).name} рядом с дампом (--dump-run)")
    done = verify_rep is not None and "lists.final" in verify_rep
    out["verified_final"] = dict(ok=done, note="lists.final сверен" if done else
                                 "lists.final не сверен (--no-verify или нет pseudo_dump_final.json)")
    return out


def gate_status(b: dict, lb: float) -> str:
    """PASS / WARN / FAIL ворот: нужный знак — знак Δ LB; строгие (|Δ LB| >= LB_TIE) — по знаку точечной Δ, мягкие —
    FAIL, только если 95% ДИ целиком с неверной стороны."""
    want = 1 if lb > 0 else -1
    if b["delta"] * want > 1e-12:
        return "PASS"
    if abs(lb) >= LB_TIE:
        return "FAIL"
    wrong = b["lo"] is not None and (b["hi"] < 0 if want > 0 else b["lo"] > 0)
    return "FAIL" if wrong else "WARN"


def decide(bo: dict, guard: dict, min_gain: float, blocks: dict) -> tuple[bool, list[str]]:
    """Решение. rule_pass — три условия плана: нижняя граница Δ вне выборки (с поправкой на выбор варианта, lo_sel) > 0,
    Δ >= min_gain, страта-страж не теряет. blocks — прочие блокировки {причина: блокирует ли} (ворота, утечки, θ = θ0,
    θ не лучше θ0 в выборке, другие доли классов, происхождение дампа). → (rule_pass, причины отказа)."""
    reasons = []
    lo = bo.get("lo_sel")
    if lo is None or lo <= 0:
        reasons.append(f"нижняя граница ДИ вне выборки {fmt(lo)} <= 0"
                       + (f" (с поправкой на выбор из {bo.get('n_sel')} вариантов)" if (bo.get("n_sel") or 1) > 1 else ""))
    if bo["delta"] < min_gain:
        reasons.append(f"выигрыш вне выборки {bo['delta']:+.4f} < {min_gain:+.4f}")
    if not guard["ok"]:
        reasons.append(f"страта {guard['name']} теряет вне выборки ({guard['delta']:+.4f})")
    rule = not reasons
    return rule, reasons + [r for r, bad in blocks.items() if bad]


# ---- ответы и отчёт ------------------------------------------------------------------------------------------------------
def load_answers(path, log=print) -> tuple[pd.DataFrame, list]:
    """answers.csv бенчмарка (или псевдотеста): без маркушевых структур; недостающие колонки — по умолчанию (cls —
    один класс 'all', weight — 1, страты — пусто). → (ответы, список недостающих колонок)."""
    a = pe.clean_answers(pd.read_csv(path, dtype={"molecule_id": str, "cls": str}), log=log)
    missing = [c for c in ("cls", "weight", "source_split", "polarity") if c not in a]
    a["cls"] = a["cls"].fillna("").astype(str) if "cls" in a else "all"
    a["weight"] = pd.to_numeric(a["weight"], errors="coerce").fillna(1.0).astype(float) if "weight" in a else 1.0
    for c in ("source_split", "polarity"):
        a[c] = a[c].fillna("").astype(str) if c in a else ""
    a["molecule_id"] = a["molecule_id"].astype(str)
    return a.reset_index(drop=True), missing


def sanitize(x):
    """JSON без NaN / numpy-типов."""
    if isinstance(x, dict):
        return {str(k): sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    return x


def exact(v) -> str:
    """Значение для флага / правки сборщика без округления (repr float — ровно то θ, что оценено: цель кусочно
    постоянна, границы ничьих слияния — в конкретных значениях)."""
    return repr(float(v)) if isinstance(v, float) else str(v)


def ship_notes(rec: dict, p0: dict, pc_reorder: bool = False) -> list[str]:
    """Как отправить θ: флаг prepare_kaggle_e006 или правка сборщика — по каждому параметру, отличному от θ0 (чего
    нет в ноутбуке E006 — открытые вопросы компоненты C переигровки); значения — без округления. pc_reorder — дамп с
    pc_raw (supports['pc_reorder']): λ θ — ICE_LAM / GL_LAM ноутбука целиком, вместе с перестановкой списка PubChem;
    без него переигровка меняет λ только в fuse2 и оверлее."""
    ch = {k for k in rec if k in p0 and rec[k] != p0[k]}
    notes = []
    if ch & {"alpha", "krr"}:
        notes.append(f"alpha / krr ({exact(rec.get('alpha'))} / {exact(rec.get('krr'))}): флага нет — правка "
                     f"`ALPHA, KRR = 0.6, 3.0` ячейки fuse2 (оверлей и финальная перестановка берут их оттуда)")
    if "gl_lam_final" in ch:
        notes.append(f"gl_lam_final: флага нет — правка `GL_LAM` ({exact(rec['gl_lam_final'])}) ячейки ICEBERG / GLACIER "
                     f"(`GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = …`); переигровка меняла её целиком: перестановка "
                     f"списка PubChem до гейта, GLACIER ячейки fuse2, оверлей" if pc_reorder else
                     f"gl_lam_final {exact(rec['gl_lam_final'])} ≠ GL_LAM: дамп без pc_raw — в переигровке он только в "
                     f"GLACIER ячейки fuse2 и в оверлее, перестановка списка PubChem (ячейка ICEBERG / GLACIER) — при "
                     f"прежнем GL_LAM: правка GL_LAM целиком не проверена, нужна отдельная константа GL_LAM_FINAL в "
                     f"ячейке fuse2 и в оверлее")
    if "ice_lam_fallback" in ch:
        notes.append(f"ice_lam_fallback: флага нет — правка `ICE_LAM` ({exact(rec['ice_lam_fallback'])}) ячейки "
                     f"настройки (`TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = …`); переигровка меняла её целиком: перестановка "
                     f"списка PubChem до гейта, запасной ICE оверлея (ячейка fuse2 — при CELL19_ICE)" if pc_reorder else
                     f"ice_lam_fallback {exact(rec['ice_lam_fallback'])} ≠ ICE_LAM: дамп без pc_raw — в переигровке "
                     f"только запасной ICE оверлея, перестановка списка PubChem — при прежнем ICE_LAM: нужна отдельная "
                     f"константа запасного ICE в оверлее")
    if "window" in ch:
        notes.append(f"окно {rec['window']}: флага нет — правка `'window': 40` ячейки финальной перестановки"
                     + ("" if int(rec["window"]) in (40, 80) else "; она допускает только 40 / 80"))
    if "rank2_mode" in ch:
        notes.append({"off": "rank2_mode off: сборка без --e2rank2", "rank2": "rank2_mode rank2: --e2rank2"}.get(
            rec["rank2_mode"], f"rank2_mode {rec['rank2_mode']}: в ячейке E2RANK2 такого режима нет"))
    if "gl_without_ice" in ch:
        notes.append("gl_without_ice: в ноутбуке ветка GLACIER требует и ICE (`if ice and gl`)")
    if "covered" in ch:
        notes.append({"final": "covered final: --gl-covered-only final", "none": "covered none: без --gl-covered-only"}.get(
            rec["covered"], "covered gl (только у GLACIER): в сборщике лишь --gl-covered-only final"))
    if "beta_gap" in ch:
        notes.append(f"beta_gap: --ours-gap-beta {exact(rec['beta_gap'])}")
    if ch & {"beta_gl", "beta_ice"}:
        bg, bi = float(rec.get("beta_gl") or 0), float(rec.get("beta_ice") or 0)
        had_all = float(p0.get("beta_gl") or 0) > 0       # θ0 с --ours-all-beta: OURS_ALL_BETA важнее OURS_NOGL_BETA
        notes.append(f"beta_gl = beta_ice: --ours-all-beta {exact(bg)}" if bg > 0 and abs(bg - bi) <= 1e-12
                     else f"beta_ice без beta_gl: --ours-nogl-beta {exact(bi)}"
                     + ("; убрать --ours-all-beta (OURS_ALL_BETA важнее OURS_NOGL_BETA)" if had_all else "")
                     if bg == 0 and bi > 0
                     else "beta_gl > 0 и ≠ beta_ice: в ноутбуке β OURS у строк с GLACIER — только OURS_ALL_BETA (общий "
                          "со строками без GLACIER), нужен отдельный OURS_GL_BETA" if bg > 0
                     else "β OURS вне пробелов 0: без --ours-all-beta / --ours-nogl-beta")
    if ch & set(SPACE["B"]):
        notes.append(STAGE_B_WARNING)
    return notes


def fmt(x, nd=4, sign=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def fmt_v(v) -> str:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def report_md(res: dict) -> str:
    """Отчёт markdown по результату (тот же словарь, что JSON)."""
    L = []
    c = res["config"]
    L.append(f"# Подбор констант слияния, этап {c['stage']}: `{Path(res['dump']).name}`")
    L.append("")
    L.append(f"- Дамп `{res['dump']}` (sha256 {res['dump_sha256'][:12]}…), ответы `{res['answers']}`: "
             f"{res['n_molecules']} молекул, в дампе {res['n_in_dump']}; meta дампа: {res['dump_meta'] or '—'}.")
    if res["missing_columns"]:
        L.append(f"- В ответах нет колонок {', '.join(res['missing_columns'])}: по умолчанию (cls — один класс, "
                 f"weight — 1, страты — пусто).")
    L.append(f"- Классы: {res['classes']}; доли классов цели: {res['shares']}.")
    L.append(f"- Цель — взвешенный MRR@25 итогового списка (после rank2 и FILL). θ0: цель {fmt(res['objective0'], sign=False)}, "
             f"невзвешенный MRR {fmt(res['mrr0'], sign=False)}; rank2 θ0 — {res['theta0']['rank2_mode']}.")
    L.append(f"- Ветки финальной перестановки при θ0 (окно {res['theta0']['window']}): {res['branch_hist']}.")
    v = res["verify"]
    L.append("- Сверка переигровки с дампом: " + ", ".join(f"{k} {x}" for k, x in v.items() if k != "skipped")
             + (f"; пропущено: {', '.join(v['skipped'])}" if v.get("skipped") else "") + ".")
    if c["stage"] == "B":
        L.append(f"- **{STAGE_B_WARNING}**" + (" (дамп собран с --holdout-models)" if res["dump_meta"].get("holdout_models")
                                                else ""))
    lk = res["leak"]
    L += ["", "## Утечки масок (по ключу метрики)", "",
          f"Жёстких {lk['n_hard']} (класс 3 — Engine 2 / OURS / PubChem, класс 2b — Engine 2"
          + ("; Engine 1 без сгенерированных — base_gen дампа" if lk["e1_gen"] else "") + "); справка — где ответ законен "
          "или источник не различить" + ("" if lk["e1_gen"] else " (Engine 1: в дампе нет base_gen — сгенерированные не "
                                         "отличить)") + ".", ""]
    rows = [(k, cl, n, mids) for k, tab in (("**утечка**", lk["hard"]), ("справка", lk["info"]))
            for cl, d in sorted(tab.items()) for n, mids in sorted(d.items())]
    if rows:
        L += ["| | класс | список | молекул | например |", "|---|---|---|---|---|"]
        L += [f"| {k} | {cl} | {n} | {len(mids)} | {', '.join(mids[:5])} |" for k, cl, n, mids in rows]
    else:
        L.append("Ответов классов 2b / 3 в списках нет." if any(cl in LEAK_HARD for cl in res["classes"])
                 else "Классов 2b / 3 в ответах нет — проверять нечего.")
    mc = lk.get("mask_check")
    if mc:
        L += ["", f"Replay.mask_check (`{res['config']['mask']}`, ключей c2b {mc['n_c2b']}, c3 {mc['n_c3']}): утечки "
              f"{mc['leaks'] or 0} (стоп, как жёсткие), Engine 1 без base_gen — не отличить от генерации: "
              f"{mc['unverified'] or 0}; дошло до производных списков {mc['reached'] or 0}."]
    L += ["", "## Ворота (знаки известных эффектов LB)", "",
          f"Строгие — эффект LB >= {LB_TIE} (правило §18): провал при неверном знаке Δ; мягкие — провал, только если 95% ДИ "
          f"целиком с неверной стороны (иначе WARN).", "",
          "| | сравнение | LB | нужен знак | строгость | Δ цели | 95% ДИ | Δ MRR | лучше / хуже | итог |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["gate"]:
        L.append(f"| {g['name']} | {g['what']} | {g['lb']} | {'−' if g['want'] < 0 else '+'} | {g['kind']} | "
                 f"{fmt(g['delta'])} | [{fmt(g['lo'])}, {fmt(g['hi'])}] | {fmt(g['delta_mrr'])} | "
                 f"{g['better']} / {g['worse']} | {g['status']} |")
    L.append("")
    for g in res["gate"]:
        if g["strata"]:
            L.append(f"- {g['name']} по стратам (Δ MRR): " + "; ".join(
                f"{s['col']}={s['level']} {fmt(s['delta'])} (n {s['n']})" for s in g["strata"]))
    L.append("")
    stop = [x for x, ok in (("ворота НЕ пройдены", res["gate_pass"]), ("утечка масок", res["leak_pass"])) if not ok]
    warn = [g["name"] for g in res["gate"] if g["status"] == "WARN"]
    L.append(("Ворота пройдены, утечек нет" + (f" (WARN: {', '.join(warn)})" if warn else "") + ".") if not stop else
             f"**{'; '.join(stop).capitalize()}** — бенчмарк не годится для подбора" +
             (" (--force: подбор продолжен, рекомендации не будет)." if res["forced"] else "; подбор не запускался."))
    if "space" not in res:
        return "\n".join(L) + "\n"
    L += ["", "## Пространство поиска", "", "| параметр | вид | θ0 | диапазон / варианты | ветка | молекул | статус |",
          "|---|---|---|---|---|---|---|"]
    for sp in res["space"]:
        rng = f"[{fmt_v(sp['lo'])}, {fmt_v(sp['hi'])}]" if "lo" in sp else ", ".join(fmt_v(v) for v in sp["choices"])
        rng += f" (слиты: {sp['merged']})" if sp.get("merged") and not sp["frozen"] else ""
        L.append(f"| {sp['name']} | {sp['kind']} | {fmt_v(sp['theta0'])} | {rng} | {sp['branch']} | {sp['n_branch']} | "
                 f"{'заморожен: ' + sp['frozen'] if sp['frozen'] else 'подбирается'} |")
    if not res.get("folds"):
        L += ["", f"**Подбора нет:** {'; '.join(res['reasons'])}."]
        return "\n".join(L) + "\n"
    sel = res["selection"]
    L += ["", "## Вложенная проверка на половинах", "",
          f"Повторов разбиения {c['repeats']} (× 2 половины; страты: {', '.join(c['split_strata']) or '—'}), по "
          f"{c['trials']} проб на половине "
          f"(TPE multivariate + group, n_startup {c['n_startup']}, seed {c['seed']}); θ* — лучшая проба и медиана лучших "
          f"{c['top_frac']:.0%}; итоговое исследование на всех молекулах — {c['final_trials']} проб.", "",
          "| вариант θ* | s | Δ вне выборки (ср. ± SD) | доля > 0 | Δ в выборке | оптимизм |", "|---|---|---|---|---|---|"]
    for o in sel["options"]:
        mark = " **←**" if o["option"] == sel["chosen"] else "" if o["option"] in sel["candidates"] else " (вне --options)"
        L.append(f"| {o['selector']}{mark} | {o['shrink']} | {fmt(o['oos_mean'])} ± {fmt(o['oos_sd'], sign=False)} | "
                 f"{o['oos_pos_share']:.2f} | {fmt(o['in_mean'])} | {fmt(o['optimism'])} |")
    k = len(sel["candidates"])
    L += ["", (f"Вариант и s выбраны из {k} (--options) по тем же Δ вне выборки, что ниже идут в бутстрап: решение — по "
               f"нижней границе с поправкой Бонферрони (перцентиль {2.5 / k:.3g})." if k > 1 else
               f"Вариант задан заранее (--options {sel['chosen']}): поправки на выбор нет."), "",
          "Разброс θ* (выбранный вариант, без сжатия) между фолдами:", ""]
    for n, m in res["movement"].items():
        L.append(f"- {n}: " + (f"q25 {fmt_v(m['q25'])}, медиана {fmt_v(m['q50'])}, q75 {fmt_v(m['q75'])}" if "q50" in m
                               else ", ".join(f"{k} × {v}" for k, v in m["counts"].items())))
    o = res["oos"]
    L += ["", f"Вне выборки (по молекулам, среднее по повторам): Δ цели {fmt(o['delta'])}, 95% ДИ [{fmt(o['lo'])}, "
          f"{fmt(o['hi'])}], нижняя граница с поправкой на выбор {fmt(o['lo_sel'])} (бутстрап {c['boot']}, страты: "
          f"{', '.join(c['boot_strata']) or '—'}), доля ресэмплов > 0 {fmt(o['p_pos'], 3, False)}; Δ MRR "
          f"{fmt(o['delta_mrr'])}; лучше / хуже {o['better']} / {o['worse']}.",
          f"Страта {res['guard']['name']}: " + (f"Δ цели {fmt(res['guard']['delta'])}, Δ MRR {fmt(res['guard']['delta_mrr'])} "
                                               f"(n {res['guard']['n']})" if res['guard']['n'] else "молекул нет (условие не проверяется)") + "."]
    if res["alt_weights"]:
        L += ["", "Другие доли классов (устойчивость; нужно Δ >= 0 вне выборки и в выборке):", "",
              "| доли | Δ вне выборки | 95% ДИ | Δ в выборке | итог |", "|---|---|---|---|---|"]
        for a in res["alt_weights"]:
            L.append(f"| {a['weights']} | {fmt(a.get('oos'))} | [{fmt(a.get('lo'))}, {fmt(a.get('hi'))}] | "
                     f"{fmt(a.get('in_sample'))} | {'ok' if a['ok'] else a.get('error') or 'хуже θ0'} |")
    f = res["final"]
    L += ["", "## Рекомендация", "",
          ("**Рекомендовать** θ ниже (одна проба LB)." if res["recommend"] else
           "**Не рекомендовать:** " + "; ".join(res["reasons"]) + ". В LB — θ0."), "",
          "Пригодность дампа: " + "; ".join(f"{k} {'ok' if x['ok'] else '**нет**'} ({x['note']})"
                                            for k, x in res["provenance"].items()) + ".", "",
          f"| параметр | θ0 | θ* (все молекулы, {sel['chosen'].split('@')[0]}) | θ (сжатие s = "
          f"{sel['chosen'].split('@')[1]}) | молекул меняет | θ итог |", "|---|---|---|---|---|---|"]
    for sp in res["space"]:
        n = sp["name"]
        im = f["impact"].get(n)
        ch = f"{im['n_changed']}" + (" → θ0" if im["reset"] else "") if im else "—"
        L.append(f"| {n} | {fmt_v(res['theta0_params'][n])} | {fmt_v(f['theta_star'][n])} | {fmt_v(f['theta_shrunk'][n])} | "
                 f"{ch} | {fmt_v(f['theta_rec'][n])} |")
    L += ["", f"«Молекул меняет» — у скольких молекул меняется итоговый список, если вернуть параметр к θ0; меньше "
          f"{c['min_branch']} — параметр возвращён к θ0 (на бенчмарке его действие не измерено)."]
    fi = f["in_sample"]
    L += ["", f"В выборке (все молекулы, оптимистично): цель {fmt(f['objective'], sign=False)}, Δ {fmt(fi['delta'])} "
          f"[{fmt(fi['lo'])}, {fmt(fi['hi'])}], MRR {fmt(f['mrr'], sign=False)} (θ0 {fmt(res['mrr0'], sign=False)}).", ""]
    if f["ship_notes"]:
        L += ["Как отправить (отличия от θ0, значения без округления):", ""] + [f"- {s}" for s in f["ship_notes"]] + [""]
    L += ["## По стратам", "", "| страта | уровень | n | MRR θ0 | MRR θ | Δ в выборке | Δ вне выборки | лучше / хуже вне выборки |",
          "|---|---|---|---|---|---|---|---|"]
    for s in res["strata"]:
        L.append(f"| {s['col']} | {s['level']} | {s['n']} | {fmt(s['mrr0'], sign=False)} | {fmt(s['mrr_rec'], sign=False)} | "
                 f"{fmt(s['d_in'])} | {fmt(s['d_oos'])} | {s['better_oos']} / {s['worse_oos']} |")
    return "\n".join(L) + "\n"


def write_out(res: dict, out: Path, report: Path, log=print) -> None:
    res = sanitize(res)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_md(res))
    log(f"→ {out}, {report}")


def strata_rows(answers: pd.DataFrame, cols, d) -> list[dict]:
    """Невзвешенный Δ по уровням страт (n, Δ)."""
    rows = []
    for col in cols:
        for lv in sorted(answers[col].astype(str).unique()):
            sel = (answers[col].astype(str) == lv).to_numpy()
            rows.append(dict(col=col, level=lv, n=int(sel.sum()), delta=float(np.mean(d[sel]))))
    return rows


# ---- главный проход ------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True, help="pseudo_dump.json (ключи дозаполнены pseudo_keys.py)")
    ap.add_argument("--answers", required=True, help="bench_answers.csv (или answers.csv псевдотеста)")
    ap.add_argument("--out", required=True, help="JSON результата")
    ap.add_argument("--report", default=None, help="отчёт markdown (по умолчанию — --out с .md)")
    ap.add_argument("--final-dump", default=None, help="pseudo_dump_final.json (по умолчанию — рядом с --dump)")
    ap.add_argument("--run-manifest", default=None, help="run_manifest.json прогона (по умолчанию — рядом с --dump)")
    ap.add_argument("--dump-run", default=None, help="pseudo_dump_run.json прогона (по умолчанию — рядом с --dump)")
    ap.add_argument("--mask", default=None,
                    help="bench_mask.json: ещё и контроль Replay.mask_check (кандидаты с ключом масок в списках-источниках)")
    ap.add_argument("--rank2", default=None, choices=pe.RANK2_MODES, help="режим rank2 прогона для старых дампов")
    ap.add_argument("--answer-key-col", default=None, help="колонка answers с готовым ключом метрики (metric_key)")
    ap.add_argument("--class-weights", default=CLASS_WEIGHTS, help=f"доли классов цели (по умолчанию {CLASS_WEIGHTS})")
    ap.add_argument("--alt-class-weights", default=ALT_CLASS_WEIGHTS,
                    help="другие доли классов для проверки устойчивости, наборы через ';' ('' — без проверки)")
    ap.add_argument("--strata", default=",".join(STRATA), help="колонки страт отчёта (branch — ветка при θ0)")
    ap.add_argument("--split-strata", default=",".join(SPLIT_STRATA), help="страты разбиения на половины")
    ap.add_argument("--boot-strata", default=",".join(BOOT_STRATA), help="страты бутстрапа")
    ap.add_argument("--stage", default="A", choices=("A", "B"))
    ap.add_argument("--allow-stage-b", action="store_true", help="разрешить этап B (гейт PubChem)")
    ap.add_argument("--params", default=None, help="подбирать только эти параметры этапа (через запятую)")
    ap.add_argument("--options", default=",".join(OPTIONS),
                    help="варианты θ* (отбор@сжатие), из которых выбирается лучший вне выборки; один — заданный заранее")
    ap.add_argument("--trials", type=int, default=800, help="проб на исследование половины")
    ap.add_argument("--final-trials", type=int, default=None, help="проб итогового исследования (по умолчанию --trials)")
    ap.add_argument("--repeats", type=int, default=10, help="повторов разбиения на половины")
    ap.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 1), help="процессов-исполнителей")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-startup", type=int, default=100, help="случайных проб TPE до модели")
    ap.add_argument("--top-frac", type=float, default=0.05, help="доля лучших проб для медианы θ*")
    ap.add_argument("--min-branch", type=int, default=30,
                    help="ветка короче — параметр заморожен; меняет итоговый список у меньшего числа молекул — к θ0")
    ap.add_argument("--boot", type=int, default=10000, help="ресэмплов бутстрапа")
    ap.add_argument("--min-gain", type=float, default=0.005, help="минимальный выигрыш вне выборки для рекомендации")
    ap.add_argument("--guard", default="source_split=npx", help="страта, которая не должна терять (колонка=значение)")
    ap.add_argument("--force", action="store_true", help="подбирать и при провале ворот / утечке масок (без рекомендации)")
    ap.add_argument("--no-verify", action="store_true", help="не сверять переигровку с дампом (Replay.verify)")
    ap.add_argument("--no-cell-check", action="store_true", help="сверка без ячейки rank2 в песочнице")
    args = ap.parse_args(argv)
    if args.stage == "B" and not args.allow_stage_b:
        ap.error("--stage B только с --allow-stage-b: " + STAGE_B_WARNING)
    if args.repeats < 1 or args.trials < 1:
        ap.error("--repeats и --trials >= 1")
    only = [p.strip() for p in args.params.split(",") if p.strip()] if args.params else None
    if only and set(only) - set(SPACE[args.stage]):
        ap.error(f"--params: {sorted(set(only) - set(SPACE[args.stage]))} не из этапа {args.stage}: {list(SPACE[args.stage])}")
    options = [o.strip() for o in args.options.split(",") if o.strip()]
    if not options or set(options) - set(OPTIONS):
        ap.error(f"--options: {sorted(set(options) - set(OPTIONS)) or 'пусто'} не из {list(OPTIONS)}")
    options = [o for o in OPTIONS if o in options]               # порядок предпочтения при равенстве — как в OPTIONS
    try:
        alt_sets = [(s.strip(), parse_weights(s)) for s in args.alt_class_weights.split(";") if s.strip()]
    except ValueError as e:
        ap.error(f"--alt-class-weights: {e}")
    t_start = time.time()
    out = Path(args.out)
    report = Path(args.report) if args.report else out.with_suffix(".md")
    final_trials = args.final_trials or args.trials
    dump = Path(args.dump)

    R = pe.Replay.from_path(args.dump, args.final_dump, rank2_mode=args.rank2)
    meta = {k: R.meta[k] for k in ("keys_mode", "bench", "holdout_models", "rdkit") if k in R.meta}
    if args.stage == "B":
        print(f"ВНИМАНИЕ. {STAGE_B_WARNING}" + (" (дамп собран с --holdout-models)" if meta.get("holdout_models") else ""))
        pcm, raw_fz = R.d.get("pc_meta") or {}, R.d.get("pc_raw_fz") or {}
        no_top = [m for m in R.mids if (R.L.get("pubchem") or {}).get(m) and m in pcm and pcm[m].get("fz_top") is None]
        meta["pc_no_fz_top"], meta["pc_no_fz"] = len(no_top), sum(1 for m in no_top if not raw_fz.get(m))
        if meta["pc_no_fz"]:
            print(f"ВНИМАНИЕ. у {meta['pc_no_fz']} молекул со списком PubChem нет ни pc_meta.fz_top, ни pc_raw_fz: rel "
                  f"гейта неизвестен — гейт не повторяется, этап B заморожен")
        elif no_top:
            print(f"у {len(no_top)} молекул со списком PubChem нет pc_meta.fz_top: rel гейта — по pc_raw_fz[0] (как "
                  f"ячейка: f·z исходного 1-го места)")
    rep = None if args.no_verify else R.verify(cell_check=not args.no_cell_check)
    answers, missing = load_answers(args.answers)
    if missing:
        print(f"в ответах нет колонок {missing}: по умолчанию (cls — один класс, weight — 1, страты — пусто)")
    R.answer_key_col = args.answer_key_col
    t = time.time()
    acc = R.accept(answers)                                  # ключи ответов → KEY_CACHE (колонка или RDKit), один раз
    answer_keys = {a: pe.KEY_CACHE.get(a) for sm in answers.smiles.astype(str) for a in sm.split(",") if a}
    print(f"ключи ответов: {len(answer_keys)} за {time.time() - t:.1f} с")
    theta0 = R.theta0()
    p0 = params_of(theta0)
    br = R.branches()                                        # ветки при θ0 (окно, ALPHA, KRR θ0)
    answers["branch"] = [br.get(m, "absent") for m in answers.molecule_id]
    shares = parse_weights(args.class_weights) if "cls" not in missing else {"all": 1.0}
    absent = sorted(set(answers["cls"]) - set(shares))
    if absent:
        print(f"классы без доли в --class-weights (вес 0): {absent}")
    obj = Objective(answers["cls"], answers["weight"], shares)
    live = obj.weights() > 0
    live_mids = [m for m, ok in zip(answers.molecule_id, live) if ok]
    counts = branch_counts(R, br, answers, live)
    space = build_space(args.stage, p0, counts, R.supports, min_branch=args.min_branch, only=only)
    strata_cols, split_cols, boot_cols = ([c for c in s.split(",") if c and c in answers and c not in missing]
                                          for s in (args.strata, args.split_strata, args.boot_strata))
    ctx = dict(dump=str(args.dump), final_dump=args.final_dump, rank2=args.rank2, answer_key_col=args.answer_key_col,
               answer_keys=answer_keys, answers=answers, shares=shares, space=space, p0=p0, theta0=theta0,
               n_startup=args.n_startup, top_frac=args.top_frac)
    tuner = Tuner(ctx, R)
    N, all_idx = len(answers), np.arange(len(answers))
    bcodes = codes_of(answers, boot_cols)
    t = time.time()
    rr0 = tuner.rr(p0, all_idx)
    print(f"θ0: цель {obj(rr0):.4f}, MRR {rr0.mean():.4f}; вся цепочка + RR: {(time.time() - t) * 1e3:.0f} мс на {N} молекул")
    fin0 = R.final(theta0)
    leak = leak_table(R, answers, acc, fin0)
    for kind, tab in (("УТЕЧКА", leak["hard"]), ("справка", leak["info"])):
        for cl, d in sorted(tab.items()):
            print(f"маски, {kind}: класс {cl} — " + ", ".join(f"{n} {len(v)}" for n, v in sorted(d.items())))
    leak["n_mask"] = 0
    if args.mask:                                            # по ключам масок (и вне ответов): утечки — стоп, как выше
        mc = R.mask_check(json.load(open(args.mask)), final=fin0)
        leak.update(mask_check=mc, n_mask=int(sum(mc["leaks"].values())))
    res = dict(dump=str(args.dump), dump_sha256=hashlib.sha256(dump.read_bytes()).hexdigest(),
               answers=str(args.answers), n_molecules=N, n_in_dump=int(answers.molecule_id.isin(set(R.mids)).sum()),
               dump_meta=meta, missing_columns=missing,
               classes={c: int(v) for c, v in sorted(Counter(answers["cls"]).items())}, shares=shares,
               config=dict(stage=args.stage, trials=args.trials, final_trials=final_trials, repeats=args.repeats,
                           seed=args.seed, n_startup=args.n_startup, top_frac=args.top_frac, min_branch=args.min_branch,
                           boot=args.boot, min_gain=args.min_gain, guard=args.guard, params=only, options=options,
                           mask=args.mask,
                           alt_class_weights=[s for s, _ in alt_sets], no_verify=bool(args.no_verify),
                           cell_check=not args.no_cell_check and not args.no_verify,
                           split_strata=split_cols, boot_strata=boot_cols, strata=strata_cols, shrinks=list(SHRINKS)),
               verify=rep if rep is not None else {"skipped": ["всё (--no-verify)"]},
               theta0={k: theta0[k] for k in SPACE["A"]} | {k: theta0[k] for k in SPACE["B"]},
               theta0_params={sp["name"]: p0[sp["name"]] for sp in space}, objective0=obj(rr0), mrr0=float(rr0.mean()),
               branch_hist=dict(sorted(Counter(answers["branch"]).items())), branch_counts=counts, leak=leak)

    # ---- ворота ----
    gates = []
    for i, (name, what, lb, lb_d, var, base) in enumerate(GATES):
        d = tuner.rr({**p0, **var}, all_idx) - tuner.rr({**p0, **base}, all_idx)
        b = boot(d, obj, bcodes, n_boot=args.boot, seed=study_seed(args.seed, 7, i))
        st, want = gate_status(b, lb_d), (1 if lb_d > 0 else -1)
        gates.append({"name": name, "what": what, "lb": lb, "want": want, "kind": "hard" if abs(lb_d) >= LB_TIE else "soft",
                      "delta": b["delta"], "lo": b["lo"], "hi": b["hi"], "p_pos": b["p_pos"], "delta_mrr": float(d.mean()),
                      "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "status": st,
                      "pass": st != "FAIL", "significant": bool(b["lo"] is not None and (b["lo"] > 0 if want > 0
                                                                                           else b["hi"] < 0)),
                      "strata": strata_rows(answers, strata_cols, d)})
        print(f"ворота {name} ({what}; LB {lb}; {gates[-1]['kind']}): Δ цели {b['delta']:+.4f} [{fmt(b['lo'])}, "
              f"{fmt(b['hi'])}], Δ MRR {d.mean():+.4f}, лучше / хуже {gates[-1]['better']} / {gates[-1]['worse']} → {st}")
    res.update(gate=gates, gate_pass=all(g["pass"] for g in gates), leak_pass=not leak["n_hard"] and not leak["n_mask"],
               forced=bool(args.force))
    leak_txt = (f"ответов классов 2b / 3 там, где их быть не должно, — {leak['n_hard']}"
                + (f"; кандидатов с ключом масок (--mask) — {leak['n_mask']}" if leak["n_mask"] else ""))
    stop = ([] if res["gate_pass"] else ["ворота не пройдены"]) + ([] if res["leak_pass"] else [f"утечка масок: {leak_txt}"])
    if stop and not args.force:
        print("; ".join(stop) + ": бенчмарк не годится для подбора — подбор не запускается (--force — продолжить)")
        res.update(recommend=False, reasons=stop)
        write_out(res, out, report)
        return 3

    # ---- пространство ----
    res["space"] = space
    act = [sp["name"] for sp in space if not sp["frozen"]]
    for sp in space:
        if sp["frozen"]:
            print(f"заморожен {sp['name']} = {fmt_v(sp['theta0'])}: {sp['frozen']}")
        elif sp.get("merged"):
            print(f"{sp['name']}: варианты слиты — {sp['merged']}")
    print(f"подбираются ({len(act)}): {', '.join(act) or '—'}")
    if not act:
        res.update(recommend=False, reasons=["все параметры этапа заморожены — подбирать нечего"],
                   theta_recommended=res["theta0_params"])
        write_out(res, out, report)
        return 0

    # ---- вложенная проверка на половинах + итоговое исследование ----
    labs = halves(codes_of(answers, split_cols), args.repeats, args.seed)
    tasks = [dict(key=("final",), train=all_idx, test=None, seed=study_seed(args.seed, 10 ** 6), n=final_trials)]
    for r, lab in enumerate(labs):
        for h in (0, 1):
            tasks.append(dict(key=("half", r, h), train=np.flatnonzero(lab == h), test=np.flatnonzero(lab != h),
                              seed=study_seed(args.seed, r, h), n=args.trials))
    t = time.time()
    got = run_tasks(ctx, tasks, args.procs, tuner)
    print(f"исследований {len(tasks)} ({args.trials} / {final_trials} проб) за {time.time() - t:.0f} с, процессов "
          f"{min(args.procs, len(tasks))}")

    folds, D = [], np.zeros((args.repeats, N))
    for r, lab in enumerate(labs):
        for h in (0, 1):
            g = got[("half", r, h)]
            test = np.flatnonzero(lab != h)
            oos, ins = {}, {}
            for o in OPTIONS:
                d = np.zeros(N)
                d[test] = np.asarray(g["options"][o]["rr_test"]) - rr0[test]
                oos[o], ins[o] = obj(d, test), g["options"][o]["train"] - g["value0"]
            folds.append(dict(repeat=r, half=h, n_train=int((lab == h).sum()), n_test=len(test), seed=g["seed"],
                              value0=g["value0"], best_value=g["best_value"], oos=oos, ins=ins,
                              theta_best={n: g["best"][n] for n in act}, theta_median={n: g["median"][n] for n in act}))
    opts = []
    for o in OPTIONS:
        v = np.array([f_["oos"][o] for f_ in folds])
        vi = np.array([f_["ins"][o] for f_ in folds])
        sel, s = o.split("@")
        opts.append(dict(option=o, selector=sel, shrink=float(s), oos_mean=float(v.mean()), oos_sd=float(v.std(ddof=1))
                         if len(v) > 1 else 0.0, oos_pos_share=float((v > 1e-12).mean()), in_mean=float(vi.mean()),
                         optimism=float(vi.mean() - v.mean())))
    cand = [o for o in opts if o["option"] in options]
    top = max(o["oos_mean"] for o in cand)
    chosen = next(o for o in cand if o["oos_mean"] >= top - 1e-12)
    sel, s = chosen["selector"], chosen["shrink"]
    for r, lab in enumerate(labs):
        for h in (0, 1):
            test = np.flatnonzero(lab != h)
            D[r, test] = np.asarray(got[("half", r, h)]["options"][chosen["option"]]["rr_test"]) - rr0[test]
    d_oos = D.mean(0)
    bo = boot(d_oos, obj, bcodes, n_boot=args.boot, seed=study_seed(args.seed, 8), n_sel=len(options))
    movement = {}
    for n in act:
        vals = [f_["theta_best" if sel == "best" else "theta_median"][n] for f_ in folds]
        kind = next(sp["kind"] for sp in space if sp["name"] == n)
        if kind in ("float", "log", "ordinal"):
            q = np.percentile(np.asarray(vals, dtype=float), [25, 50, 75])
            movement[n] = dict(q25=float(q[0]), q50=float(q[1]), q75=float(q[2]))
        else:
            movement[n] = dict(counts=dict(sorted(Counter(str(v) for v in vals).items())))
    gcol, _, gval = args.guard.partition("=")
    gsel = np.flatnonzero((answers[gcol].astype(str) == gval).to_numpy()) if gcol in answers else np.array([], int)
    guard = dict(name=args.guard, n=int(len(gsel)), delta=obj(d_oos, gsel) if len(gsel) else None,
                 delta_mrr=float(d_oos[gsel].mean()) if len(gsel) else None)
    guard["ok"] = guard["delta"] is None or guard["delta"] >= -1e-12

    g = got[("final",)]
    p_star = g["best" if sel == "best" else "median"]
    p_shr = shrink(p_star, p0, s, space)
    p_rec, imp = impact(R, p_shr, p0, theta0, space, live_mids, args.min_branch)
    for n, x in imp.items():
        print(f"{n}: возврат к θ0 меняет итоговый список у {x['n_changed']} молекул" + (" → θ0" if x["reset"] else ""))
    rr_rec = tuner.rr(p_rec, all_idx)
    bi = boot(rr_rec - rr0, obj, bcodes, n_boot=args.boot, seed=study_seed(args.seed, 9))
    alt = []
    for i, (txt, sh) in enumerate(alt_sets if "cls" not in missing else []):
        try:
            oa = Objective(answers["cls"], answers["weight"], sh)
        except ValueError as e:
            alt.append(dict(weights=txt, ok=False, error=str(e)))
            continue
        ba = boot(d_oos, oa, bcodes, n_boot=args.boot, seed=study_seed(args.seed, 11, i))
        ins = oa(rr_rec - rr0)
        alt.append(dict(weights=txt, oos=ba["delta"], lo=ba["lo"], hi=ba["hi"], in_sample=ins,
                        ok=bool(ba["delta"] >= -1e-12 and ins >= -1e-12)))
    prov = provenance(R, rep, args.run_manifest or dump.with_name("run_manifest.json"),
                      args.dump_run or dump.with_name("pseudo_dump_run.json"))
    stage_keys = [sp["name"] for sp in space]
    same = all(p_rec[k] == p0[k] for k in stage_keys)
    rule, reasons = decide(bo, guard, args.min_gain, {
        "ворота не пройдены (--force)": not res["gate_pass"],
        f"утечка масок ({leak_txt}; --force)": not res["leak_pass"],
        "θ совпадает с θ0": same,
        f"θ со сжатием не лучше θ0 на всех молекулах (в выборке {bi['delta']:+.4f})": not same and bi["delta"] <= 1e-12,
        "при других долях классов хуже θ0: " + ", ".join(a["weights"] for a in alt if not a["ok"]):
            any(not a["ok"] for a in alt),
        "дамп не годится для рекомендации: " + "; ".join(f"{k} — {x['note']}" for k, x in prov.items() if not x["ok"]):
            any(not x["ok"] for x in prov.values())})
    recommend = not reasons
    rec = {k: p_rec[k] for k in stage_keys}
    strata = []
    for col in ["все"] + strata_cols:
        levels = ["все"] if col == "все" else sorted(answers[col].astype(str).unique())
        for lv in levels:
            m = np.ones(N, bool) if col == "все" else (answers[col].astype(str) == lv).to_numpy()
            strata.append(dict(col=col, level=lv, n=int(m.sum()), mrr0=float(rr0[m].mean()), mrr_rec=float(rr_rec[m].mean()),
                               d_in=float((rr_rec - rr0)[m].mean()), d_oos=float(d_oos[m].mean()),
                               better_oos=int((d_oos[m] > 1e-12).sum()), worse_oos=int((d_oos[m] < -1e-12).sum())))
    res.update(
        folds=folds, selection=dict(options=opts, candidates=options, chosen=chosen["option"]), movement=movement,
        oos=dict(bo, delta_mrr=float(d_oos.mean()), better=int((d_oos > 1e-12).sum()), worse=int((d_oos < -1e-12).sum())),
        guard=guard, alt_weights=alt, provenance=prov,
        final=dict(seed=g["seed"], n_trials=g["n_trials"], best_value=g["best_value"], value0=g["value0"],
                   theta_star={k: p_star[k] for k in stage_keys}, theta_shrunk={k: p_shr[k] for k in stage_keys},
                   impact=imp, theta_rec=rec, theta_rec_full=to_theta(p_rec, theta0),
                   objective=obj(rr_rec), mrr=float(rr_rec.mean()), in_sample=bi,
                   ship_notes=ship_notes(rec, p0, bool(R.supports.get("pc_reorder")))),
        rule_pass=rule, recommend=recommend, reasons=reasons,
        theta_recommended=rec if recommend else res["theta0_params"], strata=strata)
    print(f"выбрано {chosen['option']}: Δ вне выборки {bo['delta']:+.4f} [{fmt(bo['lo'])}, {fmt(bo['hi'])}], с поправкой "
          f"на выбор из {len(options)} — от {fmt(bo['lo_sel'])}, в выборке {bi['delta']:+.4f}; страта {args.guard}: "
          f"{fmt(guard['delta'])}")
    print("РЕКОМЕНДОВАТЬ: " + json.dumps(sanitize(rec), ensure_ascii=False) if recommend
          else "не рекомендовать: " + "; ".join(reasons))
    write_out(res, out, report)
    print(f"всего {time.time() - t_start:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
