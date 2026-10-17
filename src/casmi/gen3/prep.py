"""Этап P трека A (класс 3): запросы чистой выборки, контроли и домен → всё, что нужно FRIGID (A2) и оценке (A3).

Обёртка над casmi.e1.sim (World, make_task, DropPool, сырые пики, Engine.run с банком H) — docs/class3-plan.md §2, §5.
Вселенная — casmi.gen3.clean.universe (отложенный фолд H ∪ split_holdout, без val_*, без ключей групп casmi-e1sim-s*,
на которых обучен ранкер E1-lite, без --exclude-keys), шард — blake2b("sim:" + ключ) % n_shards, как у симуляции.
Наборы запросов (set):
  clean   — класс 3 на структурах exclude-list FRIGID (декодер их не видел): режим C3a — из пула убраны истинная и её дубли
            v14 (как класс 3 симуляции E1), режим C3b (--c3b) — ещё все структуры с Tanimoto ≥ --c3b-tan к истинной
            (отобранные биты): их строки пула в окне ±30 ppm и их спектры в библиотеке (аналоги и родители генерации);
  twin    — двойники clean (--twin-classes, по умолчанию 2 и 1): та же структура и те же спектры запроса, но истинная
            остаётся в базе — класс 2 (спектры структуры скрыты, структура в пуле) и класс 1 (где у структуры есть спектры
            в другой библиотеке); pair_gid — gid чистой пары. Сопоставимые отрицательные для гейта: отличаются от clean
            только наличием истинной в базе, а не популяцией (clean — структуры тест/вал MSG/NPLIB1);
  control — классы 1/2 (поровну) вне exclude-list, только режим np (спектры публичных библиотек; структуры без них
            пропускаются, --ctrl-mode any — как раньше): цена ложной вставки и ложные срабатывания гейта;
  domain  — структуры наших сплитов (--domain ИМЯ=ФАЙЛ, по умолчанию npx — timsTOF NP): только логиты H → качество FP
            в целевом домене (поправка на домен p1); Engine.run не запускается.
На запрос (clean/control): Engine.run (E1-lite, генерация R0) → скоры ранкера (--ranker, иначе fz) → базовый список
(пул + сгенерированные, как m4) и список пула, ранги истинной, формулы top-3 списка, признаки гейта; R1 — casmi.gen3.edits
.derive_r от тех же родителей-аналогов (sim ≥ 0.3, первые --r1-parents), продукты по f·z логитов H; вставляемые продукты R1
не пересекаются с первыми 25 базового списка (ни по ключу метрики, ни по стандартному IK14 их SMILES); обратный оракул —
N1(T) по R1 ∩ стандартизованные SMILES пула (есть ли родитель на одну правку и среди родителей ли он); истинный ecfp4
(функция FRIGID), покрытие отбора fp_bits, Tanimoto условия к истинному для сетки правил (порог логита / top-N).
Продукты шарда k: c3_queries_s<k>.parquet (строка на запрос), c3_z_s<k>.npz (gid, z — логиты H float16),
c3_cands_s<k>.parquet (первые --top-cands списка: ключ, SMILES, формула, скор, fz, is_gen, метка), c3_window_s<k>.parquet
(все ключи окна после удаления — дедуп сэмплов FRIGID), c3_r1_s<k>.parquet (продукты R1, первые --r1-keep по fz),
prep_s<k>.json (рецепт, счётчики, покрытие K3, правила условия, полнота R0/R1, время).

  python -m casmi.e1.sim prepare --train train.parquet --pool POOL --work WORK
  python -m casmi.gen3.prep run --work WORK --out OUT --train train.parquet --bank H/holdout_H.pt --split e1_split.parquet \
      --ranker ranker_e1lite.pkl --frigid-exclude exclude_inchikeys.csv --seen-groups '…/groups_s*.parquet' \
      --domain npx=splits/npx.parquet --shard 0 --n-shards 2
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1 import chem, sim
from casmi.gen3 import clean, cond, edits
from casmi.gen3 import evalc3 as ev

GROUP_X = ["lib_grp_max", "ap_grp_max", "top_sim_np", "n_analog_hi", "fz_grp_ent", "fz_grp_gap", "n_formula",
           "q_npeaks", "n_query"]
COND_THRS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0)
COND_TOPNS = (32, 48, 64, 96, 128)
_G: dict = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@dataclass
class PrepCfg:
    n_clean: int = 250
    n_ctrl: int = 250
    n_domain: int = 150
    shard: int = 0
    n_shards: int = 1
    seed: int = 0
    w_np: float = 2.0
    p_enveda: float = 0.5
    c3b: bool = True
    c3b_tan: float = 0.7
    twin_classes: tuple = (2, 1)
    ctrl_mode: str = "np"
    r1_parents: int = 6
    r1_per_parent: int = 300
    r1_max_total: int = 600
    r1_keep: int = 50
    top_cands: int = 100
    min_peaks: int = 3
    ppm_consistent: float = 10.0


# ------------------------------------------------------------------------------------------------ захват логитов
class CaptureBank:
    """Банк FPNet, запоминающий выходы logits_el (Engine.run зовёт его дважды: спектры по одному, затем объединённые)."""

    def __init__(self, bank):
        self.bank = bank
        self.calls: list = []

    def logits_el(self, items, bs=64):
        r = self.bank.logits_el(items, bs)
        self.calls.append(r)
        return r

    def __getattr__(self, name):
        return getattr(self.bank, name)


def make_engine(W, bank, cfg_kw: dict | None = None):
    """Engine с запоминанием последних аналогов (родители генерации R0 → родители R1)."""
    from casmi.e1.engine import Engine, EngineCfg

    class CaptureEngine(Engine):
        last_analogs: list = []

        def analogs(self, *a, **k):
            r = super().analogs(*a, **k)
            self.last_analogs = r
            return r

    return CaptureEngine(W.L, W.P, W.tfp, EngineCfg(generate=True, **(cfg_kw or {})), bank, verbose=False)


def query_logits(bank, spectra: list, max_spec: int = 16) -> np.ndarray:
    """z_avg ветки M Engine.run: 0.5 · (среднее логитов спектров по одному + среднее объединённых по полярности)."""
    from casmi.e1 import fpnet
    from casmi.e1.spectra import merge_spectra

    spectra = spectra[:max_spec]
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']),
                            ce=float(s['ce']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                            n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s['mode'] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
        prec = float(np.median([s['prec'] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
        adducts = [s['adduct'] for s in grp]
        ad = max(set(adducts), key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return 0.5 * (zs.mean(0) + zm.mean(0))


# ------------------------------------------------------------------------------------------------ план
def weighted_order(cand: np.ndarray, is_np: np.ndarray, w_np: float, rng) -> np.ndarray:
    w = np.where(is_np, w_np, 1.0)
    return cand[np.argsort(-(rng.random(len(cand)) ** (1.0 / w)), kind="stable")]


def twin_task(W, t: dict, cls: int, scfg) -> dict | None:
    """Двойник чистого запроса t: те же спектры и режим, истинная в базе. Класс 2 — скрыты все спектры структуры
    (exclude_sid), класс 1 — как sim.make_task (np: скрыта библиотека-источник; enveda: только спектры запроса); если
    других спектров нет — None."""
    rows_all = W.group_rows(t["sid"])
    if cls == 1:
        hide = t["rows"] if (t["mode"] == "enveda" or scfg.np_class1 == "query") else rows_all[W.L.lib[rows_all] == t["src_lib"]]
        hide = np.sort(hide)
        if len(np.setdiff1d(rows_all, hide)) == 0:
            return None
    else:
        hide = rows_all
    out = dict(t)
    out.update(set="twin", cls=int(cls), cls_req=int(cls), hide=np.asarray(hide, np.int64),
               exclude_sid=int(t["sid"]) if cls >= 2 else -1, n_rest=int(len(rows_all) - len(hide)),
               drop=np.zeros(0, np.int64), pair_gid=int(t["gid"]))
    return out


def plan(W, ok: np.ndarray, member: np.ndarray, domain: dict, cfg: PrepCfg, excl: set) -> tuple[list, Counter]:
    """Задания шарда: clean (класс 3) с двойниками twin сразу за каждым, control (классы 1/2), domain (только логиты).
    member — маска exclude-list. При ctrl_mode == np запросы clean и control берутся из публичных библиотек (p_enveda 0),
    control без таких спектров пропускается."""
    rng = np.random.default_rng([cfg.seed, cfg.shard, 31])
    shard = sim.shard_of(W.st_key, cfg.n_shards) == cfg.shard
    p_env = 0.0 if cfg.ctrl_mode == "np" else cfg.p_enveda
    scfg = sim.SimCfg(seed=cfg.seed, shard=cfg.shard, n_shards=cfg.n_shards, w_np=cfg.w_np, p_enveda=p_env,
                      min_peaks=cfg.min_peaks, ppm_consistent=cfg.ppm_consistent)
    sets = [("clean", np.flatnonzero(ok & member & shard), cfg.n_clean, None)]
    sets.append(("control", np.flatnonzero(ok & ~member & shard), cfg.n_ctrl, None))
    has_q = np.bincount(W.L.sid[W.elig], minlength=W.n_st)[:W.n_st] > 0
    for name, dmask in domain.items():
        sets.append(("domain", np.flatnonzero(dmask & shard & has_q), cfg.n_domain, name))
    tasks, skipped = [], Counter()
    for set_name, cand, n_max, dom in sets:
        order = weighted_order(cand, W.struct_np[cand], cfg.w_np, rng)
        n = 0
        for sid in order:
            if n >= n_max:
                break
            tv14 = sim.key_v14(W.st_smiles[sid])
            if tv14 is None or tv14 in excl:
                skipped[f"{set_name}:v14"] += 1
                continue
            cls_req = 3 if set_name != "control" else int(rng.choice([1, 2]))
            t = sim.make_task(W, int(sid), cls_req, rng, scfg)
            if t is None:
                skipped[f"{set_name}:no_query"] += 1
                continue
            if set_name == "control" and cfg.ctrl_mode == "np" and t["mode"] != "np":
                skipped["control:no_np_spectra"] += 1
                continue
            t.update(set=set_name, dom=dom or "", tv14=tv14, gid=cfg.shard * sim.GID_STRIDE + len(tasks), pair_gid=-1)
            t["drop"] = (np.unique(np.concatenate([W.pids_of(t["key"]), W.pids_of(tv14)])) if t["cls"] == 3
                         else np.zeros(0, np.int64))
            tasks.append(t)
            n += 1
            if set_name == "clean":
                for c in cfg.twin_classes:
                    tw = twin_task(W, t, int(c), scfg)
                    if tw is None:
                        skipped[f"twin{c}:no_other_spectra"] += 1
                        continue
                    tw["gid"] = cfg.shard * sim.GID_STRIDE + len(tasks)
                    tasks.append(tw)
    return tasks, skipped


# ------------------------------------------------------------------------------------------------ один запрос
def c3b_extra(W, E, sid: int, target: float, thr: float) -> tuple[np.ndarray, np.ndarray, int]:
    """C3b: строки пула окна ±ppm_fallback и спектры структур train в окне аналогов с Tanimoto ≥ thr к истинной."""
    q = W.tfp[sid]
    win = E.pool.window(target, E.cfg.ppm_fallback)
    drop = win[clean.tanimoto_packed(q, W.P.fp_packed[win]) >= thr] if len(win) else np.zeros(0, np.int64)
    rep = E.rep
    lo = np.searchsorted(rep["mass"], target - E.cfg.search.analog_win, "left")
    hi = np.searchsorted(rep["mass"], target + E.cfg.search.analog_win, "right")
    usid = np.unique(rep["sid"][lo:hi])
    usid = usid[usid >= 0]
    near = usid[clean.tanimoto_packed(q, W.tfp[usid]) >= thr] if len(usid) else usid
    rows = (np.concatenate([W.rows_of_sid(int(s)) for s in near]) if len(near) else np.zeros(0, np.int64))
    return drop.astype(np.int64), rows.astype(np.int64), int(len(near))


def _ranked_lists(C, score, is_gen):
    order = np.lexsort((np.arange(len(score)), -np.asarray(score, np.float64)))
    keys = [C.key[i] for i in order]
    full = ev.dedup(keys)
    pool = ev.dedup([C.key[i] for i in order if not is_gen[i]])
    gen = ev.dedup([C.key[i] for i in order if is_gen[i]])
    return order, full, pool, gen


def run_variant(task: dict, variant: str, spectra, target, mask0) -> dict:
    """Engine.run одного режима (a — C3a/контроль, b — C3b) → поля записи, кандидаты, окно, продукты R1."""
    from casmi.e1.engine import COL, FEATURES

    W, E, cfg = _G["W"], _G["E"], _G["cfg"]
    pool0, rep0 = E.pool, E.rep
    mask = mask0.copy()
    drop = task["drop"]
    n_near = 0
    try:
        if task["cls"] == 1:
            rp = sim.patched_rep(W, E, task["hide"], _G["rep_pos"], mask)
            if rp is not None:
                E.rep = rp
        if task["cls"] == 3:
            if variant == "b":
                d2, rows, n_near = c3b_extra(W, E, task["sid"], target, cfg.c3b_tan)
                drop = np.unique(np.concatenate([drop, d2]))
                mask[rows] = True
            E.pool = sim.DropPool(pool0, drop)
        E.bank.calls.clear()
        C, X, info = E.run(spectra, target, exclude=mask, exclude_sid=task["exclude_sid"], drop_pid=-1)
        calls = list(E.bank.calls)
        win = E.pool.window(target, E.cfg.ppm_win)
        if len(win) == 0:
            win = E.pool.window(target, E.cfg.ppm_fallback)
        win_keys = sorted({str(W.P.key[p]) for p in win})
        analogs = list(E.last_analogs)
    finally:
        E.pool, E.rep = pool0, rep0
    assert len(calls) >= 2, "банк FPNet не вызван (нет банка?)"
    z = 0.5 * (calls[-2][0].mean(0) + calls[-1][0].mean(0))
    y = sim.labels_v14(C.key, C.smiles, task["key"], task["tv14"])
    is_gen = np.asarray(C.is_gen) > 0.5
    score = _score(X, FEATURES)
    order, full, pool, gen = _ranked_lists(C, score, is_gen)
    tk = {task["key"], task["tv14"]}
    pos_keys = {C.key[i] for i in np.flatnonzero(y > 0)} | tk
    rec = {}
    p = variant + "_"
    rec[p + "n_cand"] = int(len(C.key))
    rec[p + "n_pool_u"], rec[p + "n_gen_u"] = len(pool), len(gen)
    rec[p + "t_full"] = ev.first_rank(full, pos_keys)
    rec[p + "t_pool"] = ev.first_rank(pool, pos_keys)
    rec[p + "g_truth"] = ev.first_rank(gen, pos_keys)
    sp = np.sort(score[~is_gen])[::-1] if (~is_gen).any() else np.zeros(0)
    sg = np.sort(score[is_gen])[::-1] if is_gen.any() else np.zeros(0)
    rec[p + "best_pool"] = float(sp[0]) if len(sp) else np.nan
    rec[p + "pool_gap12"] = float(sp[0] - sp[1]) if len(sp) > 1 else np.nan
    rec[p + "best_gen"] = float(sg[0]) if len(sg) else np.nan
    rec[p + "margin"] = (rec[p + "best_gen"] if len(sg) else -10.0) - (rec[p + "best_pool"] if len(sp) else -10.0)
    rec[p + "top1_is_gen"] = bool(is_gen[order[0]]) if len(order) else False
    rec[p + "lib_max"], rec[p + "top_sim"], rec[p + "fzmax"] = (float(info.get("lib_max", 0)), float(info.get("top_sim", 0)),
                                                                float(info.get("fzmax", 0)))
    for f in GROUP_X:
        rec[p + f] = float(X[0, COL[f]]) if len(X) else np.nan
    forms = ev.dedup([C.formula[i] for i in order])
    rec[p + "formulas"] = forms[:3]
    rec[p + "form_rank"] = ev.first_rank(forms, task["formula"]) if task.get("formula") else 0
    rec[p + "base25"] = full[:25]
    rec[p + "pool25"] = pool[:25]
    rec[p + "n_drop"] = int(len(drop))
    rec[p + "n_near"] = n_near
    # кандидаты (первые top_cands) и окно
    fz = X[:, COL["fz"]] * 100.0 if len(X) else np.zeros(0)
    seen, cand_rows = set(), []
    for i in order:
        k = C.key[i]
        if k in seen:
            continue
        seen.add(k)
        cand_rows.append(dict(gid=task["gid"], variant=variant, rank=len(cand_rows) + 1, key=str(k), smiles=str(C.smiles[i]),
                              formula=str(C.formula[i]), score=float(score[i]), fz=float(fz[i]), is_gen=bool(is_gen[i]),
                              label=int(y[i])))
        if len(cand_rows) >= cfg.top_cands:
            break
    # R1 от тех же родителей; ключи R1 — стандартный IK14 (канонизация таутомера для сотен продуктов дороже Engine.run),
    # окно и истинная сравниваются в той же форме. Вставляются только продукты вне первых 25 базового списка m4 (ключ
    # метрики кандидата или стандартный IK14 его SMILES) — как предполагает evalc3.policy_ranks
    win_raw = {chem.raw_key(str(W.P.smiles[p_])) for p_ in win}
    r1 = r1_products(task, analogs, target, win_raw, z)
    base_raw = {str(r["key"]) for r in cand_rows[:25]} | {chem.raw_key(r["smiles"]) for r in cand_rows[:25]}
    for r in r1:
        r["in_base"] = r["key"] in base_raw
    r1_ins = [r for r in r1 if not r["in_base"]]
    rec[p + "r1_n"] = len(r1_ins)
    rec[p + "r1_n_in_base"] = len(r1) - len(r1_ins)
    truth_raw = {chem.raw_key(task["smiles"])}
    rec[p + "r1_hit"] = bool(truth_raw & {r["key"] for r in r1})
    rec[p + "r1_only"] = bool(rec[p + "r1_hit"] and not rec[p + "g_truth"])
    rec[p + "r1_rank_fz"] = ev.first_rank([r["key"] for r in r1_ins], truth_raw)
    rec[p + "r1_same_formula"] = int(sum(r["formula"] == task.get("formula") for r in r1_ins))
    # обратный оракул: родитель на одну правку R1 в пуле (после удаления) и среди родителей-аналогов. Сравнение — по
    # стандартизованному SMILES (ключ v14 соседей стоил бы до минуты на полифенол; SMILES пула со стереохимией
    # стандартизованы в run); таутомерные формы — недоучёт
    parents = [a for a in analogs if a[1] >= E.cfg.gen_min_sim]
    std = _G.setdefault("std_cache", {})

    def _stdsmi(s_):
        if s_ not in std:
            std[s_] = chem.standardize_smiles(s_)
        return std[s_]

    psmi6 = {_stdsmi(W.L.struct_smiles[a[0]]) for a in parents[:E.cfg.gen_n_analog]}
    psmi20 = {_stdsmi(W.L.struct_smiles[a[0]]) for a in parents[:20]}
    n1 = _G.setdefault("n1_cache", {}).get(task["sid"])
    if n1 is None:
        n1 = set(edits.neighbors(task["smiles"], edits.R1, per_rule=8, keyfn=lambda x: x))
        _G["n1_cache"][task["sid"]] = n1
    dset = set(int(d) for d in drop)
    smi2pid = _G["smi2pid"]
    n1_pool = [k for k in n1 if k in smi2pid and smi2pid[k] not in dset]
    if variant == "b" and n1_pool:              # C3b: родственники с Tanimoto ≥ порога убраны из всех баз, не только из окна
        t = clean.tanimoto_packed(W.tfp[task["sid"]], W.P.fp_packed[np.array([smi2pid[k] for k in n1_pool])])
        n1_pool = [k for k, tt in zip(n1_pool, t) if tt < cfg.c3b_tan]
    rec[p + "n1_pool"] = len(n1_pool)
    rec[p + "n1_parent6"] = bool(set(n1_pool) & psmi6)
    rec[p + "n1_parent20"] = bool(set(n1_pool) & psmi20)
    r1_rows = [dict(gid=task["gid"], variant=variant, **r) for r in r1[:cfg.r1_keep]]
    return dict(rec=rec, z=z, cands=cand_rows, window=win_keys, r1=r1_rows)


def _score(X, names) -> np.ndarray:
    from casmi.e1.engine import COL

    RK = _G.get("RK")
    if RK is None:
        return X[:, COL["fz"]].astype(np.float64) if len(X) else np.zeros(0)
    from casmi.e1 import rank

    return rank.notebook_rank_score(RK, X, list(names)) if len(X) else np.zeros(0)


def r1_products(task: dict, analogs: list, target: float, exclude: set, z: np.ndarray) -> list[dict]:
    """Продукты R1 от родителей-аналогов (sim ≥ gen_min_sim, первые r1_parents), по убыванию f·z (логиты H)."""
    W, E, cfg = _G["W"], _G["E"], _G["cfg"]
    parents = [a for a in analogs if a[1] >= E.cfg.gen_min_sim][:cfg.r1_parents]
    tol = max(E.cfg.gen_tol_da, target * E.cfg.ppm_win * 1e-6)
    out, seen = [], set(exclude)
    bits = W.P.bits
    for rnk, (psid, psim, _, _) in enumerate(parents):
        psmi = W.L.struct_smiles[psid]
        try:
            prods = edits.derive_r(psmi, target - float(W.L.struct_mass[psid]), tol=tol, max_products=cfg.r1_per_parent,
                                   exclude_keys=seen, keyfn=chem.raw_key)
        except Exception:  # noqa: BLE001 — родитель с ошибкой RDKit пропускается
            prods = []
        for pr in prods:
            if pr["key"] in seen:
                continue
            fp = chem.raw_fingerprint(pr["smiles"])
            if fp is None:
                continue
            seen.add(pr["key"])
            pr.update(fz=float(fp[bits].astype(np.float32) @ z), parent_rank=rnk, parent_sim=float(psim))
            out.append(pr)
            if len(out) >= cfg.r1_max_total:
                break
        if len(out) >= cfg.r1_max_total:
            break
    out.sort(key=lambda r: -r["fz"])
    return out


def cond_record(z: np.ndarray, true_bits: list | None) -> dict:
    fp_bits = _G["W"].P.bits
    z4 = cond.ecfp4_logits(z, fp_bits)
    rec = {}
    if true_bits is None:
        return rec
    have = np.isfinite(z4)
    rec["cov"] = float(have[np.asarray(true_bits, np.int64)].mean()) if true_bits else np.nan
    for t in COND_THRS:
        rec[f"tan_thr{t:g}"] = cond.tanimoto_sets(cond.cond_bits(z4, thr=t), true_bits)
    for n in COND_TOPNS:
        rec[f"tan_top{n}"] = cond.tanimoto_sets(cond.cond_bits(z4, thr=None, topn=n), true_bits)
    return rec


def prep_one(task: dict) -> dict:
    W, E, cfg, raw = _G["W"], _G["E"], _G["cfg"], _G.get("raw")
    t0 = time.time()
    out = dict(gid=task["gid"], err="")
    try:
        smi = W.st_smiles[task["sid"]]
        props = chem.mol_props(smi)
        task["smiles"] = smi
        task["formula"] = props[0] if props else None
        spectra = [sim.spectrum(W, int(r), raw) for r in task["rows"]][:E.cfg.max_query_spectra]
        nms = W.meta_nm[task["rows"]]
        nms = nms[np.isfinite(nms)]
        assert len(nms), "нет нейтральной массы"
        target = float(np.median(nms))
        true_bits = cond.ecfp4_true(smi)
        e1_bits = cond.ecfp4_e1(smi)
        rec = dict(gid=task["gid"], set=task["set"], pair_gid=int(task.get("pair_gid", -1)), dom=task["dom"], cls=task["cls"],
               cls_req=task["cls_req"],
                   mode=task["mode"], is_np=task["is_np"], sid=task["sid"], key=task["key"], v14=task["tv14"], smiles=smi,
                   std_ik14=clean.std_ik14(smi), formula=task["formula"], mass=float(props[1]) if props else np.nan,
                   target=target, n_spec=len(spectra), adducts="|".join(str(W.meta_adduct[r]) for r in task["rows"]),
                   src_lib=sim.build.LIBS[task["src_lib"]], true_ecfp4=true_bits or [],
                   ecfp4_same=bool(true_bits is not None and true_bits == e1_bits))
        skip = W.group_sids(task["sid"])
        rec["nn_tan"], nn = clean.nearest_neighbor(W.tfp[task["sid"]], W.tfp, skip)
        rec["nn_key"] = str(W.st_key[nn]) if nn >= 0 else ""
        mask = np.zeros(len(W.L.sid), bool)
        mask[task["hide"]] = True
        res = dict(cands=[], window=[], r1=[])
        if task["set"] == "domain":
            z = query_logits(E.bank, spectra, E.cfg.max_query_spectra)
        else:
            variants = ["a", "b"] if (task["cls"] == 3 and cfg.c3b) else ["a"]
            z = None
            for v in variants:
                r = run_variant(task, v, spectra, target, mask)
                rec.update(r["rec"])
                if v == "a":
                    z = r["z"]
                    res["window"] = [dict(gid=task["gid"], key=k) for k in r["window"]]
                res["cands"] += r["cands"]
                res["r1"] += r["r1"]
        rec.update(cond_record(z, true_bits))
        out.update(rec=rec, z=z.astype(np.float16), **res)
    except Exception as e:  # noqa: BLE001 — запрос с ошибкой пропускается, счётчик — в prep_s<k>.json
        out["err"] = f"{type(e).__name__}: {e}"
    out["sec"] = time.time() - t0
    return out


def _init_worker(bank_paths, ranker, device, threads):
    import torch

    torch.set_num_threads(threads)
    try:
        import numba
        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    except Exception:  # noqa: BLE001
        pass
    from casmi.e1 import fpnet

    _G["E"].bank = CaptureBank(fpnet.ModelBank(list(bank_paths), device=device))
    if ranker:
        import pickle

        with open(ranker, "rb") as f:
            _G["RK"] = pickle.load(f)


# ------------------------------------------------------------------------------------------------ запись
def write_outputs(results: list, out: Path, tag: str) -> dict:
    ok = [r for r in results if not r["err"]]
    Q = pd.DataFrame([r["rec"] for r in ok])
    Q.to_parquet(out / f"c3_queries_{tag}.parquet", index=False)
    if ok:
        np.savez_compressed(out / f"c3_z_{tag}.npz", gid=np.array([r["gid"] for r in ok], np.int64),
                            z=np.stack([r["z"] for r in ok]))
    for name in ("cands", "window", "r1"):
        rows = [x for r in ok for x in r[name]]
        pd.DataFrame(rows).to_parquet(out / f"c3_{name}_{tag}.parquet", index=False)
    return dict(n=len(ok))


def summarize(Q: pd.DataFrame, fp_bits: np.ndarray) -> dict:
    if not len(Q):
        return {}
    out = {"n_by_set": Q["set"].value_counts().to_dict(), "n_by_cls": Q["cls"].value_counts().to_dict()}
    out["coverage_K3"] = cond.coverage(fp_bits, Q["true_ecfp4"])
    out["ecfp4_same_share"] = float(Q["ecfp4_same"].mean())
    tcols = [c for c in Q.columns if c.startswith("tan_")]
    for s, x in Q.groupby("set"):
        out[f"cond_{s}"] = {c: float(x[c].mean()) for c in tcols}
    ctrl = Q[Q["set"] == "control"]
    if len(ctrl) and tcols:
        best = max(tcols, key=lambda c: ctrl[c].mean())
        out["cond_rule_best_on_controls"] = best
    for s, x in Q[Q["set"] != "domain"].groupby("set"):
        d = dict(n=int(len(x)))
        for v in ("a", "b"):
            if f"{v}_t_full" not in x or x[f"{v}_t_full"].isna().all():
                continue
            xx = x[x[f"{v}_t_full"].notna()]
            d[v] = dict(mrr_m4=float(ev.rr(xx[f"{v}_t_full"]).mean()), mrr_pool=float(ev.rr(xx[f"{v}_t_pool"]).mean()),
                        r0_hit=float((xx[f"{v}_g_truth"] > 0).mean()), r0_top1=float((xx[f"{v}_g_truth"] == 1).mean()),
                        r1_hit=float(xx[f"{v}_r1_hit"].mean()), r1_only=float(xx[f"{v}_r1_only"].mean()),
                        r1_top1=float((xx[f"{v}_r1_rank_fz"] == 1).mean()), r1_n_med=float(xx[f"{v}_r1_n"].median()),
                        n1_pool=float((xx[f"{v}_n1_pool"] > 0).mean()), n1_parent6=float(xx[f"{v}_n1_parent6"].mean()),
                        n1_parent20=float(xx[f"{v}_n1_parent20"].mean()),
                        form_at1=float((xx[f"{v}_form_rank"] == 1).mean()),
                        form_at2=float(xx[f"{v}_form_rank"].between(1, 2).mean()),
                        form_at3=float(xx[f"{v}_form_rank"].between(1, 3).mean()))
        out[f"set={s}"] = d
    dom = Q[Q["set"] == "domain"]
    best = out.get("cond_rule_best_on_controls")
    if best:
        out["fpq_bins"] = {s: np.bincount(ev.fpq_bin(x[best]), minlength=4).tolist() for s, x in Q.groupby("set")}
        out["fpq_bins_domain"] = {d: np.bincount(ev.fpq_bin(x[best]), minlength=4).tolist() for d, x in dom.groupby("dom")}
    return out


def pool_smiles_index(smiles, n_check: int = 2000) -> tuple[dict, dict]:
    """SMILES пула → номер строки для обратного оракула (соседи N1 — стандартизованные SMILES без стерео): каждая строка
    под своим SMILES и, если в нём есть стереохимия, ещё под стандартизованным (иначе такие строки не находились).
    Стандартизовать весь пул дорого; доля строк без стерео, которые стандартизация меняет (выборка n_check с шагом),
    оценивает оставшийся недоучёт n1_pool."""
    out, n_std, plain = {}, 0, []
    for i, s_ in enumerate(smiles):
        s_ = str(s_)
        out.setdefault(s_, i)
        if "@" in s_ or "/" in s_ or "\\" in s_:
            n_std += 1
            st_ = chem.standardize_smiles(s_)
            if st_:
                out.setdefault(st_, i)
        else:
            plain.append(s_)
    step = max(1, len(plain) // max(n_check, 1))
    chk = plain[::step][:n_check]
    changed = sum(chem.standardize_smiles(x) != x for x in chk)
    return out, dict(n_keys=len(out), n_stereo_std=n_std, plain_checked=len(chk),
                     plain_changed_share=float(changed / len(chk)) if chk else 0.0)


# ------------------------------------------------------------------------------------------------ подкоманда run
def load_domains(specs) -> dict:
    out = {}
    for s in specs or []:
        name, path = s.split("=", 1)
        out[name] = sim.load_keys([path])
    return out


def seen_keys_of(patterns) -> set:
    keys = set()
    import pyarrow.parquet as pq

    for p in sorted({h for pat in patterns or [] for h in glob.glob(pat, recursive=True)}):
        have = set(pq.ParquetFile(p).schema_arrow.names)
        g = pd.read_parquet(p, columns=[c for c in ("key", "key_v14") if c in have])
        for c in g.columns:
            keys |= set(g[c].dropna().astype(str))
    return keys


def run(args) -> dict:
    from casmi.e1 import fpnet  # noqa: F401 — импорт torch до fork

    T0 = time.time()
    cfg = PrepCfg(n_clean=args.n_clean, n_ctrl=args.n_ctrl, n_domain=args.n_domain, shard=args.shard,
                  n_shards=args.n_shards, seed=args.seed, w_np=args.w_np, c3b=not args.no_c3b, c3b_tan=args.c3b_tan,
                  twin_classes=tuple(args.twin_classes), ctrl_mode=args.ctrl_mode,
                  r1_parents=args.r1_parents, r1_keep=args.r1_keep, top_cands=args.top_cands)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"s{cfg.shard}"
    excl = sim.load_keys(args.exclude_keys)
    seen = seen_keys_of(args.seen_groups)
    fexcl = clean.load_exclude(args.frigid_exclude)
    W = sim.World(args.work)
    W.set_eligible(cfg.ppm_consistent, cfg.min_peaks)
    split = pd.read_parquet(args.split) if args.split else None
    ok, ustats = clean.universe(W, split, args.holdout_folds, excl, seen)
    st = pd.read_parquet(f"{args.work}/train_structs.parquet")
    ik_col = st["inchikey14"] if "inchikey14" in st.columns else None
    shard = sim.shard_of(W.st_key, cfg.n_shards) == cfg.shard
    cand = np.flatnonzero(ok & shard)
    member = np.zeros(W.n_st, bool)
    member[cand] = clean.frigid_member(W.st_smiles[cand], ik_col.iloc[cand] if ik_col is not None else None, fexcl)
    dom = {name: np.array([k in keys for k in W.st_key], bool) for name, keys in load_domains(args.domain).items()}
    tasks, skipped = plan(W, ok, member, dom, cfg, excl | seen)
    summary = dict(cfg=asdict(cfg), holdout_folds=list(args.holdout_folds), universe=ustats,
                   frigid_exclude=dict(n_keys=len(fexcl), shard_candidates=int(len(cand)),
                                       shard_members=int(member[cand].sum())),
                   n_seen_keys=len(seen), domains={k: int(v.sum()) for k, v in dom.items()}, skipped=dict(skipped),
                   planned=len(tasks), planned_set=dict(Counter(t["set"] for t in tasks)),
                   planned_mode=dict(Counter(t["mode"] for t in tasks)), versions=sim.versions(),
                   bank=[{"path": p, "sha256": sim.sha256(p)} for p in args.bank],
                   ranker=dict(path=args.ranker, sha256=sim.sha256(args.ranker)) if args.ranker else None)
    log(f"вселенная {ustats}; exclude-list FRIGID в шарде {summary['frigid_exclude']}; план {summary['planned_set']}")
    if args.dry_run:
        (out / f"prep_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        return summary
    raw = None
    if args.train:
        allrows = np.concatenate([t["rows"] for t in tasks]) if tasks else np.zeros(0, np.int64)
        raw = sim.read_raw_peaks(args.train, allrows, W.L.prec)
    E = make_engine(W, None)
    t_s = time.time()
    smi2pid, idx_info = pool_smiles_index(W.P.smiles)     # до fork: общая память
    summary["pool_smiles_index"] = dict(idx_info, sec=round(time.time() - t_s, 1))
    log("индекс SMILES пула:", summary["pool_smiles_index"])
    _G.update(W=W, E=E, raw=raw, cfg=cfg, rep_pos=sim.rep_positions(E), smi2pid=smi2pid)
    results, stopped = [], False
    budget = args.hours * 3600 if args.hours > 0 else float("inf")

    def take(r):
        results.append(r)
        k = len(results)
        if k % args.flush_every == 0:
            write_outputs(results, out, tag)
        if k % args.log_every == 0 or k == len(tasks):
            sec = [x["sec"] for x in results]
            log(f"{k}/{len(tasks)}, ошибок {sum(bool(x['err']) for x in results)}, {np.mean(sec):.1f} с/запрос, "
                f"{time.time() - T0:.0f} с")

    if args.workers <= 1:
        _init_worker(args.bank, args.ranker, args.device, args.threads)
        for t in tasks:
            take(prep_one(t))
            if time.time() - T0 > budget:
                stopped = True
                break
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(args.bank, args.ranker, args.device, args.threads)) as pool:
            it = pool.imap_unordered(prep_one, tasks, chunksize=1)
            for _ in range(len(tasks)):
                try:
                    r = it.next(timeout=args.task_timeout if args.task_timeout > 0 else None)
                except mp.TimeoutError:
                    log("нет результата — останов")
                    pool.terminate()
                    break
                take(r)
                if time.time() - T0 > budget:
                    stopped = True
                    pool.terminate()
                    break
    results.sort(key=lambda r: r["gid"])
    write_outputs(results, out, tag)
    Q = pd.read_parquet(out / f"c3_queries_{tag}.parquet") if any(not r["err"] for r in results) else pd.DataFrame()
    errs = Counter(r["err"].split(":")[0] for r in results if r["err"])
    summary.update(done=int(len(Q)), errors=dict(errs), err_examples=[r["err"] for r in results if r["err"]][:5],
                   stopped_by_budget=stopped, sec_per_query=float(np.mean([r["sec"] for r in results])) if results else None,
                   wall_seconds=round(time.time() - T0, 1), workers=args.workers, results=summarize(Q, W.P.bits))
    (out / f"prep_{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    log("итог:", json.dumps({k: summary[k] for k in ("planned_set", "done", "errors", "sec_per_query")},
                            ensure_ascii=False, default=str))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="шард этапа P")
    r.add_argument("--work", required=True, help="рабочая папка casmi.e1.sim prepare")
    r.add_argument("--out", required=True)
    r.add_argument("--train", default=None, help="train.parquet (сырые пики запросов); без него — чищеные из кэша")
    r.add_argument("--bank", nargs="+", required=True, help="H/holdout_H.pt (не видел фолда 0 и сплитов)")
    r.add_argument("--split", default=None, help="e1_split.parquet (fold, split_holdout, val_*)")
    r.add_argument("--holdout-folds", type=int, nargs="+", default=[0])
    r.add_argument("--ranker", default=None, help="ranker_e1lite.pkl (casmi-e1rank); без него — порядок по fz")
    r.add_argument("--frigid-exclude", required=True, help="data/exclude_inchikeys.csv FRIGID")
    r.add_argument("--seen-groups", nargs="*", default=[], help="groups_s*.parquet симуляции E1 (ключи ранкера)")
    r.add_argument("--exclude-keys", nargs="*", default=[], help="ключи, которые не берутся (псевдотест)")
    r.add_argument("--domain", nargs="*", default=[], help="ИМЯ=ФАЙЛ ключей набора домена (npx=…/npx.parquet)")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n-shards", type=int, default=1)
    r.add_argument("--n-clean", type=int, default=250)
    r.add_argument("--n-ctrl", type=int, default=250)
    r.add_argument("--n-domain", type=int, default=150, help="запросов на набор домена в шарде")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--w-np", type=float, default=2.0)
    r.add_argument("--no-c3b", action="store_true", help="без режима C3b")
    r.add_argument("--c3b-tan", type=float, default=0.7)
    r.add_argument("--twin-classes", type=int, nargs="*", default=[2, 1],
                   help="классы двойников clean (пусто — без двойников)")
    r.add_argument("--ctrl-mode", choices=["np", "any"], default="np",
                   help="np — контроли только на спектрах публичных библиотек (сопоставимы с clean)")
    r.add_argument("--r1-parents", type=int, default=6)
    r.add_argument("--r1-keep", type=int, default=50)
    r.add_argument("--top-cands", type=int, default=100)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--device", default="cpu")
    r.add_argument("--hours", type=float, default=0.0)
    r.add_argument("--flush-every", type=int, default=100)
    r.add_argument("--log-every", type=int, default=25)
    r.add_argument("--task-timeout", type=float, default=1800.0)
    r.add_argument("--dry-run", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
