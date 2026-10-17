"""Этап A3 трека A: гейт, политики вставки, поправки (домен, новизна, выбор), бутстреп → class3_verdict.json
(docs/class3-plan.md §5.3, §7).

Входы: выходы этапа P (c3_queries_s*.parquet) и A2 (frigid_<tag>_p*.parquet, frigid_calls_<tag>.parquet), по желанию —
class3_a0.json (модель гейта A0, обученная на симуляции E1) и manifest.json ассетов F0 (сверка хэшей).
Наборы: clean — класс 3 (режим C3a); twin — двойники clean (класс 2/1: та же структура и те же спектры, истинная в базе);
control — классы 1/2 на других структурах (режим np).
Плечи (одни и те же запросы): R0 — сгенерированные Engine 1 (ранг среди них по скору ранкера, a_g_truth) поверх списка
пула; R1 — продукты casmi.gen3.edits по f·z (a_r1_rank_fz) поверх списка m4; FRIGID — сэмплы варианта --variant (ours:
наш FP и наши формулы) в порядке --frigid-order (tan — фактический порядок авторов; freq, fz — разведка) поверх списка m4.
Сэмпл из окна пула или из первых 25 базового списка не вставляется (согласие с пулом — признак гейта).
Гейты (только режим np; CV-логистическая регрессия по структурам — двойник и его clean в одном фолде):
  a   — признаки Engine без меток, без массы target (она кодирует популяцию, а не отсутствие истинной в базе);
        отрицательные — twin ∪ control;
  a+f — то же + признаки сэмплов FRIGID; только запросы с вызовами FRIGID; на тесте FRIGID нужен на всех молекулах;
  a0  — модель гейта A0 (обучена на симуляции E1, где класс назначен случайно); на P не обучалась.
FPR взвешен к тесту (evalc3.neg_weights: класс 1 — доля w1 среди 1–2, популяции twin и control поровну) и отдельно по
популяциям: fpr_twin, fpr_ctrl, fpr3v2_twin (класс 2 двойников — главное узкое место «класс 2 против 3»). Модель потерь —
по худшей популяции; прямой замер — только запросы с конечным гейтом, худшая популяция. Δ3 FRIGID × p1_adj / p1_eval
(поправка на домен) / --novelty-discount (запоминание декодером: clean — PubChem-подобные структуры).
Покрытие: clean без вызовов FRIGID исключаются из плеча FRIGID (иначе — ложные промахи); у отрицательных без вызовов —
вставка считается всегда (консервативно), для гейта a+f они исключаются.
Вердикт — по заранее заявленной основной политике (--primary, по умолчанию FRIGID gen1@2 при FPR 0.10, гейт a); остальные
политики — разведка, у лучшей — оценка завышения выбора бутстрепом (evalc3.selection_optimism).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.gen3 import evalc3 as ev
from casmi.gen3 import frigid_run as fr

GATE_A = ["a_lib_max", "a_top_sim", "a_fzmax", "a_best_pool", "a_pool_gap12", "a_margin", "a_n_gen_u", "a_lib_grp_max",
          "a_ap_grp_max", "a_top_sim_np", "a_n_analog_hi", "a_fz_grp_ent", "a_fz_grp_gap", "a_n_formula"]
GATE_F = ["f_top1_share", "f_top1_tan", "f_fz_minus_fzmax", "f_in_window_share", "f_formula_ok_share", "f_n_unique"]
A0_MAP = {"target_mass": "target"}           # признак A0 → колонка P (остальные — "a_" + имя)
NEG_SETS = ("twin", "control")
N_INS_UNKNOWN = 99                           # у отрицательного нет вызовов FRIGID: вставка всегда (консервативно)


def _files(globs, prefix):
    return sorted({h for g in globs for h in glob.glob(g, recursive=True) if os.path.basename(h).startswith(prefix)})


def load(prep_globs, frigid_globs, variant: str, order: str) -> tuple[pd.DataFrame, dict]:
    Q = pd.concat([pd.read_parquet(f) for f in _files(prep_globs, "c3_queries_")], ignore_index=True)
    Q = Q[Q["set"] != "domain"].reset_index(drop=True) if "set" in Q else Q
    sf = [f for f in _files(frigid_globs, "frigid_") if "_calls_" not in f and f.endswith(".parquet")]
    cf = _files(frigid_globs, "frigid_calls_")
    S = pd.concat([pd.read_parquet(f) for f in sf], ignore_index=True) if sf else pd.DataFrame()
    C = pd.concat([pd.read_parquet(f) for f in cf], ignore_index=True) if cf else pd.DataFrame()
    if len(C):
        C = C.drop_duplicates(["gid", "variant", "formula_used"], keep="last")
    lists = {}
    Sv = S[S["variant"] == variant] if len(S) else S
    for gid, x in (fr.merge_calls(Sv).groupby("gid") if len(Sv) else []):
        lists[int(gid)] = fr.rank_frigid(x, order)
    return Q, dict(lists=lists, calls=C, samples=S)


def frigid_features(Q: pd.DataFrame, lists: dict, calls: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Признаки гейта из сэмплов FRIGID (на запрос) и позиция истинной среди вставляемых (не из окна, не из базы).
    f_has — у запроса есть завершённые вызовы варианта (даже если ни одного валидного сэмпла)."""
    called = set(calls.loc[calls["variant"] == variant, "gid"].astype(int)) if len(calls) else set()
    rows = []
    for q in Q.itertuples():
        x = lists.get(int(q.gid))
        rec = dict(gid=q.gid, f_has=int(q.gid) in called or (x is not None and len(x) > 0))
        if x is None or not len(x):
            if rec["f_has"]:
                rec.update(f_g_truth=0, f_n_ins=0, f_n_unique=0.0)
            rows.append(rec)
            continue
        tot = float(x["count"].sum())
        top = x.iloc[0]
        base = set(q.a_base25) if isinstance(q.a_base25, (list, np.ndarray)) else set()
        ins = x[~x["in_window"] & ~x["key_v14"].isin(base) & ~x["pool_key"].isin(base) & x["formula_ok"]]
        rec.update(f_top1_share=float(top["count"]) / tot, f_top1_tan=float(top["tan_cond"]),
                   f_fz_minus_fzmax=float(top["fz"]) - float(q.a_fzmax) if np.isfinite(top["fz"]) else np.nan,
                   f_in_window_share=float(x.loc[x["in_window"], "count"].sum()) / tot,
                   f_formula_ok_share=float(x.loc[x["formula_ok"], "count"].sum()) / tot, f_n_unique=float(len(x)),
                   f_g_truth=ev.first_rank(ins["key_v14"].tolist(), set(ins.loc[ins["is_truth"], "key_v14"])),
                   f_n_ins=int(len(ins)))
        rows.append(rec)
    return pd.DataFrame(rows)


def gate_rows(T: pd.DataFrame, need_f: bool) -> np.ndarray:
    """Строки, на которых гейт обучается и оценивается: режим np, наборы clean/twin/control (+ вызовы FRIGID)."""
    m = (T["mode"] == "np").to_numpy() & T["set"].isin(("clean",) + NEG_SETS).to_numpy()
    if need_f:
        m &= T["f_has"].fillna(False).astype(bool).to_numpy()
    return m


def gate_fit(T: pd.DataFrame, feats: list[str], folds: int, need_f: bool) -> np.ndarray:
    y = (T["set"] == "clean").to_numpy(float)
    m = gate_rows(T, need_f)
    sc = np.full(len(T), np.nan)
    use = [f for f in feats if f in T.columns]
    if m.any() and len(np.unique(y[m])) == 2 and use:
        sc[m] = ev.cv_logistic(T.loc[m, use].to_numpy(np.float64), y[m], ev.stable_fold(T.loc[m, "key"], folds))
    return sc


def a0_gate(T: pd.DataFrame, model: dict) -> np.ndarray:
    """Скор гейта A0 (модель evalc3.fit_logistic на группах симуляции E1) на запросах P; нет колонки — NaN (→ среднее)."""
    cols = [A0_MAP.get(f, "a_" + f) for f in model["feats"]]
    X = np.column_stack([T[c].to_numpy(np.float64) if c in T else np.full(len(T), np.nan) for c in cols])
    m = dict(mu=np.asarray(model["mu"]), sd=np.asarray(model["sd"]), beta=np.asarray(model["beta"]))
    sc = np.full(len(T), np.nan)
    rows = gate_rows(T, False)
    sc[rows] = ev.predict_logistic(m, X[rows])
    return sc


def gate_reports(T: pd.DataFrame, gate: np.ndarray, w1: float) -> dict:
    """ROC гейта против отрицательных: все (взвешено), twin (взвешено), twin класса 2, control (взвешено)."""
    ok = np.isfinite(gate)
    y3 = (T["set"] == "clean").to_numpy()
    cls = np.where(y3, 3, T["cls"].to_numpy())
    pop = T["set"].to_numpy(object)
    out = {}
    subsets = {"all": ok & (y3 | np.isin(pop, NEG_SETS)), "twin": ok & (y3 | (pop == "twin")),
               "twin_cls2": ok & (y3 | ((pop == "twin") & (cls == 2))), "control": ok & (y3 | (pop == "control"))}
    for name, m in subsets.items():
        if (y3 & m).any() and (~y3 & m).any():
            out[name] = ev.gate_report(gate[m], y3[m], w=ev.neg_weights(cls[m], pop[m], w1))
    return out


def arm_policies(T: pd.DataFrame, g_col: str, gate: np.ndarray, w1: float, n_boot: int, factor: float = 1.0,
                 base: tuple = ("a_t_full", "a_base25"), n_col: str = "", extra: np.ndarray | None = None,
                 s3_boot: float = 0.42) -> tuple[list, list]:
    """Политики одного плеча при одном гейте (g_col — номер истинной среди вставляемых; base — (ранг истинной, список)
    базы; extra — дополнительная маска оцениваемых строк). Возвращает записи и векторы Δ по строкам (для поправки на
    выбор): Δ3 × factor — у clean, Δ — у отрицательных, NaN — строка не оценивается."""
    y3 = (T["set"] == "clean").to_numpy()
    pop = T["set"].to_numpy(object)
    neg = np.isin(pop, NEG_SETS)
    cls = np.where(y3, 3, T["cls"].to_numpy())
    ok = np.isfinite(gate) & (y3 | neg) & (np.ones(len(T), bool) if extra is None else extra)
    W = np.zeros(len(T))
    W[ok] = ev.neg_weights(cls[ok], pop[ok], w1)
    pops = [p for p in NEG_SETS if (ok & (pop == p)).any()]
    t_base = T[base[0]].fillna(0).astype(np.int64).to_numpy()
    n_base = np.array([len(x) if isinstance(x, (list, np.ndarray)) else 0 for x in T[base[1]]])
    n_ins = T[n_col].fillna(0).astype(np.int64).to_numpy() if n_col in T else None
    g_truth = T[g_col].fillna(0).astype(np.int64).to_numpy()
    out, vecs = [], []
    two = (y3 & ok).any() and (~y3 & ok).any()
    for pname, ranks in ev.PLACEMENTS.items():
        targets = (0.02,) if pname == "gen1@1" else ev.FPR_TARGETS
        for t in targets:
            thr = ev.tpr_at_fpr(gate[ok], y3[ok], t, W[ok])["thr"] if two else np.inf   # гейт не обучен — вставок нет
            g = ok & (gate >= thr)
            rk = ev.policy_ranks(t_base, g_truth, n_base, g, ranks, n_ins)
            d = ev.rr(rk) - ev.rr(t_base)
            d3 = d[y3 & ok] * factor
            rec = dict(policy=pname, fpr_target=t, n3=int((y3 & ok).sum()), n12=int((neg & ok).sum()),
                       tpr=float(g[y3 & ok].mean()) if (y3 & ok).any() else 0.0, fpr=float(W[g & neg].sum()),
                       d3=float(d3.mean()) if len(d3) else 0.0,
                       p_top1=float((g_truth[y3 & ok] == 1).mean()) if (y3 & ok).any() else 0.0)
            loss, boot_pop = {}, None
            for p in pops:
                m = ok & (pop == p)
                wp = ev.neg_weights(cls[m], None, w1)
                rec[f"fpr_{p}"] = float(wp[g[m]].sum())
                d1, d2 = d[m & (cls == 1)], d[m & (cls == 2)]
                rec[f"d1_{p}"] = float(d1.mean()) if len(d1) else np.nan
                rec[f"d2_{p}"] = float(d2.mean()) if len(d2) else np.nan
                loss[p] = (-ev.mix12(d1, d2, w1), d1, d2)
            m2 = ok & (pop == "twin") & (cls == 2)
            rec["fpr3v2_twin"] = float(g[m2].mean()) if m2.any() else np.nan
            rec["fpr_used"] = max([rec[f"fpr_{p}"] for p in pops], default=rec["fpr"])
            if loss:
                boot_pop = max(loss, key=lambda p: loss[p][0])
                rec["l12_direct"], rec["l12_pop"] = loss[boot_pop][0], boot_pop
            else:
                rec["l12_direct"], rec["l12_pop"] = 0.0, ""
            rec["l12_model"] = rec["fpr_used"] * ev.l12(ev.Q_GATED, ranks)
            rec["l12_worst"] = max(rec["l12_direct"], rec["l12_model"])
            for s3 in ev.S3_GRID:
                rec[f"dlb_{s3:.2f}"] = s3 * rec["d3"] - (1 - s3) * rec["l12_worst"]
            if n_boot:
                _, d1, d2 = loss[boot_pop] if boot_pop else (0.0, np.zeros(0), np.zeros(0))
                b = ev.bootstrap_delta(d3, d1, d2, s3_boot, w1, n_boot)
                rec.update(lo90_042=b["lo90"], lo95_042=b["lo95"], loss12_lo95=b["loss12_lo95"])
            out.append(rec)
            vecs.append((np.where(y3 & ok, d * factor, np.nan), np.where(neg & ok, d, np.nan)))
    return out, vecs


def memorization(S: pd.DataFrame, C: pd.DataFrame) -> dict | None:
    """Оракул (истинный FP и формула): top-1 (порядок tan) на clean (декодер их не видел) против control (вне
    exclude-list — скорее всего видел) — прямой замер завышения от запоминания при одинаковом качестве условия."""
    if not len(S) or not len(C):
        return None
    So = S[S["variant"] == "oracle"]
    Co = C[C["variant"] == "oracle"][["gid", "set"]].drop_duplicates("gid")
    if not len(So) or not len(Co):
        return None
    R = Co.merge(fr.truth_ranks(So, "tan"), on="gid", how="left").fillna({"rank": 0})
    top1 = {s: float((x["rank"] == 1).mean()) for s, x in R.groupby("set")}
    n = R["set"].value_counts().to_dict()
    out = dict(oracle_top1=top1, n=n)
    if top1.get("clean", 0) > 0 and "control" in top1:
        out["uplift_seen_vs_clean"] = top1["control"] / top1["clean"]
    return out


def run(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Q, F = load(args.prep, args.frigid, args.variant, args.frigid_order)
    calls = F["calls"]
    T = Q.merge(frigid_features(Q, F["lists"], calls, args.variant), on="gid", how="left")
    T["f_has"] = T["f_has"].fillna(False).astype(bool)
    for c in ("a_g_truth", "a_r1_rank_fz", "f_g_truth"):
        if c not in T:
            T[c] = 0
    if "f_n_ins" not in T:
        T["f_n_ins"] = np.nan
    neg = T["set"].isin(NEG_SETS).to_numpy()
    T.loc[neg & ~T["f_has"].to_numpy(), "f_n_ins"] = N_INS_UNKNOWN
    T.loc[neg & ~T["f_has"].to_numpy(), "f_g_truth"] = 0
    y3 = (T["set"] == "clean").to_numpy()
    res = dict(n=T["set"].value_counts().to_dict(), variant=args.variant, frigid_order=args.frigid_order,
               novelty_discount=args.novelty_discount, w1=args.w1,
               coverage={s: dict(n=int(len(x)), with_frigid=float(x["f_has"].mean())) for s, x in T.groupby("set")})
    gates = {"a": gate_fit(T, GATE_A, args.folds, False), "a+f": gate_fit(T, GATE_A + GATE_F, args.folds, True)}
    a0m = None
    if args.a0 and Path(args.a0).exists():
        a0 = json.loads(Path(args.a0).read_text())
        res["a0_gate_sim"] = a0.get("gate", {}).get("lr_base", {}).get("3v12")
        a0m = (a0.get("gate_model") or {}).get("lr_base")
    if a0m:
        gates["a0"] = a0_gate(T, a0m)
    res["gate"] = {k: gate_reports(T, v, args.w1) for k, v in gates.items()}
    # поправка на домен: попадание FRIGID top-1 на clean (с вызовами) против качества условия
    Qd = pd.concat([pd.read_parquet(f) for f in _files(args.prep, "c3_queries_")], ignore_index=True)
    dom = Qd[(Qd["set"] == "domain") & (Qd["dom"] == args.domain)] if "dom" in Qd else Qd.iloc[:0]
    tcol = f"tan_{args.cond_rule.replace('=', '')}"
    cf = y3 & T["f_has"].to_numpy()
    hit = (T.loc[cf, "f_g_truth"] == 1).to_numpy(float)
    adj = ev.domain_adjust(hit, T.loc[cf, tcol], dom[tcol]) if (tcol in T and len(dom) and cf.any()) else None
    adj_p = None
    if adj:
        nn = cf & (T["nn_tan"].to_numpy(np.float64) <= 0.7)
        dom_p = dom.loc[dom["nn_tan"] <= 0.7, tcol]
        if nn.any() and len(dom_p):
            adj_p = ev.domain_adjust((T.loc[nn, "f_g_truth"] == 1).to_numpy(float), T.loc[nn, tcol], dom_p)
    f_dom = (adj["p1_adj"] / adj["p1_eval"]) if adj and adj["p1_eval"] > 0 else 1.0
    f_pess = (adj_p["p1_adj"] / adj["p1_eval"]) if adj_p and adj and adj["p1_eval"] > 0 else min(f_dom, 1.0)
    f_frigid = f_dom / args.novelty_discount
    res["domain"] = dict(rule_col=tcol, adj=adj, pessimistic=adj_p, factor=f_dom, factor_pess=f_pess,
                         factor_frigid=f_frigid, note="Δ3 FRIGID × factor / novelty_discount; пессимистично — "
                         "P(hit | корзина) и доли домена только у структур с соседом в train ≤ 0.7")
    res["memorization"] = memorization(F["samples"], calls)
    tables, vec = [], {}
    # R0 вставляется в список пула (в m4 его кандидаты уже смешаны с пулом), R1 и FRIGID — в список m4
    arms = (("R0", "a_g_truth", ("a_t_pool", "a_pool25"), "a_n_gen_u", 1.0, None),
            ("R1", "a_r1_rank_fz", ("a_t_full", "a_base25"), "a_r1_n", 1.0, None),
            ("FRIGID", "f_g_truth", ("a_t_full", "a_base25"), "f_n_ins", f_frigid, ~y3 | T["f_has"].to_numpy()))
    for arm, col, base, ncol, factor, extra in arms:
        for gname, gs in gates.items():
            if arm != "FRIGID" and gname == "a+f":
                continue
            recs, vecs = arm_policies(T, col, gs, args.w1, args.boot, factor, base, ncol, extra)
            for r, v in zip(recs, vecs):
                r.update(arm=arm, gate=gname)
                tables.append(r)
                if arm == "FRIGID":
                    vec[len(tables) - 1] = v
    P = pd.DataFrame(tables)
    P.to_csv(out / "a3_policies.csv", index=False)
    # прогноз часов на скрытом тесте: с/запрос (генерация + оценка, сумма вызовов ours) × доля под гейтом
    per_q = None
    if len(calls):
        Cq = calls[(calls["variant"] == args.variant) & (calls["set"] == "clean")]
        per_q = float(Cq.groupby("gid")["sec"].sum().mean()) if len(Cq) else None

    def hours_for(r) -> float | None:
        if per_q is None or r is None:
            return None
        share = 1.0 if r["gate"] == "a+f" else r["tpr"] * args.s3_assumed + r["fpr_used"] * (1 - args.s3_assumed)
        return float(per_q * args.n_test * share / 3600 + args.load_hours)

    if len(P):
        P["hours_t4"] = [hours_for(r) for r in P.to_dict("records")]
        P.to_csv(out / "a3_policies.csv", index=False)
    pol, fpr_t, gate_name = args.primary.split(":")

    def pick(gname: str) -> dict | None:
        if not len(P):
            return None
        s = P[(P["arm"] == "FRIGID") & (P["policy"] == pol) & (P["gate"] == gname)
              & np.isclose(P["fpr_target"], float(fpr_t))]
        return s.iloc[0].to_dict() if len(s) else None

    primary = pick(gate_name)
    hours = primary.get("hours_t4") if primary else None
    res["sec_per_query"] = per_q
    res["hours_by_gate"] = {g: (pick(g) or {}).get("hours_t4") for g in gates}     # размещение и FPR основной
    assets_ok = False
    if args.assets_manifest and Path(args.assets_manifest).exists():
        man = json.loads(Path(args.assets_manifest).read_text())
        assets_ok = bool(man.get("md5_ok")) and bool(man.get("smoke", {}).get("ok"))
    have_samples = bool(F["lists"]) and primary is not None and primary["n3"] > 0
    if have_samples:
        d3_raw = primary["d3"] / f_frigid if f_frigid > 0 else primary["d3"]
        dpess = 0.42 * d3_raw * f_pess / args.novelty_discount - 0.58 * primary["l12_worst"]
        v = ev.verdict(dict(dlb_042=primary["dlb_0.42"], dlb_030=primary["dlb_0.30"],
                            loss12=-0.58 * primary["l12_worst"], loss12_lo95=primary.get("loss12_lo95", -1.0),
                            lo90_042=primary.get("lo90_042", -1.0), dlb_pess=dpess,
                            hours_t4=hours if hours is not None else 99.0, assets_ok=assets_ok))
    else:
        v = dict(decision="NO-GO: нет сэмплов FRIGID или основной политики", go=False)
    # разведка: лучшая политика FRIGID и завышение её выбора
    fi = [i for i in vec]
    best = None
    if fi and have_samples:
        fP = P.loc[fi]
        safe = [i for i in fi if P.loc[i, "policy"] != "gen1@1" or P.loc[i, "fpr_used"] <= 0.03]
        if safe:
            D3 = np.stack([vec[i][0][y3] for i in safe])
            neg_np = neg & (T["mode"] == "np").to_numpy()
            D12 = np.stack([vec[i][1][neg_np] for i in safe])
            w12 = ev.neg_weights(T.loc[neg_np, "cls"].to_numpy(), T.loc[neg_np, "set"].to_numpy(object), args.w1)
            so = ev.selection_optimism(D3, D12, w12, 0.42, n=args.sel_boot)
            ib = safe[int(fP.loc[safe, "dlb_0.42"].to_numpy().argmax())]
            best = P.loc[ib].to_dict()
            best.update(selection=dict(optimism_direct=so["optimism"], share_pick_best_direct=so["share_pick_best"]),
                        dlb_042_corrected=best["dlb_0.42"] - so["optimism"])
    res.update(primary=args.primary, primary_policy=primary, verdict=v, hours_t4_estimate=hours, best_exploratory=best)
    (out / "class3_verdict.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    keys = ("arm", "policy", "gate", "tpr", "fpr", "fpr_used", "d3", "l12_worst", "dlb_0.42", "hours_t4")
    print(json.dumps(dict(decision=v.get("decision"), primary=primary and {k: primary.get(k) for k in keys},
                          best=best and {k: best.get(k) for k in keys + ("dlb_042_corrected",)}),
                     ensure_ascii=False, default=float))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", nargs="+", required=True, help="glob выходов этапа P")
    ap.add_argument("--frigid", nargs="*", default=[], help="glob выходов A2 (frigid_*.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--frigid-order", choices=list(fr.ORDERS), default="tan",
                    help="tan — порядок авторов (основной); freq, fz — разведка")
    ap.add_argument("--primary", default="gen1@2:0.10:a",
                    help="основная политика FRIGID, заявленная заранее: размещение:FPR:гейт (вердикт — по ней)")
    ap.add_argument("--novelty-discount", type=float, default=ev.NOVELTY_DEFAULT,
                    help="делитель Δ3 FRIGID: запоминание декодером (clean — PubChem-подобные, класс 3 — нет)")
    ap.add_argument("--cond-rule", default="thr=-1")
    ap.add_argument("--domain", default="npx")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--w1", type=float, default=ev.W1_DEFAULT)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--sel-boot", type=int, default=500, help="повторов бутстрепа поправки на выбор политики")
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--s3-assumed", type=float, default=0.42)
    ap.add_argument("--load-hours", type=float, default=0.15, help="загрузка FRIGID и модели длины на тесте")
    ap.add_argument("--assets-manifest", default=None)
    ap.add_argument("--a0", default=None, help="class3_a0.json (gate_model — гейт A0 на запросах P)")
    return ap


def main(argv=None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
