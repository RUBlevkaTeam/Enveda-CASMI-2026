"""Этап A0 трека A (класс 3): разбор готовых выходов симуляции E1 без новых вычислений (docs/class3-plan.md §5).

Входы — выходы кернелов casmi-e1sim-s<k> (rows_s<k>_p*.parquet: gid, label, pid, ckey + 94 признака Engine.run;
groups_s<k>.parquet: строка на запрос, cls, mode, is_np, fzmax, lib_max, top_sim, …) и OOF ранкера E1-lite
(e1rank_oof.parquet кернела casmi-e1rank: gid, ckey, label, oof — строки в порядке casmi.e1.rank.load: части по
отсортированному пути, устойчиво по gid). Класс 3 симуляции — режим C3a: из пула убраны истинная и её дубли v14,
родственники остались; истинная может прийти только генерацией R0 (Engine.generate, is_gen = 1).

Что считается (всё — по OOF-скорам, т.е. как ранжировал бы E1-lite без утечки):
  группа  — ранг истинной в полном списке (как m4: пул и сгенерированные вместе), в списке только пула (t_pool) и среди
            сгенерированных (g_truth); лучший OOF пула / сгенерированного, отрыв, признаки гейта;
  гейт    — ROC «класс 3 против 1–2» и «3 против 2» по одиночным признакам (ориентация — по знаку AUC) и по логистической
            регрессии (CV по структурам), TPR при FPR 0.05/0.10/0.15; с признаками генерации и без них. FPR «3 против 1–2»
            взвешен к смеси теста (класс 1 — доля --w1 среди 1–2, evalc3.neg_weights), а не к смеси симуляции;
  вставка — политики gen1@1, gen1@2, gen1-3@2,4,6, gen1-3@3,5,7 поверх списка пула при гейте (порог OOF-гейта на FPR
            0.05/0.10/0.15 и без гейта) против «как есть» (m4) и «только пул»: ΔMRR по классам и режимам, ΔLB на сетке s3
            с долей класса 1 среди 1–2 = --w1, бутстреп по структурам; эмпирическая цена вставки L12 у загейченных
            классов 1–2 и сверка с моделью прироста (evalc3.gain с измеренными p1, TPR, FPR, q).
Продукты: class3_a0.json (сводка; gate_model — логистическая регрессия гейта, обученная на всех группах: A3 применяет её к
запросам этапа P как гейт, не обученный на P), a0_groups.parquet (строка на группу), a0_gate.csv, a0_policies.csv.

  python -m casmi.gen3.a0 --rows '…/rows_s*_p*.parquet' --groups '…/groups_s*.parquet' --oof …/e1rank_oof.parquet --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.gen3 import evalc3 as ev

# признаки, постоянные внутри группы (Engine.run пишет их в каждую строку): берутся из первой строки группы
GROUP_FEATS = ["lib_grp_max", "ap_grp_max", "top_sim", "top_sim_np", "n_analog_hi", "fz_grp_ent", "fz_grp_gap",
               "n_formula", "target_mass", "n_query", "q_npeaks", "n_cand"]
ROW_COLS = ["gid", "label", "pid", "ckey", "is_gen", "gen_parent_sim", "fz"] + GROUP_FEATS
# признаки гейта: без генерации (что видно у любого запроса) и с генерацией (OOF сгенерированных против пула)
GATE_BASE = ["lib_grp_max", "ap_grp_max", "top_sim", "top_sim_np", "n_analog_hi", "fz_grp_ent", "fz_grp_gap",
             "n_formula", "target_mass", "q_npeaks", "n_cand", "fzmax", "best_pool", "pool_gap12"]
GATE_GEN = GATE_BASE + ["n_gen_u", "best_gen", "margin", "top1_is_gen", "gen_parent_sim_max"]
LOG = []


def log(*a):
    msg = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    LOG.append(msg)
    print(msg, flush=True)


def expand(patterns) -> list[str]:
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        out += hits if hits else ([p] if os.path.exists(p) else [])
    return sorted(set(out))


# ------------------------------------------------------------------------------------------------ загрузка
def load(rows_paths, groups_paths, oof_path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Строки в порядке casmi.e1.rank.load + OOF; сверка (gid, ckey, label) построчно, иначе — по номеру внутри группы."""
    import pyarrow.parquet as pq

    parts = []
    for p in rows_paths:
        have = set(pq.ParquetFile(p).schema_arrow.names)
        miss = [c for c in ROW_COLS if c not in have]
        assert not miss, f"{p}: нет колонок {miss}"
        parts.append(pd.read_parquet(p, columns=ROW_COLS))
    R = pd.concat(parts, ignore_index=True)
    del parts
    o = np.argsort(R["gid"].to_numpy(), kind="stable")
    R = R.iloc[o].reset_index(drop=True)
    R["ckey"] = R["ckey"].astype(str)
    G = pd.concat([pd.read_parquet(p) for p in groups_paths], ignore_index=True)
    G = G[G["done"].astype(bool)].drop_duplicates("gid").sort_values("gid").reset_index(drop=True)
    info = dict(n_rows=int(len(R)), n_groups_rows=int(R["gid"].nunique()), n_groups_file=int(len(G)))
    O = pd.read_parquet(oof_path)
    O["ckey"] = O["ckey"].astype(str)
    same = (len(O) == len(R) and np.array_equal(O["gid"].to_numpy(), R["gid"].to_numpy())
            and np.array_equal(O["ckey"].to_numpy(), R["ckey"].to_numpy())
            and np.array_equal(O["label"].to_numpy(np.int8), R["label"].to_numpy(np.int8)))
    if same:
        R["oof"] = O["oof"].to_numpy(np.float64)
        info["oof_align"] = "rows"
    else:
        # другой порядок частей: внутри группы строки идут в порядке записи шарда — сверка по (gid, номер в группе)
        R["_j"] = R.groupby("gid").cumcount()
        O["_j"] = O.groupby("gid").cumcount()
        M = R.merge(O[["gid", "_j", "ckey", "label", "oof"]], on=["gid", "_j"], how="left", suffixes=("", "_o"))
        ok = (M["ckey"] == M["ckey_o"]) & (M["label"].astype(np.int8) == M["label_o"].fillna(-1).astype(np.int8))
        assert ok.mean() > 0.999, f"OOF не совпадает со строками: совпало {ok.mean():.4f}"
        R = M.loc[ok, R.columns.tolist() + ["oof"]].drop(columns="_j").reset_index(drop=True)
        info["oof_align"] = f"gid+номер, отброшено строк {int((~ok).sum())}"
    keep = R["gid"].isin(G["gid"])
    info["rows_without_group"] = int((~keep).sum())
    R = R[keep].reset_index(drop=True)
    G = G[G["gid"].isin(R["gid"].unique())].reset_index(drop=True)
    return R, G, info


# ------------------------------------------------------------------------------------------------ группы
def _ranked(df: pd.DataFrame) -> pd.DataFrame:
    """Порядок списка яч. 20 E006: по OOF (устойчиво), повтор ключа пропускается; r — ранг в группе."""
    d = df.assign(_i=np.arange(len(df))).sort_values(["gid", "oof", "_i"], ascending=[True, False, True],
                                                    kind="mergesort")
    d = d.drop_duplicates(["gid", "ckey"], keep="first")
    d["r"] = d.groupby("gid").cumcount() + 1
    return d


def group_table(R: pd.DataFrame, G: pd.DataFrame) -> pd.DataFrame:
    full = _ranked(R)
    pool = _ranked(R[R["is_gen"] < 0.5])
    gen = _ranked(R[R["is_gen"] > 0.5])
    T = G.set_index("gid")[["key", "cls", "mode", "is_np", "n_pos", "truth_gen", "fzmax", "lib_max", "n_gen"]].copy()
    first = R.groupby("gid")[GROUP_FEATS].first()
    T = T.join(first, rsuffix="_row")
    T["t_full"] = full[full["label"] > 0].groupby("gid")["r"].min().reindex(T.index).fillna(0).astype(np.int64)
    T["t_pool"] = pool[pool["label"] > 0].groupby("gid")["r"].min().reindex(T.index).fillna(0).astype(np.int64)
    T["g_truth"] = gen[gen["label"] > 0].groupby("gid")["r"].min().reindex(T.index).fillna(0).astype(np.int64)
    T["n_pool_u"] = pool.groupby("gid").size().reindex(T.index).fillna(0).astype(np.int64)
    T["n_gen_u"] = gen.groupby("gid").size().reindex(T.index).fillna(0).astype(np.int64)
    bp = pool[pool["r"] == 1].set_index("gid")["oof"]
    bp2 = pool[pool["r"] == 2].set_index("gid")["oof"]
    bg = gen[gen["r"] == 1].set_index("gid")["oof"]
    T["best_pool"] = bp.reindex(T.index)
    T["pool_gap12"] = (bp - bp2).reindex(T.index)
    T["best_gen"] = bg.reindex(T.index)
    lo = float(np.nanmin(R["oof"])) - 1.0 if len(R) else -1.0
    T["margin"] = T["best_gen"].fillna(lo) - T["best_pool"].fillna(lo)
    top = full[full["r"] == 1].set_index("gid")
    T["top1_is_gen"] = (top["is_gen"] > 0.5).reindex(T.index).fillna(False).astype(float)
    T["gen_parent_sim_max"] = R[R["is_gen"] > 0.5].groupby("gid")["gen_parent_sim"].max().reindex(T.index)
    T["rr_full"] = ev.rr(T["t_full"])
    T["rr_pool"] = ev.rr(T["t_pool"])
    return T.reset_index()


# ------------------------------------------------------------------------------------------------ гейт
def gate_scores(T: pd.DataFrame, feats: list[str], folds: int = 5, l2: float = 1.0) -> np.ndarray:
    y = (T["cls"] == 3).to_numpy(float)
    X = T[feats].to_numpy(np.float64)
    return ev.cv_logistic(X, y, ev.stable_fold(T["key"].astype(str), folds), l2)


def gate_tables(T: pd.DataFrame, folds: int, w1: float = ev.W1_DEFAULT) -> tuple[pd.DataFrame, dict]:
    rows = []
    y3 = (T["cls"] == 3).to_numpy()
    sub2 = T["cls"].isin([2, 3]).to_numpy()
    w = ev.neg_weights(T["cls"].to_numpy(), None, w1)
    for f in GATE_GEN:
        s = T[f].to_numpy(np.float64)
        a = ev.auc(s, y3)
        sign = 1.0 if (np.isnan(a) or a >= 0.5) else -1.0
        r12 = ev.gate_report(sign * s, y3, w=w)
        r2 = ev.gate_report(sign * s[sub2], y3[sub2])
        rows.append(dict(feature=f, sign=sign, auc_3v12=r12["auc"], tpr10_3v12=r12["fpr0.10"]["tpr"],
                         auc_3v2=r2["auc"], tpr10_3v2=r2["fpr0.10"]["tpr"], nan_share=float(np.isnan(s).mean())))
    single = pd.DataFrame(rows).sort_values("auc_3v12", ascending=False)
    out = {}
    for name, feats in (("lr_base", GATE_BASE), ("lr_gen", GATE_GEN)):
        sc = gate_scores(T, feats, folds)
        T[f"gate_{name}"] = sc
        out[name] = {"3v12": ev.gate_report(sc, y3, w=w), "3v2": ev.gate_report(sc[sub2], y3[sub2])}
        m = ev.fit_logistic(T[feats].to_numpy(np.float64), y3.astype(float))
        out[name]["model"] = dict(feats=list(feats), mu=m["mu"].tolist(), sd=m["sd"].tolist(), beta=m["beta"].tolist())
        for m, x in T.groupby("mode"):
            yy = (x["cls"] == 3).to_numpy()
            out[name][f"3v12_mode={m}"] = ev.gate_report(x[f"gate_{name}"].to_numpy(), yy,
                                                         w=ev.neg_weights(x["cls"].to_numpy(), None, w1))
    return single, out


# ------------------------------------------------------------------------------------------------ вставка
def policy_table(T: pd.DataFrame, gate_col: str, s3_grid, w1: float, n_boot: int, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Политики поверх списка пула (база — «только пул»); Δ против пула и против «как есть» (m4)."""
    y3 = (T["cls"] == 3).to_numpy()
    sc = T[gate_col].to_numpy(np.float64)
    cls = T["cls"].to_numpy()
    w = ev.neg_weights(cls, None, w1)               # FPR — к смеси классов 1–2 теста (w1), а не симуляции
    gates = {"none": np.ones(len(T), bool)}
    for t in ev.FPR_TARGETS:
        thr = ev.tpr_at_fpr(sc, y3, t, w)["thr"]
        gates[f"fpr{t:.2f}"] = np.isfinite(sc) & (sc >= thr)
    base_pool, base_full = T["rr_pool"].to_numpy(), T["rr_full"].to_numpy()
    rows, boots = [], {}
    for pname, ranks in ev.PLACEMENTS.items():
        for gname, g in gates.items():
            rk = ev.policy_ranks(T["t_pool"], T["g_truth"], T["n_pool_u"], g, ranks, T["n_gen_u"])
            new = ev.rr(rk)
            d = new - base_pool
            dfull = new - base_full
            rec = dict(policy=pname, gate=gname, tpr=float(g[y3].mean()), fpr=float(w[g & ~y3].sum()),
                       fpr_unweighted=float(g[~y3].mean()), fpr3v2=float(g[cls == 2].mean()) if (cls == 2).any() else 0.0,
                       mrr=float(new.mean()))
            for c in (1, 2, 3):
                m = cls == c
                rec[f"d_pool_cls{c}"] = float(d[m].mean()) if m.any() else np.nan
                rec[f"d_m4_cls{c}"] = float(dfull[m].mean()) if m.any() else np.nan
            for s3 in s3_grid:
                rec[f"dlb_pool_s{s3:.2f}"] = ev.delta_lb(rec["d_pool_cls3"], ev.mix12(d[cls == 1], d[cls == 2], w1), s3)
                rec[f"dlb_m4_s{s3:.2f}"] = ev.delta_lb(rec["d_m4_cls3"], ev.mix12(dfull[cls == 1], dfull[cls == 2], w1), s3)
            g12 = g & ~y3
            has = T["n_gen_u"].to_numpy() > 0
            q = ev.q_from_ranks(T["t_pool"].to_numpy()[g12 & has]) if (g12 & has).any() else {}
            # модель (вставка у каждой загейченной с генерацией) × доля таких; для одной вставки равна прямому замеру
            rec["l12_model"] = (ev.l12(q, ranks) * float(has[g12].mean())) if q else 0.0
            rec["l12_direct"] = float(-d[g12].mean()) if g12.any() else 0.0
            rec["gen_share_gated12"] = float(has[g12].mean()) if g12.any() else 0.0
            for m, x in T.assign(_d=d).groupby("mode"):
                rec[f"d_pool_cls3_mode={m}"] = float(x.loc[x["cls"] == 3, "_d"].mean()) if (x["cls"] == 3).any() else np.nan
            rows.append(rec)
            if n_boot and gname == "fpr0.10":
                boots[pname] = {f"{s3:.2f}": ev.bootstrap_delta(d[cls == 3], d[cls == 1], d[cls == 2], s3, w1, n_boot, seed)
                                for s3 in s3_grid}
    return pd.DataFrame(rows), boots


def model_check(T: pd.DataFrame, P: pd.DataFrame, gate_col: str, w1: float) -> dict:
    """Модель прироста с измеренными входами против прямого замера (gen1@2 и gen1-3@2,4,6 при FPR 0.10)."""
    y3 = (T["cls"] == 3).to_numpy()
    p1 = float((T.loc[y3, "g_truth"] == 1).mean()) if y3.any() else 0.0
    out = {"p1_R0_cls3": p1, "p2_R0_cls3": float((T.loc[y3, "g_truth"] == 2).mean()) if y3.any() else 0.0,
           "p3_R0_cls3": float((T.loc[y3, "g_truth"] == 3).mean()) if y3.any() else 0.0}
    for pname in ("gen1@2", "gen1-3@2,4,6"):
        r = P[(P["policy"] == pname) & (P["gate"] == "fpr0.10")].iloc[0]
        ranks = ev.PLACEMENTS[pname]
        p = [out["p1_R0_cls3"], out["p2_R0_cls3"], out["p3_R0_cls3"]][:len(ranks)]
        sc = T[gate_col].to_numpy(np.float64)
        thr = ev.tpr_at_fpr(sc, y3, 0.10, ev.neg_weights(T["cls"].to_numpy(), None, w1))["thr"]
        g = np.isfinite(sc) & (sc >= thr)
        g12 = g & ~y3 & (T["n_gen_u"].to_numpy() > 0)
        q = ev.q_from_ranks(T["t_pool"].to_numpy()[g12]) if g12.any() else {}
        # Δ3 модели: TPR · Σ p_j / r_j при условии, что под гейтом точность генерации та же, что у всего класса 3
        p_g = [float((T.loc[y3 & g, "g_truth"] == j + 1).mean()) if (y3 & g).any() else 0.0 for j in range(len(ranks))]
        out[pname] = dict(model_d3=float(r["tpr"]) * ev.g3(p, ranks), model_d3_gated_p=float(r["tpr"]) * ev.g3(p_g, ranks),
                          direct_d3=float(r["d_pool_cls3"]), model_l12=ev.l12(q, ranks) if q else 0.0,
                          direct_l12=float(r["l12_direct"]), fpr=float(r["fpr"]), tpr=float(r["tpr"]))
    return out


# ------------------------------------------------------------------------------------------------ сводка
def by_class(T: pd.DataFrame) -> dict:
    def f(x):
        return dict(n=int(len(x)), mrr_m4=float(x["rr_full"].mean()), mrr_pool=float(x["rr_pool"].mean()),
                    truth_in=float((x["n_pos"] > 0).mean()), truth_gen=float((x["g_truth"] > 0).mean()),
                    gen_top1=float((x["g_truth"] == 1).mean()), top1_is_gen=float(x["top1_is_gen"].mean()),
                    rr_gen_given_gen=float(ev.rr(x.loc[x["g_truth"] > 0, "t_full"]).mean()) if (x["g_truth"] > 0).any() else None,
                    n_gen_u_med=float(x["n_gen_u"].median()))
    out = ev.summarize_by(T, "cls", f)
    for (c, m), x in T.groupby(["cls", "mode"]):
        out[f"cls={c},mode={m}"] = f(x)
    for (c, m), x in T.groupby(["cls", "is_np"]):
        out[f"cls={c},is_np={m}"] = f(x)
    return out


def run(args) -> dict:
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, groups = expand(args.rows), expand(args.groups)
    log(f"частей строк {len(rows)}, групп {len(groups)}, OOF {args.oof}")
    R, G, info = load(rows, groups, args.oof)
    log("загружено:", json.dumps(info, ensure_ascii=False))
    T = group_table(R, G)
    del R
    single, gate = gate_tables(T, args.folds, args.w1)
    log("гейт (LR, 3 против 1–2):", {k: round(v["3v12"]["auc"], 3) for k, v in gate.items()})
    gate_model = {k: v.pop("model") for k, v in gate.items()}
    P, boots = policy_table(T, "gate_lr_gen", ev.S3_GRID, args.w1, args.boot)
    P_base, _ = policy_table(T, "gate_lr_base", ev.S3_GRID, args.w1, 0)
    P_base["gate_model"] = "lr_base"
    P["gate_model"] = "lr_gen"
    PP = pd.concat([P, P_base], ignore_index=True)
    mc = model_check(T, P, "gate_lr_gen", args.w1)
    best = P[P["gate"] != "none"].sort_values("dlb_pool_s0.42", ascending=False).iloc[0].to_dict()
    summary = dict(stage="A0", inputs=dict(rows=len(rows), groups=len(groups), oof=str(args.oof)), load=info,
                   w1=args.w1, by_class=by_class(T), gate=gate, gate_model=gate_model,
                   gate_single_top=single.head(8).to_dict("records"),
                   policies_fpr010=P[P["gate"] == "fpr0.10"].to_dict("records"), best_policy=best, bootstrap=boots,
                   model_check=mc, seconds=round(time.time() - t0, 1),
                   notes=["класс 3 — C3a (родственники истинной остались в пуле и библиотеке): полнота генерации — верхняя "
                          "оценка; на LB генерация §12 дала в 4.4 раза меньше симуляции",
                          "база политик — список пула без сгенерированных по OOF E1-lite; «как есть» — список m4"])
    T.to_parquet(out / "a0_groups.parquet", index=False)
    single.to_csv(out / "a0_gate.csv", index=False)
    PP.to_csv(out / "a0_policies.csv", index=False)
    (out / "class3_a0.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    log("итог:", json.dumps({"by_class": {k: summary["by_class"][k] for k in ("cls=1", "cls=2", "cls=3")
                                          if k in summary["by_class"]}, "best": {k: best[k] for k in
                            ("policy", "gate", "tpr", "fpr", "d_pool_cls3", "dlb_pool_s0.42")}},
                           ensure_ascii=False, default=float))
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", nargs="+", required=True, help="части rows_s*_p*.parquet (glob)")
    ap.add_argument("--groups", nargs="+", required=True, help="groups_s*.parquet (glob)")
    ap.add_argument("--oof", required=True, help="e1rank_oof.parquet (casmi-e1rank)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5, help="фолды CV гейта (по структурам)")
    ap.add_argument("--w1", type=float, default=ev.W1_DEFAULT, help="доля класса 1 среди классов 1–2 теста")
    ap.add_argument("--boot", type=int, default=1000, help="повторов бутстрепа (0 — без)")
    return ap


def main(argv=None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
