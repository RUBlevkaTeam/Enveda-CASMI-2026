"""Калибровка локальной валидации по публичному лидерборду.

Скрытая публичная часть моделируется смесью сценариев «сплит × режим» с весами w ≥ 0 (Σw ≤ 1; остаток —
молекулы, которых не находит ни одна система). Для каждой системы, побывавшей на LB, локально считается MRR
в каждом сценарии; веса подбираются неотрицательными наименьшими квадратами под все публичные скоры.
Проверка — leave-one-out: предсказать скор каждого сабмита по весам, подобранным без него.

Запуск: python scripts/calibrate_lb.py
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from casmi import config, io, ltr, validation
from casmi.adducts import neutral_mass

SPLITS = ("enveda", "npx", "nph", "pcl", "npo")
MODES = ("a", "c")
# публичные скоры (EXPERIMENTS.md, раздел «Лидерборд»)
LB = {"v1": 0.120, "v2": 0.240, "v3": 0.003, "v4": 0.100, "v6": 0.103, "v8": 0.249, "v9": 0.254, "v10": 0.277, "v16": 0.313}


def model_rr(art, name, split, mode, answers):
    meta = json.loads((art / "models" / f"{name}.json").read_text())
    models = [lgb.Booster(model_file=str(art / "models" / fn)) for fn in (meta.get("files") or [f"{name}.txt"])]
    f = pd.read_parquet(art / "ltr" / meta["tag"] / f"eval_{split}_{mode}.parquet")
    sc = ltr.predict_ensemble(models, f, meta["features"])
    rr = pd.Series(ltr.evaluate_scores(f, sc, answers))
    top = (f.assign(_s=sc).sort_values(["molecule_id", "_s"], ascending=[True, False])
           .groupby("molecule_id").head(1).set_index("molecule_id"))
    cls = pd.Series(np.where(top["has_enveda"] == 1, "enveda", np.where(top["has_train"] == 1, "public", "external")),
                    index=top.index).reindex(rr.index).fillna("none")
    return rr, cls


def pmid_only_rr(art, split):
    lit = pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["inchikey14", "mass", "pmid"]).sort_values("mass", kind="stable")
    M, P, IK = lit["mass"].to_numpy(), lit["pmid"].to_numpy(), lit["inchikey14"].to_numpy()
    st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"])
    iks_of = st.groupby("metric_key")["inchikey14"].agg(set)
    rr = {}
    for mol, g in split.queries.groupby(io.C_MOL):
        t = np.nanmedian([neutral_mass(p, a, None) for p, a in zip(g[io.C_PMZ], g[io.C_ADDUCT])])
        lo, hi = np.searchsorted(M, [t * (1 - 5e-6), t * (1 + 5e-6)])
        idx = np.arange(lo, hi)
        top = idx[np.lexsort((idx, -P[idx]))][:25]
        true = iks_of.get(g["metric_key"].iloc[0], set())
        hit = [i for i, k in enumerate(IK[top]) if k in true]
        rr[mol] = 1 / (hit[0] + 1) if hit else 0.0
    return pd.Series(rr).reindex(list(split.answers)).fillna(0.0)


def main():
    art = config.artifacts_dir()
    v1 = json.loads((art / "results" / "v1_calib.json").read_text())["splits"]
    rows = {}
    for s in SPLITS:
        sp = validation.Split.load(art / "splits", s)
        pm = pmid_only_rr(art, sp).mean()
        for mode in MODES:
            rr2, cls2 = model_rr(art, "ltr2_EN", s, mode, sp.answers)
            rr8, _ = model_rr(art, "ltr4_ENP", s, mode, sp.answers)
            rr9, _ = model_rr(art, "A2", s, mode, sp.answers)
            rr10, _ = model_rr(art, "A3", s, mode, sp.answers)
            rr16, _ = model_rr(art, "A4P", s, mode, sp.answers)
            rows[f"{s}_{mode}"] = {
                "v1": v1[s]["a"]["mrr"] if mode == "a" else 0.0,   # пул v1 — только train
                "v2": rr2.mean(),
                "v3": (rr2 * (cls2 == "enveda")).mean(),
                "v4": (rr2 * (cls2 == "public")).mean(),
                "v6": pm,
                "v8": rr8.mean(),
                "v9": rr9.mean(),
                "v10": rr10.mean(),
                "v16": rr16.mean(),
            }
    A = pd.DataFrame(rows).loc[list(LB)]            # системы × сценарии
    b = pd.Series(LB)
    print("Локальный MRR систем по сценариям:")
    print(A.round(3).to_string())

    def fit(A_, b_):
        # Σw ≤ 1 как мягкое ограничение: строка с большим весом, штрафующая превышение, — через переменную остатка
        n = A_.shape[1]
        A_aug = np.vstack([A_.to_numpy(), 10 * np.ones((1, n + 1))[:, :n]])
        A_aug = np.hstack([A_aug, np.r_[np.zeros(len(A_)), 10.0][:, None]])  # остаток «ненаходимые»
        b_aug = np.r_[b_.to_numpy(), 10.0]
        r = lsq_linear(A_aug, b_aug, bounds=(0, 1))
        return pd.Series(r.x[:n], index=A_.columns), r.x[n]

    w, u = fit(A, b)
    pred = A.to_numpy() @ w.to_numpy()
    print("\nВеса сценариев (доля публичной части):")
    print(w[w > 1e-3].round(3).to_string(), f"\nненаходимые (остаток): {u:.3f}")
    print("\nЛидерборд vs калиброванная смесь:")
    loo, loo_w = {}, {}
    for k in LB:
        wk, _ = fit(A.drop(index=k), b.drop(index=k))
        loo[k] = float(A.loc[k].to_numpy() @ wk.to_numpy())
        loo_w[f"loo_{k}"] = {s: float(v) for s, v in wk.items() if v > 1e-6}
    print(pd.DataFrame({"LB": b, "подгонка": pred, "leave-one-out": pd.Series(loo)}).round(3).to_string())

    # прогноз публичного скора для моделей, которых не было на LB (по откалиброванным весам)
    cand = {}
    for name in ("ltr2_EN", "ltr4_ENP", "plain2", "A2", "B2", "A3", "A3P", "A4", "A4P"):
        row = {}
        for s in SPLITS:
            sp = validation.Split.load(art / "splits", s)
            for mode in MODES:
                try:
                    rr, _ = model_rr(art, name, s, mode, sp.answers)
                    row[f"{s}_{mode}"] = rr.mean()
                except FileNotFoundError:
                    row[f"{s}_{mode}"] = np.nan
        cand[name] = row
    C = pd.DataFrame(cand).T[A.columns]
    C["прогноз LB"] = C.fillna(0).to_numpy() @ w.to_numpy()
    print("\nПрогноз по калиброванной смеси (веса выше):")
    print(C[[c for c in C.columns if c.split("_")[0] in ("npx", "nph", "npo") or c == "прогноз LB"]].round(3).to_string())
    pd.Series(w).to_json(art / "results" / "lb_calibration_weights.json")
    # наборы весов для проверки устойчивости решений (casmi.calib): точечный + leave-one-out
    sets = {"point": {s: float(v) for s, v in w.items() if v > 1e-6}, **loo_w}
    (art / "results" / "lb_calibration_weights_sets.json").write_text(json.dumps(sets, indent=1))
    print(f"\nсохранено наборов весов: {len(sets)}")


if __name__ == "__main__":
    main()
