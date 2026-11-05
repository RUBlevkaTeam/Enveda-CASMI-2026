"""Локальная лаборатория ранкера OURS на готовых таблицах признаков (EXPERIMENTS §61): абляции без пересборки признаков.

Вход: выход кернелов casmi-train-a4pfeat (train и 4 сценария CALIB) и casmi-train-a4ptrain (A4R: бустеры, results) в data/ltr.
Сценарии, веса и молекулы — из results A4R; rr считает ltr.evaluate_scores, как ltr.py evaluate. Потоков по умолчанию 5: система не выше 70% (другие процессы занимают 10+ ядер).

  python scripts/ltr_lab.py repro                                  # A4R заново: CALIB против results/A4R.json, разброс сидов
  python scripts/ltr_lab.py batch --configs cfg.json               # список конфигураций: один сид × 4 фолда, Δ к конфигурации base
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import calib, ltr

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data/ltr/art/ltr/rec2fpFP"
A4R = ROOT / "data/ltr/a4ptrain/art"
SCEN = ("npx_a", "pcl_a", "nph_c", "npo_c")
THREADS = int(os.environ.get("LAB_THREADS", 5))


def a4r_meta() -> dict:
    return json.loads((A4R / "models/A4R.json").read_text())


def eval_data() -> dict:
    res = json.loads((A4R / "results/A4R.json").read_text())
    out = {}
    for s in SCEN:
        sp, mode = s.split("_")
        out[s] = (pd.read_parquet(FEAT / f"eval_{s}.parquet"), {m: "" for m in res["splits"][sp][mode]["rr"]})
    return out


def rr_all(score_fn, ev: dict) -> dict:
    return {s: pd.Series(ltr.evaluate_scores(f, score_fn(f), ans)) for s, (f, ans) in ev.items()}


def report(rr: dict, base: dict | None, w: dict) -> dict:
    r = {s: round(float(v.mean()), 4) for s, v in rr.items()}
    r["calib"] = round(calib.calib_score(rr, w), 5)
    if base is not None:
        d, lo, hi = calib.paired_bootstrap(rr, base, w)
        r["delta"], r["ci"] = round(d, 5), [round(lo, 5), round(hi, 5)]
    return r


def light_report(rr: dict, ev: dict, limit: float = 500.0) -> dict:
    """MRR сценариев по молекулам массой ≤ limit и выше (масса — q_mass кадра; docs/error-review-2026-11-05.md)."""
    out = {}
    for s, (f, _) in ev.items():
        m = f.drop_duplicates("molecule_id").set_index("molecule_id")["q_mass"]
        v = rr[s]
        lo = v[v.index.map(lambda x: m.get(x, 0.0) <= limit)]
        out[s] = [round(float(lo.mean()), 4), round(float(v.drop(lo.index).mean()), 4), len(lo)]
    return out


def boosters(paths) -> list:
    return [lgb.Booster(model_file=str(p)) for p in paths]


def cmd_repro(a):
    meta, ev = a4r_meta(), eval_data()
    w = json.loads((A4R / "results/lb_calibration_weights.json").read_text())
    feats = meta["features"]
    files = [A4R / "models" / f for f in meta["files"]]
    full = rr_all(lambda f: ltr.predict_ensemble(boosters(files), f, feats), ev)
    print("A4R, все бустеры:", report(full, None, w), "| в results:", json.loads((A4R / "results/A4R.json").read_text())["calib"])
    for i in range(0, len(files), ltr.N_FOLDS):
        part = boosters(files[i:i + ltr.N_FOLDS])
        print(f"сид {i // ltr.N_FOLDS}:", report(rr_all(lambda f: ltr.predict_ensemble(part, f, feats), ev), full, w))
    one = boosters(files[:1])
    print("один бустер:", report(rr_all(lambda f: ltr.predict_ensemble(one, f, feats), ev), full, w))


GROUPS = {   # группы признаков A4R по смыслу; порядок проверок важен: первое совпадение
    "frag": lambda c: c.startswith(("frag_", "subf_", "q_best_subf")),
    "analog": lambda c: c.startswith("an_"),
    "fpnet": lambda c: c.startswith("fp_"),
    "library": lambda c: c.startswith(("cos_", "ent_", "nl_", "fq_", "nmatch", "n_qhit", "q_best_cos", "q_best_ent")),
    "popularity": lambda c: c.startswith(("pmid_", "co_", "q_best_pmid")) or c in ("is_lit", "pubchem_only"),
    "np_prior": lambda c: c in ("np_likeness", "in_coconut", "has_train"),
    "formula": lambda c: c in ("n_C", "n_H", "n_N", "n_O", "n_S", "n_P", "n_hal", "dbe", "n_isomers", "form_share", "n_spec"),
    "query": lambda c: c.startswith("q_"),
    "ppm": lambda c: c in ("ppm", "abs_ppm"),
}


def group_of(c: str) -> str:
    return next((g for g, f in GROUPS.items() if f(c)), "other")


def load_train(feats: list) -> pd.DataFrame:
    need = list(dict.fromkeys(feats + ["_qid", "_fold", "label", "_pop", "_mode", "pmid_log", "molecule_id"]))
    df = pd.read_parquet(FEAT / "train.parquet", columns=need)
    f64 = [c for c in feats if df[c].dtype == np.float64]
    df[f64] = df[f64].astype(np.float32)
    return df


def run_config(cfg: dict, df: pd.DataFrame, all_feats: list, ev: dict, w: dict, base_rr: dict | None) -> tuple:
    """cfg: name; drop — группы признаков; drop_cols, drop_prefix — отдельные признаки; pops; class_mult {класс: множитель};
    mix False — без весов смеси, mix_pow — вес смеси в степени; frac — доля запросов (равные доли в каждом _pop); modes — режимы запросов; params — параметры LightGBM; clip — верхние границы признаков; seed."""
    t0 = time.time()
    feats = [c for c in all_feats if group_of(c) not in cfg.get("drop", ()) and c not in cfg.get("drop_cols", ())
             and not c.startswith(tuple(cfg.get("drop_prefix", ())) or ("\0",))]
    d = df[df["_pop"].isin(cfg["pops"])] if cfg.get("pops") else df
    if cfg.get("modes"):                        # только запросы этих режимов (a — ответ в библиотеке, c — нет)
        d = d[d["_mode"].isin(cfg["modes"])]
    if cfg.get("frac"):
        q = d.groupby("_pop")["_qid"].unique()
        rng = np.random.default_rng(cfg.get("seed", 0))
        keep = np.concatenate([rng.choice(v, int(len(v) * cfg["frac"]), replace=False) for v in q])
        d = d[d["_qid"].isin(keep)]
    d = d.reset_index(drop=True)
    weight = ltr.mixture_weights(d) if cfg.get("mix", True) else None
    if cfg.get("mix_pow") is not None:          # смесь наполовину: вес^p, средний вес запроса снова 1
        weight = weight ** cfg["mix_pow"]
        weight = weight / pd.Series(weight).groupby(d["_qid"].to_numpy()).first().mean()
    if cfg.get("class_mult"):
        cls = ltr.query_classes(d)
        weight = (weight if weight is not None else np.ones(len(d))) * cls.map(lambda c: cfg["class_mult"].get(c, 1.0)).to_numpy()
        weight = weight / pd.Series(weight).groupby(d["_qid"].to_numpy()).first().mean()
    clip = cfg.get("clip") or {}                # верхняя граница счётчика и на обучении, и на оценке
    if clip:
        d = d.assign(**{c: d[c].clip(upper=v) for c, v in clip.items()})
    params = {**ltr.REC_PARAMS, "num_threads": THREADS, **cfg.get("params", {})}
    models = ltr.train_ensemble(d, feats, params, weight, seeds=(cfg.get("seed", 0),), verbose=False)
    rr = rr_all(lambda f: ltr.predict_ensemble(models, f.assign(**{c: f[c].clip(upper=v) for c, v in clip.items()}), feats), ev)
    r = report(rr, base_rr, w)
    r["light"] = light_report(rr, ev)
    r.update(name=cfg["name"], n_feats=len(feats), n_queries=int(d["_qid"].nunique()), seconds=round(time.time() - t0),
             iterations=[m.best_iteration for m in models])
    return r, rr


def cmd_batch(a):
    meta, ev = a4r_meta(), eval_data()
    w = json.loads((A4R / "results/lb_calibration_weights.json").read_text())
    feats = meta["features"]
    print({g: sum(group_of(c) == g for c in feats) for g in [*GROUPS, "other"]}, flush=True)
    df = load_train(feats)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_rr = None
    if (out / "base.rr.json").exists():
        base_rr = {k: pd.Series(v) for k, v in json.loads((out / "base.rr.json").read_text()).items()}
    for cfg in json.loads(Path(a.configs).read_text()):
        if (out / f"{cfg['name']}.json").exists():
            continue
        r, rr = run_config(cfg, df, feats, ev, w, base_rr)
        if cfg["name"] == "base":
            base_rr = rr
            (out / "base.rr.json").write_text(json.dumps({k: v.to_dict() for k, v in rr.items()}))
        (out / f"{cfg['name']}.json").write_text(json.dumps(r))
        (out / f"{cfg['name']}.rr.json").write_text(json.dumps({k: v.to_dict() for k, v in rr.items()}))
        print(json.dumps(r, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("repro")
    b = sub.add_parser("batch")
    b.add_argument("--configs", required=True)
    b.add_argument("--out", default=str(ROOT / "data/ltr/lab"))
    a = ap.parse_args()
    t0 = time.time()
    {"repro": cmd_repro, "batch": cmd_batch}[a.cmd](a)
    print(f"{time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
