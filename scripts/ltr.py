"""LTR-пайплайн: признаки для обучения/оценки, обучение LightGBM, оценка по режимам, важности.

  python scripts/ltr.py build-train --n-env 4000 --n-np 4000   # → artifacts/ltr/train.parquet
  python scripts/ltr.py build-eval                             # → artifacts/ltr/eval_<split>_<mode>.parquet
  python scripts/ltr.py train --name ltr1 --pops E N           # → artifacts/models/ltr1.txt
  python scripts/ltr.py evaluate --name ltr1                   # MRR по сплитам/режимам → results/ltr1.json
  python scripts/ltr.py importance --name ltr1                 # gain, SHAP, MRR одного признака
Пул везде: train ∪ COCONUT. Параметры предобработки: v2h (разбор аддуктов, масса по формуле).
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import analogs, config, features, library, ltr, metric, validation

PARAMS = config.BaselineParams(adducts="parsed", pool_key="metric_key", pool_mass="formula", tie_order="hash")
EVAL_MODES = ("a", "b", "c", "c0")
PUBCHEM = True  # литературный слой PubChem во внешнем пуле


def load_env():
    art = config.artifacts_dir()
    cache = library.RowCache.load(art / "baseline_cache")
    st = pd.read_parquet(art / "structures.parquet")
    keys = library.row_metric_keys(cache.rows, st)
    cache.rows["metric_key"] = keys
    co = pd.read_parquet(art / "external" / "coconut.parquet")
    lit = pd.read_parquet(art / "pubchem" / "lit.parquet")
    pm_ik = pd.read_parquet(art / "pubchem" / "pmid_by_ik14.parquet")["pubchem_pmid"]
    # метаданные структур (не зависят от маски): COCONUT, NP-likeness, популярность (PMID), литературный слой
    tr = st.assign(pmid=st["inchikey14"].map(pm_ik)).groupby("metric_key")["pmid"].max()
    parts = [pd.DataFrame({"pmid": tr}),
             pd.DataFrame({"in_coconut": 1, "np_likeness": co["np_likeness"].to_numpy(),
                           "pmid": co["inchikey14"].map(pm_ik).to_numpy()}, index=co["metric_key"].to_numpy()),
             pd.DataFrame({"pmid": lit["pmid"].to_numpy(), "is_lit": 1}, index=lit["metric_key"].to_numpy())]
    struct_meta = pd.concat(parts).groupby(level=0).agg({"in_coconut": "max", "np_likeness": "first",
                                                         "pmid": "max", "is_lit": "max"})
    struct_meta["is_lit"] = struct_meta["is_lit"].fillna(0).where(struct_meta["pmid"].fillna(0) < 1, 1)
    true_ik14 = st.groupby("metric_key")["inchikey14"].agg(set).to_dict()
    # внешний пул: COCONUT ∪ литературный слой PubChem (без дублей с COCONUT; дубли с train — под маской)
    ext = pd.concat([co, lit.loc[lit["in_coconut"] == 0, ["metric_key", "inchikey14", "smiles", "formula", "mass"]]],
                    ignore_index=True) if PUBCHEM else co
    idx_dir = art / "analog_index"
    if not (idx_dir / "n_rows.txt").exists():
        analogs.SpectralIndex.build(cache.store).save(idx_dir)
    analog = analogs.AnalogContext.load(art, keys, analogs.SpectralIndex.load(idx_dir))
    return art, cache, keys, ext, struct_meta, analog, true_ik14, set(lit["metric_key"]) | set(
        st.loc[st["inchikey14"].isin(set(lit.loc[lit["in_train"] == 1, "inchikey14"])), "metric_key"])


def cmd_build_train(args):
    art, cache, keys, co, struct_meta, analog, true_ik14, pc_keys = load_env()
    exclude = set()
    for s in ("enveda", "npx"):
        exclude |= validation.Split.load(art / "splits", s).holdout_keys
    t0 = time.time()
    coco_keys = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key"])["metric_key"])
    for s in ("nph", "pcl"):
        if (art / "splits" / f"{s}.parquet").exists():
            exclude |= validation.Split.load(art / "splits", s).holdout_keys
    pops = ltr.training_queries(cache, keys, config.find_data_dir() / "train.parquet", exclude,
                                coco_keys, args.n_env, args.n_np, args.seed, args.n_pub, pc_keys)
    for p, sp in pops.items():
        print(f"популяция {p}: {len(sp.answers)} молекул, {len(sp.queries)} спектров ({time.time() - t0:.0f}s)")
    df = ltr.build_training_features(cache, keys, pops, co, struct_meta, PARAMS, n_jobs=args.jobs,
                                     analog=analog if args.analogs else None, true_ik14=true_ik14)
    out = art / "ltr" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "train.parquet")
    print(f"train: {len(df)} строк, {df['_qid'].nunique()} запросов, {time.time() - t0:.0f}s")


def cmd_build_eval(args):
    art, cache, keys, co, struct_meta, analog, true_ik14, pc_keys = load_env()
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        for mode in EVAL_MODES:
            t0 = time.time()
            f = ltr.build_eval_features(cache, keys, sp, mode, co, struct_meta, PARAMS, n_jobs=args.jobs,
                                        analog=analog if args.analogs else None, true_ik14=true_ik14)
            (art / "ltr" / args.tag).mkdir(parents=True, exist_ok=True)
            f.to_parquet(art / "ltr" / args.tag / f"eval_{s}_{mode}.parquet")
            print(f"  eval {s}/{mode}: {f['molecule_id'].nunique()} молекул, {len(f)} строк ({time.time() - t0:.0f}s)")


def feature_list(df: pd.DataFrame, drop: list[str]) -> list[str]:
    return [f for f in features.feature_columns(df) if f not in set(drop)]


def cmd_train(args):
    art = config.artifacts_dir()
    df = pd.read_parquet(art / "ltr" / args.tag / "train.parquet")
    df = df[df["_pop"].isin(args.pops)]
    feats = feature_list(df, args.drop)
    t0 = time.time()
    model = ltr.train_ranker(df, feats)
    (art / "models").mkdir(exist_ok=True)
    model.save_model(str(art / "models" / f"{args.name}.txt"))
    (art / "models" / f"{args.name}.json").write_text(json.dumps(
        {"pops": args.pops, "features": feats, "tag": args.tag, "drop": args.drop}, indent=1))
    print(f"{args.name}: {len(feats)} признаков, {model.best_iteration} итераций, {time.time() - t0:.0f}s")


def load_model(art, name):
    model = lgb.Booster(model_file=str(art / "models" / f"{name}.txt"))
    meta = json.loads((art / "models" / f"{name}.json").read_text())
    return model, meta["features"], meta.get("tag", "base")


def cmd_evaluate(args):
    art = config.artifacts_dir()
    model, feats, tag = load_model(art, args.name)
    res = {"name": args.name, "method": "ltr", "tag": tag, "splits": {}}
    print("| сплит | n | (a) | (b) | (c) | (c0) |\n|---|---|---|---|---|---|")
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        res["splits"][s] = {}
        for mode in EVAL_MODES:
            f = pd.read_parquet(art / "ltr" / tag / f"eval_{s}_{mode}.parquet")
            score = model.predict(f[feats], num_iteration=model.best_iteration) if len(f) else np.zeros(0)
            rr = ltr.evaluate_scores(f, score, sp.answers)
            if mode == "c0" and metric.mean_rr(rr) > 0:
                raise AssertionError("УТЕЧКА в c0")
            vals = np.array(list(rr.values()))
            res["splits"][s][mode] = {"mrr": metric.mean_rr(rr), "top1": float((vals == 1).mean()),
                                      "in_top25": float((vals > 0).mean()), "n_mol": len(rr), "rr": rr}
        r = res["splits"][s]
        print(f"| {s} | {len(sp.answers)} | " + " | ".join(f"{r[m]['mrr']:.4f}" for m in EVAL_MODES) + " |")
    (art / "results" / f"{args.name}.json").write_text(json.dumps(res, indent=1))


def cmd_importance(args):
    art = config.artifacts_dir()
    model, feats, tag = load_model(art, args.name)
    gain = pd.Series(model.feature_importance("gain"), index=feats)
    table = pd.DataFrame({"gain_%": (100 * gain / gain.sum()).round(2)})
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        for mode in ("a", "c"):
            f = pd.read_parquet(art / "ltr" / tag / f"eval_{s}_{mode}.parquet")
            if not len(f) or not f["label"].any():
                continue
            contrib = model.predict(f[feats], num_iteration=model.best_iteration, pred_contrib=True)[:, :-1]
            table[f"shap_{s}_{mode}"] = np.abs(contrib).mean(0).round(4)
            table[f"mrr1_{s}_{mode}"] = ltr.single_feature_mrr(f, feats, sp.answers).reindex(feats).round(4)
    table = table.sort_values("gain_%", ascending=False)
    print(table.to_string())
    table.to_csv(art / "results" / f"{args.name}_importance.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-train")
    b.add_argument("--n-env", type=int, default=4000)
    b.add_argument("--n-np", type=int, default=4000)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--n-pub", type=int, default=0, help="популяция P (публичные вне COCONUT, в PubChem-lit)")
    b.add_argument("--jobs", type=int, default=10)
    b.add_argument("--analogs", action="store_true", help="признаки аналогов (группа B)")
    b.add_argument("--tag", default="base", help="набор признаков: artifacts/ltr/<tag>/")
    e = sub.add_parser("build-eval")
    e.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    e.add_argument("--jobs", type=int, default=10)
    e.add_argument("--analogs", action="store_true")
    e.add_argument("--tag", default="base")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--pops", nargs="+", default=["E", "N"])
    t.add_argument("--drop", nargs="*", default=[], help="исключить признаки (абляция)")
    t.add_argument("--tag", default="base")
    v = sub.add_parser("evaluate")
    v.add_argument("--name", required=True)
    v.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    i = sub.add_parser("importance")
    i.add_argument("--name", required=True)
    i.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    args = ap.parse_args()
    {"build-train": cmd_build_train, "build-eval": cmd_build_eval, "train": cmd_train,
     "evaluate": cmd_evaluate, "importance": cmd_importance}[args.cmd](args)


if __name__ == "__main__":
    main()
