"""Ранкер E1-lite (WP7): LightGBM lambdarank на 94 признаках Engine.run по строкам симуляции casmi.e1.sim.

Подкоманды (`python -m casmi.e1.rank …` или scripts/train_e1_ranker.py):
  train — части rows_s*_p*.parquet и groups_s*.parquet (выходы кернелов-шардов casmi-e1sim-s<k>) → CV по структурам
          (фолд blake2b("cv:" + ключ) % --folds; группы одной структуры — в одном фолде) → OOF MRR@25 и recall@60 по
          классам и режимам запроса так, как список BASE строит яч. 20 E006 (порядок по скору, дубли ключа схлопываются,
          первые 60 уникальных) + однопризнаковые ориентиры (fz, lib_max, ap) → финальная модель на всех группах с
          положительным, сиды --seeds × --rounds → pickle;
  check — pickle читается так, как в яч. 18 E006 (RK['features'], lgb.Booster(model_str=…), rank_score).
Pickle — формат ranker_v4b.pkl (casmi.e1.ranker.RankerBag.save): {features, params, rounds, boosters:
[model_to_string()]} + наши поля: kind='e1lite', lightgbm (версия, которой обучено — строки модели должна читать
LightGBM образа ноутбука; обучать в том же образе, кернел prepare_kaggle_e1sim.py --ranker), seeds, cv, data.
Параметры — DEFAULT_PARAMS RankerBag (lambdarank, lr 0.03, 63 листа, min_data_in_leaf 40, truncation 30), потоков —
по числу ядер. Группы без положительного (истинной нет среди кандидатов) в обучение не идут (градиента у них нет), в
оценке дают 0.

Ноутбук E006, путь E1-lite (минимальная правка; RK и rank_score яч. 18 не меняются — pickle того же формата):
  яч. 7  — код движка из нашего датасета (E1CODE = родитель папки casmi с e1/engine.py) вместо V4CODE, без проверки sha
           MANIFEST и без MAN (V3CODE/V3MOD — только если остаётся pc_runner);
  яч. 17 — sys.path.insert(0, E1CODE); from casmi.e1.build import build_spec_cache; без fe_v4 в sys.path;
  яч. 18 — from casmi.e1.speclib import Library; from casmi.e1.pool import Pool;
           from casmi.e1.engine import Engine, EngineCfg, FEATURES; from casmi.e1 import fpnet, chem;
           bank = fpnet.ModelBank([<ровно один **/S0/fpnet_S0.pt, assert>]);
           E = Engine(L, P, tfp, EngineCfg(generate=True), bank);
           без V1FE и self_test; RK = pickle.load(<ровно один **/ranker_e1lite.pkl>), assert RK['kind'] == 'e1lite';
  яч. 20 — C, X, info = E.run(spectra, target); score = rank_score(X, list(FEATURES));
  яч. 22 — del V, E, bank → del E, bank (иначе NameError внутри try ICE: молча теряется ICE и GLACIER);
  яч. 24 — run_manifest(families=[]) вместо MAN['families'].
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1.engine import COL, FEATURES

META = ["gid", "label", "pid", "ckey"]
BASELINES = ("fz", "lib_max", "ap")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cv_fold_of(keys, n: int) -> np.ndarray:
    """Фолд CV структуры: blake2b("cv:" + ключ) % n — независим от фолдов H (crc32(ключ) % 4) и шардов симуляции."""
    from casmi.e1.sim import stable_hash

    return np.array([stable_hash(f"cv:{k}") % n for k in keys], np.int64)


def expand(patterns) -> list[str]:
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        out += hits if hits else ([p] if os.path.exists(p) else [])
    return sorted(set(out))


def load(rows_paths, groups_paths):
    """→ (X float32 (n, 94), y int8, gid int64, ckey object, G — строка на группу, отсортировано по gid)."""
    assert rows_paths and groups_paths, "нет частей строк или групп"
    parts = [pd.read_parquet(p) for p in rows_paths]
    df = pd.concat(parts, ignore_index=True)
    del parts
    miss = [f for f in FEATURES if f not in df.columns]
    assert not miss, f"в строках нет признаков {miss}"
    o = np.argsort(df["gid"].to_numpy(), kind="stable")
    X = df[list(FEATURES)].to_numpy(np.float32)[o]
    y = df["label"].to_numpy(np.int8)[o]
    gid = df["gid"].to_numpy(np.int64)[o]
    ckey = df["ckey"].astype(str).to_numpy(object)[o]
    del df
    G = pd.concat([pd.read_parquet(p) for p in groups_paths], ignore_index=True)
    G = G[G["done"].astype(bool)].drop_duplicates("gid").sort_values("gid").reset_index(drop=True)
    have = np.unique(gid)
    assert set(have) <= set(G["gid"]), "строки без записи группы"
    G = G[G["gid"].isin(have)].reset_index(drop=True)
    return X, y, gid, ckey, G


def group_metrics(score, y, gid, ckey, k: int = 25, topn: int = 60) -> pd.DataFrame:
    """По группам: rr (MRR@k) и rec (истинная в первых topn) списка яч. 20 E006: порядок по скору (устойчивый),
    повтор ключа пропускается."""
    df = pd.DataFrame({"g": gid, "s": np.asarray(score, np.float64), "y": y, "k": ckey, "i": np.arange(len(gid))})
    df = df.sort_values(["g", "s", "i"], ascending=[True, False, True], kind="mergesort")
    df = df.drop_duplicates(["g", "k"], keep="first")
    df["r"] = df.groupby("g").cumcount() + 1
    first = df[df["y"] > 0].groupby("g")["r"].min()
    out = pd.DataFrame({"gid": np.unique(gid)}).set_index("gid")
    out["rank"] = first.reindex(out.index)
    out["rr"] = np.where(out["rank"] <= k, 1.0 / out["rank"], 0.0)
    out["rec"] = (out["rank"] <= topn).astype(float)
    return out.fillna({"rr": 0.0, "rec": 0.0})


def summarize(M: pd.DataFrame, G: pd.DataFrame) -> dict:
    m = G.set_index("gid")[["cls", "mode", "n_pos"]].join(M[["rr", "rec"]])
    out = {"all": dict(n=int(len(m)), mrr=float(m["rr"].mean()), rec60=float(m["rec"].mean()),
                       truth_in=float((m["n_pos"] > 0).mean()))}
    for col in ("cls", "mode"):
        for v, x in m.groupby(col):
            out[f"{col}={v}"] = dict(n=int(len(x)), mrr=float(x["rr"].mean()), rec60=float(x["rec"].mean()),
                                     truth_in=float((x["n_pos"] > 0).mean()))
    return out


def row_weights(G: pd.DataFrame, gid: np.ndarray, spec: str | None):
    if not spec:
        return None
    w = {int(a): float(b) for a, b in (x.split(":") for x in spec.split(","))}
    gw = G.set_index("gid")["cls"].map(lambda c: w.get(int(c), 1.0))
    return gw.reindex(gid).to_numpy(np.float64)


def params_for(args) -> dict:
    from casmi.e1.ranker import DEFAULT_PARAMS

    p = dict(DEFAULT_PARAMS)
    p["num_threads"] = args.threads or (os.cpu_count() or 1)
    if args.params:
        p.update(json.loads(args.params))
    return p


def train(args) -> dict:
    import lightgbm as lgb

    from casmi.e1.ranker import RankerBag

    T0 = time.time()
    X, y, gid, ckey, G = load(expand(args.rows), expand(args.groups))
    pos = pd.Series(y).groupby(gid).sum()
    has_pos = pos.reindex(gid).to_numpy() > 0
    log(f"строк {len(y):,}, групп {len(G):,} (с истинной {int((pos > 0).sum()):,}), классы "
        f"{G['cls'].value_counts().to_dict()}, режимы {G['mode'].value_counts().to_dict()}")
    params = params_for(args)
    w = row_weights(G, gid, args.cls_weight)
    report = dict(n_rows=int(len(y)), n_groups=int(len(G)), n_groups_pos=int((pos > 0).sum()), params=params,
                  rounds=args.rounds, seeds=list(args.seeds), cv_seeds=list(args.cv_seeds), folds=args.folds,
                  cls_weight=args.cls_weight, lightgbm=lgb.__version__)
    report["baselines"] = {b: summarize(group_metrics(X[:, COL[b]], y, gid, ckey), G) for b in BASELINES}
    if args.folds > 1:
        gfold = pd.Series(cv_fold_of(G["key"].astype(str), args.folds), index=G["gid"].to_numpy())
        rfold = gfold.reindex(gid).to_numpy()
        oof = np.zeros(len(y))
        for f in range(args.folds):
            tr = (rfold != f) & has_pos
            te = rfold == f
            rb = RankerBag(FEATURES, params, args.cv_rounds or args.rounds)
            rb.fit(X[tr], y[tr], gid[tr], None if w is None else w[tr], seeds=tuple(args.cv_seeds))
            oof[te] = rb.predict(X[te])
            log(f"CV фолд {f}: обучение {int(tr.sum()):,} строк, оценка {int(te.sum()):,}")
        M = group_metrics(oof, y, gid, ckey)
        report["cv"] = summarize(M, G)
        if args.oof:
            pd.DataFrame({"gid": gid, "ckey": ckey, "label": y, "oof": oof}).to_parquet(args.oof, index=False)
        log("CV:", json.dumps(report["cv"]["all"]), "| fz:", json.dumps(report["baselines"]["fz"]["all"]))
    rb = RankerBag(FEATURES, params, args.rounds)
    rb.fit(X[has_pos], y[has_pos], gid[has_pos], None if w is None else w[has_pos], seeds=tuple(args.seeds))
    imp = np.mean([b.feature_importance("gain") for b in rb.boosters], 0)
    report["gain_top"] = {FEATURES[i]: float(imp[i]) for i in np.argsort(-imp)[:25]}
    report["seconds"] = round(time.time() - T0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = dict(features=list(FEATURES), params=params, rounds=args.rounds,
             boosters=[b.model_to_string() for b in rb.boosters], kind="e1lite", lightgbm=lgb.__version__,
             seeds=list(args.seeds), cv=report.get("cv"),
             data=dict(n_rows=report["n_rows"], n_groups=report["n_groups"], rows=expand(args.rows)[:3],
                       n_parts=len(expand(args.rows))))
    with open(out, "wb") as f:
        pickle.dump(d, f, protocol=4)
    Path(str(out) + ".json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    log(f"ранкер: {out} ({len(rb.boosters)} бустеров × {args.rounds} раундов), {report['seconds']} с")
    return report


def notebook_rank_score(RK: dict, X: np.ndarray, names) -> np.ndarray:
    """Как rank_score яч. 18 E006: столбцы по именам признаков ранкера, среднее предсказаний бустеров."""
    import lightgbm as lgb

    feats = list(RK["features"])
    boosters = [lgb.Booster(model_str=s) for s in RK["boosters"]]
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in feats if f not in pos]
    assert not miss, f"ranker features not produced (would be zero-filled): {miss}"
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in feats]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in boosters], axis=0)


def check(args) -> dict:
    with open(args.ranker, "rb") as f:
        RK = pickle.load(f)
    assert list(RK["features"]) == list(FEATURES), "признаки ранкера ≠ engine.FEATURES"
    s = notebook_rank_score(RK, np.zeros((3, len(FEATURES)), np.float32), list(FEATURES))
    assert s.shape == (3,) and np.isfinite(s).all()
    info = dict(n_boosters=len(RK["boosters"]), rounds=RK.get("rounds"), lightgbm=RK.get("lightgbm"), kind=RK.get("kind"))
    log("check:", json.dumps(info))
    return info


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--rows", nargs="+", required=True, help="части rows_s*_p*.parquet (glob, ** допустим)")
    t.add_argument("--groups", nargs="+", required=True, help="groups_s*.parquet (glob)")
    t.add_argument("--out", required=True, help="pickle ранкера (рядом <out>.json — отчёт)")
    t.add_argument("--rounds", type=int, default=500)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    t.add_argument("--folds", type=int, default=4, help="CV по структурам (1 — без CV)")
    t.add_argument("--cv-seeds", type=int, nargs="+", default=[0])
    t.add_argument("--cv-rounds", type=int, default=0, help="раундов в CV (0 — как --rounds)")
    t.add_argument("--cls-weight", default=None, help="веса строк по классу, напр. 1:1,2:1,3:1.5")
    t.add_argument("--params", default=None, help="JSON поверх DEFAULT_PARAMS")
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--oof", default=None, help="parquet OOF-скоров CV")
    c = sub.add_parser("check")
    c.add_argument("ranker")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "train":
        train(args)
    else:
        check(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
