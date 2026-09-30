"""Генерация кандидатов (casmi.generate): библиотека групп, продукты для обучающих запросов и сплитов (режим g —
ответа нет нигде), ранкер продуктов, ранкер слияния «пул A4P + генерация», честная оценка на сплитах.

  python scripts/gen.py lib                         # библиотека групп из COCONUT (без структур сплитов)
  python scripts/gen.py pool-tables                 # топ-25 пула A4P (train — OOF, сплиты) → artifacts/gen/pool_*
  python scripts/gen.py products --set train        # продукты обучающих запросов (OOF-логиты FPNet)
  python scripts/gen.py products --set eval         # продукты NP-сплитов
  python scripts/gen.py train                       # ранкер продуктов + ранкер слияния → artifacts/models/gen_*
  python scripts/gen.py evaluate                    # сплиты: пул A4P против пула + генерации по сценариям a/c/g
Тяжёлые шаги (products, train, evaluate) идут на Kaggle (scripts/prepare_kaggle_gen.py, `python -m casmi.gen_cli`):
им нужны только компактные таблицы пула, запросы, логиты FPNet, сплиты и casmi-static.
Сценарии: a — известные (ответ в пуле со спектрами), c — новые из COCONUT (ответ в пуле), g — ответа нет нигде
(пул без ответа, ответ только среди сгенерированных). Веса — калибровка по LB (~13% / 24% / 60%).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import config, features, fragments, generate, io, ltr, validation
from casmi.fpnet_predict import load_logits

PARAMS = config.BaselineParams(adducts="parsed", pool_key="metric_key", pool_mass="formula", tie_order="hash")
SCEN_W = {"a": 0.13, "c": 0.24, "g": 0.60}
NP_SPLITS = ["npo", "nph", "npx", "pcl"]
POOL_BASE, POOL_TAG = "A4P", "rec2fpFP"
LGB_GEN = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50, "verbose": -1,
           "num_threads": 10}
MERGE_FEATURES = ["is_gen", "pscore", "gscore", "cos_max", "fp_cos", "g_cos", "q_ptop", "q_gtop", "q_libmax",
                  "q_fptop", "q_gcos_top", "p_gap", "g_gap", "p_rank", "g_rank"]
_G: dict = {}


def art():
    return config.artifacts_dir()


def seed_pool() -> generate.SeedPool:
    a = art()
    keys = pd.read_parquet(a / "fp" / "keys.parquet")
    fps = np.load(a / "fp" / "morgan2048_taut.npy", mmap_mode="r")
    st = pd.read_parquet(a / "structures.parquet", columns=["metric_key", "normalized_smiles", "inchikey14"])
    co = pd.read_parquet(a / "external" / "coconut.parquet", columns=["metric_key", "smiles", "inchikey14"])
    lit = pd.read_parquet(a / "pubchem" / "lit.parquet", columns=["metric_key", "smiles", "inchikey14"])
    smiles = pd.concat([co.set_index("metric_key").smiles, st.drop_duplicates("metric_key")
                        .set_index("metric_key").normalized_smiles, lit.set_index("metric_key").smiles])
    ik = pd.concat([co.set_index("metric_key").inchikey14, st.drop_duplicates("metric_key")
                    .set_index("metric_key").inchikey14, lit.set_index("metric_key").inchikey14])
    return generate.SeedPool.build(keys, fps, smiles, ik)


def _init(n_pieces: int, n_seeds: int):
    """Инициализация процесса (spawn): пул затравок и библиотека групп грузятся один раз на процесс
    (fork после pyarrow/OpenMP-потоков родителя зависает)."""
    lib = generate.load_library(art() / "gen" / "piece_lib.parquet", n_pieces)
    _G.update(pool=seed_pool(), lib=lib, logf=dict(zip(zip(lib.piece, lib.site), lib.logf)), n_seeds=n_seeds)


def _work(item):
    mol, target, logits, ex_keys, ex_ik, true_ik, peaks = item
    g = _G
    seeds = g["pool"].select(target, g["lib"], logits, g["n_seeds"], ex_keys, ex_ik)
    d = generate.products(mol, seeds, logits, g["logf"])
    if len(d):
        d["label"] = d.ik14.isin(true_ik).astype(np.int8)
        fr = fragments.frag_features(d, {mol: peaks}, np.ones(len(d), bool), "molecule_id")
        d = pd.concat([d, fr[fragments.FRAG_FEATURES + ["frag_w_z", "frag_w_gap"]]], axis=1)
    return d


def cmd_lib(args):
    a = art()
    co = pd.read_parquet(a / "external" / "coconut.parquet", columns=["metric_key", "smiles"])
    hold = set()
    for p in (a / "splits").glob("*.answers.json"):
        hold |= validation.Split.load(a / "splits", p.name.removesuffix(".answers.json")).holdout_keys
    co = co[~co.metric_key.isin(hold)].sample(args.n, random_state=0)
    parts = np.array_split(co.smiles.to_numpy(), 40)
    with mp.get_context("spawn").Pool(args.jobs) as p:
        libs = p.map(generate.library_from_smiles, [list(x) for x in parts])
    lib = pd.concat(libs).groupby(["piece", "site"], as_index=False)["n"].sum().sort_values("n", ascending=False)
    (a / "gen").mkdir(exist_ok=True)
    lib.to_parquet(a / "gen" / "piece_lib.parquet")
    print(lib.head(25).to_string(index=False))


def cmd_products(args):
    a, t0 = art(), time.time()
    st = pd.read_parquet(a / "structures.parquet", columns=["metric_key", "inchikey14"])
    iks = st.groupby("metric_key").inchikey14.agg(set)
    if args.set == "train":
        q = pd.read_parquet(a / "ltr" / "rec2fp" / "train_queries.parquet")
        q = q[q[io.C_MOL].str[2].isin(args.pops)]          # trE_/trN_/trP_/trO_
        logits = load_logits(a / "ltr" / "rec2fp" / "fp_logits_train.npz")
        groups = [("train", q)]
    else:
        groups = [(s, validation.Split.load(a / "splits", s).queries) for s in NP_SPLITS]
    items, split_of = [], {}
    for name, q in groups:
        lgs = logits if args.set == "train" else load_logits(a / "ltr" / "rec2fp" / f"fp_logits_eval_{name}.npz")
        for mol, g in q.groupby(io.C_MOL):
            if mol not in lgs:
                continue
            nm = features.query_neutral_masses(g)
            if not nm:
                continue
            k = g["metric_key"].iloc[0]
            items.append((mol, float(np.median(nm)), lgs[mol], {k}, iks.get(k, set()), iks.get(k, set()),
                          features.query_raw_peaks(g, PARAMS)))
            split_of[mol] = name
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} запросов ({time.time() - t0:.0f}s)", flush=True)
    with mp.get_context("spawn").Pool(args.jobs, initializer=_init, initargs=(args.n_pieces, args.n_seeds)) as p:
        parts = p.map(_work, items, chunksize=4)
    d = pd.concat([x for x in parts if len(x)], ignore_index=True)
    d["split"] = d.molecule_id.map(split_of)
    d = generate.relative_features(d)
    d.to_parquet(a / "gen" / f"products_{args.set}.parquet")
    found = d.groupby("molecule_id").label.max().reindex([i[0] for i in items]).fillna(0)
    print(f"{args.set}: {len(d)} продуктов, ответ сгенерирован у {found.mean():.3f} запросов ({time.time() - t0:.0f}s)")


def _fold(ids) -> np.ndarray:
    return np.array([zlib.crc32(str(x).encode()) % 4 for x in ids])


def _train_lgb(d, feats, qcol, weight=None, rounds=300):
    d = d.sort_values(qcol, kind="stable")
    ds = lgb.Dataset(d[feats], d.label, group=d.groupby(qcol, sort=False).size().to_numpy(),
                     weight=None if weight is None else d[weight].to_numpy())
    return lgb.train(LGB_GEN, ds, rounds)


def _top(d, col, k=25):
    return d.sort_values(["molecule_id", col], ascending=[True, False]).groupby("molecule_id").head(k)


def merge_frame(pool_top: pd.DataFrame, gen_top: pd.DataFrame, scen: str) -> pd.DataFrame:
    """Строки: топ-25 пула (pscore) + топ-25 генерации (gscore) одного сценария; признаки уверенности списков."""
    pt = pool_top[["molecule_id", "cand_key", "cand_smiles", "pscore", "cos_max", "fp_cos", "label"]].assign(is_gen=0)
    gt = gen_top[["molecule_id", "cand_smiles", "ik14", "gscore", "g_cos", "label"]].assign(is_gen=1)
    if scen != "g":
        gt = gt.assign(label=0)          # ответ в пуле: его сгенерированная копия снимается дедупом
    d = pd.concat([pt, gt], ignore_index=True)
    g = d.groupby("molecule_id")
    d["q_ptop"], d["q_gtop"] = g.pscore.transform("max"), g.gscore.transform("max")
    d["q_libmax"], d["q_fptop"] = g.cos_max.transform("max"), g.fp_cos.transform("max")
    d["q_gcos_top"] = g.g_cos.transform("max")
    d["p_gap"], d["g_gap"] = d.pscore - d.q_ptop, d.gscore - d.q_gtop
    d["p_rank"], d["g_rank"] = g.pscore.rank(ascending=False), g.gscore.rank(ascending=False)
    d["scen"] = scen
    d["qid"] = d.molecule_id + "|" + scen
    return d


def pool_scores(f: pd.DataFrame, models, feats, oof: bool) -> np.ndarray:
    if not oof:
        return ltr.predict_ensemble(models, f, feats)
    sc = np.zeros(len(f))
    for k in range(ltr.N_FOLDS):
        rows = (f["_fold"] == k).to_numpy()
        sc[rows] = ltr.predict_ensemble([m for i, m in enumerate(models) if i % ltr.N_FOLDS == k], f[rows], feats)
    return sc


POOL_COLS = ["molecule_id", "cand_key", "cand_smiles", "pscore", "cos_max", "fp_cos", "label"]


def cmd_pool_tables(args):
    """Топ-25 пула по скору A4P: обучающие запросы — OOF по фолдам, сплиты — ансамбль (компактно для Kaggle)."""
    a, t0 = art(), time.time()
    meta = json.loads((a / "models" / f"{POOL_BASE}.json").read_text())
    models = [lgb.Booster(model_file=str(a / "models" / fn)) for fn in meta["files"]]
    df = pd.read_parquet(a / "ltr" / POOL_TAG / "train.parquet")
    df = df[df["_pop"].isin(args.pops)].reset_index(drop=True)
    df["pscore"] = pool_scores(df, models, meta["features"], oof=True)
    df["molecule_id"] = df["_qid"].str.split("|").str[0]
    df = df.sort_values(["_qid", "pscore"], ascending=[True, False]).groupby("_qid").head(26)
    df[POOL_COLS + ["_qid", "_mode", "_pop", "_fold"]].to_parquet(a / "gen" / "pool_train.parquet")
    for s in NP_SPLITS:
        for mode in ("a", "c", "c0"):
            f = pd.read_parquet(a / "ltr" / POOL_TAG / f"eval_{s}_{mode}.parquet")
            f["pscore"] = pool_scores(f, models, meta["features"], oof=False)
            f = f.sort_values(["molecule_id", "pscore"], ascending=[True, False]).groupby("molecule_id").head(25)
            f[POOL_COLS].to_parquet(a / "gen" / f"pool_eval_{s}_{mode}.parquet")
    print(f"таблицы пула: train {df['_qid'].nunique()} запросов ({time.time() - t0:.0f}s)")


def cmd_train(args):
    a, t0 = art(), time.time()
    gp = pd.read_parquet(a / "gen" / "products_train.parquet")
    # ранкер продуктов: финальный + OOF-скор (4 фолда по молекулам) для обучения слияния
    fold = _fold(gp.molecule_id)
    gp["gscore"] = 0.0
    for k in range(4):
        m = _train_lgb(gp[fold != k], generate.GEN_FEATURES, "molecule_id")
        gp.loc[fold == k, "gscore"] = m.predict(gp.loc[fold == k, generate.GEN_FEATURES])
    gen_model = _train_lgb(gp, generate.GEN_FEATURES, "molecule_id")
    gen_model.save_model(str(a / "models" / "gen_rank.txt"))
    # слияние: пул — топ-25 по OOF-скору A4P (pool-tables); сценарии a, c и g (c без строк ответа)
    df = pd.read_parquet(a / "gen" / "pool_train.parquet")
    df = df[df["_pop"].isin(args.pops)]
    gen_top = _top(gp, "gscore")
    parts = []
    for scen, mode in (("a", "a"), ("c", "c"), ("g", "c")):
        f = df[df["_mode"] == mode]
        if scen == "g":
            f = f[f.label == 0]
        mols = set(f.molecule_id)
        parts.append(merge_frame(_top(f, "pscore"), gen_top[gen_top.molecule_id.isin(mols)], scen))
    D = pd.concat(parts, ignore_index=True)
    nq = D.groupby("scen").qid.nunique()
    D["w"] = D.scen.map(lambda s: SCEN_W[s] / nq[s] * nq.sum() / len(nq))
    merge_model = _train_lgb(D, MERGE_FEATURES, "qid", weight="w")
    merge_model.save_model(str(a / "models" / "gen_merge.txt"))
    (a / "models" / "gen_merge.json").write_text(json.dumps({
        "gen_version": generate.GEN_VERSION, "pool_base": POOL_BASE, "n_pieces": args.n_pieces,
        "n_seeds": args.n_seeds, "gen_features": generate.GEN_FEATURES, "merge_features": MERGE_FEATURES,
        "scen_w": SCEN_W, "pops": args.pops}, indent=1))
    print(f"ранкер продуктов и слияния обучены: {len(gp)} продуктов, {D.qid.nunique()} запросов слияния "
          f"({time.time() - t0:.0f}s)")


def cmd_evaluate(args):
    a = art()
    gp = pd.read_parquet(a / "gen" / "products_eval.parquet")
    gen_model = lgb.Booster(model_file=str(a / "models" / "gen_rank.txt"))
    merge_model = lgb.Booster(model_file=str(a / "models" / "gen_merge.txt"))
    gp["gscore"] = gen_model.predict(gp[generate.GEN_FEATURES])
    res = {}
    for s in NP_SPLITS:
        n_mol = len(validation.Split.load(a / "splits", s).answers)
        gt = _top(gp[gp.split == s], "gscore")
        for scen, mode in (("a", "a"), ("c", "c"), ("g", "c0")):
            f = pd.read_parquet(a / "gen" / f"pool_eval_{s}_{mode}.parquet")
            D = merge_frame(f, gt, scen)
            D["score"] = merge_model.predict(D[MERGE_FEATURES])
            for name, col, rows in (("пул", "pscore", D.is_gen == 0), ("пул+ген", "score", D.index == D.index)):
                d = D[rows].sort_values(["qid", col], ascending=[True, False])
                d["_r"] = d.groupby("qid").cumcount() + 1
                hit = d[(d.label == 1) & (d._r <= 25)].groupby("qid")._r.min()
                res[(s, scen, name)] = float((1 / hit).sum() / n_mol)
    t = pd.Series(res).unstack()
    print(t.round(4).to_string())
    avg = t.groupby(level=1).mean()
    print("\nсреднее по сплитам:\n", avg.round(4).to_string())
    for name in avg.columns:
        print(f"{name}: взвешенно {sum(SCEN_W[s] * avg.loc[s, name] for s in SCEN_W):.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("lib")
    lb.add_argument("--n", type=int, default=80000)
    lb.add_argument("--jobs", type=int, default=10)
    pr = sub.add_parser("products")
    pr.add_argument("--set", choices=["train", "eval"], required=True)
    pr.add_argument("--pops", nargs="+", default=["N", "O", "P"])
    pr.add_argument("--n-pieces", type=int, default=60)
    pr.add_argument("--n-seeds", type=int, default=50)
    pr.add_argument("--jobs", type=int, default=10)
    pr.add_argument("--limit", type=int, default=None)
    tr = sub.add_parser("train")
    tr.add_argument("--pops", nargs="+", default=["N", "O", "P"])
    tr.add_argument("--n-pieces", type=int, default=60)
    tr.add_argument("--n-seeds", type=int, default=50)
    sub.add_parser("evaluate")
    pt = sub.add_parser("pool-tables")
    pt.add_argument("--pops", nargs="+", default=["N", "O", "P"])
    args = ap.parse_args()
    {"lib": cmd_lib, "pool-tables": cmd_pool_tables, "products": cmd_products, "train": cmd_train, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
