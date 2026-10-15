"""LTR-пайплайн: признаки для обучения/оценки, обучение LightGBM, оценка по режимам, важности.

  python scripts/ltr.py build-train --n-env 4000 --n-np 4000 --n-pub 2000 --n-obs 3000 --analogs --tag rec
  python scripts/ltr.py build-eval --splits enveda npx nph pcl npo --analogs --tag rec
  python scripts/ltr.py train --name rec_A --tag rec --pops E N P O --rec --seeds 0 1 2
  python scripts/ltr.py evaluate --name rec_A --splits enveda npx nph pcl npo --base ltr4_ENP
  python scripts/ltr.py importance --name rec_A --splits npx nph
  python scripts/ltr.py add-fp --tag rec2 --out-tag rec2fp --fpnet artifacts/fpnet/models   # признаки FPNet
Пул: train ∪ COCONUT ∪ литературный слой PubChem. Модель — ансамбль бустеров (фолды × seeds), скор — среднее.
Оценка: MRR по сплитам/режимам + калиброванная цель CALIB (casmi.calib) с парным бутстрепом против --base.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import analogs, calib, config, features, io, library, ltr, metric, validation

PARAMS = config.BaselineParams(adducts="parsed", pool_key="metric_key", pool_mass="formula", tie_order="hash")
EVAL_MODES = ("a", "b", "c", "c0")
CALIB_MODES = ("a", "c")


def load_env(pubchem: bool = True):
    art = config.artifacts_dir()
    cache = library.RowCache.load(art / "baseline_cache")
    st = pd.read_parquet(art / "structures.parquet")
    keys = library.row_metric_keys(cache.rows, st)
    cache.rows["metric_key"] = keys
    co = pd.read_parquet(art / "external" / "coconut.parquet")
    lit = pd.read_parquet(art / "pubchem" / "lit.parquet")
    pm_ik = pd.read_parquet(art / "pubchem" / "pmid_by_ik14.parquet")["pubchem_pmid"]
    struct_meta, ext, true_ik14 = features.structure_meta(st, co, lit if pubchem else None, pm_ik)
    idx_dir = art / "analog_index"
    if not (idx_dir / "n_rows.txt").exists():
        analogs.SpectralIndex.build(cache.store).save(idx_dir)
    analog = (analogs.AnalogContext.load(art, keys, analogs.SpectralIndex.load(idx_dir))
              .with_polarity(~cache.rows[io.C_ADDUCT].astype(str).str.strip().str.endswith("-").to_numpy()))
    pc_keys = set(lit["metric_key"]) | set(
        st.loc[st["inchikey14"].isin(set(lit.loc[lit["in_train"] == 1, "inchikey14"])), "metric_key"])
    # «незнаменитые»: структуры train без публикаций (PMID = 0 или нет в PubChem)
    pmid_by_key = st.assign(p=st["inchikey14"].map(pm_ik).fillna(0)).groupby("metric_key")["p"].max()
    obscure_keys = set(pmid_by_key.index[pmid_by_key.to_numpy() == 0])
    return art, cache, keys, ext, struct_meta, analog, true_ik14, pc_keys, obscure_keys


def split_names(art) -> list[str]:
    return sorted(f.name.removesuffix(".answers.json") for f in (art / "splits").glob("*.answers.json"))


def cmd_build_train(args):
    art, cache, keys, ext, struct_meta, analog, true_ik14, pc_keys, obscure_keys = load_env()
    exclude = set()
    for s in split_names(art):  # все сплиты (enveda, npx, nph, pcl, npo, …)
        exclude |= validation.Split.load(art / "splits", s).holdout_keys
    t0 = time.time()
    coco_keys = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key"])["metric_key"])
    pops = ltr.training_queries(cache, keys, config.find_data_dir() / "train.parquet", exclude, coco_keys,
                                args.n_env, args.n_np, args.seed, args.n_pub, pc_keys, args.n_obs, obscure_keys)
    for p, sp in pops.items():
        leak = sp.holdout_keys & exclude
        assert not leak, f"УТЕЧКА: популяция {p} содержит {len(leak)} структур валидационных сплитов"
        print(f"популяция {p}: {len(sp.answers)} молекул, {len(sp.queries)} спектров ({time.time() - t0:.0f}s)")
    df = ltr.build_training_features(cache, keys, pops, ext, struct_meta, PARAMS, n_jobs=args.jobs,
                                     analog=analog if args.analogs else None, true_ik14=true_ik14)
    out = art / "ltr" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "train.parquet")
    (out / "meta.json").write_text(json.dumps({"feature_version": features.FEATURE_VERSION}))
    print(f"train: {len(df)} строк, {df['_qid'].nunique()} запросов, {time.time() - t0:.0f}s")


def cmd_build_eval(args):
    art, cache, keys, ext, struct_meta, analog, true_ik14, _, _ = load_env(not args.no_pubchem)
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        for mode in EVAL_MODES:
            t0 = time.time()
            f = ltr.build_eval_features(cache, keys, sp, mode, ext, struct_meta, PARAMS, n_jobs=args.jobs,
                                        analog=analog if args.analogs else None, true_ik14=true_ik14)
            (art / "ltr" / args.tag).mkdir(parents=True, exist_ok=True)
            f.to_parquet(art / "ltr" / args.tag / f"eval_{s}_{mode}.parquet")
            (art / "ltr" / args.tag / "meta.json").write_text(json.dumps({"feature_version": features.FEATURE_VERSION}))
            print(f"  eval {s}/{mode}: {f['molecule_id'].nunique()} молекул, {len(f)} строк ({time.time() - t0:.0f}s)")


def cmd_add_fp(args):
    """Признаки FPNet (casmi.fpnet) к готовому набору: eval — среднее всех моделей фолдов (структуры сплитов
    исключены из обучения всех), train — модель фолда запроса (OOF). Популяции train воспроизводятся тем же
    вызовом training_queries и сверяются с кадром по меткам. Логиты сохраняются в fp_logits_*.npz набора."""
    from casmi import fpnet
    from casmi.fpnet_predict import load_logits, predict_molecules
    art = config.artifacts_dir()
    src, dst = art / "ltr" / args.tag, art / "ltr" / args.out_tag
    dst.mkdir(parents=True, exist_ok=True)
    fk = pd.read_parquet(art / "fp" / "keys.parquet", columns=["metric_key"])["metric_key"]
    fp_keys = pd.Series(np.arange(len(fk)), index=fk.to_numpy())
    fps = np.load(art / "fp" / args.fp_file)

    def add(f: pd.DataFrame, logits: dict, qcol: str) -> pd.DataFrame:
        extra = fpnet.candidate_features(f, logits, fpnet.fp_rows(f["cand_key"], fp_keys), fps, qcol, args.prefix)
        return pd.concat([f.drop(columns=[c for c in extra.columns if c in f.columns]), extra], axis=1)

    for s in args.splits:
        t0 = time.time()
        sp = validation.Split.load(art / "splits", s)
        lp = dst / f"{args.prefix}_logits_eval_{s}.npz"
        logits = (load_logits(lp) if args.reuse_logits and lp.exists()
                  else predict_molecules(sp.queries, args.fpnet, False, args.device, lp))
        for mode in EVAL_MODES:
            f = pd.read_parquet(src / f"eval_{s}_{mode}.parquet")
            add(f, logits, "molecule_id").to_parquet(dst / f"eval_{s}_{mode}.parquet")
        print(f"  eval {s}: {len(logits)} молекул ({time.time() - t0:.0f}s)", flush=True)
    if not args.skip_train:
        t0 = time.time()
        qpath = dst / "train_queries.parquet"   # воспроизведённые популяции (дорого: ~10 мин)
        if qpath.exists():
            q = pd.read_parquet(qpath)
        else:
            _, cache, keys, _, _, _, _, pc_keys, obscure_keys = load_env()
            exclude = set()
            for s in split_names(art):
                exclude |= validation.Split.load(art / "splits", s).holdout_keys
            coco_keys = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key"])["metric_key"])
            pops = ltr.training_queries(cache, keys, config.find_data_dir() / "train.parquet", exclude, coco_keys,
                                        args.n_env, args.n_np, args.seed, args.n_pub, pc_keys, args.n_obs, obscure_keys)
            del cache
            q = pd.concat([sp.queries for sp in pops.values()], ignore_index=True)
            q.to_parquet(qpath)
        df = pd.read_parquet(src / "train.parquet")
        # сверка: позитив запроса — ключ метрики истинной структуры или кандидат с тем же InChIKey14
        st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"])
        true_ik = st.groupby("metric_key")["inchikey14"].agg(set)
        ik_of = pd.concat([st.set_index("metric_key")["inchikey14"],
                           pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key", "inchikey14"])
                           .set_index("metric_key")["inchikey14"],
                           pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["metric_key", "inchikey14"])
                           .set_index("metric_key")["inchikey14"]])
        ik_of = ik_of[~ik_of.index.duplicated()]
        truth = q.drop_duplicates("molecule_id").set_index("molecule_id")["metric_key"]
        pos = df.loc[df["label"] == 1, ["molecule_id", "cand_key"]]
        tk = truth.reindex(pos["molecule_id"]).to_numpy()
        ok = pd.Series([c == t or ik_of.get(c) in true_ik.get(t, ()) for c, t in zip(pos["cand_key"], tk)])
        bad = int((~ok.groupby(pos["molecule_id"].to_numpy()).any()).sum())
        missing = set(df["molecule_id"].unique()) - set(truth.index)
        assert not missing and bad == 0, f"популяции не воспроизведены: нет {len(missing)}, несовпадений {bad}"
        assert np.array_equal(ltr._fold(q["metric_key"]), fpnet.fold_of(q["metric_key"]))
        lp = dst / f"{args.prefix}_logits_train.npz"
        logits = (load_logits(lp) if args.reuse_logits and lp.exists()
                  else predict_molecules(q, args.fpnet, True, args.device, lp, args.partial))
        add(df, logits, "_qid").to_parquet(dst / "train.parquet")
        print(f"  train: {df['_qid'].nunique()} запросов, {len(logits)} молекул ({time.time() - t0:.0f}s)")
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    if args.prefix == "fp":
        meta.update(fp_version=fpnet.FP_VERSION, fpnet=str(args.fpnet), base_tag=args.tag)
    else:   # второй набор моделей FPNet: признаки <prefix>_*, модели — в meta["fpnet_extra"]
        meta.setdefault("fpnet_extra", {})[args.prefix] = str(args.fpnet)
    (dst / "meta.json").write_text(json.dumps(meta))


def cmd_add_prior(args):
    """NP-приоры COCONUT (casmi.priors) к готовому набору: train и все eval_* сплитов, join по cand_key."""
    from casmi import priors
    art = config.artifacts_dir()
    src, dst = art / "ltr" / args.tag, art / "ltr" / args.out_tag
    dst.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(art / "external" / "coconut_priors.parquet")
    for p in sorted(src.glob("*.parquet")):
        if p.name.startswith("fp_logits") or p.name.endswith("queries.parquet"):
            continue
        f = pd.read_parquet(p)
        extra = priors.prior_features(f, table, "_qid" if p.name == "train.parquet" else "molecule_id")
        pd.concat([f.drop(columns=[c for c in extra.columns if c in f.columns]), extra], axis=1).to_parquet(dst / p.name)
        print(f"  {p.name}: {len(f)} строк, у позитивов в COCONUT {extra.loc[f['label'] == 1, 'co_annot'].notna().mean():.2f}",
              flush=True)
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta.update(prior_version=priors.PRIOR_VERSION, prior_base_tag=args.tag)
    (dst / "meta.json").write_text(json.dumps(meta))


def cmd_add_pop(args):
    """PubChem-популярность, патенты и NP-флаги LOTUS/NPAtlas (casmi.popprior) к готовому набору: train и все eval_*."""
    from casmi import popprior
    art = config.artifacts_dir()
    src, dst = art / "ltr" / args.tag, art / "ltr" / args.out_tag
    dst.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(art / "external" / "popprior.parquet")
    for p in sorted(src.glob("*.parquet")):
        if p.name.endswith("queries.parquet"):
            continue
        f = pd.read_parquet(p)
        extra = popprior.pop_features(f, table, "_qid" if p.name == "train.parquet" else "molecule_id")
        pd.concat([f.drop(columns=[c for c in extra.columns if c in f.columns]), extra], axis=1).to_parquet(dst / p.name)
        pos = f["label"] == 1
        print(f"  {p.name}: {len(f)} строк; у позитивов найдено в PubChem {extra.loc[pos, 'pp_found'].mean():.2f}, "
              f"LOTUS {extra.loc[pos, 'pp_lotus'].mean():.2f}, у всех LOTUS {extra['pp_lotus'].mean():.3f}", flush=True)
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta.update(popprior_version=popprior.POPPRIOR_VERSION, popprior_base_tag=args.tag)
    (dst / "meta.json").write_text(json.dumps(meta))


def cmd_add_frag(args):
    """Фрагментация in silico (casmi.fragments) для топ-K кандидатов каждого запроса по скору базовой модели:
    обучающие запросы — OOF (модель A3 с valid_fold = k не обучалась на фолде k), сплиты — весь ансамбль."""
    from casmi import fragments
    art = config.artifacts_dir()
    src, dst = art / "ltr" / args.tag, art / "ltr" / args.out_tag
    dst.mkdir(parents=True, exist_ok=True)
    models, feats, _ = load_model(art, args.base)
    fold_of_model = [i % ltr.N_FOLDS for i in range(len(models))]   # train_ensemble: seed снаружи, фолд внутри

    def topk(f: pd.DataFrame, score: np.ndarray, qcol: str) -> np.ndarray:
        r = pd.Series(score, index=f.index).groupby(f[qcol].to_numpy()).rank(ascending=False, method="first")
        return (r <= args.topk).to_numpy()

    def peaks_of(q: pd.DataFrame) -> dict:
        return {m: features.query_raw_peaks(g, PARAMS) for m, g in q.groupby(io.C_MOL)}

    def add(f, peaks, sel, qcol):
        extra = fragments.frag_features(f, peaks, sel, qcol, n_jobs=args.jobs)
        return pd.concat([f.drop(columns=[c for c in extra.columns if c in f.columns]), extra], axis=1)

    for s in args.splits:
        t0 = time.time()
        sp = validation.Split.load(art / "splits", s)
        peaks = peaks_of(sp.queries)
        for mode in EVAL_MODES:
            f = pd.read_parquet(src / f"eval_{s}_{mode}.parquet")
            if len(f):
                f = add(f, peaks, topk(f, score_model(models, feats, f), "molecule_id"), "molecule_id")
            f.to_parquet(dst / f"eval_{s}_{mode}.parquet")
        print(f"  eval {s}: {time.time() - t0:.0f}s", flush=True)
    if not args.skip_train:
        t0 = time.time()
        qpath = next(p for p in (src / "train_queries.parquet", art / "ltr" / "rec2fp" / "train_queries.parquet")
                     if p.exists())
        peaks = peaks_of(pd.read_parquet(qpath))
        df = pd.read_parquet(src / "train.parquet")
        score = np.zeros(len(df))
        for k in range(ltr.N_FOLDS):
            rows = (df["_fold"] == k).to_numpy()
            mk = [m for m, fk in zip(models, fold_of_model) if fk == k]
            score[rows] = ltr.predict_ensemble(mk, df[rows], feats)
        df = add(df, peaks, topk(df, score, "_qid"), "_qid")
        df.to_parquet(dst / "train.parquet")
        print(f"  train: {df['frag_w'].notna().sum()} строк с frag ({time.time() - t0:.0f}s)")
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta.update(frag_version=fragments.FRAG_VERSION, frag_base=args.base, frag_topk=args.topk)
    (dst / "meta.json").write_text(json.dumps(meta))


def feature_list(df: pd.DataFrame, drop: list[str]) -> list[str]:
    return [f for f in features.feature_columns(df) if f not in set(drop)]


def load_train_lean(path, pops, drop) -> tuple[pd.DataFrame, list[str]]:
    """train.parquet без строковых колонок кандидатов и с признаками во float32: полная загрузка (5.3 млн строк,
    ~150 колонок) не помещается в 30 ГБ CPU-кернела Kaggle вместе с копиями фолдов LightGBM."""
    import pyarrow.parquet as pq
    cols = pq.read_schema(path).names
    feats = feature_list(pd.DataFrame(columns=cols), drop)
    need = list(dict.fromkeys(feats + [c for c in ("_qid", "_fold", "label", "_pop", "_mode", "pmid_log", "molecule_id")
                                       if c in cols]))
    df = pd.read_parquet(path, columns=need, filters=[("_pop", "in", list(pops))])
    f64 = [c for c in feats if df[c].dtype == np.float64]
    df[f64] = df[f64].astype(np.float32)
    return df.reset_index(drop=True), feats


def cmd_train(args):
    art = config.artifacts_dir()
    drop = list(args.drop) + (ltr.REC_DROP if args.rec else [])
    df, feats = load_train_lean(art / "ltr" / args.tag / "train.parquet", args.pops, drop)
    print(f"train: {len(df)} строк, {df['_qid'].nunique()} запросов, {len(feats)} признаков, "
          f"{df.memory_usage(deep=True).sum() / 1e9:.1f} ГБ", flush=True)
    t0 = time.time()
    if args.aug_frac > 0:
        aug = ltr.obscure_copies(df, args.aug_frac, seed=0)
        df = pd.concat([df, aug], ignore_index=True)
        print(f"контрфактические копии: {aug['_qid'].nunique()} запросов")
    weight = ltr.mixture_weights(df) if args.rec else None
    if args.gap_weight != 1.0:   # A4G: запросы без [M+H]+ (там A4P работает в сабмите) — с весом ×gap_weight
        qpath = next(p for p in (art / "ltr" / args.tag / "train_queries.parquet",
                                 art / "ltr" / "rec2fp" / "train_queries.parquet") if p.exists())
        gap = df["molecule_id"].isin(nomh_molecules(pd.read_parquet(qpath, columns=[io.C_MOL, io.C_ADDUCT]))).to_numpy()
        w = (weight if weight is not None else np.ones(len(df))) * np.where(gap, args.gap_weight, 1.0)
        qw = pd.Series(w).groupby(df["_qid"].to_numpy()).first()
        weight = w / qw.mean()
        print(f"запросы без [M+H]+: {df.loc[gap, '_qid'].nunique()} из {df['_qid'].nunique()}, вес ×{args.gap_weight}",
              flush=True)
    if weight is not None:
        cls = ltr.query_classes(df)
        print("запросов по классам:", df.assign(_c=cls.to_numpy()).groupby("_c")["_qid"].nunique().to_dict())
    params = ltr.REC_PARAMS if args.rec else ltr.BASE_PARAMS
    models = ltr.train_ensemble(df, feats, params, weight, seeds=tuple(args.seeds), algo=args.algo)
    d = art / "models"
    d.mkdir(exist_ok=True)
    tag_meta = json.loads((art / "ltr" / args.tag / "meta.json").read_text()) if (art / "ltr" / args.tag / "meta.json").exists() else {}
    files = []
    for i, m in enumerate(models):
        fn = f"{args.name}__{i}.{'cbm' if args.algo == 'cb' else 'txt'}"
        m.save_model(str(d / fn))
        files.append(fn)
    (d / f"{args.name}.json").write_text(json.dumps(
        {"pops": args.pops, "features": feats, "tag": args.tag, "drop": drop, "rec": args.rec,
         "feature_version": tag_meta.get("feature_version"), "fp_version": tag_meta.get("fp_version"),
         "prior_version": tag_meta.get("prior_version"), "frag_version": tag_meta.get("frag_version"),
         "frag_base": tag_meta.get("frag_base"), "frag_topk": tag_meta.get("frag_topk"),
         "fpnet": tag_meta.get("fpnet"), "fpnet_extra": tag_meta.get("fpnet_extra"),
         "popprior_version": tag_meta.get("popprior_version"),
         "aug_frac": args.aug_frac, "seeds": args.seeds, "files": files, "algo": args.algo,
         "iterations": [m.best_iteration for m in models]}, indent=1))
    print(f"{args.name}: {len(models)} моделей, {len(feats)} признаков, итерации "
          f"{[m.best_iteration for m in models]}, {time.time() - t0:.0f}s")


def load_model(art, name):
    """→ (список бустеров, признаки, тег признаков). Поддерживает и старые одиночные модели <name>.txt.
    Смесь ранкеров (meta["blend"] = {модель: вес}) → ("blend", [(модели, признаки, вес), …], тег)."""
    meta = json.loads((art / "models" / f"{name}.json").read_text())
    if "blend" in meta:
        parts = [(*load_model(art, n)[:2], w) for n, w in meta["blend"].items()]
        return "blend", parts, meta.get("tag", "base")
    files = meta.get("files") or [f"{name}.txt"]
    models = [ltr.CatRanker.load(str(art / "models" / fn)) if fn.endswith(".cbm")
              else lgb.Booster(model_file=str(art / "models" / fn)) for fn in files]
    return models, meta["features"], meta.get("tag", "base")


def score_model(models, feats, f: pd.DataFrame) -> np.ndarray:
    if not len(f):
        return np.zeros(0)
    if isinstance(models, str) and models == "blend":   # смесь: сумма весов × z-скор внутри запроса
        qid = f["molecule_id"].to_numpy()
        return sum(w * ltr.query_z(score_model(m, ft, f), qid) for m, ft, w in feats)
    return ltr.predict_ensemble(models, f, feats)


def nomh_molecules(queries: pd.DataFrame) -> set:
    """Молекулы без единого спектра [M+H]+ — у E006 там нет GLACIER, и наш A4P работает в сабмите именно на них (c3/c4)."""
    has = queries[io.C_ADDUCT].astype(str).str.strip().eq("[M+H]+").groupby(queries[io.C_MOL].to_numpy()).any()
    return set(has.index[~has.to_numpy()])


def evaluate_model(art, name, tag, splits, subset=None):
    models, feats, own_tag = load_model(art, name)
    tag = tag or own_tag
    out, rr_scen = {}, {}
    for s in splits:
        sp = validation.Split.load(art / "splits", s)
        keep = nomh_molecules(sp.queries) if subset == "nomh" else None
        out[s] = {}
        for mode in EVAL_MODES:
            f = pd.read_parquet(art / "ltr" / tag / f"eval_{s}_{mode}.parquet")
            rr = ltr.evaluate_scores(f, score_model(models, feats, f), sp.answers)
            if mode == "c0" and metric.mean_rr(rr) > 0:
                raise AssertionError(f"УТЕЧКА в c0 ({s})")
            if keep is not None:
                rr = {m: v for m, v in rr.items() if m in keep}
            if not rr:
                continue
            vals = np.array(list(rr.values()))
            out[s][mode] = {"mrr": metric.mean_rr(rr), "top1": float((vals == 1).mean()),
                            "in_top25": float((vals > 0).mean()), "n_mol": len(rr), "rr": rr}
            if mode in CALIB_MODES:
                rr_scen[f"{s}_{mode}"] = pd.Series(rr)
    return out, rr_scen, tag


def cmd_evaluate(args):
    art = config.artifacts_dir()
    res, rr_new, tag = evaluate_model(art, args.name, args.tag, args.splits, args.subset)
    print(f"признаки: {tag}; молекулы: {args.subset or 'все'}\n| сплит | n | (a) | (b) | (c) | (c0) |\n|---|---|---|---|---|---|")
    for s, r in res.items():
        if "a" in r:
            print(f"| {s} | {r['a']['n_mol']} | " + " | ".join(f"{r[m]['mrr']:.4f}" if m in r else "—"
                                                            for m in EVAL_MODES) + " |")
    if args.base:   # Δ MRR к базе по каждому сплиту и режиму на тех же молекулах
        res_b, _, _ = evaluate_model(art, args.base, tag, args.splits, args.subset)
        print(f"\nΔ MRR к {args.base}:\n| сплит | (a) | (b) | (c) |\n|---|---|---|---|")
        for s, r in res.items():
            print(f"| {s} | " + " | ".join(f"{r[m]['mrr'] - res_b[s][m]['mrr']:+.4f}" if m in r and m in res_b[s] else "—"
                                          for m in ("a", "b", "c")) + " |")
    sets = calib.load_weight_sets(art / "results")
    print(f"\nCALIB (точечные веса): {calib.calib_score(rr_new, sets['point']):.4f}")
    summary = {"name": args.name, "method": "ltr", "tag": tag, "splits": res,
               "calib": {k: calib.calib_score(rr_new, w) for k, w in sets.items()}}
    if args.base:
        _, rr_base, _ = evaluate_model(art, args.base, tag, args.splits, args.subset)
        d, lo, hi = calib.paired_bootstrap(rr_new, rr_base, sets["point"])
        print(f"Δ CALIB к {args.base}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] (95% ДИ, парный бутстреп)")
        t = calib.robustness_table(rr_new, rr_base, sets)
        print("устойчивость к альтернативным смесям (Δ по наборам весов):")
        print(t.round(4).to_string())
        summary["vs_base"] = {"base": args.base, "delta": d, "ci": [lo, hi], "min_delta": float(t["delta"].min())}
    (art / "results").mkdir(exist_ok=True)
    (art / "results" / f"{args.name}{'_' + args.subset if args.subset else ''}.json").write_text(
        json.dumps(summary, indent=1))
    from casmi import tracking
    run = tracking.init(args.wandb or os.environ.get("CASMI_WANDB"), f"{args.name}{'_' + args.subset if args.subset else ''}",
                        {"model": args.name, "tag": tag, "base": args.base, "subset": args.subset, "splits": args.splits},
                        group="ltr", tags=["ltr"] + ([args.subset] if args.subset else []))
    run.summary(tracking.flatten_ltr(summary))
    run.finish()


def cmd_blend(args):
    """Смесь готовых ранкеров: скор = Σ вес × z(скор модели внутри запроса). Признаки тега — у первой модели."""
    art = config.artifacts_dir()
    parts = {n: float(w) for n, w in (x.split(":") for x in args.parts)}
    first = json.loads((art / "models" / f"{next(iter(parts))}.json").read_text())
    (art / "models" / f"{args.name}.json").write_text(json.dumps({"blend": parts, "tag": first.get("tag")}, indent=1))
    print(f"{args.name}: смесь {parts}, признаки {first.get('tag')}")


def cmd_importance(args):
    art = config.artifacts_dir()
    models, feats, tag = load_model(art, args.name)
    gain = pd.Series(np.mean([m.feature_importance("gain") for m in models], 0), index=feats)
    table = pd.DataFrame({"gain_%": (100 * gain / gain.sum()).round(2)})
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        for mode in ("a", "c"):
            f = pd.read_parquet(art / "ltr" / tag / f"eval_{s}_{mode}.parquet")
            if not len(f) or not f["label"].any():
                continue
            contrib = np.mean([m.predict(f[feats], num_iteration=m.best_iteration or None, pred_contrib=True)[:, :-1]
                               for m in models], 0)
            table[f"shap_{s}_{mode}"] = np.abs(contrib).mean(0).round(4)
            if args.single:
                table[f"mrr1_{s}_{mode}"] = ltr.single_feature_mrr(f, feats, sp.answers).reindex(feats).round(4)
    table = table.sort_values("gain_%", ascending=False)
    print(table.head(40).to_string())
    table.to_csv(art / "results" / f"{args.name}_importance.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-train")
    b.add_argument("--n-env", type=int, default=4000)
    b.add_argument("--n-np", type=int, default=4000)
    b.add_argument("--n-pub", type=int, default=0, help="популяция P (публичные вне COCONUT, в PubChem-lit)")
    b.add_argument("--n-obs", type=int, default=0, help="популяция O (train∩COCONUT без публикаций)")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--jobs", type=int, default=10)
    b.add_argument("--analogs", action="store_true", help="признаки аналогов (группа B)")
    b.add_argument("--tag", default="base", help="набор признаков: artifacts/ltr/<tag>/")
    e = sub.add_parser("build-eval")
    e.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    e.add_argument("--jobs", type=int, default=10)
    e.add_argument("--analogs", action="store_true")
    e.add_argument("--tag", default="base")
    e.add_argument("--no-pubchem", action="store_true", help="пул без литературного слоя PubChem (как у v2)")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--pops", nargs="+", default=["E", "N"])
    t.add_argument("--drop", nargs="*", default=[], help="исключить признаки (абляция)")
    t.add_argument("--tag", default="base")
    t.add_argument("--rec", action="store_true", help="REC: веса под смесь LB, регуляризация, без маркеров популяции")
    t.add_argument("--seeds", nargs="+", type=int, default=[0])
    t.add_argument("--algo", choices=["lgb", "cb"], default="lgb", help="LightGBM lambdarank или CatBoost YetiRank")
    t.add_argument("--aug-frac", type=float, default=0.0, help="доля знаменитых запросов c с контрфактической копией")
    t.add_argument("--gap-weight", type=float, default=1.0,
                   help="A4G: множитель веса обучающих запросов без [M+H]+ (у E006 там нет GLACIER)")
    bl = sub.add_parser("blend")
    bl.add_argument("--name", required=True)
    bl.add_argument("--parts", nargs="+", required=True, help="модель:вес, например A4P:1 C4P:1")
    v = sub.add_parser("evaluate")
    v.add_argument("--name", required=True)
    v.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    v.add_argument("--tag", default=None, help="набор признаков (по умолчанию — тот, на котором обучена модель)")
    v.add_argument("--base", default=None, help="эталонная модель для парного сравнения на тех же признаках")
    v.add_argument("--wandb", default=None, help="проект W&B (иначе $CASMI_WANDB; без них — не логируется)")
    v.add_argument("--subset", default=None, choices=["nomh"],
                   help="nomh — только молекулы без спектров [M+H]+ (где A4P работает в сабмите c3/c4)")
    i = sub.add_parser("importance")
    i.add_argument("--name", required=True)
    i.add_argument("--splits", nargs="+", default=["enveda", "npx"])
    i.add_argument("--single", action="store_true", help="ещё и MRR одного признака (медленно)")
    a = sub.add_parser("add-fp")
    a.add_argument("--tag", required=True, help="исходный набор признаков")
    a.add_argument("--out-tag", required=True)
    a.add_argument("--fpnet", required=True, help="папка с fpnet_f*.pt")
    a.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    a.add_argument("--device", default="cpu")
    a.add_argument("--fp-file", default="morgan2048_taut.npy", help="биты кандидатов (как цели модели)")
    a.add_argument("--skip-train", action="store_true")
    a.add_argument("--partial", action="store_true", help="train: только фолды, для которых есть модели FPNet")
    a.add_argument("--prefix", default="fp", help="префикс признаков (второй набор моделей: fpb)")
    a.add_argument("--reuse-logits", action="store_true",
                   help="готовые <prefix>_logits_*.npz в папке набора (посчитаны на Kaggle GPU) не пересчитывать")
    a.add_argument("--n-env", type=int, default=4000)   # как у набора rec2
    a.add_argument("--n-np", type=int, default=4000)
    a.add_argument("--n-pub", type=int, default=2000)
    a.add_argument("--n-obs", type=int, default=4000)
    a.add_argument("--seed", type=int, default=1)
    af = sub.add_parser("add-frag")
    af.add_argument("--tag", required=True)
    af.add_argument("--out-tag", required=True)
    af.add_argument("--base", default="A3", help="модель для отбора топ-K (её фолд-модели дают OOF-скор train)")
    af.add_argument("--topk", type=int, default=50)
    af.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    af.add_argument("--skip-train", action="store_true")
    af.add_argument("--jobs", type=int, default=10)
    ap_ = sub.add_parser("add-prior")
    ap_.add_argument("--tag", required=True)
    ap_.add_argument("--out-tag", required=True)
    aq = sub.add_parser("add-pop")
    aq.add_argument("--tag", required=True)
    aq.add_argument("--out-tag", required=True)
    args = ap.parse_args()
    {"add-pop": cmd_add_pop, "build-train": cmd_build_train, "add-fp": cmd_add_fp, "add-prior": cmd_add_prior, "add-frag": cmd_add_frag, "build-eval": cmd_build_eval, "train": cmd_train,
     "evaluate": cmd_evaluate, "importance": cmd_importance, "blend": cmd_blend}[args.cmd](args)


if __name__ == "__main__":
    main()
