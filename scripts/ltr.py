"""LTR-пайплайн: признаки для обучения/оценки, обучение LightGBM, оценка по режимам, важности.

  python scripts/ltr.py build-train --n-env 4000 --n-np 4000 --n-pub 2000 --n-obs 3000 --analogs --tag rec
  python scripts/ltr.py build-eval --splits enveda npx nph pcl npo --analogs --tag rec
  python scripts/ltr.py train --name rec_A --tag rec --pops E N P O --rec --seeds 0 1 2
  python scripts/ltr.py evaluate --name rec_A --splits enveda npx nph pcl npo --base ltr4_ENP
  python scripts/ltr.py importance --name rec_A --splits npx nph
  python scripts/ltr.py add-fp --tag rec2 --out-tag rec2fp --fpnet artifacts/fpnet/models   # признаки FPNet
  python scripts/ltr.py build-eval --splits enveda --modes bb --analogs --tag rec2bb   # чистый режим bb (+ fp/frag/prior)
  python scripts/ltr.py bc-build --tag rec2fpFP --base A4R --out-tag bc1 --bb-tag rec2bbfpFP   # строки BlockGate+
  python scripts/ltr.py bc-train --kind core --bc-tag bc1 --name BCC        # BC-core (+ BCC_prov), δ/τ по OOF
  python scripts/ltr.py bc-train --kind sim --bc-tag bc1 --core BCC --gl artifacts/bc/gl_scores.parquet --name BCS
  python scripts/ltr.py bc-eval --bc-tag bc1 --core BCC                     # M1 на валидации, переходы, страты
Пул: train ∪ COCONUT ∪ литературный слой PubChem. Модель — ансамбль бустеров (фолды × seeds), скор — среднее.
Оценка: MRR по сплитам/режимам + калиброванная цель CALIB (casmi.calib) с парным бутстрепом против --base.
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

from casmi import analogs, calib, config, features, io, library, ltr, metric, validation
from casmi import blockgate as bg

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
        for mode in args.modes:
            t0 = time.time()
            f = ltr.build_eval_features(cache, keys, sp, mode, ext, struct_meta, PARAMS, n_jobs=args.jobs,
                                        analog=analog if args.analogs else None, true_ik14=true_ik14)
            if mode == "bb":
                chk = bb_check(f)
                print(f"  bb {s}: {chk}", flush=True)
                if chk["n_iso_with_spectra"]:
                    raise AssertionError(f"УТЕЧКА bb ({s}): у {chk['n_iso_with_spectra']} молекул в блоке формулы ответа "
                                         "есть кандидаты со спектрами")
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
        for mode in args.modes:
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
        for mode in args.modes:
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


# ---------------- BlockGate+ (docs/isomer-combiner-plan.md): bc-build, bc-train, bc-eval ----------------

BC_DIR = "bc"                         # artifacts/bc/<out-tag>/: строки BC, окна, веса запросов, meta.json
BC_EVAL_MODES = ("a", "c")            # режимы сплитов для M1 (b не используется: enveda_b утекает, §0 п. 8)
BC_LIGHT = ["_qid", "_fold", "label", "_pop", "_mode", "molecule_id", "_form", "cos_max", "pmid_log"]
# вес запроса в BC-sim по страту MSG ответа (§2.2): спектр запроса из MSG — утечка (0), структура в MSG при чужом
# спектре — законный сигнал с пониженным весом (0.25, задан заранее), NA — списка MSG нет
MSG_W = {"OUT": 1.0, "IN-STRUCT": 0.25, "IN-SPEC": 0.0, "NA": 1.0}
# библиотеки train — источники MassSpecGym и их зеркала (аудит 2026-10-05, строка 1: riken/msdial зеркалят
# massbank/mona, spectraverse — gnps/pluskal_ms2): без S0b (msg_spec_rows.parquet) запрос из них со структурой в MSG —
# IN-SPEC. Это приближение: BC-sim без S0b обучается только с --allow-msg-libs
MSG_LIBS = ("mona", "massbank", "gnps", "pluskal_ms2", "riken", "msdial", "spectraverse")
RHO_E = 0.10                          # альтернативная доля E в смеси весов (§2.1; выбор — только по OOF)
E_SHIFT_MAX, E_SHIFT_N = 0.01, 200    # §2.4: от сдвига на массу электрона меняется статус > 1% пиков → сдвиг пиков E
NANBLIND_FRAC = 0.9                   # NaN-слепой набор признаков — если на OOF даёт ≥ 90% прироста полного
PROV_OVERLAP_MAX = 0.5                # прирост BC «сосредоточен» там, где выигрывает и модель «только провенанс»
MAX_VALID_CONFIGS = 4                 # §6.3: валидация видит не больше 4 конфигураций BC
BC_LEDGER = "bc_valid_ledger.json"
BC_SPLITS = ("enveda", "npx", "nph", "pcl", "npo")   # §2.3: сплит × режим (a, c) — все обязательны для вердикта M1
N_WEIGHT_SETS = 7                     # §6.4: Δ ≥ 0 на всех 7 наборах весов CALIB (меньше — проверка неполна)
NO_ANNOT_REF = 163                    # §0 п. 7: n страта «нет аннотаций»; правило no_annotation восстановлено — сверка n


def _py(x):
    """numpy-скаляры и массивы → python, NaN/inf → None (валидный JSON для meta моделей и отчётов)."""
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return [_py(v) for v in list(x)]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def _dst(p) -> Path:
    """Путь записи: символическая ссылка (вход прошлого этапа Kaggle — kaggle_art.assemble ссылается в read-only
    /kaggle/input) снимается, файл пишется заново, а не через ссылку (EROFS; как CALIB_WEIGHTS)."""
    p = Path(p)
    if p.is_symlink():
        p.unlink()
    return p


def _write_text(p, text: str) -> None:
    """Атомарная запись: временный файл рядом + os.replace (символическую ссылку заменяет, не следуя ей)."""
    p = Path(p)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def flat_metrics(d: dict, prefix: str = "") -> dict:
    """Вложенный итог → плоские скаляры W&B «a/b/c»: числа, строки, bool; ci [lo, hi] → ci_lo / ci_hi; списки чисел — по
    индексу, списки словарей — по name / set / индексу; «/» внутри имён → «|»; None, NaN и прочее пропускаются."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{str(k).replace('/', '|')}"
        if k == "ci" and isinstance(v, (list, tuple)) and len(v) == 2:
            out.update(flat_metrics({"ci_lo": v[0], "ci_hi": v[1]}, prefix))
        elif isinstance(v, dict):
            out.update(flat_metrics(v, f"{key}/"))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                if isinstance(x, dict):
                    name = str(x.get("name", x.get("set", i))).replace("/", "|")
                    out.update(flat_metrics({a: b for a, b in x.items() if a not in ("name", "set")}, f"{key}/{name}/"))
                elif isinstance(x, (bool, int, float, np.integer, np.floating)):
                    out[f"{key}/{i}"] = _py(x)
        elif isinstance(v, (bool, int, float, str, np.bool_, np.integer, np.floating)):
            out[key] = _py(v)
    return {k: v for k, v in out.items() if v is not None}


def bc_train_metrics(mm: dict) -> dict:
    """meta модели bc-train → итог W&B в ключах scripts/wandb_backfill.py (bc_specs): скаляры модели (delta, tau,
    model_kind, …), oof/<вариант>/<k> — selected (выбранная точка δ/τ), кандидаты LGB, clogit, prov; seed_gains/<i>."""
    var = {c["name"]: {k: v for k, v in c.items() if k != "name"} for c in mm.get("candidates") or []
           if isinstance(c, dict) and c.get("name")}
    var.update({k: mm[k] for k in ("clogit", "prov") if isinstance(mm.get(k), dict)})
    if isinstance(mm.get("oof"), dict):
        var["selected"] = mm["oof"]
    drop = ("candidates", "clogit", "prov", "oof", "thresholds", "booster_folds")
    rest = {k: v for k, v in mm.items() if k not in drop}
    return flat_metrics({**rest, "oof": var})


def bc_eval_metrics(ev: dict) -> dict:
    """Итог bc-eval → W&B в ключах bc_specs: m1/<сплит_режим>/<k> (n, mrr0, mrr1, delta, ci_lo, ci_hi, fix, brk, …),
    strata/*, calib/{delta, ci_lo, ci_hi, robustness/<набор>/*}, criteria/*, flip/*, m1_go, m1_verdict,
    eval_delta / eval_tau (точка δ/τ ядра), oof/selected/* (OOF ядра)."""
    drop = ("scenarios", "delta", "tau", "missing", "oof", "calib", "weight_sets")
    rest = {k: v for k, v in ev.items() if k not in drop}
    return flat_metrics({**rest, "m1": ev.get("scenarios") or {}, "eval_delta": ev.get("delta"),
                         "eval_tau": ev.get("tau"),
                         "calib": {k: v for k, v in (ev.get("calib") or {}).items() if k != "weights"},
                         "oof": {"selected": ev.get("oof") or {}}})


def bc_wandb(args, name: str, metrics: dict, tags: list[str]) -> None:
    """Итог bc-train / bc-eval → W&B: группа blockgate, прогон <ядро>_train / <ядро>_eval (scripts/wandb_backfill.py
    сливает оба в прогон <ядро>); проект --wandb или $CASMI_WANDB (без них — ничего; на Kaggle — offline в WANDB_DIR).
    Только запись: модели и отчёты уже на диске, сбой W&B команду не роняет."""
    from casmi import tracking
    cfg = {k: v for k, v in vars(args).items()
           if k != "wandb" and isinstance(v, (str, int, float, bool, list, type(None)))}
    try:
        run = tracking.init(args.wandb or os.environ.get("CASMI_WANDB"), name, cfg, group="blockgate",
                            tags=["blockgate", "bc", *tags])
        run.summary(metrics)
        run.finish()
    except Exception as e:  # noqa: BLE001 — W&B необязателен
        print(f"W&B: {name} не записан ({e!r})", flush=True)


def rho_target(rho: float, target: dict = ltr.TARGET_MIX) -> dict:
    """TARGET_MIX, где E — доля rho итоговой смеси (mixture_weights нормирует цель на сумму классов)."""
    rest = sum(v for k, v in target.items() if k != "E")
    return {**target, "E": rho * rest / (1.0 - rho)}


def bc_peaks(queries: pd.DataFrame, e_shift: bool = False) -> dict:
    """Пики запросов {molecule_id → (mz, intensity, polarity)} (features.query_raw_peaks, как в add-frag и ноутбуке);
    e_shift — положительные m/z молекул из enveda-180 сдвигаются на −ELECTRON ровно один раз (blockgate.shift_electron):
    в train они не исправлены, в скрытом тесте сдвинуты (§2.4)."""
    peaks = {m: features.query_raw_peaks(g, PARAMS) for m, g in queries.groupby(io.C_MOL)}
    if e_shift:
        env = queries[io.C_LIB].astype(str).eq("enveda-180").to_numpy()
        peaks = bg.shift_electron(peaks, sorted(set(queries.loc[env, io.C_MOL])))
    return peaks


def load_msg(art, keys_path=None, spec_path=None) -> tuple[set | None, set | None]:
    """Ключи метрики структур MassSpecGym (S0a, msg_keys.parquet: key) и строки train с тем же спектром, что в MSG
    (S0b, msg_spec_rows.parquet: row_id, in_spec). Нет файла — None."""
    kp = Path(keys_path) if keys_path else art / "external" / "msg_keys.parquet"
    if not kp.exists():
        return None, None
    keys = set(pd.read_parquet(kp, columns=["key"])["key"].dropna().astype(str))
    sp = Path(spec_path) if spec_path else art / "external" / "msg_spec_rows.parquet"
    spec = None
    if sp.exists():
        d = pd.read_parquet(sp, columns=["row_id", "in_spec"])
        spec = set(d.loc[d["in_spec"].fillna(False).astype(bool), "row_id"].astype(np.int64))
    return keys, spec


def msg_strata(queries: pd.DataFrame, msg_keys: set | None, spec_rows: set | None, libs=MSG_LIBS) -> pd.Series:
    """Страт MSG ответа по молекулам (§2.2): OUT — ключ не в MSG; IN-SPEC — спектр запроса совпал со спектром MSG (S0b:
    row_id в spec_rows; без S0b или без row_id у запросов — запрос из библиотек-источников MSG); IN-STRUCT — ключ в
    MSG, спектры чужие (timsTOF, несовпадение по S0b); NA — списка MSG нет."""
    mol = queries[io.C_MOL].to_numpy()
    key = queries.groupby(mol)["metric_key"].first()
    if msg_keys is None:
        return pd.Series("NA", index=key.index)
    kin = key.astype(str).isin(msg_keys)
    rid = (queries["row_id"] if "row_id" in queries.columns
           else pd.Series(queries.index, index=queries.index) if queries.index.name == "row_id" else None)
    if spec_rows is not None and rid is not None:
        hit = pd.Series(rid.isin(spec_rows).to_numpy()).groupby(mol).any()
    else:
        hit = pd.Series(queries[io.C_LIB].astype(str).isin(set(libs)).to_numpy()).groupby(mol).any()
    hit = hit.reindex(key.index).fillna(False).to_numpy(bool)
    return pd.Series(np.where(kin & hit, "IN-SPEC", np.where(kin, "IN-STRUCT", "OUT")), index=key.index)


def _split_exclude(art) -> set:
    exclude = set()
    for s in split_names(art):
        exclude |= validation.Split.load(art / "splits", s).holdout_keys
    return exclude


def _has_row_id(q: pd.DataFrame) -> bool:
    return "row_id" in q.columns or q.index.name == "row_id"


def bc_train_queries(art, src, dst, args, need_row_id: bool = False) -> tuple[pd.DataFrame, str]:
    """Обучающие запросы набора: готовый train_queries.parquet (--queries, папка bc, набор, rec2fp) или воспроизведение
    ltr.training_queries тем же вызовом, что в add-fp (~10 мин); row_id сохраняется (S0b) → <bc>/train_queries.parquet.
    need_row_id (есть S0b): найденный файл без row_id (add-fp пишет его без индекса строк train) пропускается —
    популяции воспроизводятся, иначе S0b неприменим; файл, заданный --queries, берётся как есть."""
    if args.queries:
        p = Path(args.queries)
        if not p.exists():
            raise FileNotFoundError(args.queries)
        return pd.read_parquet(p), str(p)
    for p in (dst / "train_queries.parquet", src / "train_queries.parquet", art / "ltr" / "rec2fp" / "train_queries.parquet"):
        if p.exists():
            q = pd.read_parquet(p)
            if need_row_id and not _has_row_id(q):
                print(f"  {p}: без row_id — S0b неприменим, популяции воспроизводятся", flush=True)
                continue
            return q, str(p)
    _, cache, keys, _, _, _, _, pc_keys, obscure_keys = load_env()
    coco_keys = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key"])["metric_key"])
    pops = ltr.training_queries(cache, keys, config.find_data_dir() / "train.parquet", _split_exclude(art), coco_keys,
                                args.n_env, args.n_np, args.seed, args.n_pub, pc_keys, args.n_obs, obscure_keys)
    del cache
    q = pd.concat([sp.queries for sp in pops.values()]).rename_axis("row_id").reset_index()
    q.to_parquet(_dst(dst / "train_queries.parquet"))
    return q, "ltr.training_queries"


def bc_check_splits(art, src, pos: pd.DataFrame) -> dict:
    """До дорогих шагов (воспроизведение популяций ~10 мин, OOF, признаки): набор сплитов, который исключается сейчас,
    согласован с этапом признаков. ltr/<tag>/meta.json со списком splits — сверка списка; ответ молекулы train
    (все её позитивы) среди отложенных структур сплитов — набор сплитов изменился после build-train (или утечка).
    → {сплит: число отложенных структур} для meta."""
    names = split_names(art)
    held = {s: validation.Split.load(art / "splits", s).holdout_keys for s in names}
    tm = src / "meta.json"
    rec = json.loads(tm.read_text()).get("splits") if tm.exists() else None
    if rec is not None and sorted(rec) != names:
        raise ValueError(f"bc-build: сплиты сейчас {names}, у набора признаков {sorted(rec)} — популяции не воспроизвести")
    exclude = set().union(*held.values()) if held else set()
    if len(pos) and exclude:
        inside = pos["cand_key"].astype(str).isin(exclude).groupby(pos["molecule_id"].to_numpy()).all()
        bad = sorted(inside.index[inside.to_numpy()])
        if bad:
            raise ValueError(f"bc-build: у {len(bad)} молекул train ответ — отложенная структура сплитов {names} "
                             f"(например {bad[:3]}): набор сплитов изменился после этапа признаков")
    return {s: len(k) for s, k in held.items()}


def bc_verify_queries(art, q: pd.DataFrame, pos: pd.DataFrame, mols) -> None:
    """§2.4: метки кадра совпадают с популяциями — позитив запроса есть ключ метрики ответа или кандидат с тем же
    InChIKey14 (как в add-fp); у каждой молекулы кадра есть запрос. pos — molecule_id, cand_key строк label = 1."""
    def read(p, cols):
        return pd.read_parquet(p, columns=cols) if p.exists() else pd.DataFrame(columns=cols)
    cols = ["metric_key", "inchikey14"]
    st = read(art / "structures.parquet", cols)
    true_ik = st.groupby("metric_key")["inchikey14"].agg(set)
    ik_of = pd.concat([d.set_index("metric_key")["inchikey14"] for d in
                       (st, read(art / "external" / "coconut.parquet", cols), read(art / "pubchem" / "lit.parquet", cols))])
    ik_of = ik_of[~ik_of.index.duplicated()]
    truth = q.drop_duplicates(io.C_MOL).set_index(io.C_MOL)["metric_key"]
    tk = truth.reindex(pos["molecule_id"]).to_numpy()
    ok = pd.Series([c == t or ik_of.get(c) in true_ik.get(t, ()) for c, t in zip(pos["cand_key"], tk)], dtype=bool)
    bad = int((~ok.groupby(pos["molecule_id"].to_numpy()).any()).sum()) if len(pos) else 0
    missing = set(mols) - set(truth.index)
    assert not missing and bad == 0, f"популяции не воспроизведены: нет {len(missing)}, несовпадений меток {bad}"


def oof_scores(path, models, feats: list[str]) -> np.ndarray:
    """s1 (OOF) строк train.parquet по правилу add-frag: строки фолда k — среднее бустеров с i % 4 == k (train_ensemble:
    сид снаружи, фолд внутри; модель k обучена на фолдах ≠ k, остановлена на k). По row group'ам — без полного кадра."""
    import pyarrow.parquet as pq
    if not isinstance(models, list) or not models or len(models) % ltr.N_FOLDS:
        raise ValueError("bc-build: базовая модель — ансамбль фолдов (число бустеров кратно 4), не смесь")
    by_fold = {k: [m for i, m in enumerate(models) if i % ltr.N_FOLDS == k] for k in range(ltr.N_FOLDS)}
    pf = pq.ParquetFile(path)
    parts = []
    for rg in range(pf.num_row_groups):
        d = pf.read_row_group(rg, columns=list(dict.fromkeys(feats + ["_fold"]))).to_pandas()
        s = np.full(len(d), np.nan)
        fold = d["_fold"].to_numpy()
        for k, mk in by_fold.items():
            r = fold == k
            if r.any():
                s[r] = ltr.predict_ensemble(mk, d[r], feats)
        if np.isnan(s).any():
            raise ValueError("bc-build: строки с _fold вне 0..3")
        parts.append(s)
    return np.concatenate(parts) if parts else np.zeros(0)


def bc_build_id(rows: pd.DataFrame) -> str:
    """Подпись сборки строк BC обучения (строка train.parquet, s1, метка, блок): bc-train пишет её в модель и OOF,
    BC-sim и bc-eval сверяют — OOF BC-core от прошлой сборки не прицепится к пересобранным строкам."""
    import hashlib
    h = pd.util.hash_pandas_object(rows[["_frow", "_s", "label", "_blk"]], index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def bc_build_train(art, args, src, dst, models, feats, msg) -> dict:
    """Строки BC обучения: s1 = OOF A4R, окно топ-60 по s1 внутри _qid, блоки (§2.1), признаки core_features (strict),
    провенанс для модели «только провенанс», веса (смесь LB / ρ_E, делённые на число блоков запроса), страт MSG.
    Строковые колонки читаются только для строк окна (OOM в 30 ГБ)."""
    import pyarrow.parquet as pq
    t0 = time.time()
    path = src / "train.parquet"
    names = set(pq.read_schema(path).names)
    miss = [c for c in BC_LIGHT + bg.INPUT_COLUMNS if c not in names]
    if miss:
        raise ValueError(f"bc-build: в {path} нет колонок {miss}")
    light = pd.read_parquet(path, columns=BC_LIGHT)
    pos = io.read_rows(path, np.flatnonzero(light["label"].to_numpy() == 1), ["molecule_id", "cand_key"])
    splits = bc_check_splits(art, src, pos)        # до воспроизведения популяций (~10 мин)
    q, q_src = bc_train_queries(art, src, dst, args, need_row_id=msg[1] is not None)
    # §2.4: фолд запроса = crc32(ключ ответа) % 4 — тот же, по которому берутся бустеры A4R; метки = популяции
    truth = q.drop_duplicates(io.C_MOL).set_index(io.C_MOL)["metric_key"]
    fold_of = pd.Series(ltr._fold(truth.to_numpy()), index=truth.index)
    fm = light["molecule_id"].map(fold_of)
    assert fm.notna().all(), f"bc-build: нет запросов у {light.loc[fm.isna(), 'molecule_id'].nunique()} молекул кадра"
    bad = fm.to_numpy() != light["_fold"].to_numpy()
    assert not bad.any(), f"bc-build: фолд не crc32(ключ) % 4 у {light.loc[bad, '_qid'].nunique()} запросов"
    bc_verify_queries(art, q, pos, light["molecule_id"].unique())
    s1 = oof_scores(path, models, feats)
    print(f"  s1 OOF: {len(s1)} строк, {light['_qid'].nunique()} запросов ({time.time() - t0:.0f}s)", flush=True)
    qid = light["_qid"].to_numpy()
    qtab = light.groupby("_qid", sort=False).agg(molecule_id=("molecule_id", "first"), _pop=("_pop", "first"),
                                                _mode=("_mode", "first"), _fold=("_fold", "first"))
    for name, target in (("qw_mix", ltr.TARGET_MIX), ("qw_e", rho_target(args.rho_e))):
        qtab[name] = pd.Series(ltr.mixture_weights(light, target)).groupby(qid).first().reindex(qtab.index)
    win0 = bg.select_blocks(light, s1, "_qid")
    del light
    wrows = np.sort(win0["_row"].to_numpy())
    cols = list(dict.fromkeys(bg.INPUT_COLUMNS + [c for c in bg.PROVENANCE_FEATURES + bg.PROV_NAN_SRC
                                                  + ["cos_max_frank", "co_named"] if c in names]))
    g = io.read_rows(path, wrows, cols).rename_axis("_frow").reset_index()
    s_g = s1[wrows]
    win = bg.select_blocks(g, s_g, "_qid")
    a = pd.Series(win0["_wrank"].to_numpy(), index=win0["_row"].to_numpy()).sort_index()
    b = pd.Series(win["_wrank"].to_numpy(), index=g["_frow"].to_numpy()[win["_row"].to_numpy()]).sort_index()
    assert a.index.equals(b.index) and np.array_equal(a.to_numpy(), b.to_numpy()), "окно подкадра ≠ окну кадра"
    n_guard = int(win.attrs.get("n_lib_guard", 0))
    del win0
    peaks = bc_peaks(q)
    has_mh = bg.has_mh_map(q)
    e_mols = sorted(set(q.loc[q[io.C_LIB].astype(str).eq("enveda-180").to_numpy(), io.C_MOL]))
    sel = win.loc[win["_sel"].to_numpy(), "_row"].to_numpy()
    e_eff = (bg.electron_effect(g.iloc[sel][["molecule_id", "cand_smiles"]], peaks, e_mols[:E_SHIFT_N])
             if args.e_shift != "off" and e_mols else None)
    e_shift = args.e_shift == "on" or (args.e_shift == "auto" and e_eff is not None and e_eff > E_SHIFT_MAX)
    if e_shift:
        peaks = bg.shift_electron(peaks, e_mols)
    print(f"  масса электрона: статус меняется у {e_eff if e_eff is None else f'{e_eff:.4f}'} пар (пик, член) "
          f"{min(len(e_mols), E_SHIFT_N)} запросов E → сдвиг пиков E: {e_shift}", flush=True)
    rows = bg.core_features(g, s_g, peaks, "_qid", has_mh, n_jobs=args.jobs, win=win, strict=True)
    rows = pd.concat([rows, bg.provenance_features(rows, g)], axis=1)
    rows.attrs = {}
    rows["_frow"] = g["_frow"].to_numpy()[rows["_row"].to_numpy()]     # строка ltr/<tag>/train.parquet
    strata = msg_strata(q, *msg, libs=args.msg_libs)
    qtab["_msg"] = qtab["molecule_id"].map(strata).fillna("NA")
    qtab["w_msg"] = qtab["_msg"].map(MSG_W).astype(np.float64)
    qtab["has_mh"] = qtab["molecule_id"].map(has_mh).fillna(0).astype(np.int8)
    nb = rows.groupby("_q", sort=False)["_blk"].transform("nunique").to_numpy(np.float64)
    for c in ("qw_mix", "qw_e", "w_msg"):
        rows[c] = rows["_q"].map(qtab[c]).to_numpy(np.float64)
    rows["_msg"] = rows["_q"].map(qtab["_msg"]).to_numpy()
    rows["w_mix"], rows["w_e"] = rows["qw_mix"] / nb, rows["qw_e"] / nb
    build_id = bc_build_id(rows)
    rows.to_parquet(_dst(dst / "train_rows.parquet"))
    win.attrs = {}
    win.to_parquet(_dst(dst / "train_win.parquet"))
    qtab.rename_axis("_q").reset_index().to_parquet(_dst(dst / "train_qtab.parquet"))
    blk = rows.groupby("_blk")
    lead_lab = rows.loc[rows["is_lead"].to_numpy() == 1].set_index("_blk")["label"]
    has_pos = blk["label"].max()
    iso = (has_pos > 0) & (lead_lab.reindex(has_pos.index).fillna(0) == 0)
    mode_of = blk["_mode"].first()
    info = {"queries_src": q_src, "n_queries": int(len(qtab)), "n_rows": int(len(rows)),
            "n_blocks": int(rows["_blk"].nunique()), "n_query_bc": int(rows["_q"].nunique()),
            "iso_pos_blocks": {str(m): int(iso[mode_of == m].sum()) for m in sorted(mode_of.unique())},
            "lib_guard_blocks": n_guard, "e_shift": bool(e_shift), "e_effect": e_eff, "rho_e": args.rho_e,
            "msg": {str(k): int(v) for k, v in qtab["_msg"].value_counts().items()},
            "msg_in_spec": ("S0b" if msg[1] is not None and _has_row_id(q) else "libs" if msg[0] is not None
                            else None), "splits": splits, "build_id": build_id, "seconds": round(time.time() - t0)}
    print(f"  train BC: {info['n_rows']} строк, {info['n_blocks']} блоков у {info['n_query_bc']} из {info['n_queries']} "
          f"запросов; ISO-позитивных блоков {info['iso_pos_blocks']}, гард {n_guard}; MSG {info['msg']} "
          f"(IN-SPEC по {info['msg_in_spec']}); сборка {build_id} ({info['seconds']}s)", flush=True)
    return info


def no_annotation(pmid_log, co_named) -> np.ndarray:
    """Страт «у ответа нет аннотаций» (§6.2): у позитива нет публикаций (pmid_log = 0) и названия в COCONUT
    (co_named ≠ 1; вне COCONUT — NaN, тоже без названия). Правило восстановлено по описанию аудита (n = 163)."""
    return (np.nan_to_num(np.asarray(pmid_log, np.float64)) <= 0) & (np.nan_to_num(np.asarray(co_named, np.float64)) < 1)


def mol_strata(f: pd.DataFrame, score: np.ndarray, win: pd.DataFrame, answers: dict, has_mh: dict, nomh: set,
               msg_of: pd.Series) -> pd.DataFrame:
    """Молекулы сплита (все ответы): rr0 (ltr.evaluate_scores по скору A4R), found / in_win (ответ среди кандидатов /
    в окне топ-60), аннотации ответа и страт no_annot, lib_max (максимум cos_max окна), has_mh, nomh, msg."""
    mol = pd.DataFrame(index=pd.Index(list(answers), name="molecule_id"))
    mol["rr0"] = pd.Series(ltr.evaluate_scores(f, score, answers)).reindex(mol.index).fillna(0.0).to_numpy()
    pos = f.loc[f["label"].to_numpy() == 1]
    g = pos.groupby("molecule_id")
    mol["found"] = mol.index.isin(pos["molecule_id"])
    for c in ("pmid_log", "co_named"):
        mol[f"ans_{c}"] = g[c].max().reindex(mol.index).to_numpy(np.float64) if c in f.columns else np.nan
    mol["no_annot"] = mol["found"].to_numpy() & no_annotation(mol["ans_pmid_log"], mol["ans_co_named"])
    mol["in_win"] = mol.index.isin(win.loc[win["label"].to_numpy() == 1, "molecule_id"])
    mol["lib_max"] = win.groupby("molecule_id")["_cos_max"].max().reindex(mol.index).to_numpy(np.float64)
    mol["has_mh"] = [int(has_mh.get(m, 0)) for m in mol.index]
    mol["nomh"] = mol.index.isin(nomh)
    mol["msg"] = msg_of.reindex(mol.index).fillna("NA").to_numpy()
    return mol.reset_index()


def bc_eval_set(f: pd.DataFrame, score: np.ndarray, answers: dict, peaks: dict, has_mh: dict, nomh: set,
                msg_of: pd.Series, n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Строки BC одного сплит × режим (скор — весь ансамбль A4R, qcol = molecule_id — как в ноутбуке), окно топ-60
    и таблица молекул."""
    win = bg.select_blocks(f, score, "molecule_id")
    rows = bg.core_features(f, score, peaks, "molecule_id", has_mh, n_jobs=n_jobs, win=win, strict=True)
    rows = pd.concat([rows, bg.provenance_features(rows, f)], axis=1)
    rows.attrs, win.attrs = {}, {}
    return rows, win, mol_strata(f, score, win, answers, has_mh, nomh, msg_of)


def bc_build_eval(art, args, models, feats, e_shift: bool, msg, dst) -> list[dict]:
    out = []
    for s in args.splits:
        sp = validation.Split.load(art / "splits", s)
        peaks, has_mh = bc_peaks(sp.queries, e_shift), bg.has_mh_map(sp.queries)
        nomh, msg_of = nomh_molecules(sp.queries), msg_strata(sp.queries, *msg, libs=args.msg_libs)
        todo = [(m, art / "ltr" / args.tag / f"eval_{s}_{m}.parquet") for m in args.modes]
        if args.bb_tag:
            p = art / "ltr" / args.bb_tag / f"eval_{s}_bb.parquet"
            if p.exists():
                todo.append(("bb", p))
            else:
                print(f"  {s}: нет {p} — режим bb пропущен", flush=True)
        for mode, p in todo:
            t0 = time.time()
            f = pd.read_parquet(p)
            if not len(f):
                print(f"  eval {s}/{mode}: пустой кадр — пропущен", flush=True)
                continue
            rows, win, mol = bc_eval_set(f, score_model(models, feats, f), sp.answers, peaks, has_mh, nomh, msg_of,
                                         args.jobs)
            info = {}
            if mode == "bb":   # молекулы, где bb не убрал сигнатуру провенанса (ответ без других изомеров train)
                if {"pubchem_only", "is_lit"} <= set(f.columns):
                    sig = bb_signature(f)
                    mol["bb_sig_unique"] = mol["molecule_id"].isin(sig.index[sig.to_numpy(bool)]).astype(np.int8)
                    info["bb_sig_share"] = float(mol.loc[mol["found"].to_numpy(bool), "bb_sig_unique"].mean()) \
                        if mol["found"].any() else None
                else:
                    print(f"  eval {s}/bb: нет pubchem_only / is_lit — сигнатура провенанса не проверена", flush=True)
            stem = f"eval_{s}_{mode}"
            rows.to_parquet(_dst(dst / f"{stem}_rows.parquet"))
            win.to_parquet(_dst(dst / f"{stem}_win.parquet"))
            mol.to_parquet(_dst(dst / f"{stem}_mol.parquet"))
            out.append({"split": s, "mode": mode, "src": str(p), "n_mol": int(len(mol)), "n_rows": int(len(rows)),
                        "n_blocks": int(rows["_blk"].nunique()), "mrr0": float(mol["rr0"].mean()), **info})
            print(f"  eval {s}/{mode}: {len(mol)} молекул, строк BC {len(rows)}, MRR A4R {mol['rr0'].mean():.4f}, "
                  f"нет аннотаций {int(mol['no_annot'].sum())}"
                  + (f", сигнатура провенанса у {info['bb_sig_share']:.1%} найденных" if info.get("bb_sig_share") is not None
                     else "") + f" ({time.time() - t0:.0f}s)", flush=True)
    return out


def cmd_bc_build(args):
    """bc-build (§2, §7): строки BC обучения (OOF A4R) и валидации (весь ансамбль A4R) → artifacts/bc/<out-tag>/."""
    art = config.artifacts_dir()
    src, dst = art / "ltr" / args.tag, art / BC_DIR / args.out_tag
    dst.mkdir(parents=True, exist_ok=True)
    models, feats, _ = load_model(art, args.base)
    msg = load_msg(art, args.msg_keys, args.msg_spec)
    if msg[0] is None:
        print("  MSG: msg_keys.parquet не найден — страт NA (вес 1); bc-train --kind sim без него откажет "
              "(--allow-no-msg)", flush=True)
    elif msg[1] is None:
        print("  MSG: нет msg_spec_rows.parquet (S0b) — IN-SPEC по библиотекам MSG_LIBS; bc-train --kind sim откажет "
              "(--allow-msg-libs)", flush=True)
    mp = dst / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    if meta and meta.get("bg_version") != bg.BG_VERSION:
        meta = {}
    meta.update(bg_version=bg.BG_VERSION, base=args.base, tag=args.tag, bb_tag=args.bb_tag,
                msg_libs=list(args.msg_libs), msg_w=MSG_W)
    if not args.skip_train:
        meta["train"] = bc_build_train(art, args, src, dst, models, feats, msg)
    if args.e_shift == "auto":
        e_shift = bool(meta.get("train", {}).get("e_shift", False))
    else:
        e_shift = args.e_shift == "on"
    if not args.skip_eval:
        sets = bc_build_eval(art, args, models, feats, e_shift, msg, dst)
        old = [e for e in meta.get("eval_sets", []) if (e["split"], e["mode"]) not in {(x["split"], x["mode"]) for x in sets}]
        meta["eval_sets"], meta["eval_e_shift"] = old + sets, e_shift
    _write_text(mp, json.dumps(_py(meta), indent=1))


def bb_check(f: pd.DataFrame) -> dict:
    """Режим bb: у всех кандидатов блока формулы ответа нет спектров в библиотеке (has_train = 0; иначе маска не
    сработала — n_iso_with_spectra > 0) и доля молекул, где ответ — единственный в блоке с pubchem_only = 1 и
    is_lit = 0 (сигнатура утечки enveda_b, features.py)."""
    if not len(f) or not f["label"].any():
        return {"n_mol": 0, "n_iso_with_spectra": 0, "answer_unique_signature": None}
    pos = f.loc[f["label"] == 1, ["molecule_id", "_form"]].drop_duplicates()
    g = f.merge(pos, on=["molecule_id", "_form"]).groupby("molecule_id")
    uniq = bb_signature(f)
    return {"n_mol": int(pos["molecule_id"].nunique()), "n_iso_with_spectra": int((g["has_train"].max() > 0).sum()),
            "block_med": float(g.size().median()), "answer_unique_signature": float(uniq.mean())}


def bb_signature(f: pd.DataFrame) -> pd.Series:
    """По молекулам с найденным ответом: ответ — единственный член блока своей формулы с pubchem_only = 1 и is_lit = 0
    (сигнатура утечки enveda_b). В bb она остаётся там, где у ответа нет других изомеров train вне COCONUT и
    литературного слоя: такие молекулы bb не чисты (bc-eval считает enveda_bb и тест провенанса и без них)."""
    pos = f.loc[f["label"] == 1, ["molecule_id", "_form"]].drop_duplicates()
    blk = f.merge(pos, on=["molecule_id", "_form"])
    sig = (blk["pubchem_only"] == 1) & (blk["is_lit"] == 0)
    n_sig = sig.groupby(blk["molecule_id"]).sum()
    lab = blk["label"] == 1
    ans_sig = sig[lab].groupby(blk.loc[lab, "molecule_id"]).any()
    return ((n_sig.reindex(ans_sig.index) == 1) & ans_sig).rename("bb_sig_unique")


# ---------------- bc-train ----------------

def _model_path(art, x: str) -> Path:
    p = Path(x)
    return p if p.suffix == ".json" else art / "models" / f"{x}.json"


def _wgain(r: pd.DataFrame, qw: pd.Series | None) -> float:
    w = np.ones(len(r)) if qw is None else qw.reindex(r["_q"]).fillna(0).to_numpy()
    return float((w * (r["rr1"] - r["rr0"])).sum() / max(w.sum(), 1e-12))


# ---------------- эмуляция L1 (apply_ours) на окнах select_blocks ----------------

L1_COLS = ["_q", "rr0", "rr1", "top1", "swaps", "top1_gate", "swaps_gate", "tie_rollback"]


def l1_rollback(ids, s, o) -> bool:
    """Откат молекулы в apply_ours: скоры переставляются между слотами окна (кандидат o[i] получает скор места i) и
    порядок rank_top (скор ↓, затем строка) сверяется с порядком гейта; при ничьих скоров на слотах обмена они
    расходятся — apply_ours оставляет порядок A4R (bc_error). True — откат."""
    o = np.asarray(o, np.int64)
    new = np.empty(len(o))
    new[o] = np.asarray(s, np.float64)
    return not np.array_equal(np.lexsort((np.asarray(ids), -new)), o)


def l1_cache(win: pd.DataFrame, k: int = 25) -> list:
    """Окна запросов для simulate_l1 — один раз на сетку: (запрос, позиции строк окна, ids, формулы, метки, lib,
    скоры A4R, rr до гейта). Порядок окна — как у blockgate._sim_cache (кадр select_blocks)."""
    rid, forms = win["_row"].to_numpy(), win["_form"].to_numpy()
    lab, cos, s = win["label"].to_numpy(), win["_cos_max"].to_numpy(np.float64), win["_s"].to_numpy(np.float64)
    out = []
    for q, ix in win.groupby("_q", sort=False).indices.items():
        ix = np.sort(ix)
        ids = rid[ix]
        r0 = np.flatnonzero(lab[ix][:k] > 0)
        out.append((q, ix, ids, forms[ix].tolist(), lab[ix], dict(zip(ids.tolist(), cos[ix].tolist())), s[ix],
                    1.0 / (r0[0] + 1) if len(r0) else 0.0))
    return out


def simulate_l1(win: pd.DataFrame | None, p, delta: float, tau: float, *, lead_pos_max: int | None = bg.L1_LEAD_POS,
                k: int = 25, cache: list | None = None, ties: bool = True, places: np.ndarray | None = None) -> pd.DataFrame:
    """Эмуляция L1 как в apply_ours: blockgate.gate на окне + откат молекулы при ничьих скоров (l1_rollback; ties=False —
    без отката, ≡ blockgate.simulate). → по запросам rr0, rr1, top1 / swaps (применённые), top1_gate / swaps_gate
    (решения гейта до отката — их считает предохранитель на прогон apply_ours), tie_rollback.
    places (длины win, места до гейта) — заполняется новым местом каждой строки окна."""
    pmap = p.to_dict() if isinstance(p, pd.Series) else p
    out = []
    for q, ix, ids, forms, lab, lib, s, rr0 in (cache if cache is not None else l1_cache(win, k)):
        o, a = bg.gate(ids.tolist(), forms, pmap, delta=delta, tau=tau, lib=lib, lead_pos_max=lead_pos_max)
        rb = bool(ties and o != list(range(len(o))) and l1_rollback(ids, s, o))
        if rb:
            o = list(range(len(o)))
        if places is not None:
            places[ix[np.asarray(o, np.int64)]] = np.arange(1, len(o) + 1)
        r1 = np.flatnonzero(lab[o][:k] > 0)
        out.append((q, rr0, 1.0 / (r1[0] + 1) if len(r1) else 0.0, 0 if rb else a["bc_changed_top1"],
                    0 if rb else a["bc_changed"], a["bc_changed_top1"], a["bc_changed"], int(rb)))
    return pd.DataFrame(out, columns=L1_COLS)


def select_thresholds_l1(win: pd.DataFrame, p: pd.Series, qweight: pd.Series | None = None, deltas=bg.DELTA_GRID,
                         taus=bg.TAU_GRID, frac: float = 0.8, lead_pos_max: int | None = bg.L1_LEAD_POS,
                         ties: bool = True) -> tuple[float, float, pd.DataFrame]:
    """blockgate.select_thresholds на эмуляции L1 (simulate_l1: откат молекулы при ничьих скоров, как apply_ours) —
    то же правило: самая осторожная точка сетки (меньше обменов; при равенстве — больше δ, τ) с ≥ frac максимального
    взвешенного ΔRR. На окнах без ничьих совпадает с blockgate.select_thresholds (тест). Таблица — ещё top1_gate_rate
    (доля решений гейта со сменой топ-1 до отката) и tie_rollback."""
    cache, pmap = l1_cache(win), p.to_dict()
    tab = []
    for d in deltas:
        for t in taus:
            r = simulate_l1(None, pmap, d, t, lead_pos_max=lead_pos_max, cache=cache, ties=ties)
            w = np.ones(len(r)) if qweight is None else qweight.reindex(r["_q"]).fillna(0).to_numpy()
            fix = int(((r.rr0 < 1) & (r.rr1 == 1)).sum())
            brk = int(((r.rr0 == 1) & (r.rr1 < 1)).sum())
            tab.append({"delta": d, "tau": t, "gain": float((w * (r.rr1 - r.rr0)).sum() / max(w.sum(), 1e-12)),
                        "swaps": int(r.swaps.sum()), "top1_rate": float(r.top1.mean()) if len(r) else 0.0,
                        "fix": fix, "brk": brk, "precision": fix / (fix + brk) if fix + brk else np.nan,
                        "top1_gate_rate": float(r.top1_gate.mean()) if len(r) else 0.0,
                        "tie_rollback": int(r.tie_rollback.sum())})
    tab = pd.DataFrame(tab)
    best = tab["gain"].max()
    ok = tab[tab["gain"] >= frac * best] if best > 0 else tab.iloc[0:0]
    if not len(ok):   # прироста нет — самая осторожная точка сетки (гейт почти выключен)
        return float(max(deltas)), float(max(taus)), tab
    pick = ok.sort_values(["swaps", "delta", "tau"], ascending=[True, False, False]).iloc[0]
    return float(pick["delta"]), float(pick["tau"]), tab


def oof_select(win: pd.DataFrame, rows: pd.DataFrame, raw, w, qw: pd.Series, lead_pos_max, l1: bool = True) -> dict:
    """δ/τ по OOF (§4, §6.3): кросс-фитная изотоника (без оптимизма in-sample) → выбор порогов (≥ 80% максимума
    взвешенного ΔRR, самая осторожная точка) → прирост, top-1, починки/поломки в выбранной точке. l1 — эмуляция
    apply_ours с откатом при ничьих скоров (select_thresholds_l1); False — L2/L3 (порядки, без перестановки скоров)."""
    p_cf = bg.crossfit_isotonic(raw, rows["label"].to_numpy(np.float64), rows["_fold"].to_numpy(), w)
    sel = select_thresholds_l1 if l1 else bg.select_thresholds
    d, t, tab = sel(win, pd.Series(p_cf, index=rows["_row"].to_numpy()), qw, lead_pos_max=lead_pos_max)
    pick = tab[(tab["delta"] == d) & (tab["tau"] == t)].iloc[0]
    return {"p_cf": p_cf, "delta": d, "tau": t, "tab": tab, "gain": float(pick["gain"]), "fix": int(pick["fix"]),
            "brk": int(pick["brk"]), "precision": pick["precision"], "top1_rate": float(pick["top1_rate"]),
            "swaps": int(pick["swaps"]), "gain_max": float(tab["gain"].max()),
            "tie_rollback": int(pick.get("tie_rollback", 0))}


def _summary(c: dict) -> dict:
    return {k: c[k] for k in ("delta", "tau", "gain", "gain_max", "fix", "brk", "precision", "top1_rate", "swaps",
                              "tie_rollback")}


def booster_folds(rows: pd.DataFrame, seeds) -> list[int]:
    """Фолд проверки каждого бустера train_bc (сиды снаружи, фолды по возрастанию внутри)."""
    ks = sorted(set(rows["_fold"].tolist()))
    return [k for _ in seeds for k in ks]


def seed_gains(m: bg.BCModel, rows: pd.DataFrame, win: pd.DataFrame, w, qw, delta, tau, lead_pos_max) -> list[float]:
    """OOF ΔRR каждого сида отдельно в выбранной точке δ/τ (разброс между сидами → запасная модель, §4)."""
    X = bg.feature_matrix(rows, m.features)
    y, fold = rows["label"].to_numpy(np.float64), rows["_fold"].to_numpy()
    folds, nf = m.meta["booster_folds"], len(set(m.meta["booster_folds"]))
    cache, out = l1_cache(win), []
    for i in range(len(m.meta["seeds"])):
        raw = np.zeros(len(rows))
        for b, k in zip(m.boosters[i * nf:(i + 1) * nf], folds[i * nf:(i + 1) * nf]):
            r = fold == k
            raw[r] = b.predict(X[r], num_iteration=b.best_iteration or None)
        p = bg.crossfit_isotonic(raw, y, fold, w)
        out.append(_wgain(simulate_l1(None, pd.Series(p, index=rows["_row"].to_numpy()).to_dict(), delta, tau,
                                      lead_pos_max=lead_pos_max, cache=cache), qw))
    return out


def choose_core(cands: list[dict], frac: float = NANBLIND_FRAC) -> dict:
    """Выбор BC-core по OOF (§6.3): внутри набора признаков — ρ_E с большим приростом; NaN-слепой набор (NaN члена
    не указывает на has_train / in_coconut) — если даёт ≥ frac прироста полного, иначе полный."""
    best: dict = {}
    for c in cands:
        if c["fs"] not in best or c["gain"] > best[c["fs"]]["gain"]:
            best[c["fs"]] = c
    if "nanblind" in best and "core" in best:
        return best["nanblind"] if best["nanblind"]["gain"] >= frac * max(best["core"]["gain"], 0.0) else best["core"]
    return next(iter(best.values()))


def overlap_share(r_main: pd.DataFrame, r_other: pd.DataFrame, qw: pd.Series | None = None) -> float | None:
    """Доля взвешенного прироста модели там, где выигрывает и другая (модель «только провенанс», §2.4)."""
    a = r_main.set_index("_q")
    d = a["rr1"] - a["rr0"]
    o = r_other.set_index("_q").reindex(a.index)
    win_o = (o["rr1"] - o["rr0"]).fillna(0).to_numpy() > 0
    w = np.ones(len(a)) if qw is None else qw.reindex(a.index).fillna(0).to_numpy()
    tot = float((w * d).sum())
    return float((w * d)[win_o].sum() / tot) if tot > 0 else None


def bc_train_core(rows: pd.DataFrame, win: pd.DataFrame, qtab: pd.DataFrame, args, params: dict,
                  verbose: bool = True) -> dict:
    """BC-core (§4): LightGBM binary (4 фолда × сиды, монотонность, изотоника на OOF) на наборах признаков
    args.features × весах args.rho_e, выбор по OOF (choose_core); conditional logit как запасная модель (разброс сидов
    > половины среднего прироста или clogit выше на OOF); модель «только провенанс» (тест §2.4) с теми же весами.
    δ/τ — только на OOF train (L1: лидеры на местах 1–3). Оценка на OOF — всегда по смеси TARGET_MIX."""
    qw = qtab["qw_mix"]
    lead = bg.L1_LEAD_POS
    fsets = {"core": bg.CORE_FEATURES, "nanblind": bg.CORE_FEATURES_NANBLIND}
    seeds = tuple(args.seeds)
    cands = []
    for fs in args.features:
        for rho in args.rho_e:
            w = rows[{"mix": "w_mix", "e": "w_e"}[rho]].to_numpy(np.float64)
            m, raw = bg.train_bc(rows, fsets[fs], w, kind="core", seeds=seeds, params=params, n_rounds=args.rounds,
                                 verbose=verbose)
            m.meta["booster_folds"] = booster_folds(rows, seeds)
            c = {"name": f"lgb:{fs}:{rho}", "fs": fs, "rho": rho, "model": m, "raw": raw, "w": w,
                 **oof_select(win, rows, raw, w, qw, lead)}
            cands.append(c)
            print(f"  {c['name']}: OOF ΔRR {c['gain']:+.5f} (макс {c['gain_max']:+.5f}) при δ {c['delta']} τ {c['tau']}, "
                  f"починок {c['fix']} / поломок {c['brk']}, смена топ-1 {c['top1_rate']:.3f}", flush=True)
    pick = choose_core(cands)
    sg = seed_gains(pick["model"], rows, win, pick["w"], qw, pick["delta"], pick["tau"], lead)
    mean_g, spread = float(np.mean(sg)), float(np.std(sg, ddof=1)) if len(sg) > 1 else 0.0
    final, sel, kind = pick["model"], pick, "lgb"
    cl = None
    if not args.no_clogit:
        cfeats = bg.CLOGIT_FEATURES if pick["fs"] == "core" else bg.CLOGIT_FEATURES_NANBLIND
        mc, raw_c = bg.train_clogit(rows, cfeats, pick["w"])
        cl = {"model": mc, "raw": raw_c, **oof_select(win, rows, raw_c, pick["w"], qw, lead)}
        use = cl["gain"] > pick["gain"] or (mean_g > 0 and spread > 0.5 * mean_g)
        print(f"  clogit: OOF ΔRR {cl['gain']:+.5f}; разброс сидов LGB {spread:.5f} при среднем {mean_g:+.5f} → "
              f"{'clogit' if use else 'LightGBM'}", flush=True)
        if use:
            final, sel, kind = mc, cl, "clogit"
    raw_f = sel["raw"]
    prov = None
    if not args.no_prov:
        mp, raw_p = bg.train_bc(rows, bg.PROV_ONLY_FEATURES, pick["w"], kind="core", seeds=seeds, params=params,
                                n_rounds=args.rounds, verbose=False)
        mp.meta["booster_folds"] = booster_folds(rows, seeds)
        sp_ = oof_select(win, rows, raw_p, pick["w"], qw, lead)
        cache = l1_cache(win)
        idx = rows["_row"].to_numpy()
        r_main = simulate_l1(None, pd.Series(sel["p_cf"], index=idx).to_dict(), sel["delta"], sel["tau"],
                             lead_pos_max=lead, cache=cache)
        r_prov = simulate_l1(None, pd.Series(sp_["p_cf"], index=idx).to_dict(), sp_["delta"], sp_["tau"],
                             lead_pos_max=lead, cache=cache)
        ov = overlap_share(r_main, r_prov, qw)
        mp.meta.update(bc="prov", delta=sp_["delta"], tau=sp_["tau"], oof=_py(_summary(sp_)), overlap_oof=ov,
                       features_set="prov_only", rho_e=pick["rho"])
        prov = {"model": mp, "summary": _summary(sp_), "overlap": ov}
        print(f"  только провенанс: OOF ΔRR {sp_['gain']:+.5f}; доля прироста BC там, где выигрывает и она: "
              f"{'—' if ov is None else f'{ov:.2f}'}", flush=True)
    final.meta.update(
        bc="core", delta=sel["delta"], tau=sel["tau"], top1_rate_oof=sel["top1_rate"], oof=_summary(sel),
        model_kind=kind, features_set=pick["fs"], rho_e=pick["rho"], seed_gains=sg, seed_spread=spread,
        candidates=[{"name": c["name"], **_summary(c)} for c in cands],
        clogit=None if cl is None else _summary(cl), prov=None if prov is None else {**prov["summary"],
                                                                                    "overlap": prov["overlap"]},
        thresholds=sel["tab"].to_dict("records"))
    if kind == "lgb":
        final.meta.setdefault("booster_folds", booster_folds(rows, seeds))
    final.meta = _py(final.meta)
    if prov is not None:
        prov["model"].meta = _py(prov["model"].meta)
    p = (np.interp(raw_f, final.iso_x, final.iso_y) if final.iso_x is not None and len(final.iso_x) else raw_f)
    oof = rows[["_row", "_frow", "_q", "molecule_id", "cand_smiles", "_blk", "_fold", "label", "is_lead",
                "has_mh"]].assign(raw=raw_f, p=p, p_cf=sel["p_cf"])
    return {"model": final, "prov": None if prov is None else prov["model"], "oof": oof}


def core_oof_map(rows: pd.DataFrame, core_oof: pd.DataFrame, col: str) -> np.ndarray:
    """OOF BC-core по строкам BC: join по _frow (строка ltr/<tag>/train.parquet, не позиция подкадра bc-build)."""
    if "_frow" not in core_oof.columns:
        raise ValueError("oof BC-core без _frow (старый bc-train) — переобучить BC-core")
    v = rows["_frow"].map(core_oof.set_index("_frow")[col])
    if v.isna().any():
        raise ValueError(f"нет OOF {col} BC-core у {int(v.isna().sum())} строк BC (oof_<core>.parquet от другого bc-build?)")
    return v.to_numpy(np.float64)


def bc_sim_msg_check(strata: pd.Series, msg_in_spec: str | None, args) -> None:
    """§2.2: вес страта MSG в BC-sim — защита от запоминания спектров GLACIER (IN-SPEC — вес 0). Без списка MSG (все
    запросы NA: msg_keys.parquet не дошёл до art/external) или без S0b (IN-SPEC по библиотекам — приближение) BC-sim
    не обучается, пока это не разрешено явно (--allow-no-msg / --allow-msg-libs)."""
    if (strata == "NA").all() and not args.allow_no_msg:
        raise ValueError("BC-sim: страт MSG у всех запросов NA (нет msg_keys.parquet в art/external при bc-build) — "
                         "IN-SPEC вошли бы с весом 1; пересобрать bc-build со списком MSG или --allow-no-msg")
    if msg_in_spec == "libs" and not args.allow_msg_libs:
        raise ValueError("BC-sim: IN-SPEC без S0b (по библиотекам MSG_LIBS) — нужен msg_spec_rows.parquet при bc-build "
                         "(и train_queries с row_id) или --allow-msg-libs")


def bc_train_sim(rows: pd.DataFrame, win: pd.DataFrame, qtab: pd.DataFrame, core_oof: pd.DataFrame,
                 core_meta: dict, gl: pd.DataFrame, args, params: dict, verbose: bool = True,
                 msg_in_spec: str | None = None) -> dict:
    """BC-sim (§2.2, §4): запросы с [M+H]+ и хотя бы одним скором GL; вход стекинга — OOF p_core (фолд-модели BC-core
    с valid_fold = _fold, изотоника модели); dropout покрытия GL как на тесте; вес строки — вес BC-core × вес страта
    MSG (OUT 1, IN-STRUCT 0.25, IN-SPEC 0); δ/τ по OOF на окнах этих запросов (L2/L3: без ограничения места лидера).
    msg_in_spec — как bc-build определил IN-SPEC (S0b / libs / None): bc_sim_msg_check."""
    pc = core_oof_map(rows, core_oof, "p")
    need = {"molecule_id", "cand_smiles", args.gl_col}
    if need - set(gl.columns):
        raise ValueError(f"в скорах GL нет колонок {sorted(need - set(gl.columns))}")
    gl = gl.dropna(subset=[args.gl_col])
    gld = {str(m): dict(zip(g["cand_smiles"], g[args.gl_col])) for m, g in gl.groupby("molecule_id")}
    glv = bg.gl_lookup(rows, gld, "cand_smiles")
    cov_q = pd.Series(np.isfinite(glv)).groupby(rows["_q"].to_numpy()).any()
    sub = (rows["has_mh"].to_numpy() == 1) & rows["_q"].map(cov_q).fillna(False).to_numpy(bool)
    if not sub.any():
        raise ValueError("BC-sim: нет запросов с [M+H]+ и скорами GL")
    bc_sim_msg_check(qtab.loc[sorted(set(rows.loc[sub, "_q"])), "_msg"], msg_in_spec, args)
    rs = rows[sub].reset_index(drop=True)
    gd = bg.coverage_dropout(glv[sub], rs["_blk"].to_numpy(), seed=args.dropout_seed, p_block=args.block_dropout,
                             p_member=args.member_dropout)
    X = pd.concat([rs[["_row", "_frow", "_q", "_blk", "_fold", "label"]],
                   bg.sim_features(rs, pc[sub], gd)], axis=1)
    rho = core_meta.get("rho_e", "mix")
    w = rs[{"mix": "w_mix", "e": "w_e"}[rho]].to_numpy(np.float64) * rs["w_msg"].to_numpy(np.float64)
    m, raw = bg.train_bc(X, bg.SIM_FEATURES, w, kind="sim", seeds=tuple(args.seeds), params=params,
                         n_rounds=args.rounds, verbose=verbose)
    m.meta["booster_folds"] = booster_folds(X, tuple(args.seeds))
    qs = set(rs["_q"])
    win_s = win[win["_q"].isin(qs).to_numpy()]
    qw = (qtab["qw_mix"] * qtab["w_msg"]).loc[sorted(qs)]
    sel = oof_select(win_s, X, raw, w, qw, None, l1=False)
    core_cf = core_oof_map(rows, core_oof, "p_cf")[sub]
    r_core = bg.simulate(win_s, pd.Series(core_cf, index=rs["_row"].to_numpy()), core_meta["delta"], core_meta["tau"],
                         lead_pos_max=None)
    g_core = _wgain(r_core, qw)
    strata = qtab.loc[sorted(qs), "_msg"].value_counts()
    m.meta.update(_py(dict(
        bc="sim", delta=sel["delta"], tau=sel["tau"], top1_rate_oof=sel["top1_rate"], oof=_summary(sel),
        core_gain_oof_same_queries=g_core, n_queries=len(qs), msg=strata.to_dict(), msg_w=MSG_W,
        msg_in_spec=msg_in_spec, block_dropout=args.block_dropout, member_dropout=args.member_dropout, gl=str(args.gl),
        gl_col=args.gl_col, rho_e=rho, gl_cov_rows=float(np.isfinite(glv[sub]).mean()),
        thresholds=sel["tab"].to_dict("records"))))
    print(f"  BC-sim: {len(qs)} запросов ({strata.to_dict()}, IN-SPEC по {msg_in_spec}), OOF ΔRR {sel['gain']:+.5f} "
          f"при δ {sel['delta']} τ {sel['tau']}; BC-core на тех же запросах {g_core:+.5f}", flush=True)
    oof = X[["_row", "_frow", "_q", "_blk", "_fold", "label"]].assign(raw=raw, p_cf=sel["p_cf"])
    return {"model": m, "oof": oof}


def cmd_bc_train(args):
    """bc-train --kind core|sim (§4): модели BCC.json / BCS.json (+ BCC_prov.json), пороги δ/τ — только по OOF train."""
    art = config.artifacts_dir()
    bdir = art / BC_DIR / args.bc_tag
    meta = json.loads((bdir / "meta.json").read_text())
    if meta.get("bg_version") != bg.BG_VERSION:
        raise ValueError(f"строки BC версии {meta.get('bg_version')}, код {bg.BG_VERSION}: пересобрать bc-build")
    rows = pd.read_parquet(bdir / "train_rows.parquet")
    win = pd.read_parquet(bdir / "train_win.parquet")
    qtab = pd.read_parquet(bdir / "train_qtab.parquet").set_index("_q")
    params = json.loads(args.params) if args.params else {}
    params.setdefault("num_threads", args.threads)
    name = args.name or {"core": "BCC", "sim": "BCS"}[args.kind]
    (art / "models").mkdir(exist_ok=True)
    (art / "results").mkdir(exist_ok=True)
    t0 = time.time()
    tinfo = meta.get("train", {})
    build_id = tinfo.get("build_id")
    if build_id is None:
        raise ValueError(f"в {bdir}/meta.json нет подписи сборки строк обучения (bc-build без обучения или старый) — "
                         "пересобрать bc-build")
    base = {"bc_tag": args.bc_tag, "base": meta.get("base"), "tag": meta.get("tag"), "e_shift": tinfo.get("e_shift"),
            "n_rows": len(rows), "build_id": build_id}
    if args.kind == "core":
        res = bc_train_core(rows, win, qtab, args, params)
        res["model"].meta.update(_py(base))
        if res["prov"] is not None:
            res["prov"].meta.update(_py(base))
            res["prov"].save(_dst(art / "models" / f"{name}_prov.json"))
    else:
        if not args.gl:
            raise ValueError("bc-train --kind sim: нужны скоры GL обучающих запросов (--gl, этап bcsim)")
        core = bg.BCModel.load(_model_path(art, args.core))
        core_oof = pd.read_parquet(bdir / f"oof_{Path(args.core).stem}.parquet")
        got = {core.meta.get("build_id")} | (set(core_oof["_build"].astype(str)) if "_build" in core_oof.columns else {None})
        if got != {build_id}:
            raise ValueError(f"BC-core {Path(args.core).stem} и его OOF обучены на сборке {sorted(map(str, got))}, строки "
                             f"{bdir.name} — сборка {build_id}: bc-build пересобран после bc-train core — переобучить BC-core")
        res = bc_train_sim(rows, win, qtab, core_oof, core.meta, pd.read_parquet(args.gl), args, params,
                           msg_in_spec=tinfo.get("msg_in_spec"))
        res["model"].meta.update(_py({**base, "core": Path(args.core).stem}))
    res["model"].save(_dst(art / "models" / f"{name}.json"))
    res["oof"].assign(_build=build_id).to_parquet(_dst(bdir / f"oof_{name}.parquet"))
    mm = res["model"].meta
    _write_text(art / "results" / f"bc_train_{name}.json", json.dumps(_py(
        {k: v for k, v in mm.items() if k != "thresholds"} | {"seconds": round(time.time() - t0)}), indent=1))
    print(f"{name}: {res['model'].kind}, δ {mm['delta']} τ {mm['tau']}, OOF ΔRR {mm['oof']['gain']:+.5f}, "
          f"смена топ-1 {mm['top1_rate_oof']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    # W&B: OOF ΔRR и выбранные δ/τ (oof/*), кандидаты, сиды, clogit, «только провенанс»; сетка порогов — только в модели
    bc_wandb(args, f"{name}_train", bc_train_metrics({"model_kind": res["model"].kind, **mm,
                                                       "seconds": round(time.time() - t0)}), ["bc-train", args.kind])


# ---------------- bc-eval (M1) ----------------

def gate_window(win: pd.DataFrame, p, delta: float, tau: float, lead_pos_max: int | None = bg.L1_LEAD_POS,
                k: int = 25, ties: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """Эмуляция L1 на окнах select_blocks (simulate_l1: гейт + откат молекулы при ничьих скоров, как apply_ours) →
    (новое место каждой строки окна, по запросам L1_COLS: _q, rr0, rr1, top1, swaps, top1_gate, swaps_gate,
    tie_rollback)."""
    new = win["_wrank"].to_numpy(np.int64).copy()
    return new, simulate_l1(win, p, delta, tau, lead_pos_max=lead_pos_max, k=k, ties=ties, places=new)


def iso_mrr(rows: pd.DataFrame, p, n_boot: int = 1000, seed: int = 0) -> dict:
    """iso-MRR среди членов BC блоков с ответом: место ответа по p (ничьи — среднее 1/место по случайному разрыву)
    против случайного порядка (95% интервал случайного iso-MRR по перестановкам)."""
    d = pd.DataFrame({"b": rows["_blk"].to_numpy(), "y": rows["label"].to_numpy(), "p": np.asarray(p, np.float64)})
    d = d[d.groupby("b")["y"].transform("max") > 0]
    if not len(d):
        return {"n_blk": 0}
    pa = d["b"].map(d[d["y"] > 0].groupby("b")["p"].max()).to_numpy()
    b = d["b"].to_numpy()
    hi = pd.Series(d["p"].to_numpy() > pa).groupby(b).sum() + 1                  # первое место ответа при ничьих
    ties = pd.Series(d["p"].to_numpy() == pa).groupby(b).sum()
    nn = pd.Series(b).groupby(b).size().reindex(hi.index).to_numpy()
    rr = np.array([np.mean(1.0 / np.arange(h, h + t)) for h, t in zip(hi.to_numpy(), ties.reindex(hi.index).to_numpy())])
    rng = np.random.default_rng(seed)
    sims = np.array([(1.0 / (rng.integers(0, nn) + 1)).mean() for _ in range(n_boot)])
    lo, up = np.percentile(sims, [2.5, 97.5])
    val = float(rr.mean())
    return {"n_blk": int(len(nn)), "iso_mrr": val, "random": float(np.mean([np.sum(1.0 / np.arange(1, x + 1)) / x for x in nn])),
            "random_lo": float(lo), "random_hi": float(up), "in_random_ci": bool(lo <= val <= up)}


def ece(p, y, bins: int = 10) -> float | None:
    """Ожидаемая ошибка калибровки (равные бины p) — диагностика изотоники на валидации (§6.3)."""
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    if not len(p):
        return None
    b = np.minimum((p * bins).astype(int), bins - 1)
    t = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(n=("p", "size"), p=("p", "mean"), y=("y", "mean"))
    return float((t["n"] / len(p) * (t["y"] - t["p"]).abs()).sum())


def _boot(diff, n_boot: int = 1000, seed: int = 0) -> tuple[float | None, float | None, float | None]:
    """Среднее и 95% ДИ бутстрепа; пустая выборка — None (нет данных, а не нулевой эффект)."""
    d = np.asarray(diff, np.float64)
    if not len(d):
        return None, None, None
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def _ledger(art, name: str, path: Path) -> int:
    """Журнал конфигураций BC, показанных валидации (§6.3: не больше 4): подпись — модель без meta."""
    import hashlib
    d = json.loads(path.read_text())
    sig = hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "meta"}, sort_keys=True).encode()).hexdigest()[:16]
    lp = art / "results" / BC_LEDGER
    led = json.loads(lp.read_text()) if lp.exists() else []
    if sig not in {e["sig"] for e in led}:
        led.append({"model": name, "sig": sig, "time": time.strftime("%Y-%m-%d %H:%M")})
        _write_text(lp, json.dumps(led, indent=1))
    return len({e["sig"] for e in led})


def bc_eval_scenario(rows, win, mol, core: bg.BCModel, prov: bg.BCModel | None, ed, n_boot: int = 1000) -> dict:
    """M1 одного сплит × режим: эмуляция L1 (гейт BC-core на окне A4R с откатом при ничьих скоров, как apply_ours)
    против A4R; rr по всем молекулам сплита (вне окна — без изменений), переходы классов error_decomp (ISO→R1 —
    починки, R1→ISO — поломки), ECE. Режим bb с флагом bb_sig_unique — ещё iso-MRR на чистых молекулах (флаг 0)."""
    idx = rows["_row"].to_numpy()
    p = core.predict(rows)
    new, r = gate_window(win, pd.Series(p, index=idx), core.meta["delta"], core.meta["tau"])
    m = mol.set_index("molecule_id")
    chk = m["rr0"].reindex(r["_q"]).to_numpy()
    assert np.allclose(chk, r["rr0"].to_numpy(), atol=1e-12), "rr окна ≠ ltr.evaluate_scores (порядок/ничьи)"
    rr0 = m["rr0"].copy()
    rr1 = rr0.copy()
    rr1.loc[r["_q"].to_numpy()] = r["rr1"].to_numpy()
    ans = {x: "" for x in m.index}
    fw = win[["molecule_id", "label", "_form"]]
    d0 = ed.decompose(fw, -win["_wrank"].to_numpy(np.float64), ans)
    d1 = ed.decompose(fw, -new.astype(np.float64), ans)
    assert np.allclose(d0["rr"].reindex(m.index).to_numpy(), rr0.to_numpy(), atol=1e-12)
    tr = ed.transitions(d0, d1)
    out = {"rr0": rr0, "rr1": rr1, "top1": int(r["top1"].sum()), "top1_gate": int(r["top1_gate"].sum()),
           "swaps": int(r["swaps"].sum()), "tie_rollback": int(r["tie_rollback"].sum()), "transitions": tr,
           "ece": ece(p, rows["label"].to_numpy()), "p": p, "iso": iso_mrr(rows, p, n_boot)}
    clean = None
    if "bb_sig_unique" in m.columns:
        cm = set(m.index[m["bb_sig_unique"].fillna(0).to_numpy() == 0])
        clean = rows["molecule_id"].isin(cm).to_numpy()
        out["iso_clean"] = iso_mrr(rows[clean], p[clean], n_boot)
    if prov is not None:
        pp = prov.predict(rows)
        _, rp = gate_window(win, pd.Series(pp, index=idx), prov.meta["delta"], prov.meta["tau"])
        rrp = rr0.copy()
        rrp.loc[rp["_q"].to_numpy()] = rp["rr1"].to_numpy()
        out.update(rr1_prov=rrp, iso_prov=iso_mrr(rows, pp, n_boot))
        if clean is not None:
            out["iso_prov_clean"] = iso_mrr(rows[clean], pp[clean], n_boot)
    return out


def _delta_row(rr0: pd.Series, rr1: pd.Series, fix: int, brk: int, n_boot: int) -> dict:
    """Δ MRR с бутстрепом; n = 0 — delta None (критерий на пустом страте не выполняется молча)."""
    d, lo, hi = _boot((rr1 - rr0).to_numpy(), n_boot)
    return {"n": int(len(rr0)), "mrr0": float(rr0.mean()) if len(rr0) else None,
            "mrr1": float(rr1.mean()) if len(rr1) else None, "delta": d, "ci": [lo, hi], "fix": fix, "brk": brk,
            "precision": fix / (fix + brk) if fix + brk else None}


def _rr_row(d: pd.DataFrame, n_boot: int) -> dict:
    """_delta_row по таблице молекул (rr0, rr1): починки / поломки — переходы в 1-е место и из него."""
    return _delta_row(d["rr0"], d["rr1"], int(((d["rr0"] < 1) & (d["rr1"] == 1)).sum()),
                      int(((d["rr0"] == 1) & (d["rr1"] < 1)).sum()), n_boot)


def _cmp(v, op) -> bool | None:
    return None if v is None else bool(op(v))


def m1_verdict(crit: dict) -> tuple[bool | None, str]:
    """§6.4 L1 (M1): все условия одновременно. Хоть одно не выполнено → NO-GO (False); иначе хоть одного нет (None:
    нет сценария, пустой страт, нет модели провенанса, неполные веса) → INCOMPLETE (None); иначе GO (True)."""
    if any(v is False for v in crit.values()):
        return False, "NO-GO"
    if any(v is None for v in crit.values()):
        return None, "INCOMPLETE"
    return True, "GO"


def m1_criteria(table: dict, strata: dict, wsets: dict, rob: pd.DataFrame, calib_d, calib_lo, prec, bb: dict | None,
                prov_test: dict | None, ac: list[str]) -> tuple[dict, dict]:
    """Критерии L1 (M1, §6.4) → (критерий → True / False / None, причины None). Все жёсткие: обязательны сценарии
    BC_SPLITS × (a, c), веса всех N_WEIGHT_SETS наборов, непустой страт «нет аннотаций», enveda_bb, точность смен
    и оба теста провенанса."""
    why = {}
    got = {k for k in ac if table[k]["delta"] is not None}
    req = [f"{s}_{m}" for s in BC_SPLITS for m in BC_EVAL_MODES]
    miss_scen = [k for k in req if k not in got]
    miss_point = sorted(k for k, w in wsets["point"].items() if w > 0 and k not in got)
    miss_all = sorted({k for ws in wsets.values() for k, w in ws.items() if w > 0} - got)
    crit = {}
    if miss_point:
        why["calib_delta>=+0.002"] = why["calib_ci_lo>0"] = f"нет сценариев точечных весов {miss_point}"
        crit["calib_delta>=+0.002"] = crit["calib_ci_lo>0"] = None
    else:
        crit["calib_delta>=+0.002"], crit["calib_ci_lo>0"] = bool(calib_d >= 0.002), bool(calib_lo > 0)
    if miss_all or len(wsets) < N_WEIGHT_SETS:
        why["all_weight_sets>=0"] = (f"наборов весов {len(wsets)} (нужно {N_WEIGHT_SETS}: "
                                     f"results/{calib.WEIGHTS_FILE})" if len(wsets) < N_WEIGHT_SETS
                                     else f"нет сценариев наборов весов {miss_all}")
        crit["all_weight_sets>=0"] = None
    else:
        crit["all_weight_sets>=0"] = bool((rob["delta"] >= 0).all())
    if miss_scen:
        why["every_split_mode>=-0.005"] = f"нет сценариев {miss_scen}"
        crit["every_split_mode>=-0.005"] = None
    else:
        crit["every_split_mode>=-0.005"] = all(table[k]["delta"] >= -0.005 for k in got)
    vals = {"npx_a": table.get("npx_a", {}).get("delta"), "pcl_a": table.get("pcl_a", {}).get("delta"),
            "mode_a": strata["mode_a"]["delta"]}
    if any(v is None for v in vals.values()):
        why["npx_a,pcl_a,mode_a>=-0.003"] = f"нет {[k for k, v in vals.items() if v is None]}"
        crit["npx_a,pcl_a,mode_a>=-0.003"] = None
    else:
        crit["npx_a,pcl_a,mode_a>=-0.003"] = all(v >= -0.003 for v in vals.values())
    na = strata["no_annot"]["delta"]
    crit["no_annot>=0"] = _cmp(na, lambda v: v >= 0)
    if na is None:
        why["no_annot>=0"] = "страт «нет аннотаций» пуст"
    bbd = None if bb is None else bb[bb["used"]]["delta"]
    crit["enveda_bb>=-0.002"] = _cmp(bbd, lambda v: v >= -0.002)
    if bbd is None:
        why["enveda_bb>=-0.002"] = ("нет сценария enveda_bb (bc-build --bb-tag)" if bb is None
                                    else f"пустой набор молекул enveda_bb ({bb['used']})")
    crit["flip_precision>=0.67"] = _cmp(prec, lambda v: v >= 0.67)
    if prec is None:
        why["flip_precision>=0.67"] = "смен топ-1 нет"
    iso = (prov_test or {}).get("iso_bb") or {}
    crit["prov_iso_bb_in_random_ci"] = bool(iso["in_random_ci"]) if iso.get("n_blk") else None
    if not iso.get("n_blk"):
        why["prov_iso_bb_in_random_ci"] = ("нет модели «только провенанс» (bc-train без --no-prov)" if prov_test is None
                                           else "нет блоков с ответом на enveda_bb")
    ov = None if prov_test is None else prov_test["overlap"]
    crit["no_prov_shortcut"] = None if ov is None or na is None else not (ov >= PROV_OVERLAP_MAX and na <= 0)
    if crit["no_prov_shortcut"] is None:
        why["no_prov_shortcut"] = ("нет модели «только провенанс»" if prov_test is None else
                                   "нет прироста BC (доля не определена)" if ov is None else "страт «нет аннотаций» пуст")
    return crit, why


def cmd_bc_eval(args):
    """bc-eval (§6.1 M1, §6.2, §6.4 L1): A4R против A4R + BC-core на валидации — ΔCALIB с парным бутстрепом, все наборы
    весов, сплит × режим, страты («нет аннотаций», npx, enveda_bb, nomh, режим a, lib_max ≥ 0.9, MSG), точность смен,
    переходы классов; тест «только провенанс» на enveda_bb (на чистых молекулах bb, если есть флаг). Вердикт —
    GO / NO-GO / INCOMPLETE (m1_verdict). Пишет top1_rate_valid в BCC.json (опора tripwire L1)."""
    import error_decomp as ed
    art = config.artifacts_dir()
    bdir = art / BC_DIR / args.bc_tag
    meta = json.loads((bdir / "meta.json").read_text())
    core_path = _model_path(art, args.core)
    core = bg.BCModel.load(core_path)
    bid = meta.get("train", {}).get("build_id")
    if core.meta.get("bc_tag") == args.bc_tag and bid is not None and core.meta.get("build_id") != bid:
        raise ValueError(f"{core_path.stem} обучена на сборке {core.meta.get('build_id')}, строки {args.bc_tag} — "
                         f"сборка {bid}: bc-build пересобран после bc-train — переобучить")
    prov_path = None if args.prov == "none" else _model_path(art, args.prov or f"{core_path.stem}_prov")
    prov = bg.BCModel.load(prov_path) if prov_path is not None and prov_path.exists() else None
    (art / "results").mkdir(exist_ok=True)
    n_cfg = _ledger(art, core_path.stem, core_path)
    sets = [e for e in meta.get("eval_sets", []) if e["split"] in args.splits and e["mode"] in set(args.modes) | {"bb"}]
    if not sets:
        raise ValueError(f"в {bdir} нет наборов валидации для {args.splits} × {args.modes}")
    scen, per_mol = {}, []
    for e in sets:
        stem = f"eval_{e['split']}_{e['mode']}"
        rows, win, mol = (pd.read_parquet(bdir / f"{stem}_{x}.parquet") for x in ("rows", "win", "mol"))
        key = f"{e['split']}_{e['mode']}"
        scen[key] = res = bc_eval_scenario(rows, win, mol, core, prov, ed, args.n_boot)
        pm = mol.assign(scenario=key, split=e["split"], mode=e["mode"], rr1=res["rr1"].reindex(mol["molecule_id"]).to_numpy())
        if "rr1_prov" in res:
            pm["rr1_prov"] = res["rr1_prov"].reindex(mol["molecule_id"]).to_numpy()
        per_mol.append(pm)
    pmol = pd.concat(per_mol, ignore_index=True)
    try:
        wsets = calib.load_weight_sets(art / "results")
    except FileNotFoundError:
        wsets = {"point": dict(ed.POINT_WEIGHTS)}
    point = wsets["point"]
    ac = [k for k in scen if k.rsplit("_", 1)[1] in args.modes]
    rr_new = {k: scen[k]["rr1"] for k in ac}
    rr_base = {k: scen[k]["rr0"] for k in ac}
    dc, lo, hi = calib.paired_bootstrap(rr_new, rr_base, point, n_boot=args.n_boot)
    rob = calib.robustness_table(rr_new, rr_base, wsets)
    table = {}
    for k, r in scen.items():
        tr, n = r["transitions"], max(len(r["rr0"]), 1)
        table[k] = {**_delta_row(r["rr0"], r["rr1"], tr["fix"], tr["brk"], args.n_boot),
                    "top1_rate": r["top1"] / n, "top1_gate_rate": r["top1_gate"] / n, "swaps": r["swaps"],
                    "tie_rollback": r["tie_rollback"], "ece": r["ece"], "transitions": tr}
    sub = pmol[pmol["scenario"].isin(ac)].reset_index(drop=True)
    fixv = (sub["rr0"] < 1) & (sub["rr1"] == 1)
    brkv = (sub["rr0"] == 1) & (sub["rr1"] < 1)
    strata_def = {"all_ac": np.ones(len(sub), bool), "mode_a": sub["mode"].eq("a").to_numpy(),
                  "no_annot": sub["no_annot"].to_numpy(bool), "npx": sub["split"].eq("npx").to_numpy(),
                  "nomh": sub["nomh"].to_numpy(bool), "has_mh": ~sub["nomh"].to_numpy(bool),
                  "lib_max>=0.9": (sub["lib_max"].fillna(-1) >= bg.LIB_TAU).to_numpy(),
                  **{f"msg_{x}": sub["msg"].eq(x).to_numpy() for x in ("OUT", "IN-STRUCT", "IN-SPEC")}}
    strata = {name: _rr_row(sub[msk], args.n_boot) for name, msk in strata_def.items()}
    na_mol = sub.loc[sub["no_annot"].to_numpy(bool), ["split", "molecule_id"]].drop_duplicates()
    na_n = {"per_split": {s: int((na_mol["split"] == s).sum()) for s in sorted(sub["split"].unique())},
            "pooled": int(len(na_mol)), "ref": NO_ANNOT_REF}
    na_n["warn"] = not NO_ANNOT_REF / 1.5 <= na_n["pooled"] <= NO_ANNOT_REF * 1.5
    fix, brk = int(fixv.sum()), int(brkv.sum())
    prec = fix / (fix + brk) if fix + brk else None
    # опора tripwire L1: доля решений гейта со сменой топ-1 до отката ничьих (её же считает предохранитель apply_ours)
    present = {k: w for k, w in point.items() if k in rr_new and w > 0}
    sw = sum(present.values())
    top1_valid = (sum(w * table[k]["top1_gate_rate"] for k, w in present.items()) / sw if sw
                  else float(np.mean([table[k]["top1_gate_rate"] for k in ac])) if ac else None)
    bb_keys = [k for k in scen if k.endswith("_bb")]
    bb_key = "enveda_bb" if "enveda_bb" in scen else (bb_keys[0] if bb_keys else None)
    bb = None
    if bb_key:   # Δ на всех молекулах bb и на чистых (без сигнатуры провенанса у ответа); критерий — по чистым
        bm = pmol[pmol["scenario"] == bb_key]
        flag = bm["bb_sig_unique"] if "bb_sig_unique" in bm.columns else pd.Series(np.nan, index=bm.index)
        found = bm["found"].to_numpy(bool)
        has = bool(flag.notna().any())
        bb = {"key": bb_key, "used": "clean" if has else "full", "full": _rr_row(bm, args.n_boot),
              "clean": _rr_row(bm[flag.fillna(0).to_numpy() == 0], args.n_boot) if has else None,
              "sig_share": float(flag.fillna(0).to_numpy()[found].mean()) if has and found.any() else None}
    prov_test = None
    if prov is not None:
        d_core = (sub["rr1"] - sub["rr0"]).to_numpy()
        d_prov = (sub["rr1_prov"] - sub["rr0"]).fillna(0).to_numpy()
        tot = d_core.sum()
        ov = float(d_core[d_prov > 0].sum() / tot) if tot > 0 else None
        rb = scen[bb_key] if bb_key else {}
        clean = bb is not None and bb["used"] == "clean"
        prov_test = {"overlap": ov, "prov_delta": _boot(d_prov, args.n_boot), "bb": bb_key,
                     "bb_subset": None if bb is None else bb["used"],
                     "iso_bb": rb.get("iso_prov_clean" if clean else "iso_prov"), "iso_bb_full": rb.get("iso_prov"),
                     "iso_bb_core": rb.get("iso_clean" if clean else "iso")}
    crit, why = m1_criteria(table, strata, wsets, rob, dc, lo, prec, bb, prov_test, ac)
    go, verdict = m1_verdict(crit)
    summary = {"core": core_path.stem, "model_kind": core.kind, "delta": core.meta["delta"], "tau": core.meta["tau"],
               "bc_tag": args.bc_tag, "build_id": core.meta.get("build_id"),
               "prov": None if prov is None else prov_path.stem, "n_valid_configs": n_cfg,
               "weight_sets": list(wsets), "calib": {"delta": dc, "ci": [lo, hi], "weights": point,
                                                     "robustness": rob.reset_index(names="set").to_dict("records")},
               "scenarios": table, "strata": strata, "no_annot_n": na_n, "bb": bb,
               "flip": {"fix": fix, "brk": brk, "precision": prec}, "top1_rate_valid": top1_valid,
               "prov_test": prov_test, "criteria": crit, "missing": {k: why.get(k, "нет данных") for k, v in crit.items()
                                                                    if v is None},
               "m1_go": go, "m1_verdict": verdict, "oof": core.meta.get("oof")}
    name = core_path.stem
    _write_text(art / "results" / f"bc_eval_{name}.json", json.dumps(_py(summary), indent=1))
    pmol.to_parquet(_dst(art / "results" / f"bc_eval_{name}_mol.parquet"))
    if not args.no_write_ref and top1_valid is not None:   # опора tripwire L1 (смесь CALIB)
        d = json.loads(core_path.read_text())
        d["meta"]["top1_rate_valid"] = float(top1_valid)
        d["meta"]["top1_rate_valid_src"] = f"bc-eval {args.bc_tag} {sorted(present) or ac} (решения гейта)"
        _write_text(core_path, json.dumps(d))
    print(md_bc_eval(summary))
    # W&B: таблица M1 (m1/<сплит_режим>/*, strata/*), CALIB, точность смен, критерии и вердикт
    bc_wandb(args, f"{name}_eval", bc_eval_metrics(summary), ["bc-eval"])


def _fx(x, nd: int = 4, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def md_bc_eval(s: dict) -> str:
    """Отчёт bc-eval: сплит × режим, страты, CALIB и наборы весов, переходы, критерии L1 (M1)."""
    n_cfg = s["n_valid_configs"]
    out = [f"## BC-core {s['core']} ({s['model_kind']}, δ {s['delta']} τ {s['tau']}): M1 на валидации",
           f"конфигураций BC на валидации: {n_cfg} (≤ {MAX_VALID_CONFIGS})" + ("" if n_cfg <= MAX_VALID_CONFIGS
                                                                              else " — ПРЕВЫШЕНО"), "",
           "| сплит_режим | n | MRR A4R | MRR +BC | Δ | 95% ДИ | починок | поломок | топ-1 % | откат ничьих | ECE |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in s["scenarios"].items():
        out.append(f"| {k} | {r['n']} | {_fx(r['mrr0'], sign=False)} | {_fx(r['mrr1'], sign=False)} | "
                   f"{_fx(r['delta'])} | [{_fx(r['ci'][0])}, {_fx(r['ci'][1])}] | {r['fix']} | {r['brk']} | "
                   f"{100 * r['top1_rate']:.1f} | {r['tie_rollback']} | {_fx(r['ece'], 3, False)} |")
    out += ["", "| страт (a ∪ c) | n | Δ | 95% ДИ | починок | поломок |", "|---|---|---|---|---|---|"]
    for k, r in s["strata"].items():
        out.append(f"| {k} | {r['n']} | {_fx(r['delta'])} | [{_fx(r['ci'][0])}, {_fx(r['ci'][1])}] | {r['fix']} | "
                   f"{r['brk']} |")
    bb = s.get("bb")
    if bb:
        for sub_, r in (("все", bb["full"]), ("чистые", bb["clean"])):
            if r is not None:
                out.append(f"| {bb['key']} ({sub_}) | {r['n']} | {_fx(r['delta'])} | [{_fx(r['ci'][0])}, "
                           f"{_fx(r['ci'][1])}] | {r['fix']} | {r['brk']} |")
        out.append(f"\n{bb['key']}: сигнатура провенанса (ответ — единственный pubchem_only = 1 & is_lit = 0 в блоке) у "
                   f"{_fx(bb['sig_share'], 3, False)} найденных; критерий — по набору «{bb['used']}»")
    na = s["no_annot_n"]
    out.append(f"\n«нет аннотаций»: n {na['pooled']} (ориентир {na['ref']}), по сплитам {na['per_split']}"
               + (" — ДАЛЕКО от ориентира: проверить правило no_annotation" if na["warn"] else ""))
    c, fl = s["calib"], s["flip"]
    rob = ", ".join(f"{r['set']} {_fx(r['delta'])}" for r in c["robustness"])
    out += ["", f"Δ CALIB {_fx(c['delta'])} [{_fx(c['ci'][0])}, {_fx(c['ci'][1])}] (точечные веса, парный бутстреп); "
            f"наборов весов {len(c['robustness'])}: Δ {rob}",
            f"точность смен {fl['fix']} / ({fl['fix']} + {fl['brk']}) = {_fx(fl['precision'], 2, False)}; "
            f"смена топ-1 на валидации (смесь CALIB) {_fx(s['top1_rate_valid'], 3, False)}",
            "", "Переходы классов error_decomp (A4R → +BC, окно топ-60; DEEP за окном считается ABSENT):", "",
            "| сплит_режим | ISO→R1 | R1→ISO | прочие смены | ΔMRR |", "|---|---|---|---|---|"]
    for k, r in s["scenarios"].items():
        t = r["transitions"]
        out.append(f"| {k} | {t['fix']} | {t['brk']} | {t['changed'] - t['fix'] - t['brk']} | {_fx(t['d_mrr'])} |")
    pt = s["prov_test"]
    if pt:
        ib = pt.get("iso_bb") or {}
        iso = (f"{_fx(ib['iso_mrr'], sign=False)} (случайный {_fx(ib['random'], sign=False)} "
               f"[{_fx(ib['random_lo'], sign=False)}, {_fx(ib['random_hi'], sign=False)}])" if ib.get("n_blk") else "—")
        out += ["", f"Только провенанс: доля прироста BC там, где выигрывает и она — {_fx(pt['overlap'], 2, False)}; "
                f"iso-MRR на {pt['bb']} ({pt['bb_subset']}) {iso}"]
    crit = "; ".join(f"{k} {'—' if v is None else ('OK' if v else 'НЕТ')}" for k, v in s["criteria"].items())
    out += ["", f"Критерии L1 (M1, §6.4): {crit}"]
    out += [f"  нет данных: {k} — {w}" for k, w in s["missing"].items()]
    out.append(f"M1: {s['m1_verdict']} (M2/M3 — отдельно)")
    return "\n".join(out)


def add_bc_parsers(sub) -> None:
    b = sub.add_parser("bc-build", help="строки BlockGate+ обучения (OOF A4R) и валидации (ансамбль A4R)")
    b.add_argument("--tag", default="rec2fpFP", help="набор признаков A4R: ltr/<tag>/train.parquet и eval_*")
    b.add_argument("--base", default="A4R", help="модель s1 (ансамбль фолдов: бустер i — valid_fold i % 4)")
    b.add_argument("--out-tag", default="bc1", help="→ artifacts/bc/<out-tag>/")
    b.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    b.add_argument("--modes", nargs="+", default=list(BC_EVAL_MODES), choices=list(BC_EVAL_MODES),
                   help="режимы сплитов (b исключён: enveda_b утекает, §0 п. 8; bb — через --bb-tag)")
    b.add_argument("--bb-tag", default=None, help="набор с eval_<split>_bb.parquet (build-eval --modes bb + fp/frag/prior)")
    b.add_argument("--queries", default=None, help="train_queries.parquet (иначе ищется или воспроизводится)")
    b.add_argument("--n-env", type=int, default=4000)   # как у набора rec2 (этап feat)
    b.add_argument("--n-np", type=int, default=4000)
    b.add_argument("--n-pub", type=int, default=2000)
    b.add_argument("--n-obs", type=int, default=4000)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--rho-e", type=float, default=RHO_E, help="доля E во втором наборе весов (ρ_E)")
    b.add_argument("--e-shift", choices=["auto", "on", "off"], default="auto",
                   help="сдвиг положительных пиков enveda-180 на массу электрона (auto: если статус > 1% пиков меняется)")
    b.add_argument("--msg-keys", default=None, help="msg_keys.parquet (по умолчанию artifacts/external/)")
    b.add_argument("--msg-spec", default=None, help="msg_spec_rows.parquet S0b (по умолчанию artifacts/external/)")
    b.add_argument("--msg-libs", nargs="+", default=list(MSG_LIBS), help="библиотеки-источники MSG (без S0b)")
    b.add_argument("--skip-train", action="store_true")
    b.add_argument("--skip-eval", action="store_true")
    b.add_argument("--jobs", type=int, default=4)
    t = sub.add_parser("bc-train", help="BC-core / BC-sim: LightGBM 4 фолда × сиды (+ clogit), δ/τ по OOF")
    t.add_argument("--kind", choices=["core", "sim"], required=True)
    t.add_argument("--bc-tag", default="bc1")
    t.add_argument("--name", default=None, help="модель → artifacts/models/<name>.json (BCC / BCS)")
    t.add_argument("--features", nargs="+", choices=["core", "nanblind"], default=["core", "nanblind"])
    t.add_argument("--rho-e", nargs="+", choices=["mix", "e"], default=["mix", "e"],
                   help="веса: mix — TARGET_MIX, e — доля E = --rho-e bc-build")
    t.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    t.add_argument("--rounds", type=int, default=None, help="раундов (по умолчанию 800 core / 300 sim)")
    t.add_argument("--params", default=None, help="JSON поверх CORE_PARAMS / SIM_PARAMS")
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--no-clogit", action="store_true")
    t.add_argument("--no-prov", action="store_true", help="без модели «только провенанс»")
    t.add_argument("--core", default="BCC", help="sim: BC-core (вход стекинга — его OOF)")
    t.add_argument("--gl", default=None, help="sim: скоры GL обучающих запросов (molecule_id, cand_smiles, <gl-col>)")
    t.add_argument("--gl-col", default="gl")
    t.add_argument("--block-dropout", type=float, default=bg.BLOCK_DROPOUT)
    t.add_argument("--member-dropout", type=float, default=0.0, help="доля непокрытых членов (дамп Ч-мин --pseudo)")
    t.add_argument("--dropout-seed", type=int, default=0)
    t.add_argument("--allow-no-msg", action="store_true",
                   help="sim: обучать без списка MSG (все запросы NA — IN-SPEC с весом 1)")
    t.add_argument("--allow-msg-libs", action="store_true",
                   help="sim: IN-SPEC без S0b — по библиотекам MSG_LIBS (приближение)")
    t.add_argument("--wandb", default=None, help="проект W&B (иначе $CASMI_WANDB; без них — не логируется)")
    v = sub.add_parser("bc-eval", help="M1: A4R против A4R + BC-core на валидации")
    v.add_argument("--bc-tag", default="bc1")
    v.add_argument("--core", default="BCC")
    v.add_argument("--prov", default=None, help="модель «только провенанс» (по умолчанию <core>_prov; none — без)")
    v.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    v.add_argument("--modes", nargs="+", default=list(BC_EVAL_MODES), choices=list(BC_EVAL_MODES),
                   help="режимы сплитов (b исключён; bb оценивается, если собран bc-build --bb-tag)")
    v.add_argument("--n-boot", type=int, default=1000)
    v.add_argument("--no-write-ref", action="store_true", help="не писать top1_rate_valid в модель")
    v.add_argument("--wandb", default=None, help="проект W&B (иначе $CASMI_WANDB; без них — не логируется)")


def main(argv: list[str] | None = None):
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
    e.add_argument("--modes", nargs="+", default=list(EVAL_MODES), choices=list(EVAL_MODES) + ["bb"],
                   help="режимы (bb — чистая замена enveda_b для BlockGate, только оценка)")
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
    a.add_argument("--modes", nargs="+", default=list(EVAL_MODES), choices=list(EVAL_MODES) + ["bb"])
    af = sub.add_parser("add-frag")
    af.add_argument("--tag", required=True)
    af.add_argument("--out-tag", required=True)
    af.add_argument("--base", default="A3", help="модель для отбора топ-K (её фолд-модели дают OOF-скор train)")
    af.add_argument("--topk", type=int, default=50)
    af.add_argument("--splits", nargs="+", default=["enveda", "npx", "nph", "pcl", "npo"])
    af.add_argument("--skip-train", action="store_true")
    af.add_argument("--jobs", type=int, default=10)
    af.add_argument("--modes", nargs="+", default=list(EVAL_MODES), choices=list(EVAL_MODES) + ["bb"])
    ap_ = sub.add_parser("add-prior")
    ap_.add_argument("--tag", required=True)
    ap_.add_argument("--out-tag", required=True)
    aq = sub.add_parser("add-pop")
    aq.add_argument("--tag", required=True)
    aq.add_argument("--out-tag", required=True)
    add_bc_parsers(sub)
    args = ap.parse_args(argv)
    {"add-pop": cmd_add_pop, "build-train": cmd_build_train, "add-fp": cmd_add_fp, "add-prior": cmd_add_prior, "add-frag": cmd_add_frag, "build-eval": cmd_build_eval, "train": cmd_train,
     "evaluate": cmd_evaluate, "importance": cmd_importance, "blend": cmd_blend, "bc-build": cmd_bc_build,
     "bc-train": cmd_bc_train, "bc-eval": cmd_bc_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
