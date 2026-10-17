"""G2 трека B: элементы дообучения GLACIER из train.parquet и бенч V2 (casmi.glft.data; docs/glacier-ft-plan.md §2).

Входы (artifacts/ или дерево /tmp/art кернела): train.parquet соревнования, structures.parquet (normalized_smiles →
metric_key), splits/*.parquet + *.answers.json (V1: все сплиты; обязательные — --v1-splits или eval_sets из
bc/<tag>/meta.json, нет хоть одного — ошибка), external/msg_keys.parquet (структуры MassSpecGym; без файла страт NA и
доля MSG в B не ограничивается), external/coconut.parquet (пул V2, флаг NP, ключи кандидатов), bc/<tag>/gl_cands.parquet
(кандидаты блоков V1 — для предохранителя «уровень структур»; ключ метрики — по SMILES через train, COCONUT и RDKit),
ответы псевдотеста (--pseudo: answers.csv или json {key: formula}). Отложенные библиотеки (--v2b-holdout-libs) в
обучение не идут, из них — ответы и запросы V2-B.
Продукты (--out, по умолчанию artifacts/glft/data): items_<k>of<n>.parquet (элементы, см. casmi.glft.data.ITEM_COLS),
v2_cands.parquet + v2_answers.parquet + v2_queries.parquet (бенч V2 в формате входов скоринга GL: пары molecule_id ×
cand_smiles, set = valid; спектры запросов — строки train как в gl_queries), manifest.json (конфиг, sha train.parquet,
счётчики, отчёт исключений, хэши ключей).
Время на Kaggle CPU: ~30–60 мин (метаданные 2.5 млн строк, пики ~0.5–0.7 млн строк), память ~6–10 ГБ.

  python scripts/glft_prep.py items --pseudo /path/answers.csv --v2-a 1500 --v2-b 1500 [--limit-rg 2] [--sha]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from casmi import config, validation  # noqa: E402
from casmi.glft import data as gd  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def read_meta(path: Path, cfg: gd.PrepConfig, limit_rg: int | None = None) -> pd.DataFrame:
    """Метаданные всех строк (без пиков) + разметка row_flags по row group; индекс — row_id (номер строки файла)."""
    pf = pq.ParquetFile(path)
    have = set(pf.schema_arrow.names)
    cols = [c for c in gd.META_COLS + ["precursor_error_ppm"] if c in have]
    miss = [c for c in gd.META_COLS if c not in have]
    if miss:
        raise ValueError(f"{path}: нет колонок {miss} — не train.parquet соревнования")
    parts, start = [], 0
    n_rg = pf.num_row_groups if limit_rg is None else min(limit_rg, pf.num_row_groups)
    for rg in range(n_rg):
        t = pf.read_row_group(rg, columns=cols).to_pandas()
        t.index = pd.RangeIndex(start, start + len(t), name="row_id")
        start += pf.metadata.row_group(rg).num_rows
        fl = gd.row_flags(t, cfg)
        keep = ["ingest_lib", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz", "instrument_type"]
        parts.append(pd.concat([t[keep], fl], axis=1))
    m = pd.concat(parts)
    m["adduct"] = m["adduct"].astype(str).str.strip()
    log(f"метаданные: {len(m)} строк из {n_rg} row group; причины отказа {m['why'].value_counts().to_dict()}")
    return m


def v1_required(art: Path, bc_tag: str, arg: list[str] | None) -> list[str]:
    """Сплиты V1, без которых исключение неполное: --v1-splits; иначе наборы оценки bc/<tag>/meta.json (eval_sets);
    иначе gd.V1_SPLITS."""
    if arg:
        return sorted(set(arg))
    mp = art / "bc" / bc_tag / "meta.json"
    if mp.exists():
        sets = json.loads(mp.read_text()).get("eval_sets") or []
        names = sorted({str(e["split"]) for e in sets})
        if names:
            return names
    return sorted(gd.V1_SPLITS)


def cand_metric_keys(smiles, smi2key: pd.Series, co_map: pd.Series | None, jobs: int = 1) -> tuple[pd.Series, dict]:
    """Ключи метрики кандидатов блоков V1: точное совпадение SMILES со структурами train, затем с COCONUT, остальное —
    casmi.chem.metric_keys (RDKit, ключ метрики) — иначе кандидат с другой записью SMILES той же структуры не
    исключается. → (ключ по SMILES, отчёт покрытия)."""
    from casmi import chem
    u = pd.Index(pd.unique(pd.Series(list(smiles), dtype=object).dropna()))
    k = pd.Series(smi2key.reindex(u).to_numpy(), index=u, dtype=object)
    n_train = int(k.notna().sum())
    if co_map is not None and k.isna().any():
        k = k.fillna(pd.Series(co_map.reindex(u).to_numpy(), index=u, dtype=object))
    n_co = int(k.notna().sum()) - n_train
    rest = k.index[k.isna()]
    if len(rest):
        k.loc[rest] = chem.metric_keys(list(rest), n_jobs=jobs if len(rest) > 2000 else 1)
    rep = {"n": int(len(u)), "train": n_train, "coconut": n_co, "rdkit": int(len(rest)),
           "coverage": float(k.notna().mean()) if len(u) else 1.0}
    return k, rep


def load_v1(art: Path, key_form: pd.Series, bc_tag: str, smi2key: pd.Series, required: list[str],
            co_map: pd.Series | None = None, jobs: int = 1, min_cov: float = 0.999) -> tuple[dict, set]:
    """V1: ключи ответов всех сплитов, их канонические формулы и ключи кандидатов блоков (gl_cands, set = valid).
    Проверки: есть все required сплиты; у каждого ключа ответа есть формула (из train, иначе — по SMILES ответа);
    доля кандидатов блоков с ключом метрики ≥ min_cov."""
    keys, npx, key_smi = set(), set(), {}
    names = sorted(p.name.removesuffix(".answers.json") for p in (art / "splits").glob("*.answers.json"))
    miss = sorted(set(required) - set(names))
    if miss:
        raise FileNotFoundError(f"нет сплитов V1 {miss} в {art / 'splits'} (есть {names}) — их ответы и формулы "
                                f"остались бы в дообучении")
    for s in names:
        sp = validation.Split.load(art / "splits", s)
        hk = sp.holdout_keys
        keys |= hk
        if s == "npx":
            npx = set(hk)
        q = sp.queries[["molecule_id", "metric_key"]].drop_duplicates()
        for m, k in zip(q["molecule_id"], q["metric_key"]):
            if k not in key_smi and sp.answers.get(m):
                key_smi[k] = sp.answers[m].split(",")[0]
    kf = key_form.reindex(sorted(keys))
    lost = kf.index[kf.isna()]
    n_rd = 0
    if len(lost):                                   # ключ ответа без строк train с формулой — формула по SMILES ответа
        kf.loc[lost] = [gd.formula_from_smiles(key_smi.get(k)) for k in lost]
        n_rd = int(kf.loc[lost].notna().sum())
    if kf.isna().any():
        bad = sorted(kf.index[kf.isna()])
        raise ValueError(f"V1: у {len(bad)} ключей ответов нет формулы ({bad[:5]}) — исключение по формуле неполное")
    forms = set(kf)
    cand, cov = set(), None
    cp = art / "bc" / bc_tag / "gl_cands.parquet"
    if cp.exists():
        c = pd.read_parquet(cp, columns=["cand_smiles", "set"])
        ck, cov = cand_metric_keys(c.loc[c["set"] == "valid", "cand_smiles"], smi2key, co_map, jobs)
        if cov["coverage"] < min_cov:
            raise ValueError(f"V1: ключ метрики есть у {cov['coverage']:.4f} кандидатов блоков < {min_cov} ({cov})")
        cand = set(ck.dropna().astype(str))
    log(f"V1: сплиты {names} (нужны {required}), ключей {len(keys)}, формул {len(forms)} (по SMILES ответа {n_rd}), "
        f"ключей кандидатов блоков {len(cand)}" + (f" {cov}" if cov else f" (нет {cp} — предохранитель без кандидатов)"))
    return {"name": "v1", "keys": keys, "forms": forms, "cand_keys": cand, "splits": names, "required": required,
            "forms_from_smiles": n_rd, "cand_cov": cov}, npx


def load_pseudo(path: str | None) -> dict:
    """Ответы псевдотеста: answers.csv (metric_key, formula) или json {ключ: формула}; пустые ключи (маркуш) — мимо."""
    if not path:
        return {"name": "pseudo", "keys": set(), "forms": set()}
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text())
        keys, forms = set(d), {f for f in d.values() if f}
    else:
        a = pd.read_csv(p)
        a = a[a["metric_key"].notna() & a["metric_key"].astype(str).str.len().gt(0)]
        keys, forms = set(a["metric_key"].astype(str)), set(a["formula"].dropna().astype(str))
    cf = {f for f in gd.canon_forms(sorted(forms)) if f}
    log(f"псевдотест: ключей {len(keys)}, формул {len(cf)}")
    return {"name": "pseudo", "keys": keys, "forms": cf}


def read_peaks(path: Path, row_ids: np.ndarray, cols: list[str]) -> pd.DataFrame:
    """Колонки строк train по row_id (по row group, в порядке файла)."""
    from casmi import io
    return io.read_rows(path, row_ids, cols)


def v2_queries(meta: pd.DataFrame, answers: pd.DataFrame, art: Path, path: Path, rng,
               b_libs: set | None = None) -> pd.DataFrame:
    """Спектры запросов V2 (формат gl_queries): V2-A — строки enveda-180 [M+H]+ (с суммарными, ≤ 4), V2-B — годные
    публичные [M+H]+ из отложенных библиотек b_libs (≤ 3; None — из любых B), V2-X — запросы сплита npx; m/z — как в
    train (как у входов GL V1)."""
    from casmi import adducts
    parts = []
    mh = meta["adduct"].to_numpy() == "[M+H]+"
    lib_ok = np.ones(len(meta), bool) if not b_libs else meta["ingest_lib"].astype(str).isin(b_libs).to_numpy()
    for split, cap, src_ok in (("V2-A", 4, "A"), ("V2-B", 3, "B")):
        a = answers[answers["split"] == split]
        if not len(a):
            continue
        sel = meta[mh & (meta["src"].to_numpy() == src_ok) & meta["key"].isin(set(a["key"])).to_numpy()
                   & np.isin(meta["why"].to_numpy(), ["", "summed"] if split == "V2-A" else [""])
                   & (lib_ok if split == "V2-B" else True)]
        sel = sel.assign(_r=rng.random(len(sel))).sort_values(["key", "_r"])
        sel = sel[sel.groupby("key").cumcount() < cap]
        k2m = dict(zip(a["key"], a["molecule_id"]))
        parts.append(pd.DataFrame({"row_id": sel.index.to_numpy(), "molecule_id": sel["key"].map(k2m).to_numpy()}))
    x = answers[answers["split"] == "V2-X"]
    if len(x) and (art / "splits" / "npx.parquet").exists():
        q = validation.Split.load(art / "splits", "npx").queries
        q = q[q["adduct"].astype(str).str.strip().eq("[M+H]+").to_numpy() & q["metric_key"].isin(set(x["key"]))]
        k2m = dict(zip(x["key"], x["molecule_id"]))
        parts.append(pd.DataFrame({"row_id": q.index.to_numpy(np.int64), "molecule_id": q["metric_key"].map(k2m)}))
    if not parts:
        return pd.DataFrame()
    q = pd.concat(parts, ignore_index=True).drop_duplicates()
    have = set(pq.ParquetFile(path).schema_arrow.names)
    spec = read_peaks(path, q["row_id"].unique(), [c for c in gd.SPEC_COLS if c in have] + ["ingest_lib"])
    gq = q.merge(spec, left_on="row_id", right_index=True, how="left", validate="many_to_one")
    gq.insert(1, "spectrum_id", "r" + gq["row_id"].astype(np.int64).astype(str))
    gq["nm"] = adducts.neutral_masses(gq["precursor_mz"].to_numpy(np.float64), gq["adduct"].to_numpy(), table=None)
    return gq.sort_values(["molecule_id", "row_id"], kind="stable").reset_index(drop=True)


def parse_libs(arg: str | None) -> list[str]:
    if arg is None or arg.strip().lower() in ("", "none", "-"):
        return []
    return sorted({x.strip() for x in arg.split(",") if x.strip()})


def cmd_items(args) -> dict:
    cfg = gd.PrepConfig(top_k=args.top_k, b_per_key=args.b_per_key, b_in_msg_share=args.b_in_msg_share,
                        n_shards=args.shards, seed=args.seed, sum_ce=args.sum_ce, max_excl_share=args.max_excl_share)
    art = config.artifacts_dir()
    path = config.find_data_dir() / "train.parquet"
    out = Path(args.out) if args.out else art / "glft" / "data"
    out.mkdir(parents=True, exist_ok=True)
    meta = read_meta(path, cfg, args.limit_rg)
    st = pd.read_parquet(art / "structures.parquet", columns=["normalized_smiles", "metric_key"])
    smi2key = pd.Series(st["metric_key"].to_numpy(), index=st["normalized_smiles"].to_numpy())
    smi2key = smi2key[~smi2key.index.duplicated()]
    meta["key"] = meta["normalized_smiles"].map(smi2key)
    meta.loc[meta["key"].isna() & (meta["why"] == ""), "why"] = "no_key"
    meta["form"] = gd.canon_forms(meta["molecular_formula"])
    meta.loc[meta["form"].isna() & (meta["why"] == ""), "why"] = "no_form"
    kp = art / "external" / "msg_keys.parquet"
    msg_keys = set(pd.read_parquet(kp, columns=["key"])["key"].dropna().astype(str)) if kp.exists() else None
    meta["msg"] = "NA" if msg_keys is None else np.where(meta["key"].astype(str).isin(msg_keys), "IN", "OUT")
    # ---- отложенные библиотеки: вне B целиком, источник V2-B ----
    ho_libs = parse_libs(args.v2b_holdout_libs)
    lib = meta["ingest_lib"].astype(str)
    is_b = meta["src"].to_numpy() == "B"
    if ho_libs:
        b_libs = sorted(set(lib[is_b]))
        if not set(ho_libs) & set(b_libs):
            raise ValueError(f"отложенных библиотек {ho_libs} нет среди B {b_libs} (--v2b-holdout-libs)")
    is_ho = is_b & lib.isin(ho_libs).to_numpy()
    log(f"отложенные библиотеки {ho_libs}: строк B {int(is_ho.sum())} из {int(is_b.sum())} — вне обучения")
    cop = art / "external" / "coconut.parquet"
    co = pd.read_parquet(cop, columns=["metric_key", "smiles", "formula"]) if cop.exists() else None
    co_map = None
    if co is not None:
        co_map = pd.Series(co["metric_key"].astype(str).to_numpy(), index=co["smiles"].to_numpy())
        co_map = co_map[~co_map.index.duplicated()]
    key_form = meta.dropna(subset=["key", "form"]).drop_duplicates("key").set_index("key")["form"]
    v1, npx_keys = load_v1(art, key_form, args.bc_tag, smi2key, v1_required(art, args.bc_tag, args.v1_splits),
                           co_map, args.jobs, args.min_cand_key_cov)
    pseudo = load_pseudo(args.pseudo)
    # ---- V2: структуры вне ответов V1 / псевдотеста; блоки изомеров из пула train ∪ COCONUT ----
    structs = pool = None
    if args.v2_a or args.v2_b:
        good = meta["why"].isin(["", "summed"]).to_numpy() & (meta["adduct"].to_numpy() == "[M+H]+")
        g = meta[good & meta["key"].notna().to_numpy()]
        gho = is_ho[good & meta["key"].notna().to_numpy()] if ho_libs else np.ones(len(g), bool)
        structs = (meta.dropna(subset=["key", "form"]).drop_duplicates("key")[["key", "normalized_smiles", "form", "msg"]]
                   .rename(columns={"normalized_smiles": "smiles"}))
        structs["a_ok"] = structs["key"].isin(set(g.loc[g["src"] == "A", "key"]))
        structs["b_ok"] = structs["key"].isin(set(g.loc[(g["src"] == "B").to_numpy() & (g["why"] == "").to_numpy()
                                                        & gho, "key"]))
        pool = structs[["key", "smiles", "form"]]
        co_keys: set = set()
        if co is not None:
            co_keys = set(co["metric_key"].astype(str))
            pool = pd.concat([pool, pd.DataFrame({"key": co["metric_key"].to_numpy(), "smiles": co["smiles"].to_numpy(),
                                                  "form": gd.canon_forms(co["formula"])})], ignore_index=True)
        structs["coconut"] = structs["key"].isin(co_keys)
        structs["npx"] = structs["key"].isin(npx_keys)
    # ---- исключения; V2 уменьшается, пока общая доля снятых строк A / B выше --max-total-excl ----
    usable = (meta["why"].to_numpy() == "") & ~is_ho
    src_u = np.where(usable, meta["src"].to_numpy(), "")
    n2 = {"V2-A": args.v2_a, "V2-B": args.v2_b}
    shrink = []
    while True:
        v2c, v2a = pd.DataFrame(), pd.DataFrame(columns=["molecule_id", "split", "key", "smiles", "form"])
        if structs is not None:
            v2c, v2a = gd.select_v2(structs, pool, n2, (v1["keys"] - npx_keys) | pseudo["keys"], seed=cfg.seed,
                                    max_iso=args.v2_iso, max_family=args.v2_max_family or None)
            log(f"V2: {v2a['split'].value_counts().to_dict()} молекул, {len(v2c)} пар")
        v2 = {"name": "v2", "keys": set(v2a["key"].astype(str)), "forms": set(v2a["form"].dropna())}
        excl, rep = gd.apply_exclusions(meta["key"].to_numpy(), meta["form"].to_numpy(), src_u, v1, [pseudo, v2],
                                        cfg.max_excl_share)
        log(f"исключения: {json.dumps(rep, ensure_ascii=False)}")
        if gd.total_ok(rep, args.max_total_excl):
            break
        shrink.append({**n2, "removed_share": rep["removed_share"]})
        if max(n2.values()) <= args.v2_min:
            raise SystemExit(f"исключения снимают {rep['removed_share']} строк A / B > {args.max_total_excl} даже при V2 "
                             f"{n2} (≤ --v2-min {args.v2_min}): поднять --max-total-excl или уровень V1 — решение за "
                             f"пользователем")
        n2 = {k: max(args.v2_min, v // 2) if v else 0 for k, v in n2.items()}
        log(f"доля исключений выше {args.max_total_excl} — V2 уменьшается до {n2}")
    rep["v2_shrink"] = shrink
    rep["v2_n"] = n2
    rep["max_total_excl"] = args.max_total_excl
    meta["ok"] = usable & ~excl
    keep = gd.sample_rows(meta.assign(ok=meta["ok"]), meta["key"].to_numpy(), meta["msg"].to_numpy(), cfg)
    sel = meta[keep]
    gd.assert_disjoint(sel["key"], sel["form"], [v1, pseudo, v2], rep["v1"]["level"])
    assert not set(sel["ingest_lib"].astype(str)) & set(ho_libs), "строки отложенных библиотек в обучении"
    log(f"отобрано строк: {sel['src'].value_counts().to_dict()}, структур {sel['key'].nunique()}")
    # ---- пики и элементы ----
    peaks = read_peaks(path, sel.index.to_numpy(np.int64), ["ms2_mzs", "ms2_normalized_intensities"])
    rows = sel.join(peaks, how="left").reset_index()
    rows = rows.rename(columns={"ingest_lib": "lib", "normalized_smiles": "smiles"})
    items = gd.build_items(rows[["row_id", "key", "smiles", "form", "adduct", "instr", "ce", "src", "msg", "lib",
                                 "precursor_mz", "e_shift", "ms2_mzs", "ms2_normalized_intensities"]], cfg)
    gd.assert_disjoint(items["key"], items["form"], [v1, pseudo, v2], rep["v1"]["level"])
    names = gd.write_items(items, out, cfg.n_shards)
    log(f"элементы: {len(items)} ({items['src'].value_counts().to_dict()}), структур {items['key'].nunique()}, "
        f"val {int(items['val'].sum())} → {out}")
    # ---- V2 ----
    if len(v2c):
        rng = np.random.default_rng(cfg.seed + 1)
        gq = v2_queries(meta, v2a, art, path, rng, set(ho_libs) or None)
        no_q = set(v2a["molecule_id"]) - set(gq["molecule_id"]) if len(gq) else set(v2a["molecule_id"])
        if no_q:
            log(f"V2: без спектров запроса {len(no_q)} молекул — убраны")
            v2a = v2a[~v2a["molecule_id"].isin(no_q)]
            v2c = v2c[~v2c["molecule_id"].isin(no_q)]
        v2c.assign(set="valid", fold=-1, modes="v2").to_parquet(out / "v2_cands.parquet", index=False)
        v2a.to_parquet(out / "v2_answers.parquet", index=False)
        gq.to_parquet(out / "v2_queries.parquet", index=False)
    man = {"config": gd.config_dict(cfg), "train": {"path": str(path), "size": path.stat().st_size,
                                                    "sha256": gd.file_sha256(path) if args.sha else None,
                                                    "row_groups_read": args.limit_rg},
           "why": {str(k): int(v) for k, v in meta["why"].value_counts().items()},
           "exclusions": rep, "v1_splits": v1["splits"], "v1_required": v1["required"],
           "v1_forms_from_smiles": v1["forms_from_smiles"], "v1_cand_keys": v1["cand_cov"],
           "v2b_holdout_libs": ho_libs, "b_rows_holdout": int(is_ho.sum()),
           "v2_max_family": args.v2_max_family,
           "keys_sha": {s["name"]: gd.keys_sha(s["keys"]) for s in (v1, pseudo, v2)},
           "items": {"n": int(len(items)), "n_keys": int(items["key"].nunique()), "files": names,
                     "by_src": {str(k): int(v) for k, v in items["src"].value_counts().items()},
                     "by_msg": {str(k): int(v) for k, v in items["msg"].value_counts().items()},
                     "by_lib": {str(k): int(v) for k, v in items["lib"].value_counts().items()},
                     "by_ce": {str(k): int(v) for k, v in items["ce"].value_counts().head(20).items()},
                     "by_adduct": {str(k): int(v) for k, v in items["adduct"].value_counts().items()},
                     "by_instr": {str(k): int(v) for k, v in items["instr"].value_counts().items()},
                     "val": int(items["val"].sum()), "peaks_median": float(items["n_peaks"].median())},
           "v2": {"answers": {str(k): int(v) for k, v in v2a["split"].value_counts().items()},
                  "pairs": int(len(v2c))},
           "seconds": round(time.time() - T0)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str))
    log(f"манифест → {out / 'manifest.json'}")
    return man


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("items")
    i.add_argument("--out", default=None)
    i.add_argument("--pseudo", default=None, help="ответы псевдотеста: answers.csv или json {ключ: формула}")
    i.add_argument("--bc-tag", default="bc1")
    i.add_argument("--v2-a", type=int, default=1500)
    i.add_argument("--v2-b", type=int, default=1500)
    i.add_argument("--v2-iso", type=int, default=20)
    i.add_argument("--top-k", type=int, default=50)
    i.add_argument("--b-per-key", type=int, default=4)
    i.add_argument("--b-in-msg-share", type=float, default=0.2)
    i.add_argument("--max-excl-share", type=float, default=0.25)
    i.add_argument("--v2-max-family", type=int, default=50,
                   help="ответы V2 — из формул с ≤ стольких структур train (0 — без ограничения)")
    i.add_argument("--v2-min", type=int, default=300, help="меньше V2 не уменьшается (иначе — ошибка)")
    i.add_argument("--max-total-excl", type=float, default=0.35,
                   help="общая доля строк A / B, снятых исключениями (V1 + псевдотест + V2), не выше")
    i.add_argument("--v2b-holdout-libs", default=",".join(gd.B_HOLDOUT_LIBS),
                   help="библиотеки вне B (источник V2-B), через запятую; none — без отложенных библиотек")
    i.add_argument("--v1-splits", nargs="+", default=None,
                   help="обязательные сплиты V1 (по умолчанию — eval_sets из bc/<tag>/meta.json, иначе enveda npx nph "
                        "pcl npo)")
    i.add_argument("--min-cand-key-cov", type=float, default=0.999,
                   help="доля кандидатов блоков V1 с ключом метрики не ниже")
    i.add_argument("--jobs", type=int, default=4, help="процессов RDKit для ключей кандидатов")
    i.add_argument("--sum-ce", action="store_true", help="брать суммарные спектры (v1 — нет)")
    i.add_argument("--shards", type=int, default=16)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--limit-rg", type=int, default=None, help="только первые N row group (смоук)")
    i.add_argument("--sha", action="store_true", help="sha256 train.parquet в манифест (~10–20 с)")
    return ap


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    if args.cmd == "items":
        return cmd_items(args)


if __name__ == "__main__":
    main()
