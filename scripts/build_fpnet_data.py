"""Обучающие данные FPNet → artifacts/fpnet/data (загружается на Kaggle датасетом для обучения на GPU).

Строки: одномерные аддукты ([M…]±), структура не из валидационных сплитов (по ключу метрики и InChIKey14),
все спектры enveda-180 + публичные не более --cap на структуру (у популярных соединений их сотни).
Хранение: пики CSR (mz float32, it float16, топ-128 по интенсивности), метаданные строк, цели — упакованные
биты Morgan каноничного таутомера (morgan2048_taut.npy) по уникальным структурам.
Запуск: python scripts/build_fpnet_data.py --jobs 8   (~3 мин, ~1 ГБ)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import config, fpnet, io, library, validation

CE_EV = "collision_energy_ev"


def _encode_group(args):
    path, rg, local_rows = args
    _, t = next(io.iter_row_groups(path, [io.C_MZ, io.C_INT, io.C_PMZ, CE_EV], [rg]))
    off, mz = io.list_column(t, io.C_MZ)
    _, it = io.list_column(t, io.C_INT)
    pmz = t.column(io.C_PMZ).to_numpy()
    ev = t.column(CE_EV).to_pylist()
    lens, mzs, its, ces = [], [], [], []
    for i in local_rows:
        a, b = fpnet.top_peaks(mz[off[i]:off[i + 1]], it[off[i]:off[i + 1]], pmz[i])
        lens.append(len(a)); mzs.append(a); its.append(b); ces.append(fpnet.ce_features(ev[i]))
    return (rg, np.array(lens, np.int32), np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
            np.concatenate(its) if its else np.zeros(0, np.float16), np.array(ces, np.float32).reshape(-1, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cap", type=int, default=16, help="спектров на структуру у публичных библиотек")
    ap.add_argument("--min-peaks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp-file", default="morgan2048_taut.npy", help="биты целей (порядок строк keys.parquet)")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    t0 = time.time()
    art = config.artifacts_dir()
    out = art / "fpnet" / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(art / "baseline_cache" / "rows.parquet")
    st = pd.read_parquet(art / "structures.parquet")
    rows["key"] = library.row_metric_keys(rows, st)

    holdout = set()
    for f in sorted((art / "splits").glob("*.answers.json")):
        holdout |= validation.Split.load(art / "splits", f.name.removesuffix(".answers.json")).holdout_keys
    hold_ik = set(st.loc[st["metric_key"].isin(holdout), "inchikey14"])
    fp_keys = pd.read_parquet(art / "fp" / "keys.parquet", columns=["metric_key"])["metric_key"]
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys.to_numpy())

    ad = rows[io.C_ADDUCT].astype(str).str.strip()
    single = ad.map({a: fpnet.is_single_adduct(a) for a in ad.unique()}).to_numpy(bool)
    keep = (single & ~rows["key"].isin(holdout).to_numpy() & ~rows[io.C_IK14].isin(hold_ik).to_numpy()
            & rows["key"].isin(fp_row.index).to_numpy() & (rows["n_peaks"].to_numpy() >= args.min_peaks))
    env = (rows[io.C_LIB].astype(str) == "enveda-180").to_numpy()
    rng = np.random.default_rng(args.seed)
    cand = pd.DataFrame({"key": rows["key"].to_numpy(), "env": env, "r": rng.random(len(rows))})[keep]
    pub = cand[~cand["env"]].sort_values(["key", "r"])
    pub = pub[pub.groupby("key").cumcount() < args.cap]
    sel = np.sort(np.concatenate([cand.index[cand["env"]].to_numpy(), pub.index.to_numpy()]))
    print(f"строк: одномерных {single.sum()}, после исключения сплитов {keep.sum()}, после cap {len(sel)} "
          f"(enveda {env[sel].sum()}); сплитовых структур исключено {len(holdout)} ({time.time() - t0:.0f}s)")

    path = config.find_data_dir() / "train.parquet"
    pf = pq.ParquetFile(path)
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    tasks = [(str(path), rg, (sel[(sel >= starts[rg]) & (sel < starts[rg + 1])] - starts[rg]))
             for rg in range(pf.num_row_groups)]
    with mp.get_context("spawn").Pool(args.jobs) as p:
        res = sorted(p.map(_encode_group, tasks), key=lambda r: r[0])
    lens = np.concatenate([r[1] for r in res])
    ok = lens >= args.min_peaks          # после отсечения пиков выше прекурсора
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mz, it = np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res])
    ce = np.concatenate([r[4] for r in res])

    r = rows.loc[sel]
    keys_u, tgt = np.unique(r["key"].to_numpy(), return_inverse=True)
    fps = np.load(art / "fp" / args.fp_file, mmap_mode="r")
    targets = np.ascontiguousarray(fps[fp_row.loc[keys_u].to_numpy()]).view(np.uint8)
    instr_map = {s: fpnet.instrument_code(s) for s in r[io.C_INSTR].astype(str).unique()}
    meta = pd.DataFrame({
        "row_id": sel, "pmz": r[io.C_PMZ].to_numpy(np.float64),
        "adduct": ad.loc[sel].map(fpnet.adduct_code).to_numpy(np.int8),
        "instr": r[io.C_INSTR].astype(str).map(instr_map).to_numpy(np.int8),
        "pol": (~ad.loc[sel].str.endswith("-")).to_numpy(np.int8),
        "fold": fpnet.fold_of(r["key"]), "target": tgt.astype(np.int32), "env": env[sel].astype(np.int8),
        "n_peaks": lens, "ok": ok})
    np.save(out / "offsets.npy", offsets)
    np.save(out / "mz.npy", mz)
    np.save(out / "it.npy", it)
    np.save(out / "ce.npy", ce)
    np.save(out / "targets.npy", targets)
    meta.to_parquet(out / "meta.parquet")
    pd.DataFrame({"metric_key": keys_u}).to_parquet(out / "target_keys.parquet")
    inst_tab = r[io.C_INSTR].astype(str).value_counts().rename("n").to_frame().assign(
        code=lambda d: d.index.map(instr_map).map(lambda c: fpnet.INSTRUMENTS[c]))
    (out / "info.json").write_text(json.dumps({
        "rows": int(len(meta)), "ok": int(ok.sum()), "structures": int(len(keys_u)), "peaks": int(len(mz)),
        "cap": args.cap, "fp_file": args.fp_file, "holdout_structures": len(holdout), "adducts": fpnet.ADDUCTS,
        "instruments": fpnet.INSTRUMENTS, "fold_rows": meta["fold"].value_counts().sort_index().tolist()},
        indent=1))
    print(inst_tab.groupby("code")["n"].sum().sort_values(ascending=False).to_string())
    print(inst_tab.head(40).to_string())
    bits = np.unpackbits(targets, axis=1, bitorder="little")
    print(f"{len(meta)} строк ({ok.sum()} с ≥{args.min_peaks} пиками), {len(keys_u)} структур, {len(mz)} пиков, "
          f"бит на структуру {bits.sum(1).mean():.1f}, пустых целей {(bits.sum(1) == 0).sum()}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
