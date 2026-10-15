"""Данные для обучения FPNet prvsiyan (WP8a): наша подготовка под опубликованный TRAIN_SCRIPT_SRC (casmi.pv_fpmodel).

Вход: train.parquet; COCONUT prvsiyan (каталог с coco_fp.npy, coco_mass.npy, coco_meta.pkl, fp_bits.npy — 6 930 бит,
датасет prvsiyan/coconut-casmi26-candidates, CC BY 4.0); таблица структур (normalized_smiles, metric_key, inchikey14);
запросы наших валидационных сплитов (*.parquet с колонкой metric_key: enveda, npx, nph, pcl, npo).
Выход (--out) — раскладка, которую читает pv_fpmodel.Data (--spec <out>/ds/spec.npz --fpdir <out>/up_train --pooldir <out>):
  ds/spec.npz           off (n+1), mz, it — пики pv_fpmodel.prep_peaks (≤128, √интенсивности, по возрастанию m/z),
                        prec, ad (ADDUCT_IX, прочие → <unk>), ins (instr_family), ce (средняя |энергия|, −1 — нет;
                        Data подставит 25 как инференс), mode (+1/−1), six (индекс структуры), is_val, is_val_f0..f3,
                        row (номер строки train.parquet — для сборки строк ранкера WP8b)
  up_train/fp_meta.pkl  {nbits, keys} (+ справочно metric_keys, fold, val по структурам)
  pool_meta.pkl {keys, smiles, nbits}, pool_mass.npy, pool_fp.npy — пул COCONUT ∪ структуры train (как build_pool
                        движка E006; ChEBI/LIPID MAPS — только с --bio), фингерпринт по рецепту fp_and_mass
                        (ECFP4 4096 ‖ ECFP6 4096 ‖ RDKitFP 2048 ‖ MACCS 167)[fp_bits], биты упакованы, строки по массе
  info.json             счётчики
Ключ структуры — колонка inchikey14 (ею E006 связывает train с пулом на инференсе; структура, уже есть в COCONUT,
берёт его фингерпринт — так же, как на инференсе). Спектры: все строки train с ≥ --min-peaks пиками после prep_peaks
и структурой в пуле (аддукты [2M…] тоже: они есть в ADDUCT_LIST); --cap N — не больше N спектров на структуру вне
enveda-180 (по умолчанию без ограничения).
is_val (на уровне структуры): структуры наших валидационных сплитов по ключу метрики или InChIKey14 (как
build_fpnet_data.py) — ни в каком обучении не участвуют и служат контролем hardneg-top1 полных моделей.
is_val_f<k> = is_val ∪ фолд IK14 k (crc32(ключ метрики) % 4, как casmi.fpnet.fold_of) — для holdout-моделей WP8b.
Зависимости — только numpy/pandas/pyarrow/RDKit и casmi.pv_fpmodel: кернел scripts/prepare_kaggle_pvfp.py
встраивает оба файла. Рецепт fp_and_mass — из публичного кода prvsiyan (Apache-2.0), как в pv/casmi_engine E006.
Запуск (Kaggle CPU, 4 ядра, ~20–40 мин, пик ОЗУ ~10 ГБ):
  python build_pv_fpdata.py --train …/train.parquet --coco <каталог coco_fp.npy> --structures …/structures.parquet
                            --splits …/enveda.parquet … --out /kaggle/working/pvfp --jobs 4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import pv_fpmodel as pvm

N_FOLDS = 4
ENVEDA_LIB = "enveda-180"
COLS = ["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "precursor_mz", "ionization_mode",
        "instrument_type", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]


def fold_of(keys) -> np.ndarray:
    """Фолд IK14 структуры: crc32(ключ метрики) % 4 — как casmi.fpnet.fold_of и фолды LTR."""
    return np.array([zlib.crc32(str(k).encode()) % N_FOLDS for k in keys], np.int8)


def parse_ce(v) -> float:
    """collision_energy_ev (число или список; у суммарного спектра [20, 40, 60]) → средняя |энергия|, как parse_ce
    движка E006 на инференсе; нет энергии → −1 (Data.batch подставит 25.0, как инференс)."""
    try:
        a = np.abs(np.atleast_1d(np.asarray(v, float)))
    except (TypeError, ValueError):
        return -1.0
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else -1.0


def _flat(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """list-колонка arrow → (смещения строк в values, values float64)."""
    c = col.combine_chunks()
    return c.offsets.to_numpy().astype(np.int64), c.values.to_numpy(zero_copy_only=False).astype(np.float64)


def encode_table(t: pa.Table) -> dict:
    """Строки train → пики prep_peaks и признаки строки в кодировке pv_fpmodel (как их видит модель на инференсе)."""
    om, vm = _flat(t.column("ms2_mzs"))
    oi, vi = _flat(t.column("ms2_normalized_intensities"))
    prec = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    lens, mzs, its = [], [], []
    for i in range(t.num_rows):
        a, b = pvm.prep_peaks(vm[om[i]:om[i + 1]], vi[oi[i]:oi[i + 1]], prec[i])
        lens.append(len(a)); mzs.append(a); its.append(b)
    s = lambda c: t.column(c).cast(pa.string()).to_pylist()  # noqa: E731
    unk = pvm.ADDUCT_IX["<unk>"]
    return dict(
        lens=np.array(lens, np.int32),
        mz=np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
        it=np.concatenate(its) if its else np.zeros(0, np.float32),
        prec=prec.astype(np.float32),
        ad=np.array([pvm.ADDUCT_IX.get(str(a), unk) for a in s("adduct")], np.int16),
        ins=np.array([pvm.instr_family(x) for x in s("instrument_type")], np.int8),
        ce=np.array([parse_ce(v) for v in t.column("collision_energy_ev").to_pylist()], np.float32),
        mode=np.array([1.0 if m == "positive" else -1.0 for m in s("ionization_mode")], np.float32),
        ik=np.array(s("inchikey14"), dtype=object), smi=np.array(s("normalized_smiles"), dtype=object),
        env=np.array([x == ENVEDA_LIB for x in s("ingest_lib")], bool))


def _encode_group(task: tuple[str, int]) -> tuple[int, dict]:
    path, rg = task
    return rg, encode_table(pq.ParquetFile(path).read_row_group(rg, columns=COLS))


# ---------------------------------------------------------------------------------------------
# фингерпринт пула: рецепт prvsiyan fp_and_mass (Apache-2.0), как build_pool E006
# ---------------------------------------------------------------------------------------------
_g: dict = {}


def _fp_init(bits_path: str) -> None:
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _g["bits"] = np.load(bits_path)
    _g["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)


def fp_and_mass(smi):
    """SMILES → (упакованные биты fp_bits, точная масса) или None (как fp_and_mass движка E006)."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        fp = np.concatenate([_g["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             _g["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),
                             np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[_g["bits"]]
        return np.packbits(fp), float(ExactMolWt(m))
    except Exception:
        return None


def _map(fn, items, jobs, chunksize, initializer=None, initargs=()):
    """map по процессам (spawn: пулы с тяжёлой инициализацией, CLAUDE.md) или в процессе при jobs ≤ 1."""
    if jobs <= 1 or len(items) <= 1:
        if initializer:
            initializer(*initargs)
        return [fn(x) for x in items]
    with mp.get_context("spawn").Pool(min(jobs, len(items)), initializer=initializer, initargs=initargs) as p:
        return p.map(fn, items, chunksize=chunksize)


def _load_db(d: Path, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """База prvsiyan (coco_* / bio_*): ключи, SMILES, упакованные биты, массы."""
    meta = pickle.load(open(d / f"{prefix}_meta.pkl", "rb"))
    return (np.asarray(meta["keys"], dtype=object), np.asarray(meta["smiles"], dtype=object),
            np.load(d / f"{prefix}_fp.npy"), np.load(d / f"{prefix}_mass.npy").astype(np.float64))


def build_pool(ik: np.ndarray, smi: np.ndarray, coco: Path, bio: Path | None, jobs: int) -> dict:
    """Пул = COCONUT [∪ ChEBI/LIPID MAPS] ∪ структуры train (первый SMILES на InChIKey14, которых нет в базах).
    Ключи уникальны (первое вхождение), строки по возрастанию точной массы (sample_negs ищет окно бинпоиском)."""
    bits_path = coco / "fp_bits.npy"
    nbits = len(np.load(bits_path))
    keys, smis, fps, mass = _load_db(coco, "coco")
    nbytes = (nbits + 7) // 8
    assert fps.shape[1] == nbytes, (fps.shape, nbits)
    n_coco = len(keys)
    if bio is not None:
        bk, bs, bf, bm = _load_db(bio, "bio")
        new = ~pd.Series(bk).isin(set(keys)).to_numpy()
        keys, smis = np.concatenate([keys, bk[new]]), np.concatenate([smis, bs[new]])
        fps, mass = np.vstack([fps, bf[new]]), np.concatenate([mass, bm[new]])
    tr = pd.DataFrame({"ik": ik, "smi": smi}).dropna().drop_duplicates("ik")
    tr = tr[~tr["ik"].isin(set(keys))]
    res = _map(fp_and_mass, list(tr["smi"]), jobs, 500, _fp_init, (str(bits_path),))
    ok = np.array([r is not None for r in res], bool)
    if ok.any():
        fps = np.vstack([fps, np.stack([r[0] for r in res if r is not None])])
        mass = np.concatenate([mass, np.array([r[1] for r in res if r is not None])])
        keys = np.concatenate([keys, tr["ik"].to_numpy(object)[ok]])
        smis = np.concatenate([smis, tr["smi"].to_numpy(object)[ok]])
    good = np.isfinite(mass) & pd.notna(keys)
    good &= ~pd.Series(keys).duplicated().to_numpy()
    idx = np.flatnonzero(good)
    idx = idx[np.argsort(mass[idx], kind="mergesort")]
    return dict(keys=keys[idx], smiles=smis[idx], fp=np.ascontiguousarray(fps[idx]), mass=mass[idx], nbits=nbits,
                n_coco=n_coco, n_bio=int(len(keys) - n_coco - ok.sum()), n_train_fp=int(ok.sum()),
                n_train_fail=int((~ok).sum()))


def holdout_keys(split_paths: list[str]) -> tuple[set, dict]:
    """Ключи метрики структур валидационных сплитов (колонка metric_key запросов) → (множество, {сплит: число})."""
    keys, per = set(), {}
    for p in split_paths:
        k = set(pd.read_parquet(p, columns=["metric_key"])["metric_key"].dropna())
        per[Path(p).name] = len(k)
        keys |= k
    return keys, per


def struct_any(six: np.ndarray, flag: np.ndarray, n: int) -> np.ndarray:
    """Флаг структуры = есть хотя бы одна строка с флагом."""
    return np.bincount(six, weights=flag.astype(np.float64), minlength=n) > 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True, help="train.parquet")
    ap.add_argument("--coco", required=True, help="каталог prvsiyan/coconut-casmi26-candidates (coco_*, fp_bits.npy)")
    ap.add_argument("--bio", default=None, help="каталог prvsiyan/chebi-lipidmaps-casmi26 (bio_*): добавить в пул")
    ap.add_argument("--structures", required=True, help="parquet: normalized_smiles, metric_key, inchikey14")
    ap.add_argument("--splits", nargs="*", default=[], help="запросы валидационных сплитов (*.parquet, metric_key)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--cap", type=int, default=0, help="спектров на структуру вне enveda-180 (0 — все)")
    ap.add_argument("--min-peaks", type=int, default=1, help="пиков после prep_peaks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-rg", type=int, default=0, help="только первые N row group (проверка)")
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out)
    (out / "ds").mkdir(parents=True, exist_ok=True)
    (out / "up_train").mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(args.train)
    rgs = list(range(pf.num_row_groups))[: args.limit_rg or None]
    res = sorted(_map(_encode_group, [(args.train, rg) for rg in rgs], args.jobs, 1), key=lambda r: r[0])
    S = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    S["row"] = np.concatenate([starts[rg] + np.arange(len(r["lens"])) for rg, r in res]).astype(np.int64)
    del res
    n_rows = len(S["lens"])
    print(f"строк {n_rows}, пиков после prep_peaks {len(S['mz'])} ({time.time() - t0:.0f}s)", flush=True)

    P = build_pool(S["ik"], S["smi"], Path(args.coco), Path(args.bio) if args.bio else None, args.jobs)
    print(f"пул {len(P['keys'])} (COCONUT {P['n_coco']}, bio {P['n_bio']}, train {P['n_train_fp']}, "
          f"не разобрано RDKit {P['n_train_fail']}), {P['nbits']} бит ({time.time() - t0:.0f}s)", flush=True)

    in_pool = pd.Index(P["keys"]).get_indexer(pd.Series(S["ik"], dtype=object)) >= 0
    keep = (S["lens"] >= args.min_peaks) & np.isfinite(S["prec"]) & in_pool
    n_keep0 = int(keep.sum())
    if args.cap > 0:
        rng = np.random.default_rng(args.seed)
        c = pd.DataFrame({"ik": S["ik"], "r": rng.random(n_rows)})[keep & ~S["env"]].sort_values(["ik", "r"])
        drop = c.index[c.groupby("ik").cumcount() >= args.cap].to_numpy()
        keep[drop] = False
    rows = np.flatnonzero(keep)
    skeys, six = np.unique(S["ik"][rows].astype(str), return_inverse=True)
    six = six.astype(np.int64)

    st = pd.read_parquet(args.structures, columns=["normalized_smiles", "metric_key", "inchikey14"])
    mk_by_smi = pd.Series(st["metric_key"].to_numpy(), index=st["normalized_smiles"].to_numpy())
    mk_by_smi = mk_by_smi[~mk_by_smi.index.duplicated()]
    mk = pd.Series(S["smi"][rows], dtype=object).map(mk_by_smi)
    n_nokey = int(mk.isna().sum())
    mk = mk.fillna(pd.Series(S["ik"][rows], dtype=object)).to_numpy(object)   # нет в таблице → InChIKey14
    hold, per_split = holdout_keys(args.splits)
    hold_ik = set(st.loc[st["metric_key"].isin(hold), "inchikey14"])
    row_val = pd.Series(mk).isin(hold).to_numpy() | pd.Series(S["ik"][rows]).isin(hold_ik).to_numpy()
    ns = len(skeys)
    val_s = struct_any(six, row_val, ns)
    row_fold = fold_of(mk)
    fold_s = [struct_any(six, row_fold == k, ns) for k in range(N_FOLDS)]
    first = np.unique(six, return_index=True)[1]          # ключ метрики структуры — у первой её строки
    s_mk, s_fold = mk[first], row_fold[first]

    lens = S["lens"].astype(np.int64)
    pk = np.repeat(keep, lens)
    off = np.concatenate([[0], np.cumsum(lens[rows])]).astype(np.int64)
    spec = dict(off=off, mz=S["mz"][pk].astype(np.float32), it=S["it"][pk].astype(np.float32),
                prec=S["prec"][rows], ad=S["ad"][rows], ins=S["ins"][rows], ce=S["ce"][rows], mode=S["mode"][rows],
                six=six, is_val=val_s[six], row=S["row"][rows],
                **{f"is_val_f{k}": (val_s | fold_s[k])[six] for k in range(N_FOLDS)})
    n_env = int(S["env"][rows].sum())
    del S, pk
    np.savez(out / "ds" / "spec.npz", **spec)
    pickle.dump({"nbits": P["nbits"], "keys": skeys.tolist(), "metric_keys": s_mk.tolist(), "fold": s_fold,
                 "val": val_s}, open(out / "up_train" / "fp_meta.pkl", "wb"))
    pickle.dump({"keys": P["keys"].tolist(), "smiles": P["smiles"].tolist(), "nbits": P["nbits"]},
                open(out / "pool_meta.pkl", "wb"))
    np.save(out / "pool_mass.npy", P["mass"])
    np.save(out / "pool_fp.npy", P["fp"])
    info = {
        "rows_train": n_rows, "rows_in_pool_with_peaks": n_keep0, "spectra": int(len(rows)), "peaks": int(off[-1]),
        "structures": ns, "cap": args.cap, "min_peaks": args.min_peaks, "nbits": P["nbits"],
        "pool": int(len(P["keys"])), "pool_coconut": P["n_coco"], "pool_bio": P["n_bio"],
        "pool_train_fp": P["n_train_fp"], "pool_train_rdkit_fail": P["n_train_fail"],
        "val_structures": int(val_s.sum()), "val_spectra": int(spec["is_val"].sum()),
        "holdout_keys": len(hold), "splits": per_split, "rows_without_metric_key": n_nokey,
        "fold_structures": [int(f.sum()) for f in fold_s],
        "is_val_f_spectra": [int(spec[f"is_val_f{k}"].sum()) for k in range(N_FOLDS)],
        "enveda_spectra": n_env, "seconds": round(time.time() - t0)}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
