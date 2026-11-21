"""Шаг 2 проверки «свои синтетические спектры как обучающие данные» (EXPERIMENTS §161): данные обучения MSNet с добавкой
предсказанных спектров.

  .venv/bin/python scripts/sim_build_data.py B [--token orbitrap]    # → /mnt/raid/ashot/gen/fpnet_data_simB
  .venv/bin/python scripts/sim_build_data.py C                       # то же, но спектры атласа приписаны чужим структурам

База — /mnt/raid/ashot/gen/fpnet_data_pc (реальные спектры train, негативы — изомеры PubChem). Добавляются спектры атласа ICEBERG
для природных структур train, у которых в кэше есть [M+H]+: на структуру три одиночные энергии, ближайшие к 20 / 40 / 60 эВ, и их
сумма (как суммарный спектр «20,40,60» теста). Строки симуляции получают fold = 1, то есть всегда попадают в обучение модели фолда 0;
реальные спектры структур фолда 0 остаются в контроле. Так модель B видит структуры фолда 0 только через симуляцию — как видела бы
структуры теста. Вариант C — контроль «приора»: те же структуры-цели, но спектры переставлены между структурами (прирост C над
базой — запоминание структур, а не чтение спектров; польза симуляции = B − C).
Спектры атласа — выход модели, обученной на NIST'23: только локальный замер осуществимости, в отправку не идут.
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
from casmi import fpnet  # noqa: E402

BASE = Path("/mnt/raid/ashot/gen/fpnet_data_pc")
NP = "/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet"
K = fpnet.K_PEAKS


def agg(peaks):
    d = {}
    for mz, v in peaks:
        k = round(mz, 4)
        d[k] = d.get(k, 0.0) + v
    ks = sorted(d)
    return np.array(ks), np.array([d[k] for k in ks])


def sim_rows(rec):
    """Запись атласа → [(mz, it, ce-признаки)]: энергии, ближайшие к 20 / 40 / 60 эВ, и их сумма (максимум по m/z после нормировки)."""
    sp = sorted(((float(e), p) for e, p in rec["spectra"] if p), key=lambda x: x[0])
    if not sp:
        return []
    es = np.array([e for e, _ in sp])
    pick = sorted({int(np.argmin(np.abs(es - t))) for t in (20.0, 40.0, 60.0)})
    out, d = [], {}
    for i in pick:
        mz, it = agg(sp[i][1])
        out.append((mz, it, [es[i] / 100, es[i] / 100, es[i] / 100, 1.0]))
        for m, v in zip(mz, it / (it.max() or 1.0)):
            k = round(float(m), 2)
            d[k] = max(d.get(k, 0.0), v)
    if len(pick) > 1:
        ks = sorted(d)
        e = es[pick]
        out.append((np.array(ks), np.array([d[k] for k in ks]), [e.mean() / 100, e.min() / 100, e.max() / 100, 1.0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["B", "C"])
    ap.add_argument("--token", default="orbitrap")
    a = ap.parse_args()
    out = Path(f"/mnt/raid/ashot/gen/fpnet_data_sim{a.variant}")
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((BASE / "info.json").read_text())
    tok, H = info["instruments"].index(a.token), fpnet.adduct_code("[M+H]+")
    meta = pd.read_parquet(BASE / "meta.parquet")
    keys = pd.read_parquet(BASE / "target_keys.parquet").metric_key
    tix = pd.Series(np.arange(len(keys)), index=keys.values)
    n = pd.read_parquet(NP, columns=["scorer_key", "smiles", "in_casmi_train", "mono_mass", "n_organisms"])
    n = n[n.in_casmi_train & n.mono_mass.between(100, 1200) & n.scorer_key.isin(tix.index)]
    n = n.sort_values("n_organisms", ascending=False).drop_duplicates("scorer_key")
    recs = []
    for key, s in zip(n.scorer_key, n.smiles):
        p = A.path(s, "[M+H]+")
        if not p.exists():
            continue
        rec = json.load(gzip.open(p, "rt"))
        if rec.get("ok") and rec.get("spectra") and rec.get("precursor_mz"):
            rows = sim_rows(rec)
            if rows:
                recs.append((int(tix[key]), float(rec["precursor_mz"]), rows))
    tg = np.array([r[0] for r in recs])
    folds = fpnet.fold_of(keys.values[tg])
    print(f"структур с симуляцией: {len(recs)} (по фолдам {np.bincount(folds, minlength=4).tolist()}), строк {sum(len(r[2]) for r in recs)}", flush=True)
    assign = tg.copy()
    if a.variant == "C":            # перестановка без неподвижных точек: спектры структуры i получает структура assign[i]
        perm = np.random.default_rng(0).permutation(len(tg))
        perm = np.where(perm == np.arange(len(tg)), np.roll(perm, 1), perm)
        assign = tg[perm]
        assert (assign != tg).mean() > 0.999
    mzs, its, lens, rows = [], [], [], []
    for (t, pmz, sr), t_as in zip(recs, assign):
        for mz, it, ce in sr:
            x, y = fpnet.top_peaks(mz, it, pmz, K)
            if len(x) < 3:
                continue
            mzs.append(x), its.append(y), lens.append(len(x))
            rows.append(dict(pmz=pmz, adduct=H, instr=tok, pol=1, fold=1, target=int(t_as), env=0, n_peaks=len(x), ok=True, ce=ce))
    add = pd.DataFrame(rows)
    off = np.load(BASE / "offsets.npy")
    new_off = off[-1] + np.concatenate([[0], np.cumsum(lens)])
    np.save(out / "offsets.npy", np.concatenate([off[:-1], new_off]).astype(np.int64))
    np.save(out / "mz.npy", np.concatenate([np.load(BASE / "mz.npy", mmap_mode="r")] + mzs).astype(np.float32))
    np.save(out / "it.npy", np.concatenate([np.load(BASE / "it.npy", mmap_mode="r")] + its).astype(np.float16))
    np.save(out / "ce.npy", np.concatenate([np.load(BASE / "ce.npy"), np.array(add.ce.tolist(), np.float32)]))
    add = add.drop(columns="ce")
    add["row_id"] = np.arange(len(add)) + int(meta.row_id.max()) + 1
    m2 = pd.concat([meta, add[meta.columns].astype(meta.dtypes.to_dict())], ignore_index=True)
    m2.to_parquet(out / "meta.parquet")
    for f in ("targets.npy", "target_keys.parquet", "decoy_idx.npy", "decoy_fps.npy", "info.json", "decoys_pc.json"):
        if not (out / f).exists():
            os.symlink((BASE / f).resolve(), out / f)
    pd.DataFrame({"target": tg, "fold": folds}).to_parquet(out / "sim_structures.parquet")
    print(f"{out}: строк {len(meta)} + {len(add)} симуляции (токен {a.token}), пиков на строку симуляции (медиана) {int(np.median(lens))}; "
          f"структур фолда 0 только с симуляцией в обучении: {int((folds == 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
