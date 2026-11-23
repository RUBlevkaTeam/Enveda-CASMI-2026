"""Обучение SPRIOR (EXPERIMENTS §178): регрессоры «структура → величина формы спектра» на Enveda-180.

  .venv/bin/python scripts/sprior_train.py [--structures 80000] [--out /mnt/raid/ashot/gen/sprior/v1]

Шаги: (1) поток по train.parquet (по группам строк, без загрузки целиком): спектры `enveda-180`, аддукты [M+H]+ / [M-H]-, энергии
20 / 40 / 60 эВ и суммарный «20,40,60»; величины casmi.sprior.observables → /mnt/raid/ashot/gen/sprior/rows.parquet;
(2) случайные N структур, 80% — обучение, 20% — отложенные (sd остатков и проверка); (3) LightGBM на (аддукт, энергия, величина);
(4) показатель публичных авторов на отложенных: у какой доли изомеров той же формулы правдоподобие ниже, чем у верной структуры.
Модели — текстовые файлы LightGBM + meta.json; их читает casmi.sprior.Model (и ячейка кернела).
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import sprior  # noqa: E402

G = Path("/mnt/raid/ashot/gen/sprior")


def collect():
    out = G / "rows.parquet"
    if out.exists():
        return pd.read_parquet(out)
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    rows, t0 = [], time.time()
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols).to_pandas()
        t = t[(t.ingest_lib == "enveda-180") & t.adduct.isin(sprior.ADDUCTS)]
        for r in t.itertuples():
            ce = sprior.ce_tag(r.collision_energy_ev)
            if ce is None:
                continue
            o = sprior.observables(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if o is not None:
                rows.append((r.inchikey14, r.normalized_smiles, r.adduct, ce, o["lsurv"], o["entropy"], o["lnpk"]))
        print(f"группа {g + 1}/{pf.num_row_groups}: строк {len(rows)} ({time.time() - t0:.0f} с)", flush=True)
    d = pd.DataFrame(rows, columns=["key", "smiles", "adduct", "ce", *sprior.OBS])
    d.to_parquet(out)
    return d


def formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def main():
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", type=int, default=80000)
    ap.add_argument("--out", default=str(G / "v1"))
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    G.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = collect()
    print("строк", len(d), "структур", d.key.nunique(), d.groupby(["adduct", "ce"]).size().to_dict(), flush=True)
    sm = d.drop_duplicates("key").set_index("key").smiles
    keys = sm.index.to_series().sample(frac=1, random_state=0).tolist()[:a.structures]
    with Pool(a.jobs) as p:
        F = p.map(sprior.features, [sm[k] for k in keys], chunksize=500)
        fm = p.map(formula, [sm[k] for k in keys], chunksize=500)
    ok = [i for i, f in enumerate(F) if f is not None]
    X = np.stack([F[i] for i in ok])
    K = [keys[i] for i in ok]
    form = {keys[i]: fm[i] for i in ok}
    idx = {k: i for i, k in enumerate(K)}
    ntr = int(0.8 * len(K))
    trk, tek = set(K[:ntr]), K[ntr:]
    tes = set(tek)
    meta = dict(version=sprior.VERSION, nbits=sprior.NBITS, structures=len(K), train=ntr, models={})
    pred, obs = {}, {}
    for ad in sprior.ADDUCTS:
        for ce in ("20", "40", "60", "sum"):
            sub = d[(d.adduct == ad) & (d.ce == ce) & d.key.isin(idx)]
            if sub.key.nunique() < 3000:
                print(f"{ad} {ce}: структур {sub.key.nunique()} — пропуск", flush=True)
                continue
            for ob in sprior.OBS:
                y = sub.groupby("key")[ob].mean()
                tr = [k for k in y.index if k in trk]
                te = [k for k in y.index if k in tes]
                m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                                      min_child_samples=20, verbose=-1, n_jobs=a.jobs, random_state=0)
                m.fit(X[[idx[k] for k in tr]], y[tr].values)
                pr = m.predict(X)
                res = y[te].values - pr[[idx[k] for k in te]]
                sd = float(np.std(res))
                name = f"{'pos' if ad == '[M+H]+' else 'neg'}_{ce}_{ob}.txt"
                m.booster_.save_model(str(out / name))
                rho = float(pd.Series(pr[[idx[k] for k in te]]).corr(pd.Series(y[te].values), method="spearman"))
                meta["models"][f"{ad}|{ce}|{ob}"] = dict(file=name, sd=sd, n_train=len(tr), n_test=len(te), spearman=round(rho, 3))
                pred[(ad, ce, ob)], obs[(ad, ce, ob)] = pr, y.to_dict()
                print(f"{ad} {ce} {ob}: обучение {len(tr)}, отложено {len(te)}, sd {sd:.3f}, корреляция {rho:.3f}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    # показатель на отложенных: верная структура выше доли изомеров той же формулы (среди всех структур выборки)
    byf = {}
    for k in K:
        byf.setdefault(form[k], []).append(k)
    rng = np.random.default_rng(0)
    res = {o: [] for o in (*sprior.OBS, "все три")}
    for q in tek:
        iso = [k for k in byf.get(form[q], []) if k != q]
        if len(iso) < 2:
            continue
        ix = [idx[q]] + [idx[k] for k in iso]
        tot = {o: np.zeros(len(ix)) for o in sprior.OBS}
        for (ad, ce, ob), pr in pred.items():
            yq = obs[(ad, ce, ob)].get(q)
            if yq is not None:
                sd = meta["models"][f"{ad}|{ce}|{ob}"]["sd"]
                tot[ob] += -((yq - pr[ix]) ** 2) / (2 * sd * sd)
        tot["все три"] = sum(tot[o] for o in sprior.OBS)
        for o, v in tot.items():
            res[o].append(float((v[1:] < v[0]).mean() + 0.5 * (v[1:] == v[0]).mean()))
    for o, v in res.items():
        v = np.array(v)
        b = v[rng.integers(0, len(v), size=(2000, len(v)))].mean(1)
        print(f"отложенные структуры с ≥ 2 изомерами: {len(v)} | {o:8s} верная выше {100 * v.mean():.1f}% изомеров [{100 * np.percentile(b, 2.5):.1f}; {100 * np.percentile(b, 97.5):.1f}]")
    print("модели →", out, "файлов", len(meta["models"]))


if __name__ == "__main__":
    main()
