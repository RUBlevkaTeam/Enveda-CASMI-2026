"""Проверки SPRIOR перед отправкой (EXPERIMENTS §180).

  .venv/bin/python scripts/sprior_eval.py [--model /mnt/raid/ashot/gen/sprior/v1]

1. Перенос на природные соединения: 250 структур `enveda-np-examples` (timsTOF, в train; модель на них не училась — она учится
   только на `enveda-180`). Для каждой — изомеры той же формулы из таблицы NP; показатель «верная выше доли изомеров».
2. Списки базы на R1t (Enveda-180 вне train, timsTOF; стадия `pre_apex_extlib`): перестановка мест 2–25 в форме APRIOR
   (−1.5 ln(место) + λ · правдоподобие, лидер на месте) и осторожная замена лидера: первый по правдоподобию среди мест 2–5 встаёт
   первым, если его правдоподобие выше, чем у лидера, на порог T.
R1h / R1k / R1n для списков не годятся: их спектры не timsTOF и энергии не 20 / 40 / 60.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import sprior  # noqa: E402


def feats_of(smiles, jobs=10):
    with Pool(jobs) as p:
        f = p.map(sprior.features, smiles, chunksize=200)
    return f


def np_examples(model):
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    rows = [t[t.ingest_lib == "enveda-np-examples"] for t in (pf.read_row_group(g, columns=cols).to_pandas() for g in range(pf.num_row_groups))]
    d = pd.concat([r for r in rows if len(r)])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "smiles", "formula"]).drop_duplicates("ik14")
    byf = n.groupby("formula")
    rng = np.random.default_rng(0)
    res = {o: [] for o in (*sprior.OBS, "все три")}
    used = 0
    for key, g in d.groupby("inchikey14"):
        sp = model.molecule_spectra(g.to_dict("records"))
        f = str(g.molecular_formula.iloc[0])
        if not sp or f not in byf.groups:
            continue
        iso = byf.get_group(f)
        iso = iso[iso.ik14 != key]
        if len(iso) < 2:
            continue
        if len(iso) > 200:
            iso = iso.sample(200, random_state=0)
        fs = [sprior.features(s) for s in [g.normalized_smiles.iloc[0]] + iso.smiles.tolist()]
        if fs[0] is None:
            continue
        X = np.stack([x for x in fs if x is not None])
        used += 1
        tot = {o: model.loglik(sp, X, obs=(o,)) for o in sprior.OBS}
        tot["все три"] = sum(tot[o] for o in sprior.OBS)
        for o, v in tot.items():
            res[o].append(float((v[1:] < v[0]).mean() + 0.5 * (v[1:] == v[0]).mean()))
    print(f"== природные примеры Enveda (timsTOF): структур со спектрами под модели и ≥ 2 изомерами в таблице NP: {used} из {d.inchikey14.nunique()}")
    for o, v in res.items():
        v = np.array(v)
        b = v[rng.integers(0, len(v), size=(4000, len(v)))].mean(1)
        print(f"   {o:8s} верная выше {100 * v.mean():.1f}% изомеров [{100 * np.percentile(b, 2.5):.1f}; {100 * np.percentile(b, 97.5):.1f}]")


def lists_r1t(model):
    run, af = P.SETS["t"]
    run = ROOT / run
    ans = P.answers(af)
    sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    sub = sub[sub.molecule_id.astype(str).str.startswith("r1t_")]
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    te = te.assign(_m=te.molecule_id.astype(str))
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
    ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    uniq = sorted({x for v in sub.smiles for x in v.split(";") if x})
    F = dict(zip(uniq, feats_of(uniq)))
    rows = []
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        c = [x for x in v.split(";") if x and F.get(x) is not None]
        sp = model.molecule_spectra(te[te._m == m].to_dict("records"))
        if not sp or len(c) < 2 or m not in ans:
            continue
        ll = model.loglik(sp, np.stack([F[x] for x in c]))
        ks = [kc.get(x) for x in c]
        rows.append(dict(m=m, c=c, ks=ks, ll=ll, i0=ks.index(ans[m]) if ans[m] in ks else -1, lib=lib.get(m, 0.0), nsp=len(sp)))
    n = len(rows)
    rr = lambda i: 1 / (i + 1) if i >= 0 else 0.0  # noqa: E731
    base = sum(rr(r["i0"]) for r in rows)
    print(f"\n== R1t, списки базы: молекул со спектрами под модели {n} из {len(sub)}; сумма RR {base:.2f}, лидер верен у {sum(r['i0'] == 0 for r in rows)}, ответ на 2-м у {sum(r['i0'] == 1 for r in rows)}, на 3–25 у {sum(r['i0'] > 1 for r in rows)}")
    for lam in (0.25, 0.5, 1.0, 2.0):
        tot, up, dn = 0.0, 0, 0
        for r in rows:
            o = sprior.reorder(r["c"], r["ll"], lam=lam)
            j = o.index(r["i0"]) if r["i0"] >= 0 else -1
            tot += rr(j)
            up += j < r["i0"]
            dn += j > r["i0"]
        print(f"   места 2–25, λ = {lam}: ΔRR {tot - base:+.2f}, ответ вверх / вниз {up} / {dn}")
    print("   замена лидера: первый по правдоподобию среди мест 2–5 становится первым при отрыве от лидера ≥ T (библиотечные лидеры ≥ 0.9 не трогаются)")
    for T in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        sw = found = lost = 0
        d = 0.0
        for r in rows:
            if r["lib"] >= 0.9:
                continue
            top = int(np.argmax(r["ll"][:5]))
            if top == 0 or r["ll"][top] - r["ll"][0] < T:
                continue
            sw += 1
            found += r["i0"] == top
            lost += r["i0"] == 0
            d += (1 - rr(r["i0"])) if r["i0"] == top else (-0.5 if r["i0"] == 0 else ((rr(r["i0"] + 1) - rr(r["i0"])) if 0 < r["i0"] < top else 0.0))
        print(f"      T = {T}: замен {sw}, найдено {found}, потеряно {lost}, ΔRR {d:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/raid/ashot/gen/sprior/v1")
    a = ap.parse_args()
    model = sprior.Model(a.model)
    np_examples(model)
    lists_r1t(model)


if __name__ == "__main__":
    main()
