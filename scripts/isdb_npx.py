"""Библиотека предсказанных спектров природных соединений ISDB-LOTUS как скорер изомеров (EXPERIMENTS §112): офлайн на np-examples.

  .venv/bin/python scripts/isdb_npx.py [--dir /mnt/raid/ashot/gen/ext/isdb_lotus]

ISDB (Zenodo 8287341, CC BY 4.0): спектры [M+H]+ и [M-H]-, предсказанные CFM-ID 4.4.7 для структур LOTUS, по одному суммарному
спектру на структуру, имя записи — первый блок InChIKey. Запросы — спектры enveda-np-examples (timsTOF), кандидаты — изомеры формулы
из таблицы NP (как в scripts/taxo_npx.py). Меры: косинус sqrt-интенсивностей (допуск 0.01 Да) и доля предсказанной интенсивности,
нашедшей пик в запросе. Сравнение с порядком по числу ссылок и с их суммой.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import tnet  # noqa: E402
from casmi.e1 import chem  # noqa: E402

KT = Path("/mnt/raid/ashot/gen/ext/npkt")


def read_mgf(path, formulas):
    """ik14 → (mz, sqrt-интенсивности, норма 1) только для нужных формул; файл читается потоком."""
    out, name, formula, peaks, keep = {}, None, None, [], False
    with open(path, errors="replace") as f:
        for line in f:
            c = line[0]
            if c.isdigit():
                if keep:
                    a, b = line.split()[:2]
                    peaks.append((float(a), float(b)))
            elif line.startswith("BEGIN"):
                name, formula, peaks, keep = None, None, [], False
            elif line.startswith("NAME="):
                name = line[5:].strip()[:14]
                keep = formula in formulas if formula else False
            elif line.startswith("MOLECULAR_FORMULA="):
                formula = line[18:].strip()
                keep = formula in formulas
            elif line.startswith("END"):
                if keep and name and peaks:
                    p = np.array(sorted(peaks))
                    w = np.sqrt(p[:, 1])
                    out[name] = (p[:, 0], w / max(np.linalg.norm(w), 1e-12))
    return out


def query_spectrum(rows):
    """Слитый спектр молекулы по строкам одного аддукта: максимум по пику (округление 0.01), 150 пиков, sqrt, норма 1."""
    mz = np.concatenate([np.asarray(r["ms2_mzs"], float) for r in rows])
    it = np.concatenate([np.asarray(r["ms2_normalized_intensities"], float) / max(float(np.max(r["ms2_normalized_intensities"])), 1e-9) for r in rows])
    pm = float(np.median([r["precursor_mz"] for r in rows]))
    k = (mz > 0) & (mz < pm + 0.5)
    mz, it = mz[k], it[k]
    u, inv = np.unique(np.round(mz, 2), return_inverse=True)
    w = np.zeros(len(u))
    np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:150]
    u, w = u[o], np.sqrt(w[o])
    oo = np.argsort(u)
    return u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo]


def match(q, p, tol=0.01):
    """(косинус, доля предсказанной интенсивности с парой, число пар)."""
    qm, qw = q
    pm, pw = p
    lo, hi = np.searchsorted(qm, pm - tol, "left"), np.searchsorted(qm, pm + tol, "right")
    cos, cov, n = 0.0, 0.0, 0
    for j in np.flatnonzero(hi > lo):
        cos += pw[j] * qw[lo[j]:hi[j]].max()
        cov += pw[j] ** 2
        n += 1
    return cos, cov, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/mnt/raid/ashot/gen/ext/isdb_lotus")
    a = ap.parse_args()
    n = pd.read_parquet(KT / "natural_products.parquet", columns=["ik14", "scorer_key", "formula", "n_references"]).drop_duplicates("scorer_key")
    refs, formula, raw = dict(zip(n.scorer_key, n.n_references.fillna(0))), dict(zip(n.scorer_key, n.formula)), dict(zip(n.scorer_key, n.ik14))
    byf = n.groupby("formula").scorer_key.agg(list).to_dict()
    cols = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=cols, filter=pc.field("ingest_lib") == "enveda-np-examples").to_pandas()
    key = {ik: chem.score_key(s) for ik, s in t.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].values}
    need = {formula[k] for k in key.values() if k in formula}
    lib = {}
    for mode, fn, ad in (("pos", "isdb_pos.mgf", "[M+H]+"), ("neg", "isdb_neg.mgf", "[M-H]-")):
        p = Path(a.dir) / fn
        if p.exists():
            lib[ad] = read_mgf(p, need)
            print(fn, "спектров нужных формул:", len(lib[ad]), flush=True)
    rows = []
    for ik, g in t.groupby("inchikey14"):
        x = key[ik]
        if x not in formula or len(byf.get(formula[x], [])) < 2:
            continue
        cands = byf[formula[x]]
        sc = {c: [] for c in cands}
        used = []
        for ad, L in lib.items():
            q = g[g.adduct == ad]
            if not len(q):
                continue
            qs = query_spectrum(q.to_dict("records"))
            used.append(ad)
            for c in cands:
                p = L.get(raw[c])
                sc[c].append(match(qs, p) if p is not None else None)
        if not used:
            continue
        def agg(c, i):
            v = [s[i] for s in sc[c] if s is not None]
            return float(np.mean(v)) if v else np.nan
        cos = np.array([agg(c, 0) for c in cands])
        cov = np.array([agg(c, 1) for c in cands])
        pop = np.array([np.log1p(refs.get(c, 0)) for c in cands])
        if not np.isfinite(cos[cands.index(x)]):
            continue
        fill = lambda v: np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)  # noqa: E731
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        cos, cov = fill(cos), fill(cov)
        i = cands.index(x)
        rk = lambda s: 1 + int(np.sum(s > s[i]))  # noqa: E731
        r = dict(n=len(cands), modes="+".join(used), refs=refs.get(x, 0), pop=rk(pop), cos=rk(cos), cov=rk(cov))
        for lam in (0.25, 0.5, 1.0, 2.0):
            r[f"pop+{lam}cos"] = rk(z(pop) + lam * z(cos))
            r[f"pop+{lam}cov"] = rk(z(pop) + lam * z(cov))
        rows.append(r)
    r = pd.DataFrame(rows)
    print(f"целей {len(r)} (ответ есть в ISDB, ≥ 2 изомеров), изомеров медиана {r.n.median():.0f}; режимы: {r.modes.value_counts().to_dict()}")
    for c in [c for c in r.columns if c not in ("n", "modes", "refs")]:
        print(f"  {c:14s} MRR {(1 / r[c]).mean():.3f}  1-е место {(r[c] == 1).mean():.3f}  в первых 3 {(r[c] <= 3).mean():.3f}")


    # по популярности цели: стандарты с большим числом ссылок CFM-ID мог видеть в обучении; честнее нижняя половина
    r["bin"] = pd.qcut(r.refs, 4, labels=["низ", "ниже ср.", "выше ср.", "верх"], duplicates="drop")
    for b, q in r.groupby("bin", observed=True):
        print(f"  ссылок {b} (n {len(q)}, медиана {q.refs.median():.0f}): pop {(1 / q['pop']).mean():.3f} / {(q['pop'] == 1).mean():.2f}; cos {(1 / q.cos).mean():.3f} / {(q.cos == 1).mean():.2f}; "
              f"pop+1.0cos {(1 / q['pop+1.0cos']).mean():.3f} / {(q['pop+1.0cos'] == 1).mean():.2f}")


if __name__ == "__main__":
    main()
