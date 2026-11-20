"""Стенд локализации правки у аналога (EXPERIMENTS §153): пары «родитель → структура с одной правкой» из Enveda-180.

  .venv/bin/python scripts/modloc_bench.py pairs [--parents 8000]     # пары → /mnt/raid/ashot/gen/modloc/pairs.parquet
  .venv/bin/python scripts/modloc_bench.py spectra [--pairs 3000]     # спектры структур из пар → spectra.parquet
  .venv/bin/python scripts/modloc_bench.py score                      # место истинной структуры среди позиционных вариантов

Пара: обе структуры в Enveda-180 (timsTOF, как тест) с общим аддуктом [M+H]+ или [M-H]-, вторая получается из первой одним правилом
casmi.gen3.edits; вариантов правки с тем же сдвигом массы ≥ 4. Истинная структура скрыта; варианты ранжируются баллом локализации
(casmi.modloc) по спектру родителя и спектру запроса одной энергии. Сравнение: случайный порядок, объяснение пиков запроса фрагментами
самого кандидата (casmi.fragments.explain — упрощённый MetFrag без родителя). FPNet сюда не ставится: эти структуры есть в его обучении.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = Path("/mnt/raid/ashot/gen/modloc")
LIB = "enveda-180"
ADDUCTS = ("[M+H]+", "[M-H]-")
G = {}


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def structures():
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14", "normalized_smiles", "adduct"],
                                                           filter=pc.field("ingest_lib") == LIB).to_pandas()
    t = t[t.adduct.isin(ADDUCTS)]
    return t.groupby("inchikey14").agg(smiles=("normalized_smiles", "first"), adducts=("adduct", lambda x: ";".join(sorted(set(x)))))


def _init_pairs(keys):
    _quiet()
    G["keys"] = keys


def _pairs_one(job):
    from casmi import modloc as ML
    from casmi.gen3 import edits
    pk, smi = job
    out = []
    by_delta = {}
    for name, (_, d) in edits.R1.items():
        by_delta.setdefault(round(edits.delta_mass(d), 3), []).append(name)
    for dl in by_delta:
        try:
            _, vs = ML.variants(smi, dl)
        except Exception:
            continue
        hit = [v for v in vs if v["key"] in G["keys"] and v["key"] != pk]
        for v in hit:
            out.append(dict(parent=pk, child=v["key"], delta=dl, n_var=len(vs), rules="+".join(sorted(v["rules"])), n_sites=len(v["sites"])))
    return out


def pairs(n_parents, seed=0):
    S = structures()
    print("структур Enveda-180 с [M+H]+ / [M-H]-:", len(S), flush=True)
    par = S.sample(min(n_parents, len(S)), random_state=seed)
    rows = []
    with Pool(14, initializer=_init_pairs, initargs=(set(S.index),)) as pool:
        for k, r in enumerate(pool.imap_unordered(_pairs_one, list(zip(par.index, par.smiles)), chunksize=8), 1):
            rows += r
            if k % 1000 == 0:
                print(f"   родителей {k}/{len(par)}, пар {len(rows)}", flush=True)
    P = pd.DataFrame(rows)
    ad = S.adducts.to_dict()
    P["adduct"] = [next((a for a in ADDUCTS if a in ad[p].split(";") and a in ad[c].split(";")), "") for p, c in zip(P.parent, P.child)]
    P = P[P.adduct != ""]
    P["parent_smiles"], P["child_smiles"] = P.parent.map(S.smiles), P.child.map(S.smiles)
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_parquet(OUT / "pairs.parquet", index=False)
    print(f"пар {len(P)}, родителей с парой {P.parent.nunique()} из {len(par)}; вариантов (медиана) {P.n_var.median():.0f}; "
          f"с ≥ 4 вариантами {int((P.n_var >= 4).sum())}, ≥ 10: {int((P.n_var >= 10).sum())}")
    print("правила:", P[P.n_var >= 4].rules.value_counts().head(15).to_dict())


def spectra(n_pairs, seed=0):
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    P = pd.read_parquet(OUT / "pairs.parquet")
    P = P[P.n_var >= 4]
    P = P.sample(min(n_pairs, len(P)), random_state=seed)
    keys = sorted(set(P.parent) | set(P.child))
    cols = ["inchikey14", "adduct", "precursor_mz", "collision_energy_orig", "ms2_mzs", "ms2_normalized_intensities"]
    flt = (pc.field("ingest_lib") == LIB) & pc.field("inchikey14").isin(keys) & pc.field("adduct").isin(list(ADDUCTS))
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=cols, filter=flt)
    import pyarrow.parquet as pq
    pq.write_table(t, OUT / "spectra.parquet")
    P.to_parquet(OUT / "pairs_sel.parquet", index=False)
    print(f"пар {len(P)}, структур {len(keys)}, спектров {t.num_rows}")


def _init_score():
    _quiet()
    t = pd.read_parquet(OUT / "spectra.parquet")
    G["spec"] = {k: g for k, g in t.groupby(["inchikey14", "adduct"])}


def _spectra_of(key, adduct):
    from casmi import tnet
    g = G["spec"].get((key, adduct))
    out = {}
    if g is None:
        return out
    for ce, mz, it, pmz in zip(g.collision_energy_orig.astype(str), g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz):
        if ce not in out:
            out[ce] = (*tnet.clean_peaks(mz, it, float(pmz)), np.asarray(mz, float), np.asarray(it, float), float(pmz))
    return out


def _score_one(row):
    from casmi import fragments as FR
    from casmi import modloc as ML
    r = dict(row)
    pol = ML.POLARITY[r["adduct"]]
    mol, vs = ML.variants(r["parent_smiles"], r["delta"])
    keys = [v["key"] for v in vs]
    res = dict(parent=r["parent"], child=r["child"], n_var=len(vs), rules=r["rules"], delta=r["delta"], adduct=r["adduct"], ok=False)
    if mol is None or r["child"] not in keys or len(vs) < 4:
        return res
    sp, sq = _spectra_of(r["parent"], r["adduct"]), _spectra_of(r["child"], r["adduct"])
    ces = sorted(set(sp) & set(sq))
    if not ces:
        return res
    prs = [((sp[c][0], sp[c][1]), (sq[c][0], sq[c][1])) for c in ces]
    fr = ML.parent_fragments(mol)
    if fr is None:
        return res
    ti = keys.index(r["child"])

    def place(sc):
        sc = np.asarray(sc, float)
        return float(1 + (sc > sc[ti]).sum() + 0.5 * ((sc == sc[ti]).sum() - 1))      # ничьи — среднее место

    res.update(ok=True, n_ce=len(ces), heavy=mol.GetNumAtoms())
    for name, kw in (("loc", dict()), ("loc_size", dict(by_size=True)), ("loc_shift", dict(lam=0.0)), ("loc_shift_size", dict(lam=0.0, by_size=True)),
                     ("loc_unsh", dict(lam=1e6))):
        a, info = ML.atom_scores(mol, prs, r["delta"], pol, frags=fr, **kw)
        for how in ("mean", "max"):
            sc = ML.rank_variants(vs, a, how)
            res[f"{name}_{how}"] = place(sc)
            if name == "loc" and how == "mean":
                raw_loc = np.asarray(sc, float)
    res.update(n_shift=int(info["shifted"]), n_unsh=int(info["unshifted"]), n_ann=int(info["annotated"]))
    ex = []
    for v in vs:                                                    # без родителя: доля интенсивности запроса, объяснённая фрагментами кандидата
        e = [FR.explain(v["smiles"], sq[c][0], sq[c][1] ** 2, pol)[2] for c in ces]
        ex.append(np.nanmean(e) if np.isfinite(e).any() else -1.0)
    res["explain"] = place(ex)

    def z(v):
        v = np.asarray(v, float)
        return (v - v.mean()) / (v.std() + 1e-9)

    for w in (0.5, 1.0, 2.0):                                       # сумма z: локализация + w · объяснение
        res[f"loc+{w}ex"] = place(z(raw_loc) + w * z(ex))
    return res


def score():
    P = pd.read_parquet(OUT / "pairs_sel.parquet")
    with Pool(14, initializer=_init_score) as pool:
        R = pd.DataFrame(pool.imap_unordered(_score_one, P.to_dict("records"), chunksize=4))
    R.to_parquet(OUT / "bench.parquet", index=False)
    ok = R[R.ok]
    print(f"пар {len(R)}, оценено {len(ok)} (нет общей энергии, структуры нет среди вариантов или вариантов < 4 — остальные)")
    meth = [c for c in ok.columns if c in ("loc_mean", "loc_size_mean", "loc_shift_mean", "loc_unsh_mean", "explain") or c.startswith("loc+")]

    def table(q, title):
        rnd = np.mean([np.mean(1 / np.arange(1, n + 1)) for n in q.n_var])
        print(f"\n{title}: пар {len(q)}, вариантов (медиана) {q.n_var.median():.0f}, сдвинутых пиков (медиана) {q.n_shift.median():.0f}; "
              f"случайный порядок: MRR {rnd:.3f}, первым {np.mean(1 / q.n_var):.3f}")
        for m in meth:
            p = q[m]
            print(f"   {m:22s} MRR {np.mean(1 / p):.3f}  первым {np.mean(p <= 1):.3f}  в первых 3 {np.mean(p <= 3):.3f}  медиана места {p.median():.1f}")

    table(ok, "все пары")
    for lo, hi in ((4, 6), (7, 12), (13, 25), (26, 999)):
        q = ok[ok.n_var.between(lo, hi)]
        if len(q) >= 20:
            table(q, f"вариантов {lo}–{hi}")
    for ad in ADDUCTS:
        q = ok[ok.adduct == ad]
        if len(q) >= 20:
            table(q, ad)
    top = ok.rules.value_counts().head(8).index
    for rl in top:
        table(ok[ok.rules == rl], f"правило {rl}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pairs", "spectra", "score"))
    ap.add_argument("--parents", type=int, default=8000)
    ap.add_argument("--pairs", type=int, default=3000)
    a = ap.parse_args()
    {"pairs": lambda: pairs(a.parents), "spectra": lambda: spectra(a.pairs), "score": score}[a.cmd]()
