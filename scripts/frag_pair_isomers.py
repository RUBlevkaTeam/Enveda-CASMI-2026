"""Скор «связанная пара фрагментов» для изомеров PubChem (EXPERIMENTS §190, внешний разбор 23.11, пункт 2).

  .venv/bin/python scripts/frag_pair_isomers.py [--jobs 14]

Данные §131 (pcrank_check): молекулы псевдотестов без ответа в списке базы, до 3 000 изомеров PubChem формулы ответа, скоры FPNet,
MSNet-DANN, DreaMS-DANN. Для кандидата: фрагменты одного-двух разрезов связей как НАБОРЫ АТОМОВ (не только массы); пик объясняет фрагмент
при допуске max(10 ppm, 3 мДа) и сдвиге k·H, |k| ≤ 2 (как casmi.fragments).
  old   — доля интенсивности, объяснённая фрагментами, вес 1 / число разрезов (frag_w, §11);
  pair  — по парам пиков (больший i, меньший j): доля Σ √(I_i I_j) пар, где какой-нибудь фрагмент пика j — строгое подмножество атомов
          фрагмента пика i (меньший получается из большего, обе массы наблюдаются);
  ctrl  — то же, но у каждого фрагмента атомы случайно переставлены (размер и масса прежние): контроль, убирающий связь.
Порядок: ансамбль (среднее z трёх моделей), ансамбль + λ·z(скор). λ выбирается на других наборах (оставить набор), чтобы не подгонять.
"""
import argparse
import json
import sys
import zlib
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

D = Path("/mnt/raid/ashot/gen/pcrank_check")
OUT = Path("/mnt/raid/ashot/gen/frag_pair")
TESTS = ["artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"]
NPK, MAXF = 30, 24
ADD = {"[M+H]+": 1, "[M-H]-": -1}


def query(rows):
    """Пики молекулы: спектры [M+H]+ (иначе [M-H]-), слитые по 0.005 Да, 30 самых интенсивных ниже предшественника − 1.5 Да."""
    for ad, pol in ADD.items():
        g = [r for r in rows if r["adduct"] == ad]
        if not g:
            continue
        mz, it = [], []
        for r in g:
            a, b = np.asarray(r["ms2_mzs"], float), np.asarray(r["ms2_normalized_intensities"], float)
            k = (a < float(r["precursor_mz"]) - 1.5) & (b > 0)
            if k.any():
                mz.append(a[k])
                it.append(b[k] / b.max())
        if not mz:
            continue
        mz, it = np.concatenate(mz), np.concatenate(it)
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
        grp = np.r_[0, np.cumsum(np.diff(mz) > 0.005)]
        m = np.array([np.average(mz[grp == x], weights=it[grp == x]) for x in range(grp[-1] + 1)])
        w = np.array([it[grp == x].max() for x in range(grp[-1] + 1)])
        s = np.sort(np.argsort(-w)[:NPK])
        return m[s], w[s], pol
    return None


def frags(smiles):
    """(массы, разрезы, матрица фрагменты × атомы) по уникальным наборам атомов."""
    from rdkit import Chem, RDLogger
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from casmi.adducts import MONOISOTOPIC
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n < 2 or n > 90:
        return None
    try:
        am = np.array([MONOISOTOPIC[a.GetSymbol()] + a.GetTotalNumHs() * MONOISOTOPIC["H"] for a in mol.GetAtoms()])
    except KeyError:
        return None
    ed = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int64)
    E = len(ed)
    cuts = [(i,) for i in range(E)] + list(combinations(range(E), 2))
    Pn = len(cuts)
    keep = np.ones((Pn, E), bool)
    for p, c in enumerate(cuts):
        keep[p, list(c)] = False
    nc = np.array([len(c) for c in cuts])
    pp, ee = np.nonzero(keep)
    g = csr_matrix((np.ones(len(pp), np.int8), (ed[ee, 0] + pp * n, ed[ee, 1] + pp * n)), shape=(Pn * n, Pn * n))
    k, lab = connected_components(g, directed=False)
    A = np.zeros((k, n), bool)
    A[lab, np.tile(np.arange(n), Pn)] = True
    cut = np.zeros(k, np.int8)
    cut[lab] = np.repeat(nc, n)
    sz = A.sum(1)
    ok = sz < n
    A, cut = A[ok], cut[ok]
    pk = np.packbits(A, axis=1)
    o = np.lexsort((cut,))
    pk, A, cut = pk[o], A[o], cut[o]
    _, u = np.unique(pk, axis=0, return_index=True)
    A, cut = A[u], cut[u]
    m = A @ am
    o = np.argsort(m, kind="stable")
    return m[o], cut[o], A[o]


def scores(args):
    smiles, mz, it, pol, seed = args
    from casmi.adducts import MONOISOTOPIC, PROTON
    try:
        f = frags(smiles)
        if f is None:
            return None
        m, cut, A = f
        H = MONOISOTOPIC["H"]
        neu, tol = mz - pol * PROTON, np.maximum(0.003, mz * 10e-6)
        hits, w = [], np.zeros(len(mz))
        for i in range(len(mz)):
            idx = np.concatenate([np.arange(np.searchsorted(m, neu[i] - k * H - tol[i]), np.searchsorted(m, neu[i] - k * H + tol[i])) for k in (0, 1, -1, 2, -2)])
            idx = np.unique(idx.astype(int))
            idx = idx[np.argsort(cut[idx], kind="stable")][:MAXF]
            hits.append(idx)
            if len(idx):
                w[i] = 1.0 / cut[idx].min()
        old = float((it * w).sum() / it.sum())
        rng = np.random.default_rng(seed)
        B = A.copy()
        used = np.unique(np.concatenate(hits)) if any(len(h) for h in hits) else np.array([], int)
        for x in used:
            B[x] = rng.permutation(A[x])
        s = np.sqrt(it)
        den = num = ctl = 0.0
        for j in range(len(mz)):
            for i in range(j + 1, len(mz)):
                if mz[i] - mz[j] < 2.5:      # меньше — перенос водородов, а не распад
                    continue
                wij = s[i] * s[j]
                den += wij
                if len(hits[i]) and len(hits[j]):
                    sub = lambda X: bool(((X[hits[j]][:, None, :] & ~X[hits[i]][None, :, :]).sum(2) == 0)[(A[hits[j]].sum(1)[:, None] < A[hits[i]].sum(1)[None, :])].any())  # noqa: B023, E731
                    num += wij * sub(A)
                    ctl += wij * sub(B)
        den = den or 1.0
        return old, num / den, ctl / den
    except Exception:  # noqa: BLE001
        return None


def z(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.nan_to_num((v - np.nanmean(v)) / s) if s > 0 else v * 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lab = json.load(open(D / "isomer_deep_labels.json"))
    sc = {k: json.load(open(D / f"deep_scores_{k}.json")) for k in ("fpnet", "pcdann", "dreamsdann")}
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    by = {m: g.to_dict("records") for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    rec = []
    with Pool(a.jobs) as pool:
        for n, (m, v) in enumerate(lab.items()):
            rows = by.get(m) or by.get("h_" + m) or []
            q = query(rows)
            cand = [s for s in sc["fpnet"][m] if all(s in sc[k][m] for k in sc)]
            if q is None or len(q[0]) < 4 or v["answer"] not in cand:
                rec.append(dict(m=m, sub=v["sub"], skip="нет спектра [M+H]+/[M-H]- с ≥ 4 пиками" if q is None or len(q[0]) < 4 else "ответа нет среди скоренных"))
                continue
            f = OUT / f"{m}.npy"
            if f.exists():
                R = np.load(f)
            else:
                r = pool.map(scores, [(s, *q, zlib.crc32(s.encode())) for s in cand], chunksize=16)
                R = np.array([x if x is not None else (np.nan,) * 3 for x in r])
                np.save(f, R)
            i0 = cand.index(v["answer"])
            ens = np.mean([z([sc[k][m][s] for s in cand]) for k in sc], axis=0)
            rk = lambda s: 1 + int((np.delete(s, i0) > s[i0]).sum()) + 0.5 * int((np.delete(s, i0) == s[i0]).sum())  # noqa: E731
            d = dict(m=m, sub=v["sub"], n=len(cand), npk=len(q[0]), ens=rk(ens))
            for c, nm in enumerate(("old", "pair", "ctrl")):
                d[nm] = rk(np.nan_to_num(R[:, c], nan=-1))
                for lam in (0.1, 0.25, 0.5, 1.0):
                    d[f"{nm}_{lam}"] = rk(ens + lam * z(R[:, c]))
            rec.append(d)
            if n % 10 == 0:
                print(n, m, d.get("ens"), d.get("pair"), flush=True)
    r = pd.DataFrame(rec)
    r.to_csv(OUT / "ranks.csv", index=False)
    print("пропущено:", r.skip.value_counts().to_dict() if "skip" in r else 0)
    r = r[r.ens.notna()]
    for s, x in list(r.groupby("sub")) + [("ВСЕ", r)]:
        print(f"\n== {s}: молекул {len(x)}, изомеров (медиана) {int(x.n.median())}")
        for c in ("ens", "old", "pair", "ctrl"):
            print(f"   {c:5s} отдельно: медиана места {x[c].median():.0f}, в первых 25 — {int((x[c] <= 25).sum())}, в 1-х — {int((x[c] <= 1).sum())}, MRR@25 {(1 / x[c].where(x[c] <= 25)).fillna(0).mean():.4f}")
        for nm in ("old", "pair", "ctrl"):
            print(f"   ансамбль + λ·{nm:4s}: " + " | ".join(f"λ {l}: MRR {(1 / x[f'{nm}_{l}'].where(x[f'{nm}_{l}'] <= 25)).fillna(0).mean():.4f}, первых 25 {int((x[f'{nm}_{l}'] <= 25).sum())}, 1-х {int((x[f'{nm}_{l}'] <= 1).sum())}" for l in (0.1, 0.25, 0.5, 1.0)))
    # λ выбирается без проверяемого набора
    mrr = lambda x, c: (1 / x[c].where(x[c] <= 25)).fillna(0)  # noqa: E731
    r["grp"] = r["sub"].map(lambda s: "r1h" if s == "r1h" else "r1t" if s == "r1t" else "r1l+r1n")
    print("\nλ выбран на двух других группах:")
    for nm in ("old", "pair", "ctrl"):
        dl = []
        for gname, x in r.groupby("grp"):
            o = r[r.grp != gname]
            best = max((0.0, 0.1, 0.25, 0.5, 1.0), key=lambda l: mrr(o, f"{nm}_{l}" if l else "ens").mean())
            dd = mrr(x, f"{nm}_{best}" if best else "ens") - mrr(x, "ens")
            dl.append(dd)
            print(f"   {nm:4s} {gname}: λ {best}, ΔΣRR {dd.sum():+.2f} на {len(x)} молекул (лучше / хуже {int((dd > 0).sum())} / {int((dd < 0).sum())})")
        dd = pd.concat(dl).to_numpy()
        b = np.random.default_rng(0).integers(0, len(dd), (10000, len(dd)))
        lo, hi = np.percentile(dd[b].sum(1), [2.5, 97.5])
        print(f"   {nm:4s} итого ΔΣRR {dd.sum():+.2f} [{lo:+.2f}; {hi:+.2f}]")


if __name__ == "__main__":
    main()
