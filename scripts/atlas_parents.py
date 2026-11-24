"""Аналоговый поиск по предсказанным спектрам: родители из атласа (NP) со сдвигом на разницу масс → балл кандидата (EXPERIMENTS §200).

  .venv/bin/python scripts/atlas_parents.py parents [--jobs 16]   # модифицированный косинус запроса [M+H]+ ко всем спектрам хранилища → parents.parquet
  .venv/bin/python scripts/atlas_parents.py eval                   # место ответа среди изомеров PubChem (full_iso) и структур яруса (vt_keys)

Балл кандидата: max по родителям из первых K: cos(P) · Танимото(c, P). Родитель — структура хранилища (таблица NP, спектр атласа, 138 тыс.) с |Δмассы| > 0.5
и ≤ 200 Да, то есть сам ответ и его изомеры не участвуют. Контроль: те же косинусы, переставленные между родителями до отбора K (тот же приор, без спектра).
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = Path("/mnt/raid/ashot/gen/atlas_parents")
STORE = "/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store_np.npz"
ISO = Path("/mnt/raid/ashot/gen/full_iso")
TESTS = ["artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"]
TOL, DMAX, KEEP = 0.02, 200.0, 400
W = {}


def query(g):
    """Спектр [M+H]+ молекулы: максимум sqrt-интенсивности по энергиям, 150 пиков, норма 1; масса прекурсора минус протон."""
    g = g[g.adduct == "[M+H]+"]
    if not len(g):
        return None
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
    it = np.concatenate([np.sqrt(np.asarray(x, float) / max(np.max(x), 1e-9)) for x in g.ms2_normalized_intensities])
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    o = np.argsort(mz[ok])
    mz, it = mz[ok][o], it[ok][o]
    grp = np.concatenate([[0], np.cumsum(np.diff(mz) > 0.005)]) if len(mz) else []
    M = pd.DataFrame(dict(g=grp, mz=mz, w=it)).groupby("g").agg(mz=("mz", "mean"), w=("w", "max"))
    M = M.nlargest(150, "w").sort_values("mz")
    if len(M) < 4:
        return None
    w = M.w.to_numpy()
    return M.mz.to_numpy(), w / np.linalg.norm(w), float(g.precursor_mz.median()) - 1.007276


def _match(x, mz, w):
    i = np.searchsorted(mz, x)
    a, b = np.clip(i - 1, 0, len(mz) - 1), np.clip(i, 0, len(mz) - 1)
    j = np.where(np.abs(mz[a] - x) < np.abs(mz[b] - x), a, b)
    return np.where(np.abs(mz[j] - x) <= TOL, w[j], 0.0)


def _init():
    z = np.load(STORE)
    W.update(k=z["pos_keys"], off=z["pos_off"], mz=z["pos_mz"].astype(np.float64), w=z["pos_w"])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "mono_mass"]).drop_duplicates("ik14").set_index("ik14").mono_mass
    W["mass"] = n.reindex(W["k"]).to_numpy(float)


def _one(a):
    m, (mz, w, mass) = a
    out = []
    idx = np.flatnonzero(np.abs(W["mass"] - mass) <= DMAX)
    idx = idx[np.abs(W["mass"][idx] - mass) > 0.5]
    for i in idx:
        lo, hi = W["off"][i], W["off"][i + 1]
        x, v = W["mz"][lo:hi], W["w"][lo:hi]
        d = mass - W["mass"][i]
        c = v * np.maximum(_match(x, mz, w), _match(x + d, mz, w))
        out.append((i, float(c.sum())))
    r = pd.DataFrame(out, columns=["i", "cos"])
    rng = np.random.default_rng(abs(hash(m)) % 2**32)
    r["cos_perm"] = rng.permutation(r.cos.to_numpy())
    r["key"] = W["k"][r.i.to_numpy()]
    r["d"] = mass - W["mass"][r.i.to_numpy()]
    r["m"] = m
    return pd.concat([r.nlargest(KEEP, "cos").assign(kind="real"), r.nlargest(KEEP, "cos_perm").assign(kind="perm", cos=lambda x: x.cos_perm)])


def _bits(s):
    import full_iso_build as B
    from rdkit import Chem
    if "gen" not in B.W:
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        B.W.update(gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), te=rdMolStandardize.TautomerEnumerator())
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    try:
        mol = B.W["te"].Canonicalize(mol)
    except Exception:  # noqa: BLE001
        pass
    return np.packbits(B.W["gen"].GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()


def parents(jobs):
    OUT.mkdir(exist_ok=True)
    tasks = json.load(open(ISO / "tasks.json"))
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    by = {m: g for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    q = {t["m"]: query(by[t["m"]]) for t in tasks if t["m"] in by}
    q = {m: v for m, v in q.items() if v is not None}
    print("молекул", len(tasks), "со спектром [M+H]+", len(q), flush=True)
    with Pool(jobs, initializer=_init) as p:
        r = pd.concat(p.imap_unordered(_one, q.items(), chunksize=1))
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "smiles"]).drop_duplicates("ik14").set_index("ik14").smiles
    u = sorted(set(r.key))
    with Pool(jobs) as p:
        b = dict(zip(u, p.map(_bits, [n[k] for k in u], chunksize=100)))
    r["bits"] = r.key.map(b)
    r.drop(columns=["cos_perm", "i"]).to_parquet(OUT / "parents.parquet")
    print("родителей", len(r), "уникальных", len(u), "| косинус лучшего (медиана)", r[r.kind == "real"].groupby("m").cos.max().median())


def _z(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.nan_to_num((v - np.nanmean(v)) / s) if s > 0 else np.zeros(len(v))


def support(cb, pb, cos, K):
    """max_P cos·T по первым K родителям; cb — биты кандидатов (n×256 uint8), pb — биты родителей."""
    C, P = np.unpackbits(cb, axis=1).astype(np.float32), np.unpackbits(pb[:K], axis=1).astype(np.float32)
    inter = C @ P.T
    T = inter / (C.sum(1)[:, None] + P.sum(1)[None] - inter + 1e-9)
    return (T * cos[:K][None]).max(1)


def evaluate():
    tasks = {t["m"]: t for t in json.load(open(ISO / "tasks.json"))}
    pr = pd.read_parquet(OUT / "parents.parquet")
    pr = pr[pr.bits.notna()].sort_values(["m", "kind", "cos"], ascending=[True, True, False])
    G = {k: (np.stack([np.frombuffer(b, np.uint8) for b in g.bits]), g.cos.to_numpy()) for k, g in pr.groupby(["m", "kind"])}
    vt = {m: g for m, g in pd.read_parquet("/mnt/raid/ashot/gen/vt/vt_keys.parquet", columns=["m", "mk", "npar", "bits"]).groupby("m")}
    rows = []
    for m in sorted({k[0] for k in G}):
        t = tasks[m]
        src = []
        f = ISO / f"{m}.npz"
        if f.exists():
            d, s = np.load(f), np.load(ISO / f"{m}.sc.npz")
            base = sum(_z(s[k]) for k in ("fpnet", "msnet", "dreams", "frag") if np.isfinite(s[k]).any())
            src.append(("PubChem", d["mk"], d["bits"], base, _z(s["fpnet"])))
        if m in vt:
            g = vt[m]
            src.append(("ярус", g.mk.to_numpy(), np.stack([np.frombuffer(b, np.uint8) for b in g.bits]), _z(np.log1p(g.npar.to_numpy(float))), None))
        for nm, mk, bits, base, fp in src:
            hit = np.flatnonzero(mk == t["key"])
            if not len(hit):
                continue
            r = dict(m=m, set=t["set"], src=nm, n=len(mk))
            pl = lambda v: int(min((v >= v[i]).sum() for i in hit))  # noqa: E731
            r["база"] = pl(base)
            if fp is not None:
                r["fpnet"] = pl(fp)
            for kind in ("real", "perm"):
                for K in (10, 50, 400):
                    v = _z(support(bits, *G[(m, kind)], K))
                    r[f"{kind}{K}"] = pl(v)
                    for lam in (0.5, 1.0, 2.0):
                        r[f"база+{lam}·{kind}{K}"] = pl(base + lam * v)
            rows.append(r)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "eval.csv", index=False)
    for (src, s), x in list(r.groupby(["src", "set"])) + [((src, "ВСЕ"), x) for src, x in r.groupby("src")]:
        print(f"\n== {src} {s}: молекул {len(x)}, кандидатов (медиана) {x.n.median():.0f}")
        for c in [c for c in x.columns if c not in ("m", "set", "src", "n")]:
            if x[c].notna().any():
                v = x[c].dropna()
                print(f"   {c:20s} 1-е {int((v <= 1).sum()):3d} ≤3 {int((v <= 3).sum()):3d} ≤10 {int((v <= 10).sum()):3d} ≤25 {int((v <= 25).sum()):3d} медиана {v.median():.0f} ΣRR@25 {(1 / v[v <= 25]).sum():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    parents(a.jobs) if a.cmd == "parents" else evaluate()
