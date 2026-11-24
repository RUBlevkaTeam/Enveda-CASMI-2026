"""Место ответов яруса по FPNet f·z и по приорам (число родителей, правило) против наших моделей (EXPERIMENTS §198).

  .venv/bin/python scripts/vt_fpnet.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
W = {}


def _init():
    W["fpb"] = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)


def fp(args):
    from casmi.e1.chem import raw_fingerprint
    s, z = args
    f = raw_fingerprint(s)
    return float(f[W["fpb"]].astype(np.float32) @ z) if f is not None else np.nan


def main():
    d = pd.read_parquet("/mnt/raid/ashot/gen/vt/vt_keys.parquet")
    tasks = {t["m"]: t for t in json.load(open("/mnt/raid/ashot/gen/full_iso/tasks.json"))}
    z = {}
    for dd in ("artifacts/pseudo_h/fpz", "artifacts/x1/pseudo_fpz_v1"):
        q = pd.read_parquet(ROOT / dd / "fpz_queries.parquet")
        zf = np.load(ROOT / dd / "fpz_all.npz", allow_pickle=False)
        zz = dict(zip(zf["gid"].tolist(), zf["z"]))
        for r in q.itertuples():
            z[str(r.name).split(":")[-1]] = zz[int(r.gid)].astype(np.float32)
    rows = []
    with Pool(16, initializer=_init) as pool:
        for m, g in d.groupby("m"):
            g = g.reset_index(drop=True)
            i0 = np.flatnonzero((g.mk == tasks[m]["key"]).to_numpy())
            zk = next((k for k in (m, m.split("_", 1)[-1]) if k in z), None)
            if not len(i0) or zk is None:
                continue
            s = np.array(pool.map(fp, [(x, z[zk]) for x in g.smiles], chunksize=64))
            rk = lambda v: int(min((v >= v[i]).sum() for i in i0))  # noqa: E731
            zs = lambda v: np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) + 1e-9))  # noqa: E731
            npar = np.log1p(g.npar.to_numpy(float))
            rows.append(dict(m=m, set=tasks[m]["set"], n=len(g), fpnet=rk(s), родителей=rk(npar), fp_npar=rk(zs(s) + 0.5 * zs(npar)), pc=int(g.pc.iloc[i0[0]])))
    r = pd.DataFrame(rows)
    for s, x in list(r.groupby("set")) + [("ВСЕ", r)]:
        for c in ("fpnet", "родителей", "fp_npar"):
            print(f"{s} {c}: молекул {len(x)} | 1-е {int((x[c] <= 1).sum())}, ≤3 {int((x[c] <= 3).sum())}, ≤10 {int((x[c] <= 10).sum())}, ≤25 {int((x[c] <= 25).sum())}, медиана {x[c].median():.0f} из {x.n.median():.0f}")
    print(r[r["set"] == "R1h"].sort_values("fpnet")[["m", "n", "fpnet", "родителей", "pc"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
