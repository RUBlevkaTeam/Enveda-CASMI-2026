"""Top-N PubChem isomers by FPNet f·z for all pseudotest molecules, from the local store (EXPERIMENTS §85).

  .venv/bin/python scripts/isomer_top_local.py --workers 6          # /mnt/raid/ashot/gen/pcrank_check/isomer_top100_all.json

Inputs: kernel casmi26-pseudo-fpz (fpz_queries.parquet, fpz_all.npz: FPNet H logits), bits fp_bits.npy of the v2 pool, store
/mnt/raid/ashot/gen/pubchem_store. Isomers: store window +-0.5 mDa around the exact mass of the formula, same formula. Formula:
the true one (--formula true) or the first of our final list (--formula lead). Prints the rank of the answer among all isomers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STORE = Path("/mnt/raid/ashot/gen/pubchem_store")
OUT = Path("/mnt/raid/ashot/gen/pcrank_check")
W = {}


def init(fpb):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    st, px = Path(os.environ.get("ISO_STORE", str(STORE))), os.environ.get("ISO_PREFIX", "pc")   # другое хранилище: ISO_STORE / ISO_PREFIX (np — §121)
    W.update(m=np.load(st / f"{px}_mass.npy", mmap_mode="r", allow_pickle=False), o=np.load(st / f"{px}_off.npy", mmap_mode="r", allow_pickle=False),
             b=np.load(st / f"{px}_smiles.npy", mmap_mode="r", allow_pickle=False), fpb=fpb)


def formula_mass(f):
    import re
    mono = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163, F=18.99840322, Cl=34.96885268,
                Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965)
    tot = 0.0
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if e not in mono:
            return None
        tot += mono[e] * (int(n) if n else 1)
    return tot


def one(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.e1.chem import raw_fingerprint
    name, formula, z, topn = task
    mass = formula_mass(formula)
    if mass is None:
        return name, 0, [], []
    a, b = int(np.searchsorted(W["m"], mass - 5e-4)), int(np.searchsorted(W["m"], mass + 5e-4, "right"))
    best = {}
    for i in range(a, b):
        s = bytes(W["b"][W["o"][i]:W["o"][i + 1]]).decode("ascii", "replace")
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        fp = raw_fingerprint(s)
        if fp is None:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        sc = float(fp[W["fpb"]].astype(np.float32) @ z)
        if sc > best.get(k, (-1e9, ""))[0]:
            best[k] = (sc, s)
    order = sorted(best, key=lambda k: -best[k][0])
    return name, len(best), [(k, best[k][1], round(best[k][0], 4)) for k in order[:topn]], order


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--topn", type=int, default=100)
    ap.add_argument("--formula", choices=("true", "lead"), default="true")
    ap.add_argument("--fpz", default=str(ROOT / "artifacts/x1/pseudo_fpz_v1"), help="folder with fpz_queries.parquet and fpz_all.npz")
    ap.add_argument("--tag", default="all", help="suffix of the output files (r1h for scripts/make_pseudo_fpz_h.py)")
    a = ap.parse_args()
    fpz = Path(a.fpz)
    q = pd.read_parquet(fpz / "fpz_queries.parquet")
    zf = np.load(fpz / "fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    tasks = []
    for r in q.itertuples():
        f = r.formula if a.formula == "true" else (list(r.a_formulas)[0] if len(r.a_formulas) else r.formula)
        tasks.append((r.name, f, zmap[int(r.gid)].astype(np.float32), a.topn))
    tops, rows = {}, []
    with Pool(a.workers, initializer=init, initargs=(fpb,)) as pool:
        for name, n, top, order in pool.imap_unordered(one, tasks, chunksize=1):
            key = q.set_index("name").key[name]
            rank = order.index(key) + 1 if key in order else None
            tops[name] = [[s, sc] for _, s, sc in top]
            rows.append(dict(name=name, isomers=n, rank=rank))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"isomer_rank_{a.tag}_{a.formula}.csv", index=False)
    (OUT / f"isomer_top{a.topn}_{a.tag}_{a.formula}.json").write_text(json.dumps(tops))
    rk = df["rank"]
    print("molecules", len(df), "answer among isomers", int(rk.notna().sum()))
    for lo, hi in ((1, 1), (2, 5), (6, 25), (26, 100), (101, 500), (501, 10**9)):
        print(f"rank {lo}-{hi}: {int(rk.between(lo, hi).sum())}")


if __name__ == "__main__":
    main()
