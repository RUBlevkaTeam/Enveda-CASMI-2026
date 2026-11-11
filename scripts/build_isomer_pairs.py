"""Training pairs of the isomer scorer (EXPERIMENTS §84): for every molecule of the competition train, negatives =
PubChem structures of the same formula (local store /mnt/raid/ashot/gen/pubchem_store: pc_mass / pc_off / pc_smiles,
105.9 M, mass-sorted, stereo-free SMILES).

  .venv/bin/python scripts/build_isomer_pairs.py --workers 12          # shards in /mnt/raid/ashot/gen/isopairs

Per molecule: the exact mass of its formula, the store window +-0.5 mDa, up to SAMPLE members drawn at random (seeded by the
key), kept if their formula is the same and their InChIKey14 differs; of those, HARD with the highest Morgan r2 Tanimoto to
the true structure and RAND of the rest at random. Molecules whose key is in the exclusion list (our labelled pseudotests,
casmi-gen-exclude) are left out. Nothing goes to RAM beyond one shard; the store is memory-mapped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STORE = Path("/mnt/raid/ashot/gen/pubchem_store")
OUT = Path("/mnt/raid/ashot/gen/isopairs")
SAMPLE, HARD, RAND, TOL = 400, 32, 32, 5e-4
W = {}


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    W["m"] = np.load(STORE / "pc_mass.npy", mmap_mode="r", allow_pickle=False)
    W["o"] = np.load(STORE / "pc_off.npy", mmap_mode="r", allow_pickle=False)
    W["b"] = np.load(STORE / "pc_smiles.npy", mmap_mode="r", allow_pickle=False)


def one(task):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    key, smi, formula = task
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mass = Descriptors.ExactMolWt(mol)
    a, b = int(np.searchsorted(W["m"], mass - TOL)), int(np.searchsorted(W["m"], mass + TOL, "right"))
    n = b - a
    if n <= 1:
        return dict(key=key, smiles=smi, formula=formula, window=n, hard=[], rand=[])
    rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
    idx = np.sort(rng.choice(np.arange(a, b), size=min(SAMPLE, n), replace=False))
    fp0 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
    cand, seen = [], {key}
    for i in idx:
        s = bytes(W["b"][W["o"][i]:W["o"][i + 1]]).decode("ascii", "replace")
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        if k in seen:
            continue
        seen.add(k)
        cand.append((DataStructs.TanimotoSimilarity(fp0, AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)), s))
    cand.sort(key=lambda x: -x[0])
    hard = cand[:HARD]
    rest = cand[HARD:]
    pick = rng.permutation(len(rest))[:RAND] if rest else []
    return dict(key=key, smiles=smi, formula=formula, window=n, hard=[s for _, s in hard], hard_tan=[round(t, 3) for t, _ in hard],
                rand=[rest[i][1] for i in pick])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=20000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles", "molecular_formula"])
    tr = tr.dropna().drop_duplicates("inchikey14").reset_index(drop=True)
    ex_path = ROOT / "artifacts/kaggle/casmi_gen_exclude/exclude_inchikeys.txt"
    ex = set(ex_path.read_text().split()) if ex_path.exists() else set()
    tr = tr[~tr.inchikey14.isin(ex)]
    tasks = list(zip(tr.inchikey14, tr.normalized_smiles, tr.molecular_formula))
    if a.limit:
        tasks = tasks[: a.limit]
    print("molecules", len(tasks), "excluded", len(ex), flush=True)
    done = {p.name for p in OUT.glob("pairs_*.parquet")}
    with Pool(a.workers, initializer=init) as pool:
        for s0 in range(0, len(tasks), a.shard):
            name = f"pairs_{s0 // a.shard:04d}.parquet"
            if name in done:
                continue
            rows = [r for r in pool.imap(one, tasks[s0:s0 + a.shard], chunksize=64) if r is not None]
            pd.DataFrame(rows).to_parquet(OUT / name, index=False)
            st = pd.DataFrame(rows)
            print(name, len(rows), "hard>0", int((st.hard.map(len) > 0).sum()), "median window", int(st.window.median()), flush=True)
    json.dump(dict(molecules=len(tasks), sample=SAMPLE, hard=HARD, rand=RAND, tol=TOL), open(OUT / "info.json", "w"))


if __name__ == "__main__":
    main()
