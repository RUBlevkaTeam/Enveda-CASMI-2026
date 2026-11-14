"""Isomer sets for fork-list formulas that have no set yet (sim_fork_lists.py coverage -> fork_missing.json).

  .venv/bin/python scripts/build_fork_sets.py            # sets.json, cands.json, test_keys.parquet in /mnt/raid/ashot/gen/msnet_check/fork_sets
  then MSNet-DANN: <gen venv> -m casmi.msnet_infer --models <f0_mlp_pc_dann> --test test_keys.parquet --cands cands.json --out scores_pcdann.json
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
import isomer_top_local as T  # noqa: E402
from two_formula_check import one  # noqa: E402

D = Path("/mnt/raid/ashot/gen/msnet_check/fork_sets")

if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    fpz = ROOT / "artifacts/x1/pseudo_fpz_v1"
    q = pd.read_parquet(fpz / "fpz_queries.parquet").set_index("name")
    zf = np.load(fpz / "fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    miss = json.loads(Path("/mnt/raid/ashot/gen/msnet_check/fork_missing.json").read_text())
    tasks = [(n, f, zmap[int(q.gid[n])].astype(np.float32)) for n, f in miss if f]
    print("sets to build", len(tasks), flush=True)
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    sets = {}
    with Pool(9, initializer=T.init, initargs=(fpb,)) as pool:
        for name, f, out in pool.imap_unordered(one, tasks, chunksize=1):
            sets[f"{name}|{f}"] = out
    (D / "sets.json").write_text(json.dumps(sets))
    (D / "cands.json").write_text(json.dumps({k: [s for s, *_ in v] for k, v in sets.items() if v}))
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    parts = []
    for key in sets:
        name = key.split("|")[0]
        g = te[te.molecule_id.astype(str) == name.replace(":", "_", 1)].copy()
        g["molecule_id"] = key
        parts.append(g)
    pd.concat(parts).to_parquet(D / "test_keys.parquet", index=False)
    print("sets", len(sets), "non-empty", sum(1 for v in sets.values() if v), "median size", int(np.median([len(v) for v in sets.values()])), flush=True)
