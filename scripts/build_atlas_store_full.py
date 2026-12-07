"""Полное хранилище атласа для второго прохода слоя (EXPERIMENTS §220): [M+H]+ = 33k (приоритет) ∪ fz_plus ∪ fz_dav, [M-H]- = 33k.

  OMP_NUM_THREADS=4 .venv/bin/python scripts/build_atlas_store_full.py     # -> /mnt/raid/ashot/gen/ext/atlas_store_full/atlas_store_full.npz

Формат как у isdb.Store (pos_/neg_ keys, off, mz float32, w float16 — Store приводит к float64 при чтении). Память: два прохода по файлам,
массивы пиков пишутся в memmap на диске (в RAM только ключи и смещения).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
OUT = Path("/mnt/raid/ashot/gen/ext/atlas_store_full")
DIRS = [A / "fz_plus", A / "fz_dav"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z0 = np.load(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz")))
    files = [p for d in DIRS for p in sorted(d.glob("*.npz")) if not p.name.endswith(".part.npz")]
    seen = set(z0["pos_keys"].tolist())
    plan, n_peaks, n_keys = [], int(z0["pos_off"][-1]), len(seen)
    for p in files:                                             # проход 1: какие ключи из какого файла и сколько пиков
        z = np.load(p, allow_pickle=False)
        ks, o = z["keys"].tolist(), z["off"]
        take = [i for i, k in enumerate(ks) if k not in seen]
        for i in take:
            seen.add(ks[i])
        n_peaks += int(sum(o[i + 1] - o[i] for i in take))
        n_keys += len(take)
        plan.append((p, take))
    print(f"files {len(files)} keys {n_keys} peaks {n_peaks}", flush=True)
    mz = np.lib.format.open_memmap(OUT / "pos_mz.npy", "w+", np.float32, (n_peaks,))
    w = np.lib.format.open_memmap(OUT / "pos_w.npy", "w+", np.float16, (n_peaks,))
    keys = list(z0["pos_keys"].tolist())
    off = np.zeros(n_keys + 1, np.int64)
    off[: len(keys) + 1] = z0["pos_off"]
    c = int(z0["pos_off"][-1])
    mz[:c] = z0["pos_mz"]
    w[:c] = z0["pos_w"].astype(np.float16)
    j = len(keys)
    for p, take in plan:                                        # проход 2: пики в memmap
        if not take:
            continue
        z = np.load(p, allow_pickle=False)
        ks, o, a, b = z["keys"], z["off"], z["mz"], z["w"]
        for i in take:
            s, e = int(o[i]), int(o[i + 1])
            mz[c:c + e - s] = a[s:e]
            w[c:c + e - s] = b[s:e]
            c += e - s
            keys.append(str(ks[i]))
            j += 1
            off[j] = c
    assert j == n_keys and c == n_peaks
    mz.flush(); w.flush()
    np.savez(OUT / "atlas_store_full.npz", pos_keys=np.array(keys), pos_off=off, pos_mz=mz, pos_w=w,
             neg_keys=z0["neg_keys"], neg_off=z0["neg_off"], neg_mz=z0["neg_mz"], neg_w=z0["neg_w"].astype(np.float16))
    del mz, w
    (OUT / "pos_mz.npy").unlink(); (OUT / "pos_w.npy").unlink()
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": "casmi-atlas-store-full", "id": "kratosyan/casmi-atlas-store-full",
                                                           "licenses": [{"name": "other"}]}, indent=1))
    print("written", OUT / "atlas_store_full.npz", (OUT / "atlas_store_full.npz").stat().st_size, flush=True)


if __name__ == "__main__":
    sys.exit(main())
