"""PubChem decoys for MSNet training (EXPERIMENTS §86-87): the decoy table of casmi-fpnet-data with negatives = isomers of
the same formula from PubChem (pairs of scripts/build_isomer_pairs.py: 16 most similar by Tanimoto + 15 random).

  .venv/bin/python scripts/build_pubchem_decoys.py --jobs 12      # -> /mnt/raid/ashot/gen/fpnet_data_pc

Output folder = casmi-fpnet-data (files linked) with a new decoy_idx.npy [T, 31] int32 (-1 = none) and decoy_fps.npy [U, 256]
uint8 (Morgan r2 2048 of the canonical tautomer, packbits little-endian, as build_fpnet_decoys / msnet_infer). Written in
chunks to a memory map on the RAID; RAM holds one chunk.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SRC = Path("/mnt/raid/ashot/gen/fpnet_data")
DST = Path("/mnt/raid/ashot/gen/fpnet_data_pc")
PAIRS = Path("/mnt/raid/ashot/gen/isopairs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--hard", type=int, default=16)
    ap.add_argument("--rand", type=int, default=15)
    ap.add_argument("--chunk", type=int, default=6000, help="targets per chunk")
    a = ap.parse_args()
    from casmi.msnet_infer import taut_morgan_bits
    DST.mkdir(parents=True, exist_ok=True)
    for f in SRC.iterdir():
        if f.name not in ("decoy_idx.npy", "decoy_fps.npy") and not (DST / f.name).exists():
            os.symlink(f, DST / f.name)
    keys = pd.read_parquet(SRC / "target_keys.parquet").metric_key.tolist()
    pairs = {}
    for f in sorted(PAIRS.glob("pairs_*.parquet")):
        for k, h, r in pd.read_parquet(f, columns=["key", "hard", "rand"]).itertuples(index=False):
            pairs[k] = (list(h)[: a.hard] if h is not None else []) + (list(r)[: a.rand] if r is not None else [])
    D = a.hard + a.rand
    lists = [pairs.get(k, [])[:D] for k in keys]
    U = sum(len(x) for x in lists)
    print("targets", len(keys), "with pairs", sum(bool(x) for x in lists), "decoys", U, flush=True)
    idx = np.full((len(keys), D), -1, np.int32)
    fps = np.lib.format.open_memmap(DST / "decoy_fps.part.npy", mode="w+", dtype=np.uint8, shape=(U, 256))
    row, t0, bad = 0, time.time(), 0
    for c in range(0, len(keys), a.chunk):
        sm, own = [], []
        for t in range(c, min(c + a.chunk, len(keys))):
            for j, s in enumerate(lists[t]):
                sm.append(s)
                own.append((t, j))
        if not sm:
            continue
        bits, ok = taut_morgan_bits(sm, jobs=a.jobs)
        fps[row:row + len(sm)] = np.packbits(bits, axis=1, bitorder="little")
        for i, (t, j) in enumerate(own):
            if ok[i]:
                idx[t, j] = row + i
            else:
                bad += 1
        row += len(sm)
        el = time.time() - t0
        print(f"targets {min(c + a.chunk, len(keys))}/{len(keys)} decoys {row}/{U} bad {bad} {el:.0f}s eta {el / row * (U - row):.0f}s", flush=True)
    fps.flush()
    del fps
    os.replace(DST / "decoy_fps.part.npy", DST / "decoy_fps.npy")
    np.save(DST / "decoy_idx.npy", idx)
    json.dump(dict(targets=len(keys), decoys=U, bad=bad, hard=a.hard, rand=a.rand, source="PubChem isomers (build_isomer_pairs.py)"),
              open(DST / "decoys_pc.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
