"""Хранилище сгенерированных «природоподобных» структур по массе (EXPERIMENTS §121), формат как у /mnt/raid/ashot/gen/pubchem_store.

  .venv/bin/python scripts/build_nplike_store.py parts --workers 18    # 100million_sampled_smiles.smi → parts/b<бин>_w<k>.tsv
  .venv/bin/python scripts/build_nplike_store.py merge                 # → np_mass.npy, np_off.npy, np_smiles.npy (сортировка по массе)

Источник: Tay et al., Sci Data 2023, figshare 10.6084/m9.figshare.c.6482266 (CC0). Берём валидные нейтральные однокомпонентные структуры
массой 100–1200 Да из элементов C H N O P S F Cl Br I; канонический SMILES RDKit, дубли убираются. Память: рабочие пишут по бинам
массы (10 Да) на диск, слияние идёт по одному бину.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SRC = Path("/mnt/raid/ashot/gen/ext/nplike/100million_sampled_smiles.smi")
OUT = Path("/mnt/raid/ashot/gen/ext/nplike")
PARTS = OUT / "parts"
BIN = 10.0
OKEL = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}


def work(job):
    k, a, b = job
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    fh, n_in, n_ok = {}, 0, 0
    with open(SRC, "rb") as f:
        if a:
            f.seek(a - 1)
            f.readline()                      # до конца строки, начатой предыдущим куском
        while f.tell() < b:
            line = f.readline()
            if not line:
                break
            n_in += 1
            s = line.strip().decode("ascii", "replace")
            if not s or "." in s or "+" in s or "-]" in s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            if any(at.GetSymbol() not in OKEL or at.GetFormalCharge() or at.GetIsotope() for at in m.GetAtoms()):
                continue
            w = ExactMolWt(m)
            if not 100.0 <= w <= 1200.0:
                continue
            c = Chem.MolToSmiles(m)
            i = int(w // BIN)
            if i not in fh:
                fh[i] = open(PARTS / f"b{i:04d}_w{k:02d}.tsv", "w")
            fh[i].write(f"{w:.6f}\t{c}\n")
            n_ok += 1
    for h in fh.values():
        h.close()
    return k, n_in, n_ok


def parts(workers):
    PARTS.mkdir(parents=True, exist_ok=True)
    size = SRC.stat().st_size
    n = workers * 8
    edges = [size * i // n for i in range(n + 1)]
    tot_in = tot_ok = 0
    with Pool(workers) as pool:
        for k, n_in, n_ok in pool.imap_unordered(work, [(i, edges[i], edges[i + 1]) for i in range(n)]):
            tot_in += n_in
            tot_ok += n_ok
            print(f"кусок {k}: строк {n_in}, годных {n_ok} | всего {tot_in} / {tot_ok}", flush=True)
    print("ГОТОВО parts", tot_in, tot_ok, flush=True)


def merge():
    bins = sorted({p.name[:5] for p in PARTS.glob("b*_w*.tsv")})
    masses, offs, total_b, n = [], [0], 0, 0
    with open(OUT / "np_smiles.bin", "wb") as fb:
        for b in bins:
            d = {}
            for p in PARTS.glob(f"{b}_w*.tsv"):
                with open(p) as f:
                    for line in f:
                        w, c = line.rstrip("\n").split("\t")
                        d[c] = float(w)
            for c, w in sorted(d.items(), key=lambda x: (x[1], x[0])):
                e = c.encode("ascii")
                fb.write(e)
                total_b += len(e)
                masses.append(w)
                offs.append(total_b)
            n += len(d)
            print(b, len(d), "всего", n, flush=True)
    np.save(OUT / "np_mass.npy", np.asarray(masses, np.float64))
    np.save(OUT / "np_off.npy", np.asarray(offs, np.int64))
    raw = np.memmap(OUT / "np_smiles.bin", dtype=np.uint8, mode="r")
    np.save(OUT / "np_smiles.npy", raw)
    del raw
    os.remove(OUT / "np_smiles.bin")
    print("ГОТОВО merge: структур", n, "байт SMILES", total_b, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("parts", "merge"))
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    parts(a.workers) if a.cmd == "parts" else merge()
