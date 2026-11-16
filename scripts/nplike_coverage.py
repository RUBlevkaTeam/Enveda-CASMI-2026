"""Покрытие ответов базой сгенерированных природоподобных структур (EXPERIMENTS §121).

  .venv/bin/python scripts/nplike_coverage.py

Для каждого ответа: есть ли он в хранилище np_* (окно массы ±0.5 мДа, сверка по первому блоку InChIKey), сколько там изомеров формулы.
Наборы: R1h (с разбивкой «в списке форка / срезан / не найден / нет в PubChem»), R1t / R1l / R1n. Честная доля — среди ответов, которых
нет в обучающем списке генератора (coconut_train80.txt): остальные модель видела.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NP = Path("/mnt/raid/ashot/gen/ext/nplike")
W = {}


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    W.update(m=np.load(NP / "np_mass.npy", mmap_mode="r"), o=np.load(NP / "np_off.npy", mmap_mode="r"), b=np.load(NP / "np_smiles.npy", mmap_mode="r"))


def key(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None, None
    Chem.RemoveStereochemistry(m)
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return Chem.MolToInchiKey(m)[:14], CalcMolFormula(m), ExactMolWt(m)


def one(task):
    name, smi = task
    k, f, w = key(smi)
    if k is None:
        return name, None, 0, False
    a, b = int(np.searchsorted(W["m"], w - 5e-4)), int(np.searchsorted(W["m"], w + 5e-4, "right"))
    n, hit = 0, False
    for i in range(a, b):
        s = bytes(W["b"][W["o"][i]:W["o"][i + 1]]).decode("ascii")
        kk, ff, _ = key(s)
        if ff != f:
            continue
        n += 1
        hit = hit or kk == k
    return name, k, n, hit


def main():
    tasks, meta = [], {}
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    wc = pd.read_csv(ROOT / "artifacts/pseudo_h/wide_check_fpnet.csv").set_index("m")
    for m, s in zip(a.molecule_id.astype(str), a.smiles):
        tasks.append((m, s))
        meta[m] = dict(set="R1h", grp=wc.grp.get(m, "?"), in_np=bool(wc.in_np.get(m, False)))
    for tag, d in (("r1t", "pseudo_e180"), ("r1l", "pseudo_light"), ("r1n", "pseudo")):
        t = pd.read_csv(ROOT / f"artifacts/{d}/answers.csv")
        for m, s in zip(t.molecule_id.astype(str), t.smiles):
            if isinstance(s, str):
                tasks.append((f"{tag}_{m}", s.split(",")[0]))
                meta[f"{tag}_{m}"] = dict(set=tag, grp="-", in_np=False)
    with Pool(16, initializer=init) as pool:
        tr = set(pool.map(_k14, [l.strip() for l in open(NP / "coconut_train80.txt") if l.strip()], chunksize=2000))
        rows = [dict(m=n, key=k, isomers=c, hit=h, **meta[n]) for n, k, c, h in pool.imap_unordered(one, tasks, chunksize=4)]
    r = pd.DataFrame(rows)
    r["seen"] = r.key.isin(tr)
    r.to_csv(ROOT / "artifacts/pseudo_h/nplike_coverage.csv", index=False)
    print("обучающих ключей генератора", len(tr))
    for (s, seen), q in r.groupby(["set", "seen"]):
        print(f"{s:4s} {'модель видела' if seen else 'модель НЕ видела'}: молекул {len(q):3d}, ответ в базе {int(q.hit.sum()):3d} ({q.hit.mean():.0%}), изомеров формулы в базе медиана {q.isomers.median():.0f}")
    h = r[(r.set == "R1h")]
    print(h.groupby(["grp", "seen"]).agg(n=("m", "size"), in_base=("hit", "sum")).to_string())


def _k14(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return Chem.MolToInchiKey(m)[:14]


if __name__ == "__main__":
    main()
