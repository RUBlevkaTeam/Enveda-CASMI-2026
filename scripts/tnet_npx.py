"""Сеть внутри теста на enveda-np-examples (EXPERIMENTS §108): плотность рёбер, точность ребра, достижимость ответа.

  .venv/bin/python scripts/tnet_npx.py [--tau 0.6] [--lib enveda-np-examples] [--limit N] [--seed 0]

Набор играет роль теста: 250 структур timsTOF. Для каждого ребра i—j берём ИСТИННУЮ структуру соседа как родителя
(верхняя граница: в тесте родитель — лидер списка, он верен не всегда) и смотрим, есть ли истинная структура j среди
продуктов правок. Печатает агрегаты; ответы теста не используются (набор из train).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import tnet  # noqa: E402
from casmi.e1 import chem  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="enveda-np-examples")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="случайная подвыборка структур (для больших библиотек)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cols = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=cols, filter=pc.field("ingest_lib") == a.lib).to_pandas()
    t = t.rename(columns={"inchikey14": "molecule_id"})
    if a.limit:
        keep = pd.Series(t.molecule_id.unique()).sample(a.limit, random_state=a.seed)
        t = t[t.molecule_id.isin(set(keep))]
    smi = t.groupby("molecule_id").normalized_smiles.first().to_dict()
    t0 = time.time()
    mols = tnet.build_mols(t)
    key = {m: chem.raw_key(chem.standardize_smiles(s) or s) for m, s in smi.items()}
    edges = tnet.find_edges(mols, tau=a.tau, max_steps=a.steps)
    print(f"молекул {len(mols)}, рёбер {len(edges)} (изомерных {sum(e['iso'] for e in edges)}), {time.time() - t0:.0f} с")
    deg = {}
    for e in edges:
        deg[e["a"]] = deg.get(e["a"], 0) + 1
        deg[e["b"]] = deg.get(e["b"], 0) + 1
    print(f"молекул с соседом: {len(deg)} ({len(deg) / len(mols):.1%})")
    rows = []
    for e in edges:
        for src, dst, d in ((e["a"], e["b"], e["delta"]), (e["b"], e["a"], -e["delta"])):
            if e["iso"]:
                rows.append(dict(src=src, dst=dst, iso=True, sim=e["sim"], n=1, hit=key[src] == key[dst], pos=1, combo="iso"))
                continue
            pr = tnet.products(smi[src], d, max_steps=a.steps, keyfn=chem.raw_key)
            ks = [p["key"] for p in pr]
            hit = key[dst] in ks
            rows.append(dict(src=src, dst=dst, iso=False, sim=e["sim"], n=len(pr), hit=hit, pos=ks.index(key[dst]) + 1 if hit else 0,
                             combo=pr[ks.index(key[dst])]["combo"] if hit else ""))
    r = pd.DataFrame(rows)
    print("рёбер по sim:", {lo: int(sum(e["sim"] >= lo for e in edges)) for lo in (0.6, 0.7, 0.8, 0.9)}, flush=True)
    print(f"направленных рёбер {len(r)}, {time.time() - t0:.0f} с")
    for lo in (0.6, 0.7, 0.8, 0.9):
        q = r[(r.sim >= lo) & ~r.iso]
        if len(q):
            print(f"  sim ≥ {lo}: рёбер {len(q)}, ответ среди продуктов {q.hit.mean():.2f}, продуктов (медиана) {q.n.median():.0f}, "
                  f"молекул с ответом {q[q.hit].dst.nunique()} ({q[q.hit].dst.nunique() / len(mols):.1%})")
    hit = r[r.hit & ~r.iso]
    print("правки у попаданий:", hit.combo.value_counts().head(12).to_dict())
    print("место ответа среди продуктов своего родителя (попадания): медиана", hit.pos.median(), "среднее 1/место", (1 / hit.pos).mean().round(3))
    # предложение по весам: родители — истинные структуры, уверенность 1
    prop = tnet.propose(mols, edges, smi, {m: 1.0 for m in mols}, keyfn=chem.raw_key, max_steps=a.steps)
    rr, rk = [], []
    for m, pr in prop.items():
        ks = [p["key"] for p in pr]
        rk.append(ks.index(key[m]) + 1 if key[m] in ks else 0)
    rk = np.array(rk)
    print(f"молекул с продуктами {len(rk)} ({len(rk) / len(mols):.1%}); ответ среди продуктов {int((rk > 0).sum())} "
          f"({(rk > 0).sum() / len(mols):.1%} всех); на 1-м {int((rk == 1).sum())}, в первых 2 {int(((rk > 0) & (rk <= 2)).sum())}, "
          f"в первых 5 {int(((rk > 0) & (rk <= 5)).sum())}; MRR среди молекул с ответом {np.mean(1 / rk[rk > 0]) if (rk > 0).any() else 0:.3f}")
    if a.out:
        r.to_parquet(a.out, index=False)
        json.dump(dict(mols=len(mols), edges=len(edges)), open(a.out + ".json", "w"))


if __name__ == "__main__":
    main()
