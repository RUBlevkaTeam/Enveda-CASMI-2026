"""Вставка изомеров ансамбля на 3-е место на списках R1h (EXPERIMENTS §150): FPNet-300 истинной формулы, z по пулу.

  .venv/bin/python scripts/ens_insert_r1h.py [папка прогона = artifacts/pseudo_h/run]

Скоры: первые 300 изомеров PubChem по FPNet (isomer_top300_r1h_true.json) + MSNet-DANN и DreaMS-DANN на них (r1h_top300, §139).
Строки: library_max < 0.9, формула лидера равна истинной. Вставляется 1 или 23 кандидата, которых нет в списке (официальный ключ).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_ik14  # noqa: E402

RDLogger.DisableLog("rdApp.*")
W = Path("/mnt/raid/ashot/gen/pcrank_check")


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -3.0) if ok.sum() > 1 else np.zeros(len(v))


def main(run="artifacts/pseudo_h/run"):
    run = ROOT / run
    tops = {k.split(":", 1)[1]: v for k, v in json.load(open(W / "isomer_top300_r1h_true.json")).items() if v}
    sc = {t: json.load(open(W / f"r1h_top300/scores_{t}.json")) for t in ("pcdann", "dreamsdann")}
    ans = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    ANS = dict(zip(ans.molecule_id.astype(str), ans.metric_key))
    AF = {m: CalcMolFormula(Chem.MolFromSmiles(s)) for m, s in zip(ans.molecule_id.astype(str), ans.smiles)}
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    res = {k: dict(n=0, ret=0, first=0, down=0, d=0.0) for k in (1, 23)}
    skip = dict(lib=0, formula=0, no_scores=0)
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = v.split(";")
        if lib.get(m, 0.0) >= 0.9:
            skip["lib"] += 1
            continue
        lm = Chem.MolFromSmiles(lst[0])
        if lm is None or CalcMolFormula(lm) != AF.get(m):
            skip["formula"] += 1
            continue
        top = tops.get(m)
        if not top or len(top) < 2:
            skip["no_scores"] += 1
            continue
        sm = [x for x, _ in top]
        s = (z([f for _, f in top]) + sum(z([np.nan if (sc[t].get(m) or {}).get(x) is None else sc[t][m][x] for x in sm]) for t in sc)) / 3
        lk = []
        for x in lst:
            k = kc.get(x) or metric_ik14(x)
            if k and k not in lk:
                lk.append(k)
        ak = ANS[m]
        base = 1 / (lk.index(ak) + 1) if ak in lk[:25] else 0.0
        newk = []
        for i in np.argsort(-s, kind="stable"):
            k = metric_ik14(sm[int(i)])
            if k and k not in lk and k not in newk:
                newk.append(k)
            if len(newk) >= 23:
                break
        for kk, r in res.items():
            nl = (lk[:2] + newk[:kk] + lk[2:])[:25]
            rr = 1 / (nl.index(ak) + 1) if ak in nl else 0.0
            r["n"] += 1
            r["ret"] += base == 0 and rr > 0
            r["first"] += base == 0 and bool(newk) and newk[0] == ak
            r["down"] += 0 < rr < base or (base > 0 and rr == 0)
            r["d"] += rr - base
    print(f"R1h, прогон {run.name}: пропущено {skip}")
    for kk, r in res.items():
        print(f"   FPNet-300, z по пулу, вставок {kk:2d}: строк {r['n']}, ответ возвращён {r['ret']} (первым из новых {r['first']}), сдвинуто вниз {r['down']}, ΔRR {r['d']:+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
