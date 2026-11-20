"""Вставка изомеров ансамбля на 3-е место на старых списках R1t / R1l / R1n: отбор, нормировка и число вставок (EXPERIMENTS §150).

  .venv/bin/python scripts/ens_insert_local.py

Данные: полные наборы изомеров PubChem истинной формулы со скорами FPNet (f·z), MSNet-DANN и DreaMS-DANN
(/mnt/raid/ashot/gen/msnet_check/full_<набор>, §131), списки форка artifacts/x1/fork_pseudo_v3_full. Строки: library_max < 0.9 и формула
лидера равна истинной (на Kaggle доступна только формула лидера). Варианты:
  отбор       FPNet-500 | чередование FPNet и DreaMS-DANN до 500
  нормировка  z по отобранному пулу (как в ячейке `enst`) | масштабы по 128 случайным изомерам формулы
  вставка     1 или 23 кандидата, которых нет в списке (по ключу метрики), с 3-го места
Считается: сколько ответов возвращено в список, сколько верных ответов сдвинуто вниз, сумма ΔRR.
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
W = Path("/mnt/raid/ashot/gen/msnet_check")
RUN = ROOT / "artifacts/x1/fork_pseudo_v3_full"
TOPN, NRAND = 500, 128


def main():
    sub = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    lists = {m: v.split(";") for m, v in zip(sub.molecule_id, sub.smiles)}
    rng = np.random.default_rng(0)
    res = {}
    for s in ("r1t", "r1l", "r1n"):
        for f in sorted((W / f"full_{s}").glob("sets_*.json")):
            sets = json.loads(f.read_text())
            sc = {t: (json.loads(g.read_text()) if (g := f.with_name(f.name.replace("sets_", f"scores_{t}_"))).exists() else {}) for t in ("pcdann", "dreamsdann")}
            for name, out in sets.items():
                m = name.replace(":", "_", 1)
                if m not in lists or lib.get(m, 0.0) >= 0.9 or len(out) < 5:
                    continue
                smis = [x[0] for x in out]
                keys = [x[1] for x in out]
                lab = np.array([x[3] for x in out])
                if lab.sum() != 1:
                    continue
                ak = keys[int(np.argmax(lab))]
                lm, am = Chem.MolFromSmiles(lists[m][0]), Chem.MolFromSmiles(smis[int(np.argmax(lab))])
                if lm is None or am is None or CalcMolFormula(lm) != CalcMolFormula(am):
                    continue
                fz = np.array([x[2] for x in out], float)
                cols = [fz] + [np.array([np.nan if (sc[t].get(name) or {}).get(x) is None else sc[t][name][x] for x in smis], float) for t in ("pcdann", "dreamsdann")]
                lk = []
                for x in lists[m]:
                    k = kc.get(x) or metric_ik14(x)
                    if k and k not in lk:
                        lk.append(k)
                base_rr = 1 / (lk.index(ak) + 1) if ak in lk[:25] else 0.0
                of = np.argsort(-fz, kind="stable")
                od = np.argsort(-np.where(np.isfinite(cols[2]), cols[2], -1e9), kind="stable")
                selA = of[:TOPN]
                selB, seen = [], set()
                for a, b in zip(of, od):
                    for i in (a, b):
                        if i not in seen and len(selB) < TOPN:
                            seen.add(i)
                            selB.append(i)
                selB = np.array(selB)
                rnd = rng.choice(len(smis), size=min(NRAND, len(smis)), replace=False)

                def score(sel, norm):
                    tot = np.zeros(len(sel))
                    for c in cols:
                        ref = c[sel] if norm == "pool" else c[rnd]
                        ok = np.isfinite(ref)
                        if ok.sum() < 2:
                            continue
                        z = (c[sel] - np.nanmean(ref[ok])) / (np.nanstd(ref[ok]) + 1e-9)
                        tot += np.where(np.isfinite(z), z, -3.0)
                    return sel[np.argsort(-tot, kind="stable")]

                for vn, sel, norm in (("FPNet-500, z по пулу", selA, "pool"), ("FPNet-500, масштаб по 128", selA, "rand"),
                                      ("чередование, z по пулу", selB, "pool"), ("чередование, масштаб по 128", selB, "rand")):
                    order = score(sel, norm)
                    newk = []
                    for i in order:
                        k = keys[i]
                        if k and k not in lk and k not in newk:
                            newk.append(k)
                        if len(newk) >= 23:
                            break
                    for k_ins in (1, 23):
                        nl = (lk[:2] + newk[:k_ins] + lk[2:])[:25]
                        rr = 1 / (nl.index(ak) + 1) if ak in nl else 0.0
                        r = res.setdefault((s, vn, k_ins), dict(n=0, ret=0, first=0, down=0, d=0.0))
                        r["n"] += 1
                        r["ret"] += base_rr == 0 and rr > 0
                        r["first"] += base_rr == 0 and bool(newk) and newk[0] == ak
                        r["down"] += 0 < rr < base_rr or (base_rr > 0 and rr == 0)
                        r["d"] += rr - base_rr
    for s in ("r1t", "r1l", "r1n"):
        print(f"== {s}")
        for (ss, vn, k), r in res.items():
            if ss == s:
                print(f"   {vn:<28} вставок {k:2d}: строк {r['n']:3d}, ответ возвращён {r['ret']:2d} (первым из новых {r['first']:2d}), сдвинуто вниз {r['down']:2d}, ΔRR {r['d']:+.3f}")
    print("== все три набора")
    for vn in dict.fromkeys(v for _, v, _ in res):
        for k in (1, 23):
            a = [r for (ss, v, kk), r in res.items() if v == vn and kk == k]
            print(f"   {vn:<28} вставок {k:2d}: строк {sum(r['n'] for r in a):3d}, возвращён {sum(r['ret'] for r in a):2d}, сдвинуто вниз {sum(r['down'] for r in a):2d}, ΔRR {sum(r['d'] for r in a):+.3f}")


if __name__ == "__main__":
    main()
