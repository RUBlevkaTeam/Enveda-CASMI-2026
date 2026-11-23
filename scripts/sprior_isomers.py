"""Идея A (EXPERIMENTS §180): SPRIOR в ранжировании изомеров PubChem — данные «глубокой» проверки §131 (pcrank_check).

  .venv/bin/python scripts/sprior_isomers.py

Для молекул R1t (timsTOF, энергии 20 / 40 / 60) из набора §131: до 3 000 изомеров PubChem формулы ответа, скоры трёх наших моделей
(FPNet, MSNet-DANN, DreaMS-DANN). Место ответа: ансамбль (средний z трёх моделей) → ансамбль + w · z(SPRIOR). Вопрос идеи A — сколько
ответов попадает в первые 25 и на каком месте.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import sprior  # noqa: E402

D = Path("/mnt/raid/ashot/gen/pcrank_check")


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def main():
    model = sprior.Model("/mnt/raid/ashot/gen/sprior/v1")
    lab = json.load(open(D / "isomer_deep_labels.json"))
    sc = {k: json.load(open(D / f"deep_scores_{k}.json")) for k in ("fpnet", "pcdann", "dreamsdann")}
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    te = te.assign(_m=te.molecule_id.astype(str))
    print("наборы:", pd.Series([v["sub"] for v in lab.values()]).value_counts().to_dict())
    rows = []
    with Pool(10) as pool:
        for m, v in lab.items():
            if v["sub"] != "r1t":
                continue
            q = te[te._m.isin([m, "r1t_" + m])]
            sp = model.molecule_spectra(q.to_dict("records"))
            cand = [s for s in sc["fpnet"][m] if all(s in sc[k][m] for k in sc)]
            if not sp or v["answer"] not in cand:
                rows.append(dict(m=m, n=len(cand), skip="нет спектров под модели" if not sp else "ответа нет среди скоренных"))
                continue
            F = pool.map(sprior.features, cand, chunksize=200)
            ok = [i for i, f in enumerate(F) if f is not None]
            cand = [cand[i] for i in ok]
            i0 = cand.index(v["answer"])
            ens = np.mean([z([sc[k][m][s] for s in cand]) for k in sc], axis=0)
            ll = model.loglik(sp, np.stack([F[i] for i in ok]))
            rk = lambda s: int(1 + (np.delete(s, i0) > s[i0]).sum())  # noqa: E731
            r = dict(m=m, n=len(cand), ens=rk(ens), sprior=rk(ll))
            for w in (0.25, 0.5, 1.0):
                r[f"w{w}"] = rk(ens + w * z(ll))
            rows.append(r)
    d = pd.DataFrame(rows)
    if "skip" in d:
        print("пропущено:", d.skip.value_counts().to_dict())
        d = d[d.skip.isna()] if d.skip.notna().any() else d
    d = d.dropna(subset=["ens"])
    print(d.drop(columns=[c for c in ("skip",) if c in d]).to_string(index=False))
    for c in ("ens", "sprior", "w0.25", "w0.5", "w1.0"):
        x = d[c]
        print(f"{c:7s}: медиана места {int(x.median())}, в первых 25 — {int((x <= 25).sum())} из {len(d)}, в первых 100 — {int((x <= 100).sum())}, Σ 1/место среди первых 25: {(1 / x[x <= 25]).sum():.2f}")


if __name__ == "__main__":
    main()
