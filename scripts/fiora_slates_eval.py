"""Оценка FIORA-OS на наборах make_fiora_slates.py: место верной структуры и ущерб верным лидерам (EXPERIMENTS §191).

  .venv/bin/python scripts/fiora_slates_eval.py

Скор кандидата — косинус (√интенсивность, допуск 0.01 Да) слитого по энергиям предсказания со слитым спектром запроса того же аддукта, пики
ниже предшественника − 1.5 Да. Правило замены: первый по z-скору кандидат при отрыве от второго ≥ T встаёт лидером (у лидера есть предсказание).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from frag_pair_isomers import TESTS  # noqa: E402

GEN = Path("/mnt/raid/ashot/gen/fiora")


def merge(mzs, its, pmz, top=150):
    d = {}
    for mz, it in zip(mzs, its):
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        k = (mz < pmz - 1.5) & (it > 0)
        if not k.any():
            continue
        for a, b in zip(mz[k], it[k] / it[k].max()):
            q = round(a / 0.01)
            if b > d.get(q, (0, 0))[1]:
                d[q] = (a, b)
    if not d:
        return None
    v = np.array(sorted(d.values()))
    v = v[np.sort(np.argsort(-v[:, 1])[:top])]
    w = np.sqrt(v[:, 1])
    return v[:, 0], w / np.linalg.norm(w)


def cosine(a, b, tol=0.01):
    if a is None or b is None:
        return np.nan
    pr = [(a[1][i] * b[1][j], i, j) for i in range(len(a[0])) for j in range(np.searchsorted(b[0], a[0][i] - tol), np.searchsorted(b[0], a[0][i] + tol))]
    s, ua, ub = 0.0, set(), set()
    for v, i, j in sorted(pr, reverse=True):
        if i not in ua and j not in ub:
            ua.add(i), ub.add(j)
            s += v
    return s


def main():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    pred = json.load(gzip.open(GEN / "fiora_preds.json.gz", "rt"))
    lab = json.load(open(GEN / "labels.json"))
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    te = te.assign(m=te.molecule_id.astype(str))
    by = {k: g for k, g in te.groupby(["m", "adduct"])}
    rows = []
    for key, v in lab.items():
        kind, m = key.split("|")
        g = by[(m, v["mode"])]
        pmz = float(g.precursor_mz.median())
        q = merge(g.ms2_mzs, g.ms2_normalized_intensities, pmz)
        sc = []
        for i in range(len(v["smiles"])):
            p = [pred.get(f"{key}|{i}|{ce}") for ce in (20, 40, 60)]
            p = [x for x in p if x]
            sc.append(cosine(q, merge([x["mz"] for x in p], [x["it"] for x in p], pmz)) if p else np.nan)
        sc = np.array(sc, float)
        hit = [i for i, k in enumerate(v["keys"]) if k == v["ans"]]
        ok = np.isfinite(sc)
        r = dict(kind=kind, m=m, set="R1h" if m[0] in "ah" else m[:3], n=len(sc), lead=v["keys"][0] == v["ans"], i0=hit[0] if hit else -1, scored=int(ok.sum()), lead_ok=bool(ok[0]))
        if hit and ok[hit[0]] and ok.sum() >= 2:
            z = (sc - np.nanmean(sc)) / (np.nanstd(sc) + 1e-9)
            r.update(rank=int((np.nan_to_num(sc, nan=-1) >= sc[hit[0]]).sum()), top=int(np.nanargmax(sc)), gap=float(np.sort(z[ok])[-1] - np.sort(z[ok])[-2]))
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_parquet(GEN / "eval.parquet")
    for (k, s), x in d.groupby(["kind", "set"]):
        y = x[x["rank"].notna()]
        print(f"{k:4s} {s}: наборов {len(x)}, у верной структуры есть предсказание {len(y)} (кандидатов в наборе, медиана {y.n.median():.0f}) | FIORA ставит верную первой у {int((y['rank'] == 1).sum())} (случайно ≈ {(1 / y.n).sum():.1f}), ≤ 3 у {int((y['rank'] <= 3).sum())}, ≤ 5 у {int((y['rank'] <= 5).sum())}"
              + (f" | лидер базы верен у {int(y.lead.sum())}" if k == "list" else ""))
    L = d[(d.kind == "list") & d["rank"].notna() & d.lead_ok]
    print("\nзамена лидера внутри мест 1–5 (все наборы list):")
    for T in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5):
        a = L[(L.top != 0) & (L.gap >= T)]
        print(f"   отрыв ≥ {T}: замен {len(a)}, найдено {int((a.top == a.i0).sum())}, потеряно {int(a.lead.sum())} | " + " | ".join(f"{s}: {len(b)} / +{int((b.top == b.i0).sum())} / −{int(b.lead.sum())}" for s, b in a.groupby("set")))
    M = d[(d.kind == "miss") & d["rank"].notna()]
    print("\nпромахи (лидер списка + 25 изомеров, верная структура внутри по построению):")
    for T in (0.0, 0.5, 1.0):
        a = M[M.gap >= T]
        print(f"   отрыв ≥ {T}: наборов {len(a)}, первый — верная структура {int((a['rank'] == 1).sum())}, первый — не лидер {int((a.top != 0).sum())}")
    b = pd.read_parquet("/mnt/raid/ashot/gen/full_iso/eval.parquet").set_index("m")["сумма 4"]
    print("   для сравнения, по сумме четырёх без FIORA первый у", int((M.m.map(b) <= 1).sum()), "из", len(M))


if __name__ == "__main__":
    main()
