"""Атлас ICEBERG с учётом энергии столкновений (EXPERIMENTS §122): сравнивать спектр запроса с предсказанием на подходящей энергии.

  .venv/bin/python scripts/atlas_ce_check.py [r1t|r1h]

Сейчас слой сливает все энергии атласа в один спектр и все спектры молекулы в один запрос. Здесь: (1) какая энергия атласа лучше всего
совпадает с истинной структурой для каждой энергии запроса (калибровка шкалы timsTOF → атлас); (2) ранжирование кандидатов по среднему
косинусу «спектр запроса против предсказания на сопоставленной энергии» против слитого варианта.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
from casmi import isdb  # noqa: E402


def norm(peaks, top=150):
    d = {}
    mx = max((p[1] for p in peaks), default=0) or 1.0
    for mz, v in peaks:
        k = round(mz, 2)
        d[k] = max(d.get(k, 0.0), v / mx)
    if not d:
        return None
    mz = np.array(sorted(d))
    w = np.array([d[k] for k in mz])
    keep = np.sort(np.argsort(-w)[:top])
    mz, w = mz[keep], np.sqrt(w[keep])
    return mz, w / max(np.linalg.norm(w), 1e-12)


def ce_of(r):
    v = r["collision_energy_ev"]
    try:
        v = np.atleast_1d(np.asarray(v, float))
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) == 1 else -1.0      # −1: суммарный спектр нескольких энергий
    except Exception:  # noqa: BLE001
        return -1.0


def main():
    A.SET = sys.argv[1] if len(sys.argv) > 1 else "r1t"
    js, ans, kc, ev, te = A.jobs()
    te = te.assign(_m=te.molecule_id.astype(str))
    data = []
    for m, ads, lst in js:
        if not all(A.path(s, ad).exists() for s in lst for ad in ads):
            continue
        i0 = [i for i, s in enumerate(lst) if kc.get(s) == ans[m]][0]
        per_ad = {}
        for ad in ads:
            rows = te[(te._m == m) & (te.adduct == ad)].to_dict("records")
            recs = [json.load(gzip.open(A.path(s, ad), "rt")) for s in lst]
            cands = [({int(ce): norm(pk) for ce, pk in r["spectra"]} if r.get("ok") else None) for r in recs]
            merged = [(A.spectrum(r) if r.get("ok") else None) for r in recs]
            per_ad[ad] = (rows, cands, merged)
        data.append((m, i0, len(lst), per_ad))
    print(A.SET, "молекул", len(data))
    # 1. калибровка: средний косинус истинной структуры по (энергия запроса, энергия атласа)
    acc = {}
    for m, i0, n, per_ad in data:
        for ad, (rows, cands, merged) in per_ad.items():
            c = cands[i0]
            if not c:
                continue
            for r in rows:
                q = isdb.query_spectrum([r])
                qe = ce_of(r)
                for ce, sp in c.items():
                    if sp is not None:
                        acc.setdefault((qe, ce), []).append(isdb.cosine(q, sp))
    t = pd.Series({k: np.mean(v) for k, v in acc.items()}).unstack(0)
    cnt = pd.Series({k: len(v) for k, v in acc.items()}).unstack(0).max()
    print("энергии запроса (число спектров):", cnt.to_dict())
    best = {}
    for qe in t.columns:
        col = t[qe].dropna()
        top = col.sort_values(ascending=False).head(3)
        best[qe] = int(top.index[0])
        print(f"  запрос CE {qe:5.1f}: лучшие энергии атласа {[(int(i), round(v, 3)) for i, v in top.items()]}; при слиянии всех энергий —")
    # 2. ранжирование
    def rank(score, i0):
        s = np.array(score, float)
        if not np.isfinite(s[i0]):
            return len(s)
        return 1 + int(np.nansum(s > s[i0]))

    res = {"слитый (как сейчас)": [], "по энергиям, окно ±1 уровень": [], "по энергиям, точное сопоставление": [], "максимум по энергиям атласа": []}
    for m, i0, n, per_ad in data:
        sc = {k: [[] for _ in range(n)] for k in res}
        for ad, (rows, cands, merged) in per_ad.items():
            qm = isdb.query_spectrum(rows)
            for i in range(n):
                if merged[i] is not None:
                    sc["слитый (как сейчас)"][i].append(isdb.cosine(qm, merged[i]))
            for r in rows:
                q = isdb.query_spectrum([r])
                qe = ce_of(r)
                for i, c in enumerate(cands):
                    if not c:
                        continue
                    ces = sorted(c)
                    b = best.get(qe)
                    if b is None or b not in c:
                        b = ces[len(ces) // 2]
                    j = ces.index(b)
                    win = [c[x] for x in ces[max(0, j - 1):j + 2] if c[x] is not None]
                    sc["по энергиям, точное сопоставление"][i].append(isdb.cosine(q, c[b]) if c[b] is not None else 0.0)
                    sc["по энергиям, окно ±1 уровень"][i].append(max(isdb.cosine(q, s) for s in win) if win else 0.0)
                    sc["максимум по энергиям атласа"][i].append(max(isdb.cosine(q, s) for s in c.values() if s is not None))
        for k in res:
            res[k].append((rank([np.mean(v) if v else np.nan for v in sc[k]], i0), i0 + 1))
    for k, v in res.items():
        rk = np.array([x[0] for x in v])
        base = np.array([x[1] for x in v])
        print(f"{k:38s} один скор: MRR {np.mean(1 / rk):.3f}, первым {int((rk == 1).sum())} из {len(rk)} | список форка MRR {np.mean(1 / base):.3f}, первым {int((base == 1).sum())}")


if __name__ == "__main__":
    main()
