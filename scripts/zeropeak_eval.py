"""«Ноль-пик» (EXPERIMENTS §217): сильный предсказанный фрагмент, которого нет в спектре, как свидетельство против кандидата.

  OMP_NUM_THREADS=8 .venv/bin/python scripts/zeropeak_eval.py

Предсказанные спектры — атлас ICEBERG (/dav/public; хранилище store_acc_np-r1h-r1t_{pos,neg}: максимум по энергиям, 150 пиков, sqrt,
норма 1; ключ — первый блок InChIKey ответа сервера ≈ ключ метрики). Списки — итоговые 25 прогонов псевдотестов (unique_fork_pseudo.SETS).
Запрос: [M+H]+ → pos, [M-H]- → neg; для косинуса — isdb.query_spectrum (150 пиков), для «отсутствия» — все пики запроса ≥ REL от максимума.
Признаки кандидата: cos (isdb.cosine), miss = доля энергии предсказания (Σ w²) в пиках без пика запроса в ±TOL, miss10 = доля из 10 сильнейших
предсказанных пиков без пика запроса. Оценка: (1) попарно ответ против прочих кандидатов со спектром — доля пар, где признак за ответ
(AUC); (2) остаточная польза miss при данном cos — AUC miss в парах с близким cos (|Δcos| < 0.05); (3) слой как isdb: места 2–25
пересортированы по z(−ln места) + LAM · z(score), score = cos или cos − B · miss; ΔRR к спискам.
R1t — Enveda timsTOF (чистый: ICEBERG учился на публичных библиотеках); R1h / R1l / R1n — для справки (возможна утечка через обучение).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402
from casmi import isdb  # noqa: E402

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
TEST = {"R1h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "R1t/l/n": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"}
MODES = {"[M+H]+": "pos", "[M-H]-": "neg"}
TOL, REL = 0.01, 0.005


class Acc:
    def __init__(self):
        self.d = {}
        for m in ("pos", "neg"):
            z = np.load(AT / f"store_acc_np-r1h-r1t_{m}.npz")
            self.d[m] = (dict(zip(z["keys"].tolist(), range(len(z["keys"])))), z["off"], z["mz"], z["w"])

    def get(self, mode, key):
        k, off, mz, w = self.d[mode]
        i = k.get(key)
        if i is None:
            return None
        return mz[off[i]:off[i + 1]].astype(float), w[off[i]:off[i + 1]].astype(float)


def all_peaks(rows):
    mz = np.concatenate([np.asarray(r["ms2_mzs"], float) for r in rows])
    it = np.concatenate([np.asarray(r["ms2_normalized_intensities"], float) / max(float(np.max(r["ms2_normalized_intensities"])) if len(r["ms2_normalized_intensities"]) else 1.0, 1e-9) for r in rows])
    return np.sort(mz[it >= REL])


def feats(q, qa, p):
    pm, pw = p
    cos = isdb.cosine(q, p)
    lo, hi = np.searchsorted(qa, pm - TOL, "left"), np.searchsorted(qa, pm + TOL, "right")
    absent = hi <= lo
    e = pw ** 2
    miss = float(e[absent].sum() / max(e.sum(), 1e-12))
    top = np.argsort(-pw)[:10]
    miss10 = float(absent[top].mean()) if len(top) else 0.0
    return cos, miss, miss10


def zs(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def main():
    st = Acc()
    for name, (run, answers) in U.SETS.items():
        L, ans, lib = U.load(run, answers)
        te = pd.read_parquet(ROOT / TEST[name])
        te["molecule_id"] = te.molecule_id.astype(str)
        groups = {}
        for m, g in te.groupby("molecule_id"):
            groups[m] = g
        rows = []
        for m, ks in L.items():
            if m not in ans or m not in groups:
                continue
            g = groups[m]
            ad = g.adduct.astype(str).value_counts()
            ad = [a for a in ad.index if a in MODES]
            if not ad:
                continue
            a = ad[0]; mode = MODES[a]
            rr_ = [r for _, r in g[g.adduct.astype(str) == a].iterrows()]
            q = isdb.query_spectrum(rr_); qa = all_peaks(rr_)
            for i, k in enumerate(ks[:25]):
                p = st.get(mode, k)
                if p is None:
                    continue
                c, ms, m10 = feats(q, qa, p)
                rows.append(dict(set=m.split("_")[0] if name != "R1h" else "r1h", m=m, rank=i + 1, key=k, ans=k == ans[m], cos=c, miss=ms, miss10=m10,
                                 lib=lib.get(m, 0.0)))
        T = pd.DataFrame(rows)
        for s, S in T.groupby("set"):
            have = S.groupby("m").ans.any()
            mm = have[have].index
            S2 = S[S.m.isin(mm)]
            n_c = S2.groupby("m").size()
            S2 = S2[S2.m.isin(n_c[n_c >= 2].index)]
            print(f"== {s}: молекул со спектрами кандидатов {S.m.nunique()}, с ответом в 25 и спектром ответа {len(mm)}, из них ≥ 2 кандидатов со спектром {S2.m.nunique()}"
                  f" | ответ: miss {S2[S2.ans].miss.mean():.3f}, прочие {S2[~S2.ans].miss.mean():.3f}; cos {S2[S2.ans].cos.mean():.3f} / {S2[~S2.ans].cos.mean():.3f}")
            # (1)(2) попарно
            win = {f: [] for f in ("cos", "-miss", "-miss10", "rank")}
            close = []
            for m, g in S2.groupby("m"):
                a = g[g.ans].iloc[0]
                for _, b in g[~g.ans].iterrows():
                    for f, va, vb in (("cos", a.cos, b.cos), ("-miss", -a.miss, -b.miss), ("-miss10", -a.miss10, -b.miss10), ("rank", -a["rank"], -b["rank"])):
                        win[f].append(1.0 if va > vb else 0.5 if va == vb else 0.0)
                    if abs(a.cos - b.cos) < 0.05:
                        close.append(1.0 if a.miss < b.miss else 0.5 if a.miss == b.miss else 0.0)
            print("   AUC попарно (ответ против прочих): " + ", ".join(f"{f} {np.mean(v):.3f}" for f, v in win.items()) +
                  f" | miss при близком cos: {np.mean(close) if close else float('nan'):.3f} ({len(close)} пар)")
            # (3) слой
            base = {}
            for m in S.m.unique():
                base[m] = U.rr(L[m], ans[m])
            for lam in (0.25, 0.5, 1.0):
                for B in (0.0, 0.5, 1.0, 2.0):
                    tot = 0.0; better = worse = 0
                    for m in S.m.unique():
                        ks = L[m][:25]
                        g = S[S.m == m].set_index("key")
                        if len(g) < 2 or len(ks) < 3:
                            continue
                        sc = np.array([g.cos.get(k, np.nan) - B * g.miss.get(k, 0.0) for k in ks])
                        okm = ~np.isnan(sc)
                        sc = np.where(okm, sc, np.nanmean(sc))
                        tail = np.arange(1, len(ks))
                        v = zs(-np.log(tail + 1)) + lam * zs(sc[1:])
                        new = [ks[0]] + [ks[1:][j] for j in np.argsort(-v, kind="stable")]
                        d = U.rr(new, ans[m]) - base[m]
                        tot += d; better += d > 1e-9; worse += d < -1e-9
                    print(f"   слой места 2–25, LAM {lam:4.2f}, score = cos − {B:3.1f}·miss: ΔRR {tot:+6.2f} (лучше {better}, хуже {worse})")


if __name__ == "__main__":
    main()
