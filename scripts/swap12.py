"""Классификатор 1↔2 (EXPERIMENTS §209): менять ли местами 1-е и 2-е места итогового списка базы.

  .venv/bin/python scripts/swap12.py feats h vt509b        # признаки → /mnt/raid/ashot/gen/pseudo3/swap12_<набор>_<база>.parquet
  .venv/bin/python scripts/swap12.py cv h vt509b           # повторная перекрёстная проверка внутри набора
  .venv/bin/python scripts/swap12.py cross h tln vt509b    # обучение на одном наборе, проверка на другом

Признаки — только то, что есть в рабочей папке кернела к последнему шагу: снимки этапов (места кандидатов 1 и 2, сколько раз
каждый был лидером), `vt_lists.json` яруса (вставлен ли кандидат ярусом, z-оценка FPNet в окне), `libmax.csv`, спектры теста.
Цель: на молекулах, где ответ — 1-й или 2-й итога, y = 1, если ответ 2-й. Замена: p > порог. Выигрыш замены +0.5 RR, если ответ
был 2-м, −0.5 — если 1-м; на прочих молекулах замена ничего не меняет.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from pseudo3_eval import ANS, G, ORDER  # noqa: E402

TEST = {"h": [ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet"], "tln": [ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"]}
KEYSNAP = ["submission_e006_control", "submission_public0466", "variants/submission_V0", "variants/submission_V2", "variants/submission_V4",
           "variants/submission_CUSTOM", "submission_before_mass_lead", "submission_pre_alead", "submission_pre_apex_extlib", "submission_before_vt"]


def keys(s, kc):
    out = []
    for x in s.split(";"):
        k = kc.get(x)
        if k and k not in out:
            out.append(k)
    return out


def feats(which, base):
    ans = P.answers(ANS[which])
    x = G / f"{base}_{which}" / "x"
    st = {s: pd.read_csv(x / f"{s}.csv", dtype=str, keep_default_na=False) for s in ORDER[base] if (x / f"{s}.csv").exists()}
    kc = P.keys_for([v for t in st.values() for s in t.smiles for v in s.split(";") if v])
    L = {s: {m: keys(v, kc) for m, v in zip(t.molecule_id, t.smiles)} for s, t in st.items()}
    fin = L["submission"]
    snaps = [s for s in L if s != "submission"]
    vt = json.loads((x / "vt_lists.json").read_text())
    lm = pd.read_csv(x / "libmax.csv").set_index("molecule_id").library_max.to_dict()
    te = pd.concat([pd.read_parquet(p, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs"]) for p in TEST[which] if p.exists()])
    te = te[te.molecule_id.isin(fin)]
    g = te.groupby("molecule_id")
    sp = pd.DataFrame({"n_spec": g.size(), "has_neg": g.adduct.apply(lambda a: float(any(str(v).endswith("-") for v in a))),
                       "pmz": g.precursor_mz.max(), "npk": g.ms2_mzs.apply(lambda a: float(np.median([len(v) for v in a])))})
    rows = []
    for m, F in fin.items():
        if len(F) < 2:
            continue
        c1, c2 = F[0], F[1]
        r = {"molecule_id": m, "set": which, "base": base}
        rk = {c: [] for c in (c1, c2)}
        for s in snaps:
            Ls = L[s].get(m, [])
            for c in (c1, c2):
                rk[c].append(Ls.index(c) + 1 if c in Ls[:25] else 26)
        for c, tag in ((c1, "c1"), (c2, "c2")):
            a = np.array(rk[c])
            r[f"{tag}_lead"] = float((a == 1).mean())
            r[f"{tag}_top2"] = float((a <= 2).mean())
            r[f"{tag}_mrank"] = float(np.log(a).mean())
            r[f"{tag}_absent"] = float((a == 26).mean())
            for s in KEYSNAP:
                if s in L:
                    Ls = L[s].get(m, [])
                    r[f"{tag}@{s.split('/')[-1].replace('submission_', '')}"] = Ls.index(c) + 1 if c in Ls[:25] else 26
            v = vt.get(m) or {}
            vk = v.get("keys") or []
            r[f"{tag}_tier"] = float(c in vk)
            fz = None
            if c in vk and v.get("fz"):
                fz = v["fz"][vk.index(c)]
            elif c in (v.get("tower_keys") or []):
                fz = v["tower_fz"][v["tower_keys"].index(c)]
            sd = v.get("fz_sd") or np.nan
            r[f"{tag}_fzz"] = (fz - v.get("fz_mean", np.nan)) / sd if fz is not None else np.nan
        r["d_lead"] = r["c2_lead"] - r["c1_lead"]
        r["d_mrank"] = r["c2_mrank"] - r["c1_mrank"]
        r["d_fzz"] = r["c2_fzz"] - r["c1_fzz"]
        r["libmax"] = lm.get(m, np.nan)
        r["n_window"] = (vt.get(m) or {}).get("n_window", np.nan)
        r["n_lead_distinct"] = len({L[s][m][0] for s in snaps if L[s].get(m)})
        for k in sp.columns:
            r[k] = float(sp[k].get(m, np.nan))
        a = ans.get(m)
        r["y"] = 1 if a == c2 else (0 if a == c1 else -1)
        r["ans_rank"] = F[:25].index(a) + 1 if a in F[:25] else 0
        rows.append(r)
    d = pd.DataFrame(rows)
    out = G / f"swap12_{which}_{base}.parquet"
    d.to_parquet(out)
    print(f"{which}/{base}: молекул {len(d)}, ответ 1-й {int((d.y == 0).sum())}, 2-й {int((d.y == 1).sum())}, прочие {int((d.y == -1).sum())} → {out}")
    return d


FEATS_SMALL = ["d_lead", "d_mrank", "d_fzz", "c1_lead", "c2_lead", "c1_tier", "c2_tier", "libmax", "has_neg", "n_lead_distinct"]


def model(kind):
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=8, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=4, random_state=0)


def cols(d, which):
    if which == "small":
        return [c for c in FEATS_SMALL if c in d]
    return [c for c in d.columns if c not in ("molecule_id", "set", "base", "y", "ans_rank")]


def gain(d, p, t):
    sw = p > t
    g = np.where(d.y.values == 1, 0.5, np.where(d.y.values == 0, -0.5, 0.0))
    return float(g[sw].sum()), int((sw & (d.y.values == 1)).sum()), int((sw & (d.y.values == 0)).sum()), int(sw.sum())


def fit_predict(tr, te, fs, kind):
    t = tr[tr.y >= 0]
    m = model(kind)
    m.fit(t[fs].astype(float).values, t.y.values)
    return m.predict_proba(te[fs].astype(float).values)[:, 1], m.predict_proba(tr[fs].astype(float).values)[:, 1]


def pick_t(tr, ptr):
    best = (0.0, 1.01)
    for t in np.arange(0.5, 0.96, 0.05):
        g = gain(tr, ptr, t)[0]
        if g > best[0]:
            best = (g, t)
    return best[1]


def cv(which, base, reps=20):
    d = pd.read_parquet(G / f"swap12_{which}_{base}.parquet")
    rng = np.random.default_rng(0)
    for kind in ("lr", "gbm"):
        for fset in ("small", "all"):
            fs = cols(d, fset)
            res = []
            for _ in range(reps):
                fold = rng.integers(0, 5, len(d))
                tot = np.zeros(4)
                for f in range(5):
                    tr, te = d[fold != f], d[fold == f]
                    pte, ptr = fit_predict(tr, te, fs, kind)
                    t = pick_t(tr, ptr)
                    tot += gain(te, pte, t)
                res.append(tot)
            r = np.array(res)
            print(f"  cv {which}/{base} {kind:3s} {fset:5s}: ΔRR {r[:, 0].mean():+.2f} (повторы от {r[:, 0].min():+.2f} до {r[:, 0].max():+.2f}), "
                  f"замен {r[:, 3].mean():.1f}, верных / ошибочных {r[:, 1].mean():.1f} / {r[:, 2].mean():.1f}")


def cross(a, b, base):
    da = pd.read_parquet(G / f"swap12_{a}_{base}.parquet")
    db = pd.read_parquet(G / f"swap12_{b}_{base}.parquet")
    for kind in ("lr", "gbm"):
        for fset in ("small", "all"):
            fs = [c for c in cols(da, fset) if c in db]
            pte, ptr = fit_predict(da, db, fs, kind)
            t = pick_t(da, ptr)
            g = gain(db, pte, t)
            print(f"  {a} → {b} ({base}) {kind:3s} {fset:5s}: порог {t:.2f}, ΔRR {g[0]:+.2f}, замен {g[3]}, верных / ошибочных {g[1]} / {g[2]}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "feats":
        feats(sys.argv[2], sys.argv[3])
    elif cmd == "cv":
        cv(sys.argv[2], sys.argv[3])
    elif cmd == "cross":
        cross(sys.argv[2], sys.argv[3], sys.argv[4])
