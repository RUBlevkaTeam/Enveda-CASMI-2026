"""Обучаемые ворота для вставки на 2-е место: «ответ стоит под лидером» против «ответа в списке нет» (EXPERIMENTS §130).

  .venv/bin/python scripts/noans_gate.py table   # признаки списков псевдотестов → artifacts/pseudo_h/noans_gate_table.csv (≈ 2 мин)
  .venv/bin/python scripts/noans_gate.py eval    # обучение набор → набор и по фолдам, кривая «доля N прошла / доля потерь T прошла»

Классы списка: L — лидер верен (вставка на 2-е место бесплатна), T — ответ на местах 2–25 (вставка сдвигает его: −(1/r − 1/(r+1))),
N — ответа нет (вставка может дать +0.5). Воротам нужно отличать T от N; L им безразличен.
Признаки — только то, что есть в кернеле в момент вставки: итоговый список, свидетельства форка (frozen_candidate_evidence.parquet),
логиты FPNet H по спектрам молекулы (те же, что у драйвера FRIGID) → скор f·z кандидатов списка.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "artifacts/pseudo_h/noans_gate_table.csv"
SETS = {"R1h": ("artifacts/pseudo_h/run", {"": "artifacts/pseudo_h/answers.csv"}, "artifacts/pseudo_h/fpz", lambda n: n.split(":", 1)[1]),
        "R1tln": ("artifacts/x1/fork_pseudo_v3_full", {"r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv",
                                                       "r1n_": "artifacts/pseudo/answers.csv"}, "artifacts/x1/pseudo_fpz_v1", lambda n: n.replace(":", "_", 1))}
EV = ["ice", "gl", "main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank", "baseline_rank"]


def stats(v, i=0):
    """Признаки положения кандидата i по столбцу скоров v (nan = скора нет): значение, z, место, отрыв первого от второго, доля со скором."""
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return dict(val=v[i] if ok[i] else np.nan, z=np.nan, rank=np.nan, margin=np.nan, cover=float(ok.mean()), top_is=np.nan, zmax=np.nan)
    c = v[ok]
    s = np.sort(c)[::-1]
    sd = c.std() + 1e-9
    return dict(val=v[i] if ok[i] else np.nan, z=(v[i] - c.mean()) / sd if ok[i] else np.nan, rank=float((c > v[i]).sum() + 1) if ok[i] else np.nan,
                margin=float(s[0] - s[1]), cover=float(ok.mean()), top_is=float(ok[i] and v[i] >= s[0]), zmax=float((s[0] - c.mean()) / sd))


def table():
    from casmi.e1.chem import raw_fingerprint
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    rows = []
    for name, (run, answers, fpz, fix) in SETS.items():
        ans = {}
        for pre, f in answers.items():
            t = pd.read_csv(ROOT / f)
            ans.update({f"{pre}{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet")
        ev["molecule_id"] = ev.molecule_id.astype(str)
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
        g = {m: d.drop_duplicates("smiles").set_index("smiles") for m, d in ev.groupby("molecule_id")}
        q = pd.read_parquet(ROOT / fpz / "fpz_queries.parquet")
        zf = np.load(ROOT / fpz / "fpz_all.npz", allow_pickle=False)
        zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
        zq = {fix(n): zmap[int(i)].astype(np.float32) for n, i in zip(q.name, q.gid)}
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            lst, ks = [], []
            for s in v.split(";"):      # список как его видит метрика: без повторов ключа
                k = kc.get(s)
                if s and k and k not in ks:
                    lst.append(s)
                    ks.append(k)
            if not lst:
                continue
            a = ans[m]
            r = ks.index(a) + 1 if a in ks else 0
            e = g.get(m)
            row = dict(set=name, sub=m[:3] if name != "R1h" else "r1h", m=m, cls="L" if r == 1 else "T" if r else "N", ans_rank=r, n_list=len(lst),
                       lib=float(e.library_max.iloc[0]) if e is not None else 0.0)
            mols = [Chem.MolFromSmiles(s) for s in lst]
            forms = [CalcMolFormula(x) if x is not None else "" for x in mols]
            row.update(mass=ExactMolWt(mols[0]) if mols[0] is not None else np.nan, n_form=len(set(forms)), lead_form_share=float(np.mean([f == forms[0] for f in forms])),
                       heavy=mols[0].GetNumHeavyAtoms() if mols[0] is not None else np.nan)
            for col in EV:
                x = np.array([float(e.loc[s, col]) if e is not None and s in e.index else np.nan for s in lst])
                if col.endswith("_rank"):       # 0 = канал кандидата не выдавал
                    row[f"{col}_lead"] = x[0] if np.isfinite(x[0]) and x[0] > 0 else 99.0
                    row[f"{col}_n"] = float(np.nansum(x > 0))
                    row[f"{col}_2"] = x[1] if len(x) > 1 and np.isfinite(x[1]) and x[1] > 0 else 99.0
                else:
                    row.update({f"{col}_{k}": val for k, val in stats(x).items()})
            z = zq.get(m)
            if z is not None:
                fz = np.array([np.nan if (fp := raw_fingerprint(s)) is None else float(fp[fpb].astype(np.float32) @ z) for s in lst])
                row.update({f"fz_{k}": val for k, val in stats(fz).items()})
                ok = np.isfinite(fz)
                row.update(fz_mean=float(fz[ok].mean()) if ok.any() else np.nan, fz_max=float(fz[ok].max()) if ok.any() else np.nan,
                           fz_2=float(fz[1]) if len(fz) > 1 and ok[1] else np.nan, fz_top3_minus_lead=float(np.sort(fz[ok])[::-1][:3].mean() - fz[0]) if ok[0] else np.nan)
            rows.append(row)
        print(name, "молекул", sum(r["set"] == name for r in rows), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    print(d.groupby(["sub", "cls"]).size().unstack(fill_value=0))


def curve(d, p, label):
    """p — оценка «ответ под лидером»; пропускаем списки с малым p. Доля N и доля потерь T среди прошедших — по порогам на долю N."""
    n, t = d.cls.to_numpy() == "N", d.cls.to_numpy() == "T"
    loss = np.where(t, 1 / np.maximum(d.ans_rank, 1) - 1 / (d.ans_rank + 1), 0.0)
    out = []
    for share in (0.9, 0.8, 0.7, 0.5, 0.3):
        thr = np.quantile(p[n], share)
        ok = p <= thr
        out.append(f"N {share:.0%}: потери T {loss[ok].sum() / loss.sum():.0%} (списков T {ok[t].mean():.0%})")
    from sklearn.metrics import roc_auc_score
    print(f"   {label}: N {int(n.sum())}, T {int(t.sum())}, AUC T против N {roc_auc_score(t[n | t], p[n | t]):.3f} | " + "; ".join(out))


def evaluate():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    d = pd.read_csv(OUT)
    d = d[d.lib < 0.9].reset_index(drop=True)      # библиотечные списки вставка не трогает
    base = [c for c in d.columns if c not in ("set", "sub", "m", "cls", "ans_rank")]
    groups = {"свидетельства": [c for c in base if not c.startswith("fz_")], "свидетельства + FPNet": base, "только FPNet": [c for c in base if c.startswith("fz_")] + ["n_list", "n_form"]}
    print("молекул без библиотечных:", len(d), d.groupby(["sub", "cls"]).size().unstack(fill_value=0).to_dict("index"))
    y = (d.cls == "T").to_numpy().astype(int)
    tn = (d.cls != "L").to_numpy()
    for gname, feats in groups.items():
        X = d[feats].astype(float).fillna(-1).to_numpy()
        print(f"== признаки: {gname} ({len(feats)})")

        def fit(mask):
            return GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(X[mask & tn], y[mask & tn])
        for tr, te in (("R1h", "R1tln"), ("R1tln", "R1h")):
            a, b = (d.set == tr).to_numpy(), (d.set == te).to_numpy()
            curve(d[b], fit(a).predict_proba(X[b])[:, 1], f"{tr} → {te}")
            if te == "R1tln":
                bt = b & (d["sub"] == "r1t").to_numpy()
                curve(d[bt], fit(a).predict_proba(X[bt])[:, 1], f"{tr} → только R1t")
        p = np.zeros(len(d))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, d.cls + d.set):
            ma = np.zeros(len(d), bool)
            ma[a] = True
            p[b] = fit(ma).predict_proba(X[b])[:, 1]
        curve(d, p, "5 фолдов, все")
        curve(d[d["sub"] == "r1t"], p[(d["sub"] == "r1t").to_numpy()], "5 фолдов, R1t")
        if gname == "свидетельства + FPNet":
            clf = fit(np.ones(len(d), bool))
            imp = sorted(zip(clf.feature_importances_, feats), reverse=True)[:12]
            print("   важности:", ", ".join(f"{f} {v:.2f}" for v, f in imp))
            Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
            pl = np.zeros(len(d))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, d.cls + d.set):
                ma = np.zeros(len(d), bool)
                ma[a] = True
                pl[b] = LogisticRegression(C=0.1, max_iter=2000).fit(Xs[ma & tn], y[ma & tn]).predict_proba(Xs[b])[:, 1]
            curve(d, pl, "логистическая, 5 фолдов")
    # простые правила для сравнения
    print("== одиночные признаки (чем больше — тем вероятнее T; знак подобран по AUC)")
    from sklearn.metrics import roc_auc_score
    res = []
    for c in base:
        v = d[c].astype(float)
        ok = (tn & v.notna()).to_numpy()
        if ok.sum() > 50 and v[ok].nunique() > 1:
            res.append((roc_auc_score(y[ok], v[ok]), c, int(ok.sum())))
    for auc, c, n in sorted(res, key=lambda x: -abs(x[0] - 0.5))[:12]:
        print(f"   {c:22s} AUC {auc:.3f} (n {n})")


if __name__ == "__main__":
    {"table": table, "eval": evaluate}[sys.argv[1]]()
