"""Осуществимость своего ранжировщика, меняющего лидера (EXPERIMENTS §117): ворота «лидер неверен» и претендент на 1-е место.

  .venv/bin/python scripts/leader_gate_check.py

Данные: списки форка на псевдотестах (R1h, R1t/l/n), свидетельства форка (library_max, ice, gl, места каналов) и место структур по
нашему FPNet H среди всех изомеров PubChem (scripts/isomer_top_local.py). Претендент — первый по FPNet среди всех изомеров.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402

PC = Path("/mnt/raid/ashot/gen/pcrank_check")
TOPS = {"R1h": (PC / "isomer_top300_r1h_true.json", lambda n: n.split(":", 1)[1]), "R1t/l/n": (PC / "isomer_top100_all_true.json", lambda n: n.replace(":", "_", 1))}


def rk(s, cache={}):
    if s not in cache:
        m = Chem.MolFromSmiles(s)
        cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
    return cache[s]


def table():
    rows = []
    for name, (run, answers) in U.SETS.items():
        L, ans, lib = U.load(run, answers)
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet")
        ev["molecule_id"] = ev.molecule_id.astype(str)
        g = {m: d.drop_duplicates("metric_key").set_index("metric_key") for m, d in ev.groupby("molecule_id")}
        path, fix = TOPS[name]
        tops = {fix(k): v for k, v in json.loads(path.read_text()).items()}
        for m in L:
            if m not in ans or not L[m]:
                continue
            lst, a = L[m], ans[m]
            e = g.get(m)
            t = tops.get(m, [])
            tk = [rk(s) for s, _ in t[:5]]
            sc = [x for _, x in t[:5]]
            lead = lst[0]

            def z(col, k):
                if e is None or col not in e or k not in e.index:
                    return np.nan
                v = e[col].astype(float)
                return float((v[k] - v.mean()) / (v.std() + 1e-9)) if np.isfinite(v[k]) else np.nan
            fp_rank_lead = next((i + 1 for i, (s, _) in enumerate(t) if rk(s) == lead), 999) if t else np.nan
            rows.append(dict(set=name, m=m, right=lead == a, in_list=a in lst, ans_rank=lst.index(a) + 1 if a in lst else 0, lib=lib.get(m, 0.0),
                             ice_z=z("ice", lead), gl_z=z("gl", lead), fp_has=bool(t), fp_top_is_lead=bool(tk and tk[0] == lead), fp_top_right=bool(tk and tk[0] == a),
                             fp_top_in_list=bool(tk and tk[0] in lst), fp_margin=(sc[0] - sc[1]) if len(sc) > 1 else np.nan, fp_rank_lead=fp_rank_lead,
                             fp_rank_lead_log=np.log(min(fp_rank_lead, 999)) if t else np.nan, n_list=len(lst),
                             pc_rank=float(e.loc[lead, "pubchem_rank"]) if e is not None and lead in e.index else np.nan,
                             e2_rank=float(e.loc[lead, "engine2_rank"]) if e is not None and lead in e.index else np.nan))
    return pd.DataFrame(rows)


def main():
    r = table()
    r.to_csv(ROOT / "artifacts/pseudo_h/leader_gate_table.csv", index=False)
    for name, q in list(r.groupby("set")) + [("все", r)]:
        f = q[q.fp_has & (q.lib < 0.9)]
        ag, dis = f[f.fp_top_is_lead], f[~f.fp_top_is_lead]
        print(f"== {name}: молекул {len(q)}, лидер верен {q.right.mean():.3f}; без библиотечных (lib < 0.9) и с изомерами FPNet: {len(f)}")
        print(f"   FPNet-1 = лидер: {len(ag)} молекул, лидер верен {ag.right.mean():.3f}")
        print(f"   FPNet-1 ≠ лидер: {len(dis)} молекул, лидер верен {dis.right.mean():.3f}, FPNet-1 верен {dis.fp_top_right.mean():.3f}, оба неверны {(~dis.right & ~dis.fp_top_right).mean():.3f}")
        for t in (0, 20, 40, 60, 80, 120):
            d = dis[dis.fp_margin >= t]
            if len(d) >= 5:
                net = d.fp_top_right.sum() - 0.5 * d.right.sum()
                print(f"     отрыв FPNet ≥ {t:3d}: {len(d):3d} молекул, FPNet-1 верен {int(d.fp_top_right.sum())}, лидер верен {int(d.right.sum())} → замена лидера: {net:+.1f} RR ({net / len(q):+.4f} MRR)")
    # ворота «лидер верен»: логистическая регрессия, CV по молекулам, обучение на одном наборе — проверка на другом
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    feats = ["lib", "ice_z", "gl_z", "fp_top_is_lead", "fp_rank_lead_log", "fp_margin", "n_list", "pc_rank", "e2_rank"]
    X = r[feats].astype(float).fillna(-1).to_numpy()
    y = r.right.to_numpy().astype(int)
    for tr, te in (("R1h", "R1t/l/n"), ("R1t/l/n", "R1h")):
        a, b = (r.set == tr).to_numpy(), (r.set == te).to_numpy()
        clf = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(X[a], y[a])
        p = clf.predict_proba(X[b])[:, 1]
        lo = p <= np.quantile(p, 0.3)
        print(f"ворота, обучение {tr} → проверка {te}: AUC {roc_auc_score(y[b], p):.3f}; нижние 30% по p: лидер верен {y[b][lo].mean():.3f} (n {int(lo.sum())}), остальные {y[b][~lo].mean():.3f}")
        nolib = b & (r.lib < 0.9).to_numpy()
        p2 = clf.predict_proba(X[nolib])[:, 1]
        print(f"   то же без библиотечных: AUC {roc_auc_score(y[nolib], p2):.3f}")
    print("важности:", dict(zip(feats, np.round(clf.feature_importances_, 3))))


if __name__ == "__main__":
    main()
