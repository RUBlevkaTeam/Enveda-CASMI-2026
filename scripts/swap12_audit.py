"""Траектория 3 (EXPERIMENTS §177): какие сигналы базы отличают «ответ на 2-м месте» от «верный лидер».

  .venv/bin/python scripts/swap12_audit.py

Списки — стадия `pre_apex_extlib` прогонов базы на R1h, R1t / R1l / R1n и R1k. Берутся молекулы, где ответ стоит на 1-м или 2-м
месте; для пары (кандидат № 1, кандидат № 2) считаются разности свидетельств конвейера (frozen_candidate_evidence /
neural_candidate_features: ICEBERG, GLACIER, места каналов, нейро-скор) и принадлежность базам (природные, train). Метка —
«ответ на 2-м месте». Для каждого признака: AUC (2-й лучше 1-го ⇒ менять) и «безопасные замены» — сколько ответов со 2-го места
поднимает правило «признак ≥ порога», если порог поставить так, чтобы не снять ни одного верного лидера, и при одном снятом.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan, 0
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()), int(ok.sum())


def main():
    nat = set(pd.read_csv("/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv", usecols=["standard_inchi_key"]).standard_inchi_key.dropna().str[:14])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "scorer_key", "n_references"])
    nat |= set(n.ik14.dropna()) | set(n.scorer_key.dropna())
    refs = n.dropna(subset=["scorer_key"]).drop_duplicates("scorer_key").set_index("scorer_key").n_references.fillna(0).astype(float).to_dict()
    import pyarrow.parquet as pq
    tr = set(pq.read_table(P.ROOT / "data/train.parquet", columns=["inchikey14"]).to_pandas().inchikey14.dropna().unique())
    rows = []
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = P.ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        f = run / "neural_candidate_features.parquet"
        ev = pd.read_parquet(f if f.exists() else run / "frozen_candidate_evidence.parquet")
        ev = ev.drop_duplicates(["molecule_id", "metric_key"]).set_index([ev.drop_duplicates(["molecule_id", "metric_key"]).molecule_id.astype(str), "metric_key"])
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            c = [x for x in v.split(";") if x]
            ks = []
            for x in c:
                k = kc.get(x)
                if k and k not in ks:
                    ks.append(k)
            if len(ks) < 2 or ans[m] not in ks[:2]:
                continue
            name = {"h": "R1h " + ("NP" if grp.get(m) == "да" else "вне NP"), "k": "R1k " + ("MULTIPLEX" if grp.get(m) == "MULTIPLEX" else "вне MULTIPLEX"),
                    "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]
            rec = dict(set=name, m=m, y=ans[m] == ks[1])
            e = [ev.loc[(m, k)] if (m, k) in ev.index else None for k in ks[:2]]
            for col in ("ice", "gl", "neural_score", "neural_cos", "neural_fp"):
                a, b = (float(x[col]) if x is not None and col in x.index and pd.notna(x[col]) else np.nan for x in e)
                rec["Δ" + col] = b - a
            for col in ("main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank"):
                a, b = (float(x[col]) if x is not None and col in x.index and x[col] > 0 else 99.0 for x in e)
                rec["Δ1/" + col] = 1 / b - 1 / a
            rec["лидер вне баз, 2-й в базах"] = float((ks[0] not in nat) and (ks[1] in nat))
            rec["лидер из train, 2-й нет"] = float((ks[0] in tr) and (ks[1] not in tr))
            rec["2-й из train, лидер нет"] = float((ks[1] in tr) and (ks[0] not in tr))
            rec["Δ ссылок (log)"] = np.log1p(refs.get(ks[1], 0.0)) - np.log1p(refs.get(ks[0], 0.0))
            rec["lib_max"] = float(e[0]["library_max"]) if e[0] is not None else np.nan
            rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv("/mnt/raid/ashot/gen/swap12_audit.csv", index=False)
    feats = [c for c in d.columns if c not in ("set", "m", "y", "lib_max")]
    print("молекул с ответом на 1–2-м месте по наборам (всего / ответ на 2-м):")
    print(d.groupby("set").y.agg(["size", "sum"]).T.to_string())
    for title, x in (("все наборы", d), ("наборы природных: R1h, R1n, R1k вне MULTIPLEX", d[d.set.isin(["R1h NP", "R1h вне NP", "R1n", "R1k вне MULTIPLEX"])]),
                     ("R1t (timsTOF, синтетика)", d[d.set == "R1t"])):
        print(f"\n== {title}: пар {len(x)}, ответ на 2-м месте у {int(x.y.sum())}")
        out = []
        for f in feats:
            a, nn = auc(x.y, x[f])
            s = x[f].to_numpy(float)
            ok = np.isfinite(s)
            y = x.y.to_numpy(bool)
            neg = np.sort(s[ok & ~y])[::-1]
            thr0 = neg[0] if len(neg) else -np.inf
            thr1 = neg[1] if len(neg) > 1 else -np.inf
            out.append((f, a, nn, int((ok & y & (s > thr0)).sum()), int((ok & y & (s > thr1)).sum())))
        for f, a, nn, s0, s1 in sorted(out, key=lambda t: -(t[1] if np.isfinite(t[1]) else 0)):
            print(f"   {f:28s} AUC {a:.3f} (пар с признаком {nn:4d}) | верных замен без потерь {s0:2d}, при одном снятом лидере {s1:2d}")


if __name__ == "__main__":
    main()
