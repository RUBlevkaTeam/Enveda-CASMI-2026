"""Правило «поменять 1-е и 2-е место» по нейро-скореру форка и его сидам — замер на R1h (EXPERIMENTS §138).

  OMP_NUM_THREADS=4 .venv/bin/python <dir>/seeds_scores.py <kit> <kit>/final_model.pt,<seed finals...> <evidence из submission.csv R1h> \
      artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet <out.parquet> cpu
  .venv/bin/python scripts/swap12_seeds.py <out.parquet>

R1h — 333 молекулы, структуры вне train соревнования: для моделей кита замер чистый. Берутся списки базы, где ответ стоит на 1-м
или на 2-м месте. Сигнал — отрыв 2-го места от 1-го в z-скорах по списку (среднее по моделям). На LB таких списков 58 и 9 (§129),
поэтому рядом с числами R1h печатается ожидание для публичной части: 0.5 × (9 × доля найденных − 58 × доля потерянных лидеров).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402

LB_L, LB_T = 58, 9


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main(path):
    run, answers = U.SETS["R1h"]
    L, ans, lib = U.load(run, answers)
    ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "ice", "gl"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
    c = pd.read_parquet(path)
    k = sum(col.startswith("score_") for col in c.columns)
    cols = [f"score_{i}" for i in range(k)]
    rows = []
    for m, g in c.groupby("molecule_id", sort=False):
        if m not in ans or not bool(g.seeds_ok.all()) or len(g) < 3:
            continue
        sm = [x for x in sub.loc[sub.molecule_id == m, "smiles"].iloc[0].split(";") if x]
        k1 = kc.get(sm[0])
        j = next((i for i in range(1, len(sm)) if kc.get(sm[i]) and kc.get(sm[i]) != k1), None)
        if k1 is None or j is None:
            continue
        cls = "L" if ans[m] == k1 else "T2" if ans[m] == kc[sm[j]] else "-"
        z = g.set_index("smiles")[cols]
        z = (z - z.mean()) / z.std(ddof=0).clip(lower=1e-6)
        d = (z.loc[sm[j]] - z.loc[sm[0]]).to_numpy(dtype=float)
        rows.append(dict(m=m, cls=cls, lib=lib.get(m, 0.0), pub=d[0], one=d[1], ens=d[1:].mean(), base=0.5 * d[0] + 0.5 * d[1], eq=d.mean(),
                         **{f"s{i}": d[i] for i in range(1, k)}))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "artifacts/pseudo_h/swap12_seeds.csv", index=False)
    nl, nt = int((t.cls == "L").sum()), int((t.cls == "T2").sum())
    print(f"R1h: списков {len(t)}, лидер верен {nl}, ответ на 2-м месте {nt}, прочих {len(t) - nl - nt}")
    for name, sel in (("все списки", t.lib >= -1), ("без библиотечных (lib < 0.9)", t.lib < 0.9)):
        u = t[sel]
        a, b = u[u.cls == "T2"], u[u.cls == "L"]
        print(f"== {name}: лидер верен {len(b)}, ответ на 2-м {len(a)}")
        for sig in ("pub", "one", "base", "ens", "eq"):
            line = f"  {sig:5s} AUC {auc(a[sig], b[sig]):.3f} |"
            for thr in (0.0, 0.5, 1.0, 1.5, 2.0):
                ok, bad = int((a[sig] > thr).sum()), int((b[sig] > thr).sum())
                exp = 0.5 * (LB_T * ok / max(len(a), 1) - LB_L * bad / max(len(b), 1))
                line += f" >{thr:.1f}: {ok}/{bad} (R1h {0.5 * (ok - bad):+.1f}, LB {exp:+.2f}) |"
            print(line)
        single = [auc(a[f"s{i}"], b[f"s{i}"]) for i in range(1, k)]
        print(f"  одиночные сиды AUC: {np.round(single, 3).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1])
