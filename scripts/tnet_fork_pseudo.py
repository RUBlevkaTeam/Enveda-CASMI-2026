"""Слой «сеть внутри теста» на списках форка zz3t3rn41 v2 для псевдотестов (EXPERIMENTS §108): замер вреда и срабатываний.

  .venv/bin/python scripts/tnet_fork_pseudo.py [--stage pre|final] [--tau 0.7] [--steps 1]

Списки — artifacts/x1/fork_pseudo_v3_full (354 молекулы R1t / R1l / R1n), спектры — fpz_test.parquet, ответы — answers.csv.
Псевдотесты собраны из случайных библиотечных соединений, семейств в них почти нет: ждём мало срабатываний и ΔMRR ≈ 0.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import tnet  # noqa: E402
from casmi.e1 import chem  # noqa: E402

RUN = ROOT / "artifacts/x1/fork_pseudo_v3_full"
ANS = {"r1t": "pseudo_e180", "r1l": "pseudo_light", "r1n": "pseudo"}


def rr(lst, a, kc):
    ks = []
    for s in lst:
        if s not in kc:
            kc[s] = chem.score_key(s)
        k = kc[s]
        if k and k not in ks:
            ks.append(k)
    return 1 / (ks.index(a) + 1) if a in ks[:25] else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pre")
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--c-weak", type=float, default=0.4)
    a = ap.parse_args()
    ans = {}
    for tag, d in ANS.items():
        t = pd.read_csv(ROOT / f"artifacts/{d}/answers.csv")
        ans.update({f"{tag}_{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
    pre = pd.read_csv(RUN / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    fin = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    sub = pre if a.stage == "pre" else fin
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib_max = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    strong = [] if a.stage == "pre" else [m for m, x, y in zip(fin.molecule_id, pre.smiles, fin.smiles) if x.split(";")[0] != y.split(";")[0]]
    test = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    res, rep = tnet.apply_layer(sub, test, lib_max, strong, tau=a.tau, max_steps=a.steps, c_weak=a.c_weak, keys=kc)
    rows = []
    for m, x, y in zip(sub.molecule_id, sub.smiles, res.smiles):
        if m in ans:
            rows.append(dict(mid=m, set=m[:3], b=rr(x.split(";"), ans[m], kc), n=rr(y.split(";"), ans[m], kc), ch=x != y))
    r = pd.DataFrame(rows)
    print(f"стадия {a.stage}: MRR {r.b.mean():.4f} → {r.n.mean():.4f} (Δ {r.n.mean() - r.b.mean():+.4f}); изменено списков {int(r.ch.sum())}")
    print(r.groupby("set").agg(n=("b", "size"), base=("b", "mean"), new=("n", "mean"), changed=("ch", "sum")).round(4).to_string())
    d = r[r.b != r.n]
    print("молекулы с изменением RR:", [(x.mid, round(x.b, 3), round(x.n, 3)) for x in d.itertuples()])
    print("правки:", rep["rows"][:12])


if __name__ == "__main__":
    main()
