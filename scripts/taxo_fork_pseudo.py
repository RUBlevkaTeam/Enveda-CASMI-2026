"""Слой «таксономический приор по тесту» на списках форка для псевдотестов (EXPERIMENTS §109): замер вреда.

  .venv/bin/python scripts/taxo_fork_pseudo.py [--stage pre|final] [--tax-w 0.06]

Псевдотесты — случайные библиотечные соединения (синтетика, загрязнители), таксономии в них нет: ждём мало срабатываний, ΔMRR ≈ 0.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi import taxo  # noqa: E402

RUN = ROOT / "artifacts/x1/fork_pseudo_v3_full"
KT = Path("/mnt/raid/ashot/gen/ext/npkt")
ANS = {"r1t": "pseudo_e180", "r1l": "pseudo_light", "r1n": "pseudo"}


def rr(lst, a, kc):
    ks = []
    for s in lst:
        k = kc.get(s)
        if k and k not in ks:
            ks.append(k)
    return 1 / (ks.index(a) + 1) if a in ks[:25] else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="final")
    ap.add_argument("--tax-w", type=float, default=taxo.TAX_W)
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
    taxa = taxo.load_taxa(KT / "natural_products.parquet", KT / "lotus_structure_genus.parquet")
    res, rep = taxo.apply_layer(sub, kc, taxa, lib_max, strong, tax_w=a.tax_w)
    print("роды:", rep["top_genera"])
    rows = [dict(mid=m, set=m[:3], b=rr(x.split(";"), ans[m], kc), n=rr(y.split(";"), ans[m], kc), ch=x != y)
            for m, x, y in zip(sub.molecule_id, sub.smiles, res.smiles) if m in ans]
    r = pd.DataFrame(rows)
    print(f"стадия {a.stage}: MRR {r.b.mean():.4f} → {r.n.mean():.4f} (Δ {r.n.mean() - r.b.mean():+.4f}); изменено списков {int(r.ch.sum())}")
    print(r.groupby("set").agg(n=("b", "size"), base=("b", "mean"), new=("n", "mean"), changed=("ch", "sum")).round(4).to_string())
    d = r[r.b != r.n]
    print("молекулы с изменением RR:", [(x.mid, round(x.b, 3), round(x.n, 3)) for x in d.itertuples()])


if __name__ == "__main__":
    main()
