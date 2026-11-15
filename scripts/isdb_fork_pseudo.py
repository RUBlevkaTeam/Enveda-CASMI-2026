"""Слой ISDB на списках форка для псевдотестов (EXPERIMENTS §112): покрытие, вред, польза; сочетание с N-1c и таксономией.

  .venv/bin/python scripts/isdb_fork_pseudo.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import n1c_fork_pseudo as N  # noqa: E402
from casmi import isdb, taxo  # noqa: E402

RUN = N.RUN


def main():
    ans = {}
    for tag, d in N.ANS.items():
        t = pd.read_csv(ROOT / f"artifacts/{d}/answers.csv")
        ans.update({f"{tag}_{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
    sub = pd.read_csv(RUN / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    store = isdb.Store("/mnt/raid/ashot/gen/ext/isdb_lotus/isdb_store.npz")

    def rr(v, a):
        ks = []
        for s in v.split(";"):
            k = kc.get(s)
            if k and k not in ks:
                ks.append(k)
        return 1 / (ks.index(a) + 1) if a in ks[:25] else 0.0

    score = lambda s: pd.Series({m: rr(v, ans[m]) for m, v in zip(s.molecule_id, s.smiles) if m in ans})  # noqa: E731
    base = score(sub)

    def show(name, s, b=base):
        d = score(s) - b
        print(f"{name:44s} Δ {d.mean():+.4f} " + " ".join(f"{t} {d[d.index.str.startswith(t)].mean():+.4f}" for t in N.ANS) + f" лучше {int((d > 0).sum())} хуже {int((d < 0).sum())}")

    q = lambda *a, **k: None  # noqa: E731
    for lam in (0.25, 0.5, 1.0):
        for fr in (True, False):
            s, rep = isdb.apply_layer(sub, te, store, lib, lam=lam, freeze=fr, log=q)
            show(f"ISDB LAM {lam} {'лидер заморожен' if fr else 'лидер свободен'}", s)
    print("отчёт:", {k: v for k, v in rep.items()})
    n1, _ = N.n1c(sub, te, 0.35, 0.6)
    taxa = taxo.load_taxa("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", "/mnt/raid/ashot/gen/ext/npkt/lotus_structure_genus.parquet")
    tx, _ = taxo.apply_layer(n1, kc, taxa, lib, log=q)
    show("N-1c 0.35 → таксономия", tx)
    for lam in (0.25, 0.5):
        s, _ = isdb.apply_layer(tx, te, store, lib, lam=lam, log=q)
        show(f"N-1c → таксономия → ISDB {lam} (заморожен)", s)


if __name__ == "__main__":
    main()
