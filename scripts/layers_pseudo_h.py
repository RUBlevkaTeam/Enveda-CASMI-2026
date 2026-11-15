"""Все слои поверх списков форка на псевдотесте R1h (EXPERIMENTS §115): сеть N-1c, таксономия, ISDB и их сочетания.

  .venv/bin/python scripts/layers_pseudo_h.py [--run artifacts/pseudo_h/out] [--stage pre|final]

R1h: 300 структур casmi22 вне train (h_*, природные, 116 есть в таблице NP) и 33 якоря TIMS-Bench (a_*). Ответов в train нет,
поэтому это замер классов 2–3. Оверлей casmi22 на R1h не мерить (это те же молекулы).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import n1c_fork_pseudo as N  # noqa: E402
from casmi import isdb, taxo  # noqa: E402

KT = Path("/mnt/raid/ashot/gen/ext/npkt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "artifacts/pseudo_h/out"))
    ap.add_argument("--stage", default="pre")
    a = ap.parse_args()
    run = Path(a.run)
    t = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    ans = {str(m): k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14}
    grp = {str(m): ("якорь" if str(m).startswith("a_") else "h, есть в NP" if bool(n) else "h, нет в NP") for m, n in zip(t.molecule_id, t.in_np)}
    pre = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    fin = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    sub = pre if a.stage == "pre" else fin
    ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    strong = [] if a.stage == "pre" else [m for m, x, y in zip(fin.molecule_id, pre.smiles, fin.smiles) if x.split(";")[0] != y.split(";")[0]]
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    groups = sorted(set(grp.values()))

    def rr(v, k):
        ks = []
        for s in v.split(";"):
            x = kc.get(s)
            if x and x not in ks:
                ks.append(x)
        return 1 / (ks.index(k) + 1) if k in ks[:25] else 0.0

    score = lambda s: pd.Series({m: rr(v, ans[m]) for m, v in zip(s.molecule_id, s.smiles) if m in ans})  # noqa: E731
    base = score(sub)
    g = pd.Series({m: grp[m] for m in base.index})
    print(f"стадия {a.stage}: молекул {len(base)}, MRR {base.mean():.4f}, лидер верен {int((base == 1).sum())}, ответ в списке {int((base > 0).sum())}, "
          f"библиотечных (lib_max ≥ 0.9) {sum(lib.get(m, 0) >= 0.9 for m in base.index)}")
    for x in groups:
        b = base[g == x]
        print(f"  {x:14s} n {len(b):3d} MRR {b.mean():.4f} лидер {int((b == 1).sum())} в списке {int((b > 0).sum())}")
    if a.stage == "final":
        p = score(pre)
        print(f"  ExtLib: {p.mean():.4f} → {base.mean():.4f}; лидер сменён у {len(strong)}")

    def show(name, s, b=base):
        d = score(s) - b
        print(f"{name:46s} Δ {d.mean():+.4f} " + " ".join(f"[{x} {d[g == x].mean():+.4f}]" for x in groups) + f" лучше {int((d > 0).sum())} хуже {int((d < 0).sum())}")

    q = lambda *a_, **k: None  # noqa: E731
    taxa = taxo.load_taxa(KT / "natural_products.parquet", KT / "lotus_structure_genus.parquet")
    store = isdb.Store("/mnt/raid/ashot/gen/ext/isdb_lotus/isdb_store.npz")
    nets = {}
    for lam in (0.25, 0.35, 0.5):
        nets[lam], rep = N.n1c(sub, te, lam, 0.6)
        show(f"сеть N-1c LAM {lam}", nets[lam])
    print("  сеть:", rep)
    s, _ = N.n1c(sub, te, 0.35, 0.6, freeze=True)
    show("сеть N-1c 0.35, лидер заморожен", s)
    for w in (0.06, 0.12, 0.24):
        s, rep = taxo.apply_layer(sub, kc, taxa, lib, strong, tax_w=w, log=q)
        show(f"таксономия вес {w}", s)
    print("  таксономия:", {k: v for k, v in rep.items() if k != "top_genera"}, rep["top_genera"][:5])
    for lam in (0.25, 0.5, 1.0):
        for fr in (True, False):
            s, rep = isdb.apply_layer(sub, te, store, lib, lam=lam, freeze=fr, log=q)
            show(f"ISDB LAM {lam} {'лидер заморожен' if fr else 'лидер свободен'}", s)
    print("  ISDB:", rep)
    tx, _ = taxo.apply_layer(nets[0.35], kc, taxa, lib, strong, log=q)
    show("сеть 0.35 → таксономия", tx)
    for lam in (0.25, 0.5):
        for fr in (True, False):
            s, _ = isdb.apply_layer(tx, te, store, lib, lam=lam, freeze=fr, log=q)
            show(f"сеть → таксономия → ISDB {lam} {'(заморожен)' if fr else '(свободен)'}", s)


if __name__ == "__main__":
    main()
