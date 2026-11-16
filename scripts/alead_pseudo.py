"""Слой замены лидера по атласу (casmi.alead) на списках форка для псевдотестов через хранилище (EXPERIMENTS §117).

  .venv/bin/python scripts/alead_pseudo.py [--store …/atlas_store_pseudo.npz]

R1h: спектры атласа скачаны только для молекул с ответом в списке (148) — у остальных замена невозможна (нет скоров), на их RR = 0 она
и не влияет. R1t — структуры Enveda-180 (61 молекула с ответом в списке и спектром [M+H]+ / [M-H]-).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402
from casmi import alead, isdb  # noqa: E402

TEST = {"R1h": ("artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", ""), "R1t/l/n": ("artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "r1t_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store_pseudo.npz")
    a = ap.parse_args()
    store = isdb.Store(a.store)
    gated = set()
    p = ROOT / "artifacts/pseudo_h/atlas_swap_r1h.csv"
    if p.exists():
        t = pd.read_csv(p)
        gated = set(t.m[t.ans_nist])
    for name, (run, answers) in U.SETS.items():
        tp, pre = TEST[name]
        L, ans, lib = U.load(run, answers)
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / tp)
        if pre:
            sub = sub[sub.molecule_id.str.startswith(pre)]
            te = te[te.molecule_id.astype(str).str.startswith(pre)]
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}

        def rr(v, k):
            ks = []
            for s in v.split(";"):
                x = kc.get(s)
                if x and x not in ks:
                    ks.append(x)
            return 1 / (ks.index(k) + 1) if k in ks[:25] else 0.0

        ids = [m for m in sub.molecule_id if m in ans]
        base = pd.Series({m: rr(v, ans[m]) for m, v in zip(sub.molecule_id, sub.smiles) if m in ans})
        print(f"== {name}{' (r1t)' if pre else ''}: молекул {len(ids)}, MRR {base.mean():.4f}, лидер верен {int((base == 1).sum())}")
        for gap in (0.25, 0.5, 0.75, 1.0):
            for req in (True, False):
                res, rep = alead.apply_layer(sub, te, store, lib, gap2=gap, require_lead=req, log=lambda *x: None)
                new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
                d = new - base
                sw = [r["molecule_id"] for r in rep["rows"] if r["swapped"]]
                good, bad = int((new[sw] == 1).sum()), int((base[sw] == 1).sum())
                line = f"   отрыв ≥ {gap:4.2f} {'лидер со скором' if req else 'любой лидер   '}: замен {len(sw):3d}, претендент верен {good:2d}, верный лидер потерян {bad:2d}, Δ {d.sum():+.2f} RR ({d.mean():+.4f})"
                if gated and name == "R1h":
                    ng = [m for m in d.index if m not in gated]
                    swn = [m for m in sw if m not in gated]
                    line += f" | без закрытых ответов: замен {len(swn)}, верен {int((new[swn] == 1).sum())}, потерян {int((base[swn] == 1).sum())}, Δ {d[ng].sum():+.2f} RR"
                print(line)


if __name__ == "__main__":
    main()
