"""Learned fusion on the labelled dumps (EXPERIMENTS §76): LambdaRank over channel ranks and scores, leave one set out.

R1n, R1l and R1t are very different populations, so a gain on each held-out set is a stronger test than any of them alone. The final
list is the base; its order is a feature, so the ranker can only add to it. Aggregates only, no ids or SMILES in the output.

  python scripts/stack_lab.py --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from stack_core import FEATS, LISTS, stack_rows

ROOT = Path(__file__).resolve().parents[1]
SETS = {"r1n": ("artifacts/x1/r1n_v1", "artifacts/pseudo/answers.csv"), "r1l": ("artifacts/x1/r1l_v1", "artifacts/pseudo_light/answers.csv"),
        "r1t": ("artifacts/x1/r1t_v1", "artifacts/pseudo_e180/answers.csv")}


def frame(tag: str, d: str, ans: str) -> pd.DataFrame:
    dump = json.loads((ROOT / d / "pseudo_dump.json").read_text())
    fin = json.loads((ROOT / d / "pseudo_dump_final.json").read_text())["lists"]["final"]
    a = pd.read_csv(ROOT / ans).drop_duplicates("molecule_id").set_index("molecule_id")
    S = dump["smiles"]
    key = lambda s: (S.get(s) or {}).get("key")  # noqa: E731
    form = lambda s: (S.get(s) or {}).get("formula")  # noqa: E731
    rows = []
    for m in fin:
        if m not in a.index:
            continue
        L = {"final": fin[m], **{c: dump["lists"][c].get(m) or [] for c in LISTS[1:]}}
        for r in stack_rows(L, key, form, dump["ice"].get(m) or {}, dump["gl"].get(m) or {}, dump["lib_max"].get(m), dump["ours_conf"].get(m), dump["pc_meta"].get(m)):
            r.update(set=tag, mol=m, y=int(r["key"] == a.metric_key[m]))
            rows.append(r)
    return pd.DataFrame(rows)


def mrr(f: pd.DataFrame, score: np.ndarray) -> tuple[float, int]:
    g = f.assign(_s=score).sort_values(["mol", "_s", "final_rank"], ascending=[True, False, True])
    g["_r"] = g.groupby("mol").cumcount() + 1
    h = g[(g.y == 1) & (g._r <= 25)].groupby("mol")._r.min()
    n = f.mol.nunique()
    return float((1.0 / h).sum() / n), int((h == 1).sum())


def fit(tr: pd.DataFrame, seed: int) -> lgb.Booster:
    t = tr.sort_values("mol", kind="stable")
    ds = lgb.Dataset(t[FEATS], t.y, group=t.groupby("mol", sort=False).size().to_numpy())
    p = dict(objective="lambdarank", metric="None", learning_rate=0.05, num_leaves=7, min_data_in_leaf=50, lambda_l2=10.0, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
             seed=seed, verbosity=-1, num_threads=8, lambdarank_truncation_level=10)
    return lgb.train(p, ds, num_boost_round=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="write the models trained on all sets, for the last cell of a submission")
    a = ap.parse_args()
    F = pd.concat([frame(t, *v) for t, v in SETS.items()], ignore_index=True)
    if a.models:
        F["mol"] = F.set + ":" + F.mol
        tr = F[F.groupby("mol").y.transform("max") == 1]
        a.models.mkdir(parents=True, exist_ok=True)
        (a.models / "stack_models.json").write_text(json.dumps([fit(tr, s).model_to_string() for s in range(5)]))
        print("models", len(tr), tr.mol.nunique())
        return
    print(F.groupby("set").agg(mols=("mol", "nunique"), rows=("y", "size"), pos=("y", "sum")).to_string(), flush=True)
    res = {}
    for hold in SETS:
        tr, te = F[(F.set != hold) & (F.groupby("mol").y.transform("max") == 1)], F[F.set == hold]
        base = -te.final_rank.to_numpy(float)
        b_mrr, b_top = mrr(te, base)
        sc = np.mean([fit(tr, s).predict(te[FEATS]) for s in range(5)], axis=0)
        s_mrr, s_top = mrr(te, sc)
        lead = sc.copy()
        lead[te.final_rank.to_numpy() == 1] = sc.max() + 1          # leader frozen: only places 2-25 move
        l_mrr, l_top = mrr(te, lead)
        res[hold] = dict(n=int(te.mol.nunique()), base=round(b_mrr, 4), base_top1=b_top, stack=round(s_mrr, 4), stack_top1=s_top, frozen=round(l_mrr, 4), frozen_top1=l_top)
        print(hold, res[hold], flush=True)
    res["pass_all"] = all(res[h]["stack"] > res[h]["base"] for h in SETS)
    res["pass_frozen"] = all(res[h]["frozen"] > res[h]["base"] for h in SETS)
    a.out.write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ("pass_all", "pass_frozen")})


if __name__ == "__main__":
    main()
