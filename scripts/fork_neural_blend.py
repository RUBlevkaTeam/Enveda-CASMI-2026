"""Our scorers as a third member of the fork's neural blend: offline check on the fork-pseudo run (EXPERIMENTS §107).

The fork (zz3t3rn41 v2) reorders its baseline lists by a consensus of baseline rank b and neural rank n (consensus.py of the fork,
re-implemented here from its source, not run): leader = argmax 1/(3+b) + 0.25/(3+n), places 2-25 by 1/(3+b) + 0.75/(3+n) (CUSTOM).
The neural score is 0.5 z(public scorer) + 0.5 z(bgunshui scorer). Here it becomes (1-w) z(fork neural) + w z(ours), ours =
z(FPNet f.z) + z(MSNet-DANN) [+ z(DreaMS-DANN)], and the consensus stage is rebuilt. Later layers of the fork (fragment check,
merge, mass rules, RR8, ExtLib) are not simulated; ExtLib leaks on R1l / R1n anyway (their spectra are in the external library).

  .venv/bin/python scripts/fork_neural_blend.py prep     # cands.json, test parquet, FPNet scores -> /mnt/raid/ashot/gen/msnet_check/fork_neural
  <gen venv> -m casmi.msnet_infer --models <dir> --test <D>/test.parquet --cands <D>/cands.json --out <D>/scores_<tag>.json
  .venv/bin/python scripts/fork_neural_blend.py eval
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN = ROOT / "artifacts/x1/fork_pseudo_v3_full"
D = Path("/mnt/raid/ashot/gen/msnet_check/fork_neural")
TEST = ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"


def prep():
    from casmi.e1.chem import raw_fingerprint
    D.mkdir(parents=True, exist_ok=True)
    nf = pd.read_parquet(RUN / "neural_candidate_features.parquet")
    cands = {str(m): list(dict.fromkeys(g.smiles.astype(str))) for m, g in nf.groupby("molecule_id", sort=False)}
    (D / "cands.json").write_text(json.dumps(cands))
    pd.read_parquet(TEST).to_parquet(D / "test.parquet", index=False)
    q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet")
    zf = np.load(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    zby = {n.replace(":", "_", 1): zmap[int(g)].astype(np.float32) for n, g in zip(q.name, q.gid)}
    bits = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    out, miss = {}, 0
    for m, sm in cands.items():
        z = zby.get(m)
        d = {}
        for s in sm:
            fp = raw_fingerprint(s) if z is not None else None
            if fp is None:
                miss += 1
                continue
            d[s] = round(float(np.asarray(fp)[bits].astype(np.float32) @ z), 5)
        out[m] = d
    (D / "scores_fpnet.json").write_text(json.dumps(out))
    print("molecules", len(cands), "candidates", sum(map(len, cands.values())), "fpnet missing", miss)


kc = {}


def k14(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
    return kc[s]


def zg(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    return np.where(ok, (v - v[ok].mean()) / max(v[ok].std(), 1e-6), -3.0)


def stable_rank(v):
    o = np.argsort(-np.asarray(v, float), kind="stable")
    r = np.empty(len(v), int)
    r[o] = np.arange(1, len(v) + 1)
    return r


def rrf(s, w, k=3.0):
    b = np.arange(1, len(s) + 1)
    return np.arange(len(s)) if w == 0 else np.argsort(-(1 / (k + b) + w / (k + stable_rank(s))), kind="stable")


def custom_order(s, w_top=0.25, w_mid=0.75):
    first = rrf(s, w_top)
    lead = int(first[0])
    return [lead] + [int(i) for i in rrf(s, w_mid) if int(i) != lead]


def answers():
    ans = {}
    for tag in ("r1t", "r1l", "r1n"):
        for f in sorted(Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}").glob("sets_*.json")):
            for name, out in json.loads(f.read_text()).items():
                a = [s for s, k, _, y in out if y == 1]
                if a:
                    ans[f"{tag}_{name.split(':', 1)[1]}"] = k14(a[0])
    return ans


def rr(lst, a):
    ks = []
    for x in lst:
        k = k14(x)
        if k and k not in ks:
            ks.append(k)
    ks = ks[:25]
    return 1 / (ks.index(a) + 1) if a in ks else 0.0


def evaluate():
    nf = pd.read_parquet(RUN / "neural_candidate_features.parquet")
    base = pd.read_csv(RUN / "submission_baseline0465.csv", dtype=str, keep_default_na=False)
    ctrl = dict(pd.read_csv(RUN / "submission_control_V2.csv", dtype=str, keep_default_na=False).values)
    sc = {t: json.loads((D / f"scores_{t}.json").read_text()) for t in ("fpnet", "pcdann", "dreamsdann") if (D / f"scores_{t}.json").exists()}
    print("scores:", {t: len(v) for t, v in sc.items()})
    ans = answers()
    add = pd.read_parquet(TEST, columns=["molecule_id", "adduct"]).groupby("molecule_id").adduct.first()
    hh = {m for m, a in add.items() if a in ("[M+H]+", "[M-H]-")}
    groups = {str(m): g.sort_values("baseline_rank", kind="stable") for m, g in nf.groupby("molecule_id", sort=False)}
    combos = {"fork": [], "fp+m0": ["fpnet", "pcdann"], "fp+m0+m2": ["fpnet", "pcdann", "dreamsdann"], "m0": ["pcdann"]}
    combos = {c: t for c, t in combos.items() if all(x in sc for x in t)}
    variants = [("fork (repro)", "fork", 0.0)] + [(f"{c} w{w}", c, w) for c in combos if c != "fork" for w in (0.25, 0.4, 0.6, 1.0)]
    res, same, lead_moves = {}, 0, {}
    for label, c, w in variants:
        r, lm = {}, 0
        for mid, text in base.itertuples(index=False):
            g = groups[mid]
            sm = g.smiles.astype(str).tolist()
            assert sm == text.split(";"), mid
            active = bool(g.processed.iloc[0]) and bool(g.neural_ok.all())
            s = g.neural_score.astype(float).values
            if active and w > 0:
                own = sum(zg([np.nan if sc[t].get(mid, {}).get(x) is None else sc[t][mid][x] for x in sm]) for t in combos[c])
                s = (1 - w) * zg(s) + w * zg(own)
            new = [sm[i] for i in custom_order(s)] if active else sm
            if label == "fork (repro)":
                same += int(";".join(new) == ctrl[mid])
            lm += int(new[0] != sm[0])
            if mid in ans:
                r[mid] = rr(new, ans[mid])
        res[label], lead_moves[label] = r, lm
    print(f"reproduction of the fork's CUSTOM consensus: {same} / {len(base)} rows identical to submission_control_V2.csv")
    ref = res["fork (repro)"]
    print(f"{'variant':20s} {'lead≠base':>9s} {'all':>7s} {'HH':>7s} {'dHH':>7s} {'+/-':>7s}  r1t(HH)  r1l(HH)  r1n(HH)")
    for label, r in res.items():
        h = [m for m in r if m in hh]
        d = [r[m] - ref[m] for m in h]
        per = " ".join(f"{np.mean([r[m] - ref[m] for m in h if m.startswith(t)]):+.4f}" for t in ("r1t", "r1l", "r1n"))
        print(f"{label:20s} {lead_moves[label]:9d} {np.mean(list(r.values())):.4f} {np.mean([r[m] for m in h]):.4f} {np.mean(d):+.4f} "
              f"{sum(x > 0 for x in d):3d}/{sum(x < 0 for x in d):<3d} {per}")


if __name__ == "__main__":
    {"prep": prep, "eval": evaluate}[sys.argv[1]]()
