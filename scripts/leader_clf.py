"""Leader right / wrong (plan 0.52, step 2; EXPERIMENTS §98): offline on the FORK's pseudotest lists (R1t / R1l / R1n, 354).

  .venv/bin/python scripts/leader_clf.py

Action considered: swap — the best PubChem isomer of the leader formula by z(FPNet f.z) + z(MSNet-DANN) becomes place 1, the fork's
leader place 2, the rest keeps its order. Gain of the swap per molecule = RR(new) - RR(old). Questions, from simple to complex:
 1) oracle: how much the swap gives if applied exactly where it helps (upper bound) and how often it helps / hurts;
 2) single features: does any confidence signal separate "swap helps" from "swap hurts";
 3) cross-validated classifier (logistic regression, 5-fold x 20 repeats, threshold chosen inside the training folds): ΔMRR per set.
Features: margin of the pool's best over the leader (combined z, FPNet z, MSNet z), the leader's rank in its pool, pool size, whether
the best isomer is already in the fork list and where, agreement of the fork leader with our A0 leader and with Engine 2's leader,
formula agreement of the fork's top 3, adduct / polarity.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
TF = Path("/mnt/raid/ashot/gen/msnet_check/two_formula")
EX = Path("/mnt/raid/ashot/gen/msnet_check/fork_sets")
kc = {}


def kf(s):
    if s not in kc:
        m = Chem.MolFromSmiles(s)
        kc[s] = (Chem.MolToInchiKey(m)[:14], CalcMolFormula(m)) if m else (None, None)
    return kc[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst else 0.0


def keys(smis):
    out = []
    for x in smis:
        k = kf(x)[0]
        if k and k not in out:
            out.append(k)
    return out


q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
wrong = json.loads((TF / "sets.json").read_text()) | json.loads((EX / "sets.json").read_text())
MS = os.environ.get("MS", "pcdann").split(",")   # MSNet score tags; several -> sum of their z-scores


def ms_load(d: Path, tag: str) -> dict:
    f = d / f"scores_{tag}.json"
    return json.loads(f.read_text()) if f.exists() else {}


wms = [ms_load(TF, t) | ms_load(EX, t) for t in MS]


def msv(dicts, key, s):
    return tuple((d.get(key) or {}).get(s) for d in dicts)
fork = pd.read_csv(ROOT / "artifacts/x1/fork_pseudo_v2/baseline_submission.csv")
fl = dict(zip(fork.molecule_id.astype(str), fork.smiles.astype(str)))
eng = json.loads(Path("/mnt/raid/ashot/gen/fork_pseudo_out/eng_lists.json").read_text())
te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
meta = te.groupby("molecule_id").agg(adduct=("adduct", "first"), pol=("ionization_mode", "first"), pmz=("precursor_mz", "first"),
                                     nspec=("spectrum_id", "count"))
rows = []
for tag in ("r1t", "r1l", "r1n"):
    F = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
    sets, sc = {}, [{} for _ in MS]
    for f in sorted(F.glob("sets_*.json")):
        sets.update(json.loads(f.read_text()))
        for j, t in enumerate(MS):
            g = f.with_name(f.name.replace("sets_", f"scores_{t}_"))
            if g.exists():
                sc[j].update(json.loads(g.read_text()))
    a0 = pd.read_csv(ROOT / f"artifacts/x1/{tag}_v1/submission.csv")
    a0l = dict(zip(a0.molecule_id.astype(str), a0.smiles.astype(str)))
    for name in sets:
        mid = name.split(":", 1)[1]
        fid = f"{tag}_{mid}"
        if fid not in fl:
            continue
        ans = [kk for _, kk, _, y in sets[name] if y == 1][0]
        toks = [x for x in fl[fid].split(";") if x and x != "CCO"][:25]
        lk = keys(toks)
        if not lk:
            continue
        forms = [kf(x)[1] for x in toks[:3]]
        f1 = forms[0]
        if f1 == q.formula[name]:
            pool = [(s, kk, fz, msv(sc, name, s)) for s, kk, fz, _ in sets[name]]
        else:
            pool = [(s, kk, fz, msv(wms, f"{name}|{f1}", s)) for s, kk, fz, _ in wrong.get(f"{name}|{f1}", [])]
        if len(pool) < 2:
            continue
        zf = z([p[2] for p in pool])
        zm = sum(z([np.nan if p[3][j] is None else p[3][j] for p in pool]) for j in range(len(MS)))
        comb = zf + zm
        order = np.argsort(-comb, kind="stable")
        best = pool[order[0]][1]
        li = [i for i, p in enumerate(pool) if p[1] == lk[0]]
        lead_comb = comb[li[0]] if li else np.nan
        new = lk if best == lk[0] else [best, lk[0]] + [x for x in lk[1:] if x != best]
        new = new[:25]
        a0k = keys([x for x in a0l.get(mid, "").split(";") if x and x != "CCO"][:3])
        ek = (eng.get(fid) or {}).get("keys") or []
        m = meta.loc[fid]
        rows.append(dict(
            set=tag, name=name, gain=rr(new, ans) - rr(lk, ans), lead_ok=lk[0] == ans, best_ok=best == ans, same=best == lk[0],
            margin=comb[order[0]] - (lead_comb if li else comb[order[min(len(order) - 1, 24)]]),
            margin_f=zf[order[0]] - (zf[li[0]] if li else 0.0), margin_m=zm[order[0]] - (zm[li[0]] if li else 0.0),
            lead_in_pool=bool(li), lead_rank=(int((comb > lead_comb).sum()) + 1) if li else len(pool),
            log_pool=np.log(len(pool)), best_in_list=best in lk, best_pos=(lk.index(best) + 1) if best in lk else 30,
            a0_agree=bool(a0k) and a0k[0] == lk[0], a0_best=bool(a0k) and a0k[0] == best,
            eng_agree=bool(ek) and ek[0] == lk[0], eng_best=bool(ek) and ek[0] == best,
            top3_same_formula=len(set(forms)) == 1, pos=m.pol.startswith("pos"), mh=m.adduct == "[M+H]+", pmz=m.pmz / 1000,
            nspec=m.nspec))
df = pd.DataFrame(rows)
df = df[~df.same].reset_index(drop=True) if False else df
print("molecules", len(df), "| best isomer == fork leader", int(df.same.sum()))
print("\n1) ORACLE (swap only where it helps) and blind swap:")
for g, s in [("all", df)] + list(df.groupby("set")):
    n = len(s)
    print(f"  {g:4s} n {n:3d} leader right {int(s.lead_ok.sum()):3d} | best isomer right {int(s.best_ok.sum()):3d} | "
          f"swap helps {int((s.gain > 0).sum()):3d} hurts {int((s.gain < 0).sum()):3d} | oracle ΔMRR {s.gain.clip(lower=0).sum() / n:+.4f} "
          f"| blind swap ΔMRR {s.gain.sum() / n:+.4f}")
feats = ["margin", "margin_f", "margin_m", "lead_in_pool", "lead_rank", "log_pool", "best_in_list", "best_pos", "a0_agree",
         "a0_best", "eng_agree", "eng_best", "top3_same_formula", "pos", "mh", "pmz", "nspec"]
act = df[~df.same]
print(f"\n2) SINGLE FEATURES on molecules where the swap changes something (n {len(act)}; helps {int((act.gain > 0).sum())}, "
      f"hurts {int((act.gain < 0).sum())}): mean when helps / hurts, AUC of 'helps' vs 'hurts'")
hh = act[act.gain != 0]
y = (hh.gain > 0).to_numpy()
for f in feats:
    v = hh[f].astype(float).to_numpy()
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, v) if 0 < y.sum() < len(y) else float("nan")
    print(f"  {f:18s} helps {v[y].mean():8.3f} hurts {v[~y].mean():8.3f} AUC {auc:.3f}")
print("\n3) CROSS-VALIDATED SWAP (logistic regression on all molecules, target gain > 0; threshold on predicted p chosen inside the"
      " train folds to maximise train ΔMRR; 5-fold x 20 repeats, stratified by set):")
X = df[feats].astype(float).to_numpy()
Y = (df.gain > 0).astype(int).to_numpy()
G = df.gain.to_numpy()
res = {g: [] for g in ("all", "r1t", "r1l", "r1n")}
swaps = []
for rep in range(20):
    rng = np.random.default_rng(rep)
    fold = np.zeros(len(df), int)
    for _, idx in df.groupby("set").groups.items():
        idx = rng.permutation(np.asarray(idx))
        fold[idx] = np.arange(len(idx)) % 5
    gain = np.zeros(len(df))
    for k in range(5):
        tr, va = fold != k, fold == k
        sc_ = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(sc_.transform(X[tr]), Y[tr])
        ptr, pva = clf.predict_proba(sc_.transform(X[tr]))[:, 1], clf.predict_proba(sc_.transform(X[va]))[:, 1]
        ths = np.unique(np.r_[ptr, 1.01])
        best_t = max(ths, key=lambda t: G[tr][ptr >= t].sum())
        gain[va] = np.where(pva >= best_t, G[va], 0.0)
    swaps.append(int((gain != 0).sum()))
    res["all"].append(gain.mean())
    for g in ("r1t", "r1l", "r1n"):
        res[g].append(gain[df.set.to_numpy() == g].mean())
for g, v in res.items():
    v = np.array(v)
    print(f"  {g:4s} ΔMRR {v.mean():+.4f} (repeats min {v.min():+.4f} max {v.max():+.4f})")
print(f"  molecules changed per repeat: {np.mean(swaps):.1f} of {len(df)}")

print("\n4) WITHIN ONE SET (does any signal separate helps / hurts inside a set, not just R1t from R1n?): same CV, one set at a time")
for g in ("r1t", "r1n", "r1l"):
    s = df[df.set == g].reset_index(drop=True)
    Xs, Ys, Gs = s[feats].astype(float).to_numpy(), (s.gain > 0).astype(int).to_numpy(), s.gain.to_numpy()
    if Ys.sum() < 5:
        print(f"  {g}: only {Ys.sum()} molecules where the swap helps — nothing to learn")
        continue
    out, ch = [], []
    for rep in range(20):
        fold = np.random.default_rng(rep).permutation(len(s)) % 5
        gain = np.zeros(len(s))
        for k in range(5):
            tr, va = fold != k, fold == k
            if Ys[tr].sum() < 2:
                continue
            sc_ = StandardScaler().fit(Xs[tr])
            clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(sc_.transform(Xs[tr]), Ys[tr])
            ptr, pva = clf.predict_proba(sc_.transform(Xs[tr]))[:, 1], clf.predict_proba(sc_.transform(Xs[va]))[:, 1]
            ths = np.unique(np.r_[ptr, 1.01])
            t = max(ths, key=lambda t: Gs[tr][ptr >= t].sum())
            gain[va] = np.where(pva >= t, Gs[va], 0.0)
        out.append(gain.mean()); ch.append(int((gain != 0).sum()))
    out = np.array(out)
    print(f"  {g}: ΔMRR {out.mean():+.4f} (min {out.min():+.4f} max {out.max():+.4f}), changed {np.mean(ch):.1f} of {len(s)}; "
          f"blind swap {Gs.mean():+.4f}, oracle {Gs.clip(min=0).mean():+.4f}")
