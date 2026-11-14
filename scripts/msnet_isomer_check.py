"""Does the October MSNet rank PubChem isomers better than FPNet? (EXPERIMENTS §86; labelled pseudotests only.)

  .venv/bin/python scripts/msnet_isomer_check.py sets --n 300          # answer + 300 random same-formula isomers per molecule
  <gen venv>/python -m casmi.msnet_infer --models <dir> --test iso_test.parquet --cands msnet_cands.json --out msnet_scores.json
  .venv/bin/python scripts/msnet_isomer_check.py eval --scores <msnet_scores.json> [...]

Sets: the local PubChem store, window +-0.5 mDa, same formula, random isomers seeded by the molecule; FPNet f·z with the
H logits of casmi26-pseudo-fpz. Answer ranks by FPNet, MSNet and z(FPNet) + z(MSNet) among the same set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import isomer_top_local as T  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/msnet_check")
ANS = {"r1t": "artifacts/pseudo_e180/answers.csv", "r1l": "artifacts/pseudo_light/answers.csv", "r1n": "artifacts/pseudo/answers.csv"}


def one(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.e1.chem import raw_fingerprint
    name, formula, ans, z, n = task
    mass = T.formula_mass(formula)
    if mass is None:
        return name, []
    a, b = int(np.searchsorted(T.W["m"], mass - 5e-4)), int(np.searchsorted(T.W["m"], mass + 5e-4, "right"))
    rng = np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))
    idx = rng.permutation(np.arange(a, b))[: 6 * n]
    m0 = Chem.MolFromSmiles(ans)
    k0 = Chem.MolToInchiKey(m0)[:14]
    out, seen = [], {k0}
    fp = raw_fingerprint(ans)
    out.append((ans, k0, float(fp[T.W["fpb"]].astype(np.float32) @ z) if fp is not None else np.nan, 1))
    for i in idx:
        s = bytes(T.W["b"][T.W["o"][i]:T.W["o"][i + 1]]).decode("ascii", "replace")
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        if k in seen:
            continue
        seen.add(k)
        fp = raw_fingerprint(s)
        out.append((s, k, float(fp[T.W["fpb"]].astype(np.float32) @ z) if fp is not None else np.nan, 0))
        if len(out) > n:
            break
    return name, out


def cmd_sets(a):
    OUT.mkdir(parents=True, exist_ok=True)
    fpz = ROOT / "artifacts/x1/pseudo_fpz_v1"
    q = pd.read_parquet(fpz / "fpz_queries.parquet")
    zf = np.load(fpz / "fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    ans = {}
    for tag, p in ANS.items():
        d = pd.read_csv(ROOT / p).set_index("molecule_id")
        ans.update({f"{tag}:{m}": str(s).split(",")[0] for m, s in d.smiles.items()})
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    tasks = [(r.name, r.formula, ans[r.name], zmap[int(r.gid)].astype(np.float32), a.n) for r in q.itertuples()]
    sets = {}
    with Pool(a.workers, initializer=T.init, initargs=(fpb,)) as pool:
        for name, out in pool.imap_unordered(one, tasks, chunksize=1):
            if len(out) > 1:
                sets[name] = out
    (OUT / "sets.json").write_text(json.dumps(sets))
    (OUT / "msnet_cands.json").write_text(json.dumps({k: [s for s, *_ in v] for k, v in sets.items()}))
    print("molecules", len(sets), "median set", int(np.median([len(v) for v in sets.values()])))


def one_full(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.e1.chem import raw_fingerprint
    name, formula, ans, z, cap = task
    mass = T.formula_mass(formula)
    m0 = Chem.MolFromSmiles(ans)
    k0 = Chem.MolToInchiKey(m0)[:14]
    fp = raw_fingerprint(ans)
    out, seen = [(ans, k0, float(fp[T.W["fpb"]].astype(np.float32) @ z) if fp is not None else np.nan, 1)], {k0}
    if mass is None:
        return name, out
    a, b = int(np.searchsorted(T.W["m"], mass - 5e-4)), int(np.searchsorted(T.W["m"], mass + 5e-4, "right"))
    for i in range(a, b):
        s = bytes(T.W["b"][T.W["o"][i]:T.W["o"][i + 1]]).decode("ascii", "replace")
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        if k in seen:
            continue
        seen.add(k)
        fp = raw_fingerprint(s)
        out.append((s, k, float(fp[T.W["fpb"]].astype(np.float32) @ z) if fp is not None else np.nan, 0))
        if len(out) > cap:
            break
    return name, out


def cmd_full(a):
    """All isomers of the formula (cap) for the molecules of one set, written in chunks of --chunk molecules."""
    d = OUT / f"full_{a.set}"
    d.mkdir(parents=True, exist_ok=True)
    fpz = ROOT / "artifacts/x1/pseudo_fpz_v1"
    q = pd.read_parquet(fpz / "fpz_queries.parquet")
    q = q[q.name.str.startswith(a.set + ":")]
    zf = np.load(fpz / "fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    p = pd.read_csv(ROOT / ANS[a.set]).set_index("molecule_id")
    ans = {f"{a.set}:{m}": str(s).split(",")[0] for m, s in p.smiles.items()}
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    tasks = [(r.name, r.formula, ans[r.name], zmap[int(r.gid)].astype(np.float32), a.cap) for r in q.itertuples()]
    sets = {}
    with Pool(a.workers, initializer=T.init, initargs=(fpb,)) as pool:
        for name, out in pool.imap_unordered(one_full, tasks, chunksize=1):
            sets[name] = out
    names = sorted(sets)
    for c in range(0, len(names), a.chunk):
        part = {n: sets[n] for n in names[c:c + a.chunk]}
        (d / f"sets_{c // a.chunk:03d}.json").write_text(json.dumps(part))
        (d / f"cands_{c // a.chunk:03d}.json").write_text(json.dumps({k: [s for s, *_ in v] for k, v in part.items()}))
    print("molecules", len(sets), "median set", int(np.median([len(v) for v in sets.values()])), "chunks", (len(names) + a.chunk - 1) // a.chunk)


def cmd_eval(a):
    if a.full:
        sets, sc = {}, [{} for _ in a.scores]
        for f in sorted((OUT / f"full_{a.full}").glob("sets_*.json")):
            sets.update(json.loads(f.read_text()))
            for j, tag in enumerate(a.scores):
                g = f.with_name(f.name.replace("sets_", f"scores_{tag}_"))
                if g.exists():
                    sc[j].update(json.loads(g.read_text()))
    else:
        sets = json.loads((OUT / "sets.json").read_text())
        sc = [json.loads(Path(p).read_text()) for p in a.scores]

    def z(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -3.0) if ok.sum() > 1 else np.zeros(len(v))

    rows = []
    for name, out in sets.items():
        smis = [s for s, *_ in out]
        fz = np.array([f for _, _, f, _ in out], float)
        lab = np.array([y for *_, y in out])
        cols = {"fpnet": fz}
        for j, s in enumerate(sc):
            d = s.get(name) or {}
            cols[f"msnet{j}"] = np.array([np.nan if d.get(x) is None else d.get(x) for x in smis], float)
        for j in range(len(sc)):
            cols[f"fpnet+msnet{j}"] = z(fz) + z(cols[f"msnet{j}"])
        if getattr(a, "ens", False):            # ensembles: FPNet + several MSNets, sum of z-scores (and without FPNet)
            import itertools
            for r_ in range(2, len(sc) + 1):
                for c_ in itertools.combinations(range(len(sc)), r_):
                    tag = "+".join(f"m{j}" for j in c_)
                    cols["fp+" + tag] = z(fz) + sum(z(cols[f"msnet{j}"]) for j in c_)
                    cols[tag] = sum(z(cols[f"msnet{j}"]) for j in c_)
        r = {"name": name, "set": name[:3], "n": len(smis)}
        for c, v in cols.items():
            v = np.where(np.isfinite(v), v, -1e9)
            r[c] = int((v > v[lab == 1][0]).sum()) + 1
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in [c for c in df.columns if c not in ("name", "set", "n")]:
        for g, sub in [("all", df)] + list(df.groupby("set")):
            rk = sub[c]
            print(f"{c:14s} {g:4s} n {len(sub):3d} top1 {int((rk == 1).sum()):3d} top5 {int((rk <= 5).sum()):3d} top25 {int((rk <= 25).sum()):3d} mrr {np.mean(1 / rk):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sets")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--workers", type=int, default=12)
    e = sp.add_parser("eval")
    e.add_argument("--scores", nargs="+", required=True, help="score files, or with --full the model tags")
    e.add_argument("--full", default=None, help="set tag of the full isomer sets (r1t, ...)")
    e.add_argument("--ens", action="store_true", help="also ensembles of the MSNets (sum of z-scores, with and without FPNet)")
    f = sp.add_parser("full")
    f.add_argument("--set", default="r1t")
    f.add_argument("--cap", type=int, default=20000)
    f.add_argument("--chunk", type=int, default=15)
    f.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"sets": cmd_sets, "eval": cmd_eval, "full": cmd_full}[a.cmd](a)


if __name__ == "__main__":
    main()
