"""Second formula for the PubChem isomer search (EXPERIMENTS §93): offline on the three pseudotests.

  .venv/bin/python scripts/two_formula_check.py sets          # isomer sets for the first two formulas of our list (other than the true one)
  <gen venv> -m casmi.msnet_infer ...                          # MSNet-DANN scores of those sets (see main)
  .venv/bin/python scripts/two_formula_check.py eval

The true-formula sets already exist (msnet_isomer_check.py full). For each molecule, formulas = first two distinct formulas of our
final list (fpz_queries a_formulas); a set is built only for a formula that is not the true one (the answer cannot be in it).
Rule A: isomers of the first formula only (what the probes do). Rule B: union of both formulas, z-scores over the union.
"""
from __future__ import annotations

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

D = Path("/mnt/raid/ashot/gen/msnet_check/two_formula")


def one(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.e1.chem import raw_fingerprint
    name, formula, z = task
    mass = T.formula_mass(formula)
    out, seen = [], set()
    if mass is None:
        return name, formula, out
    a, b = int(np.searchsorted(T.W["m"], mass - 5e-4)), int(np.searchsorted(T.W["m"], mass + 5e-4, "right"))
    for i in range(a, min(b, a + 30000)):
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
    return name, formula, out


def cmd_sets():
    D.mkdir(parents=True, exist_ok=True)
    fpz = ROOT / "artifacts/x1/pseudo_fpz_v1"
    q = pd.read_parquet(fpz / "fpz_queries.parquet")
    zf = np.load(fpz / "fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    tasks = []
    for r in q.itertuples():
        for f in list(r.a_formulas)[:2]:
            if f and f != r.formula:
                tasks.append((r.name, f, zmap[int(r.gid)].astype(np.float32)))
    print("wrong-formula sets to build", len(tasks), flush=True)
    sets = {}
    with Pool(9, initializer=T.init, initargs=(fpb,)) as pool:
        for name, f, out in pool.imap_unordered(one, tasks, chunksize=1):
            sets[f"{name}|{f}"] = out
    (D / "sets.json").write_text(json.dumps(sets))
    (D / "cands.json").write_text(json.dumps({k: [s for s, *_ in v] for k, v in sets.items() if v}))
    print("sets", len(sets), "median size", int(np.median([len(v) for v in sets.values()])) if sets else 0, flush=True)


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))


def cmd_eval():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    kc = {}

    def k14(s):
        if s not in kc:
            m = Chem.MolFromSmiles(s)
            kc[s] = Chem.MolToInchiKey(m)[:14] if m else None
        return kc[s]

    def rr(lst, a):
        return 1 / (lst.index(a) + 1) if a in lst else 0.0

    def rrf(lk, ranked, kk=10, w=0.25):
        sc = {}
        for i, x in enumerate(lk):
            sc[x] = sc.get(x, 0) + 1 / (kk + i + 1)
        for i, x in enumerate(ranked):
            sc[x] = sc.get(x, 0) + w / (kk + i + 1)
        return sorted(sc, key=lambda x: -sc[x])[:25]

    q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
    wrong = json.loads((D / "sets.json").read_text())
    wms = json.loads((D / "scores_pcdann.json").read_text()) if (D / "scores_pcdann.json").exists() else {}
    for tag in ("r1t", "r1l", "r1n"):
        F = Path(f"/mnt/raid/ashot/gen/msnet_check/full_{tag}")
        sets, sc = {}, {}
        for f in sorted(F.glob("sets_*.json")):
            sets.update(json.loads(f.read_text()))
            sc.update(json.loads(f.with_name(f.name.replace("sets_", "scores_pcdann_")).read_text()))
        sub = pd.read_csv(ROOT / f"artifacts/x1/{tag}_v1/submission.csv")
        base, A, B, n2 = [], [], [], 0
        for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
            name = f"{tag}:{mid}"
            if name not in sets:
                continue
            ans = [kk for _, kk, _, y in sets[name] if y == 1][0]
            lk = [k14(x) for x in smis.split(";") if x and x != "CCO"][:25]
            forms = [f for f in list(q.a_formulas[name])[:2] if f]

            def pool_of(f):
                if f == q.formula[name]:
                    return [(kk, fz, (sc.get(name) or {}).get(s)) for s, kk, fz, _ in sets[name]]
                key = f"{name}|{f}"
                return [(kk, fz, (wms.get(key) or {}).get(s)) for s, kk, fz, _ in wrong.get(key, [])]

            def ranked(pool):
                if not pool:
                    return []
                fz = [p[1] for p in pool]
                ms = [np.nan if p[2] is None else p[2] for p in pool]
                c = z(fz) + z(ms)
                return [pool[i][0] for i in np.argsort(-c, kind="stable")[:10]]

            base.append(rr(lk, ans))
            p1 = pool_of(forms[0]) if forms else []
            A.append(rr(rrf(lk, ranked(p1)), ans))
            p2 = p1 + (pool_of(forms[1]) if len(forms) > 1 else [])
            n2 += len(forms) > 1
            B.append(rr(rrf(lk, ranked(p2)), ans))
        print(f"{tag}: n {len(base)} with 2 formulas {n2} | base {np.mean(base):.4f} | rule A (leader formula) {np.mean(A) - np.mean(base):+.4f} | "
              f"rule B (two formulas) {np.mean(B) - np.mean(base):+.4f}")


if __name__ == "__main__":
    {"sets": cmd_sets, "eval": cmd_eval}[sys.argv[1]]()
