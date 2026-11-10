"""Do textbook MS/MS chemistry rules add anything to our lists? (EXPERIMENTS §82; labelled pseudotests only, never the hidden test.)

  .venv/bin/python scripts/chem_rules_audit.py            # prints the tables; nothing is written

For R1t (Enveda-180 timsTOF), R1l (light) and R1n (MassBank): rank of the answer in the final list, composition of the
answers (sugars, acyls, halogens), the misses at ranks 2-5 against the leader (same formula? which groups differ?), and
the neutral-loss rule: a clean loss of group G from the precursor => promote the best candidate in the first 5 that has G
when the leader lacks it. Its MRR change is computed on each set.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
SETS = {"r1t": "artifacts/pseudo_e180/answers.csv", "r1l": "artifacts/pseudo_light/answers.csv", "r1n": "artifacts/pseudo/answers.csv"}

# group -> (neutral loss in Da, SMARTS of the group as it is lost)
GROUPS = {
    "hexose": (162.05282, "[OX2]C1OC(CO)C(O)C(O)C1O"),
    "deoxyhexose": (146.05791, "[OX2]C1OC([CH3])C(O)C(O)C1O"),
    "pentose": (132.04226, "[OX2]C1OCC(O)C(O)C1O"),
    "glucuronide": (176.03209, "[OX2]C1OC(C(=O)[OX2H1,OX1-])C(O)C(O)C1O"),
    "caffeoyl": (162.03169, "O=C(C=Cc1ccc(O)c(O)c1)[OX2]"),
    "coumaroyl": (146.03678, "O=C(C=Cc1ccc(O)cc1)[OX2]"),
    "feruloyl": (176.04734, "O=C(C=Cc1ccc(O)c(OC)c1)[OX2]"),
    "galloyl": (152.01096, "O=C(c1cc(O)c(O)c(O)c1)[OX2]"),
    "malonyl": (86.00039, "O=C(CC(=O)[OX2H1])[OX2]"),
    "sulfate": (79.95682, "[OX2]S(=O)(=O)[OX2H1,OX1-]"),
}
PAT = {g: Chem.MolFromSmarts(s) for g, (_, s) in GROUPS.items()}
TOL, MIN_REL = 0.005, 0.05


def key14(s: str):
    m = Chem.MolFromSmiles(s)
    return (Chem.MolToInchiKey(m)[:14], m) if m is not None else (None, None)


def groups_of(m) -> set:
    return {g for g, p in PAT.items() if m is not None and m.HasSubstructMatch(p)}


def losses_seen(spectra) -> set:
    out = set()
    for mz, it, prec in spectra:
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        if len(mz) == 0:
            continue
        keep = it >= MIN_REL * it.max()
        d = prec - mz[keep]
        for g, (loss, _) in GROUPS.items():
            if np.any(np.abs(d - loss) <= TOL):
                out.add(g)
    return out


def main() -> None:
    allrows = []
    for name, ans in SETS.items():
        a = pd.read_csv(ROOT / ans).set_index("molecule_id")
        sub = pd.read_csv(ROOT / f"artifacts/x1/{name}_v1/submission.csv")
        t = pd.read_parquet(ROOT / f"artifacts/x1/{name}_v1/pseudo_comp/test.parquet")
        spec = {}
        for r in t.to_dict("records"):
            mz = json.loads(r["ms2_mzs"]) if isinstance(r["ms2_mzs"], str) else r["ms2_mzs"]
            it = json.loads(r["ms2_normalized_intensities"]) if isinstance(r["ms2_normalized_intensities"], str) else r["ms2_normalized_intensities"]
            spec.setdefault(str(r["molecule_id"]), []).append((mz, it, float(r["precursor_mz"])))
        for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
            if mid not in a.index or not isinstance(a.loc[mid, "metric_key"], str):
                continue
            ak = a.loc[mid, "metric_key"]
            toks = [x for x in smis.split(";") if x and x != "CCO"][:25]
            info = [key14(x) for x in toks]
            keys = [k for k, _ in info]
            rank = keys.index(ak) + 1 if ak in keys else None
            am = Chem.MolFromSmiles(str(a.loc[mid, "smiles"]))
            allrows.append(dict(set=name, mid=mid, rank=rank, ans_groups=groups_of(am), losses=losses_seen(spec.get(mid, [])),
                                cand=[(k, m, CalcMolFormula(m) if m is not None else None) for k, m in info], ak=ak))
    df = pd.DataFrame(allrows)

    def rr(r):
        return 0.0 if r is None or r != r else 1.0 / r
    print("== answers' rank and composition")
    for name, g in df.groupby("set"):
        ranks = g["rank"]
        comp = Counter(x for s in g.ans_groups for x in s)
        print(f"{name}: n {len(g)}  MRR {np.mean([rr(x) for x in ranks]):.3f}  rank1 {(ranks == 1).sum()}  rank2-5 {ranks.between(2, 5).sum()}  "
              f"6-25 {ranks.between(6, 25).sum()}  absent {ranks.isna().sum()}  | answers with: {dict(comp)}  any group {sum(bool(s) for s in g.ans_groups)}")

    print("\n== misses at ranks 2-5: leader vs answer")
    for name, g in df.groupby("set"):
        g = g[g["rank"].between(2, 5)]
        same_f = diff_groups = 0
        for r in g.itertuples():
            lead, ans = r.cand[0], r.cand[int(r.rank) - 1]
            same_f += lead[2] == ans[2]
            diff_groups += groups_of(lead[1]) != groups_of(ans[1])
        print(f"{name}: {len(g)} misses; same formula as leader {same_f}; leader and answer differ in the groups {diff_groups}")

    print("\n== rule: clean loss of G and leader without G -> best of the first 5 with G goes first")
    for name, g in df.groupby("set"):
        base = np.mean([rr(x) for x in g["rank"]])
        new, fired, won, lost = [], 0, 0, 0
        for r in g.itertuples():
            rank = r.rank
            lg = groups_of(r.cand[0][1]) if r.cand else set()
            want = r.losses - lg
            pick = None
            if want and r.cand:
                for i, c in enumerate(r.cand[1:5], start=2):
                    if groups_of(c[1]) & want:
                        pick = i
                        break
            if pick is not None:
                fired += 1
                if rank == pick:
                    rank, won = 1, won + 1
                elif rank == 1:
                    rank, lost = 2, lost + 1
                elif rank is not None and rank < pick:
                    rank = rank + 1
            new.append(rr(rank))
        print(f"{name}: fired {fired}, answer promoted {won}, leader lost {lost}; MRR {base:.3f} -> {np.mean(new):.3f}")

    print("\n== loss seen => group present? (answer vs leader), all sets")
    for gname in GROUPS:
        sub = df[df.losses.map(lambda s: gname in s)]
        if len(sub) == 0:
            continue
        a_has = sum(gname in s for s in sub.ans_groups)
        l_has = sum(gname in groups_of(c[0][1]) for c in sub.cand if c)
        print(f"{gname:12s} loss seen in {len(sub):3d}; answer has group {a_has:3d}; leader has group {l_has:3d}")


if __name__ == "__main__":
    main()
