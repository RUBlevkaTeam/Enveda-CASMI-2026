"""Does mass weighting bring the offline sets to LB? (TASKS «какому офлайну верить», EXPERIMENTS §65)

Target = masses of the enveda-np-examples structures (host examples). Part 1: R1n pseudotest channels, raw and reweighted
to the target by mass bins, beside the LB points of the same channels. Part 2: lab variants, CALIB and the same CALIB with
molecules reweighted by mass inside each scenario. Aggregates only, no molecule ids or SMILES in the output.

  python scripts/offline_mass_anchor.py --dump artifacts/x1/r1n_v1 --answers artifacts/pseudo/answers.csv --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[1]
BINS = np.array([0, 250, 350, 500, 750, 1e9])
CHANNELS = ("final", "ours", "engine", "pubchem", "base_tail", "prefusion")
RDLogger.DisableLog("rdApp.*")


def exact_mass(smiles: str) -> float:
    m = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(m) if m is not None else np.nan


def target_masses(train: Path) -> np.ndarray:
    f = pq.ParquetFile(train)
    seen = set()
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["ingest_lib", "normalized_smiles"]).to_pandas()
        seen |= set(t.loc[t.ingest_lib == "enveda-np-examples", "normalized_smiles"])
    return np.array([exact_mass(s) for s in sorted(seen)], float)


def bin_share(mass: np.ndarray) -> np.ndarray:
    h = np.histogram(mass[np.isfinite(mass)], BINS)[0].astype(float)
    return h / h.sum()


def mol_weights(mass: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Weight per molecule so that bin shares equal the target; a target bin with no molecules is dropped and renormalised."""
    b = np.digitize(mass, BINS) - 1
    have = np.bincount(b, minlength=len(target))[: len(target)].astype(float)
    t = np.where(have > 0, target, 0.0)
    w = (t / t.sum())[b] / np.maximum(have[b], 1)
    return w / w.sum()


def boot(v: np.ndarray, mass: np.ndarray, target: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(v), len(v))
        out.append(float(mol_weights(mass[i], target) @ v[i]))
    return tuple(np.percentile(out, [2.5, 97.5]).round(3))


def rank_of(keys: list, ans: str) -> int:
    for i, k in enumerate(keys[:25]):
        if k == ans:
            return i + 1
    return 0


def pseudo_part(dump: Path, answers: Path, target: np.ndarray) -> dict:
    d = json.loads((dump / "pseudo_dump.json").read_text())
    fin = json.loads((dump / "pseudo_dump_final.json").read_text())["lists"]["final"]
    a = pd.read_csv(answers).set_index("molecule_id")
    key = lambda s: (d["smiles"].get(s) or {}).get("key")
    mids = [m for m in fin if m in a.index]
    mass = np.array([exact_mass(a.smiles[m].split(",")[0]) for m in mids])
    ok = np.isfinite(mass)
    mids, mass = [m for m, o in zip(mids, ok) if o], mass[ok]
    out = dict(n=len(mids), bin_share=bin_share(mass).round(3).tolist(), target_share=target.round(3).tolist(), channels={})
    for c in CHANNELS:
        src = fin if c == "final" else d["lists"][c]
        r = np.array([rank_of([key(s) for s in (src.get(m) or [])], a.metric_key[m]) for m in mids])
        rr = np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
        w = mol_weights(mass, target)
        out["channels"][c] = dict(raw=round(float(rr.mean()), 3), weighted=round(float(w @ rr), 3), ci=boot(rr, mass, target),
                                  top1_raw=round(float((r == 1).mean()), 3), top1_weighted=round(float(w @ (r == 1)), 3),
                                  top2_weighted=round(float(w @ (r == 2)), 3), in_list_weighted=round(float(w @ (r > 0)), 3))
    return out


def lab_part(lab: Path, frames: dict, weights: dict, target: np.ndarray) -> dict:
    """CALIB of each saved variant, raw and with molecules of each scenario reweighted to the target."""
    def score(rr: dict, by_mass: bool) -> float:
        tot = 0.0
        for s, w in weights.items():
            if s not in rr or w <= 0:
                continue
            v = pd.Series(rr[s])
            if by_mass:
                tot += w * float(mol_weights(frames[s].reindex(v.index).to_numpy(), target) @ v.to_numpy())
            else:
                tot += w * float(v.mean())
        return tot
    base = json.loads((lab / "base.rr.json").read_text())
    b0, b1 = score(base, False), score(base, True)
    out = {}
    for p in sorted(lab.glob("*.rr.json")):
        rr = json.loads(p.read_text())
        if set(rr) >= {s for s, w in weights.items() if w > 0 and s in base}:
            out[p.name[:-8]] = dict(calib=round(score(rr, False) - b0, 4), calib_mass=round(score(rr, True) - b1, 4))
    return dict(base=[round(b0, 4), round(b1, 4)], variants=out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, default=ROOT / "artifacts/x1/r1n_v1")
    ap.add_argument("--answers", type=Path, default=ROOT / "artifacts/pseudo/answers.csv")
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    ap.add_argument("--lab", type=Path, default=ROOT / "data/ltr/lab")
    ap.add_argument("--frames", type=Path, help="json {scenario: parquet with molecule_id, q_mass}")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tm = target_masses(a.train)
    target = bin_share(tm)
    res = dict(target_n=int(len(tm)), target_over_500=round(float((tm > 500).mean()), 3), pseudo=pseudo_part(a.dump, a.answers, target))
    if a.frames:
        spec = json.loads(a.frames.read_text())
        frames = {s: pd.read_parquet(p, columns=["molecule_id", "q_mass"]).drop_duplicates("molecule_id").set_index("molecule_id")["q_mass"]
                  for s, p in spec.items()}
        w = json.loads((ROOT / "data/ltr/a4ptrain/art/results/lb_calibration_weights.json").read_text())
        res["lab"] = lab_part(a.lab, frames, w, target)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
