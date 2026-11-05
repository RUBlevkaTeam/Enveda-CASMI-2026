"""Known LB pairs replayed on the R1n dump: which offline slice has the sign of LB? (EXPERIMENTS §65)

Each pair is one change of the fusion constants whose LB effect is on record. Replay (safe sources, x1_gate.safe_sources) gives
RR per molecule for both sides; the change is reported on all molecules, on mass <= 500, on mass > 500 and with molecules
reweighted to the mass of enveda-np-examples. Aggregates only.

  python scripts/offline_lb_pairs.py --out out.json
  python scripts/offline_lb_pairs.py --light-dump artifacts/x1/r1l_v1 --light-answers artifacts/pseudo_light/answers.csv --out out.json
      # adds the light pseudotest: «light» is then both sets together
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import offline_mass_anchor as oma
import pseudo_eval as pe
import x1_gate as xg

# E006 without our edits: no OURS voice, no rank2, rel_promo 250
E006 = dict(beta_gap=0.0, beta_gl=0.0, beta_ice=0.0, rank2_mode="off", rel_promo=250.0)


def all_beta(b: float) -> dict:
    return {**E006, "beta_gap": b, "beta_gl": b, "beta_ice": b}


# name, base θ, changed θ, LB effect, source line of the LB effect
PAIRS = [
    ("c3: OURS в пробелах, β 1", E006, {**E006, "beta_gap": 1.0}, +0.007, "ours0 0.440 → c3 0.447"),
    ("c5: OURS у всех, β 1", E006, all_beta(1.0), -0.016, "ours0 0.440 → c5 0.424"),
    ("b039: OURS у всех, β 0.39", E006, all_beta(0.39), -0.005, "ours0 0.440 → b039 0.435"),
    ("b0225: OURS у всех, β 0.225", E006, all_beta(0.225), -0.005, "ours0 0.440 → b0225 0.435"),
    ("E2RANK2 на E006", E006, {**E006, "rank2_mode": "rank2"}, +0.002, "public 0.440 → 0.442"),
    ("rel_promo 150 на rank2", {**E006, "rank2_mode": "rank2"}, {**E006, "rank2_mode": "rank2", "rel_promo": 150.0}, +0.004,
     "public 0.442 → 0.446"),
    ("перестановка ICE/GL 1 → 0 (старая база e1)", E006, {**E006, "gl_lam_final": 0.0, "ice_lam_fallback": 0.0}, -0.033, "e1 0.431 → h1b 0.398"),
    ("перестановка ICE/GL 1 → 1.5 (старая база e1)", E006, {**E006, "gl_lam_final": 1.5, "ice_lam_fallback": 1.5}, -0.013, "e1 0.431 → k1 0.418"),
    ("перестановка ICE/GL 1 → 2 (старая база e1)", E006, {**E006, "gl_lam_final": 2.0, "ice_lam_fallback": 2.0}, -0.027, "e1 0.431 → k2 0.404"),
]


def wboot(d: np.ndarray, mass: np.ndarray, target: np.ndarray, n: int = 2000) -> list:
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        out.append(float(oma.mol_weights(mass[i], target) @ d[i]))
    return np.percentile(out, [2.5, 97.5]).round(4).tolist()


def load(dump_dir: Path, answers: Path):
    dump = json.loads((dump_dir / "pseudo_dump.json").read_text())
    fin = json.loads((dump_dir / "pseudo_dump_final.json").read_text())
    d, same = xg.safe_sources(dump)
    R = pe.Replay(d, fin)
    ans = pe.read_answers(answers)
    ans = ans[ans.molecule_id.isin(R.mids)].reset_index(drop=True)
    mass = np.array([oma.exact_mass(str(s).split(",")[0]) for s in ans.smiles])
    keep = np.isfinite(mass)
    return R, fin, ans[keep].reset_index(drop=True), mass[keep], same


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, default=ROOT / "artifacts/x1/r1n_v1")
    ap.add_argument("--answers", type=Path, default=ROOT / "artifacts/pseudo/answers.csv")
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    ap.add_argument("--light-dump", type=Path)
    ap.add_argument("--light-answers", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R, fin, ans, mass, same = load(a.dump, a.answers)
    target = oma.bin_share(oma.target_masses(a.train))
    rr0 = R.rr(R.final(), ans)
    ref = R.rr(dict(fin["lists"]["final"]), ans)
    extra = load(a.light_dump, a.light_answers) if a.light_dump else None
    amass = mass if extra is None else np.concatenate([mass, extra[3]])
    w = oma.mol_weights(amass, target)
    light = amass <= 500
    res = dict(same=same, n=len(amass), n_light=int(light.sum()), ess=round(float(1 / (w ** 2).sum()), 1),
               theta0_equals_final=bool(np.array_equal(rr0, ref)), pairs=[])
    if extra is not None:
        res["light_theta0_equals_final"] = bool(np.array_equal(extra[0].rr(extra[0].final(), extra[2]), extra[0].rr(dict(extra[1]["lists"]["final"]), extra[2])))
    for name, b, c, lb, src in PAIRS:
        x = R.rr(R.final(c), ans) - R.rr(R.final(b), ans)
        if extra is not None:
            x = np.concatenate([x, extra[0].rr(extra[0].final(c), extra[2]) - extra[0].rr(extra[0].final(b), extra[2])])
        res["pairs"].append(dict(name=name, lb=lb, src=src, all=round(float(x.mean()), 4), light=round(float(x[light].mean()), 4),
                                 heavy=round(float(x[~light].mean()), 4), weighted=round(float(w @ x), 4), ci=wboot(x, amass, target),
                                 changed=int((x != 0).sum()), changed_light=int((x[light] != 0).sum())))
        print(res["pairs"][-1], flush=True)
    big = [p for p in res["pairs"] if abs(p["lb"]) >= 0.007]
    res["sign_big"] = {k: int(sum(np.sign(p[k]) == np.sign(p["lb"]) for p in big)) for k in ("all", "light", "heavy", "weighted")}
    sg = lambda k: sum(np.sign(p[k]) == np.sign(p["lb"]) for p in res["pairs"] if p[k] != 0)
    res["sign"] = {k: [int(sg(k)), sum(p[k] != 0 for p in res["pairs"])] for k in ("all", "light", "heavy", "weighted")}
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print({k: v for k, v in res.items() if k != "pairs"})


if __name__ == "__main__":
    main()
