"""Pseudotests reweighted to the LB answer-rank profile, checked on the 9 known LB pairs (EXPERIMENTS §96).

  .venv/bin/python scripts/lb_matched_pairs.py

The three pseudotests (R1n, R1l, R1t dumps) are pooled. Each molecule gets the class of its answer's rank in our final list
(1, 2, 3-25, absent); weights make the class shares equal to those measured on the public LB with probes (EXPERIMENTS §64:
rank 1 51, rank 2 8, ranks 3-25 about 10, absent about 58 of 127). Per pair: Δ unweighted, Δ reweighted, bootstrap interval of
the reweighted Δ, and whether its sign agrees with LB.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import offline_lb_pairs as olp  # noqa: E402

SETS = [("r1n", "artifacts/x1/r1n_v1", "artifacts/pseudo/answers.csv"), ("r1l", "artifacts/x1/r1l_v1", "artifacts/pseudo_light/answers.csv"),
        ("r1t", "artifacts/x1/r1t_v1", "artifacts/pseudo_e180/answers.csv")]
LB_SHARE = np.array([51, 8, 10, 58], float) / 127


def cls(rr: np.ndarray) -> np.ndarray:
    return np.select([rr == 1.0, rr == 0.5, rr > 0], [0, 1, 2], 3)


def main() -> None:
    loaded = [(t, *olp.load(ROOT / d, ROOT / a)) for t, d, a in SETS]
    base_rr = np.concatenate([R.rr(dict(fin["lists"]["final"]), ans) for _, R, fin, ans, _, _ in loaded])
    tags = np.concatenate([[t] * len(ans) for t, R, fin, ans, _, _ in loaded])
    c = cls(base_rr)
    share = np.bincount(c, minlength=4) / len(c)
    w = LB_SHARE[c] / np.maximum(share[c], 1e-9) / len(c)
    print("molecules", len(c), "class shares pooled", share.round(3), "LB", LB_SHARE.round(3), "ESS", round(1 / (w ** 2).sum(), 1))
    for t in ("r1n", "r1l", "r1t"):
        m = tags == t
        print(f"  {t}: n {m.sum()} shares {np.bincount(c[m], minlength=4) / m.sum()} weight share {w[m].sum():.3f}")
    print("pooled MRR: unweighted %.4f  reweighted %.4f  (LB of the base ≈ 0.443)" % (base_rr.mean(), w @ base_rr))
    rng = np.random.default_rng(0)
    agree_u = agree_w = n_big = big_u = big_w = 0
    for name, b, ch, lb, src in olp.PAIRS:
        x = np.concatenate([R.rr(R.final(ch), ans) - R.rr(R.final(b), ans) for _, R, fin, ans, _, _ in loaded])
        du, dw = float(x.mean()), float(w @ x)
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(x), len(x))
            boot.append(float((w[i] / w[i].sum()) @ x[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        su, sw = np.sign(du) == np.sign(lb), np.sign(dw) == np.sign(lb)
        agree_u += su
        agree_w += sw
        if abs(lb) >= 0.007:
            n_big += 1
            big_u += su
            big_w += sw
        print(f"{name:45s} LB {lb:+.3f} | unweighted {du:+.4f} {'ok' if su else 'NO'} | reweighted {dw:+.4f} [{lo:+.4f}, {hi:+.4f}] {'ok' if sw else 'NO'} | changed {(x != 0).sum()}")
    print(f"sign agreement: unweighted {agree_u}/9, reweighted {agree_w}/9; on |LB| >= 0.007: unweighted {big_u}/{n_big}, reweighted {big_w}/{n_big}")


if __name__ == "__main__":
    main()
