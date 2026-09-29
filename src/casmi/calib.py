"""Калиброванная цель: взвешенный по сценариям MRR (веса — из калибровки по LB, scripts/calibrate_lb.py).

Сценарий = «сплит_режим» (npx_a, npo_c, …). Калибровка неидентифицируема (6 точек LB на ~10 весов),
поэтому решения принимаются по точечным весам И проверяются на альтернативных смесях (leave-one-out веса):
изменение не должно проседать больше чем на 0.01 ни на одной из них.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHTS_FILE = "lb_calibration_weights_sets.json"


def load_weight_sets(results_dir: Path) -> dict[str, dict[str, float]]:
    """{'point': {...}, 'loo_v1': {...}, …} — сохраняет scripts/calibrate_lb.py."""
    p = results_dir / WEIGHTS_FILE
    if p.exists():
        return json.loads(p.read_text())
    return {"point": json.loads((results_dir / "lb_calibration_weights.json").read_text())}


def calib_score(rr: dict[str, pd.Series], weights: dict[str, float]) -> float:
    return float(sum(w * rr[s].mean() for s, w in weights.items() if s in rr and w > 0))


def paired_bootstrap(rr_new: dict[str, pd.Series], rr_base: dict[str, pd.Series], weights: dict[str, float],
                     n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Δ CALIB и 95% ДИ: ресэмплинг молекул внутри каждого сценария, пары по molecule_id."""
    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_boot)
    delta = 0.0
    for s, w in weights.items():
        if w <= 0 or s not in rr_new or s not in rr_base:
            continue
        a = rr_new[s]
        d = (a - rr_base[s].reindex(a.index).fillna(0.0)).to_numpy()
        delta += w * d.mean()
        diffs += w * d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(delta), float(lo), float(hi)


def robustness_table(rr_new: dict[str, pd.Series], rr_base: dict[str, pd.Series],
                     weight_sets: dict[str, dict[str, float]]) -> pd.DataFrame:
    t = pd.DataFrame({name: {"base": calib_score(rr_base, w), "new": calib_score(rr_new, w)}
                      for name, w in weight_sets.items()}).T
    t["delta"] = t["new"] - t["base"]
    return t
