"""Логирование экспериментов в Weights & Biases (необязательно: без wandb или без --wandb — ничего не делает).

На Kaggle интернет у кернелов обучения обычно выключен, ключа там нет — режим по умолчанию offline: прогон пишется в
WANDB_DIR (папку вывода кернела), потом локально выгружается командой `wandb sync <папка>/wandb/offline-run-*`.
Онлайн-режим — WANDB_MODE=online и WANDB_API_KEY в окружении (локальные прогоны после `wandb login`).
"""
from __future__ import annotations

import os
from typing import Any


class Run:
    def __init__(self, run=None):
        self.run = run

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self.run is not None:
            self.run.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))}, step=step)

    def summary(self, metrics: dict[str, Any]) -> None:
        if self.run is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float, str)):
                    self.run.summary[k] = v

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None


def init(project: str | None, name: str, config: dict, group: str | None = None, tags: list[str] | None = None) -> Run:
    """→ Run (пустой, если project не задан или wandb не установлен)."""
    if not project:
        return Run()
    try:
        import wandb
    except ImportError:
        print("wandb не установлен — логирование выключено", flush=True)
        return Run()
    mode = os.environ.get("WANDB_MODE", "offline")
    run = wandb.init(project=project, name=name, group=group, tags=tags, config=config, mode=mode,
                     dir=os.environ.get("WANDB_DIR"), reinit=True)
    return Run(run)


def flatten_ltr(summary: dict) -> dict[str, float]:
    """Итог ltr.py evaluate (results/<model>.json) → плоские метрики для W&B."""
    out = {}
    for s, modes in summary.get("splits", {}).items():
        for m, r in modes.items():
            for k in ("mrr", "top1", "in_top25", "n_mol"):
                if k in r:
                    out[f"{s}/{m}_{k}"] = r[k]
    for k, v in summary.get("calib", {}).items():
        out[f"calib/{k}"] = v
    vb = summary.get("vs_base")
    if vb:
        out.update({"vs_base/delta": vb["delta"], "vs_base/ci_lo": vb["ci"][0], "vs_base/ci_hi": vb["ci"][1],
                    "vs_base/min_delta": vb["min_delta"]})
    return out
