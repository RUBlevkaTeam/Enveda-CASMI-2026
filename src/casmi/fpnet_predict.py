"""Логиты FPNet по молекулам: запросы (parquet со спектрами) → npz {mol, logits}.

Отдельный процесс нужен локально: на macOS lightgbm и torch несут по своей копии libomp и в одном
процессе падают (segfault / OMP Error #15). scripts/ltr.py add-fp вызывает этот модуль подпроцессом.
--oof: у каждой молекулы — модель её фолда (crc32(metric_key) % 4), иначе среднее всех моделей.

  python -m casmi.fpnet_predict --models artifacts/fpnet/models --queries q.parquet --out logits.npz [--oof]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import fpnet


def predict_molecules(queries: pd.DataFrame, models, oof: bool = False, device: str = "cpu",
                      out: Path | None = None, partial: bool = False, name: str = "fpnet") -> dict[str, np.ndarray]:
    """{молекула → логиты}. На macOS — подпроцессом (конфликт libomp с lightgbm), иначе в этом процессе.
    out: куда сохранить логиты (npz); по умолчанию — временный файл.
    partial (только с oof): молекулы фолдов без модели пропускаются (предварительные замеры)."""
    if sys.platform != "darwin":
        from casmi.fpnet_model import Predictor
        pred = Predictor.load(models, device, name)
        if oof and partial:
            queries = queries[np.isin(fpnet.fold_of(queries["metric_key"]), list(pred.models))]
        folds = fpnet.fold_of(queries["metric_key"]).astype(np.int64) if oof else None
        logits = pred.molecule_logits(queries, folds)
        if out is not None:
            save_logits(out, logits)
        return logits
    with tempfile.TemporaryDirectory() as tmp:
        qp, op = Path(tmp) / "q.parquet", Path(out) if out is not None else Path(tmp) / "logits.npz"
        queries.to_parquet(qp)
        cmd = [sys.executable, "-m", "casmi.fpnet_predict", "--models", str(models), "--queries", str(qp),
               "--out", str(op), "--device", device, "--name", name] + (["--oof"] if oof else []) + \
            (["--partial"] if partial else [])
        subprocess.run(cmd, check=True)
        return load_logits(op)


def save_logits(path, logits: dict[str, np.ndarray]) -> None:
    mols = np.array(list(logits), dtype=object)
    np.savez(path, mol=mols.astype(str), logits=np.stack([logits[m] for m in mols]).astype(np.float32))


def load_logits(path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return dict(zip(z["mol"].tolist(), z["logits"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oof", action="store_true")
    ap.add_argument("--partial", action="store_true", help="с --oof: пропустить молекулы фолдов без модели")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="fpnet", help="префикс файлов моделей: <name>_f<k>.pt")
    args = ap.parse_args()
    from casmi.fpnet_model import Predictor
    t0 = time.time()
    pred = Predictor.load(args.models, args.device, args.name)
    q = pd.read_parquet(args.queries)
    if args.oof and args.partial:
        q = q[np.isin(fpnet.fold_of(q["metric_key"]), list(pred.models))]
    folds = fpnet.fold_of(q["metric_key"]).astype(np.int64) if args.oof else None
    if folds is not None:
        missing = set(np.unique(folds)) - set(pred.models)
        assert not missing, f"нет моделей для фолдов {missing}"
    logits = pred.molecule_logits(q, folds)
    save_logits(args.out, logits)
    print(f"fpnet_predict: {len(q)} спектров, {len(logits)} молекул, модели {sorted(pred.models)}, "
          f"{'OOF' if args.oof else 'ансамбль'}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
