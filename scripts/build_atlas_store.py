"""Хранилище спектров атласа ICEBERG в формате casmi.isdb.Store из кэша запросов (EXPERIMENTS §117).

  .venv/bin/python scripts/build_atlas_store.py [--out /mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store.npz] [--sets np r1h r1t]

Источники пар (SMILES, аддукт): таблица NP (scripts/atlas_np_fetch.py, [M+H]+), кандидаты списков R1h и R1t (scripts/atlas_r1h.py).
Ключ — первый блок InChIKey из ответа сервера; спектр — максимум по энергиям, 150 пиков, sqrt, норма 1 (atlas_r1h.spectrum).
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402

MODES = {"[M+H]+": "pos", "[M-H]-": "neg"}


def pairs(sets):
    if "np" in sets:
        n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["smiles", "in_casmi_train"])
        for s in n.smiles:      # и структуры train (atlas_np_fetch.py --train-first, §124); без файла в кэше пара пропускается
            yield s, "[M+H]+"
    for name in ("r1h", "r1t"):
        if name in sets:
            A.SET = name
            js, *_ = A.jobs()
            for _, ads, lst in js:
                for ad in ads:
                    for s in lst:
                        yield s, ad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store.npz")
    ap.add_argument("--sets", nargs="+", default=["np", "r1h", "r1t"])
    a = ap.parse_args()
    acc = {m: {} for m in MODES.values()}
    n_files = n_ok = 0
    for s, ad in pairs(a.sets):
        p = A.path(s, ad)
        if not p.exists():
            continue
        n_files += 1
        rec = json.load(gzip.open(p, "rt"))
        if not rec.get("ok") or not rec.get("inchikey"):
            continue
        sp = A.spectrum(rec)
        if sp is None:
            continue
        acc[MODES[ad]].setdefault(rec["inchikey"][:14], sp)
        n_ok += 1
    out = {}
    for m, d in acc.items():
        keys = sorted(d)
        off = np.zeros(len(keys) + 1, np.int64)
        for i, k in enumerate(keys):
            off[i + 1] = off[i] + len(d[k][0])
        out[f"{m}_keys"] = np.array(keys, dtype="U14")
        out[f"{m}_off"] = off
        out[f"{m}_mz"] = np.concatenate([d[k][0] for k in keys]).astype(np.float32) if keys else np.zeros(0, np.float32)
        out[f"{m}_w"] = np.concatenate([d[k][1] for k in keys]).astype(np.float32) if keys else np.zeros(0, np.float32)
    np.savez_compressed(a.out, **out)
    print("файлов", n_files, "со спектром", n_ok, {m: len(d) for m, d in acc.items()}, "→", a.out, round(Path(a.out).stat().st_size / 1e6, 1), "МБ")


if __name__ == "__main__":
    main()
