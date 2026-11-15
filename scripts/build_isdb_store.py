"""Компактное хранилище ISDB-LOTUS для слоя casmi.isdb (EXPERIMENTS §112).

  .venv/bin/python scripts/build_isdb_store.py [--dir /mnt/raid/ashot/gen/ext/isdb_lotus] [--top 80]

Вход — isdb_pos.mgf / isdb_neg.mgf (Zenodo 8287341, CC BY 4.0). Выход — isdb_store.npz: по режиму ключи (первый блок InChIKey),
смещения, m/z (float32) и sqrt-интенсивности с нормой 1 (float32), до top сильнейших пиков на структуру.
"""
import argparse
from pathlib import Path

import numpy as np


def parse(path, top):
    keys, off, mzs, ws = [], [0], [], []
    name, peaks = None, []
    with open(path, errors="replace") as f:
        for line in f:
            c = line[0]
            if c.isdigit():
                a, b = line.split()[:2]
                peaks.append((float(a), float(b)))
            elif line.startswith("BEGIN"):
                name, peaks = None, []
            elif line.startswith("NAME="):
                name = line[5:].strip()[:14]
            elif line.startswith("END") and name and peaks:
                p = np.array(peaks)
                if len(p) > top:
                    p = p[np.argsort(-p[:, 1])[:top]]
                p = p[np.argsort(p[:, 0])]
                w = np.sqrt(np.clip(p[:, 1], 0, None))
                w = w / max(np.linalg.norm(w), 1e-12)
                keys.append(name)
                mzs.append(p[:, 0].astype(np.float32))
                ws.append(w.astype(np.float32))
                off.append(off[-1] + len(p))
    return np.array(keys), np.array(off, np.int64), np.concatenate(mzs), np.concatenate(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/mnt/raid/ashot/gen/ext/isdb_lotus")
    ap.add_argument("--top", type=int, default=80)
    a = ap.parse_args()
    out = {}
    for m in ("pos", "neg"):
        k, o, mz, w = parse(Path(a.dir) / f"isdb_{m}.mgf", a.top)
        print(m, "структур", len(k), "уникальных ключей", len(set(k.tolist())), "пиков", len(mz), flush=True)
        out.update({f"{m}_keys": k, f"{m}_off": o, f"{m}_mz": mz, f"{m}_w": w})
    p = Path(a.dir) / "isdb_store.npz"
    np.savez_compressed(p, **out)
    print(p, round(p.stat().st_size / 1e6, 1), "МБ")


if __name__ == "__main__":
    main()
