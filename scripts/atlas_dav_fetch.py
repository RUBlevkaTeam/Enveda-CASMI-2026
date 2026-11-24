"""Загрузка формул атласа ICEBERG из /dav/public/h_plus (согласие пользователя 24.11, до 100 ГБ; EXPERIMENTS §196).

  .venv/bin/python -u scripts/atlas_dav_fetch.py [--gb 100]

Список — dav_index_top.parquet (нужные формулы таблицы NP и COCONUT), порядок: больше природных структур на мегабайт, легче 700 Да (первая редакция начинала с триацилглицеридов; сервер отдаёт 0.25–0.4 МБ/с). По одному файлу, пауза 1 с, curl без
перенаправлений, вход через ~/.netrc-iceberg (файл не читается этим скриптом). Только /dav/public/h_plus. Сырой MGF → dav_raw/, сжатие как atlas_formula_fetch.compact
(150 пиков, √, норма 1) в процессах → fz_dav/<формула>.npz, сырой файл после успешного сжатия удаляется. Повторный запуск пропускает готовое.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from atlas_dav_index import parse  # noqa: E402
from atlas_formula_fetch import compact  # noqa: E402

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
RAW, OUT = AT / "dav_raw", AT / "fz_dav"
BASE = "https://iceberg-ms.mit.edu/dav/public/h_plus"


def folder(f):
    p = parse(f)
    n = lambda e: f"{e}{p[e] if p[e] > 1 else ''}"  # noqa: E731
    return f"{n('C')}/" + (f"{n('O')}/" if "O" in p else "") + f"{n('H')}/"


def pack(args):
    raw, out, f = args
    keys, off, mz, w = compact(raw)
    if not len(keys):
        return f, 0
    tmp = out + ".part.npz"
    np.savez_compressed(tmp, keys=keys, off=off, mz=mz.astype(np.float32), w=w.astype(np.float16))
    os.replace(tmp, out)
    os.remove(raw)
    return f, len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=100.0)
    a = ap.parse_args()
    RAW.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(AT / "dav_index_top.parquet")
    d = d[d.want & (d.mass < 700)].assign(r=lambda x: x.np_structures / (x.bytes / 1e6 + 1)).sort_values("r", ascending=False)      # легче 700 Да: у теста медиана 348, жиры C50 не нужны
    have = {p.stem for p in (AT / "fz_plus").glob("*.npz")}      # формулы ≥ 700 Да уже скачаны раньше
    d = d[~d.formula.isin(have)]
    d = d[d.bytes.cumsum() / 1e9 <= a.gb]
    print("формул", len(d), f"{d.bytes.sum() / 1e9:.1f} ГБ", flush=True)
    t0, done_b, n_ok, n_bad, fails = time.time(), 0, 0, 0, 0
    with Pool(4, maxtasksperchild=50) as pool:
        pend = []
        for i, r in enumerate(d.itertuples()):
            out = OUT / f"{r.formula}.npz"
            if out.exists():
                continue
            raw = RAW / f"{r.formula}.mgf"
            if shutil.disk_usage(AT).free < 100e9:
                print("мало места на диске, остановка", flush=True)
                break
            u = f"{BASE}/{folder(r.formula)}{r.formula}.mgf"
            code = subprocess.run(["curl", "-s", "-m", "3600", "--connect-timeout", "30", "--netrc-file", os.path.expanduser("~/.netrc-iceberg"), "-o", str(raw) + ".part", "-w", "%{http_code}", u],
                                  capture_output=True, text=True).stdout.strip()[-3:]
            size = os.path.getsize(str(raw) + ".part") if os.path.exists(str(raw) + ".part") else 0
            if code == "200" and size == r.bytes:
                os.replace(str(raw) + ".part", raw)
                pend.append(pool.apply_async(pack, ((str(raw), str(out), r.formula),)))
                done_b += size
                n_ok += 1
                fails = 0
            else:
                n_bad += 1
                fails += 1
                print(f"{i} {r.formula}: код {code}, размер {size} из {r.bytes}", flush=True)
                Path(str(raw) + ".part").unlink(missing_ok=True)
                if code in ("401", "403") or fails >= 8:
                    print("остановка: ответ сервера", code, flush=True)
                    break
                time.sleep(120 if code in ("429", "502", "503", "504", "000") else 5)
                continue
            while sum(not x.ready() for x in pend) > 12:
                time.sleep(1)
            for x in [x for x in pend if x.ready()]:
                try:
                    x.get()
                except Exception as e:  # noqa: BLE001
                    n_bad += 1
                    print("сжатие:", repr(e)[:200], flush=True)
                pend.remove(x)
            if n_ok % 100 == 0:
                print(f"{i + 1}/{len(d)} скачано {n_ok}, {done_b / 1e9:.1f} ГБ, ошибок {n_bad}, {done_b / 1e6 / (time.time() - t0):.1f} МБ/с", flush=True)
            time.sleep(1.0)
        for x in pend:
            try:
                x.get()
            except Exception as e:  # noqa: BLE001
                print("сжатие:", repr(e)[:200], flush=True)
    print("готово", n_ok, f"{done_b / 1e9:.1f} ГБ, ошибок", n_bad, "| файлов npz", len(list(OUT.glob("*.npz"))), f"{time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
