"""Спектры атласа ICEBERG файлами по формулам для тяжёлых молекул (EXPERIMENTS §124): все изомеры PubChem формулы одним запросом.

  .venv/bin/python scripts/atlas_formula_fetch.py [--min-mass 700] [--max-mb 40] [--limit N]

Запущен по согласию пользователя 17.11. Формулы — таблица NP и COCONUT (scripts/atlas_np_fetch.coconut_queue), масса от --min-mass до
1200 Да, без зарядов, по убыванию числа наших структур; [M+H]+. Открытая выдача сайта `/download_mgf?formula=&adduct=` (статические
файлы, без NIST'23): по одному запросу, пауза 1 с, 429 → Retry-After; файлы больше --max-mb пропускаются по заголовку, без скачивания.
MGF → /mnt/raid/ashot/gen/ext/iceberg_atlas/h_plus/<формула>.mgf, сжатые спектры (как в хранилище: максимум по энергиям, 150 пиков,
sqrt, норма 1) → iceberg_atlas/fz_plus/<формула>.npz; их подбирает scripts/build_atlas_store.py. Повторный запуск продолжает.
"""
import argparse
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_np_fetch as F  # noqa: E402
import atlas_npx as X  # noqa: E402

FZ = X.AT / "fz_plus"


def compact(mgf, top=150):
    """MGF формулы → (keys, off, mz, w): по структуре максимум по энергиям после нормировки спектра, top пиков, sqrt, норма 1."""
    acc, key, peaks = {}, None, []
    with open(mgf, errors="replace") as f:
        for line in f:
            c = line[0]
            if c.isdigit():
                p = line.split()
                peaks.append((round(float(p[0]), 2), float(p[1])))
            elif line.startswith("BEGIN"):
                key, peaks = None, []
            elif line.startswith("INCHIKEY="):
                key = line[9:23]
            elif line.startswith("END") and key and peaks:
                mx = max(p[1] for p in peaks) or 1.0
                d = acc.setdefault(key, {})
                for m, v in peaks:
                    v /= mx
                    if v > d.get(m, 0.0):
                        d[m] = v
    keys, off, mzs, ws = [], [0], [], []
    for k in sorted(acc):
        d = acc[k]
        mz = np.array(sorted(d))
        w = np.array([d[m] for m in mz])
        keep = np.sort(np.argsort(-w)[:top])
        mz, w = mz[keep], np.sqrt(w[keep])
        keys.append(k)
        mzs.append(mz.astype(np.float32))
        ws.append((w / max(np.linalg.norm(w), 1e-12)).astype(np.float32))
        off.append(off[-1] + len(mz))
    return (np.array(keys, dtype="U14"), np.array(off, np.int64), np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
            np.concatenate(ws) if ws else np.zeros(0, np.float32))


def fetch(i, total, f, max_mb, ad="[M+H]+"):
    """Один файл формулы; размер известен из заголовка ответа — большие файлы пропускаются без скачивания."""
    out = X.AT / X.DIRS[ad] / f"{f}.mgf"
    skip = out.with_suffix(".skip")
    if out.exists() or skip.exists():
        return
    url = "https://iceberg-ms.mit.edu/download_mgf?" + urllib.parse.urlencode(dict(formula=f, adduct=ad))
    t0 = time.time()
    for attempt in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=600) as r:
                size = int(r.headers.get("Content-Length") or 0)
                if size > max_mb << 20:
                    skip.write_text(f"too big {size}")
                    print(f"{i + 1}/{total} {f} пропуск: {size / 1e6:.0f} МБ", flush=True)
                    break
                data = r.read()
            Path(str(out) + ".part").write_bytes(data)
            Path(str(out) + ".part").rename(out)
            print(f"{i + 1}/{total} {f} {len(data) / 1e6:.1f} МБ {time.time() - t0:.0f} с", flush=True)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:       # сервер просит подождать: ждём вдвое дольше, чем он сказал
                time.sleep(2 * int(e.headers.get("Retry-After", "30") or 30) + 30 * attempt)
                continue
            if e.code >= 500:       # сбой сервера (502/503/504): метку пропуска не ставим, формула остаётся на следующий запуск
                if attempt < 2:
                    time.sleep(60)
                    continue
                print(f"{i + 1}/{total} {f} ошибка: {e!r}", flush=True)
                return False
            skip.write_text(repr(e))
            print(f"{i + 1}/{total} {f} пропуск: {e!r}", flush=True)
            break
        except Exception as e:  # noqa: BLE001 — обрыв связи: повтор, после трёх попыток оставляем на следующий запуск
            if attempt >= 2:
                print(f"{i + 1}/{total} {f} ошибка: {e!r}", flush=True)
                return False
            time.sleep(30)
    time.sleep(1.0)
    return True


def formulas(min_mass):
    n = pd.read_parquet(F.NP, columns=["formula", "mono_mass"]).rename(columns={"mono_mass": "mass"})
    c = F.coconut_queue()[["formula", "mass"]]
    a = pd.concat([n, c])
    a = a[a.mass.between(min_mass, 1200) & a.formula.notna()]
    a = a[~a.formula.str.contains(r"[+\-.\[\]]")]
    return list(a.formula.value_counts().index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-mass", type=float, default=700.0)
    ap.add_argument("--max-mb", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    fs = formulas(a.min_mass)
    if a.limit:
        fs = fs[:a.limit]
    FZ.mkdir(parents=True, exist_ok=True)
    print("формул", len(fs), flush=True)
    n_struct, fails = 0, 0
    for i, f in enumerate(fs):
        out = FZ / f"{f}.npz"
        mgf = X.AT / X.DIRS["[M+H]+"] / f"{f}.mgf"
        if not out.exists():
            fails = fails + 1 if fetch(i, len(fs), f, a.max_mb) is False else 0
            if fails >= 20:      # сервер недоступен: не долбим, ждём полчаса
                print("20 ошибок подряд, пауза 30 мин", flush=True)
                time.sleep(1800)
                fails = 0
            if mgf.exists():
                k, off, mz, w = compact(mgf)
                np.savez(str(out) + ".part.npz", keys=k, off=off, mz=mz, w=w)
                Path(str(out) + ".part.npz").rename(out)
                n_struct += len(k)
        if (i + 1) % 500 == 0:
            print(f"== {i + 1}/{len(fs)} формул, новых структур {n_struct}", flush=True)
    print("ГОТОВО", len(fs), n_struct, flush=True)


if __name__ == "__main__":
    main()
