"""Спектры атласа ICEBERG для таблицы природных соединений форка (EXPERIMENTS §117): запас для слоя с заменой лидера на Kaggle.

  .venv/bin/python scripts/atlas_np_fetch.py [--adduct "[M+H]+"] [--limit N] [--train-first]

Запущен 16.11 по «Запускай» пользователя; с 17.11 — с --train-first (NP-структуры train, ≈ 12 тыс., впереди очереди; согласие пользователя 17.11).
Структуры — natural_products.parquet (dmitriigluzdov/casmi26-natural-product-knowledge-table), без структур train (у них есть
библиотечные спектры), по убыванию числа организмов. Запросы по одному с паузой, 429 → Retry-After; кэш общий с atlas_r1h.py
(/mnt/raid/ashot/gen/ext/iceberg_atlas/q), повторный запуск продолжает с места остановки. ≈ 2.4 с на запрос, 142 тыс. структур ≈ 4 суток.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adduct", default="[M+H]+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-first", action="store_true")
    a = ap.parse_args()
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["scorer_key", "smiles", "in_casmi_train", "n_organisms", "mono_mass"])
    n = n[n.mono_mass.between(100, 1200)].sort_values("n_organisms", ascending=False).drop_duplicates("scorer_key")
    # --train-first: NP-структуры train впереди очереди (§124: на псевдотестах слой срабатывает там, где скор есть и у лидера из train)
    n = pd.concat([n[n.in_casmi_train], n[~n.in_casmi_train]]) if a.train_first else n[~n.in_casmi_train]
    if a.limit:
        n = n.head(a.limit)
    A.Q.mkdir(parents=True, exist_ok=True)
    cnt, t0, fails = {}, time.time(), 0
    print("структур", len(n), "аддукт", a.adduct, flush=True)
    for i, s in enumerate(n.smiles):
        r = A.fetch_one(s, a.adduct).split()[0]
        cnt[r] = cnt.get(r, 0) + 1
        fails = fails + 1 if r == "error" else 0
        if fails >= 20:      # сервер недоступен: не долбим, ждём полчаса
            print("20 ошибок подряд, пауза 30 мин", flush=True)
            time.sleep(1800)
            fails = 0
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(n)} {cnt} {time.time() - t0:.0f} с", flush=True)
    print("ГОТОВО", len(n), cnt, flush=True)


if __name__ == "__main__":
    main()
