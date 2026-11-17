"""Спектры атласа ICEBERG по одной структуре (EXPERIMENTS §117, §124): запас для слоя с заменой лидера на Kaggle.

  .venv/bin/python scripts/atlas_np_fetch.py [--adduct "[M+H]+"] [--limit N] [--train-first] [--coconut] [--max-mass 700]

Запущен 16.11 по «Запускай» пользователя; с 17.11 — `--train-first --coconut --max-mass 700` (согласие пользователя 17.11):
  1) NP-структуры train (≈ 12 тыс.) — впереди очереди;
  2) остаток таблицы NP вне train (по убыванию числа организмов) вперемешку с COCONUT вне таблицы NP и train (303 тыс., §124);
  3) структуры от --max-mass Да в пп. 2 не входят — их спектры приходят файлами по формулам (scripts/atlas_formula_fetch.py).
Таблица NP — natural_products.parquet (dmitriigluzdov/casmi26-natural-product-knowledge-table). Запросы по одному с паузой,
429 → Retry-After; кэш общий с atlas_r1h.py (/mnt/raid/ashot/gen/ext/iceberg_atlas/q), повторный запуск продолжает с места остановки.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402

NP = "/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet"
COCO_CSV = "/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv"
COCO_Q = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas/coconut_queue.parquet")


def coconut_queue():
    """COCONUT вне таблицы NP и вне train, масса 100–1200: key14, smiles, mass, formula, org; сначала структуры с организмом."""
    if COCO_Q.exists():
        return pd.read_parquet(COCO_Q)
    import pyarrow.dataset as ds

    c = pd.read_csv(COCO_CSV, usecols=["standard_inchi_key", "canonical_smiles", "exact_molecular_weight", "molecular_formula", "organisms", "annotation_level"], low_memory=False)
    c = c[c.standard_inchi_key.notna() & c.canonical_smiles.notna() & c.exact_molecular_weight.between(100, 1200)]
    c = c.assign(key14=c.standard_inchi_key.str[:14], org=c.organisms.notna())
    n = set(pd.read_parquet(NP, columns=["ik14"]).ik14)
    train = set(ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14"]).column(0).unique().to_pylist())
    c = c[~c.key14.isin(n) & ~c.key14.isin(train)].sort_values(["org", "annotation_level"], ascending=False).drop_duplicates("key14")
    c = c.rename(columns={"canonical_smiles": "smiles", "exact_molecular_weight": "mass", "molecular_formula": "formula"})[["key14", "smiles", "mass", "formula", "org"]]
    c.reset_index(drop=True).to_parquet(COCO_Q)
    return c


def interleave(a, b):
    """Две очереди в одну так, чтобы обе закончились одновременно."""
    out, ia, ib = [], 0, 0
    while ia < len(a) or ib < len(b):
        if ib >= len(b) or (ia < len(a) and ia * len(b) <= ib * len(a)):
            out.append(a[ia])
            ia += 1
        else:
            out.append(b[ib])
            ib += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adduct", default="[M+H]+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-first", action="store_true")
    ap.add_argument("--coconut", action="store_true")
    ap.add_argument("--max-mass", type=float, default=1200.0)
    a = ap.parse_args()
    n = pd.read_parquet(NP, columns=["scorer_key", "smiles", "in_casmi_train", "n_organisms", "mono_mass"])
    n = n[n.mono_mass.between(100, 1200)].sort_values("n_organisms", ascending=False).drop_duplicates("scorer_key")
    todo = lambda xs: [s for s in xs if not A.path(s, a.adduct).exists()]  # noqa: E731
    head = todo(n.smiles[n.in_casmi_train]) if a.train_first else []
    rest = todo(n.smiles[~n.in_casmi_train & (n.mono_mass < a.max_mass)])
    coco = []
    if a.coconut:
        c = coconut_queue()
        coco = todo(c.smiles[c.mass < a.max_mass])
    queue = head + interleave(rest, coco)
    if a.limit:
        queue = queue[:a.limit]
    A.Q.mkdir(parents=True, exist_ok=True)
    cnt, t0, fails = {}, time.time(), 0
    print(f"осталось структур {len(queue)}: NP из train {len(head)}, остаток NP {len(rest)}, COCONUT {len(coco)}; аддукт {a.adduct}, масса < {a.max_mass:g}", flush=True)
    for i, s in enumerate(queue):
        r = A.fetch_one(s, a.adduct).split()[0]
        cnt[r] = cnt.get(r, 0) + 1
        fails = fails + 1 if r == "error" else 0
        if fails >= 20:      # сервер недоступен: не долбим, ждём полчаса
            print("20 ошибок подряд, пауза 30 мин", flush=True)
            time.sleep(1800)
            fails = 0
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(queue)} {cnt} {time.time() - t0:.0f} с", flush=True)
    print("ГОТОВО", len(queue), cnt, flush=True)


if __name__ == "__main__":
    main()
