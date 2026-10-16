"""Строки ранкера E1-lite (WP7): симуляция запросов как в тесте на перенесённом Engine 1 с банком H.

Логика — casmi.e1.sim (тот же модуль запускают кернелы-шарды из scripts/prepare_kaggle_e1sim.py). Данным нужны
train.parquet, датасет ahmedberatozer/casmi26-v2-pool и выход кернела casmi-e1fpnet-hs0 (H/holdout_H.pt,
e1_split.parquet) — только на Kaggle:

  python scripts/sim_e1_rows.py prepare --train <train.parquet> --pool <casmi26-v2-pool> --work /tmp/e1sim
  python scripts/sim_e1_rows.py run --work /tmp/e1sim --train <train.parquet> --bank <hs0>/H/holdout_H.pt \
      --split <hs0>/e1_split.parquet --exclude-keys pseudo_keys.txt --shard 0 --n-shards 8 --n-queries 2500 \
      --hours 10.5 --out /kaggle/working          # → rows_s0_p*.parquet, groups_s0.parquet, sim_s0.json
  python scripts/sim_e1_rows.py run … --dry-run   # только вселенная и план (plan_s0.parquet)
"""
import sys

from casmi.e1.sim import main

if __name__ == "__main__":
    sys.exit(main())
