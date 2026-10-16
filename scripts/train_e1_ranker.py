"""Ранкер E1-lite (WP7): LightGBM lambdarank на 94 признаках Engine.run по строкам scripts/sim_e1_rows.py.

Логика — casmi.e1.rank (тот же модуль запускает кернел ранкера из scripts/prepare_kaggle_e1sim.py --ranker: обучать
в образе ноутбука, чтобы строки моделей читала его LightGBM). Pickle — формат ranker_v4b.pkl (яч. 18 E006 берёт
RK['features'] и RK['boosters']):

  python scripts/train_e1_ranker.py train --rows '<выходы>/**/rows_s*_p*.parquet' --groups '<выходы>/**/groups_s*.parquet' \
      --out ranker_e1lite.pkl --rounds 500 --seeds 0 1 2 3 --folds 4       # + ranker_e1lite.pkl.json (CV, ориентиры)
  python scripts/train_e1_ranker.py check ranker_e1lite.pkl
"""
import sys

from casmi.e1.rank import main

if __name__ == "__main__":
    sys.exit(main())
