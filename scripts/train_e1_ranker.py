"""Ранкер E1-lite (WP7): LightGBM lambdarank на 94 признаках Engine.run по строкам scripts/sim_e1_rows.py.

Логика — casmi.e1.rank (тот же модуль запускает кернел ранкера из scripts/prepare_kaggle_e1sim.py --ranker и кернел
перебора --ranker-sweep: обучать в образе ноутбука, чтобы строки моделей читала его LightGBM). Pickle — формат
ranker_v4b.pkl (яч. 18 E006 берёт RK['features'] и RK['boosters']):

  python scripts/train_e1_ranker.py train --rows '<выходы>/**/rows_s*_p*.parquet' --groups '<выходы>/**/groups_s*.parquet' \
      --out ranker_e1lite.pkl --rounds 500 --seeds 0 1 2 3 --folds 4       # + ranker_e1lite.pkl.json (CV, ориентиры)
  # гиперпараметры поверх DEFAULT_PARAMS (без флагов — как раньше: 63 листа, min_data_in_leaf 40, темп 0.03):
  python scripts/train_e1_ranker.py train ... --num-leaves 127 --min-data-in-leaf 200 --learning-rate 0.05 --rounds 1000
  # перебор: CV на тех же фолдах по сетке (по умолчанию 12 конфигов), выбор по классам 1+2 в режиме np (ничья — отставание
  # ≤ --tie-tol 0.0005 → проще; --tie-se — правило одной SE), финал на 4 сидах; '+3000' — точка только у лучшего по фазе 1
  python scripts/train_e1_ranker.py sweep --rows ... --groups ... --out ranker_e1lite_v2.pkl --report e1rank_sweep.json \
      [--ref-oof e1rank_oof.parquet] [--leaves 31 63 127 --min-data 50 200 --lr-rounds 0.05:500,1000,1500 0.03:1000,2000+3000]
  # лучшую точку перебора (report['best']['retrain']) — переобучить: train ... --num-leaves … --min-data-in-leaf … \
  #     --learning-rate … --rounds …
  python scripts/train_e1_ranker.py check ranker_e1lite.pkl
"""
import sys

from casmi.e1.rank import main

if __name__ == "__main__":
    sys.exit(main())
