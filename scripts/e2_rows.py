"""Строки ранкеров Engine 2 на наших holdout-FPNet (WP8b): CLI над casmi.e2rows (рецепт, форматы — в его докстринге).

  # шард: вселенная фолда моделей → запросы классов 1/2 → части e2rows_s<k>_p*.npz + e2rows_s<k>.json
  python scripts/e2_rows.py run --train …/train.parquet --pvfp <выход casmi-pvfp-data>/pvfp --engine-dir <eng> \
      --models fp_single_ours_h0.pt fp_merged_ours_h0.pt --out <каталог> --shard 0 --n-shards 3 --n-queries 1200
  python scripts/e2_rows.py run … --no-fp --folds 0 1 2 3          # только nofp-строки (без моделей)
  # класс 1 enveda-запросов «вся enveda-180 группы» (A/B): --enveda-class1 lib; данные моделей ≠ info.json: --allow-data-mismatch
  # сборка: rank_train_ours.npz (≤ --pv-max-rows строк), e2_pair_rows_ours.npz, sim_rank_rows_nofp_ours.npz (+ CV)
  python scripts/e2_rows.py merge --parts '<каталог>/**/e2rows_s*_p*.npz' --out <каталог> --engine-dir <eng> --cv 3 \
      --fit-timing
  python scripts/e2_rows.py check <каталог>
Каталог движка (pv.py, pv_fp.py, casmi_engine.py) — ячейка ENG_FILES ноутбука E006:
  python -c "from casmi import e2rows as R; R.write_engine('eng', R.engine_sources('<E006>.ipynb'))"
Kaggle: scripts/prepare_kaggle_e2rows.py (шарды casmi-e2rows-s<k>, сборка casmi-e2rows).
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from casmi import e2rows
except ImportError:          # запуск из клона без установленного пакета
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from casmi import e2rows

if __name__ == "__main__":
    e2rows.main(sys.argv[1:])
