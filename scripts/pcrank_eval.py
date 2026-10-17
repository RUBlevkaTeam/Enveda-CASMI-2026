"""pcrank: PubChem-кандидаты через ранкер E1-lite — обёртка над casmi.e1.pcrank (аргументы — как у модуля;
docs/pcrank-plan.md). Шарды симуляции идут на Kaggle (scripts/prepare_kaggle_pcrank.py); оценку можно сделать локально
по скачанным записям — они маленькие (pcrank_groups_s*.parquet). Записи разных прогонов (dev-кернел, другой сид) вместе
не читаются — у них разный рецепт (plan) и совпадающие gid:

  python scripts/pcrank_eval.py eval --groups 'out/casmi-pcrank-s*/pcrank_groups_s*.parquet' --out pcrank_report.json \
      --md pcrank_report.md
  python scripts/pcrank_eval.py shift --rows 'out/casmi-pcrank-s*/pcrank_rows_s*_p*.parquet' --out pcrank_shift.json
  python scripts/pcrank_eval.py train-ranker --rows '<e1sim>/rows_s*_p*.parquet' --groups '<e1sim>/groups_s*.parquet' \
      --cv-fold 0 --out ranker_pcrank_cv0.pkl
  python scripts/pcrank_eval.py run --work /tmp/e1sim --train train.parquet --bank H/holdout_H.pt --split e1_split.parquet \
      --ranker ranker_pcrank_cv0.pkl --cv-fold 0 --pc-dir <pc_*.npy> --pop-dir <pc_lsid.npy> --pool-pop-dir <pool_lsid.npy> \
      --out out --shard 0 --n-shards 4 [--n-sc 25 --n-j1 50 --parity-min 0.95]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.e1.pcrank import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
