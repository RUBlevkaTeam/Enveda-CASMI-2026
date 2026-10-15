"""Обучение FPNet Engine 1 / PubChem-канала (10 226 бит, архитектура ahmedberatozer) нашим циклом — WP6.

Логика — casmi.e1.train (тот же модуль запускает Kaggle-кернел из scripts/prepare_kaggle_e1fpnet.py).
Данным нужны train.parquet и датасет ahmedberatozer/casmi26-v2-pool (pool_fp.npy 909 МБ) — только на Kaggle:

  python scripts/train_e1_fpnet.py prepare --train <train.parquet> --pool <casmi26-v2-pool> --work /tmp/e1work
  python scripts/train_e1_fpnet.py fit --work /tmp/e1work --name H  --out /kaggle/working/H  --device cuda:0 \
      --exclude-keys <ключи сплитов>                                       # → H/holdout_H.pt
  python scripts/train_e1_fpnet.py fit --work /tmp/e1work --name S0 --out /kaggle/working/S0 --device cuda:1   # → fpnet_S0.pt
  python scripts/train_e1_fpnet.py check --strict /kaggle/working/S0/fpnet_S0.pt
  python scripts/train_e1_fpnet.py parity --test pseudo_test.parquet --answers answers.csv --pool /tmp/e1work \
      --bank S0=/kaggle/working/S0/fpnet_S0.pt --bank full1=<fpnet_full1.pt> --gate S0=full1   # критерий WP6
"""
import sys

from casmi.e1.train import main

if __name__ == "__main__":
    sys.exit(main())
