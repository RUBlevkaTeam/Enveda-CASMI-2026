"""Потолок выбора среди n первых новых кандидатов (EXPERIMENTS §191): где стоит верная структура после четырёх моделей; идеальный проверяющий.

  .venv/bin/python scripts/full_iso_bound.py
"""
import pandas as pd

r = pd.read_parquet("/mnt/raid/ashot/gen/full_iso/eval.parquet")
for s, x in list(r.groupby("set")) + [("ВСЕ", r)]:
    y = x[x.has]
    print(f"{s:4s} молекул без ответа {len(x)}: верная структура по сумме четырёх в первых 1 / 2 / 3 / 5 / 10 / 25: " + " / ".join(str(int((y['сумма 4'] <= k).sum())) for k in (1, 2, 3, 5, 10, 25))
          + " | по dreams: " + " / ".join(str(int((y.dreams <= k).sum())) for k in (1, 2, 3, 5, 10, 25)))
