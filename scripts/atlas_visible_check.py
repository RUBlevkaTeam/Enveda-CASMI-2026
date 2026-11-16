"""Какая доля структур Enveda закрыта в атласе ICEBERG как NIST'23 (EXPERIMENTS §116): 400 структур видимого теста, [M+H]+.

  .venv/bin/python scripts/atlas_visible_check.py

Диагностика применимости атласа к тесту, а не признак решения: ответы сервера 200 (спектр есть), 403 (структура NIST'23, закрыта),
404 (структуры нет в атласе, то есть нет в PubChem на момент сборки атласа). Запросы по одному, кэш общий с atlas_r1h.py.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402


def main():
    keys = set(pd.read_csv(ROOT / "artifacts/visible_test_keys.csv").key)
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14", "normalized_smiles"], filter=pc.field("inchikey14").isin(list(keys))).to_pandas()
    smi = t.drop_duplicates("inchikey14").set_index("inchikey14").normalized_smiles.to_dict()
    cnt = {}
    for i, k in enumerate(sorted(smi)):
        r = A.fetch_one(smi[k], "[M+H]+")
        if r == "cache":
            import gzip, json
            d = json.load(gzip.open(A.path(smi[k], "[M+H]+"), "rt"))
            r = "ok" if d["ok"] else ("nist" if d.get("nist") else f"http {d.get('code')}")
        cnt[r.split()[0] if r.startswith("error") else r] = cnt.get(r.split()[0] if r.startswith("error") else r, 0) + 1
        if (i + 1) % 50 == 0:
            print(i + 1, cnt, flush=True)
    print("ИТОГ", len(smi), cnt, flush=True)


if __name__ == "__main__":
    main()
