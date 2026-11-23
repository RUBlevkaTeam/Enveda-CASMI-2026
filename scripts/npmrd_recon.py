"""Разведка NP-MRD как источника структур вне наших баз природных соединений (EXPERIMENTS §176).

  .venv/bin/python scripts/npmrd_recon.py

NP-MRD (np-mrd.org/downloads, выпуск 2025-08-01, 7 файлов smiles_*.csv.gz в /mnt/raid/ashot/gen/ext/npmrd): первый блок InChIKey
каждой структуры → /mnt/raid/ashot/gen/ext/npmrd/npmrd_keys.parquet. Сравнение с COCONUT (csv 11.2026) + таблицей NP dmitriigluzdov,
со структурами train и с ответами псевдотестов (сколько ответов, которых нет в наших базах, есть в NP-MRD).
"""
import glob
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
D = Path("/mnt/raid/ashot/gen/ext/npmrd")


def k14(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None, None
        from rdkit.Chem.Descriptors import ExactMolWt
        return Chem.MolToInchiKey(m)[:14], float(ExactMolWt(m))
    except Exception:  # noqa: BLE001
        return None, None


def main():
    out = D / "npmrd_keys.parquet"
    if not out.exists():
        t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(D / "smiles_*.csv.gz")))], ignore_index=True)
        with Pool(12) as p:
            r = p.map(k14, t.SMILES.astype(str).tolist(), chunksize=500)
        t["key14"], t["mass"] = [x[0] for x in r], [x[1] for x in r]
        t.to_parquet(out)
    t = pd.read_parquet(out)
    keys = set(t.key14.dropna())
    nat = set(pd.read_csv("/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv", usecols=["standard_inchi_key"]).standard_inchi_key.dropna().str[:14])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "scorer_key"])
    nat |= set(n.ik14.dropna()) | set(n.scorer_key.dropna())
    import pyarrow.parquet as pq
    tr = set(pq.read_table(ROOT / "data/train.parquet", columns=["inchikey14"]).to_pandas().inchikey14.dropna().unique())
    new = keys - nat
    print(f"NP-MRD: записей {len(t)}, разобрано {int(t.key14.notna().sum())}, уникальных структур {len(keys)} | наши базы природных (COCONUT + таблица NP): {len(nat)}")
    print(f"  общих {len(keys & nat)} | только в NP-MRD {len(new)} ({100 * len(new) / len(keys):.0f}%) | из них в train {len(new & tr)}")
    m = t.dropna(subset=["key14"]).drop_duplicates("key14").set_index("key14").mass
    q = m.reindex(sorted(new))
    print("  массы структур только в NP-MRD (квартили):", q.quantile([.1, .25, .5, .75, .9]).round(0).tolist(), "| легче 470 Да:", f"{100 * (q < 470).mean():.0f}%")
    import pseudo2_profile as P
    from rdkit import Chem
    for which, files in (("R1h", "artifacts/pseudo_h/answers.csv"), ("R1k", "artifacts/pseudo_k/answers.csv"), ("R1t", "artifacts/pseudo_e180/answers.csv"),
                         ("R1n", "artifacts/pseudo/answers.csv"), ("R1l", "artifacts/pseudo_light/answers.csv")):
        a = pd.read_csv(ROOT / files)
        ak = a.smiles.map(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] if Chem.MolFromSmiles(s) is not None else None)
        innat, inmrd = ak.isin(nat), ak.isin(keys)
        print(f"  {which}: ответов {len(a)} | в наших базах природных {int(innat.sum())} | вне их {int((~innat).sum())}, из них в NP-MRD {int((~innat & inmrd).sum())} | всего в NP-MRD {int(inmrd.sum())}")


if __name__ == "__main__":
    main()
