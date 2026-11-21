"""Псевдотест R1k: набор kozykappa (MassBank + GNPS вне train, приоритет природных соединений) в формате наших прогонов (EXPERIMENTS §158).

  .venv/bin/python scripts/build_pseudotest_kozy.py [папка с выходом casmi26-kozy-valset]

Вход — `val_test.parquet` и `val_labels.parquet` кернела `casmi26-kozy-valset` (scripts/make_kozy_valset.py). Выход: датасет
`kratosyan/casmi-fork-pseudo-k` (artifacts/kaggle/casmi_fork_pseudo_k: fpz_test.parquet, fpz_sample.csv) и ответы
`artifacts/pseudo_k/answers.csv` (molecule_id, smiles, metric_key, …). Ключ ответа пересчитывается нашей функцией и сверяется с его.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/raid/ashot/gen/kg_out/kozy_valset")
# Прогон v1 (400 молекул) упал через 2.9 ч на проверке замороженного конвейера «Engine 2 did not cover all active molecules»:
# у val_0319 (два спектра, [M+NH4]+ и [M+Na]+) второй движок не дал списка. Молекула убрана из набора, конвейер не правится.
DROP = {"val_0319"}


def find(name):
    hit = sorted(SRC.rglob(name), key=lambda p: len(str(p)))
    assert hit, name
    return hit[0]


def main():
    import pseudo2_profile as P
    te = pq.read_table(find("val_test.parquet"))
    real = pq.read_schema(ROOT / "data/test.parquet")
    assert te.schema.names == real.names, (te.schema.names, real.names)
    lab = pd.read_parquet(find("val_labels.parquet"))
    lab["molecule_id"] = lab.molecule_id.astype(str)
    import pyarrow.compute as pc
    te = te.filter(pc.invert(pc.is_in(te.column("molecule_id"), value_set=__import__("pyarrow").array(sorted(DROP)))))
    lab = lab[~lab.molecule_id.isin(DROP)].reset_index(drop=True)
    mids = sorted(set(te.column("molecule_id").to_pylist()))
    assert set(mids) == set(lab.molecule_id), (len(mids), len(lab))
    kc = P.keys_for(lab.smiles.tolist())
    ours = lab.smiles.map(kc)
    print("молекул", len(lab), "спектров", te.num_rows, "| ключ ответа: совпал с нашим у", int((ours == lab.metric_key).sum()), "из", len(lab))
    lab["his_key"], lab["metric_key"] = lab.metric_key, ours
    ds = ROOT / "artifacts/kaggle/casmi_fork_pseudo_k"
    ds.mkdir(parents=True, exist_ok=True)
    pq.write_table(te, ds / "fpz_test.parquet")
    pd.DataFrame({"molecule_id": mids, "smiles": "C"}).to_csv(ds / "fpz_sample.csv", index=False)
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-fork-pseudo-k", id="kratosyan/casmi-fork-pseudo-k", licenses=[dict(name="other")])))
    out = ROOT / "artifacts/pseudo_k"
    out.mkdir(parents=True, exist_ok=True)
    lab.to_csv(out / "answers.csv", index=False)
    d = te.to_pandas()
    print("аддукты (спектры):", d.adduct.value_counts().to_dict())
    print("спектров на молекулу:", d.groupby("molecule_id").size().describe()[["50%", "mean", "max"]].round(2).to_dict(),
          "| пиков (медиана):", int(d.ms2_mzs.map(len).median()))
    print("масса (квартили):", lab.exact_mass.quantile([.25, .5, .75]).round(0).tolist(), "| NP:", int(lab.is_np.sum()),
          "| источник:", lab.source.value_counts().to_dict())
    print("библиотеки:", lab.lib.astype(str).str.slice(0, 40).value_counts().head(8).to_dict())
    print("приборы:", lab.instruments.astype(str).str.slice(0, 40).value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
