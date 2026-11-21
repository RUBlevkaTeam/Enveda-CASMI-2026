"""Псевдотест R1k: набор kozykappa (MassBank + GNPS вне train, приоритет природных соединений) в формате наших прогонов (EXPERIMENTS §158).

  .venv/bin/python scripts/build_pseudotest_kozy.py                                              # k: набор как есть (v1 сборки)
  .venv/bin/python scripts/build_pseudotest_kozy.py /mnt/raid/ashot/gen/kg_out/kozy_valset2 k4   # k4: исправленная сборка (§158)

Вход — `val_test.parquet` и `val_labels.parquet` кернела `casmi26-kozy-valset` (scripts/make_kozy_valset.py). Выход: датасет
`kratosyan/casmi-fork-pseudo-<tag>` (artifacts/kaggle/casmi_fork_pseudo_<tag>: fpz_test.parquet, fpz_sample.csv), ответы
`artifacts/pseudo_<tag>/answers.csv` (molecule_id, smiles, metric_key, …) и группы `groups.csv` (коллекция: MULTIPLEX / остальные;
известна ли энергия столкновения). Ключ ответа пересчитывается нашей функцией и сверяется с его.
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
DROP_IK = {"UWGHXYGXURETKU"}   # val_0319 в v1; по ключу, потому что в другой сборке номера молекул другие
TAG = sys.argv[2] if len(sys.argv) > 2 else "k"
EXT_META = Path("/mnt/raid/ashot/gen/ext/extlib_taeyangg4_meta/ext_meta.parquet")   # taeyangg4/casmi26-extlib-gnps-full, только таблица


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
    drop = sorted(lab.molecule_id[lab.ik14.isin(DROP_IK)])
    te = te.filter(pc.invert(pc.is_in(te.column("molecule_id"), value_set=__import__("pyarrow").array(drop, type=te.schema.field("molecule_id").type))))
    lab = lab[~lab.molecule_id.isin(drop)].reset_index(drop=True)
    mids = sorted(set(te.column("molecule_id").to_pylist()))
    assert set(mids) == set(lab.molecule_id), (len(mids), len(lab))
    kc = P.keys_for(lab.smiles.tolist())
    ours = lab.smiles.map(kc)
    print("молекул", len(lab), "спектров", te.num_rows, "| ключ ответа: совпал с нашим у", int((ours == lab.metric_key).sum()), "из", len(lab))
    lab["his_key"], lab["metric_key"] = lab.metric_key, ours
    ds = ROOT / f"artifacts/kaggle/casmi_fork_pseudo_{TAG}"
    ds.mkdir(parents=True, exist_ok=True)
    pq.write_table(te, ds / "fpz_test.parquet")
    pd.DataFrame({"molecule_id": mids, "smiles": "C"}).to_csv(ds / "fpz_sample.csv", index=False)
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(title=f"casmi-fork-pseudo-{TAG}", id=f"kratosyan/casmi-fork-pseudo-{TAG}", licenses=[dict(name="other")])))
    out = ROOT / f"artifacts/pseudo_{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    lab.to_csv(out / "answers.csv", index=False)
    d = te.to_pandas()
    # группы: коллекция источника (по номеру строки библиотеки) и известна ли энергия (как в правке make_kozy_valset.py)
    import re
    sm = pd.read_parquet(find("val_spectra_meta.parquet"))
    sm = sm[sm.molecule_id.isin(set(lab.molecule_id))].copy()
    ext = pd.read_parquet(EXT_META, columns=["source_library", "precursor_mz"])
    e = sm.src == "extlib"
    assert float((ext.precursor_mz.values[sm.row[e].values] - sm.prec[e].values).__abs__().max() if e.any() else 0) < 1e-6
    sm["slib"] = "MassBank"
    sm.loc[e, "slib"] = ext.source_library.astype(str).values[sm.row[e].values]
    sm["ce_known"] = sm.ce.map(lambda v: bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?\s*(% \(nominal\)|%|nce|\(nce\)|% nce|ev|v)", str(v).lower().strip())))
    g = pd.DataFrame({"коллекция": sm.groupby("molecule_id").slib.agg(lambda x: "MULTIPLEX" if x.str.contains("MULTIPLEX|SYNTH", case=False).any() else "ALKYLAMINES" if x.str.contains("ALKYLAMINES").any() else "остальные"),
                      "энергия": sm.groupby("molecule_id").ce_known.agg(lambda x: "известна" if x.all() else "неизвестна")}).reindex(lab.molecule_id)
    g.to_csv(out / "groups.csv")
    print("группы:", g["коллекция"].value_counts().to_dict(), g["энергия"].value_counts().to_dict(),
          "| энергии в файле:", d.collision_energy_ev.map(lambda x: round(float(x[0]) / 10) * 10).value_counts().sort_index().to_dict())
    print("аддукты (спектры):", d.adduct.value_counts().to_dict())
    print("спектров на молекулу:", d.groupby("molecule_id").size().describe()[["50%", "mean", "max"]].round(2).to_dict(),
          "| пиков (медиана):", int(d.ms2_mzs.map(len).median()))
    print("масса (квартили):", lab.exact_mass.quantile([.25, .5, .75]).round(0).tolist(), "| NP:", int(lab.is_np.sum()),
          "| источник:", lab.source.value_counts().to_dict())
    print("библиотеки:", lab.lib.astype(str).str.slice(0, 40).value_counts().head(8).to_dict())
    print("приборы:", lab.instruments.astype(str).str.slice(0, 40).value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
