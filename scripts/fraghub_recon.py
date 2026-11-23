"""Разведка FragHub (Zenodo 18888110, выпуск 2026-03-06, CC BY 4.0; только экспериментальные LC-MS2) как источника спектров для
оверлея внешней библиотеки (EXPERIMENTS §188). Отправок не тратит, чужой код не запускается — читаются только CSV.

  .venv/bin/python -I scripts/fraghub_recon.py

Поток по CSV внутри zip: для каждой строки — первый блок InChIKey, файл-источник, аддукт, признаки «предсказан» и «NIST» (подстрока в
FILENAME / NAME / COMMENT / SPECTRUMID / INSTRUMENT). Итог: сколько структур вне train и вне нынешней внешней библиотеки базы
(ext_meta), по источникам; сколько из них в таблице NP / COCONUT; есть ли номера CCMSLIB строк GNPS-NIST14 из ext_meta.
"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/raid/ashot/casmi/Enveda-CASMI-2026")
D = Path("/mnt/raid/ashot/gen/ext/fraghub")
COLS = ["FILENAME", "PREDICTED", "SPECTRUMID", "NAME", "PRECURSORMZ", "PRECURSORTYPE", "INSTRUMENTTYPE", "INSTRUMENT", "INCHIKEY", "SMILES", "COLLISIONENERGY", "COMMENT", "NUM PEAKS"]


def collect():
    out = D / "fraghub_meta.parquet"
    if out.exists():
        return pd.read_parquet(out)
    parts = []
    for f in ("POS_LC_Mars2026_csv.zip", "NEG_LC_Mars2026_csv.zip"):
        z = zipfile.ZipFile(D / f)
        with z.open(z.namelist()[0]) as h:
            for i, c in enumerate(pd.read_csv(h, sep="\t", usecols=COLS, dtype=str, chunksize=50000, on_bad_lines="skip", quoting=3)):
                txt = c.FILENAME.fillna("") + " " + c.NAME.fillna("") + " " + c.COMMENT.fillna("") + " " + c.SPECTRUMID.fillna("") + " " + c.INSTRUMENT.fillna("")
                c["nist"] = txt.str.contains("NIST", case=False)
                c["key14"] = c.INCHIKEY.fillna("").str[:14]
                c["pol"] = f[:3]
                parts.append(c.drop(columns=["COMMENT", "INCHIKEY", "NAME"]))
                if i % 10 == 0:
                    print(f, i * 50000, flush=True)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(out)
    return d


def main():
    d = collect()
    print("строк", len(d), "| предсказанных", d.PREDICTED.astype(str).str.lower().eq("true").sum(), "| с NIST в полях", int(d.nist.sum()), "| без ключа", int((d.key14.str.len() != 14).sum()))
    print(d.groupby("FILENAME").agg(строк=("key14", "size"), структур=("key14", "nunique"), NIST=("nist", "sum")).sort_values("строк", ascending=False).to_string())
    import pyarrow.parquet as pq
    train = set(str(x) for x in pq.ParquetFile(ROOT / "data/train.parquet").read(columns=["inchikey14"]).column(0).unique().to_pylist())
    ext = pd.read_parquet("/mnt/raid/ashot/gen/ext/extlib_taeyangg4_meta/ext_meta.parquet")
    ek = set(ext.inchikey14.astype(str))
    nist_ids = set(ext.source_id[ext.source_library.astype(str).str.contains("NIST", case=False)].astype(str))
    print("строк GNPS-NIST14 из ext_meta с тем же CCMSLIB в FragHub:", int(d.SPECTRUMID.astype(str).isin(nist_ids).sum()), "из", len(nist_ids))
    ok = d[(d.key14.str.len() == 14) & ~d.nist & ~d.PREDICTED.astype(str).str.lower().eq("true")]
    keys = set(ok.key14)
    new = keys - train - ek
    print(f"структур {len(keys)}; в train {len(keys & train)}; вне train {len(keys - train)}; вне train и вне ext_meta (ключей {len(ek)}): {len(new)}")
    n = ok[ok.key14.isin(new)]
    np_ = set(pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14"]).ik14.astype(str))
    print("из новых в таблице NP:", len(new & np_))
    print(n.groupby("FILENAME").agg(строк=("key14", "size"), структур=("key14", "nunique")).to_string())
    print(n.PRECURSORTYPE.value_counts().head(8).to_dict())
    n.to_parquet(D / "fraghub_new.parquet")


if __name__ == "__main__":
    main()
