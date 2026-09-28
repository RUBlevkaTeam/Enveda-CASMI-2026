"""Чтение данных соревнования.

train.parquet целиком в память не помещается (~18 ГБ после распаковки), поэтому читаем
по row group'ам и только нужные колонки. Списки пиков достаём из Arrow как плоские
массивы + смещения, без создания объекта на каждую строку.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Имена колонок (сверены со схемой train/test 2026-09-28)
C_LIB = "ingest_lib"
C_SMILES = "normalized_smiles"
C_KEY = "inchikey"
C_IK14 = "inchikey14"
C_FORMULA = "molecular_formula"
C_ION = "ionization_mode"
C_INSTR = "instrument_type"
C_ADDUCT = "adduct"
C_PMZ = "precursor_mz"
C_MZ = "ms2_mzs"
C_INT = "ms2_normalized_intensities"
C_CE = "collision_energy_orig"
C_MOL = "molecule_id"
C_SPEC = "spectrum_id"

TRAIN_META_COLS = [C_IK14, C_SMILES, C_FORMULA, C_LIB, C_ION, C_INSTR, C_ADDUCT, C_PMZ, C_CE]


def iter_row_groups(path: str | Path, columns: list[str],
                    row_groups: list[int] | None = None) -> Iterator[tuple[int, pa.Table]]:
    pf = pq.ParquetFile(path)
    for rg in (range(pf.num_row_groups) if row_groups is None else row_groups):
        yield rg, pf.read_row_group(rg, columns=columns)


def num_row_groups(path: str | Path) -> int:
    return pq.ParquetFile(path).num_row_groups


def list_column(table: pa.Table, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Колонка list<double> → (offsets[n+1], values) без копирования по строкам."""
    arr = table.column(name).combine_chunks()
    if arr.null_count:
        raise ValueError(f"{name}: {arr.null_count} null-списков")
    offsets = arr.offsets.to_numpy().astype(np.int64)
    values = arr.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    # values у среза ListArray может начинаться не с нуля
    return offsets - offsets[0], values[offsets[0]:offsets[-1]]


def read_test(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_rows(path: str | Path, row_ids: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Строки train по глобальным номерам (в порядке файла); индекс = row_id."""
    row_ids = np.sort(np.asarray(row_ids, dtype=np.int64))
    pf = pq.ParquetFile(path)
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    parts = []
    for rg in range(pf.num_row_groups):
        sel = row_ids[(row_ids >= starts[rg]) & (row_ids < starts[rg + 1])]
        if len(sel) == 0:
            continue
        t = pf.read_row_group(rg, columns=columns).take(pa.array(sel - starts[rg]))
        df = t.to_pandas()
        df.index = sel
        parts.append(df)
    out = pd.concat(parts) if parts else pd.DataFrame(columns=columns)
    out.index.name = "row_id"
    return out
