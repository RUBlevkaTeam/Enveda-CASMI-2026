"""Состав train.parquet (только агрегаты; ни строк спектров, ни структур в выводе).
  python scripts/data_audit.py [--train data/train.parquet] [--out /dev/shm/wk1/da/audit.json]
Читает только столбцы-строки и числовые (без списков пиков), поэтому помещается в память."""
import argparse, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLS = ["ingest_lib", "inchikey14", "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz",
        "precursor_error_ppm", "num_peaks", "base_peak_intensity", "collision_energy_orig_units"]


def q(s):
    return {k: round(float(v), 4) for k, v in zip(("p1", "p10", "p50", "p90", "p99"), np.nanquantile(s, [.01, .1, .5, .9, .99]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.parquet")
    ap.add_argument("--out", default="/dev/shm/wk1/da/audit.json")
    a = ap.parse_args()
    df = pq.read_table(a.train, columns=COLS).to_pandas()
    for c in ("ingest_lib", "ionization_mode", "instrument_type", "adduct", "collision_energy_orig_units"):
        df[c] = df[c].astype("category")
    out = dict(rows=len(df), structures=int(df.inchikey14.nunique()), formulas=int(df.molecular_formula.nunique()))
    vc = lambda s, n=40: {str(k): int(v) for k, v in s.value_counts().head(n).items()}
    out["ingest_lib"] = vc(df.ingest_lib, 60)
    out["ionization_mode"], out["instrument_type"], out["adduct"] = vc(df.ionization_mode), vc(df.instrument_type, 25), vc(df.adduct, 25)
    out["ce_units"] = vc(df.collision_energy_orig_units)
    out["num_peaks"], out["precursor_mz"], out["ppm_err"] = q(df.num_peaks), q(df.precursor_mz), q(df.precursor_error_ppm.abs())
    g = df.groupby("inchikey14", observed=True)
    spec_per = g.size()
    out["spectra_per_structure"] = q(spec_per.values)
    out["structures_with_1_spectrum"] = int((spec_per == 1).sum())
    lib_per_struct = g["ingest_lib"].nunique()
    out["libs_per_structure"] = {str(k): int(v) for k, v in lib_per_struct.value_counts().sort_index().items()}
    # по библиотекам: строки, структуры, структуры, которых нет ни в какой другой библиотеке, режим, медиана пиков и массы
    rows = []
    for lib, d in df.groupby("ingest_lib", observed=True):
        s = set(d.inchikey14)
        rows.append(dict(lib=str(lib), rows=len(d), structures=len(s), unique_only_here=int((lib_per_struct[list(s)] == 1).sum()),
                         pos_share=round(float((d.ionization_mode.astype(str).str.lower().str.startswith("p")).mean()), 3),
                         peaks_p50=float(d.num_peaks.median()), mz_p50=round(float(d.precursor_mz.median()), 1),
                         instr=str(d.instrument_type.astype(str).value_counts().index[0])))
    out["by_lib"] = sorted(rows, key=lambda r: -r["rows"])
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("rows", "structures", "formulas", "ionization_mode", "ce_units", "libs_per_structure")}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
