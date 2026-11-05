"""Light pseudotest (EXPERIMENTS §67): structures <= 500 Da out of train from MSnLib, MassBank and GNPS, for evaluation only.

Same output and filters as scripts/build_pseudotest.py (key of the metric, train check by InChIKey14 and by the metric key of
train structures of the same formula, instrument_type timsTOF, 4 spectra per molecule) plus: mass limit, one covalent unit, a
precursor that fits its adduct, no molecules of the first pseudotest, no GNPS-ALKYLAMINES (synthetic conjugates, not our population).
A structure takes its spectra from one source only, in the order MassBank, MSnLib, GNPS. Library files are parsed as data.

  python -I scripts/build_pseudotest_light.py --out <dir>
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_pseudotest as bp
from casmi.metric import metric_ik14

EXT = ROOT / "data" / "ext"
SHIFT = {"[M+H]+": 1.00728, "[M-H]-": -1.00728, "[M+Na]+": 22.98922, "[M+NH4]+": 18.03383, "[M+K]+": 38.96316, "[M+Cl]-": 34.96940,
         "[M+CH2O2-H]-": 44.99820}
ALIAS = {**bp.ADDUCTS, "[M+FA]-": "[M+CH2O2-H]-", "M+H": "[M+H]+", "M-H": "[M-H]-", "M+Na": "[M+Na]+", "M+NH4": "[M+NH4]+", "M+K": "[M+K]+",
         "M+Cl": "[M+Cl]-", "M+FA": "[M+CH2O2-H]-", "M+HCOO": "[M+CH2O2-H]-"}
SOURCE_ORDER = {"massbank": 0, "msnlib": 1, "gnps": 2}
MAX_MASS, PREC_TOL = 500.0, 0.02


def fits(mass: float, adduct: str, prec: float) -> bool:
    return abs(mass + SHIFT[adduct] - prec) <= PREC_TOL


def gnps_adduct(name: str) -> str | None:
    m = re.search(r"\b(M[+-][A-Za-z0-9]+)\s*$", name or "")
    return ALIAS.get(m.group(1)) if m else None


def read_massbank(min_peaks: int) -> list:
    out = []
    for r in bp.read_msp(EXT / "massbank_2026_03/MassBank_NISTformat.msp"):
        add = ALIAS.get(r.get("Precursor_type", ""))
        if r.get("Spectrum_type") == "MS2" and add and r.get("Instrument_type") in bp.HIGH_RES and len(r["peaks"]) >= min_peaks \
                and r.get("SMILES") and r.get("PrecursorMZ"):
            try:
                prec = float(r["PrecursorMZ"].split()[0])
            except ValueError:
                continue
            out.append(dict(source="massbank", db=r.get("DB#", ""), smiles=r["SMILES"], adduct=add, prec=prec, instr=r["Instrument_type"],
                            ce=r.get("Collision_energy", ""), peaks=r["peaks"]))
    return out


def read_msnlib(min_peaks: int) -> list:
    cols = ["identifier", "mzs", "intensities", "smiles", "precursor_mz", "adduct", "collision_energy", "quality_chimeric"]
    t = pd.read_parquet(EXT / "msnlib_23494858/msnlib_ms2.parquet", columns=cols)
    t = t[t.adduct.isin(ALIAS) & (t.quality_chimeric == "PASSED")]
    return [dict(source="msnlib", db=r.identifier, smiles=r.smiles, adduct=ALIAS[r.adduct], prec=float(r.precursor_mz), instr="Orbitrap", ce=str(r.collision_energy),
                 peaks=list(zip(map(float, r.mzs.split(",")), map(float, r.intensities.split(","))))) for r in t.itertuples()
            if r.mzs.count(",") + 1 >= min_peaks]


def read_gnps(min_peaks: int) -> list:
    out, r, peaks = [], {}, []
    with gzip.open(EXT / "gnps_2026_03/ALL_GNPS_NO_PROPOGATED.mgf.gz", "rt", errors="replace") as f:
        for ln in f:
            if ln.startswith("BEGIN IONS"):
                r, peaks = {}, []
            elif ln.startswith("END IONS"):
                add, lib = gnps_adduct(r.get("NAME", "")), r.get("ORGANISM", "")
                if add and r.get("SMILES") not in (None, "", "N/A") and "ALKYLAMINES" not in lib and len(peaks) >= min_peaks \
                        and re.search(r"orbitrap|tof|ft", r.get("SOURCE_INSTRUMENT", ""), re.I):
                    out.append(dict(source="gnps", db=r.get("SPECTRUMID", ""), smiles=r["SMILES"], adduct=add, prec=float(r.get("PEPMASS", "0").split()[0]),
                                    instr=r.get("SOURCE_INSTRUMENT", ""), ce="", peaks=peaks, lib=lib))
            elif ln[:1].isdigit():
                p = ln.split()
                if len(p) >= 2:
                    peaks.append((float(p[0]), float(p[1])))
            elif "=" in ln[:24]:
                k, _, v = ln.partition("=")
                r[k] = v.strip()
    return out


def train_structs(path: Path) -> pd.DataFrame:
    f = pq.ParquetFile(path)
    parts = [f.read_row_group(g, columns=["inchikey14", "normalized_smiles", "molecular_formula"]).to_pandas().drop_duplicates("normalized_smiles")
             for g in range(f.num_row_groups)]
    return pd.concat(parts).drop_duplicates("normalized_smiles")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    ap.add_argument("--old-answers", type=Path, default=ROOT / "artifacts/pseudo/answers.csv")
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--min-peaks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")

    df = pd.DataFrame(read_massbank(a.min_peaks) + read_msnlib(a.min_peaks) + read_gnps(a.min_peaks))
    df = df[~df.smiles.str.contains(r"[*|.]", regex=True)]
    info = {}
    for s in df.smiles.unique():
        m = Chem.MolFromSmiles(s)
        info[s] = (Chem.MolToInchiKey(m)[:14], CalcMolFormula(m), Descriptors.ExactMolWt(m), sum(abs(x.GetFormalCharge()) for x in m.GetAtoms())) if m else (None, None, np.nan, 0)
    df[["ik14", "formula", "mass", "charge"]] = pd.DataFrame(df.smiles.map(info).tolist(), index=df.index)
    print("записей с одной молекулой:", df.source.value_counts().to_dict(), flush=True)
    ts = train_structs(a.train)
    df = df[df.ik14.notna() & (df.mass <= MAX_MASS) & (df.charge == 0) & ~df.ik14.isin(set(ts.inchikey14.astype(str)))].copy()
    df = df[[fits(m, ad, p) for m, ad, p in zip(df.mass, df.adduct, df.prec)]]
    print("≤ 500, без заряда, вне train по InChIKey14, прекурсор сходится:", df.ik14.nunique(), "структур", flush=True)
    df["key"] = df.smiles.map({s: metric_ik14(s) for s in df.smiles.unique()})
    df = df[df.key.notna()]
    ts["formula"] = ts.molecular_formula.astype(str).str.replace(r"[+-]\d*$", "", regex=True)
    near = ts[ts.formula.isin(set(df.formula))]
    print("структур train тех же формул:", len(near), flush=True)
    tk = {metric_ik14(s) for s in near.normalized_smiles.astype(str)} | set(ts.inchikey14.astype(str))
    tk |= set(pd.read_csv(a.old_answers).metric_key.astype(str))
    df = df[~df.key.isin(tk)].copy()
    print("вне train и первого псевдотеста по ключу метрики:", df.key.nunique(), flush=True)

    rng = np.random.default_rng(a.seed)
    rows, ans = [], []
    for key, g in df.groupby("key", sort=True):
        g = g[g.source == min(g.source, key=SOURCE_ORDER.get)]
        g = g.iloc[rng.permutation(len(g))].head(a.max_spectra)
        mid = "l_" + bp._hex(key, 6)
        for r in g.itertuples():
            mz = np.array([p[0] for p in r.peaks], np.float64)
            it = np.array([p[1] for p in r.peaks], np.float64)
            o = np.argsort(mz, kind="stable")
            mz, it = mz[o], it[o]
            ce, unit = bp.parse_ce(r.ce)
            rows.append(dict(molecule_id=mid, spectrum_id="s_" + bp._hex(str(r.db) + key, 8), ms2_mzs=mz, ms2_normalized_intensities=it / it.max(),
                             base_peak_intensity=float(it.max()), adduct=r.adduct, ionization_mode="positive" if r.adduct.endswith("+") else "negative",
                             instrument_type="timsTOF", precursor_mz=r.prec, collision_energy_orig=r.ce, collision_energy_ev=ce, collision_energy_orig_units=unit))
        ans.append(dict(molecule_id=mid, smiles=g.smiles.iloc[0], metric_key=key, formula=g.formula.iloc[0], contributor=g.source.iloc[0], n_spectra=len(g),
                        adducts=";".join(sorted(set(g.adduct))), instruments=";".join(sorted(set(map(str, g.instr)))), mass=round(float(g.mass.iloc[0]), 3)))
    a.out.mkdir(parents=True, exist_ok=True)
    te, an = pd.DataFrame(rows), pd.DataFrame(ans)
    te.to_parquet(a.out / "pseudo_test.parquet", index=False)
    an.to_csv(a.out / "answers.csv", index=False)
    an[["molecule_id"]].assign(smiles="CCO").to_csv(a.out / "pseudo_sample_submission.csv", index=False)
    print(f"лёгкий псевдотест: {len(an)} молекул, {len(te)} спектров; источники {an.contributor.value_counts().to_dict()}; "
          f"масса медиана {an.mass.median()}; аддукты {te.adduct.value_counts().to_dict()}; спектров на молекулу {an.n_spectra.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
