"""Псевдотест R1h с правильной химией для форка (EXPERIMENTS §113): природные структуры вне train + якоря timsTOF.

  .venv/bin/python scripts/make_fork_pseudo_h.py     # датасет kratosyan/casmi-fork-pseudo-h + кернел casmi26-fork-pseudo-h

Состав:
  * h_*: экспериментальные спектры структур вне train из Hugging Face ChrisTho/mol2ms_enveda_machine_v2 (код прибора 50: природные
    соединения, аддукты [M+H]+ / [M-H]- / формиат / NH4 / Na / Cl, по одному спектру на структуру; лицензия набора не указана) —
    классы 2–3 для форка (структуры нет в train; часть есть в таблице NP / PubChem);
  * a_*: растительные стандарты TIMS-Bench (Enveda, Zenodo 20816379, CC BY 4.0): новые спектры timsTOF структур, которые есть в
    train, — класс 1, «якоря» для слоёв, работающих через соседей по тесту. Аддукт восстановлен по массе.
Кернел — уже собранный casmi26-fork-pseudo (он ищет fpz_test.parquet в /kaggle/input) с другим датасетом. Ответы остаются локально:
artifacts/pseudo_h/answers.csv.
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from casmi.e1 import chem  # noqa: E402

HF = "/mnt/raid/ashot/gen/ext/hf_mol2ms/"
TB = "/mnt/raid/ashot/gen/ext/tims_bench/"
DS = ROOT / "artifacts/kaggle/casmi_fork_pseudo_h"
KD = ROOT / "artifacts/kaggle/fork_pseudo_h_kernel"
SRC = ROOT / "artifacts/kaggle/fork_pseudo_kernel"
SLUG = "casmi26-fork-pseudo-h"
ADD = {"[M+H]+": "[M+H]+", "[M-H]-": "[M-H]-", "[M+Na]+": "[M+Na]+", "[M+H4N]+": "[M+NH4]+", "[M+K]+": "[M+K]+",
       "[M+CHO2]-": "[M+CH2O2-H]-", "[M+Cl]-": "[M+Cl]-"}
N_H, MAX_MASS, SEED = 300, 900.0, 20261115


def arr(x):
    return np.asarray(json.loads(x) if isinstance(x, str) else x, float)


def ik14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception:  # noqa: BLE001
        return None


def main():
    trn = pq.read_table(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"]).to_pandas().drop_duplicates("inchikey14")
    tr = set(trn.inchikey14)
    npt = set(pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14"]).ik14)
    t = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(HF + "v2_*.parquet"))], ignore_index=True)
    t = t[(~t.in_silico) & (t.instrument_type == 50) & t.adduct.isin(list(ADD))].copy()
    t["ik14"] = t.smiles.map({s: ik14(s) for s in t.smiles.unique()})
    t = t[t.ik14.notna() & ~t.ik14.isin(tr)]
    t["mass"] = [ExactMolWt(Chem.MolFromSmiles(s)) for s in t.smiles]
    t["adduct2"] = t.adduct.map(ADD)
    # согласие массы прекурсора с аддуктом (иначе форк ищет не ту формулу)
    nm = chem.neutral_mass(t.precursor_mz.values, t.adduct2.values)
    t = t[np.abs(nm - t.mass.values) <= 0.01 + 1e-5 * t.mass.values]
    t = t[(t.mass <= MAX_MASS) & (t.mzs.map(len) >= 5)]
    t["in_np"] = t.ik14.isin(npt)
    rng = np.random.default_rng(SEED)
    keys = sorted(t.ik14.unique())
    np_keys = [k for k in keys if k in npt]
    rest = [k for k in keys if k not in npt]
    pick = np_keys + list(rng.choice(rest, max(0, min(len(rest), N_H - len(np_keys))), replace=False))
    t = t[t.ik14.isin(set(pick))]
    rows, ans = [], []
    for ik, g in t.groupby("ik14"):
        mid = "h_" + hashlib.sha1(ik.encode()).hexdigest()[:6]
        for j, r in enumerate(g.itertuples()):
            it = np.asarray(r.intensities, float)
            rows.append(dict(molecule_id=mid, spectrum_id=f"{mid}_s{j}", ms2_mzs=np.asarray(r.mzs, float), ms2_normalized_intensities=it / max(it.max(), 1e-9),
                             base_peak_intensity=1e5, adduct=r.adduct2, ionization_mode="positive" if r.precursor_charge > 0 else "negative",
                             instrument_type="timsTOF", precursor_mz=float(r.precursor_mz), collision_energy_orig=str(int(r.collision_energy)),
                             collision_energy_ev=np.array([float(r.collision_energy)]), collision_energy_orig_units="eV"))
        s = g.smiles.iloc[0]
        ans.append(dict(molecule_id=mid, smiles=s, metric_key=chem.score_key(s), ik14=ik, cls="2-3", in_np=bool(g.in_np.iloc[0]), mass=float(g.mass.iloc[0]),
                        adducts=";".join(sorted(set(g.adduct2))), n_spectra=len(g), compound_class=g.compound_class.iloc[0]))
    # якоря: растительные стандарты TIMS-Bench
    a = pd.read_parquet(TB + "data_clean_tmp__library_spectra__plant_spikein_lib.pq")
    a["ik14"] = a.inchikey_2d.str[:14]
    smi = dict(zip(trn.inchikey14, trn.normalized_smiles))
    n_anchor = 0
    for ik, g in a.groupby("ik14"):
        if ik not in smi:
            continue
        mass = ExactMolWt(Chem.MolFromSmiles(smi[ik]))
        mid = "a_" + hashlib.sha1(ik.encode()).hexdigest()[:6]
        k = 0
        for r in g.itertuples():
            ad = [x for x in chem.TEST_ADDUCTS if abs(chem.precursor_mz_from_mass(mass, x) - r.precursor_mz) <= 0.01]
            mz, it = arr(r.normalized_mzs), arr(r.normalized_intensities)
            if len(ad) != 1 or len(mz) < 5:
                continue
            rows.append(dict(molecule_id=mid, spectrum_id=f"{mid}_s{k}", ms2_mzs=mz, ms2_normalized_intensities=it / max(it.max(), 1e-9), base_peak_intensity=float(it.max()),
                             adduct=ad[0], ionization_mode="positive" if ad[0].endswith("+") else "negative", instrument_type="timsTOF",
                             precursor_mz=float(r.precursor_mz), collision_energy_orig="40", collision_energy_ev=np.array([40.0]), collision_energy_orig_units="eV"))
            k += 1
        if k:
            n_anchor += 1
            ans.append(dict(molecule_id=mid, smiles=smi[ik], metric_key=chem.score_key(smi[ik]), ik14=ik, cls="1", in_np=ik in npt, mass=mass,
                            adducts=";".join(sorted({x["adduct"] for x in rows if x["molecule_id"] == mid})), n_spectra=k, compound_class=None))
    te = pd.DataFrame(rows)
    # не больше 8 спектров на молекулу (у якорей их до 30)
    te = te.groupby("molecule_id", sort=False).head(8).reset_index(drop=True)
    an = pd.DataFrame(ans)
    an = an[an.metric_key.map(lambda v: isinstance(v, str) and len(v) == 14) & an.molecule_id.isin(set(te.molecule_id))]
    te = te[te.molecule_id.isin(set(an.molecule_id))]
    DS.mkdir(parents=True, exist_ok=True)
    te.to_parquet(DS / "fpz_test.parquet", index=False)
    pd.DataFrame({"molecule_id": sorted(te.molecule_id.unique()), "smiles": "C"}).to_csv(DS / "fpz_sample.csv", index=False)
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-fork-pseudo-h", id="kratosyan/casmi-fork-pseudo-h", licenses=[dict(name="other")])))
    (ROOT / "artifacts/pseudo_h").mkdir(parents=True, exist_ok=True)
    an.to_csv(ROOT / "artifacts/pseudo_h/answers.csv", index=False)
    nb = json.loads(next(SRC.glob("*.ipynb")).read_text())
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True, enable_internet=False,
                dataset_sources=[d for d in meta["dataset_sources"] if d != "kratosyan/casmi-fork-pseudo"] + ["kratosyan/casmi-fork-pseudo-h"])
    KD.mkdir(parents=True, exist_ok=True)
    (KD / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (KD / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"молекул {te.molecule_id.nunique()} (якорей {n_anchor}), спектров {len(te)}; h: в таблице NP {int(an[an.cls != '1'].in_np.sum())} из {int((an.cls != '1').sum())}")
    print("аддукты:", te.adduct.value_counts().to_dict())
    print("масса h: квартили", an[an.cls != "1"].mass.quantile([0, .25, .5, .75, 1]).round(0).tolist(), "| пиков медиана", te.ms2_mzs.map(len).median())
    print("классы h:", an[an.cls != "1"].compound_class.value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
