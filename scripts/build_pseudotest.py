"""Псевдотест из MassBank (H9 аудита): структуры MassBank, которых нет в train, в формате test.parquet соревнования.

Публичные модели E006 (FPNet, ранкеры, Engine 2) обучены на всём train, поэтому честная проверка вариантов слияния
возможна только на структурах вне train — это классы 2/3 скрытого теста (структура в пулах без спектров или нигде).
Из MassBank берутся записи MS2 высокого разрешения (QTOF/QFT/ITFT/TOF) с аддуктами теста; структура = ключ метрики;
отсев — по InChIKey14 и по ключу метрики структур train той же формулы (таутомеры). instrument_type = timsTOF, как
у скрытого теста (модели обуславливаются на прибор); сами спектры — Orbitrap/QTOF, энергии — как записаны (часто NCE).

Ограничения: состав смещён к вкладчикам MassBank (поле contributor в answers.csv — для стратификации), годится для
знака эффекта, а не для подбора оптимума.

  python scripts/build_pseudotest.py --msp MassBank_NISTformat.msp --train-structs train_structs.parquet --out <папка>
  # train_structs.parquet: уникальные (inchikey14, normalized_smiles, molecular_formula) train — CPU-кернел на Kaggle
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.metric import metric_ik14

ADDUCTS = {'[M+H]+': '[M+H]+', '[M-H]-': '[M-H]-', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+NH4]+', '[M+K]+': '[M+K]+',
           '[M+Cl]-': '[M+Cl]-', '[M+HCOO]-': '[M+CH2O2-H]-', '[M+FA-H]-': '[M+CH2O2-H]-'}
HIGH_RES = {'LC-ESI-QTOF', 'LC-ESI-QFT', 'LC-ESI-ITFT', 'ESI-QTOF', 'ESI-TOF', 'LC-ESI-TOF', 'ESI-ITFT', 'ESI-QFT'}


def read_msp(path: Path) -> list[dict]:
    recs, cur, peaks = [], {}, []
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur:
                cur['peaks'] = peaks; recs.append(cur)
            cur, peaks = {}, []
            continue
        if ':' in line and not line[0].isdigit():
            k, v = line.split(':', 1)
            cur.setdefault(k.strip(), v.strip())
        else:
            p = line.split()
            if len(p) >= 2:
                try:
                    peaks.append((float(p[0]), float(p[1])))
                except ValueError:
                    pass
    if cur:
        cur['peaks'] = peaks; recs.append(cur)
    return recs


def parse_ce(s: str) -> tuple[np.ndarray, str]:
    """Энергия соударений: число (рампа — среднее концов) и единицы ('eV' или 'NCE'); пусто — неизвестна."""
    nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', s or '')]
    if not nums:
        return np.zeros(0), ''
    unit = 'NCE' if ('%' in s or 'nominal' in s.lower() or 'nce' in s.lower()) else 'eV'
    val = float(np.mean(nums[:2])) if s.lower().startswith('ramp') else nums[0]
    return np.array([val]), unit


def _hex(s: str, n: int) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--msp', required=True)
    ap.add_argument('--train-structs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-spectra', type=int, default=4, help='спектров на молекулу (в скрытом тесте ~3–4)')
    ap.add_argument('--min-peaks', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')

    recs = read_msp(Path(args.msp))
    rows = []
    for r in recs:
        add = ADDUCTS.get(r.get('Precursor_type', ''))
        if (r.get('Spectrum_type') != 'MS2' or add is None or r.get('Instrument_type') not in HIGH_RES
                or len(r['peaks']) < args.min_peaks or not r.get('SMILES') or not r.get('PrecursorMZ')):
            continue
        if '*' in r['SMILES'] or '|' in r['SMILES']:      # маркушевы структуры (R-группы) — не молекулы
            continue
        try:
            prec = float(r['PrecursorMZ'].split()[0])
        except ValueError:
            continue
        rows.append(dict(db=r.get('DB#', ''), smiles=r['SMILES'], ik14=(r.get('InChIKey') or '')[:14], adduct=add,
                         prec=prec, instr=r.get('Instrument_type'), ce=r.get('Collision_energy', ''), peaks=r['peaks']))
    df = pd.DataFrame(rows)
    print(f'MassBank: {len(recs)} записей, подходящих MS2 высокого разрешения с аддуктами теста: {len(df)}')

    ts = pd.read_parquet(args.train_structs)
    train_ik = set(ts['inchikey14'].astype(str))
    df = df[~df.ik14.isin(train_ik)].copy()
    print(f'вне train по InChIKey14: {len(df)} записей, {df.ik14.nunique()} структур')

    keys, forms = {}, {}
    for s in df.smiles.unique():
        m = Chem.MolFromSmiles(s)
        keys[s] = metric_ik14(s) if m is not None else None
        forms[s] = CalcMolFormula(m) if m is not None else None
    df['key'] = df.smiles.map(keys); df['formula'] = df.smiles.map(forms)
    df = df[df.key.notna()].copy()
    ts['formula'] = ts['molecular_formula'].astype(str).str.replace(r'[+-]\d*$', '', regex=True)
    near = ts[ts.formula.isin(set(df.formula))]
    train_keys = {metric_ik14(s) for s in near['normalized_smiles'].astype(str)}
    train_keys |= train_ik
    before = df.key.nunique()
    df = df[~df.key.isin(train_keys)].copy()
    print(f'вне train по ключу метрики: {df.key.nunique()} структур (совпали с train по ключу: {before - df.key.nunique()}, '
          'в т.ч. записи без InChIKey и таутомеры)')

    rng = np.random.default_rng(args.seed)
    test_rows, ans = [], []
    for key, g in df.groupby('key', sort=True):
        g = g.iloc[rng.permutation(len(g))].head(args.max_spectra)
        mid = 'p_' + _hex(key, 6)
        for r in g.itertuples():
            mz = np.array([p[0] for p in r.peaks], np.float64); it = np.array([p[1] for p in r.peaks], np.float64)
            o = np.argsort(mz, kind='stable'); mz, it = mz[o], it[o]
            ce, unit = parse_ce(r.ce)
            test_rows.append(dict(molecule_id=mid, spectrum_id='s_' + _hex(r.db + key, 8), ms2_mzs=mz,
                                  ms2_normalized_intensities=it / it.max(), base_peak_intensity=float(it.max()),
                                  adduct=r.adduct, ionization_mode='positive' if r.adduct.endswith('+') else 'negative',
                                  instrument_type='timsTOF', precursor_mz=r.prec, collision_energy_orig=r.ce,
                                  collision_energy_ev=ce, collision_energy_orig_units=unit))
        ans.append(dict(molecule_id=mid, smiles=g.smiles.iloc[0], metric_key=key, formula=g.formula.iloc[0],
                        contributor=g.db.iloc[0].split('-')[1] if g.db.iloc[0].count('-') >= 2 else '',
                        n_spectra=len(g), adducts=';'.join(sorted(set(g.adduct))), instruments=';'.join(sorted(set(g.instr)))))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    te = pd.DataFrame(test_rows)
    te.to_parquet(out / 'test.parquet', index=False)
    a = pd.DataFrame(ans)
    a.to_csv(out / 'answers.csv', index=False)
    a[['molecule_id']].assign(smiles='CCO').to_csv(out / 'sample_submission.csv', index=False)
    print(f'псевдотест: {len(a)} молекул, {len(te)} спектров -> {out}')
    print('вкладчики:', a.contributor.value_counts().head(10).to_dict())
    print('аддукты спектров:', te.adduct.value_counts().to_dict())


if __name__ == '__main__':
    main()
