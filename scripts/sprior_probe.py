"""Разведка «приора формы спектра» (EXPERIMENTS §178): предсказуемы ли по структуре наблюдаемые величины спектра кампании Enveda-180.

  .venv/bin/python scripts/sprior_probe.py     # ≈ 8 мин, 10 процессов; строки → /mnt/raid/ashot/gen/surv_probe_rows.parquet

Спектры [M+H]+ Enveda-180 из train при одиночной энергии 20 / 40 / 60 эВ (первые ≈ 96 тыс. строк, 37 тыс. структур). Величины на
спектр: доля интенсивности на пике прекурсора (выживание, log10), число пиков (log10), энтропия интенсивностей, log10 интенсивности
базового пика (её уже используют публичные ноутбуки). Регрессор LightGBM на счётных отпечатках Morgan + 8 дескрипторов учится на
80% структур; на отложенных — ранговая корреляция и показатель публичных авторов APRIOR: у какой доли изомеров той же формулы
гауссово правдоподобие наблюдаемой величины ниже, чем у верной структуры.
"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool

def feats(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    v = g.GetCountFingerprintAsNumPy(m).astype(np.float32)
    d = [Descriptors.MolWt(m), rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcFractionCSP3(m),
         rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumRotatableBonds(m), Descriptors.TPSA(m)]
    return np.concatenate([v, np.array(d, np.float32)])

def main():
    pf = pq.ParquetFile('data/train.parquet')
    cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'adduct', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks', 'base_peak_intensity']
    rows = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols).to_pandas()
        t = t[(t.ingest_lib == 'enveda-180') & (t.adduct == '[M+H]+')]
        if not len(t):
            continue
        ce = t.collision_energy_ev.map(lambda x: float(x[0]) if x is not None and len(x) == 1 else np.nan)
        t = t[ce.isin([20.0, 40.0, 60.0])].assign(ce=ce)
        for r in t.itertuples():
            mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
            if len(mz) < 3 or it.sum() <= 0:
                continue
            p = np.abs(mz - r.precursor_mz) <= 0.02
            rows.append((r.inchikey14, r.normalized_smiles, r.ce, float(it[p].sum() / it.sum()), int(len(mz)), float(np.log10(max(r.base_peak_intensity or 1, 1))),
                         float(-(it / it.sum() * np.log(it / it.sum() + 1e-12)).sum())))
        print(g, len(rows), flush=True)
        if len(rows) > 90000:
            break
    d = pd.DataFrame(rows, columns=['key', 'smiles', 'ce', 'surv', 'npk', 'lgbase', 'entropy'])
    d['lsurv'] = np.log10(d.surv + 1e-4); d['lnpk'] = np.log10(d.npk)
    print('строк', len(d), 'структур', d.key.nunique(), d.groupby('ce')[['surv', 'npk', 'entropy']].median().round(3).to_dict())
    # повторяемость внутри структуры (несколько спектров одной структуры при одной энергии)
    for col in ('lsurv', 'lnpk', 'entropy', 'lgbase'):
        x = d.groupby(['key', 'ce'])[col].agg(['mean', 'std', 'size']); x = x[x['size'] >= 2]
        print(col, 'разброс внутри структуры (медиана sd)', round(float(x['std'].median()), 3), '| между структурами (sd средних)', round(float(d.groupby(['key', 'ce'])[col].mean().groupby('ce').std().mean()), 3), '| пар', len(x))
    d.to_parquet('/mnt/raid/ashot/gen/surv_probe_rows.parquet')
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sm = d.drop_duplicates('key').set_index('key').smiles
    form = sm.map(lambda x: CalcMolFormula(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) is not None else None)
    keys = d.key.drop_duplicates().sample(frac=1, random_state=0).tolist()[:30000]
    with Pool(10) as p:
        F = p.map(feats, [sm[k] for k in keys], chunksize=200)
    ok = [i for i, f in enumerate(F) if f is not None]
    X = np.stack([F[i] for i in ok]); K = [keys[i] for i in ok]
    idx = {k: i for i, k in enumerate(K)}
    import lightgbm as lgb
    ntr = int(0.8 * len(K)); trk, tek = set(K[:ntr]), K[ntr:]
    byf = {}
    for k in K:
        byf.setdefault(form[k], []).append(k)
    cols = ('lsurv', 'lnpk', 'entropy', 'lgbase')
    pred, sd, obs = {}, {}, {}
    for col in cols:
        for ce in (20.0, 40.0, 60.0):
            y = d[d.ce == ce].groupby('key')[col].mean()
            a = [k for k in y.index if k in trk]
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.3, verbose=-1, n_jobs=10)
            m.fit(X[[idx[k] for k in a]], y[a].values)
            pr = m.predict(X)
            b = [k for k in y.index if k in set(tek)]
            sd[(col, ce)] = float(np.std(y[b].values - pr[[idx[k] for k in b]]))
            pred[(col, ce)] = pr; obs[(col, ce)] = y.to_dict()
    rng = np.random.default_rng(0)
    res = {c: [] for c in cols + ('все четыре', 'выживание + энтропия + пики')}
    nq = 0
    for q in tek:
        iso = [k for k in byf.get(form[q], []) if k != q]
        if len(iso) < 2:
            continue
        nq += 1
        tot = {c: np.zeros(len(iso) + 1) for c in cols}
        for col in cols:
            for ce in (20.0, 40.0, 60.0):
                yq = obs[(col, ce)].get(q)
                if yq is None:
                    continue
                mu = pred[(col, ce)][[idx[q]] + [idx[k] for k in iso]]
                tot[col] += -((yq - mu) ** 2) / (2 * sd[(col, ce)] ** 2)
        tot['все четыре'] = sum(tot[c] for c in cols)
        tot['выживание + энтропия + пики'] = tot['lsurv'] + tot['entropy'] + tot['lnpk']
        for c, v in tot.items():
            res[c].append(float((v[1:] < v[0]).mean() + 0.5 * (v[1:] == v[0]).mean()))
    print('запросов с ≥ 2 изомерами той же формулы:', nq)
    for c, v in res.items():
        v = np.array(v); b = v[rng.integers(0, len(v), size=(2000, len(v)))].mean(1)
        print(f'  {c:30s} верная структура выше {100 * v.mean():.1f}% изомеров [{100 * np.percentile(b, 2.5):.1f}; {100 * np.percentile(b, 97.5):.1f}]')

if __name__ == '__main__':
    main()
