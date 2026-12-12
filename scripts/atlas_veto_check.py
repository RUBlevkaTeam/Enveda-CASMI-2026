"""Атлас как вето на поздние смены лидера (только чтение; снимки pseudo3 p509b h / tln)."""
import sys, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path('/mnt/raid/ashot/casmi/Enveda-CASMI-2026')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import pseudo2_profile as P
from casmi import alead, isdb

ORDER = ['submission_pre_alead', 'alead/submission_alead', 'submission_pre_fr325', 'submission_pre_aprior', 'submission_pre_uniq',
         'submission_pre_npx', 'submission_pre_e180x', 'submission_before_vt', 'submission']
st = isdb.Store(str(ROOT / 'artifacts/kaggle/casmi_atlas_store_33k/atlas_store.npz'))
GS = (0.0, 0.25, 0.5, 0.75, 1.0)
tot = {g: [0, 0, 0, 0] for g in GS}   # вето: сработало, спасён верный старый, потерян верный новый, нейтрально
allchg = [0, 0, 0]
for which, tset in (('h', 'h'), ('tln', 't')):
    z = zipfile.ZipFile(f'/mnt/raid/ashot/gen/pseudo3/p509b_{which}/pseudo_lists.zip')
    subs = {}
    for s in ORDER:
        n = s + '.csv'
        if n in z.namelist():
            subs[s] = pd.read_csv(io.BytesIO(z.read(n)), dtype=str, keep_default_na=False)
    ans = P.answers(P.SETS[tset][1])
    test = pd.read_parquet(ROOT / f'artifacts/kaggle/casmi_c3ins_pseudo/{tset}_test.parquet')
    te = test[test['adduct'].isin(list(isdb.MODES))]
    groups = {}
    for (m, ad), g in te.groupby([te['molecule_id'].astype(str), 'adduct']):
        groups.setdefault(m, {})[isdb.MODES[str(ad)]] = g.to_dict('records')
    kc = P.keys_for([x for t in subs.values() for v in t.smiles for x in v.split(';') if x])
    cache = {}
    names = [s for s in ORDER if s in subs]
    ids0 = set(subs[names[0]].molecule_id)
    print(which, 'стадий', len(names), 'молекул', len(ids0), 'ответов', sum(m in ans for m in ids0), 'со спектрами M+H/M-H', len(set(groups) & ids0))
    for a, b in zip(names, names[1:]):
        A = dict(zip(subs[a].molecule_id, subs[a].smiles)); B = dict(zip(subs[b].molecule_id, subs[b].smiles))
        nch = good = bad = 0
        for m in A:
            la = [x for x in A[m].split(';') if x]; lb = [x for x in B.get(m, '').split(';') if x]
            if not la or not lb or kc.get(la[0]) == kc.get(lb[0]):
                continue
            nch += 1
            t = ans.get(m); old_ok = kc.get(la[0]) == t; new_ok = kc.get(lb[0]) == t
            good += new_ok; bad += old_ok
            if b == 'alead/submission_alead' or m not in groups:
                continue
            cos = alead.scores(la, groups[m], st, cache)
            ok = np.isfinite(cos)
            if ok.sum() < 3 or not ok[0]:
                continue
            zz = (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-9)
            top = int(np.nanargmax(cos))
            if top != 0:
                continue
            gap = float(zz[0] - np.sort(zz[ok])[-2])
            # новый лидер должен быть в старом списке и иметь скор, иначе вето «вслепую»
            for g in GS:
                if gap >= g:
                    r = tot[g]; r[0] += 1; r[1] += old_ok; r[2] += new_ok; r[3] += (not old_ok and not new_ok)
        if nch:
            print(f'  {a} -> {b}: смен лидера {nch}, новый верен {good}, старый был верен {bad}')
            if b != 'alead/submission_alead':
                allchg[0] += nch; allchg[1] += good; allchg[2] += bad
print('поздние смены (после атласа), всего:', allchg[0], 'новый верен', allchg[1], 'старый был верен', allchg[2])
for g in GS:
    n, s, l, z_ = tot[g]
    print(f'вето при атлас-лидер = старый лидер, отрыв ≥ {g}: срабатываний {n}, спасено верных старых {s}, потеряно верных новых {l}, нейтр. {z_}')
