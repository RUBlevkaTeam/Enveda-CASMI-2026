"""Атлас при сниженном отрыве + согласие GLACIER (только чтение; списки c3ins h / t, хранилище 33k)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path('/mnt/raid/ashot/casmi/Enveda-CASMI-2026')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import pseudo2_profile as P
from casmi import alead, isdb
SRC = ROOT / 'artifacts/kaggle/casmi_c3ins_pseudo'
GL = {'h': ROOT / 'artifacts/pseudo_h/run2/gl_work/gl_out.json', 't': ROOT / 'artifacts/x1/fork_pseudo_t2/gl_work/gl_out.json'}
st = isdb.Store(str(ROOT / 'artifacts/kaggle/casmi_atlas_store_33k/atlas_store.npz'))
BANDS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 99)]
res = {}
for which in 'ht':
    sub = pd.read_csv(SRC / f'{which}_lists.csv', dtype=str, keep_default_na=False)[['molecule_id', 'smiles']]
    ans = P.answers(P.SETS[which][1])
    test = pd.read_parquet(SRC / f'{which}_test.parquet')
    lm = pd.read_csv(SRC / f'{which}_libmax.csv', dtype={'molecule_id': str})
    lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
    gl = json.load(open(GL[which]))
    glsm = [s for d in gl.values() for s in d]
    kc = P.keys_for([x for v in sub.smiles for x in v.split(';') if x] + glsm)
    glk = {m: {kc.get(s): v for s, v in d.items() if kc.get(s)} for m, d in gl.items()}
    lists = {str(m): v.split(';') for m, v in zip(sub.molecule_id, sub.smiles)}
    _, rep = alead.apply_layer(sub, test, st, lib, [], gap2=0.0, log=lambda *a: None)
    rows = [r for r in rep['rows'] if r.get('top') not in (None, 0) and r.get('gap2') is not None]
    print(which, 'молекул', len(sub), 'списков с претендентом атласа', len(rows), 'GL оценил молекул', len(gl))
    for r in rows:
        m = r['molecule_id']; L = lists[m]; t = r['top']; a = ans.get(m)
        k0, kt = kc.get(L[0]), kc.get(L[t])
        g = glk.get(m, {})
        agree = None
        if k0 in g and kt in g:
            sc = {kc.get(x): g[kc.get(x)] for x in L[:25] if kc.get(x) in g}
            agree = (g[kt] > g[k0], max(sc, key=sc.get) == kt)
        for lo, hi in BANDS:
            if lo <= r['gap2'] < hi:
                key = (lo, hi)
                d = res.setdefault(key, {'all': [0, 0, 0], 'gl_cov': [0, 0, 0], 'gl_gt': [0, 0, 0], 'gl_top': [0, 0, 0]})
                found, lost = int(kt == a), int(k0 == a)
                def add(n): d[n][0] += 1; d[n][1] += found; d[n][2] += lost
                add('all')
                if agree is not None:
                    add('gl_cov')
                    if agree[0]: add('gl_gt')
                    if agree[1]: add('gl_top')
print('полоса отрыва атласа: [замен, найдено, потеряно] для всех / с оценкой GL у обоих / GL(претендент) > GL(лидер) / претендент первый по GL')
for k in sorted(res):
    print(k, res[k])
