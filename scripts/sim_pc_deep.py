"""Offline choice of the PC-DEEP insertion rule on the 354 pseudotest molecules (EXPERIMENTS §85): place, score, gates.

  .venv/bin/python scripts/sim_pc_deep.py
"""
import json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
S=json.load(open('artifacts/x1/isomer_ice_all_v1/iso_scores.json'))
top=json.load(open('/mnt/raid/ashot/gen/pcrank_check/isomer_top100_all_true.json'))
q=pd.read_parquet('artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet').set_index('name')
fin={}
for s in ('r1l','r1n','r1t'):
    sub=pd.read_csv(f'artifacts/x1/{s}_v1/submission.csv'); fin.update({f'{s}:{m}':v for m,v in zip(sub.molecule_id.astype(str),sub.smiles.astype(str))})
kc={}
def k(s):
    if s not in kc:
        m=Chem.MolFromSmiles(s); kc[s]=Chem.MolToInchiKey(m)[:14] if m else None
    return kc[s]
def z(v):
    v=np.asarray(v,float); ok=np.isfinite(v)
    if ok.sum()<2: return np.zeros(len(v))
    return np.where(ok,(v-np.nanmean(v[ok]))/(np.nanstd(v[ok])+1e-9),-3.0)
rows=[]
for name in q.index:
    ak=q.key[name]; lk=[k(x) for x in fin.get(name,'').split(';') if x and x!='CCO'][:25]
    lst=top.get(name,[]); have=set(lk); c=[];f=[]
    for s_,fz in lst:
        kk=k(s_)
        if kk and kk not in have and kk not in [k(x) for x in c]: c.append(s_); f.append(fz)
    ice=[(S['ice'].get(name) or {}).get(x) for x in c]; gl=[(S['gl'].get(name) or {}).get(x) for x in c]
    zf,zi,zg=z(f),z([np.nan if v is None else v for v in ice]),z([np.nan if v is None else v for v in gl])
    rows.append(dict(name=name,set=name[:3],ak=ak,lk=lk,c=[k(x) for x in c],zf=zf,zi=zi,zg=zg,hasice=any(v is not None for v in ice)))
def rr(keys,ak): return 1/(keys.index(ak)+1) if ak in keys else 0
base={s:np.mean([rr(r['lk'],r['ak']) for r in rows if r['set']==s]) for s in ('r1t','r1l','r1n')}
print('base',{s:round(v,4) for s,v in base.items()},'n',{s:sum(r['set']==s for r in rows) for s in base})
def run(score, pos, thr=None, pos_hi=None, thr_hi=None, need_ice=False):
    out={s:[] for s in base}
    for r in rows:
        lk=r['lk']
        if len(r['c'])==0 or (need_ice and not r['hasice']): out[r['set']].append(rr(lk,r['ak'])); continue
        sc=score(r); i=int(np.argmax(sc)); best=r['c'][i]; top_s=sc[i]
        p=pos
        if thr is not None and top_s<thr: out[r['set']].append(rr(lk,r['ak'])); continue
        if pos_hi and top_s>=thr_hi: p=pos_hi
        nk=(lk[:p-1]+[best]+lk[p-1:])[:25]; out[r['set']].append(rr(nk,r['ak']))
    return {s:np.mean(v)-base[s] for s,v in out.items()}
scores={'fz+ice+gl':lambda r:r['zf']+r['zi']+r['zg'],'gl':lambda r:r['zg']+1e-3*r['zf'],'ice+gl':lambda r:r['zi']+r['zg']+1e-3*r['zf'],'fz+gl':lambda r:r['zf']+r['zg']}
for nm,sc in scores.items():
    for pos in (2,3,5):
        d=run(sc,pos); print(f'{nm:10s} pos{pos}', ' '.join(f'{s}:{v:+.4f}' for s,v in d.items()), 'mean %+.4f'%np.mean(list(d.values())))
print('--- gated: pos 2 only if score>=thr else pos 5 (fz+ice+gl)')
for thr in (2,3,4,5,6):
    d=run(scores['fz+ice+gl'],5,pos_hi=2,thr_hi=thr); print('thr',thr,' '.join(f'{s}:{v:+.4f}' for s,v in d.items()),'mean %+.4f'%np.mean(list(d.values())))
print('--- pos1 if score>=thr else pos3')
for thr in (4,5,6,7,8):
    d=run(scores['fz+ice+gl'],3,pos_hi=1,thr_hi=thr); print('thr',thr,' '.join(f'{s}:{v:+.4f}' for s,v in d.items()),'mean %+.4f'%np.mean(list(d.values())))
