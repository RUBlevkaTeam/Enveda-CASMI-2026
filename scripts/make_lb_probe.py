"""LB probes on A0 (EXPERIMENTS §64): the A0 notebook unchanged plus one last cell that cuts submission.csv.

  python scripts/make_lb_probe.py top1      # one guess per molecule: the first place of A0
  python scripts/make_lb_probe.py top2      # one guess per molecule: the second place of A0
  python scripts/make_lb_probe.py e1|e2|ours|pc   # the list of one channel alone, first 25, no fusion (EXPERIMENTS §68)
  python scripts/make_lb_probe.py de1|de2|dours|dpc   # the leader of a channel where it differs from A0's, else CCO: the score counts its wins (§72)
  python scripts/make_lb_probe.py rev       # A0 lists reversed: answers deep in the list count, how many of them are in our 25 (§73)
  python scripts/make_lb_probe.py pos|neg   # A0 lists of one polarity only, else CCO: where the score sits (§73)
  python scripts/make_lb_probe.py ovl       # structure of the best library match out of train, else CCO: the score counts finds (§75)
  python scripts/make_lb_probe.py eall      # A0 with +0.000548 Da on positive test m/z for every stage (§75)
  python scripts/make_lb_probe.py mass      # mass prior after romanrozen: other-formula candidates off the ppm band sink (§80)
  python scripts/make_lb_probe.py stkf      # the same with the leader of A0 kept first (§78)
  python scripts/make_lb_probe.py stk       # A0, then the learned fusion orders the union of the lists (§76)
  python scripts/make_lb_probe.py ourse     # OURS alone, its test copy has +ELECTRON on positive m/z, as train has (EXPERIMENTS §70)

A guess at rank 1 scores RR 1, so the public score of top2 is the share of answers at A0's second place, not half of it.
No fallback on purpose: a failed cut stops the kernel, a full list must never score under a probe's name.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "kaggle" / "e006_a0_kernel"
SRC_SLUG = "casmi26-e006-a0"

CELL = '''# LB-PROBE (kratosyan, EXPERIMENTS §64): one guess per molecule, MODE = {mode!r}; every cell above is A0 unchanged.
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
def _keyq(s):
    try:
        return chem.score_key(s) or s
    except Exception:
        return s
_st = dict(mode={mode!r}, rows=0, no_guess=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [t for t in str(s).split(';') if t and t != 'CCO']
    if {mode!r} == 'top1':
        pick = toks[:1]
    else:
        pick = [t for t in toks[1:] if _keyq(t) != _keyq(toks[0])][:1]
    _st['no_guess'] += not pick
    _rows.append((m, pick[0] if pick else 'CCO'))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''


CHANNELS = dict(e1="BASE_TAIL_CANDIDATES", e2="{str(k): v['smiles'] for k, v in ENG.items()}", ours="OURS",
                pc="{str(k): list(v.get('pc', [])) for k, v in PC.items()}")

CHANNEL_CELL = '''# LB-PROBE (kratosyan, EXPERIMENTS §68): channel {mode!r} alone, its first 25; every cell above is A0 unchanged.
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
_ch = {source}
_st = dict(mode={mode!r}, rows=0, no_list=0, short=0)
_rows = []
for m in _full.molecule_id:
    _st['rows'] += 1
    toks = [t for t in (_ch.get(str(m)) or []) if t and t != 'CCO'][:25]
    _st['no_list'] += not toks
    _st['short'] += 0 < len(toks) < 25
    _rows.append((m, ';'.join(toks) if toks else 'CCO'))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''


DISAGREE_CELL = '''# LB-PROBE (kratosyan, EXPERIMENTS §72): leader of channel {mode!r} where it differs from A0's leader, else CCO.
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
_ch = {source}
def _keyq(s):
    try:
        return chem.score_key(s) or s
    except Exception:
        return s
_st = dict(mode={mode!r}, rows=0, no_list=0, same=0, differ=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    lead = next((t for t in str(s).split(';') if t and t != 'CCO'), None)
    own = next((t for t in (_ch.get(str(m)) or []) if t and t != 'CCO'), None)
    out = 'CCO'
    if own is None:
        _st['no_list'] += 1
    elif lead is not None and _keyq(own) == _keyq(lead):
        _st['same'] += 1
    else:
        _st['differ'] += 1
        out = own
    _rows.append((m, out))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''

SLICE_CELL = '''# LB-PROBE (kratosyan, EXPERIMENTS §73): mode {mode!r} on the A0 lists; every cell above is A0 unchanged.
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'ionization_mode'])
_pos = set(_t[_t.ionization_mode.astype(str).str.lower().str.startswith('pos')].molecule_id.astype(str))
_st = dict(mode={mode!r}, rows=0, kept=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [t for t in str(s).split(';') if t and t != 'CCO']
    if {mode!r} == 'rev':
        out = ';'.join(toks[::-1]) if toks else 'CCO'
    else:
        keep = (str(m) in _pos) == ({mode!r} == 'pos')
        out = ';'.join(toks) if keep and toks else 'CCO'
    _st['kept'] += out != 'CCO'
    _rows.append((m, out))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''

OVERLAY_CORE = '''# OVERLAY (kratosyan, EXPERIMENTS §75): sqrt-weighted cosine with greedy peak matching; rule after heliosli (xl overlay), rewritten.
import numpy as _nq
OV_TAU, OV_K, OV_DA, OV_PPM, OV_PDA = 0.8, 6, 0.01, 10.0, 0.002
def ov_cos(a_mz, a_it, b_mz, b_it, tol=OV_DA):
    """(cosine of sqrt intensities, matched peaks); a peak is used once, the strongest pairs first."""
    a, b = _nq.sqrt(a_it), _nq.sqrt(b_it)
    i = _nq.searchsorted(b_mz, a_mz - tol)
    j = _nq.searchsorted(b_mz, a_mz + tol)
    pairs = [(a[x] * b[y], x, y) for x in range(len(a_mz)) for y in range(i[x], j[x])]
    pairs.sort(reverse=True)
    ua, ub, s, n = set(), set(), 0.0, 0
    for w, x, y in pairs:
        if x not in ua and y not in ub:
            ua.add(x); ub.add(y); s += w; n += 1
    den = _nq.sqrt((a * a).sum() * (b * b).sum())
    return (float(s / den) if den > 0 else 0.0), n
def ov_prep(mz, it, top=150):
    mz, it = _nq.asarray(mz, float), _nq.asarray(it, float)
    k = _nq.argsort(-it)[:top]
    o = _nq.argsort(mz[k])
    return mz[k][o], it[k][o]
def ov_best(mz, it, prec, mode, lib):
    """Best library row of one spectrum: (cosine, key, smiles) or None. lib: sorted arrays per mode."""
    p, rows = lib[mode]
    tol = max(prec * OV_PPM * 1e-6, OV_PDA)
    lo, hi = _nq.searchsorted(p, prec - tol), _nq.searchsorted(p, prec + tol)
    best = None
    for r in rows[lo:hi]:
        c, n = ov_cos(mz, it, r[0], r[1])
        if n >= OV_K and c >= OV_TAU and (best is None or c > best[0]):
            best = (c, r[2], r[3])
    return best
def ov_lib(t):
    lib = {{}}
    for mode, g in t.groupby('mode'):
        g = g.sort_values('prec')
        lib[int(mode)] = (g.prec.to_numpy(float), [(*ov_prep(a, b), k, s) for a, b, k, s in zip(g.mz, g['it'], g.key, g.smiles)])
    return lib
'''

OVERLAY_CELL = OVERLAY_CORE + '''
import glob as _gq, shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
_lib = ov_lib(pd.read_parquet(_gq.glob('/kaggle/input/**/overlay_lib.parquet', recursive=True)[0]))
_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
def _arr(v):
    return json.loads(v) if isinstance(v, str) else v
_hit = {{}}
for r in _t.to_dict('records'):
    mz, it = ov_prep(_arr(r['ms2_mzs']), _arr(r['ms2_normalized_intensities']))
    b = ov_best(mz, it, float(r['precursor_mz']), 1 if str(r['ionization_mode']).lower().startswith('pos') else -1, _lib)
    m = str(r['molecule_id'])
    if b is not None and (m not in _hit or b[0] > _hit[m][0]):
        _hit[m] = b
_st = dict(mode='ovl', rows=len(_full), matched=len(_hit), new_key=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    h = _hit.get(str(m))
    _rows.append((m, h[2] if h else 'CCO'))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''

STACK_CELL = '''
STACK_FREEZE = __FREEZE__
# STACK (kratosyan, EXPERIMENTS §76): five LambdaRank models from dataset casmi-stack-model order the union of the channel lists.
import glob as _gq, shutil as _shq, lightgbm as _lgq
from rdkit import Chem as _Chq
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _cfq
_shq.copyfile('submission.csv', 'submission_a0.csv')
_full = pd.read_csv('submission_a0.csv')
_mods = [_lgq.Booster(model_str=x) for x in json.load(open(_gq.glob('/kaggle/input/**/stack_models.json', recursive=True)[0]))]
_kc, _fc = {}, {}
def _kq(s):
    if s not in _kc:
        m = _Chq.MolFromSmiles(s)
        _kc[s] = _Chq.MolToInchiKey(m)[:14] if m is not None else None
        _fc[s] = _cfq(m) if m is not None else None
    return _kc[s]
def _fq(s):
    _kq(s)
    return _fc[s]
_chs = dict(base_tail=BASE_TAIL_CANDIDATES, prefusion=PREFUSION_LISTS, ours=globals().get('OURS') or {}, engine={str(k): v['smiles'] for k, v in ENG.items()},
            pubchem={str(k): list(v.get('pc', [])) for k, v in PC.items()})
_gl = GL_SCORES if isinstance(GL_SCORES, dict) else {}
_ice = ICE_SCORES if isinstance(ICE_SCORES, dict) else {}
_oc = globals().get('OURS_CONF') or {}
_st = dict(rows=0, changed=0, leader=0, empty=0, lib=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    m_, toks = str(m), [t for t in str(s).split(';') if t]
    _st['rows'] += 1
    L = dict(final=toks, **{c: list((d.get(m_) or d.get(m) or [])) for c, d in _chs.items()})
    b = BASE.get(m_, BASE.get(m))
    pcm = PC.get(m_, PC.get(m)) or {}
    lm = float(b[2]) if b is not None else 0.0
    if lm >= 0.9:                       # library match: no such molecule in training, A0 stays
        _st['lib'] += 1
        _rows.append((m, s))
        continue
    r = stack_rows(L, _kq, _fq, _ice.get(m_) or {}, _gl.get(m_) or {}, lm, _oc.get(m_), pcm)
    if not r:
        _st['empty'] += 1
        _rows.append((m, s))
        continue
    X = pd.DataFrame(r)
    p = sum(g.predict(X[FEATS]) for g in _mods)
    o = sorted(range(len(r)), key=lambda i: (-p[i], r[i]['final_rank']))
    if STACK_FREEZE:                    # the leader of A0 stays first, the ranker orders places 2-25 only
        o = [i for i in o if r[i]['final_rank'] == 1] + [i for i in o if r[i]['final_rank'] != 1]
    o = o[:25]
    new = [r[i]['smiles'] for i in o]
    _st['changed'] += new != toks[:25]
    _st['leader'] += bool(toks) and new[0] != toks[0]
    _rows.append((m, ';'.join(new)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('STACK APPLIED:', json.dumps(_st), flush=True)
'''

MASS_CORE = '''# MASS-PRIOR (kratosyan, EXPERIMENTS §80): rule after romanrozen v9 (MASS_FREE 3, MASS_FULL 8, MASS_W 0.15, MASS_LEAD_OFF 5,
# MASS_LIB_TAU 0.9), rewritten; the centre is our own (§70: hidden m/z carry the electron correction, train does not).
MP_CENTER, MP_FREE, MP_FULL, MP_W, MP_LEAD_OFF, MP_LIB_TAU, MP_K = -0.7, 3.0, 8.0, 0.15, 5.0, 0.9, 3.0
MP_ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
          '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
def mp_penalty(ppm):
    d = abs(ppm - MP_CENTER)
    return 0.0 if d <= MP_FREE else MP_W * min(1.0, (d - MP_FREE) / (MP_FULL - MP_FREE))
def mp_order(toks, ppm, lib_max):
    """toks: the list; ppm: {SMILES: ppm or None}. Returns (new list, leader swapped). As romanrozen: places 2-25 are
    reordered by the penalised rank score first, then the rank-1 rule swaps the leader with a close candidate at 2-3."""
    if len(toks) < 2:
        return list(toks), False
    head, rest = list(toks[:1]), list(toks[1:])
    sc = [1.0 / (MP_K + i + 2) - (mp_penalty(ppm[t]) / (MP_K + 1) if ppm.get(t) is not None else 0.0) for i, t in enumerate(rest)]
    out = head + [t for _, _, t in sorted(zip([-x for x in sc], range(len(rest)), rest))]
    if lib_max < MP_LIB_TAU and ppm.get(out[0]) is not None and abs(ppm[out[0]] - MP_CENTER) > MP_LEAD_OFF:
        for j in (1, 2):
            if j < len(out) and ppm.get(out[j]) is not None and abs(ppm[out[j]] - MP_CENTER) <= MP_FREE:
                return [out[j], out[0]] + [t for k, t in enumerate(out[1:], 1) if k != j], True
    return out, False
'''

MASS_CELL = MASS_CORE + '''
import shutil as _shq
from rdkit import Chem as _Chm
from rdkit.Chem import Descriptors as _Dsm
_shq.copyfile('submission.csv', 'submission_a0.csv')
_full = pd.read_csv('submission_a0.csv')
_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'precursor_mz', 'adduct'])
_t['nm'] = pd.to_numeric(_t.precursor_mz, errors='coerce') - _t.adduct.map(MP_ADD)
_nm = _t[_t.nm > 50].groupby(_t.molecule_id.astype(str)).nm.median().to_dict()
_mw = {}
def _mass(s):
    if s not in _mw:
        m = _Chm.MolFromSmiles(s)
        _mw[s] = float(_Dsm.ExactMolWt(m)) if m is not None and not any(a.GetFormalCharge() for a in m.GetAtoms()) else None
    return _mw[s]
_st = dict(rows=0, changed=0, swapped=0, no_mass=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [x for x in str(s).split(';') if x]
    nm = _nm.get(str(m))
    b = BASE.get(str(m), BASE.get(m))
    if not nm or not toks:
        _st['no_mass'] += 1
        _rows.append((m, s))
        continue
    ppm = {x: ((_mass(x) - nm) / nm * 1e6 if _mass(x) else None) for x in toks if x != 'CCO'}
    new, sw = mp_order(toks, ppm, float(b[2]) if b is not None else 0.0)
    _st['changed'] += new != toks
    _st['swapped'] += sw
    _rows.append((m, ';'.join(new)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(_fs.smiles, _full.smiles))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('MASS-PRIOR v2 APPLIED:', json.dumps(_st), flush=True)
'''

EXTLIB_CELL = '''# EXTLIB (kratosyan, EXPERIMENTS §81): rule of zz3t3rn41 / alexchilton `_apex_extlib_overlay` (TAU 0.80, K 4), rewritten.
# Libraries: takumuhata/casmi26-extlib (CC0, 200 724 Orbitrap-heavy spectra, 145 k structures outside train) and
# samartalwar/casmi-2026-spectral-library-massbankharmonized (CC BY-NC-SA 4.0, rows outside the CASMI subset).
import glob as _gx, shutil as _shx, numpy as _nx
XL_TAU, XL_K, XL_LIB_TAU, XL_DA, XL_PPM, XL_PDA = 0.80, 4, 0.90, 0.015, 10.0, 0.002
def xl_cos(qm, qi, rm, ri, tol=XL_DA):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = _nx.sqrt(qi), _nx.sqrt(ri)
    qa = qa / (_nx.linalg.norm(qa) + 1e-12)
    ra = ra / (_nx.linalg.norm(ra) + 1e-12)
    j0, j1 = _nx.searchsorted(rm, qm - tol, 'left'), _nx.searchsorted(rm, qm + tol, 'right')
    pairs = sorted(((qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])), reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for w, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); s += w; n += 1
    return float(s), n
def _xl_one(name):
    h = sorted(_gx.glob('/kaggle/input/**/' + name, recursive=True), key=len)
    return h[0] if h else None
_refs = []
_meta = pd.read_parquet(_xl_one('ext_meta.parquet'))
_mz_all, _in_all = _nx.load(_xl_one('ext_mz.npy'), mmap_mode='r'), _nx.load(_xl_one('ext_in.npy'), mmap_mode='r')
assert len(_mz_all) == len(_meta) == len(_in_all)
for i, (md, pr, smi) in enumerate(zip(_meta.ionization_mode.astype(str), _meta.precursor_mz.astype(float), _meta.normalized_smiles.astype(str))):
    a, b = _nx.asarray(_mz_all[i], float), _nx.asarray(_in_all[i], float)
    k = (a > 0) & (b > 0)
    a, b = a[k], b[k]
    if len(a) >= 3:
        o = _nx.argsort(a)
        _refs.append((1 if 'pos' in md.lower() else -1, pr, a[o], b[o], smi))
_n_a = len(_refs)
_mb = _xl_one('spectra.parquet')
if _mb and 'massbank' in _mb.lower():
    _d = pd.read_parquet(_mb, columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    _d = _d[(~_d.is_casmi_subset.astype(bool)) & _d.smiles.notna()]
    for md, em, smi, a, b in zip(_d.ion_mode.astype(str), _d.exact_mass.astype(float), _d.smiles.astype(str), _d.mzs, _d.intensities):
        mode = 1 if 'pos' in md.lower() else -1
        a, b = _nx.asarray(a, float), _nx.asarray(b, float)
        k = (a > 0) & (b > 0)
        a, b = a[k], b[k]
        if len(a) >= 3:
            o = _nx.argsort(a)
            _refs.append((mode, em + 1.007276 * mode, a[o], b[o], smi))
_refs.sort(key=lambda r: r[1])
_prec = _nx.array([r[1] for r in _refs])
print('EXTLIB refs', _n_a, len(_refs) - _n_a, flush=True)
_shx.copyfile('submission.csv', 'submission_a0.csv')
_full = pd.read_csv('submission_a0.csv')
_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
_q = {}
for r in _t.to_dict('records'):
    m = _nx.asarray(json.loads(r['ms2_mzs']) if isinstance(r['ms2_mzs'], str) else r['ms2_mzs'], float)
    it = _nx.asarray(json.loads(r['ms2_normalized_intensities']) if isinstance(r['ms2_normalized_intensities'], str) else r['ms2_normalized_intensities'], float)
    pr = float(r['precursor_mz'])
    k = (m > 0) & (it > 0) & (m <= pr + 0.5)
    o = _nx.argsort(m[k])
    _q.setdefault(str(r['molecule_id']), []).append((1 if 'pos' in str(r['ionization_mode']).lower() else -1, pr, m[k][o], it[k][o]))
_st = dict(rows=0, protected=0, hits=0, promoted=0, inserted=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [x for x in str(s).split(';') if x]
    b = BASE.get(str(m), BASE.get(m))
    if b is not None and float(b[2]) >= XL_LIB_TAU:
        _st['protected'] += 1
        _rows.append((m, s))
        continue
    best = (0.0, 0, None)
    for mode, pr, qm, qi in _q.get(str(m), []):
        tol = pr * XL_PPM * 1e-6 + XL_PDA
        for ri in range(_nx.searchsorted(_prec, pr - tol, 'left'), _nx.searchsorted(_prec, pr + tol, 'right')):
            r = _refs[ri]
            if r[0] != mode:
                continue
            c, n = xl_cos(qm, qi, r[2], r[3])
            if n >= XL_K and c > best[0]:
                best = (c, n, r[4])
    new = toks
    if best[2] is not None and best[0] >= XL_TAU:
        _st['hits'] += 1
        if best[2] in toks:
            _st['promoted'] += int(toks[0] != best[2])
            new = [best[2]] + [x for x in toks if x != best[2]]
        else:
            _st['inserted'] += 1
            new = ([best[2]] + toks)[:25]
    _rows.append((m, ';'.join(new)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert _fs.smiles.str.split(';').map(len).max() <= 25
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('EXTLIB APPLIED:', json.dumps(_st), flush=True)
'''

EXTLIB2_CELL = '''# EXTLIB2 (kratosyan, EXPERIMENTS §90): EXTLIB of §81 plus the two-tier, adduct-aware rule of ozertuu `_apex_extlib_overlay`
# (0.500+ notebook), rewritten: match by neutral mass across compatible adducts; cos >= 0.80 -> first place (leader second);
# 0.72-0.80 -> second place (first untouched); >= 0.65 and already at place 3+ -> second place; candidate mass within 15 ppm.
# Libraries: takumuhata/casmi26-extlib (CC0, 200 724 Orbitrap-heavy spectra, 145 k structures outside train) and
# samartalwar/casmi-2026-spectral-library-massbankharmonized (CC BY-NC-SA 4.0, rows outside the CASMI subset).
import glob as _gx, shutil as _shx, numpy as _nx
XL_TAU, XL_TAU2, XL_TAU3, XL_K, XL_LIB_TAU, XL_DA, XL_PPM, XL_PDA = 0.80, 0.72, 0.65, 4, 0.90, 0.015, 12.0, 0.002
XL_ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M+NH4]+': 18.033823,
          '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402,
          '[M-H2O+H]+': -17.003289, '[M+CH3COO]-': 59.013851}
XL_FORMATE = ('[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-')
def xl_compat(q, r):
    if q and r and q == r:
        return True
    if {q, r} == {'[M+NH4]+', '[M+H]+'} or (q in XL_FORMATE and r in XL_FORMATE):
        return True
    return (q in ('', '[M+H]+') and r in ('', '[M+H]+')) or (q in ('', '[M-H]-') and r in ('', '[M-H]-'))
def xl_nm(prec, adduct, mode):
    return prec - XL_ADD.get(adduct, 1.007276 * mode)
def xl_cos(qm, qi, rm, ri, tol=XL_DA):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = _nx.sqrt(qi), _nx.sqrt(ri)
    qa = qa / (_nx.linalg.norm(qa) + 1e-12)
    ra = ra / (_nx.linalg.norm(ra) + 1e-12)
    j0, j1 = _nx.searchsorted(rm, qm - tol, 'left'), _nx.searchsorted(rm, qm + tol, 'right')
    pairs = sorted(((qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])), reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for w, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); s += w; n += 1
    return float(s), n
def _xl_one(name):
    h = sorted(_gx.glob('/kaggle/input/**/' + name, recursive=True), key=len)
    return h[0] if h else None
_refs = []
_meta = pd.read_parquet(_xl_one('ext_meta.parquet'))
_mz_all, _in_all = _nx.load(_xl_one('ext_mz.npy'), mmap_mode='r'), _nx.load(_xl_one('ext_in.npy'), mmap_mode='r')
assert len(_mz_all) == len(_meta) == len(_in_all)
for i, (md, pr, ad, smi) in enumerate(zip(_meta.ionization_mode.astype(str), _meta.precursor_mz.astype(float), _meta.adduct.astype(str), _meta.normalized_smiles.astype(str))):
    a, b = _nx.asarray(_mz_all[i], float), _nx.asarray(_in_all[i], float)
    k = (a > 0) & (b > 0)
    a, b = a[k], b[k]
    if len(a) >= 3:
        o = _nx.argsort(a)
        mode = 1 if 'pos' in md.lower() else -1
        _refs.append((mode, xl_nm(pr, ad, mode), ad, a[o], b[o], smi))
_n_a = len(_refs)
_mb = _xl_one('spectra.parquet')
if _mb and 'massbank' in _mb.lower():
    _d = pd.read_parquet(_mb, columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    _d = _d[(~_d.is_casmi_subset.astype(bool)) & _d.smiles.notna()]
    for md, em, smi, a, b in zip(_d.ion_mode.astype(str), _d.exact_mass.astype(float), _d.smiles.astype(str), _d.mzs, _d.intensities):
        mode = 1 if 'pos' in md.lower() else -1
        a, b = _nx.asarray(a, float), _nx.asarray(b, float)
        k = (a > 0) & (b > 0)
        a, b = a[k], b[k]
        if len(a) >= 3:
            o = _nx.argsort(a)
            _refs.append((mode, em, '[M+H]+' if mode == 1 else '[M-H]-', a[o], b[o], smi))
_refs.sort(key=lambda r: r[1])
_prec = _nx.array([r[1] for r in _refs])
print('EXTLIB refs', _n_a, len(_refs) - _n_a, flush=True)
_shx.copyfile('submission.csv', 'submission_a0.csv')
_full = pd.read_csv('submission_a0.csv')
_t = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
_q = {}
for r in _t.to_dict('records'):
    m = _nx.asarray(json.loads(r['ms2_mzs']) if isinstance(r['ms2_mzs'], str) else r['ms2_mzs'], float)
    it = _nx.asarray(json.loads(r['ms2_normalized_intensities']) if isinstance(r['ms2_normalized_intensities'], str) else r['ms2_normalized_intensities'], float)
    pr = float(r['precursor_mz'])
    k = (m > 0) & (it > 0) & (m <= pr + 0.5)
    o = _nx.argsort(m[k])
    mode = 1 if 'pos' in str(r['ionization_mode']).lower() else -1
    _q.setdefault(str(r['molecule_id']), []).append((mode, xl_nm(pr, str(r['adduct']), mode), str(r['adduct']), m[k][o], it[k][o]))
from rdkit import Chem as _Chx
from rdkit.Chem.Descriptors import ExactMolWt as _emx
_kx = {}
def _kxq(s):
    if s not in _kx:
        m = _Chx.MolFromSmiles(s)
        _kx[s] = (_Chx.MolToInchiKey(m)[:14], float(_emx(m))) if m is not None else (None, None)
    return _kx[s]
_st = dict(rows=0, protected=0, tier1=0, tier2=0, tier3=0, mass_reject=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [x for x in str(s).split(';') if x]
    b = BASE.get(str(m), BASE.get(m))
    if b is not None and float(b[2]) >= XL_LIB_TAU:
        _st['protected'] += 1
        _rows.append((m, s))
        continue
    best = (0.0, 0, None, 0.0)
    for mode, qnm, qad, qm, qi in _q.get(str(m), []):
        tol = qnm * XL_PPM * 1e-6 + XL_PDA
        for ri in range(_nx.searchsorted(_prec, qnm - tol, 'left'), _nx.searchsorted(_prec, qnm + tol, 'right')):
            r = _refs[ri]
            if r[0] != mode or not xl_compat(qad, r[2]):
                continue
            c_, n = xl_cos(qm, qi, r[3], r[4])
            if n >= XL_K and c_ > best[0]:
                best = (c_, n, r[5], qnm)
    new = toks
    cos, _, msmi, qnm = best
    if msmi is not None and cos >= XL_TAU3:
        mk, mm = _kxq(msmi)
        keys = [_kxq(x)[0] for x in toks]
        if mm is None or abs(mm - qnm) / qnm > 15e-6:
            _st['mass_reject'] += 1
        elif cos >= XL_TAU:
            if keys[:1] != [mk]:
                _st['tier1'] += 1
                rest = [x for x, kk in zip(toks, keys) if kk != mk]
                hit = toks[keys.index(mk)] if mk in keys else msmi
                new = ([hit] + rest)[:25]
        elif cos >= XL_TAU2:
            if mk not in keys[:2]:
                _st['tier2'] += 1
                rest = [x for x, kk in zip(toks[1:], keys[1:]) if kk != mk]
                hit = toks[keys.index(mk)] if mk in keys else msmi
                new = (toks[:1] + [hit] + rest)[:25]
        elif mk in keys[2:]:
            _st['tier3'] += 1
            rest = [x for x, kk in zip(toks[1:], keys[1:]) if kk != mk]
            new = (toks[:1] + [toks[keys.index(mk)]] + rest)[:25]
    _rows.append((m, ';'.join(new)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert _fs.smiles.str.split(';').map(len).max() <= 25
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('EXTLIB2 APPLIED:', json.dumps(_st), flush=True)
'''

PCINS_CELL = '''# PC-INSERT (kratosyan, EXPERIMENTS §84): where the library gate kept PubChem out (lib_max >= 0.90), the first two PubChem
# candidates not already in the list go to place 5. Pseudotests: R1t +0.008, R1l +0.008, R1n 0; never negative there.
import shutil as _shp
from rdkit import Chem as _Chp
PI_POS, PI_N, PI_LIB = 5, 2, 0.90
_shp.copyfile('submission.csv', 'submission_a0xl.csv')
_full = pd.read_csv('submission_a0xl.csv')
_kp = {}
def _kpq(s):
    if s not in _kp:
        m = _Chp.MolFromSmiles(s)
        _kp[s] = _Chp.MolToInchiKey(m)[:14] if m is not None else None
    return _kp[s]
_st = dict(rows=0, gated=0, inserted=0, molecules=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [x for x in str(s).split(';') if x]
    b = BASE.get(str(m), BASE.get(m))
    if b is None or float(b[2]) < PI_LIB:
        _rows.append((m, s))
        continue
    _st['gated'] += 1
    keys = {_kpq(x) for x in toks}
    pcv = PC.get(str(m), PC.get(m)) or {}
    ins = []
    for x in list(pcv.get('pc', []))[:PI_N]:
        kx = _kpq(x)
        if kx and kx not in keys:
            ins.append(x)
            keys.add(kx)
    if ins:
        _st['inserted'] += len(ins)
        _st['molecules'] += 1
        real, fill = [x for x in toks if x != 'CCO'], [x for x in toks if x == 'CCO']
        toks = (real[:PI_POS - 1] + ins + real[PI_POS - 1:] + fill)[:25]
    _rows.append((m, ';'.join(toks)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert _fs.smiles.str.split(';').map(len).max() <= 25
assert all(a.split(';')[:PI_POS - 1] == b.split(';')[:PI_POS - 1] for a, b in zip(_fs.smiles, _full.smiles))
_fs.to_csv('submission.csv', index=False)
open('lb_probe_pc.json', 'w').write(json.dumps(_st))
print('PC-INSERT APPLIED:', json.dumps(_st), flush=True)
'''

PC100_AT = "    PC = json.load(open('/kaggle/working/pc_lists.json'))\n"
PC100_ADD = '''    PC100 = {}                           # PC-DEEP (kratosyan, EXPERIMENTS §84): the channel now lists 100 by f.z; the
    for _m, _v in PC.items():            # pipeline keeps reading the first 25 (= the K 25 list), PC100 keeps all
        PC100[_m] = {_k: list(_v.get(_k) or []) for _k in ('pc', 'pc_fz', 'pc_keys')}
        for _k in ('pc', 'pc_fz', 'pc_keys'):
            if isinstance(_v.get(_k), list):
                _v[_k] = _v[_k][:25]
'''

PCDEEP_CELL = '''# PC-DEEP (kratosyan, EXPERIMENTS §84): the 100 best PubChem structures by f.z (not already in the list) go through
# ICEBERG and GLACIER (the notebook's runners, same site); the best by z(f.z) + z(ICE) + z(GL) goes to place 3.
# Pseudotest (61 molecules, top-100 isomers): +0.013 at place 3, -0.05 at place 1.
import shutil as _shd, numpy as _nd
from rdkit import Chem as _Chd
PD_N, PD_POS, PD_ICE_BUDGET, PD_GL_BUDGET = 1, 3, 2400.0, 1500.0
_shd.copyfile('submission.csv', 'submission_a0xl.csv')
_full = pd.read_csv('submission_a0xl.csv')
_kd = {}
def _kdq(s):
    if s not in _kd:
        m = _Chd.MolFromSmiles(s)
        _kd[s] = _Chd.MolToInchiKey(m)[:14] if m is not None else None
    return _kd[s]
def _zd(v):
    v = _nd.asarray(v, float)
    ok = _nd.isfinite(v)
    if ok.sum() < 2:
        return _nd.zeros(len(v))
    return _nd.where(ok, (v - _nd.nanmean(v[ok])) / (_nd.nanstd(v[ok]) + 1e-9), -3.0)
_te_d = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
_cands, _fz = {}, {}
for m, s in zip(_full.molecule_id, _full.smiles):
    p = PC100.get(str(m), PC100.get(m)) if isinstance(globals().get('PC100'), dict) else None
    if not p or not p.get('pc'):
        continue
    have = {_kdq(x) for x in str(s).split(';') if x}
    keep, seen = [], set()
    for x, f in zip(p['pc'], p.get('pc_fz') or [float('nan')] * len(p['pc'])):
        k = _kdq(x)
        if k and k not in have and k not in seen:
            keep.append((x, f))
            seen.add(k)
    if keep:
        _cands[str(m)] = [x for x, _ in keep]
        _fz[str(m)] = [f for _, f in keep]
_st = dict(rows=len(_full), molecules=len(_cands), cands=sum(len(v) for v in _cands.values()), ice=0, gl=0, inserted=0)
_ice, _gl = {}, {}
if _cands:
    _items = ice_fuse.build_ice_input(_te_d, _cands)
    _ice = ice_fuse.run_ice(ICE_PKG, _items, workdir='/kaggle/working/ice_work_deep', device='cuda', budget_s=PD_ICE_BUDGET,
                            site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])
    _gli = [dict(it, spectra=[x for x in it['spectra'] if x.get('adduct') == '[M+H]+']) for it in _items]
    _gli = [it for it in _gli if it['spectra']]
    _gl = gl_fuse.run_gl(GL_PKG, _gli, workdir='/kaggle/working/gl_work_deep', device='cuda', budget_s=PD_GL_BUDGET,
                         site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
    _st['ice'] = sum(v is not None for d in _ice.values() for v in d.values())
    _st['gl'] = sum(v is not None for d in _gl.values() for v in d.values())
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    c = _cands.get(str(m))
    toks = [x for x in str(s).split(';') if x]
    if c and (_ice.get(str(m)) or _gl.get(str(m))):
        iv = [(_ice.get(str(m)) or {}).get(x) for x in c]
        gv = [(_gl.get(str(m)) or {}).get(x) for x in c]
        sc = _zd(_fz[str(m)]) + _zd([_nd.nan if v is None else v for v in iv]) + _zd([_nd.nan if v is None else v for v in gv])
        best = [c[i] for i in _nd.argsort(-sc, kind='stable')[:PD_N]]
        real, fill = [x for x in toks if x != 'CCO'], [x for x in toks if x == 'CCO']
        toks = (real[:PD_POS - 1] + best + real[PD_POS - 1:] + fill)[:25]
        _st['inserted'] += 1
    _rows.append((m, ';'.join(toks)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert _fs.smiles.str.split(';').map(len).max() <= 25
assert all(a.split(';')[:PD_POS - 1] == b.split(';')[:PD_POS - 1] for a, b in zip(_fs.smiles, _full.smiles))
_fs.to_csv('submission.csv', index=False)
open('lb_probe_deep.json', 'w').write(json.dumps(_st))
print('PC-DEEP APPLIED:', json.dumps(_st), flush=True)
'''


def patch_pc100(nb: dict) -> None:
    """PubChem channel lists 100 by f.z (K 25 -> 100 in probe_core2); PC keeps the first 25, PC100 all of them."""
    hits = [c for c in nb["cells"] if "\\nK = 25" in "".join(c["source"]) and PC100_AT in "".join(c["source"])]
    assert len(hits) == 1, len(hits)
    src = "".join(hits[0]["source"])
    assert src.count("\\nK = 25") == 1 and src.count(PC100_AT) == 1
    src = src.replace("\\nK = 25", "\\nK = 100").replace(PC100_AT, PC100_AT + PC100_ADD)
    hits[0]["source"] = src.splitlines(keepends=True)

MSF_RUNNER = r"""# MSFUSE runner (kratosyan, EXPERIMENTS §87): FPNet A+B logits as the PubChem channel, isomers of the leader formula from
# the PubChem store, f.z, top-N. usage: msf_runner.py V3CODE V3MOD POOL_DIR PC_DIR TEST IN_JSON OUT_JSON N_WORKERS TOPN
import os, sys, json, time, glob, re
import numpy as np, pandas as pd
V3CODE, V3MOD, POOL_DIR, PC_DIR, TEST, INP, OUT, NW, TOPN = sys.argv[1:10]
NW, TOPN = int(NW), int(TOPN)
sys.path.insert(0, V3CODE); sys.path.insert(0, '/kaggle/working')
import torch
import probe_core2 as pc
from casmi import fpnet, chem
T0 = time.time()
MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163, F=18.99840322,
            Cl=34.96885268, Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965)
def fmass(f):
    t = 0.0
    for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if e not in MONO:
            return None
        t += MONO[e] * (int(n) if n else 1)
    return t
W = {}
def init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    W.update(m=np.load(os.path.join(PC_DIR, 'pc_mass.npy'), mmap_mode='r'), o=np.load(os.path.join(PC_DIR, 'pc_off.npy'), mmap_mode='r'),
             b=np.load(os.path.join(PC_DIR, 'pc_smiles.npy'), mmap_mode='r'), bits=np.load(os.path.join(POOL_DIR, 'fp_bits.npy')))
def work(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mid, formula, z = task
    mass = fmass(formula) if formula else None
    if mass is None:
        return mid, []
    a, b = int(np.searchsorted(W['m'], mass - 5e-4)), int(np.searchsorted(W['m'], mass + 5e-4, 'right'))
    best = {}
    for i in range(a, min(b, a + 30000)):
        s = bytes(W['b'][W['o'][i]:W['o'][i + 1]]).decode('ascii', 'replace')
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        sc = float(np.asarray(fp)[W['bits']].astype(np.float32) @ z)
        if sc > best.get(k, (-1e18, ''))[0]:
            best[k] = (sc, s)
    top = sorted(best.values(), key=lambda x: -x[0])[:TOPN]
    return mid, [[s, round(f, 5)] for f, s in top]
if __name__ == '__main__':
    lead = json.load(open(INP))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank(sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt'))), device=dev)
    te = pd.read_parquet(TEST)
    tasks = []
    for mid, sub in te.groupby('molecule_id', sort=False):
        if str(mid) not in lead:
            continue
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            z = pc.molecule_logits(bank, spectra[:16])
        except Exception as e:
            print('MSF logits error', mid, repr(e), flush=True)
            z = None
        if z is not None:
            tasks.append((str(mid), lead[str(mid)], np.asarray(z, np.float32)))
    del bank
    torch.cuda.empty_cache()
    print('MSF logits', len(tasks), f'{time.time() - T0:.0f}s', flush=True)
    import multiprocessing as mp
    res = {}
    with mp.get_context('fork').Pool(NW, initializer=init) as P:
        for k, (mid, top) in enumerate(P.imap_unordered(work, tasks, chunksize=1)):
            res[mid] = top
            if (k + 1) % 25 == 0:
                print('MSF isomers', k + 1, f'{time.time() - T0:.0f}s', flush=True)
                json.dump(res, open(OUT + '.part', 'w'))
                os.replace(OUT + '.part', OUT)
    json.dump(res, open(OUT, 'w'))
    print('MSF runner done', len(res), f'{time.time() - T0:.0f}s', flush=True)
"""

MSFUSE_CELL = """# MSFUSE (kratosyan, EXPERIMENTS §87): isomers of the leader formula from the PubChem store ranked by FPNet f.z (top 500), then
# MSNet (our October model, casmi-msnet-model + code casmi-code-gnn) on them; the top 10 by z(f.z) + z(MSNet) are fused with the
# list by RRF (k 10, weight 0.25). Pseudotests with the leader formula: R1t +0.033, R1l +0.072, R1n -0.009. v2: code dataset
# is flat (package files at its root) -> linked as msf_code/casmi; runner saves every 25 molecules; lib_max >= 0.95 skipped.
import shutil as _shf, subprocess as _spf, numpy as _nf
from rdkit import Chem as _Chf
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _cff
MF_K, MF_W, MF_TOPN, MF_TOP, MF_LIB_SKIP = 10, 0.25, 500, 10, 0.95
_shf.copyfile('submission.csv', 'submission_a0xl.csv')
_full = pd.read_csv('submission_a0xl.csv')
_kf = {}
def _kfq(s):
    if s not in _kf:
        m = _Chf.MolFromSmiles(s)
        _kf[s] = (_Chf.MolToInchiKey(m)[:14], _cff(m)) if m is not None else (None, None)
    return _kf[s]
_lead = {}
for m, s in zip(_full.molecule_id, _full.smiles):
    t = [x for x in str(s).split(';') if x and x != 'CCO']
    b = BASE.get(str(m), BASE.get(m))
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN') and b is not None and float(b[2]) >= MF_LIB_SKIP:
        continue                         # the commit has only library copies: there the stage runs on all of them
    if t and _kfq(t[0])[1]:
        _lead[str(m)] = _kfq(t[0])[1]
json.dump(_lead, open('/kaggle/working/msf_in.json', 'w'))
open('/kaggle/working/msf_runner.py', 'w').write(MSF_RUNNER)
_st = dict(rows=len(_full), lead=len(_lead), pc=0, ms=0, fused=0, changed=0, first_changed=0)
_pcl, _ms = {}, {}
try:
    _r = _spf.run([sys.executable, '/kaggle/working/msf_runner.py', V3CODE, V3MOD, POOL_DIR, PC_DIR, os.path.join(COMP, 'test.parquet'),
                   '/kaggle/working/msf_in.json', '/kaggle/working/msf_pc.json', '4', str(MF_TOPN)], capture_output=True, text=True, timeout=7200)
    print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as e:
    print('MSFUSE runner stopped (partial results are used):', repr(e), flush=True)
try:
    _pcl = json.load(open('/kaggle/working/msf_pc.json'))
    _st['pc'] = sum(1 for v in _pcl.values() if v)
    json.dump({m: [x for x, _ in v] for m, v in _pcl.items() if v}, open('/kaggle/working/msf_cands.json', 'w'))
    _pkg = os.path.dirname(find('msnet_infer.py'))
    assert os.path.isfile(os.path.join(_pkg, 'msnet.py')) and os.path.isfile(os.path.join(_pkg, 'molgraph.py')), _pkg
    _code = '/kaggle/working/msf_code'
    os.makedirs(_code, exist_ok=True)
    if not os.path.lexists(os.path.join(_code, 'casmi')):
        os.symlink(_pkg, os.path.join(_code, 'casmi'))
    _mdir = os.path.dirname(find('msnet_f0.pt'))
    _r = _spf.run([sys.executable, '-m', 'casmi.msnet_infer', '--models', _mdir, '--test', os.path.join(COMP, 'test.parquet'),
                   '--cands', '/kaggle/working/msf_cands.json', '--out', '/kaggle/working/msf_ms.json', '--device', 'cuda', '--jobs', '4'],
                  capture_output=True, text=True, timeout=4200, cwd='/tmp', env=dict(os.environ, PYTHONPATH=_code))
    print(_r.stdout[-1500:], _r.stderr[-1500:], flush=True)
    _ms = json.load(open('/kaggle/working/msf_ms.json'))
    _st['ms'] = len(_ms)
except Exception as e:
    print('MSFUSE stage failed -> A0xl lists kept:', repr(e), flush=True)
def _zf(v):
    v = _nf.asarray(v, float)
    ok = _nf.isfinite(v)
    return _nf.where(ok, (v - _nf.nanmean(v[ok])) / (_nf.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else _nf.zeros(len(v))
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    toks = [x for x in str(s).split(';') if x]
    real, fill = [x for x in toks if x != 'CCO'], [x for x in toks if x == 'CCO']
    c = _pcl.get(str(m)) or []
    d = _ms.get(str(m)) or {}
    if c and d:
        sm = [x for x, _ in c]
        comb = _zf([f for _, f in c]) + _zf([_nf.nan if d.get(x) is None else d.get(x) for x in sm])
        ranked = [sm[i] for i in _nf.argsort(-comb, kind='stable')[:MF_TOP]]
        sc, rep = {}, {}
        for i, x in enumerate(real):
            k = _kfq(x)[0] or x
            rep.setdefault(k, x)
            sc[k] = sc.get(k, 0.0) + 1.0 / (MF_K + i + 1)
        for i, x in enumerate(ranked):
            k = _kfq(x)[0] or x
            rep.setdefault(k, x)
            sc[k] = sc.get(k, 0.0) + MF_W / (MF_K + i + 1)
        new = [rep[k] for k in sorted(sc, key=lambda k: -sc[k])][:25]
        new = (new + fill)[:max(len(toks), len(new))][:25]
        _st['fused'] += 1
        _st['changed'] += int(new != toks)
        _st['first_changed'] += int(new[:1] != toks[:1])
        toks = new
    _rows.append((m, ';'.join(toks)))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
assert _fs.smiles.str.split(';').map(len).max() <= 25
_fs.to_csv('submission.csv', index=False)
open('lb_probe_msf.json', 'w').write(json.dumps(_st))
print('MSFUSE APPLIED:', json.dumps(_st), flush=True)
"""

MSA_RUNNER = r"""# MSFUSE standalone runner (kratosyan, EXPERIMENTS §92): FPNet H (casmi-msfuse-assets) on the test spectra, isomers of the
# leader formula from the PubChem store already attached to the base notebook, f.z with the e1 raw fingerprint, top-N.
# usage: msa_runner.py ASSETS PC_DIR TEST IN_JSON OUT_JSON N_WORKERS TOPN
import os, sys, json, time, re
import numpy as np, pandas as pd
ASSETS, PC_DIR, TEST, INP, OUT, NW, TOPN = sys.argv[1:8]
NW, TOPN = int(NW), int(TOPN)
import glob as _g
_hits = sorted(_g.glob(os.path.join(ASSETS, '**', 'e1', 'fpnet.py'), recursive=True), key=len)
assert _hits, 'no e1/fpnet.py in the assets'
_pkg = os.path.dirname(os.path.dirname(_hits[0]))         # the folder that holds e1/ (Kaggle may flatten the uploaded zip)
if os.path.basename(_pkg) == 'casmi':
    sys.path.insert(0, os.path.dirname(_pkg))
else:
    os.makedirs('/tmp/msa_pkg', exist_ok=True)
    if not os.path.lexists('/tmp/msa_pkg/casmi'):
        os.symlink(_pkg, '/tmp/msa_pkg/casmi')
    sys.path.insert(0, '/tmp/msa_pkg')
import torch
from casmi.e1 import fpnet, chem
from casmi.e1.spectra import merge_spectra
T0 = time.time()
MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163, F=18.99840322,
            Cl=34.96885268, Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965)
def fmass(f):
    t = 0.0
    for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if e not in MONO:
            return None
        t += MONO[e] * (int(n) if n else 1)
    return t
def arr(v):
    return np.asarray(json.loads(v) if isinstance(v, str) else v, np.float32)
def query_logits(bank, spectra, max_spec=16):
    spectra = spectra[:max_spec]
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']), ce=float(s['ce']) if ce_ok else 0.0,
                            ce_known=1.0 if ce_ok else 0.0, n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s['mode'] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
        prec = float(np.median([s['prec'] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
        ads = [s['adduct'] for s in grp]
        ad = max(ads, key=ads.count)      # 20.11 (§149): max(set(...)) при равенстве частот зависел от хеш-сида (тот же дефект, что §48)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad), ce=float(np.mean(ces)) if ces else 0.0,
                            ce_known=1.0 if ces else 0.0, n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return 0.5 * (zs.mean(0) + zm.mean(0))
W = {}
def init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    W.update(m=np.load(os.path.join(PC_DIR, 'pc_mass.npy'), mmap_mode='r'), o=np.load(os.path.join(PC_DIR, 'pc_off.npy'), mmap_mode='r'),
             b=np.load(os.path.join(PC_DIR, 'pc_smiles.npy'), mmap_mode='r'), bits=np.load(os.path.join(ASSETS, 'msf_fp_bits.npy')).astype(np.int64))
def work(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mid, formula, z = task
    st = dict(window=0, parse=0, formula=0, fp_none=0, ok=0, err='')
    mass = fmass(formula) if formula else None
    if mass is None:
        return mid, [], st
    a, b = int(np.searchsorted(W['m'], mass - 5e-4)), int(np.searchsorted(W['m'], mass + 5e-4, 'right'))
    st['window'] = b - a
    best = {}
    for i in range(a, min(b, a + 30000)):
        s = bytes(W['b'][W['o'][i]:W['o'][i + 1]]).decode('ascii', 'replace')
        m = Chem.MolFromSmiles(s)
        if m is None:
            st['parse'] += 1
            continue
        if CalcMolFormula(m) != formula:
            st['formula'] += 1
            continue
        fp = chem.raw_fingerprint(s)
        if fp is None:
            st['fp_none'] += 1
            if not st['err']:
                try:
                    for nm, gg in chem._fp_gens().items():
                        gg.GetFingerprintAsNumPy(m)
                    from rdkit.Chem import MACCSkeys
                    list(MACCSkeys.GenMACCSKeys(m))
                    st['err'] = 'no error on recompute'
                except Exception as e:
                    st['err'] = repr(e)[:300]
            continue
        st['ok'] += 1
        k = Chem.MolToInchiKey(m)[:14]
        sc = float(np.asarray(fp)[W['bits']].astype(np.float32) @ z)
        if sc > best.get(k, (-1e18, ''))[0]:
            best[k] = (sc, s)
    top = sorted(best.values(), key=lambda x: -x[0])[:TOPN]
    return mid, [[s, round(f, 5)] for f, s in top], st
if __name__ == '__main__':
    lead = json.load(open(INP))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank([os.path.join(ASSETS, 'msf_fpnet_H.pt')], device=dev)
    te = pd.read_parquet(TEST)
    tasks = []
    for mid, sub in te.groupby('molecule_id', sort=False):
        if str(mid) not in lead:
            continue
        sp = []
        for r in sub.itertuples():
            ce = arr(r.collision_energy_ev) if r.collision_energy_ev is not None else np.zeros(0)
            sp.append(dict(mz=arr(r.ms2_mzs), it=arr(r.ms2_normalized_intensities), prec=float(r.precursor_mz), adduct=str(r.adduct),
                           ce=float(np.mean(ce)) if len(ce) else None, ce_n=max(len(ce), 1),
                           mode=1 if str(r.ionization_mode).lower().startswith('pos') else -1))
        try:
            z = query_logits(bank, sp)
        except Exception as e:
            print('MSA logits error', mid, repr(e), flush=True)
            continue
        tasks.append((str(mid), lead[str(mid)], np.asarray(z, np.float32)))
    del bank
    torch.cuda.empty_cache()
    print('MSA logits', len(tasks), f'{time.time() - T0:.0f}s', flush=True)
    import multiprocessing as mp
    res = {}
    with mp.get_context('fork').Pool(NW, initializer=init) as P:
        agg, errs = {}, []
        for k, (mid, top, st) in enumerate(P.imap_unordered(work, tasks, chunksize=1)):
            res[mid] = top
            for kk, vv in st.items():
                if kk == 'err':
                    if vv and len(errs) < 3:
                        errs.append(vv)
                else:
                    agg[kk] = agg.get(kk, 0) + vv
            if (k + 1) % 25 == 0:
                print('MSA isomers', k + 1, f'{time.time() - T0:.0f}s', flush=True)
                json.dump(res, open(OUT + '.part', 'w'))
                os.replace(OUT + '.part', OUT)
    json.dump(res, open(OUT, 'w'))
    print('MSA stats', json.dumps(agg), 'errors', errs, flush=True)
    import rdkit
    print('MSA rdkit', rdkit.__version__, 'runner done', len(res), f'{time.time() - T0:.0f}s', flush=True)
"""

MSFUSE_SA_CELL = """# MSFUSE standalone (kratosyan, EXPERIMENTS §92): on any base notebook's final submission.csv. Isomers of the leader formula
# from the PubChem store of the base (pc_smiles.npy), FPNet H top 500 by f.z, MSNet with PubChem negatives + DANN (casmi-msnet-dann),
# top 10 by z(f.z) + z(MSNet) fused with the list by RRF (k 10, weight 0.25). Our files carry unique names (msf_*), so the base
# notebook's own lookups (pc_*, pool_*, fp_bits.npy, final_model.pt) are untouched. Any failure keeps the base list.
import os as _osa, sys as _sya, json as _jsa, glob as _gsa, shutil as _shsa, subprocess as _spa
import numpy as _nsa, pandas as _pdsa
from rdkit import Chem as _Chsa
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _cfsa
SA_K, SA_W, SA_TOPN, SA_TOP = 10, __SA_W__, 500, 10
SA_FREEZE = __SA_FREEZE__   # True: the base leader stays first, only places 2-25 are fused (EXPERIMENTS §94)
def _fsa(pat):
    h = sorted(_gsa.glob('/kaggle/input/**/' + pat, recursive=True), key=len)
    if not h:
        raise FileNotFoundError(pat)
    return h[0]
_W = '/kaggle/working'
_shsa.copyfile(_W + '/submission.csv', _W + '/submission_base.csv')
_full = _pdsa.read_csv(_W + '/submission_base.csv')
_test = sorted([p for p in _gsa.glob('/kaggle/input/**/test.parquet', recursive=True)], key=lambda p: ('mass-spectra' not in p.lower(), len(p)))[0]
_kfa = {}
def _ksa(s):
    if s not in _kfa:
        m = _Chsa.MolFromSmiles(s)
        _kfa[s] = (_Chsa.MolToInchiKey(m)[:14], _cfsa(m)) if m is not None else (None, None)
    return _kfa[s]
_lead = {}
for m, s in zip(_full.molecule_id, _full.smiles):
    t = [x for x in str(s).split(';') if x and x != 'CCO']
    if t and _ksa(t[0])[1]:
        _lead[str(m)] = _ksa(t[0])[1]
_placeholder = all(str(x).split(';')[0] == 'CO' for x in _full.smiles)   # the fast commit writes 'CO;CCO;...' for every row
if _placeholder and not _osa.getenv('KAGGLE_IS_COMPETITION_RERUN'):   # no isomers of CH4O in the store -> exercise the stage on
    _vis = list(dict.fromkeys(_pdsa.read_parquet(_test, columns=['molecule_id']).molecule_id.astype(str)))[:12]   # 12 visible
    _lead = {m: 'C9H11NO2' for m in _vis}                 # molecules with a fixed real formula; real lists are never touched by this
_sta_place = _placeholder
_jsa.dump(_lead, open(_W + '/msa_in.json', 'w'))
open(_W + '/msa_runner.py', 'w').write(MSA_RUNNER)
_sta = dict(rows=len(_full), lead=len(_lead), placeholder=bool(_sta_place), pc=0, ms=0, fused=0, changed=0, first_changed=0)
_pcs, _mss = {}, {}
try:
    _assets = _osa.path.dirname(_fsa('msf_fp_bits.npy'))
    _pcdir = _osa.path.dirname(_fsa('pc_smiles.npy'))
    _r = _spa.run([_sya.executable, _W + '/msa_runner.py', _assets, _pcdir, _test, _W + '/msa_in.json', _W + '/msa_pc.json', '4', str(SA_TOPN)],
                  capture_output=True, text=True, timeout=7200)
    print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as e:
    print('MSFUSE-SA runner stopped (partial results are used):', repr(e), flush=True)
try:
    _pcs = _jsa.load(open(_W + '/msa_pc.json'))
    _sta['pc'] = sum(1 for v in _pcs.values() if v)
    _jsa.dump({m: [x for x, _ in v] for m, v in _pcs.items() if v}, open(_W + '/msa_cands.json', 'w'))
    _pkg = _osa.path.dirname(_fsa('msnet_infer.py'))
    _code = _W + '/msa_code'
    _osa.makedirs(_code, exist_ok=True)
    if not _osa.path.lexists(_code + '/casmi'):
        _osa.symlink(_pkg, _code + '/casmi')
    _r = _spa.run([_sya.executable, '-m', 'casmi.msnet_infer', '--models', _osa.path.dirname(_fsa('msnet_f0.pt')), '--test', _test,
                   '--cands', _W + '/msa_cands.json', '--out', _W + '/msa_ms.json', '--device', 'cuda', '--jobs', '4'],
                  capture_output=True, text=True, timeout=4200, cwd='/tmp', env=dict(_osa.environ, PYTHONPATH=_code))
    print(_r.stdout[-1500:], _r.stderr[-1500:], flush=True)
    _mss = _jsa.load(open(_W + '/msa_ms.json'))
    _sta['ms'] = len(_mss)
except Exception as e:
    print('MSFUSE-SA stage failed -> base lists kept:', repr(e), flush=True)
def _zsa(v):
    v = _nsa.asarray(v, float)
    ok = _nsa.isfinite(v)
    return _nsa.where(ok, (v - _nsa.nanmean(v[ok])) / (_nsa.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else _nsa.zeros(len(v))
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    toks = [x for x in str(s).split(';') if x]
    real, fill = [x for x in toks if x != 'CCO'], [x for x in toks if x == 'CCO']
    c = _pcs.get(str(m)) or []
    d = _mss.get(str(m)) or {}
    if c and d:
        sm = [x for x, _ in c]
        comb = _zsa([f for _, f in c]) + _zsa([_nsa.nan if d.get(x) is None else d.get(x) for x in sm])
        ranked = [sm[i] for i in _nsa.argsort(-comb, kind='stable')[:SA_TOP]]
        sc, rep = {}, {}
        for i, x in enumerate(real):
            k = _ksa(x)[0] or x
            rep.setdefault(k, x)
            sc[k] = sc.get(k, 0.0) + 1.0 / (SA_K + i + 1)
        for i, x in enumerate(ranked):
            k = _ksa(x)[0] or x
            rep.setdefault(k, x)
            sc[k] = sc.get(k, 0.0) + SA_W / (SA_K + i + 1)
        order = sorted(sc, key=lambda k: -sc[k])
        if SA_FREEZE and real:
            k0 = _ksa(real[0])[0] or real[0]
            order = [k0] + [k for k in order if k != k0]
        new = [rep[k] for k in order][:25]
        new = (new + fill)[:max(len(toks), len(new))][:25]
        _sta['fused'] += 1
        _sta['changed'] += int(new != toks)
        _sta['first_changed'] += int(new[:1] != toks[:1])
        toks = new
    _rows.append((m, ';'.join(toks)))
_fs = _pdsa.DataFrame(_rows, columns=['molecule_id', 'smiles'])
assert len(_fs) == len(_full) and _fs.molecule_id.is_unique and _fs.smiles.notna().all() and (_fs.smiles != '').all()
assert _fs.smiles.str.split(';').map(len).max() <= 25
_fs.to_csv(_W + '/submission.csv', index=False)
open(_W + '/lb_probe_msf.json', 'w').write(_jsa.dumps(_sta))
print('MSFUSE-SA APPLIED:', _jsa.dumps(_sta), flush=True)
"""


MSNET_DS = {"dann": ["kratosyan/casmi-code-gnn", "kratosyan/casmi-msnet-dann"],
            "dreams": ["kratosyan/casmi-code-dreams", "kratosyan/casmi-msnet-dreams"]}   # code + model: exactly one pair attached


def build_fork_ms(base_dir: Path, slug: str, out: Path, freeze: bool = False, w: float = 0.25, msnet: str = "dann") -> Path:
    """Base notebook (a kernel folder) + MSA_RUNNER + MSFUSE_SA_CELL as its last cells; datasets with unique file names added.
    freeze: the base leader is kept at place 1 and only places 2-25 are fused (k 10, weight w)."""
    nbf = next(base_dir.glob("*.ipynb"))
    nb = json.loads(nbf.read_text())
    meta = json.loads((base_dir / "kernel-metadata.json").read_text())
    sa = MSFUSE_SA_CELL.replace("__SA_W__", repr(float(w))).replace("__SA_FREEZE__", str(bool(freeze)))
    for src in ("MSA_RUNNER = " + repr(MSA_RUNNER) + "\n", sa):
        nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True)))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True,
                dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-msfuse-assets"] + MSNET_DS[msnet])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return out

SHIFT = '''# ELECTRON-SHIFT (kratosyan, EXPERIMENTS §70): OURS reads a copy of the test with +0.000548 Da on positive m/z, the convention of train.
import json as _je, os as _oe
def electron_shift(df, d=0.000548):
    def up(v):
        if isinstance(v, str):
            return _je.dumps([round(x + d, 6) for x in _je.loads(v)])
        return [x + d for x in v]
    pos = df.ionization_mode.astype(str).str.lower().str.startswith('pos')
    out = df.copy()
    out['ms2_mzs'] = [up(v) if p else v for v, p in zip(df.ms2_mzs, pos)]
    out['precursor_mz'] = [type(v)(float(v) + d) if p else v for v, p in zip(df.precursor_mz, pos)]
    return out, int(pos.sum())
def electron_comp(comp, dst='/kaggle/working/ours_comp'):
    _oe.makedirs(dst, exist_ok=True)
    for f in _oe.listdir(comp):
        if f != 'test.parquet' and not _oe.path.exists(_oe.path.join(dst, f)):
            _oe.symlink(_oe.path.join(comp, f), _oe.path.join(dst, f))
    t, n = electron_shift(pd.read_parquet(_oe.path.join(comp, 'test.parquet')))
    t.to_parquet(_oe.path.join(dst, 'test.parquet'))
    print('ELECTRON-SHIFT rows', n, 'of', len(t), flush=True)
    return dst
'''
OURS_ENV = "CASMI_DATA=COMP"


def cell(mode: str) -> str:
    if mode == "mass":
        return MASS_CELL
    if mode in ("stk", "stkf"):
        return (ROOT / "scripts" / "stack_core.py").read_text() + STACK_CELL.replace("__FREEZE__", str(mode == "stkf"))
    if mode == "xl":
        return EXTLIB_CELL
    if mode == "xl2":
        return EXTLIB2_CELL
    if mode == "ovl":
        return OVERLAY_CELL.replace("{{", "{").replace("}}", "}")
    if mode in ("rev", "pos", "neg"):
        return SLICE_CELL.format(mode=mode)
    if mode.startswith("d") and mode[1:] in CHANNELS:
        return DISAGREE_CELL.format(mode=mode[1:], source=CHANNELS[mode[1:]])
    return CHANNEL_CELL.format(mode=mode, source=CHANNELS[mode]) if mode in CHANNELS else CELL.format(mode=mode)


def patch_ours(nb: dict) -> None:
    """The OURS stage reads the shifted copy; every other stage keeps COMP."""
    hits = [c for c in nb["cells"] if OURS_ENV in "".join(c["source"])]
    assert len(hits) == 1
    src = "".join(hits[0]["source"])
    assert src.count(OURS_ENV) == 1
    hits[0]["source"] = (SHIFT + src.replace(OURS_ENV, "CASMI_DATA=electron_comp(COMP)")).splitlines(keepends=True)


def patch_all(nb: dict) -> None:
    """Every stage reads the shifted copy: COMP changes where it is found; the check of cell 9 follows it."""
    at = "COMP = os.path.dirname(find('test.parquet'))\n"
    hits = [c for c in nb["cells"] if at in "".join(c["source"])]
    assert len(hits) == 1
    src = "".join(hits[0]["source"])
    hits[0]["source"] = src.replace(at, at + "import pandas as pd\n" + SHIFT + "COMP = electron_comp(COMP)\n").splitlines(keepends=True)
    old = "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
    guard = [c for c in nb["cells"] if old in "".join(c["source"])]
    assert len(guard) == 1
    guard[0]["source"] = "".join(guard[0]["source"]).replace(old, "assert comp == '/kaggle/working/ours_comp', comp").splitlines(keepends=True)


def build(mode: str) -> Path:
    slug = f"casmi26-e006-a0{mode}"
    out = ROOT / "artifacts" / "kaggle" / f"e006_a0{mode}_kernel"
    nb = json.loads((SRC / f"{SRC_SLUG}.ipynb").read_text())
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    if mode == "ourse":
        patch_ours(nb)
    if mode == "eall":
        patch_all(nb)
    elif mode == "xlms":
        for src in (EXTLIB_CELL, "MSF_RUNNER = " + repr(MSF_RUNNER) + "\n", MSFUSE_CELL):
            nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True)))
    elif mode == "xlmsd":
        for src in (EXTLIB_CELL, "MSF_RUNNER = " + repr(MSF_RUNNER) + "\n", MSFUSE_CELL):
            nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True)))
    elif mode == "xldeep":
        patch_pc100(nb)
        for src in (EXTLIB_CELL, PCDEEP_CELL):
            nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True)))
    elif mode == "xlpc":
        for src in (EXTLIB_CELL, PCINS_CELL):
            nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True)))
    else:
        nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                                source=cell("ours" if mode == "ourse" else mode).splitlines(keepends=True)))
    if mode in ("stk", "stkf"):
        meta["dataset_sources"] = meta["dataset_sources"] + ["kratosyan/casmi-stack-model"]
    if mode == "ovl":
        meta["dataset_sources"] = meta["dataset_sources"] + ["kratosyan/casmi-overlay-lib"]
    if mode in ("xl", "xl2", "xlpc", "xldeep", "xlms", "xlmsd"):
        meta["dataset_sources"] = meta["dataset_sources"] + ["takumuhata/casmi26-extlib", "samartalwar/casmi-2026-spectral-library-massbankharmonized"]
    if mode == "xlms":
        meta["dataset_sources"] = meta["dataset_sources"] + ["kratosyan/casmi-code-gnn", "kratosyan/casmi-msnet-model"]
    if mode == "xlmsd":   # §91: the PubChem-negatives + DANN MSNet instead of the October one
        meta["dataset_sources"] = meta["dataset_sources"] + ["kratosyan/casmi-code-gnn", "kratosyan/casmi-msnet-dann"]
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb")
    out.mkdir(exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fork", default=None, help="kernel folder of a base notebook: build base + MSFUSE-SA instead of an A0 mode")
    ap.add_argument("--freeze", action="store_true", help="with --fork: keep the base leader, fuse places 2-25 only")
    ap.add_argument("--w", type=float, default=0.25, help="with --fork: RRF weight of the MSNet+FPNet top 10")
    ap.add_argument("--msnet", default="dann", choices=sorted(MSNET_DS), help="with --fork: MSNet model + code datasets")
    ap.add_argument("mode", choices=("top1", "top2", "ourse", "de1", "de2", "dours", "dpc", "rev", "pos", "neg", "ovl", "xl", "xl2", "xlpc", "xldeep", "xlms", "xlmsd", "eall", "stk", "stkf", "mass", *CHANNELS))
    a = ap.parse_args()
    if a.fork:
        base = Path(a.fork)
        slug = (json.loads((base / "kernel-metadata.json").read_text())["id"].split("/")[1] + ("-msfz" if a.freeze else "-ms")
                + ("" if a.msnet == "dann" else "-" + a.msnet))
        print(build_fork_ms(base, slug, ROOT / "artifacts" / "kaggle" / (slug.replace("-", "_") + "_kernel"), a.freeze, a.w, a.msnet))
    else:
        print(build(a.mode))
