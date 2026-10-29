import json, math, sys, itertools, random
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
D = sys.argv[1]
J = lambda p: json.load(open(f"{D}/{p}"))
inp = J('e004_candidate_inputs.json'); fac = J('experiment_audit_factorial.json')
GL = J('gl_work/gl_out.json'); ICE = J('ice_work/ice_out.json'); OURS = J('ours_lists.json'); ENG = J('eng_lists.json')
rows = {r['molecule_id']: r for r in fac['rows'] if r['processed']}
_T = rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def ik14(s):
    try:
        m = Chem.MolFromSmiles(s)
        if m is None: return None
        Chem.RemoveStereochemistry(m); return Chem.MolToInchiKey(_T.Canonicalize(m))[:14]
    except (ValueError, RuntimeError, TypeError): return None
@lru_cache(None)
def hac(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    c = {}
    for a in m.GetAtoms():
        if a.GetSymbol() != 'H': c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(c.items()))
@lru_cache(None)
def mid_(s):
    k = ik14(s); return (k, hac(s)) if k else None
@lru_cache(None)
def form(s):
    try: return CalcMolFormula(Chem.MolFromSmiles(s))
    except Exception: return s
def fusion(lists, limit=40, offset=3.0):
    sc, rep, contrib = {}, {}, {}
    for li, (cands, w) in enumerate(lists):
        seen = set()
        for c in cands:
            k = mid_(c)
            if k is None or k in seen: continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (offset + len(seen)); rep.setdefault(k, c)
            contrib.setdefault(k, [0.0]*len(lists))[li] += w / (offset + len(seen))
    order = sorted(sc, key=lambda k: -sc[k])[:limit]
    return [rep[k] for k in order], [sc[k] for k in order], [contrib[k] for k in order]
def zz(xs):
    out = [0.0]*len(xs); ok = [(i, float(x)) for i, x in enumerate(xs) if isinstance(x, (int, float)) and math.isfinite(x)]
    if len(ok) < 2: return out
    mu = sum(x for _, x in ok)/len(ok); sd = math.sqrt(sum((x-mu)**2 for _, x in ok)/(len(ok)-1))
    if sd > 0:
        for i, x in ok: out[i] = (x-mu)/sd
    return out
def simv(sim, s):
    v = sim.get(s)
    try: v = float(v)
    except (TypeError, ValueError): return None
    return v if math.isfinite(v) else None
STATS = {}
def covered(cands, base, sim, lam, tag):
    order = list(range(len(cands)))
    if not cands or not sim: return order
    st = STATS.setdefault(tag, dict(calls=0, groups=0, partial_groups=0, uncovered_kept=0)); st['calls'] += 1
    by = {}
    for i, c in enumerate(cands): by.setdefault(form(c), []).append(i)
    for mem in by.values():
        if len(mem) < 2: continue
        sv = [simv(sim, cands[i]) for i in mem]; hit = [k for k, v in enumerate(sv) if v is not None]
        if len(hit) < 2: continue
        zb = zz([base[i] for i in mem]); zs = zz(sv); mix = [zb[k] + lam*zs[k] for k in range(len(mem))]
        ranked = sorted(hit, key=lambda k: (-mix[k], k))
        for ks, kn in zip(hit, ranked): order[mem[ks]] = mem[kn]
        st['groups'] += 1
        if len(hit) < len(mem): st['partial_groups'] += 1; st['uncovered_kept'] += len(mem) - len(hit)
    return order
def gl_of(m):
    g = GL.get(m, {}); return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
def fincov(sim, cands): return sum(simv(sim, c) is not None for c in cands)
def rerank_row(m, first, ice_fallback=True, tag='final'):
    e2 = ENG[m]['smiles']
    cands, scores, contrib = fusion([(first, 1.0), (e2, 0.6)])
    ice = ICE.get(m, {}) or {}; gl = gl_of(m)
    branch = 'unrescored'; info = dict(ice_fin=fincov(ice, cands), gl_fin=fincov(gl, cands))
    if ice and gl:
        o = covered(cands, scores, gl, 1.0, tag); cands = [cands[i] for i in o]; branch = 'glacier'
    elif ice_fallback and not gl and OURS.get(m) and not fincov(ice, cands):
        cands, scores, contrib = fusion([(first, 1.0), (e2, 0.6), (OURS[m], 1.0)]); branch = 'ours_gap'
    elif ice_fallback and ice and not gl:
        o = covered(cands, scores, ice, 1.0, 'ice_final'); cands = [cands[i] for i in o]; branch = 'ice_fallback'
    return cands, branch, info
if __name__ == '__main__':
    out = {}
    for m in sorted(rows):
        first = [s for s in inp['prefusion'][m] if s and s != 'CCO']
        bt = inp['base_tail'][m]
        cands, br, info = rerank_row(m, first)
        ctrl, _, _ = rerank_row(m, first, ice_fallback=False, tag='control')
        r = rows[m]
        print(m, 'branch', br, '| audit', r['branch'], '| ice_fin', info['ice_fin'], r['ice_finite_count'], '| gl_fin', info['gl_fin'], r['gl_finite_count'],
              '| changed(audit)', r['changed'], 'recon', mid_(cands[0]) != mid_(ctrl[0]) or [mid_(x) for x in cands[:25]] != [mid_(x) for x in ctrl[:25]],
              '| prefusion0==base_tail0', first[0] == bt[0])
    print('STATS', json.dumps(STATS))
