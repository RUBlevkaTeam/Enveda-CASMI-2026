import json, math, sys, random, collections
P = sys.argv[1]
d = json.load(open(P))
L, SM, ICE, GL = d['lists'], d['smiles'], d['ice'], d['gl']
C = d['consts']; ALPHA, KRR, GLL, ICL, BETA = C['ALPHA'], C['KRR'], C['GL_LAM'], C['ICE_LAM'], C['OURS_GAP_BETA']
miss = collections.Counter()
def ident(s):
    e = SM.get(s)
    if e is None: miss['ident'] += 1; return None
    i = e.get('ident'); return None if i is None else (i[0], tuple(tuple(x) for x in i[1]))
def key(s):
    e = SM.get(s); return (e or {}).get('key') or s
def form(s):
    e = SM.get(s); return (e or {}).get('formula') or s
def fusion(lists, limit=40):
    sc, rep = {}, {}
    for cands, w in lists:
        seen = set()
        for c in cands:
            k = ident(c)
            if k is None or k in seen: continue
            seen.add(k); sc[k] = sc.get(k, 0.0) + w / (KRR + len(seen)); rep.setdefault(k, c)
    o = sorted(sc, key=lambda k: -sc[k])[:limit]
    return [rep[k] for k in o], [sc[k] for k in o]
def zz(xs):
    out = [0.0]*len(xs); ok = [(i, float(x)) for i, x in enumerate(xs) if isinstance(x, (int, float)) and math.isfinite(x)]
    if len(ok) < 2: return out
    mu = sum(x for _, x in ok)/len(ok); sd = math.sqrt(sum((x-mu)**2 for _, x in ok)/(len(ok)-1))
    if sd > 0:
        for i, x in ok: out[i] = (x-mu)/sd
    return out
def val(sim, s):
    v = sim.get(s)
    if v is None: v = sim.get(key(s))
    try: v = float(v)
    except (TypeError, ValueError): return None
    return v if math.isfinite(v) else None
def covered(cands, base, sim, lam):
    order = list(range(len(cands)))
    if not cands or not sim: return order
    by = {}
    for i, c in enumerate(cands): by.setdefault(form(c), []).append(i)
    for mem in by.values():
        if len(mem) < 2: continue
        sv = [val(sim, cands[i]) for i in mem]; hit = [k for k, v in enumerate(sv) if v is not None]
        if len(hit) < 2: continue
        zb = zz([base[i] for i in mem]); zs = zz(sv); mix = [zb[k] + lam*zs[k] for k in range(len(mem))]
        ranked = sorted(hit, key=lambda k: (-mix[k], k))
        for ks, kn in zip(hit, ranked): order[mem[ks]] = mem[kn]
    return order
def rmulti(cands, base, sim, lam):   # E006 rerank_multi([{}, gl]) semantics (src/casmi/glr/fuse.py:128)
    order = list(range(len(cands)))
    if not cands or not sim: return order
    by = {}
    for i, c in enumerate(cands): by.setdefault(form(c), []).append(i)
    for idx in by.values():
        if len(idx) < 2: continue
        vs = [val(sim, cands[i]) for i in idx]
        if sum(v is not None for v in vs) < 2: continue
        f = [a + lam*b for a, b in zip(zz([base[i] for i in idx]), zz(vs))]
        new = sorted(range(len(idx)), key=lambda j: (-f[j], j))
        for slot, src in zip(idx, new): order[slot] = idx[src]
    return order
def gl_of(m):
    g = GL.get(m) or {}; return g if any(v is not None for v in g.values()) else {}
def fincov(sim, cands): return sum(val(sim, c) is not None for c in cands)
CF_MODE = sys.argv[3] if len(sys.argv) > 3 else 'c19'
def rerank_row(m, first, mode=None, ice_fallback=True):
    mode = mode or CF_MODE
    e = L['engine'].get(m)
    orig = L['submission_reference.csv'][m]
    if not e: return orig, 'no_engine'
    cands, scores = fusion([(first, 1.0), (e, ALPHA)])
    ice = ICE.get(m) or {}; gl = gl_of(m)
    if ice and gl:
        o = (covered if mode == 'c19' else rmulti)(cands, scores, gl, GLL); return [cands[i] for i in o], 'glacier'
    if ice_fallback and not gl and L['ours'].get(m) and not fincov(ice, cands):
        c2, _ = fusion([(first, 1.0), (e, ALPHA), (L['ours'][m], BETA)]); return c2, 'ours_gap'
    if ice_fallback and ice and not gl:
        o = covered(cands, scores, ice, ICL); return [cands[i] for i in o], 'ice_fallback'
    return cands, 'unrescored'
I = ident
mids = [m for m in sorted(L['prefusion']) if L['base_tail'].get(m)]
# validation of E006-mode reconstruction against dump lists
ok_ctrl = ok_fin = ok_fin1 = 0
for m in mids:
    first = [s for s in L['prefusion'][m] if s and s != 'CCO']
    VM = sys.argv[2] if len(sys.argv) > 2 else 'e006'
    c_ctrl, _ = rerank_row(m, first, mode=VM, ice_fallback=False)
    c_fin, br = rerank_row(m, first, mode=VM)
    ok_ctrl += I(c_ctrl[0]) == I(L['submission_e004_control.csv'][m][0])
    ok_fin1 += I(c_fin[0]) == I(L['submission.csv'][m][0])
    ok_fin += [I(x) for x in c_fin[:10]] == [I(x) for x in L['submission.csv'][m][:10]]
print('molecules', len(mids), '| E006-mode top1 match control', ok_ctrl, '| final top1', ok_fin1, '| final top10 list', ok_fin, '| ident misses', dict(miss))
def perturb(m, how, rng=None):
    pre = [s for s in L['prefusion'][m] if s and s != 'CCO']
    base25 = L['base_tail'][m][:25]; bset = {I(s) for s in base25}
    slots = [i for i, s in enumerate(pre) if I(s) in bset]          # E1 slots in the prefusion list
    e1 = [pre[i] for i in slots]
    if how == 'none': x = list(e1)
    elif how == 'swap12': x = list(e1); x[0], x[1] = x[1], x[0]
    elif how.startswith('to'): k = int(how[2:]); x = list(e1); t = x.pop(0); x.insert(k-1, t)
    elif how == 'drop1': x = e1[1:]
    elif how == 'swap23': x = list(e1); x[1], x[2] = x[2], x[1]
    elif how.startswith('prom'): j = int(how[4:]); x = list(e1); t = x.pop(j-1); x.insert(0, t)
    elif how.startswith('shuf'): K = int(how[4:]); x = list(e1); h = x[:K]; rng.shuffle(h); x[:K] = h
    out = list(pre)
    if how == 'drop1':
        out = [s for s in pre if I(s) != I(e1[0])]
    else:
        for i, s in zip(slots, x): out[i] = s
    return out, e1
res = {}; br_c = collections.Counter(); rng = random.Random(0)
for m in mids:
    pre0, e1 = perturb(m, 'none')
    if len(e1) < 2: 
        res[m] = None; continue
    f0, br = rerank_row(m, pre0); br_c[br] += 1
    r = dict(branch=br, e1_slot1=I(pre0[0]) == I(e1[0]), final_eq_e1=I(f0[0]) == I(e1[0]),
             final_eq_pre=I(f0[0]) == I(pre0[0]),
             e1_eq_e2=bool(L['engine'].get(m)) and I(e1[0]) == I(L['engine'][m][0]))
    for how in ('swap12', 'to3', 'to5', 'drop1', 'swap23', 'prom3', 'prom4', 'prom5'):
        if how in ('swap23', 'prom3') and len(e1) < 3 or how == 'prom4' and len(e1) < 4 or how == 'prom5' and len(e1) < 5: r[how] = False; continue
        r[how] = I(rerank_row(m, perturb(m, how)[0])[0][0]) != I(f0[0])
    for K in (3, 5):
        r[f'shuf{K}'] = sum(I(rerank_row(m, perturb(m, f'shuf{K}', rng)[0])[0][0]) != I(f0[0]) for _ in range(50)) / 50
    res[m] = r
R = [v for v in res.values() if v]
n = len(R)
print('analysed', n, 'skipped(<2 E1 entries)', sum(v is None for v in res.values()))
print('branches', dict(br_c))
for k in ('e1_slot1', 'final_eq_e1', 'final_eq_pre', 'e1_eq_e2', 'swap12', 'to3', 'to5', 'drop1', 'swap23', 'prom3', 'prom4', 'prom5'):
    c = sum(bool(v[k]) for v in R); print(f'{k}: {c}/{n} = {c/n:.3f}')
for K in (3, 5): print(f'shuf{K} mean frac changed: {sum(v[f"shuf{K}"] for v in R)/n:.3f}')
by = collections.defaultdict(list)
for v in R: by[v['branch']].append(v)
for b, vs in by.items():
    print(b, len(vs), {k: sum(bool(v[k]) for v in vs) for k in ('final_eq_e1', 'e1_eq_e2', 'swap12', 'to3', 'drop1')})
# swap12 conditional on final==E1 top1
a = [v for v in R if v['final_eq_e1']]; print('given final==E1top1:', len(a), 'swap12 changes', sum(v['swap12'] for v in a), 'drop1 changes', sum(v['drop1'] for v in a))
b = [v for v in R if not v['final_eq_e1']]; print('given final!=E1top1:', len(b), 'swap12 changes', sum(v['swap12'] for v in b), 'drop1 changes', sum(v['drop1'] for v in b))

anyc = sum(any(v[k] for k in ('swap12','to3','swap23','prom3')) for v in R); print('any of swap12/to3/swap23/prom3:', anyc, n, round(anyc/n,3))
none = sum(not any(v[k] for k in ('swap12','to3','to5','drop1','swap23','prom3','prom4','prom5')) and v['shuf5']==0 for v in R); print('insensitive to all tested E1 perturbations:', none, n, round(none/n,3))
