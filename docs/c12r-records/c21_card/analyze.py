import sys, json, random
sys.path.insert(0, '/dev/shm/c21card_a')
import recon as R
D = R.D
out = {}
def top1(m, first):
    c, br, _ = R.rerank_row(m, first); return c[0], br
def fused_pre(m, first, ours=False):
    lists = [(first, 1.0), (R.ENG[m]['smiles'], 0.6)] + ([(R.OURS[m], 1.0)] if ours else [])
    return R.fusion(lists)
for m in sorted(R.rows):
    first = [s for s in R.inp['prefusion'][m] if s and s != 'CCO']
    e1 = first; e2 = R.ENG[m]['smiles']; ours = R.OURS[m]
    fin, br = top1(m, first)
    I = R.mid_
    # pre-GL fused list
    c0, s0, ctb = fused_pre(m, first, ours=(br == 'ours_gap'))
    pre_top = c0[0]
    # GL group of final top-1 within window
    grp = [i for i, c in enumerate(c0) if R.form(c) == R.form(fin)]
    gl = R.gl_of(m)
    cov = [i for i in grp if R.simv(gl, c0[i]) is not None]
    def rank_in(lst, s):
        k = I(s)
        for i, x in enumerate(lst, 1):
            if I(x) == k: return i
        return None
    # counterfactuals
    cf = {}
    sw = list(e1); sw[0], sw[1] = sw[1], sw[0]; cf['swap12'] = I(top1(m, sw)[0]) != I(fin)
    for k in (2, 4, 9):
        x = list(e1); t = x.pop(0); x.insert(k, t); cf[f'e1top_to_{k+1}'] = I(top1(m, x)[0]) != I(fin)
    x = list(e1[1:]); cf['e1top_removed'] = I(top1(m, x)[0]) != I(fin)
    cf['e1_empty'] = I(top1(m, [])[0]) != I(fin)
    cf['e1_reversed25'] = I(top1(m, list(reversed(e1)))[0]) != I(fin)
    rng = random.Random(0)
    for K in (3, 5, 10):
        ch = 0; N = 200
        for _ in range(N):
            x = list(e1); h = x[:K]; rng.shuffle(h); x[:K] = h
            ch += I(top1(m, x)[0]) != I(fin)
        cf[f'shuffle_top{K}_frac_changed'] = round(ch / N, 3)
    # promote E1 #2..#5 to top
    pr = []
    for j in range(1, 5):
        x = list(e1); t = x.pop(j); x.insert(0, t); pr.append(I(top1(m, x)[0]) == I(t))
    cf['promote_e1_j_to_top_wins(j=2..5)'] = pr
    out[m] = dict(branch=br, final=fin, e1_top=e1[0], e2_top=e2[0], ours_top=ours[0],
        final_eq_e1=I(fin) == I(e1[0]), final_eq_e2=I(fin) == I(e2[0]), final_eq_ours=I(fin) == I(ours[0]),
        e1_eq_e2=I(e1[0]) == I(e2[0]),
        final_rank_in_e1=rank_in(e1, fin), final_rank_in_e2=rank_in(e2, fin), final_rank_in_ours=rank_in(ours, fin),
        pre_gl_top_eq_final=I(pre_top) == I(fin),
        fused_top3=[(round(s0[i], 4), [round(v, 4) for v in ctb[i]], rank_in(e1, c0[i]), rank_in(e2, c0[i])) for i in range(3)],
        final_formula_group_in_window=len(grp), group_gl_covered=len(cov), group_slots=grp[:6],
        cf=cf)
for m, v in out.items():
    print(m, json.dumps(v, default=str))
