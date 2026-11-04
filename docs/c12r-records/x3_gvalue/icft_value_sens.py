"""X3 G-VALUE POST-HOC sensitivity (written after seeing the pre-registered results; does not change the verdict rule).

Models of a "better ICE" other than the pre-registered uniform tilt:
- K0 swap (spec's K0-style): in a random order of answer-bearing groups where the answer is not ICE-top, the answer
  swaps scores with its nearest higher-scored competitor (ties: answer lifted just above), group by group, until the
  dict-level ICE iso-MRR reaches the target (+0.05 / +0.10 / +0.20); 10 seeds.
- partial oracle: same order, the selected groups get the oracle treatment (answer to the top), until the target;
  10 seeds.
- tilt sweep: uniform tilt δ·σ_g for δ in 0.25..8, σ_g fallback = pooled std of all finite ICE scores (covers the 15
  groups the pre-registered tilt skipped).
"""
from __future__ import annotations

import copy
import json
import statistics
import sys

sys.path.insert(0, "/dev/shm/wk1/x3")
import numpy as np  # noqa: E402

import icft_value as iv  # noqa: E402  (our scratch module; puts the repo scripts on sys.path)

pe = iv.pe

DUMP = "/dev/shm/wk1/x3/bench/m7h/bench_dump.json"
FINAL = "/dev/shm/wk1/x3/bench/m7h/bench_dump_final.json"
ANS = "/dev/shm/wk1/x3/bench/casmi_bench/bench_answers.csv"


def main():
    d = json.load(open(DUMP))
    fd = json.load(open(FINAL))
    iv.substitute_sources(d)
    R = pe.Replay(d, fd)
    pe.KEY_CACHE.update({s: v["ident"][0] for s, v in d["smiles"].items() if v.get("ident")})
    answers = pe.read_answers(ANS)
    R.answer_key_col = "metric_key"
    acc_by_mid = dict(zip(answers.molecule_id, R.accept(answers)))
    R.verify(cell_check=True, log=lambda *a, **k: None)
    th0 = R.theta0()
    ice0 = copy.deepcopy(d["ice"])
    mids = list(answers.molecule_id)

    def final_with(ice):
        R.d["ice"] = ice
        R._memo.clear()
        fin = R.post(R.pre_rank2(th0, recompute=True), th0["rank2_mode"], th0["fill"])[0]
        R._memo.clear()
        return fin

    fin0 = final_with(ice0)
    assert all(fin0[m] == R.final_lists[m] for m in R.mids)
    rr0 = R.rr(fin0, answers)
    br = R.branches()
    fb = np.array([br.get(m) == "ice" for m in mids])
    G = iv.Groups(R, ice0, acc_by_mid)
    iso0 = G.iso_mrr(ice0)
    pooled = statistics.stdev([float(v) for dd in ice0.values() for v in (dd or {}).values() if iv.finite(v)])

    def stats(ice):
        fin = final_with(ice)
        rr = R.rr(fin, answers)
        dl = rr - rr0
        t1 = np.array([(R.ident(fin[m][0]) if fin[m] else None) != (R.ident(fin0[m][0]) if fin0[m] else None)
                       for m in mids])
        return dict(iso=G.iso_mrr(ice), d_mrr=float(dl.mean()), mol=float(dl.sum()), f=float(t1.mean()),
                    n_t1=int(t1.sum()), fix=int(((rr == 1) & (rr0 < 1)).sum()), brk=int(((rr0 == 1) & (rr < 1)).sum()),
                    better=int((dl > 1e-9).sum()), worse=int((dl < -1e-9).sum()),
                    mol_fallback=float(dl[fb].sum()), mol_other=float(dl[~fb].sum()),
                    fix_fallback=int(((rr == 1) & (rr0 < 1) & fb).sum()))

    def swap_group(ice, item):
        mid, ans, oth, _, _ = item
        dct = ice[mid]
        a = max(float(dct[s]) for s in ans)
        higher = [(float(dct[s]), s) for s in oth if float(dct[s]) > a]
        if higher:
            v, c = min(higher)
            dct[c] = a
            for s in ans:
                dct[s] = v
        else:                                  # only ties above: lift the answer just above them
            for s in ans:
                dct[s] = a + 1e-6 * (1.0 + abs(a))

    def oracle_group(ice, item):
        mid, ans, oth, _, _ = item
        vals = [float(ice[mid][s]) for s in ans + oth]
        top = max(vals) + 1e3 * (max(vals) - min(vals) + 1.0)
        for s in ans:
            ice[mid][s] = top

    def is_top(ice, item):
        mid, ans, oth, _, _ = item
        a = max(float(ice[mid][s]) for s in ans)
        return all(float(ice[mid][s]) < a for s in oth)

    out = dict(iso0=iso0, pooled_sigma=pooled, n_groups=len(G.items), models={})
    for model, op in (("K0_swap", swap_group), ("partial_oracle", oracle_group)):
        for tgt in (0.05, 0.10, 0.20):
            runs = []
            for seed in range(10):
                rng = np.random.default_rng(1000 + seed)
                ice = copy.deepcopy(ice0)
                order = list(rng.permutation(len(G.items)))
                n_ops, guard = 0, 0
                while G.iso_mrr(ice) < iso0 + tgt and guard < 100000:
                    guard += 1
                    cand = [i for i in order if not is_top(ice, G.items[i])]
                    if not cand:
                        break
                    i = cand[0] if model == "partial_oracle" else cand[int(rng.integers(len(cand)))]
                    op(ice, G.items[i])
                    n_ops += 1
                runs.append(dict(stats(ice), ops=n_ops))
            agg = {k: [r[k] for r in runs] for k in runs[0]}
            out["models"][f"{model} iso+{tgt:.2f}"] = dict(
                runs=runs, mean={k: float(np.mean(v)) for k, v in agg.items()},
                min={k: float(np.min(v)) for k, v in agg.items()}, max={k: float(np.max(v)) for k, v in agg.items()},
                share_pass_rule=float(np.mean([(r["fix"] - r["brk"] >= 3) and (r["f"] >= 0.02) for r in runs])))
    sweep = {}
    for delta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        ice = copy.deepcopy(ice0)
        for mid, ans, oth, sd, msd in G.items:
            step = sd if sd > 0 else (msd if msd > 0 else pooled)
            for s in ans:
                ice[mid][s] = float(ice0[mid][s]) + delta * step
        sweep[str(delta)] = stats(ice)
    out["tilt_sweep_pooled_fallback"] = sweep
    out["oracle"] = stats(G.oracle(ice0))
    json.dump(out, open("/dev/shm/wk1/x3/gvalue_sens.json", "w"), indent=1)
    print(f"iso0 {iso0:.3f}, groups {len(G.items)}, pooled sigma {pooled:.4f}")
    cols = ("iso", "d_mrr", "mol", "f", "n_t1", "fix", "brk", "better", "worse", "mol_fallback", "mol_other", "fix_fallback")
    print("model".ljust(26) + " ".join(c[:9].rjust(9) for c in cols) + "  ops  pass_share")
    for k, v in out["models"].items():
        m = v["mean"]
        print(k.ljust(26) + " ".join(f"{m[c]:9.4f}" for c in cols) + f" {m['ops']:5.1f}  {v['share_pass_rule']:.1f}"
              + f"   fix-brk min/max {min(r['fix']-r['brk'] for r in v['runs'])}/{max(r['fix']-r['brk'] for r in v['runs'])}")
    for k, v in sweep.items():
        print(f"tilt δ={k}".ljust(26) + " ".join(f"{v[c]:9.4f}" for c in cols))
    print("oracle".ljust(26) + " ".join(f"{out['oracle'][c]:9.4f}" for c in cols))


if __name__ == "__main__":
    main()
