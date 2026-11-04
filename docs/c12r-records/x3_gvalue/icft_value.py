"""X3 G-VALUE desk gate: bench-m7h replay with counterfactual ICE scores (pre-registration: gvalue_prereg.md).

Hygiene: nothing embedded in the dump is executed. The dump's gl_fuse / ice_fuse / gl_covered_cell / e2rank2_cell
sources are replaced by src/casmi/glr/fuse.py, src/casmi/icr/fuse.py and the builder's GL_COVERED_CELL /
E2RANK2_CELL before pseudo_eval.Replay is constructed; Replay.verify() must pass byte-equal, and the recompute path
with the unchanged ICE dict must equal lists.final for every molecule.

  .venv/bin/python -I /dev/shm/wk1/x3/icft_value.py --dump .../bench_dump.json --final .../bench_dump_final.json \
      --answers .../bench_answers.csv --out /dev/shm/wk1/x3/gvalue_result.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

REPO = Path("/home/ashot/Documents/casmi/Enveda-CASMI-2026")
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import prepare_kaggle_e006 as builder  # noqa: E402
import pseudo_eval as pe  # noqa: E402


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def fsha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def substitute_sources(d: dict) -> dict:
    ours = {"gl_fuse": (REPO / "src/casmi/glr/fuse.py").read_text(),
            "ice_fuse": (REPO / "src/casmi/icr/fuse.py").read_text(),
            "gl_covered_cell": builder.GL_COVERED_CELL,
            "e2rank2_cell": builder.E2RANK2_CELL}
    src = d.setdefault("sources", {})
    extra = sorted(set(src) - set(ours))
    assert not extra, f"dump embeds sources we do not substitute: {extra}"
    rep = {}
    for k, v in ours.items():
        if k not in src:            # absent in old dumps: Replay falls back to the builder's cell (our code) itself
            rep[k] = "absent in dump (Replay uses the builder constant)"
            continue
        rep[k] = dict(dump_sha256=sha(src.get(k) or "")[:16], ours_sha256=sha(v)[:16], text_equal=src.get(k) == v)
        src[k] = v
    return rep


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class Groups:
    """Answer-bearing ICE formula groups (dict level): finite entries grouped by dump formula; group kept if it has
    >= 1 answer entry (metric key in the accepted set) and >= 1 non-answer finite member."""

    def __init__(self, R: pe.Replay, ice0: dict, acc_by_mid: dict):
        self.items = []          # (mid, [answer smiles], [non-answer smiles], sigma_g, mol_sigma)
        self.n_answer_scored_mols = 0
        self.n_answer_unscored = 0
        for mid, dct in ice0.items():
            acc = acc_by_mid.get(mid)
            if not dct or acc is None:
                continue
            by = {}
            for s, v in dct.items():
                if finite(v):
                    by.setdefault(R.form(s), []).append(s)
            vals_all = [float(v) for v in dct.values() if finite(v)]
            mol_sd = statistics.stdev(vals_all) if len(vals_all) >= 2 else 0.0
            if any(R._mk.get(s) in acc and not finite(v) for s, v in dct.items()):
                self.n_answer_unscored += 1
            hit = False
            for form, ss in by.items():
                ans = [s for s in ss if R._mk.get(s) in acc]
                oth = [s for s in ss if R._mk.get(s) not in acc]
                if ans and oth:
                    sd = statistics.stdev([float(dct[s]) for s in ss])
                    self.items.append((mid, ans, oth, sd, mol_sd))
                    hit = True
            self.n_answer_scored_mols += hit

    def iso_mrr(self, ice: dict) -> float:
        out = []
        for mid, ans, oth, _, _ in self.items:
            d = ice[mid]
            a = max(float(d[s]) for s in ans)
            gt = sum(float(d[s]) > a for s in oth)
            eq = sum(float(d[s]) == a for s in oth)
            out.append(1.0 / (1 + gt + 0.5 * eq))
        return float(np.mean(out)) if out else float("nan")

    def tilt(self, ice0: dict, delta: float) -> tuple[dict, int]:
        ice = copy.deepcopy(ice0)
        skipped = 0
        for mid, ans, oth, sd, mol_sd in self.items:
            step = sd if sd > 0 else mol_sd
            if not step > 0:
                skipped += 1
                continue
            for s in ans:
                ice[mid][s] = float(ice0[mid][s]) + delta * step
        return ice, skipped

    def oracle(self, ice0: dict) -> dict:
        ice = copy.deepcopy(ice0)
        for mid, ans, oth, _, _ in self.items:
            vals = [float(ice0[mid][s]) for s in ans + oth]
            top = max(vals) + 1e3 * (max(vals) - min(vals) + 1.0)
            for s in ans:
                ice[mid][s] = top
        return ice

    def calibrate(self, ice0: dict, target: float) -> tuple[float, float]:
        """Smallest δ (bisection, 60 steps) with iso_mrr(tilt(δ)) >= target; (δ, achieved iso)."""
        lo, hi = 0.0, 1.0
        while self.iso_mrr(self.tilt(ice0, hi)[0]) < target:
            hi *= 2
            if hi > 1e4:
                raise ValueError(f"iso target {target} unreachable by tilt")
        for _ in range(60):
            mid = (lo + hi) / 2
            if self.iso_mrr(self.tilt(ice0, mid)[0]) >= target:
                hi = mid
            else:
                lo = mid
        return hi, self.iso_mrr(self.tilt(ice0, hi)[0])


def null_ice(ice0: dict) -> dict:
    return {m: ({s: (0.0 if finite(v) else v) for s, v in (d or {}).items()} if d else d) for m, d in ice0.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--final", default=None)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    d = json.load(open(args.dump))
    fd = json.load(open(args.final)) if args.final else None
    src_rep = substitute_sources(d)
    print("sources substituted:", json.dumps(src_rep))
    R = pe.Replay(d, fd)
    pe.KEY_CACHE.update({s: v["ident"][0] for s, v in d["smiles"].items() if v.get("ident")})
    answers = pe.read_answers(args.answers)
    answers = answers[answers.molecule_id.isin(R.mids)].reset_index(drop=True)
    print(f"answers in dump: {len(answers)}")
    R.answer_key_col = "metric_key"
    acc = R.accept(answers)
    acc_by_mid = dict(zip(answers.molecule_id, acc))
    vrep = R.verify(cell_check=True, log=lambda *a, **k: None)
    th0 = R.theta0()
    ice0 = copy.deepcopy(d["ice"])

    def final_with(ice):
        R.d["ice"] = ice
        R._memo.clear()
        # old dumps (no pc_raw / gate data): prefusion + reference from the dump, only the final row responds to ICE
        full = R.supports["gate"] and R.supports["reference"] and R.supports["pc_reorder"]
        pre = R.pre_rank2(th0, recompute=full)
        fin = R.post(pre, th0["rank2_mode"], th0["fill"])[0]
        pcs = R.pc_lists(th0) if full else {m: list(R.L["pubchem"].get(m) or []) for m in R.mids}
        R._memo.clear()
        return pre, fin, pcs

    pre0, fin0, pcs0 = final_with(ice0)
    if R.final_lists is not None:
        bad = [m for m in R.mids if fin0.get(m) != R.final_lists.get(m)]
        assert not bad, f"recompute path with unchanged ICE != lists.final: {len(bad)}"
    else:
        assert th0["rank2_mode"] == "off", "no final dump and rank2 on: shipped list not checkable"
        bad = [m for m in R.mids if fin0.get(m) != R.L["submission.csv"].get(m)]
        assert not bad, f"recompute path with unchanged ICE != submission.csv: {len(bad)}"
    if R.supports["gate"] and R.supports["reference"]:
        bad = [m for m in R.mids if pre0.get(m) != R.L["submission.csv"].get(m)]
        assert not bad, f"recompute pre-rank2 != submission.csv: {len(bad)}"
    print(f"verify OK (byte-equal): {sorted(k for k in vrep if k not in ('skipped',))}; skipped {vrep['skipped']}")

    mids = list(answers.molecule_id)
    w = answers["weight"].to_numpy(dtype=float)
    cls = (answers["cls"] if "cls" in answers else answers.get("contributor", answers.molecule_id * 0)).astype(str).to_numpy()
    rr0 = R.rr(fin0, answers)
    rr0_pre = R.rr(pre0, answers)

    # row populations at L0
    gate_kw = {k: th0[k] for k in pe.STAGE_B}
    why = ({m: R.gate_row(m, pc=pcs0[m], **gate_kw)[1] for m in R.mids} if R.supports["gate"] else {})
    br = R.branches()
    pc_elig = {m for m in R.mids if R._pc_raw(m) and (ice0.get(m) or {}) and R.ice_pc
               and float(d["lib_max"].get(m) or 0.0) < float(th0["lib_tau"])}
    pops = {"pc_eligible": pc_elig, "promoted": {m for m, x in why.items() if "promoted" in x},
            "ice_fallback": {m for m, b in br.items() if b == "ice"}}

    G = Groups(R, ice0, acc_by_mid)
    iso0 = G.iso_mrr(ice0)
    dA, isoA = G.calibrate(ice0, iso0 + 0.05)
    dB, isoB = G.calibrate(ice0, iso0 + 0.10)
    iceA, skA = G.tilt(ice0, dA)
    iceB, skB = G.tilt(ice0, dB)
    iceO = G.oracle(ice0)
    iceN = null_ice(ice0)
    levels = {"N_null": (iceN, dict(iso=G.iso_mrr(iceN))),
              "A_iso+0.05": (iceA, dict(delta_sigma=dA, iso=isoA, skipped_groups=skA)),
              "B_iso+0.10": (iceB, dict(delta_sigma=dB, iso=isoB, skipped_groups=skB)),
              "O_ceiling": (iceO, dict(iso=G.iso_mrr(iceO)))}

    def ident0(lst):
        return R.ident(lst[0]) if lst else None

    rng = np.random.default_rng(0)
    bidx = rng.integers(0, len(mids), size=(args.boot, len(mids)))
    res = dict(prereg_sha256=fsha("/dev/shm/wk1/x3/gvalue_prereg.md"),
               inputs=dict(dump=fsha(args.dump)[:16], final=fsha(args.final)[:16] if args.final else None, answers=fsha(args.answers)[:16]),
               sources=src_rep, supports=dict(R.supports), verify={k: v for k, v in vrep.items() if k != "skipped"} | {"skipped": vrep["skipped"]},
               n=len(mids), L0=dict(mrr=float(rr0.mean()), wmrr=pe.wmean(rr0, w), mrr_pre_rank2=float(rr0_pre.mean()),
                                    top1=int((rr0 == 1).sum()), iso_mrr=iso0),
               ice_population=dict(mols_with_ice=sum(1 for v in ice0.values() if v),
                                   answer_bearing_groups=len(G.items),
                                   mols_with_answer_scored_group=G.n_answer_scored_mols,
                                   mols_with_answer_entry_unscored=G.n_answer_unscored),
               populations={k: len(v) for k, v in pops.items()}, levels={})
    for name, (ice, info) in levels.items():
        pre, fin, pcs = final_with(ice)
        rr = R.rr(fin, answers)
        rr_pre = R.rr(pre, answers)
        dlt = rr - rr0
        t1c = np.array([ident0(fin[m]) != ident0(fin0[m]) for m in mids])
        fix = int(((rr == 1) & (rr0 < 1)).sum())
        brk = int(((rr0 == 1) & (rr < 1)).sum())
        boot = dlt[bidx].mean(axis=1)
        pop = {}
        for pname, S in pops.items():
            msk = np.array([m in S for m in mids])
            pop[pname] = dict(n=int(msk.sum()), sum_drr=float(dlt[msk].sum()), top1_changed=int(t1c[msk].sum()),
                              fix=int(((rr == 1) & (rr0 < 1) & msk).sum()), brk=int(((rr0 == 1) & (rr < 1) & msk).sum()))
        res["levels"][name] = dict(
            info, mrr=float(rr.mean()), d_mrr=float(dlt.mean()), d_wmrr=pe.wmean(rr, w) - pe.wmean(rr0, w),
            d_mrr_pre_rank2=float((rr_pre - rr0_pre).mean()), sum_drr_molecules=float(dlt.sum()),
            ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            f_top1_changed=float(t1c.mean()), n_top1_changed=int(t1c.sum()), fix=fix, brk=brk,
            rr_better=int((dlt > 1e-9).sum()), rr_worse=int((dlt < -1e-9).sum()),
            lists_changed=int(sum(fin[m] != fin0[m] for m in mids)),
            pc_leader_changed=int(sum((pcs[m][:1] != pcs0[m][:1]) for m in R.mids)),
            by_cls={c: dict(n=int((cls == c).sum()), d_mrr=float(dlt[cls == c].mean())) for c in sorted(set(cls))},
            populations=pop)
    # pre-registered verdict
    A, B, O = (res["levels"][k] for k in ("A_iso+0.05", "B_iso+0.10", "O_ceiling"))
    trig = {"(1) B fix-brk < 3": B["fix"] - B["brk"] < 3, "(2) B f < 2%": B["f_top1_changed"] < 0.02,
            "(3) A dMRR < +0.004": A["d_mrr"] < 0.004, "(4) O dMRR < +0.010": O["d_mrr"] < 0.010}
    res["verdict"] = dict(triggers=trig, no_go=any(trig.values()))
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("levels",)}, indent=1))
    hdr = f"{'level':12s} {'iso':>6s} {'dMRR':>8s} {'CI95':>19s} {'dW':>8s} {'molΣ':>6s} {'f':>6s} {'fix':>4s} {'brk':>4s} {'bet':>4s} {'wor':>4s} {'pcL':>4s}"
    print(hdr)
    for name, L in res["levels"].items():
        print(f"{name:12s} {L['iso']:6.3f} {L['d_mrr']:+8.4f} [{L['ci95'][0]:+.4f},{L['ci95'][1]:+.4f}] {L['d_wmrr']:+8.4f} "
              f"{L['sum_drr_molecules']:+6.2f} {L['f_top1_changed']:6.3f} {L['fix']:4d} {L['brk']:4d} {L['rr_better']:4d} "
              f"{L['rr_worse']:4d} {L['pc_leader_changed']:4d}  pops {json.dumps(L['populations'])}")


if __name__ == "__main__":
    main()
