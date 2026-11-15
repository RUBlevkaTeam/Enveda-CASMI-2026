"""Сеть N-1c публичного ноутбука (analyticaobscura / alexchilton / mathleteutd, EXPERIMENTS §110) на списках форка для псевдотестов.

  .venv/bin/python scripts/n1c_fork_pseudo.py [--lam 0.35] [--tau 0.6] [--freeze]

Правило переписано по тексту ячейки N-1c (ноутбук mathleteutd/casmi26-0-492-network-rerank-learned-reranker, Apache-2.0 по правилам
Kaggle для публичного кода): слитый спектр по аддукту ([M+H]+ / [M-H]-), 120 пиков, модифицированный косинус ≥ tau при ≥ 6 пиках;
скор кандидата = z(−ln места) + LAM · z(N), N = Σ по соседям sim⁴ · Σ по первым 5 кандидатам соседа p_j · Tanimoto.
--freeze: лидер не меняется (наш вариант). Стадия — до ExtLib, как в ноутбуке.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/x1/fork_pseudo_v3_full"
ANS = {"r1t": "pseudo_e180", "r1l": "pseudo_light", "r1n": "pseudo"}


def n1c(sub, te, lam=0.35, tau=0.6, freeze=False, mutual_k=0, passes=1, power=4, top=5):
    """mutual_k > 0: ребро остаётся, только если каждая молекула входит в mutual_k сильнейших соседей другой (k-reciprocal);
    passes > 1: правило применяется несколько раз, соседи берутся из списков предыдущего прохода."""
    L = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s)
            fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]

    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(["_m", "adduct"]):
        if str(ad) not in ("[M+H]+", "[M-H]-") or m not in L:
            continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors="coerce")))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5
        mz, it = mz[k], it[k]
        if not len(mz):
            continue
        u, inv = np.unique(np.round(mz, 2), return_inverse=True)
        w = np.zeros(len(u))
        np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]
        u, w = u[o], np.sqrt(w[o])
        oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)

    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b
        sh = pa - pb
        cand = []
        for off in (0.0, sh):
            lo, hi = np.searchsorted(mb, ma - off - 0.0101), np.searchsorted(mb, ma - off + 0.0101, "right")
            for i in np.flatnonzero(hi > lo):
                for j in range(lo[i], hi[i]):
                    cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj:
                continue
            ui.add(i)
            uj.add(j)
            s += v
            n += 1
        return s, n

    K = sorted(SP)
    E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= tau and (best is None or s > best):
                    best = s
            if best is not None:
                E.setdefault(K[x], []).append((K[y], best))
                E.setdefault(K[y], []).append((K[x], best))
    if mutual_k:
        topk = {m: {b for b, _ in sorted(v, key=lambda x: -x[1])[:mutual_k]} for m, v in E.items()}
        E = {m: [(b, w) for b, w in v if b in topk[m] and m in topk.get(b, ())] for m, v in E.items()}
        E = {m: v for m, v in E.items() if v}
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    orig = {m: L[m][:25] for m in L}
    for _ in range(passes):
        newL = {}
        for m in L:
            lst, nb_ = orig[m], E.get(m, [])
            if nb_ and len(lst) > 1:
                base, N = -np.log(np.arange(1, len(lst) + 1)), np.zeros(len(lst))
                for b, w in nb_:
                    lb = L.get(b, [])[:top]
                    p = 1 / np.arange(1, len(lb) + 1)
                    p = p / p.sum() if len(lb) else p
                    jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                    for i, c in enumerate(lst):
                        fi = fp(c)
                        if fi is not None:
                            N[i] += w ** power * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
                sc = z(base) + lam * z(N)
                o = ([0] + [i for i in np.argsort(-sc, kind="stable") if i != 0]) if freeze else list(np.argsort(-sc, kind="stable"))
                newL[m] = [lst[i] for i in o]
            else:
                newL[m] = L[m]
        L = newL
    out, nch, nt1 = [], 0, 0
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        if m in E and len(orig[m]) > 1:
            nch += L[m] != orig[m]
            nt1 += L[m][0] != orig[m][0]
            out.append(";".join(L[m]))
        else:
            out.append(s)
    return sub.assign(smiles=out), dict(with_spectra=len(K), with_neighbors=len(E), edges=sum(len(v) for v in E.values()) // 2, changed=nch, top1=nt1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, nargs="+", default=[0.25, 0.35, 0.5])
    ap.add_argument("--tau", type=float, default=0.6)
    a = ap.parse_args()
    ans = {}
    for tag, d in ANS.items():
        t = pd.read_csv(ROOT / f"artifacts/{d}/answers.csv")
        ans.update({f"{tag}_{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
    sub = pd.read_csv(RUN / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")

    def rr(v, a_):
        ks = []
        for s in v.split(";"):
            k = kc.get(s)
            if k and k not in ks:
                ks.append(k)
        return 1 / (ks.index(a_) + 1) if a_ in ks[:25] else 0.0

    base = pd.Series({m: rr(v, ans[m]) for m, v in zip(sub.molecule_id, sub.smiles) if m in ans})
    print("база до ExtLib:", round(base.mean(), 4), {t: round(base[base.index.str.startswith(t)].mean(), 4) for t in ANS})
    variants = [(f"LAM {lam}", dict(lam=lam)) for lam in a.lam]
    variants += [("0.35 лидер заморожен", dict(lam=0.35, freeze=True)), ("0.35 взаимные k=3", dict(lam=0.35, mutual_k=3)), ("0.35 взаимные k=5", dict(lam=0.35, mutual_k=5)),
                 ("0.35 взаимные k=10", dict(lam=0.35, mutual_k=10)), ("0.35 два прохода", dict(lam=0.35, passes=2)), ("0.35 три прохода", dict(lam=0.35, passes=3)),
                 ("0.35 взаимные k=5, два прохода", dict(lam=0.35, mutual_k=5, passes=2)), ("0.35 sim^2", dict(lam=0.35, power=2)), ("0.35 sim^8", dict(lam=0.35, power=8)),
                 ("0.35 top 3", dict(lam=0.35, top=3)), ("0.35 top 10", dict(lam=0.35, top=10)), ("0.35 tau 0.7", dict(lam=0.35, tau=0.7)), ("0.35 tau 0.5", dict(lam=0.35, tau=0.5)),
                 ("0.5 взаимные k=5", dict(lam=0.5, mutual_k=5)), ("0.5 два прохода", dict(lam=0.5, passes=2))]
    for name, kw in variants:
        kw = dict(dict(tau=a.tau), **kw)
        res, rep = n1c(sub, te, **kw)
        new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
        d = new - base
        print(f"{name:32s} Δ {d.mean():+.4f} R1n {d[d.index.str.startswith('r1n')].mean():+.4f} лучше {int((d > 0).sum())} хуже {int((d < 0).sum())} рёбер {rep['edges']} изменено {rep['changed']} лидер {rep['top1']}")


if __name__ == "__main__":
    main()
