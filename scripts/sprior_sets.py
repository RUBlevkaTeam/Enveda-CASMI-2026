"""SPRIOR на списках всех псевдонаборов, включая набор kozykappa (EXPERIMENTS §181; вопрос пользователя 23.11 «а если на наборе измерить»).

  .venv/bin/python scripts/sprior_sets.py

Списки `pre_apex_extlib`; молекулы со спектрами [M+H]+ / [M-H]- при энергиях 20 / 40 / 60 (под модели SPRIOR). По группам, как в
правиле отбора слоя (§168): калибровка на ответе (z), ответ против кандидатов своего списка, перестановка мест 2–25 в форме APRIOR
(лидер на месте) с бутстрепом, и замена лидера первым по правдоподобию из мест 2–5 при пороге T.
Оговорка: наборы k / h / R1n / R1l — не timsTOF, а в наборе k энергия «40 эВ» у 1 041 спектра из 1 042 — заглушка сборки (§158).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import sprior  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet",
        "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}


def main():
    model = sprior.Model("/mnt/raid/ashot/gen/sprior/v1")
    rng = np.random.default_rng(0)
    rr = lambda i: 1 / (i + 1) if i >= 0 else 0.0  # noqa: E731
    for which in ("t", "k", "h"):
        run, af = P.SETS[which]
        run = ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / TEST[which])
        byq = {m: g.to_dict("records") for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        uniq = sorted({x for v in sub.smiles for x in v.split(";") if x})
        with Pool(10) as p:
            F = dict(zip(uniq, p.map(sprior.features, uniq, chunksize=200)))
        rows = []
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            c = [x for x in v.split(";") if x and F.get(x) is not None]
            sp = model.molecule_spectra(byq.get(m, []))
            if not sp or len(c) < 2 or m not in ans:
                continue
            X = np.stack([F[x] for x in c])
            ll = model.loglik(sp, X)
            ks = [kc.get(x) for x in c]
            i0 = ks.index(ans[m]) if ans[m] in ks else -1
            zs = []
            if i0 >= 0:
                for ad, ce, o in sp:
                    for ob in sprior.OBS:
                        bst, sd = model.m[(ad, ce, ob)]
                        zs.append((o[ob] - float(bst.predict(X[i0:i0 + 1])[0])) / sd)
            rows.append(dict(m=m, set=name_of(which, m, grp), c=c, ll=ll, i0=i0, lib=lib.get(m, 0.0), z=zs))
        d = pd.DataFrame(rows)
        for s, x in d.groupby("set"):
            n_all = sum(1 for m in ans if name_of(which, m, grp) == s)
            zz = np.array([v for r in x.z for v in r])
            pct = [float((np.delete(r.ll, r.i0) < r.ll[r.i0]).mean()) for r in x.itertuples() if r.i0 >= 0 and len(r.c) >= 3]
            print(f"\n== {s}: молекул под модели {len(x)} из {n_all}; ответ в списке у {int((x.i0 >= 0).sum())}, лидер верен у {int((x.i0 == 0).sum())}"
                  f" | z на ответе: среднее {zz.mean():+.2f}, sd {zz.std():.2f} | ответ выше {100 * np.mean(pct):.1f}% кандидатов списка")
            base = np.array([rr(i) for i in x.i0])
            for lam in (0.1, 0.25, 0.5):
                new, up, dn = [], 0, 0
                for r in x.itertuples():
                    o = sprior.reorder(r.c, r.ll, lam=lam)
                    j = o.index(r.i0) if r.i0 >= 0 else -1
                    new.append(rr(j)); up += j < r.i0; dn += j > r.i0
                dl = np.array(new) - base
                lo, hi = np.percentile(dl[rng.integers(0, len(dl), size=(10000, len(dl)))].sum(1), [2.5, 97.5])
                print(f"   места 2–25, λ = {lam}: ΔRR {dl.sum():+.2f} [{lo:+.2f}; {hi:+.2f}], ответ вверх / вниз {up} / {dn}")
            line = []
            for T in (2.0, 4.0, 6.0, 8.0, 12.0):
                sw = found = lost = 0
                for r in x.itertuples():
                    if r.lib >= 0.9:
                        continue
                    top = int(np.argmax(r.ll[:5]))
                    if top == 0 or r.ll[top] - r.ll[0] < T:
                        continue
                    sw += 1; found += r.i0 == top; lost += r.i0 == 0
                line.append(f"T {T:g}: {sw} замен, найдено {found} / потеряно {lost}")
            print("   замена лидера: " + " | ".join(line))


if __name__ == "__main__":
    main()
