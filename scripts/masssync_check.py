"""Слой «синхронизация массы по двум полярностям» (pablodiegoo, 24.11) на сохранённых списках псевдотестов (EXPERIMENTS §198).

  .venv/bin/python scripts/masssync_check.py

Действует только у молекул со спектрами [M+H]+ И [M-H]-; на местах 2–25 кандидаты с |масса − средняя нейтральная| > 3 ppm уходят в конец. Формула и масштаб (1 + 1.5e-6) — дословно из
ячейки автора. Списки до ExtLib. Печать: сколько молекул затронуто, сколько ответов вверх / вниз, ΔRR.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}
H, SC = 1.007276466812, 1.0 + 1.5e-6
rng = np.random.default_rng(0)


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    mass = {}
    rows = []
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / TEST[which], columns=["molecule_id", "adduct", "precursor_mz"])
        g0 = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g0, index_col=0).iloc[:, 0].astype(str).to_dict() if g0.exists() else {}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        nm = {}
        for m, g in te.assign(m=te.molecule_id.astype(str)).groupby("m"):
            p = g.loc[g.adduct == "[M+H]+", "precursor_mz"].to_numpy(float)
            n = g.loc[g.adduct == "[M-H]-", "precursor_mz"].to_numpy(float)
            if len(p) and len(n):
                a, b = (np.median(p) - H) * SC, (np.median(n) + H) * SC
                av = 0.5 * (a + b)
                if abs(a - b) / av * 1e6 <= 25:
                    nm[m] = av
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            c = [x for x in v.split(";") if x]
            ks = [kc.get(x) for x in c]
            r0 = ks.index(ans[m]) + 1 if ans[m] in ks else 0
            r1 = r0
            chg = False
            if m in nm and len(c) > 2:
                for s in c:
                    if s not in mass:
                        q = Chem.MolFromSmiles(s)
                        mass[s] = ExactMolWt(q) if q else 0.0
                dem = [s for s in c[1:25] if mass[s] > 0 and abs(mass[s] - nm[m]) / nm[m] * 1e6 > 3.0]
                ok = [s for s in c[1:25] if s not in set(dem)]
                z = [c[0]] + ok + dem
                chg = z != c[:25]
                kz = [kc.get(x) for x in z]
                r1 = kz.index(ans[m]) + 1 if ans[m] in kz else 0
            rows.append(dict(set=name_of(which, m, grp), both=m in nm, chg=chg, r0=r0, r1=r1))
    d = pd.DataFrame(rows)
    rr = lambda c: (1 / c.where(c > 0)).fillna(0)  # noqa: E731
    for s, x in list(d.groupby("set")) + [("ВСЕ", d)]:
        dl = (rr(x.r1) - rr(x.r0)).to_numpy()
        lo, hi = np.percentile(dl[rng.integers(0, len(dl), (10000, len(dl)))].sum(1), [2.5, 97.5])
        print(f"{s:26s} молекул {len(x):4d} | обе полярности {int(x.both.sum())}, списков изменено {int(x.chg.sum())} | ответ вверх / вниз {int((dl > 0).sum())} / {int((dl < 0).sum())} | ΔRR {dl.sum():+.2f} [{lo:+.2f}; {hi:+.2f}]")


if __name__ == "__main__":
    main()
