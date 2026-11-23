"""Правило MASS-TOP8 из публичного ноутбука hewulayu/casmi26-mass-top8-ours на наших сохранённых списках (EXPERIMENTS §182).

  .venv/bin/python scripts/mt8_check.py

Правило автора: последним слоем среди мест 2..8 кандидаты «в полосе» по массе (|ppm − (−1.5)| ≤ 7, ppm = (масса кандидата − нейтральная
масса молекулы) / масса · 1e6, нейтральная масса — медиана по спектрам) встают перед кандидатами вне полосы, порядок внутри групп
сохраняется; лидер и места 9–25 не трогаются. Вариант B (у автора выключен): лидер вне полосы уступает первому из мест 2–4 с
|ppm − центр| ≤ 3. Реализация своя (формула из текста ячейки), списки — стадия `pre_apex_extlib` базы 0.495.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet",
        "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201,
       '[M+Cl]-': 34.969402}
CENTER, BAND, TOP = -1.5, 7.0, 8


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(0)
    rr = lambda i: 1 / (i + 1) if i >= 0 else 0.0  # noqa: E731
    mass = {}
    for which in ("t", "k", "h"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / TEST[which], columns=["molecule_id", "precursor_mz", "adduct"])
        te["nm"] = pd.to_numeric(te.precursor_mz, errors="coerce") - te.adduct.map(ADD)
        te = te[np.isfinite(te.nm) & (te.nm > 50)]
        neutral = {str(k): float(v) for k, v in te.groupby(te.molecule_id.astype(str)).nm.median().items()}
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        rows = []
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            c = [x for x in v.split(";") if x]
            if m not in ans or m not in neutral or not c:
                continue
            d = []
            for s in c:
                if s not in mass:
                    mol = Chem.MolFromSmiles(s)
                    mass[s] = float(Descriptors.ExactMolWt(mol)) if mol is not None else None
                d.append(None if mass[s] is None else abs((mass[s] - neutral[m]) / neutral[m] * 1e6 - CENTER))
            ks = [kc.get(x) for x in c]
            i0 = ks.index(ans[m]) if ans[m] in ks else -1
            k = min(len(c), TOP)
            idx = list(range(1, k))
            keep = [i for i in idx if d[i] is not None and d[i] <= BAND]
            out = [i for i in idx if i not in keep]
            order = [0] + keep + out + list(range(k, len(c)))
            j = order.index(i0) if i0 >= 0 else -1
            # вариант B: лидер вне полосы уступает первому из мест 2–4 с отклонением ≤ 3
            jb = j
            lead_sw = False
            if d[0] is not None and d[0] > BAND:
                for q in range(1, min(4, len(c))):
                    if d[q] is not None and d[q] <= 3.0:
                        lead_sw = True
                        jb = 0 if i0 == q else (order.index(i0) if i0 > 0 else (q if i0 == 0 else -1))
                        break
            rows.append(dict(m=m, set=name_of(which, m, grp), i0=i0, j=j, jb=jb, moved=order != list(range(len(c))), lead_out=d[0] is not None and d[0] > BAND,
                             ans_dev=d[i0] if i0 >= 0 else np.nan, n_out28=len(out), lead_sw=lead_sw))
        x_all = pd.DataFrame(rows)
        for s, x in x_all.groupby("set"):
            base = np.array([rr(i) for i in x.i0]); new = np.array([rr(i) for i in x.j]); nb = np.array([rr(i) for i in x.jb])
            dl = new - base
            lo, hi = np.percentile(dl[rng.integers(0, len(dl), size=(10000, len(dl)))].sum(1), [2.5, 97.5])
            a = x.ans_dev.dropna()
            print(f"{s:28s} молекул {len(x):3d} | ответ в списке {int((x.i0 >= 0).sum())}, из них в полосе {int((a <= BAND).sum())} (медиана отклонения {a.median():.1f} ppm) | "
                  f"списков с перестановкой {int(x.moved.sum())}, кандидатов вне полосы на местах 2–8: {int(x.n_out28.sum())} | ΔRR {dl.sum():+.2f} [{lo:+.2f}; {hi:+.2f}], "
                  f"вверх / вниз {int((dl > 0).sum())} / {int((dl < 0).sum())} | вариант B: замен лидера {int(x.lead_sw.sum())}, найдено {int(((x.jb == 0) & (x.i0 != 0)).sum())}, "
                  f"потеряно {int(((x.i0 == 0) & (x.jb != 0)).sum())}")


if __name__ == "__main__":
    main()
