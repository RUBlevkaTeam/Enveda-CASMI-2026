"""Внешний разбор 24.11: агликон по остатку спектра после потери гексозы и библиотечный эталон вместо лидера (EXPERIMENTS §194).

  .venv/bin/python scripts/glyco_lib_check.py

Списки — до ExtLib, наборы h (R1h), t (R1t / R1l / R1n), k (R1k). Эталоны — спектры [M+H]+ train (соревнование), структуры псевдотестов в train нет.
1) гексоза: у запроса [M+H]+ пик prec − 162.0528 ± 0.005 (≥ 5% максимума ниже предшественника). По оставшимся пикам (≤ m/z агликона + 1.5)
   косинус (√I, 0.01 Да) с эталонами train, у которых предшественник [M+H]+ = prec − 162.0528 (± 5 ppm, все структуры) → лучший агликон;
   изомеры PubChem формулы лидера, у которых отщепление гексозы (разрыв O-гликозида) даёт этот агликон. Если ровно один и его нет в списке — вставка на
   №3 (добавляется, остальное сдвигается); если уже в списке — ничего.
2) библиотека: молекулы с library_max ≥ 0.9; эталон train с наибольшим косинусом к запросу (предшественник ± 5 ppm, тот же аддукт); если его ключ ≠ ключу лидера
   и первого кандидата канала PubChem нет в списке — он вставляется на №3.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import isomer_top_local as I  # noqa: E402
import pseudo2_profile as P  # noqa: E402
from fiora_slates_eval import cosine, merge  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}
HEX = 162.052824
MODES = {"[M+H]+": (0.0, "[M+H]+"), "[M+NH4]+": (17.026549, "[M+H]+"), "[M-H]-": (0.0, "[M-H]-")}   # ион агликона = предшественник − сдвиг − 162.0528
NEED = {}


def load_refs(masses):
    """Спектры [M+H]+ train с предшественником из списка масс ± 10 ppm."""
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    masses = np.sort(np.unique(np.round(masses, 4)))
    out = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["adduct", "precursor_mz", "inchikey14", "normalized_smiles"]).to_pandas()
        pm = t.precursor_mz.to_numpy(float)
        j = np.searchsorted(masses, pm)
        near = np.minimum(np.abs(masses[np.clip(j, 0, len(masses) - 1)] - pm), np.abs(masses[np.clip(j - 1, 0, len(masses) - 1)] - pm)) <= pm * 1e-5 + 1e-4
        idx = np.flatnonzero(near & t.adduct.isin(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-"]).to_numpy())
        if not len(idx):
            continue
        f = pf.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
        x = t.iloc[idx].copy()
        x["mzs"], x["its"] = f.ms2_mzs.iloc[idx].values, f.ms2_normalized_intensities.iloc[idx].values
        out.append(x)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def hexosides(args):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    s, formula, akey = args
    m = Chem.MolFromSmiles(s)
    if m is None or CalcMolFormula(m) != formula:
        return None
    patt = Chem.MolFromSmarts("[C;R:1]([O;R])-[O;!R:2]-[#6:3]")
    for a, _, o, _ in m.GetSubstructMatches(patt):
        rw = Chem.RWMol(m)
        rw.RemoveBond(a, o)
        for fr in Chem.GetMolFrags(rw, asMols=False):
            if o in fr:
                try:
                    q = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(rw, atomsToUse=list(fr)))
                    if q is not None and Chem.MolToInchiKey(q)[:14] == akey:
                        rest = [x for x in range(m.GetNumAtoms()) if x not in fr]
                        sp = Chem.MolFragmentToSmiles(rw, atomsToUse=rest)
                        sm = Chem.MolFromSmiles(sp)
                        if sm is not None and sum(x.GetSymbol() == "C" for x in sm.GetAtoms()) == 6 and sum(x.GetSymbol() == "O" for x in sm.GetAtoms()) == 5:
                            return s
                except Exception:  # noqa: BLE001
                    pass
    return None


def main():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sets = {}
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = ROOT / run
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / TEST[which])
        sets[which] = dict(run=run, ans=P.answers(af), sub=sub, te=te[te.adduct.isin(list(MODES) + ["[M+Na]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-"])].assign(m=te.molecule_id.astype(str)))
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        sets[which]["lib"] = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        sets[which]["pc"] = json.load(open(run / "pc_lists.json"))
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        sets[which]["grp"] = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
    # 1) триггеры
    trig, want = [], []
    for which, S in sets.items():
        for (m, ad), g in S["te"].groupby(["m", "adduct"]):
            if ad not in MODES:
                continue
            pmz = float(g.precursor_mz.median())
            q = merge(g.ms2_mzs, g.ms2_normalized_intensities, pmz)
            if q is None:
                continue
            a = pmz - MODES[ad][0] - HEX
            i = np.flatnonzero(np.abs(q[0] - a) <= 0.005)
            mx = (q[1] ** 2).max()
            if len(i) and (q[1][i] ** 2).max() >= 0.05 * mx and a > 100:
                trig.append((which, m, pmz, a, q, ad))
                want.append(a)
    libm = {(w, m, ad): float(g.precursor_mz.median()) for w, S in sets.items() for (m, ad), g in S["te"].groupby(["m", "adduct"]) if S["lib"].get(m, 0) >= 0.9}
    refs = load_refs(np.array(want + list(libm.values())))
    print("триггер потери гексозы:", {w: sum(t[0] == w for t in trig) for w in sets}, "| молекул со спектром:", {w: S["te"].m.nunique() for w, S in sets.items()}, "| эталонов", len(refs), "| пар (молекула, аддукт) с library_max ≥ 0.9:", {w: sum(k[0] == w for k in libm) for w in sets}, flush=True)
    ref_m = refs.precursor_mz.to_numpy(float)
    rows = []
    with Pool(12) as pool:
        for which, m, pmz, a, q, ad in trig:
            S = sets[which]
            if m not in S["ans"]:
                continue
            x = refs[(np.abs(ref_m - a) <= a * 5e-6) & (refs.adduct == MODES[ad][1]).to_numpy()]
            qi = merge([q[0]], [q[1] ** 2], a + 1.5 + 1.5)
            if qi is None or not len(x):
                rows.append(dict(which=which, m=m, set=name_of(which, m, S["grp"]), stage="нет эталонов агликона"))
                continue
            best = {}
            for r in x.itertuples():
                rs = merge([r.mzs], [r.its], a + 1.5 + 1.5)
                c = cosine(qi, rs)
                if np.isfinite(c) and c > best.get(r.inchikey14, (-1, ""))[0]:
                    best[r.inchikey14] = (c, r.normalized_smiles)
            if not best:
                continue
            top = max(best, key=lambda k: best[k][0])
            lst = [z for z in S["sub"].set_index("molecule_id").smiles[m].split(";") if z]
            f0 = CalcMolFormula(Chem.MolFromSmiles(lst[0]))
            ag = Chem.MolFromSmiles(best[top][1])
            ak = Chem.MolToInchiKey(ag)[:14]
            # изомеры формулы лидера, дающие этот агликон
            mass = I.formula_mass(f0)
            if not I.W:
                I.init(np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64))
            lo, hi = int(np.searchsorted(I.W["m"], mass - 5e-4)), int(np.searchsorted(I.W["m"], mass + 5e-4, "right"))
            cands = [bytes(I.W["b"][I.W["o"][i]:I.W["o"][i + 1]]).decode("ascii", "replace") for i in range(lo, hi)]
            found = [c for c in pool.map(hexosides, [(c, f0, ak) for c in cands], chunksize=200) if c]
            print("   гексоза", m, ad, "агликон по рангу:", [(k, round(v[0], 3)) for k, v in sorted(best.items(), key=lambda z: -z[1][0])[:4]], "из", len(best), "| формула лидера", f0, "изомеров", len(cands), "дают лучший агликон:", len(found), "| верная структура у молекулы среди найденных:", S["ans"][m] in {_kc.get(z) for z in found} if (_kc := P.keys_for(found) if found else {}) else False)
            kk = {Chem.MolToInchiKey(Chem.MolFromSmiles(c))[:14]: c for c in found}
            rows.append(dict(which=which, m=m, set=name_of(which, m, S["grp"]), stage="ok", nref=len(best), cos=round(best[top][0], 3), nhex=len(kk), hex=list(kk.values())[:2], lst=lst, ag=best[top][1]))
    # ключи метрики
    allk = [z for r in rows if r["stage"] == "ok" for z in r["lst"] + r["hex"]]
    kc = P.keys_for(allk)
    agg = {}
    for r in rows:
        S = sets[r["which"]]
        a = agg.setdefault(r["set"], dict(триггер=0, эталон=0, единственный=0, вставка=0, возврат=0, сдвиг=0, dRR=0.0, уже_в_списке=0))
        a["триггер"] += 1
        if r["stage"] != "ok":
            continue
        a["эталон"] += 1
        if r["nhex"] != 1:
            continue
        a["единственный"] += 1
        ks = [kc.get(z) for z in r["lst"]]
        k = kc.get(r["hex"][0])
        ans = S["ans"][r["m"]]
        if k in ks:
            a["уже_в_списке"] += 1
            continue
        a["вставка"] += 1
        r0 = ks.index(ans) + 1 if ans in ks else 0
        z = ks[:2] + [k] + ks[2:]
        r1 = z[:25].index(ans) + 1 if ans in z[:25] else 0
        a["возврат"] += r0 == 0 and r1 > 0
        a["сдвиг"] += r0 > 0 and r1 > r0
        a["dRR"] += (1 / r1 if r1 else 0) - (1 / r0 if r0 else 0)
        print("   вставка", r["m"], r["set"], "место ответа", r0, "→", r1, "косинус агликона", r["cos"], "эталонов", r["nref"])
    print("1) гексоза:", agg)
    # 2) библиотека
    agg2, det = {}, []
    for which, S in sets.items():
        ans = S["ans"]
        for m, gm in S["te"].groupby("m"):
            if S["lib"].get(m, 0) < 0.9 or m not in ans:
                continue
            best = {}
            for ad, g in gm.groupby("adduct"):
                pmz = float(g.precursor_mz.median())
                q = merge(g.ms2_mzs, g.ms2_normalized_intensities, pmz)
                x = refs[(np.abs(ref_m - pmz) <= pmz * 5e-6) & (refs.adduct == ad).to_numpy()]
                for r in x.itertuples():
                    c = cosine(q, merge([r.mzs], [r.its], pmz))
                    if np.isfinite(c) and c > best.get(r.inchikey14, (-1, ""))[0]:
                        best[r.inchikey14] = (c, r.normalized_smiles)
            lst = [z for z in S["sub"].set_index("molecule_id").smiles[m].split(";") if z]
            s = name_of(which, m, S["grp"])
            a = agg2.setdefault(s, dict(списков=0, эталон_не_лидер=0, вставка=0, возврат=0, сдвиг=0, dRR=0.0))
            a["списков"] += 1
            if not best or not (S["pc"].get(m) or {}).get("pc"):
                continue
            top = max(best, key=lambda k: best[k][0])
            kc2 = P.keys_for(lst + [best[top][1], S["pc"][m]["pc"][0]])
            ks = [kc2.get(z) for z in lst]
            if kc2.get(best[top][1]) == ks[0]:
                continue
            a["эталон_не_лидер"] += 1
            pk = kc2.get(S["pc"][m]["pc"][0])
            if pk in ks:
                continue
            a["вставка"] += 1
            r0 = ks.index(ans[m]) + 1 if ans[m] in ks else 0
            z = ks[:2] + [pk] + ks[2:]
            r1 = z[:25].index(ans[m]) + 1 if ans[m] in z[:25] else 0
            a["возврат"] += r0 == 0 and r1 > 0
            a["сдвиг"] += r0 > 0 and r1 > r0
            a["dRR"] += (1 / r1 if r1 else 0) - (1 / r0 if r0 else 0)
    print("2) библиотечный эталон:", agg2)


if __name__ == "__main__":
    main()
