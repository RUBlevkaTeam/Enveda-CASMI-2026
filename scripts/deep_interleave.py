"""Отбор изомеров PubChem до финального скоринга: только FPNet против чередования FPNet и DreaMS-DANN (EXPERIMENTS §149).

  .venv/bin/python scripts/deep_interleave.py

Данные §131: 79 молекул псевдотестов (BN — ответа в списке нет, FPNet слепа; SN — ответа нет, FPNet видит; LC — лидер верен), для
каждой — изомеры PubChem истинной формулы (до 3 000, с ответом внутри) и скоры трёх наших моделей (FPNet f·z, MSNet-DANN, DreaMS-DANN).
Слой `enst` (§139) берёт первые 500 по FPNet и ранжирует их по среднему z трёх моделей; здесь то же сравнивается с отбором 500
чередованием двух списков (FPNet, DreaMS-DANN). Место ответа считается по официальному ключу метрики (канонический таутомер).
Формула на Kaggle — формула лидера списка: где она не совпадает с истинной, ответ недостижим (столбец «формула лидера верна»).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402

RDLogger.DisableLog("rdApp.*")
D = Path("/mnt/raid/ashot/gen/pcrank_check")
TOPN = 500
_te = rdMolStandardize.TautomerEnumerator()
_kc = {}


def mkey(s):
    if s not in _kc:
        k = None
        m = Chem.MolFromSmiles(s)
        if m is not None:
            try:
                k = Chem.MolToInchiKey(_te.Canonicalize(m))[:14] if m.GetNumHeavyAtoms() <= 70 else None
            except Exception:
                k = None
            k = k or Chem.MolToInchiKey(m)[:14]
        _kc[s] = k
    return _kc[s]


def zs(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)


def main():
    lab = json.load(open(D / "isomer_deep_labels.json"))
    fp, dr, pc = (json.load(open(D / f"deep_scores_{n}.json")) for n in ("fpnet", "dreamsdann", "pcdann"))
    lead_form, in_list = {}, {}
    for name, (run, answers) in U.SETS.items():
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        for m, v in zip(sub.molecule_id, sub.smiles):
            mol = Chem.MolFromSmiles(v.split(";")[0])
            lead_form[m] = CalcMolFormula(mol) if mol is not None else None
            in_list[m] = v.split(";")
    rows = []
    for m, L in lab.items():
        f, d, p = fp.get(m, {}), dr.get(m, {}), pc.get(m, {})
        cands = [c for c in d if c in f and c in p]
        if len(cands) < 3:
            continue
        ak = mkey(L["answer"])
        tf = CalcMolFormula(Chem.MolFromSmiles(L["answer"]))
        full = [k for k in lead_form if k.endswith(m) or k == m]
        lf = lead_form.get(full[0]) if full else None
        fa, da, pa = (np.array([x[c] for c in cands], float) for x in (f, d, p))
        of, od = np.argsort(-fa, kind="stable"), np.argsort(-da, kind="stable")
        selA = list(of[:TOPN])
        selB, seen = [], set()
        for a, b in zip(of, od):
            for i in (a, b):
                if i not in seen and len(selB) < TOPN:
                    seen.add(i)
                    selB.append(i)
        have = {mkey(s) for s in in_list.get(full[0], [])} if full else set()
        r = dict(m=m, g=L["group"], n=len(cands), capped=L["n_iso"] > L["n_sent"], form_ok=lf == tf)
        for tag, sel in (("A", selA), ("B", selB)):
            sel = np.array(sel)
            sc = (zs(fa[sel]) + zs(da[sel]) + zs(pa[sel])) / 3
            order = sel[np.argsort(-sc, kind="stable")]
            keys, newk = [], []
            for i in order:
                k = mkey(cands[i])
                if k and k not in keys:
                    keys.append(k)
                    if k not in have:
                        newk.append(k)
            r[f"{tag}_in"] = ak in keys
            r[f"{tag}_rank"] = keys.index(ak) + 1 if ak in keys else np.nan
            r[f"{tag}_new"] = newk.index(ak) + 1 if ak in newk else np.nan      # место среди кандидатов, которых нет в списке форка
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(D / "deep_interleave.csv", index=False)

    def line(q, name):
        if not len(q):
            return
        s = f"  {name:<44} n={len(q):2d} |"
        for tag, nm in (("A", "FPNet-500"), ("B", "чередование")):
            s += (f" {nm}: дошёл {int(q[tag + '_in'].sum()):2d}, ≤25 {int((q[tag + '_rank'] <= 25).sum()):2d}, ≤3 {int((q[tag + '_rank'] <= 3).sum()):2d}, "
                  f"первый новый {int((q[tag + '_new'] == 1).sum()):2d}, новый ≤3 {int((q[tag + '_new'] <= 3).sum()):2d} |")
        print(s)
    for g in ("BN", "SN", "LC"):
        q = t[t.g == g]
        line(q, f"{g}: все")
        line(q[~q.capped], f"{g}: полный набор изомеров")
        line(q[q.form_ok], f"{g}: формула лидера верна")
    hard = t[t.g.isin(["BN", "SN"])]
    line(hard, "BN + SN: все")
    line(hard[~hard.capped], "BN + SN: полный набор изомеров")
    line(hard[hard.form_ok], "BN + SN: формула лидера верна")
    print("формула лидера верна:", t.groupby("g").form_ok.agg(["sum", "size"]).to_dict("index"))


if __name__ == "__main__":
    main()
