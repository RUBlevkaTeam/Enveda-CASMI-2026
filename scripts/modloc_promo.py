"""Сигнал продвижения внутри списка базы: верхний продукт правки слепого родителя (EXPERIMENTS §153).

  .venv/bin/python scripts/modloc_promo.py     # после modloc_pseudo.py eval tln|h
"""
import pickle, sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import modloc_pseudo as MP
from casmi.e1 import chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
kc = {}
def rk(s):
    if s not in kc:
        std = chem.standardize_smiles(s); kc[s] = chem.raw_key(std) if std else None
    return kc[s]
tot = {}
for w in ("tln", "h"):
    R = pickle.load(open(MP.OUT / f"eval_{w}.pkl", "rb"))
    by_q = pickle.load(open(MP.OUT / f"parents_{w}.pkl", "rb"))
    sub = pd.read_csv(MP.ROOT / MP.SETS[w][2] / "submission.csv", dtype=str, keep_default_na=False)
    base = {m: [rk(s) for s in v.split(";")] for m, v in zip(sub.molecule_id.astype(str), sub.smiles)}
    for simmin in (0.6, 0.8):
        for name, cond in (("верхний продукт в списке базы на месте ≥ 2", lambda r: r >= 2), ("верхний продукт на 2-м месте базы", lambda r: r == 2)):
            c = dict(n=0, right=0, lost=0, other=0)
            for x in R:
                q, a = x["q"], x["akey"]
                if not x["top"] or q not in base or by_q[q][0]["sim"] < simmin: continue
                t = x["top"][0][0]; b = base[q]
                if t not in b: continue
                r = b.index(t) + 1
                if not cond(r): continue
                c["n"] += 1
                if t == a: c["right"] += 1
                elif b[0] == a: c["lost"] += 1
                else: c["other"] += 1
            print(w, f"сходство родителя ≥ {simmin}:", name, c)
