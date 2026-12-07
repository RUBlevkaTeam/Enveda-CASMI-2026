"""Проверка правила «согласованная пара из train»: Ar–OH → Ar–CH2–OH (+CH2) у спектрального родителя (EXPERIMENTS §221).

  OMP_NUM_THREADS=1 .venv/bin/python scripts/mmp_ch2o_check.py h tln k

Правило зафиксировано до проверки (по разбору h_a1425d): родители — из modloc_pseudo (`parents_<set>.pkl`: мод. косинус ≥ 0.6 при ≥ 6
пиках, первые 5, своя группа аддуктов — [M+Cl]- входит в nH) со сдвигом Δ = +14.0157; продукты — замена на каждом ароматическом OH, которых
нет среди штатных вариантов casmi.gen3.edits с тем же Δ. Балл продукта — взвешенная доля пиков запроса, объяснённых фрагментами
(fragments.explain, как в §153). Отрыв — балл лучшего продукта минус следующий продукт того же правила (у одного места — минус лучший
штатный вариант). Срабатывание: отрыв ≥ 0.20 и продукта нет в первых 3 списка базы → продукт ставится (или поднимается) 3-м. Списки базы — casmi_c3ins_pseudo
(последние сохранённые полные списки на псевдотестах; списков o524k на псевдотестах нет).
R1h — набор, на котором правило найдено (воспроизведение), TLN и k — независимые.
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import modloc_pseudo as MP  # noqa: E402

LISTS = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo"
LIST_OF = {"h": "h", "tln": "t", "k": "k"}
D = 14.0157
RULE = {"arom_OH_to_CH2OH": ("[c:1]-[OH1:2]>>[c:1]-[CH2]-[O:2]", dict(C=1, H=2))}
GAP = 0.20
G = {}


def _init(which):
    MP._quiet()
    test, ans, mols, _ = MP.load_set(which)
    G.update(ans=ans, mols=mols)


def _one(job):
    from rdkit import Chem
    from casmi import fragments as FR
    from casmi import modloc as ML
    from casmi.e1 import chem
    qid, pars = job
    x = Chem.MolFromSmiles(G["ans"][qid])
    std = chem.standardize_smiles(Chem.MolToSmiles(x)) if x is not None else None
    akey = chem.raw_key(std) if std else None
    mo = G["mols"][qid]
    best = None
    pool_hit = False
    for p in pars:
        if abs(p["delta"] - D) > 0.003:
            continue
        try:
            _, new = ML.variants(p["smiles"], D, rules=RULE)
            _, old = ML.variants(p["smiles"], D)
        except Exception:
            continue
        ok = {v["key"] for v in old}
        new = [v for v in new if v["key"] not in ok and v["key"]]
        if not new:
            continue
        pool_hit |= any(v["key"] == akey for v in new)
        qs = mo.spec.get(p["g"], [])[:4]
        if not qs:
            continue
        pol = 1 if p["g"].startswith("p") else -1

        def ex(s):
            return float(np.nan_to_num(np.nanmean([FR.explain(s, y[0], y[1] ** 2, pol)[2] for y in qs]), nan=0.0))

        en = np.array([ex(v["smiles"]) for v in new])
        o = np.argsort(-en)
        if len(new) > 1:
            gap = en[o[0]] - en[o[1]]
        else:
            gap = en[o[0]] - max([ex(v["smiles"]) for v in old] or [0.0])
        c = dict(q=qid, parent=p["smiles"], sim=p["sim"], g=p["g"], n_new=len(new), top=new[o[0]]["smiles"], top_key=new[o[0]]["key"],
                 top_ex=en[o[0]], gap=gap, hit_top=new[o[0]]["key"] == akey)
        if best is None or gap > best["gap"]:
            best = c
    return dict(q=qid, akey=akey, pool_hit=pool_hit, best=best)


def main():
    from casmi.e1 import chem
    MP._quiet()
    kc = {}

    def rk(s):
        if s not in kc:
            st = chem.standardize_smiles(s)
            kc[s] = chem.raw_key(st) if st else None
        return kc[s]

    for which in sys.argv[1:]:
        by_q = pickle.load(open(MP.OUT / f"parents_{which}.pkl", "rb"))
        jobs = [(q, v) for q, v in by_q.items() if any(abs(p["delta"] - D) <= 0.003 for p in v)]
        with Pool(12, initializer=_init, initargs=(which,)) as pool:
            R = list(pool.imap_unordered(_one, jobs, chunksize=1))
        sub = pd.read_csv(LISTS / f"{LIST_OF[which]}_lists.csv", dtype=str, keep_default_na=False)
        base = {m: [rk(s) for s in v.split(";") if s] for m, v in zip(sub.molecule_id, sub.smiles)}
        n_q = len(sub)
        fired, found, lost, d_rr = [], 0, 0, 0.0
        for r in R:
            b = r["best"]
            if b is None or b["gap"] < GAP or r["q"] not in base:
                continue
            L = base[r["q"]]
            if b["top_key"] in L[:3]:
                continue
            if b["top_key"] in L:                               # уже в списке ниже 3-го места — поднимается на 3-е
                rest = [k for k in L if k != b["top_key"]]
                new = rest[:2] + [b["top_key"]] + rest[2:]
            else:
                new = L[:2] + [b["top_key"]] + L[2:len(L) - 1] if len(L) >= 25 else L[:2] + [b["top_key"]] + L[2:]
            a = r["akey"]
            rr0 = 1 / (L.index(a) + 1) if a in L else 0.0
            rr1 = 1 / (new.index(a) + 1) if a in new else 0.0
            d_rr += rr1 - rr0
            found += rr1 > rr0
            lost += rr1 < rr0
            fired.append((r["q"], round(b["gap"], 3), round(b["top_ex"], 3), b["hit_top"], b["top"], b["parent"], round(b["sim"], 3)))
        n_cand = sum(r["best"] is not None for r in R)
        print(f"[{which}] молекул {n_q}; с родителем Δ+CH2 {len(jobs)}; с продуктами правила {n_cand}; "
              f"ответ среди продуктов {sum(r['pool_hit'] for r in R)} (из них нет в списке базы "
              f"{sum(r['pool_hit'] and r['akey'] not in base.get(r['q'], []) for r in R)})", flush=True)
        print(f"[{which}] срабатываний (отрыв ≥ {GAP}, продукта нет в первых 3) {len(fired)}: верных {found}, сдвинуто вниз верных {lost}, "
              f"ΔMRR {d_rr / n_q:+.4f}", flush=True)
        for f in fired:
            print("   ", f, flush=True)
        gaps = sorted([round(r["best"]["gap"], 3) for r in R if r["best"] is not None], reverse=True)[:15]
        print(f"[{which}] отрывы лучших продуктов (верх 15): {gaps}", flush=True)


if __name__ == "__main__":
    main()
