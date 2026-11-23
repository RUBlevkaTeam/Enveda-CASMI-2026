"""Идея B (EXPERIMENTS §179) на псевдотестах: дают ли «родственные» соседи по набору ответ через правку структуры соседа.

  .venv/bin/python scripts/family_gen_check.py

Пары — как в считывании (scripts/family_stat.py: тот же аддукт, разность масс из таблицы биотрансформаций ± 0.003 Да,
модифицированный косинус ≥ 0.6, ≥ 6 общих пиков). Для молекулы u и соседа v с разностью масс Δ = M(u) − M(v):
  оракул      — ответ u получается правкой ОТВЕТА v (наши правила R1, casmi.gen3.edits.derive_r, до двух шагов): пара родственна на деле;
  на практике — ответ u получается правкой ЛИДЕРА списка v (ответ v в бою неизвестен).
Считается, сколько таких ответов новые (их нет в списке u стадии `pre_apex_extlib`) и сколько структур приходится генерировать.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from family_stat import FAM_DELTAS, fam_modcos, fam_spectra  # noqa: E402
from casmi.gen3 import edits  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet",
        "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}
SHIFT = {"[M+H]+": -1.007276, "[M-H]-": 1.007276}


def pairs_of(test, min_cos=0.6, min_peaks=6, tol=0.003):
    sp = fam_spectra(test)
    by = {}
    for m in sp:
        by.setdefault(sp[m][0], []).append(m)
    deltas = np.array(sorted(FAM_DELTAS.values()))
    out = []
    for ad, ms in by.items():
        pm = np.array([sp[m][1] for m in ms]); o = np.argsort(pm); pm = pm[o]; ms = [ms[i] for i in o]
        for i in range(len(ms)):
            for dlt in deltas:
                lo, hi = np.searchsorted(pm, pm[i] + dlt - tol, "left"), np.searchsorted(pm, pm[i] + dlt + tol, "right")
                for j in range(lo, hi):
                    c, n = fam_modcos(sp[ms[i]], sp[ms[j]], pm[j] - pm[i])
                    if c >= min_cos and n >= min_peaks:
                        out.append((ms[i], ms[j], float(pm[j] - pm[i]), float(c)))      # масса j больше массы i на Δ
    return out


def main():
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = ROOT / run
        ans = P.answers(af)
        asm = {}
        for pre, f in af.items():
            a = pd.read_csv(ROOT / f)
            asm.update({f"{pre}{m}": s for m, s in zip(a.molecule_id, a.smiles)})
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        lists = {str(m): [x for x in v.split(";") if x] for m, v in zip(sub.molecule_id, sub.smiles)}
        kc = P.keys_for([x for v in lists.values() for x in v])
        test = pd.read_parquet(ROOT / TEST[which], columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        prs = pairs_of(test)
        directed = [(u, v, d, c) for a, b, d, c in prs for u, v, d in ((b, a, d), (a, b, -d))]     # u получается из v правкой Δ = M(u) − M(v)
        prod_cache = {}

        def products(smiles, d):
            k = (smiles, round(d, 3))
            if k not in prod_cache:
                try:
                    prod_cache[k] = [p["smiles"] for p in edits.derive_r(smiles, d, tol=0.004, max_steps=2, max_products=120)]
                except Exception:  # noqa: BLE001
                    prod_cache[k] = []
            return prod_cache[k]
        rows = {}
        for u, v, d, c in directed:
            if u not in ans or v not in ans or v not in lists or u not in lists:
                continue
            r = rows.setdefault(u, dict(u=u, n_nb=0, oracle=False, practical=False, n_prod=0, lead_ok=False))
            r["n_nb"] += 1
            po = products(asm[v], d)
            pl = products(lists[v][0], d)
            keys = P.keys_for(po + pl)
            r["oracle"] |= ans[u] in {keys.get(x) for x in po}
            hit = ans[u] in {keys.get(x) for x in pl}
            r["practical"] |= hit
            r["n_prod"] += len(pl)
            r["lead_ok"] |= kc.get(lists[v][0]) == ans[v]
        d = pd.DataFrame(rows.values())
        if not len(d):
            print(which, "пар нет")
            continue
        ks = {u: [kc.get(x) for x in lists[u]] for u in d.u}
        d["rank"] = [ks[u].index(ans[u]) + 1 if ans[u] in ks[u] else 0 for u in d.u]
        name = lambda m: {"h": "R1h", "k": "R1k", "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]  # noqa: E731
        d["set"] = d.u.map(name)
        for s, x in d.groupby("set"):
            n_all = sum(1 for m in ans if name(m) == s)
            print(f"{s:4s} молекул {n_all:3d} | с «родственником» {len(x):3d} | оракул (ответ = правка ответа соседа): {int(x.oracle.sum()):3d} | "
                  f"на практике (правка лидера соседа): {int(x.practical.sum()):3d}, из них ответа не было в списке {int((x.practical & (x['rank'] == 0)).sum())}, "
                  f"был ниже 1-го {int((x.practical & (x['rank'] > 1)).sum())}, уже 1-й {int((x.practical & (x['rank'] == 1)).sum())} | "
                  f"структур на молекулу (медиана) {int(x.n_prod.median())} | среди молекул с соседом без ответа в списке {int((x['rank'] == 0).sum())}")


if __name__ == "__main__":
    main()
