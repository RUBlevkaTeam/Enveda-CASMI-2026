"""Сухой прогон правила NPX (scripts/make_fork_npx.py) на списках псевдотестов (EXPERIMENTS §164).

  .venv/bin/python scripts/npx_dry.py

Множество «природные» локально: первый блок InChIKey всех записей COCONUT (csv 11.2026) + таблица NP dmitriigluzdov (ik14 и
scorer_key) — приближение к тому, что видит кернел (pool_meta src ≥ 2 + та же таблица). Списки — стадия `pre_apex_extlib`.
Защита лидера по библиотечному совпадению ≥ 0.9 (frozen_candidate_evidence); продвижений ExtLib на этой стадии ещё нет.
Оговорка: R1k, R1n и половина R1h набраны из тех же баз природных соединений — там правило выигрывает по построению.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    nat = set(pd.read_csv("/mnt/raid/ashot/gen/ext/coconut/coconut_csv-11-2026.csv", usecols=["standard_inchi_key"]).standard_inchi_key.dropna().str[:14])
    n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["ik14", "scorer_key"])
    nat |= set(n.ik14.dropna()) | set(n.scorer_key.dropna())
    print("природных ключей", len(nat))
    cache = {}

    def key(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
        return cache[s]

    for which in ("k", "h", "t"):
        run, af = P.SETS[which]
        run = P.ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        rows = []
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans:
                continue
            c = [x for x in v.split(";") if x]
            f = [key(x) in nat for x in c]
            prot = lib.get(m, 0.0) >= 0.9
            head = [0] if prot else []
            rest = list(range(1 if prot else 0, len(c)))
            order = head + [i for i in rest if f[i]] + [i for i in rest if not f[i]] if any(f) else list(range(len(c)))
            ks = []
            for x in c:
                k = kc.get(x)
                ks.append(k)
            i0 = next((i for i, k in enumerate(ks) if k == ans[m]), None)
            r0 = i0 + 1 if i0 is not None else 0
            r1 = order.index(i0) + 1 if i0 is not None else 0
            name = {"k": "R1k " + grp.get(m, ""), "h": "R1h, ответ " + ("в таблице NP" if grp.get(m) == "да" else "вне таблицы NP"),
                    "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]
            rows.append(dict(set=name, r0=r0, r1=r1, lead_nat=bool(f and f[0]), ans_nat=(f[i0] if i0 is not None else None), prot=prot, changed=order != list(range(len(c)))))
        d = pd.DataFrame(rows)
        for s, x in d.groupby("set"):
            rr = lambda col: (1 / x[col].where(x[col] > 0)).fillna(0)  # noqa: E731
            inl = x[x.r0 > 0]
            print(f"{s:28s} молекул {len(x):4d} | лидер не природный {100 * (~x.lead_nat).mean():3.0f}% | ответ в списке {len(inl):3d}, из них вне баз {int((inl.ans_nat == False).sum()):3d} | "  # noqa: E712
                  f"ΔRR {rr('r1').sum() - rr('r0').sum():+6.2f} (MRR {rr('r0').mean():.3f} → {rr('r1').mean():.3f}) | лидеров найдено / потеряно {int(((x.r0 != 1) & (x.r1 == 1)).sum())} / {int(((x.r0 == 1) & (x.r1 != 1)).sum())}")


if __name__ == "__main__":
    main()
