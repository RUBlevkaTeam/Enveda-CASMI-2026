"""Химические правила MS/MS на природном псевдотесте R1h (EXPERIMENTS §122): повтор §82 на правильной химии.

  .venv/bin/python scripts/chem_rules_r1h.py

Списки форка (artifacts/pseudo_h/run). Считаем: состав ответов по группам (сахара, ацилы), как часто спектр показывает чистую потерю
группы, согласуется ли потеря со структурой ответа, и что даёт правило: «потеря G видна, у лидера G нет → первым идёт лучший из первых K
с G» и обратное «у лидера есть G, потери нет» — только статистика.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chem_rules_audit as C  # noqa: E402

RUN = ROOT / "artifacts/pseudo_h/run"


def main():
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    a["molecule_id"] = a.molecule_id.astype(str)
    ans = dict(zip(a.molecule_id, a.metric_key))
    asmi = dict(zip(a.molecule_id, a.smiles))
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
    kc = dict(zip(ev.smiles, ev.metric_key))
    sub = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    te["molecule_id"] = te.molecule_id.astype(str)
    spec = {m: [(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz)) for r in g.itertuples()] for m, g in te.groupby("molecule_id")}
    gcache = {}

    def grp(s):
        if s not in gcache:
            gcache[s] = C.groups_of(Chem.MolFromSmiles(s))
        return gcache[s]

    rows = []
    for m, v in zip(sub.molecule_id, sub.smiles):
        if m not in ans or not m.startswith("h_"):
            continue
        lst = [x for x in v.split(";") if x]
        keys = [kc.get(x) for x in lst]
        i0 = keys.index(ans[m]) if ans[m] in keys else -1
        seen = C.losses_seen(spec.get(m, []))
        ag = grp(asmi[m])
        rows.append(dict(m=m, i0=i0, seen=seen, ag=ag, lst=lst, lead_g=grp(lst[0]) if lst else set()))
    r = pd.DataFrame(rows)
    n = len(r)
    has = r.ag.map(bool)
    print(f"молекул {n}; у ответа есть хоть одна группа: {int(has.sum())} ({has.mean():.0%}); состав:",
          pd.Series([g for s in r.ag for g in s]).value_counts().to_dict())
    sees = r.seen.map(bool)
    print(f"спектр показывает потерю хоть одной группы: {int(sees.sum())} ({sees.mean():.0%});",
          f"потеря согласуется со структурой ответа (общая группа): {int(sum(bool(s & g) for s, g in zip(r.seen, r.ag)))};",
          f"потеря есть, а у ответа такой группы нет: {int(sum(bool(s - g) for s, g in zip(r.seen, r.ag)))};",
          f"у ответа группа есть, потери не видно: {int(sum(bool(g - s) for s, g in zip(r.seen, r.ag)))}")
    rr = lambda i: 0.0 if i < 0 else 1.0 / (i + 1)  # noqa: E731
    base = np.array([rr(i) for i in r.i0])
    for K in (5, 10, 25):
        new, fired, good, bad = [], 0, 0, 0
        for x in r.itertuples():
            need = x.seen - x.lead_g
            i = x.i0
            if need and x.lst:
                pick = next((j for j, s in enumerate(x.lst[:K]) if j > 0 and need & grp(s)), None)
                if pick is not None:
                    fired += 1
                    if x.i0 == pick:
                        i, good = 0, good + 1
                    elif x.i0 == 0:
                        i, bad = 1, bad + 1
                    elif 0 < x.i0 < pick:
                        i = x.i0 + 1
            new.append(rr(i))
        d = np.array(new) - base
        print(f"правило «потеря видна, у лидера группы нет → лучший из первых {K} с группой»: сработало {fired}, верных замен {good}, потеряно верных лидеров {bad}, Δ {d.sum():+.2f} RR ({d.mean():+.4f})")
    # фильтр по согласию: доля кандидатов списка, согласных со спектром по набору групп, и место ответа среди согласных
    agree = lambda s, seen: (grp(s) & set(C.GROUPS)) >= seen  # noqa: E731
    q = r[r.seen.map(bool) & (r.i0 >= 0)]
    if len(q):
        frac = [np.mean([agree(s, x.seen) for s in x.lst]) for x in q.itertuples()]
        ans_ok = [agree(asmi[x.m], x.seen) for x in q.itertuples()]
        print(f"молекул с потерей и ответом в списке {len(q)}: ответ согласен со спектром у {int(sum(ans_ok))}; согласных кандидатов в списке в среднем {np.mean(frac):.0%}")


if __name__ == "__main__":
    main()
