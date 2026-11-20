"""Группы «общий лидер» на псевдотестах: кому правило оставляет структуру (EXPERIMENTS §148; гипотеза 1 из §143).

  .venv/bin/python scripts/dup_groups.py

Внутри псевдотестов есть изомеры (одна формула, разные ключи метрики ответов), и все группы с общим лидером состоят из них. Для каждой
группы владелец выбирается по одному из скоров свидетельств форка (ICEBERG `ice`, GLACIER `gl`, их z внутри списка, отрыв от 2-го
кандидата, library_max); у остальных лидер уходит на 2-е место, их 2-й кандидат становится первым. Считается, сколько верных первых
мест теряется и сколько ответов со 2-го места поднимается.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main():
    tot = defaultdict(lambda: np.zeros(4))      # правило → [потеряно верных первых, поднято вторых, ΔRR, смен]
    for name, (run, answers) in U.SETS.items():
        L, ans, lib = U.load(run, answers)
        a = pd.concat([pd.read_csv(ROOT / p).assign(molecule_id=lambda d, pre=pre: pre + d.molecule_id.astype(str)) for pre, p in answers.items()])
        a = a[a.molecule_id.isin(ans)]
        form = {m: CalcMolFormula(Chem.MolFromSmiles(s)) for m, s in zip(a.molecule_id, a.smiles) if Chem.MolFromSmiles(s) is not None}
        byf = defaultdict(set)
        for m, f in form.items():
            byf[f].add(ans[m])
        partner = [m for m, f in form.items() if len(byf[f]) >= 2]
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet")
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
        sc = {(str(m), k): (i, g) for m, k, i, g in zip(ev.molecule_id, ev.metric_key, ev.ice, ev.gl) if isinstance(k, str)}
        lists = {}
        for m, v in zip(sub.molecule_id, sub.smiles):
            ks = []
            for s in v.split(";"):
                x = kc.get(s) or U._mkey(s)
                if x and x not in ks:
                    ks.append(x)
            lists[m] = ks
        lead = {m: lists[m][0] for m in lists if m in ans and lists[m]}
        cnt = Counter(lead.values())
        groups = defaultdict(list)
        for m, k in lead.items():
            if cnt[k] >= 2:
                groups[k].append(m)
        same_formula = sum(len({form.get(m) for m in ms}) == 1 and len({ans[m] for m in ms}) == len(ms) for ms in groups.values())
        place = Counter()
        for ms in groups.values():
            for m in ms:
                ks = lists[m]
                place["1" if ks[0] == ans[m] else "2" if len(ks) > 1 and ks[1] == ans[m] else "3-25" if ans[m] in ks[:25] else "нет"] += 1
        print(f"== {name}: молекул с ответом {len(ans)}, с изомерным партнёром в наборе {len(partner)}; групп с общим лидером {len(groups)} "
              f"({sum(map(len, groups.values()))} молекул), из них «одна формула, разные ответы» {same_formula}; место ответа {dict(place)}")

        def z(m, k, col):
            v = np.array([sc.get((m, x), (np.nan, np.nan))[col] for x in lists[m]], float)
            x = sc.get((m, k), (np.nan, np.nan))[col]
            if not np.isfinite(x) or np.isfinite(v).sum() < 3:
                return np.nan
            return (x - np.nanmean(v)) / (np.nanstd(v) + 1e-9)

        def margin(m, col):
            ks = lists[m]
            if len(ks) < 2:
                return np.nan
            a1, a2 = sc.get((m, ks[0]), (np.nan,) * 2)[col], sc.get((m, ks[1]), (np.nan,) * 2)[col]
            return a1 - a2

        rules = {"ice": lambda m, k: sc.get((m, k), (np.nan,) * 2)[0], "gl": lambda m, k: sc.get((m, k), (np.nan,) * 2)[1],
                 "z(ice)": lambda m, k: z(m, k, 0), "z(gl)": lambda m, k: z(m, k, 1), "z(ice)+z(gl)": lambda m, k: z(m, k, 0) + z(m, k, 1),
                 "отрыв ice": lambda m, k: margin(m, 0), "отрыв gl": lambda m, k: margin(m, 1), "library_max": lambda m, k: float(lib.get(m, np.nan))}
        for rn, f in rules.items():
            lost = up = chg = 0
            d = 0.0
            for k, ms in groups.items():
                v = {m: f(m, k) for m in ms}
                if not all(np.isfinite(x) for x in v.values()):
                    continue                      # правило не судит группу, где у кого-то нет скора
                owner = max(ms, key=lambda m: v[m])
                for m in ms:
                    if m == owner or len(lists[m]) < 2:
                        continue
                    chg += 1
                    ks = lists[m]
                    if ks[0] == ans[m]:
                        lost += 1
                        d -= 0.5
                    elif ks[1] == ans[m]:
                        up += 1
                        d += 0.5
            tot[rn] += np.array([lost, up, d, chg])
            print(f"   {rn:>13}: смен {chg:2d}, потеряно верных первых {lost}, поднято вторых {up}, ΔRR {d:+.1f}")
    print("== оба набора вместе")
    for rn, v in tot.items():
        print(f"   {rn:>13}: смен {int(v[3]):2d}, потеряно верных первых {int(v[0])}, поднято вторых {int(v[1])}, ΔRR {v[2]:+.1f}")


if __name__ == "__main__":
    main()
