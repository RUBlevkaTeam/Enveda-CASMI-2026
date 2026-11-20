"""Ограничение «ответы теста не повторяются» на списках форка для псевдотестов (EXPERIMENTS §116).

  .venv/bin/python scripts/unique_fork_pseudo.py

В видимом тесте 400 молекул — 400 разных ключей метрики (molecule_id = одна 2D-структура). Значит, одна структура не может быть
ответом двух молекул. Правило: ключ, стоящий лидером у нескольких молекул, оставляем лидером только у одной (у самой уверенной),
у остальных опускаем; вариант — ключ уверенного лидера опускаем и с мест 2+ в чужих списках.
"""
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = {"R1h": (os.environ.get("CASMI_R1H_RUN", "artifacts/pseudo_h/run"), {"": "artifacts/pseudo_h/answers.csv"}),
        "R1t/l/n": (os.environ.get("CASMI_TLN_RUN", "artifacts/x1/fork_pseudo_v3_full"), {"r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv", "r1n_": "artifacts/pseudo/answers.csv"})}


_MK = {}


def _mkey(smi):
    """Официальный ключ метрики для SMILES, которого нет в таблице свидетельств."""
    if smi not in _MK:
        sys.path.insert(0, str(ROOT / "src"))
        from casmi.metric import metric_ik14
        _MK[smi] = metric_ik14(smi)
    return _MK[smi]


def load(run, answers):
    ans = {}
    for pre, f in answers.items():
        t = pd.read_csv(ROOT / f)
        ans.update({f"{pre}{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
    ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
    L = {}
    for m, v in zip(sub.molecule_id, sub.smiles):
        ks = []
        for s in v.split(";"):
            k = kc.get(s) or _mkey(s)      # кандидаты поздних слоёв (ExtLib, сеть, хвост) в таблице свидетельств отсутствуют
            if k and k not in ks:
                ks.append(k)
        L[str(m)] = ks
    return L, ans, lib


def rr(lst, a):
    return 1 / (lst.index(a) + 1) if a in lst[:25] else 0.0


def decollide(L, lib, mode="leader", drop_to=None, conf_tau=0.9):
    """mode leader: у ключа-лидера нескольких молекул остаётся одна (макс. library_max, затем меньший список изомеров не знаем — по id);
    mode strong: ключ лидера с library_max ≥ conf_tau дополнительно опускается в конец во всех чужих списках."""
    out = {m: list(v) for m, v in L.items()}
    for _ in range(3):
        lead = {}
        for m, v in out.items():
            if v:
                lead.setdefault(v[0], []).append(m)
        moved = 0
        for k, ms in lead.items():
            if len(ms) < 2:
                continue
            ms = sorted(ms, key=lambda m: (-lib.get(m, 0.0), m))
            for m in ms[1:]:
                v = out[m]
                v.remove(k)
                v.insert(len(v) if drop_to is None else min(drop_to - 1, len(v)), k)
                moved += 1
        if not moved:
            break
    if mode == "strong":
        owner = {v[0]: m for m, v in out.items() if v and lib.get(m, 0.0) >= conf_tau}
        for m, v in out.items():
            for k in [k for k in v[1:] if k in owner and owner[k] != m]:
                v.remove(k)
                v.append(k)
    return out


def main():
    for name, (run, answers) in SETS.items():
        L, ans, lib = load(run, answers)
        ids = [m for m in L if m in ans]
        print(f"== {name}: молекул {len(ids)}, разных ответов {len({ans[m] for m in ids})}")
        base = np.array([rr(L[m], ans[m]) for m in ids])
        lead = {}
        for m in ids:
            if L[m]:
                lead.setdefault(L[m][0], []).append(m)
        col = {k: ms for k, ms in lead.items() if len(ms) > 1}
        nm = sum(len(v) for v in col.values())
        right = sum(sum(ans[m] == k for m in ms) for k, ms in col.items())
        print(f"   ключей-лидеров у ≥ 2 молекул: {len(col)}, молекул в таких группах {nm}, из них лидер верен у {right}; база MRR {base.mean():.4f}")
        anyw = sum(1 for m in ids for k in L[m][1:] if k in lead and m not in lead[k])
        print(f"   чужой лидер стоит на местах 2+ в списке: {anyw} вхождений")
        for label, kw in (("лидер-дубль → 2-е место", dict(drop_to=2)), ("лидер-дубль → 5-е место", dict(drop_to=5)), ("лидер-дубль → конец", dict()),
                          ("+ уверенные лидеры (lib ≥ 0.9) вниз в чужих списках", dict(mode="strong", drop_to=2)),
                          ("+ уверенные лидеры (lib ≥ 0.7)", dict(mode="strong", drop_to=2, conf_tau=0.7))):
            N = decollide({m: L[m] for m in ids}, lib, **kw)
            new = np.array([rr(N[m], ans[m]) for m in ids])
            d = new - base
            print(f"   {label:52s} Δ {d.mean():+.4f} лучше {int((d > 0).sum())} хуже {int((d < 0).sum())} лидер сменён у {sum(N[m][:1] != L[m][:1] for m in ids)}")


if __name__ == "__main__":
    main()
