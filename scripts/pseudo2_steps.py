"""Три шага базы 0.495 с известным приростом на LB — на псевдотесте, с парным бутстрепом по молекулам (EXPERIMENTS §158).

  .venv/bin/python scripts/pseudo2_steps.py k        # набор kozykappa (R1k)
  .venv/bin/python scripts/pseudo2_steps.py h t      # наши наборы для сравнения (t — по подмножествам r1t_/r1l_/r1n_)

Шаги и их прирост на LB: `e006_control` → `baseline0465` (0.440 → 0.465), `control_V2` → `before_mass_lead` (0.468 → 0.477),
`before_mass_lead` → `pre_apex_extlib` (0.477 → 0.492). Последняя стадия (ExtLib) не считается: её библиотека — источник наборов.
Для каждого шага: ΔRR (сумма по молекулам), Δ MRR и 95%-й интервал парного бутстрепа (10 000 выборок молекул с возвращением),
доля выборок с Δ > 0. Рядом — профиль мест ответа на стадии `pre_apex_extlib` против публичной части LB (46 / 7 / 2 / 46%).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pseudo2_profile import ROOT, SETS, answers, keys_for, ranks  # noqa: E402

STEPS = [("submission_e006_control", "submission_baseline0465", 0.440, 0.465),
         ("submission_control_V2", "submission_before_mass_lead", 0.468, 0.477),
         ("submission_before_mass_lead", "submission_pre_apex_extlib", 0.477, 0.492)]
LB_N = 127


def rr(r, ids):
    return np.array([1 / r[m] if r[m] else 0.0 for m in ids])


def main(which):
    run, af = SETS[which]
    run = ROOT / run
    ans = answers(af)
    names = sorted({s for st in STEPS for s in st[:2]})
    subs = {s: pd.read_csv(run / f"{s}.csv", dtype=str, keep_default_na=False) for s in names}
    kc = keys_for([x for t in subs.values() for v in t.smiles for x in v.split(";") if x])
    rk = {s: ranks(t, ans, kc) for s, t in subs.items()}
    rng = np.random.default_rng(0)
    for pre in af:
        ids = sorted(m for m in rk[names[0]] if m.startswith(pre) and all(m in rk[s] for s in names))
        n = len(ids)
        v = [rk["submission_pre_apex_extlib"][m] for m in ids]
        prof = [sum(x == 1 for x in v), sum(x == 2 for x in v), sum(x > 2 for x in v), sum(x == 0 for x in v)]
        print(f"\n== набор {which}{' ' + pre if pre else ''}: {n} молекул; на стадии pre_apex_extlib MRR {rr(rk['submission_pre_apex_extlib'], ids).mean():.4f}, "
              f"места 1 / 2 / 3–25 / нет: {' / '.join(f'{100 * x / n:.0f}%' for x in prof)} (LB: 46 / 7 / 2 / 46%)")
        boot = rng.integers(0, n, size=(10000, n))
        signs = []
        for a, b, la, lb in STEPS:
            d = rr(rk[b], ids) - rr(rk[a], ids)
            bs = d[boot].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            signs.append((d.sum() > 0, lo > 0))
            print(f"  {a.replace('submission_', ''):18s} → {b.replace('submission_', ''):18s} LB {lb - la:+.3f} ({(lb - la) * LB_N:+.1f} RR на 127) | "
                  f"здесь ΔRR {d.sum():+6.2f}, ΔMRR {d.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], P(Δ>0) {100 * (bs > 0).mean():.0f}%, "
                  f"молекул вверх / вниз {int((d > 0).sum())} / {int((d < 0).sum())}")
        pos, sig = sum(s[0] for s in signs), sum(s[1] for s in signs)
        verdict = ("воспроизводит LB" if pos == 3 and sig >= 2 else "четвёртый набор для счёта механизмов" if pos == 2 else
                   "все три в плюс, но значимых меньше двух — между первым и вторым исходом" if pos == 3 else "не воспроизводит LB")
        print(f"  критерий §158: шагов в плюс {pos} из 3, из них интервал исключает ноль у {sig} → {verdict}")


if __name__ == "__main__":
    for w in sys.argv[1:] or ["k"]:
        main(w)
