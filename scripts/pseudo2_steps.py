"""Шаги базы 0.495 с известным приростом на LB — на псевдотесте, с парным бутстрепом по молекулам (EXPERIMENTS §158).

  .venv/bin/python scripts/pseudo2_steps.py k        # набор kozykappa (R1k); при наличии artifacts/pseudo_k/groups.csv — и по группам
  .venv/bin/python scripts/pseudo2_steps.py h t      # наши наборы для сравнения (t — по подмножествам r1t_/r1l_/r1n_)

Шаги (поправка 21.11 по рецензии, до результата R1k): прирост на LB берётся для той операции, которая реально стоит между
сохранёнными файлами, а не для пары публичных ноутбуков с теми же названиями.
  вставка  `e006_control` → `baseline0465`      лидер Engine 2 на 2-е место; LB +0.002 (два замера, §25)
  слияние  `control_V2` → `before_mass_lead`    слияние + «Documentation Prior»; LB 0.468 → 0.477, +0.009
  сеть     `pre_n035net` → `pre_apex_extlib`    сеть соседей n035net отдельно; LB +0.004…+0.005 (ступени авторов базы, §160)
Шаг «штраф массы + rr8» (`before_mass_lead` → `pre_n035net`) печатается без сравнения: чистого замера на LB для него нет.
Последняя стадия (ExtLib) не считается: её библиотека — источник наборов.
Для каждого шага: ΔRR, Δ MRR, 95%-й интервал парного бутстрепа (10 000 выборок молекул), согласие с LB — пересекается ли интервал
с приростом на LB ± 0.003 (разброс перезапуска). Рядом — профиль мест ответа на `pre_apex_extlib` против публичной части LB.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pseudo2_profile import ROOT, SETS, answers, keys_for, ranks  # noqa: E402

STEPS = [("вставка", "submission_e006_control", "submission_baseline0465", 0.002),
         ("слияние", "submission_control_V2", "submission_before_mass_lead", 0.009),
         ("масса+rr8", "submission_before_mass_lead", "submission_pre_n035net", None),
         ("сеть", "submission_pre_n035net", "submission_pre_apex_extlib", 0.0045)]
LB_NOISE = 0.003
LB_N = 127


def rr(r, ids):
    return np.array([1 / r[m] if r[m] else 0.0 for m in ids])


def report(title, ids, rk, rng):
    n = len(ids)
    if n < 20:
        return
    v = [rk["submission_pre_apex_extlib"][m] for m in ids]
    prof = [sum(x == 1 for x in v), sum(x == 2 for x in v), sum(x > 2 for x in v), sum(x == 0 for x in v)]
    print(f"\n== {title}: {n} молекул; на стадии pre_apex_extlib MRR {rr(rk['submission_pre_apex_extlib'], ids).mean():.4f}, "
          f"места 1 / 2 / 3–25 / нет: {' / '.join(f'{100 * x / n:.0f}%' for x in prof)} (LB: 46 / 7 / 2 / 46%)")
    boot = rng.integers(0, n, size=(10000, n))
    ok = pos = 0
    for name, a, b, lb in STEPS:
        d = rr(rk[b], ids) - rr(rk[a], ids)
        bs = d[boot].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        line = (f"  {name:10s} ΔRR {d.sum():+6.2f}, ΔMRR {d.mean():+.4f} [{lo:+.4f}; {hi:+.4f}], P(Δ>0) {100 * (bs > 0).mean():3.0f}%, "
                f"вверх / вниз {int((d > 0).sum())} / {int((d < 0).sum())}")
        if lb is not None:
            agree = lo <= lb + LB_NOISE and hi >= lb - LB_NOISE
            ok += agree
            pos += d.sum() > 0
            line += f" | LB {lb:+.4f} ± {LB_NOISE}: {'согласуется' if agree else 'НЕ согласуется'}"
        print(line)
    print(f"  критерий §158 (поправленный): согласуются с LB {ok} из 3 шагов, в плюс {pos} из 3")


def main(which):
    run, af = SETS[which]
    run = ROOT / run
    ans = answers(af)
    names = sorted({s for st in STEPS for s in st[1:3]})
    subs = {s: pd.read_csv(run / f"{s}.csv", dtype=str, keep_default_na=False) for s in names}
    kc = keys_for([x for t in subs.values() for v in t.smiles for x in v.split(";") if x])
    rk = {s: ranks(t, ans, kc) for s, t in subs.items()}
    rng = np.random.default_rng(0)
    for pre in af:
        ids = sorted(m for m in rk[names[0]] if m.startswith(pre) and all(m in rk[s] for s in names))
        report(f"набор {which}{' ' + pre if pre else ''}", ids, rk, rng)
        gf = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        if gf.exists():
            g = pd.read_csv(gf, index_col=0)
            for col in g.columns:
                for val in sorted(g[col].dropna().astype(str).unique()):
                    keep = set(g.index[g[col].astype(str) == val])
                    report(f"набор {which}, {col} = {val}", [m for m in ids if m in keep], rk, rng)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["k"]:
        main(w)
