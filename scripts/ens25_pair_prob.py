"""Пара ens25 = 0.014 / ens25r = 0.000: насколько правдоподобна без сбоя второй пробы (поправка к EXPERIMENTS §185).

  .venv/bin/python scripts/ens25_pair_prob.py

Счёт усечён до тысячных, N = 127. Места ответов вне списка базы берутся из офлайн-ранжирования §131 (ансамбль dr+pc+fp, R1h: 48 молекул
без ответа в списке); число молекул без ответа на публичной части 55; доля попаданий в 25 варьируется. Условная вероятность: обратный
счёт < 0.001 при прямом в [0.014; 0.015).
"""
import itertools

import numpy as np
import pandas as pd

N = 127


def main():
    d = pd.read_csv("/mnt/raid/ashot/gen/pcrank_check/isomer_deep_fwd.csv")
    r = d[d["sub"] == "r1h"]["dr+pc+fp"].dropna().to_numpy()
    top = r[r <= 25]
    print("R1h: мест", len(r), "в первых 25:", len(top), sorted(top.astype(int).tolist()))
    lo, hi, rev = 0.014 * N, 0.015 * N, 0.001 * N
    sol = [c for k in range(1, 6) for c in itertools.combinations_with_replacement(range(1, 26), k)
           if lo <= sum(1 / x for x in c) < hi and sum(1 / (26 - x) for x in c) < rev]
    print("расклады, удовлетворяющие обоим счётам (до 5 ответов, списки по 25):", sol)
    rng = np.random.default_rng(0)
    # в выборке R1h нет места 2, прямой бутстреп дал бы ложный ноль — места берутся из сглаженного закона p(r) ~ r^-a
    for a in (0.5, 0.75, 1.0):
      w = np.arange(1, 26) ** -a
      w = w / w.sum()
      print(f"закон r^-{a}: доля мест 1–3 среди первых 25 = {w[:3].sum():.2f} (R1h {np.mean(top <= 3):.2f})")
      for p in (0.05, 0.10, 0.20):
        k = rng.binomial(55, p, size=300000)
        okf = okb = 0
        for n in k:
            c = rng.choice(25, n, p=w) + 1
            if lo <= (1 / c).sum() < hi:
                okf += 1
                okb += (1 / (26 - c)).sum() < rev
        print(f"   доля ответов в первых 25 = {p:.2f}: прямой счёт 0.014 в {100 * okf / len(k):.2f}% прогонов; из них обратный 0.000 в {100 * okb / max(okf, 1):.2f}%")


if __name__ == "__main__":
    main()
