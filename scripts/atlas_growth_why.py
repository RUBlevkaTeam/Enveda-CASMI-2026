"""Почему рост хранилища атласа убирает верную замену лидера (EXPERIMENTS §187; вопрос пользователя 23.11).

  CASMI_R1H_RUN=artifacts/pseudo_h/run2 .venv/bin/python scripts/atlas_growth_why.py

Данные: псевдотесты R1h, R1t, R1k — списки `pre_apex_extlib`, у которых спектры атласа скачаны для ВСЕХ кандидатов (полное покрытие;
косинусы как в scripts/atlas_r1h.py swap). Хранилище растёт случайно: каждый кандидат получает спектр с вероятностью p (вложенные
маски: один случайный порядок, покрытие 10% → 100%), лидер и ответ — на общих основаниях. На каждом уровне — боевое правило
(casmi.alead.decide: ≥ 3 оценённых, у лидера есть оценка, z-отрыв первого от второго ≥ 0.75).
Вопросы: (1) сколько верных и неверных замен на каждом покрытии; (2) судьба верной замены, найденной при малом покрытии, когда
покрытие растёт: остаётся / вершина сменилась на нового кандидата / вершина та же, отрыв упал; (3) то же правило, но только по
первым K кандидатам списка базы и только когда все K оценены (решение не зависит от остального хранилища).
"""
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
from casmi import alead  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/atlas_growth")
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)


def load(name):
    f = OUT / f"cos_{name}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    from isdb_npx import match, query_spectrum
    A.SET = name
    js, ans, kc, ev, te = A.jobs()
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    te = te.assign(_m=te.molecule_id.astype(str))
    rows = []
    for m, ads, lst in js:
        if not all(A.path(s, ad).exists() for s in lst for ad in ads):
            continue
        acc = [[] for _ in lst]
        for ad in ads:
            q = query_spectrum(te[(te._m == m) & (te.adduct == ad)].to_dict("records"))
            for i, s in enumerate(lst):
                rec = json.load(gzip.open(A.path(s, ad), "rt"))
                if rec["ok"]:
                    sp = A.spectrum(rec)
                    if sp is not None:
                        acc[i].append(match(q, sp)[0])
        cos = np.array([np.mean(v) if v else np.nan for v in acc])
        ks = [kc.get(s) for s in lst]
        rows.append(dict(m=m, cos=cos, i0=ks.index(ans[m]) if ans[m] in ks else -1, lib=lib.get(m, 0.0)))
    pickle.dump(rows, open(f, "wb"))
    return rows


def rule(cos):
    new, rep = alead.decide(cos, 0.75, 3, True)
    return new, rep


def rule_topk(cos, k=5, margin=0.75):
    """Решение только по первым k кандидатам базы; все k должны быть оценены. Рост хранилища не может изменить принятое решение."""
    c = cos[:k]
    if len(c) < 3 or not np.isfinite(c).all():
        return None
    z = (c - c.mean()) / (c.std() + 1e-9)
    top = int(np.argmax(c))
    return top if (top != 0 and z[top] - np.sort(z)[-2] >= margin) else None


def main():
    rng = np.random.default_rng(0)
    for name in ("r1h", "r1t", "k"):
        rows = [r for r in load(name) if r["lib"] < 0.9 and len(r["cos"]) >= 3]
        n = len(rows)
        full = [np.isfinite(r["cos"]) for r in rows]
        print(f"\n===== {name}: списков с полностью скачанными кандидатами {n}; ответ в списке у {sum(r['i0'] >= 0 for r in rows)}, не первым у {sum(r['i0'] > 0 for r in rows)}; "
              f"кандидатов со спектром атласа {100 * np.mean(np.concatenate(full)):.0f}%")
        # место ответа по косинусу при полном покрытии
        rk = [int(1 + (r["cos"][np.isfinite(r["cos"])] > r["cos"][r["i0"]]).sum()) for r in rows if r["i0"] > 0 and np.isfinite(r["cos"][r["i0"]])]
        print(f"   ответ не первым и со спектром: {len(rk)}; по косинусу атласа он первый у {sum(x == 1 for x in rk)}, 2–3-й у {sum(1 < x <= 3 for x in rk)}, ниже у {sum(x > 3 for x in rk)}")
        T = 300
        stat = {p: np.zeros(4) for p in LEVELS}            # замен, найдено, потеряно, ΔRR
        fate = {"осталась": 0, "вершина сменилась на нового кандидата": 0, "вершина та же, отрыв упал ниже 0.75": 0, "другое": 0}
        born = 0
        lowp, highp = 0.3, 1.0
        topk = {p: np.zeros(3) for p in LEVELS}
        for _ in range(T):
            u = [rng.random(len(r["cos"])) for r in rows]
            dec = {}
            for p in LEVELS:
                for j, r in enumerate(rows):
                    cos = np.where(u[j] <= p, r["cos"], np.nan)
                    new, rep = rule(cos)
                    dec[(p, j)] = (new, rep)
                    if new is not None:
                        i0 = r["i0"]
                        stat[p] += (1, new == i0, i0 == 0, (1 - 1 / (i0 + 1)) if new == i0 else (-0.5 if i0 == 0 else ((1 / (i0 + 2) - 1 / (i0 + 1)) if 0 < i0 < new else 0.0)))
                    nk = rule_topk(cos)
                    if nk is not None:
                        topk[p] += (1, nk == r["i0"], r["i0"] == 0)
            for j, r in enumerate(rows):
                a, ra = dec[(lowp, j)]
                if a is None or a != r["i0"]:
                    continue
                born += 1
                b, rb = dec[(highp, j)]
                if b == a:
                    fate["осталась"] += 1
                elif rb.get("top") is not None and rb["top"] != a:
                    fate["вершина сменилась на нового кандидата"] += 1
                elif rb.get("top") == a:
                    fate["вершина та же, отрыв упал ниже 0.75"] += 1
                else:
                    fate["другое"] += 1
        print("   покрытие | боевое правило: замен / найдено / потеряно / ΔRR (среднее на прогон) | правило «первые 5 базы все оценены»: замен / найдено / потеряно")
        for p in LEVELS:
            s, k = stat[p] / T, topk[p] / T
            print(f"   {int(100 * p):4d}%    | {s[0]:5.2f} / {s[1]:5.2f} / {s[2]:5.2f} / {s[3]:+5.2f}                         | {k[0]:5.2f} / {k[1]:5.2f} / {k[2]:5.2f}")
        if born:
            print(f"   судьба верной замены, найденной при покрытии {int(100 * lowp)}%, после роста до {int(100 * highp)}% ({born} случаев в {T} прогонах): "
                  + "; ".join(f"{k} {100 * v / born:.0f}%" for k, v in fate.items()))


if __name__ == "__main__":
    main()
