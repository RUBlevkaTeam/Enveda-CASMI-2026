"""Ярус VT вне своей страты: что он посчитал и не показал (docs/teammates/research_result_2026-12-12_fable52.md, идея 1).

  .venv/bin/python scripts/vt_weak_stratum_check.py                       # прогоны pseudo3 на сервере (как vt_kmax_eval.py)
  .venv/bin/python scripts/vt_weak_stratum_check.py --dir <папка прогона> [--answers answers.csv[:префикс] ...]

В публичной базе VT_RULE['strat'] = 'notrestpos': в «слабой» страте (только положительные спектры, нет библиотеки >= 0.825,
ExtLib не менял лидера) ярус считает кандидатов, но в список их не ставит. Скрипт делит молекулы по факту: «показан» — в
итоговом списке есть новый кандидат яруса, «не показан» — новые кандидаты были, в списке их нет. С ответами считает, где
стоит ответ среди новых кандидатов яруса, и что дала бы вставка первых N новых кандидатов с места START при нетронутом
лидере. На псевдотестах места 2-25 не пусты (на ЛБ в слабой страте они стоят ~0.001), поэтому смотреть на «возвраты», а
ΔRR читать как нижнюю границу.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(sys.maxsize)


def lists(path):
    out = {}
    with open(path, newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            out[row[0]] = [s for s in row[1].split(";") if s]
    return out


def answers(specs):
    ans = {}
    for spec in specs:
        path, _, pre = spec.partition(":")
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                k = row.get("metric_key") or ""
                if len(k) == 14:
                    ans[f"{pre}{row['molecule_id']}"] = k
    return ans


def rank(keys, k):
    seen = []
    for x in keys:
        if x and x not in seen:
            seen.append(x)
    seen = seen[:25]
    return seen.index(k) + 1 if k in seen else 0


def check(run, ans, start, n_ins):
    run = Path(run)
    R = json.loads((run / "vt_lists.json").read_text())
    fin = lists(run / "submission.csv")
    groups = {"показан": [], "не показан": []}
    no_rec = 0
    for m, L in fin.items():
        d = R.get(m)
        if not d or not d.get("smiles"):
            no_rec += 1
            continue
        tower = [k for k in (d.get("tower_keys") or [])]
        have = {k for k in tower if k}
        new = [(s, k, sc) for s, k, sc in zip(d["smiles"], d["keys"], d["s"]) if k not in have]
        if not new:
            continue
        shown = bool({s for s, _, _ in new} & set(L))
        groups["показан" if shown else "не показан"].append((m, d, tower, new))
    print(f"\n== {run}: молекул {len(fin)}, без записи яруса {no_rec}")
    for name, G in groups.items():
        print(f"-- ярус {name}: {len(G)} молекул")
        if not G:
            continue
        marg = []
        for _, d, _, new in G:
            sd = d.get("fz_sd") or 1.0
            tz = [(f - d["fz_mean"]) / sd for f in d.get("tower_fz") or [] if f is not None]
            if tz:
                marg.append(max(sc for _, _, sc in new) - max(tz))
        if marg:
            marg.sort()
            print(f"   лучший новый кандидат яруса минус лучший f.z списка: медиана {marg[len(marg) // 2]:+.2f}, выше нуля {sum(x > 0 for x in marg)} из {len(marg)}")
        if not ans:
            continue
        base = {"1": 0, "2": 0, "3-25": 0, "нет": 0}
        dep = {1: 0, 3: 0, 8: 0, 50: 0}
        d_rr, back, down, lead_ok = 0.0, 0, 0, 0
        n_ans = 0
        for m, d, tower, new in G:
            k = ans.get(m)
            if not k:
                continue
            n_ans += 1
            r0 = rank(tower, k)
            base["1" if r0 == 1 else "2" if r0 == 2 else "3-25" if r0 else "нет"] += 1
            nk = [x for _, x, _ in new]
            rn = nk.index(k) + 1 if k in nk else 0
            if not r0 and rn:
                for c in dep:
                    dep[c] += rn <= c
            ins = tower[:start - 1] + nk[:n_ins] + tower[start - 1:]
            r1 = rank(ins, k)
            a, b = (1 / r0 if r0 else 0.0), (1 / r1 if r1 else 0.0)
            d_rr += b - a
            back += (not r0) and bool(r1)
            down += bool(r0) and b < a
            lead_ok += r0 == 1
        print(f"   с ответом {n_ans}: до яруса 1-е {base['1']}, 2-е {base['2']}, 3-25 {base['3-25']}, нет {base['нет']}")
        print(f"   у списков без ответа он среди новых кандидатов яруса: первый {dep[1]}, первые 3 {dep[3]}, первые 8 {dep[8]}, первые 50 {dep[50]}")
        print(f"   вставка первых {n_ins} новых с места {start} (лидер на месте): возвратов {back}, сдвинуто вниз {down}, ΔRR {d_rr:+.2f}; верных лидеров в группе {lead_ok}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", help="папка прогона: vt_lists.json, submission.csv")
    ap.add_argument("--answers", action="append", default=[], help="answers.csv[:префикс id] (колонки molecule_id, metric_key)")
    ap.add_argument("--start", type=int, default=2, help="первое место вставки (лидер не трогается)")
    ap.add_argument("--n", type=int, default=8, help="сколько новых кандидатов яруса вставлять")
    a = ap.parse_args()
    assert a.start >= 2, "лидер не трогаем"
    if a.dir:
        ans = answers(a.answers)
        for run in a.dir:
            check(run, ans, a.start, a.n)
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from pseudo3_eval import ANS, G  # noqa: E402
    for which, base in (("h", "vt509b"), ("h", "p509b"), ("tln", "p509b")):
        ans = answers([f"{ROOT / f}:{pre}" for pre, f in ANS[which].items()])
        check(G / f"{base}_{which}" / "x", ans, a.start, a.n)


if __name__ == "__main__":
    main()
