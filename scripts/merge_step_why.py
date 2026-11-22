"""Почему шаг слияния (`control_V2` → `before_mass_lead`, LB +0.009) в плюсе на наборе kozykappa и в минусе на R1h / R1t (EXPERIMENTS §163).

  .venv/bin/python scripts/merge_step_why.py

Шаг меняет порядок мест 2–25 (согласие скореров + «Documentation Prior»). Гипотеза: знак шага задаёт «известность» ответа — число
ссылок и записей у структуры (таблица NP dmitriigluzdov: pubmed_articles, patents, pubchem_substances, n_references). Для каждой
молекулы с ответом в списке — изменение обратного ранга на шаге и известность ответа; сводка по наборам и по корзинам известности.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402

NP = "/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet"
A, B = "submission_control_V2", "submission_before_mass_lead"


def main():
    n = pd.read_parquet(NP, columns=["scorer_key", "pubmed_articles", "patents", "pubchem_substances", "n_references", "n_organisms"])
    n = n.sort_values("pubmed_articles", ascending=False).drop_duplicates("scorer_key").set_index("scorer_key")
    rows = []
    for which in ("k", "h", "t"):
        run, af = P.SETS[which]
        run = P.ROOT / run
        ans = P.answers(af)
        subs = {s: pd.read_csv(run / f"{s}.csv", dtype=str, keep_default_na=False) for s in (A, B)}
        kc = P.keys_for([x for t in subs.values() for v in t.smiles for x in v.split(";") if x])
        ra, rb = P.ranks(subs[A], ans, kc), P.ranks(subs[B], ans, kc)
        grp = {}
        g = P.ROOT / f"artifacts/pseudo_{which}/groups.csv"
        if g.exists():
            grp = pd.read_csv(g, index_col=0).iloc[:, 0].to_dict()
        # известность соседей по списку: медиана по кандидатам списка до шага
        la = dict(zip(subs[A].molecule_id.astype(str), subs[A].smiles))
        for m in ra:
            if m not in rb or not ra[m]:
                continue
            name = {"k": "R1k " + str(grp.get(m, "")), "h": "R1h", "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]
            k = ans[m]
            pm = float(n.pubmed_articles.get(k, np.nan))
            lst = [kc.get(x) for x in la[m].split(";") if x]
            nb = [float(n.pubmed_articles.get(x, 0) or 0) for x in lst if x and x != k]
            rows.append(dict(set=name, m=m, ra=ra[m], rb=rb[m], d=(1 / rb[m] if rb[m] else 0) - 1 / ra[m], in_np=k in n.index,
                             pubmed=0.0 if np.isnan(pm) else pm, patents=float(n.patents.get(k, 0) or 0), subst=float(n.pubchem_substances.get(k, 0) or 0),
                             nb_pubmed=float(np.median(nb)) if nb else 0.0, nb_in_np=float(np.mean([x in n.index for x in lst if x and x != k])) if len(lst) > 1 else 0.0))
    d = pd.DataFrame(rows)
    d.to_csv("/mnt/raid/ashot/gen/merge_step_why.csv", index=False)
    mv = d[d.ra >= 2]                    # шаг первое место почти не трогает
    print("ответ на местах 2–25 до шага: изменение обратного ранга на шаге слияния и известность ответа")
    print(f"{'набор':22s} {'n':>4s} {'ΔRR':>7s} {'вверх':>6s} {'вниз':>5s} | {'в таблице NP':>12s} {'PubMed>0':>9s} {'медиана PubMed':>15s} {'патенты>0':>10s} | {'соседи в NP':>11s}")
    for s, x in mv.groupby("set"):
        print(f"{s:22s} {len(x):4d} {x.d.sum():+7.2f} {int((x.d > 0).sum()):6d} {int((x.d < 0).sum()):5d} | {100 * x.in_np.mean():11.0f}% {100 * (x.pubmed > 0).mean():8.0f}% "
              f"{x.pubmed.median():15.0f} {100 * (x.patents > 0).mean():9.0f}% | {100 * x.nb_in_np.mean():10.0f}%")
    print("\nвсе наборы вместе, по известности ответа (PubMed-статей у структуры):")
    mv = mv.assign(bin=pd.cut(mv.pubmed, [-1, 0, 3, 30, 1e9], labels=["0 / нет в таблице", "1–3", "4–30", "> 30"]))
    for b, x in mv.groupby("bin", observed=True):
        print(f"  {str(b):18s} n {len(x):4d} ΔRR {x.d.sum():+7.2f} средн. {x.d.mean():+.4f} вверх / вниз {int((x.d > 0).sum())} / {int((x.d < 0).sum())}")
    print("\nто же по наборам:")
    print(mv.pivot_table(index="set", columns="bin", values="d", aggfunc=["sum", "size"], observed=True).round(2).fillna("").to_string())
    rel = mv.assign(more=np.where(mv.pubmed > mv.nb_pubmed, "ответ известнее соседей", np.where(mv.pubmed < mv.nb_pubmed, "ответ менее известен", "равно")))
    print("\nответ против медианы соседей по списку (PubMed):")
    for b, x in rel.groupby("more"):
        print(f"  {b:26s} n {len(x):4d} ΔRR {x.d.sum():+7.2f} средн. {x.d.mean():+.4f} вверх / вниз {int((x.d > 0).sum())} / {int((x.d < 0).sum())}")
    print(rel.pivot_table(index="set", columns="more", values="d", aggfunc=["sum", "size"]).round(2).fillna("").to_string())
    print("\nранговая корреляция Δ с log(1 + PubMed) по молекулам:", round(mv.d.corr(np.log1p(mv.pubmed), method="spearman"), 3),
          "| с (известность ответа − соседей):", round(mv.d.corr(np.log1p(mv.pubmed) - np.log1p(mv.nb_pubmed), method="spearman"), 3))


if __name__ == "__main__":
    main()
