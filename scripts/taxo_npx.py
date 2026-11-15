"""Таксономический приор по тесту (EXPERIMENTS §109): офлайн-проверка механизма на enveda-np-examples.

  .venv/bin/python scripts/taxo_npx.py [--level genus|family]

Идея: молекулы теста взяты из экстрактов; по уверенно опознанным молекулам (якорям) оцениваем, какие роды растений в тесте
представлены сильнее фона, и поднимаем кандидатов, описанных в тех же родах (LOTUS: структура ↔ род, датасет
dmitriigluzdov/casmi26-natural-product-knowledge-table, уже подключён к форку). Здесь: для каждой структуры np-examples
профиль строится по остальным 249 (leave-one-out), кандидаты — изомеры той же формулы из таблицы; сравнение с порядком по
числу ссылок (популярность). np-examples — покупные стандарты, а не экстракты: это нижняя оценка силы сигнала.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.e1 import chem  # noqa: E402

KT = Path("/mnt/raid/ashot/gen/ext/npkt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="genus")
    ap.add_argument("--anchor-frac", type=float, default=1.0)
    a = ap.parse_args()
    n = pd.read_parquet(KT / "natural_products.parquet", columns=["ik14", "scorer_key", "formula", "n_references", "in_casmi_train", "in_lotus"])
    g = pd.read_parquet(KT / "lotus_structure_genus.parquet", columns=["ik14", a.level]).dropna().drop_duplicates()
    sk = dict(zip(n.ik14, n.scorer_key))
    g["key"] = g.ik14.map(sk)
    taxa = g.groupby("key")[a.level].agg(frozenset).to_dict()
    n = n.drop_duplicates("scorer_key")
    refs = dict(zip(n.scorer_key, n.n_references.fillna(0)))
    by_formula = n.groupby("formula").scorer_key.agg(list).to_dict()
    formula = dict(zip(n.scorer_key, n.formula))
    # фон: частота рода среди структур LOTUS, у которых есть спектры в train (такие же «известные» молекулы, как якоря)
    bg_keys = [k for k in n.scorer_key[n.in_casmi_train.astype(bool)] if k in taxa]
    cnt = {}
    for k in bg_keys:
        for t in taxa[k]:
            cnt[t] = cnt.get(t, 0) + 1
    p_bg = {t: c / len(bg_keys) for t, c in cnt.items()}
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=["inchikey14", "normalized_smiles"], filter=pc.field("ingest_lib") == "enveda-np-examples").to_pandas().drop_duplicates("inchikey14")
    keys = [chem.score_key(s) for s in t.normalized_smiles]
    in_tab = [k for k in keys if k in taxa]
    print(f"np-examples: {len(keys)} структур, в таблице NP {sum(k in formula for k in keys)}, с родами LOTUS {len(in_tab)}; фон {len(bg_keys)} структур, таксонов {len(p_bg)}")

    def profile(anchors):
        k = {}
        for x in anchors:
            for tx in taxa.get(x, ()):
                k[tx] = k.get(tx, 0) + 1
        m = len(anchors)
        return {tx: (c - m * p_bg.get(tx, 1e-5)) / np.sqrt(m * p_bg.get(tx, 1e-5) + 1.0) for tx, c in k.items() if c >= 2}

    full = profile(in_tab)
    top = sorted(full.items(), key=lambda x: -x[1])[:15]
    print("самые обогащённые таксоны по всем якорям (z):", [(tx, round(z, 1)) for tx, z in top])
    rng = np.random.default_rng(0)
    res = []
    for x in keys:
        if x not in formula:
            continue
        cands = by_formula.get(formula[x], [])
        if len(cands) < 2:
            continue
        others = [k for k in in_tab if k != x]
        if a.anchor_frac < 1:
            others = [k for k in others if rng.random() < a.anchor_frac]
        z = profile(others)
        def tscore(c):
            return max([z.get(tx, 0.0) for tx in taxa.get(c, ())] + [0.0])
        ts = {c: tscore(c) for c in cands}
        by_pop = sorted(cands, key=lambda c: -refs.get(c, 0))
        by_tax = sorted(cands, key=lambda c: (-ts[c], -refs.get(c, 0)))
        by_mix = sorted(cands, key=lambda c: -(np.log1p(refs.get(c, 0)) + 0.5 * ts[c]))
        res.append(dict(n=len(cands), pop=by_pop.index(x) + 1, tax=by_tax.index(x) + 1, mix=by_mix.index(x) + 1, t=ts[x], has=x in taxa))
    r = pd.DataFrame(res)
    print(f"целей (ответ в таблице, ≥ 2 изомеров): {len(r)}, изомеров медиана {r.n.median():.0f}")
    for c in ("pop", "tax", "mix"):
        print(f"  {c}: MRR {(1 / r[c]).mean():.3f}, 1-е место {(r[c] == 1).mean():.3f}, в первых 3 {(r[c] <= 3).mean():.3f}")
    print(f"  доля целей с ненулевым таксономическим скором: {(r.t > 0).mean():.2f}; среди них tax 1-е место {(r[r.t > 0].tax == 1).mean():.3f} против pop {(r[r.t > 0]['pop'] == 1).mean():.3f}")


if __name__ == "__main__":
    main()
