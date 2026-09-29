"""Валидационные сплиты → artifacts/splits/{enveda,npx}.parquet (+ .answers.json).

Нужны artifacts/baseline_cache и artifacts/structures.parquet.
Запуск: python scripts/make_splits.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from casmi import config, io, library, validation


def describe(split: validation.Split, rows: pd.DataFrame, keys: np.ndarray) -> None:
    q = split.queries
    per_mol = q.groupby(io.C_MOL).size()
    npk = q[io.C_MZ].map(len)
    left = pd.Series(keys).value_counts().reindex(list(split.holdout_keys)) - q.groupby("metric_key").size()
    print(f"[{split.name}] молекул {len(split.answers)}, спектров {len(q)}, спектров/молекулу "
          f"{per_mol.mean():.2f} (медиана {per_mol.median():.0f}, макс {per_mol.max()})")
    print(f"  пиков: медиана {npk.median():.0f}, p90 {npk.quantile(.9):.0f}; "
          f"строк структуры осталось в train: медиана {left.median():.0f}, мин {left.min():.0f}")
    print("  аддукты:", q[io.C_ADDUCT].value_counts().to_dict())
    print("  энергии:", q[io.C_CE].value_counts().head(8).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=["enveda", "npx"], choices=["enveda", "npx", "nph", "pcl", "npo"])
    ap.add_argument("--refilter", nargs="*", default=[], help="дочистить готовые сплиты от несогласованных прекурсоров")
    args = ap.parse_args()
    art = config.artifacts_dir()
    train = config.find_data_dir() / "train.parquet"
    cache = library.RowCache.load(art / "baseline_cache")
    keys = validation.row_metric_keys(cache.rows, pd.read_parquet(art / "structures.parquet"))
    for name in args.refilter:
        sp, n_spec, n_mol = validation.Split.load(art / "splits", name).drop_inconsistent_precursors(cache.rows)
        sp.save(art / "splits")
        print(f"[{name}] дочищен: убрано спектров {n_spec}, молекул {n_mol}; осталось {len(sp.answers)}")
    if args.refilter:
        return
    for name in args.only:
        if name == "enveda":
            split = validation.make_enveda_split(cache.rows, keys, train, args.n, seed=args.seed)
        elif name == "npx":
            split = validation.make_npx_split(cache.rows, keys, train)
        else:  # nph / pcl: мало спектров, без структур других сплитов и обучающих популяций
            exclude = set()
            for f in (art / "splits").glob("*.answers.json"):  # все остальные сплиты, какие есть
                s = f.name.removesuffix(".answers.json")
                if s != name:
                    exclude |= validation.Split.load(art / "splits", s).holdout_keys
            for f in (art / "ltr").glob("*/train.parquet"):
                t = pd.read_parquet(f, columns=["cand_key", "label"])
                exclude |= set(t.loc[t["label"] == 1, "cand_key"])
            coco = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key"])["metric_key"])
            if name == "nph":  # NP из COCONUT
                split = validation.make_np_hard_split(cache.rows, keys, train, coco - exclude, n=1000)
            elif name == "npo":  # «незнаменитые» NP: в COCONUT, но без публикаций (PMID = 0 или нет в PubChem)
                st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"])
                pm = pd.read_parquet(art / "pubchem" / "pmid_by_ik14.parquet")["pubchem_pmid"]
                pmid = st.assign(p=st["inchikey14"].map(pm).fillna(0)).groupby("metric_key")["p"].max()
                npo_keys = set(pmid.index[pmid.to_numpy() == 0]) & coco
                split = validation.make_np_hard_split(cache.rows, keys, train, npo_keys - exclude, n=1000)
                split.name = "npo"
                split.queries = split.queries.assign(**{io.C_MOL: split.queries[io.C_MOL].str.replace("nph_", "npo_")})
                split.answers = {m.replace("nph_", "npo_"): a for m, a in split.answers.items()}
            else:  # pcl: вне COCONUT, но в литературном слое PubChem (PMID ≥ 1)
                st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"])
                lit_ik = set(pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["inchikey14"])["inchikey14"])
                pcl_keys = set(st.loc[st["inchikey14"].isin(lit_ik), "metric_key"]) - coco - exclude
                split = validation.make_np_hard_split(cache.rows, keys, train, pcl_keys, n=1000)
                split.name = "pcl"
                split.queries = split.queries.assign(**{io.C_MOL: split.queries[io.C_MOL].str.replace("nph_", "pcl_")})
                split.answers = {m.replace("nph_", "pcl_"): a for m, a in split.answers.items()}
            print(f"  исключено структур (сплиты + обучение): {len(exclude)}")
        split.save(art / "splits")
        describe(split, cache.rows, keys)

    test = io.read_test(config.find_data_dir() / "test.parquet")
    per_mol = test.groupby(io.C_MOL).size()
    print(f"[видимый тест для сравнения] спектров/молекулу {per_mol.mean():.2f}, "
          f"пиков: медиана {test[io.C_MZ].map(len).median():.0f}")


if __name__ == "__main__":
    main()
