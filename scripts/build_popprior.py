"""Признаки PubChem-популярности кандидатов из публичного датасета dmitriigluzdov/casmi26-pubchem-popularity-prior
→ artifacts/external/popprior.parquet (по ключу метрики; casmi.popprior).

Источник (data/external/popprior/, ~2.4 ГБ): массивы в порядке хранилища PubChem v4n (105.9M строк) —
pc_ik14 (S14, InChIKey14 представителя), pc_lsid / pc_lpmid / pc_lpatent (float16, log1p сумм по всем CID скелета),
pc_np (биты: 1 COCONUT, 2 LOTUS, 4 NPAtlas). Скачать:
  kaggle datasets download dmitriigluzdov/casmi26-pubchem-popularity-prior -p data/external/popprior --unzip
Лицензия датасета — см. его README (данные PubChem — public domain; LOTUS — CC0; NPAtlas — CC BY 4.0).

Агрегация по InChIKey14 (несколько строк хранилища на скелет: стереоизомеры, изотопы, таутомеры) — максимум,
биты NP — ИЛИ. Ключ метрики → стандартный InChIKey14 берётся из structures.parquet, coconut.parquet и lit.parquet,
как в ltr.py add-fp. Память ~6 ГБ, время ~1–2 мин.
Запуск: python scripts/build_popprior.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from casmi import config
from casmi.popprior import h64

SRC = config.PROJECT_ROOT / "data" / "external" / "popprior"


def main() -> None:
    t0 = time.time()
    art = config.artifacts_dir()
    ik = np.load(SRC / "pc_ik14.npy", mmap_mode="r")
    h = np.empty(len(ik), np.uint64)
    for a in range(0, len(ik), 10_000_000):   # кусками: S14 → хеш без копии всего массива байт
        h[a:a + 10_000_000] = h64(np.asarray(ik[a:a + 10_000_000]))
    order = np.argsort(h, kind="stable")
    hs = h[order]
    del h
    st = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    out = {"h": hs[st]}
    for name in ("lsid", "lpmid", "lpatent"):
        v = np.load(SRC / f"pc_{name}.npy", mmap_mode="r")
        out[name] = np.maximum.reduceat(np.asarray(v)[order].astype(np.float32), st)
    npb = np.asarray(np.load(SRC / "pc_np.npy", mmap_mode="r"))[order]
    out["np"] = np.bitwise_or.reduceat(npb, st)
    del order, npb, hs
    print(f"скелетов PubChem: {len(st)} ({time.time() - t0:.0f}s)", flush=True)

    keys = pd.concat([pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"]),
                      pd.read_parquet(art / "external" / "coconut.parquet", columns=["metric_key", "inchikey14"]),
                      pd.read_parquet(art / "pubchem" / "lit.parquet", columns=["metric_key", "inchikey14"])])
    keys = keys.dropna().drop_duplicates()
    keys = keys[keys["inchikey14"].str.len() == 14]
    q = h64(keys["inchikey14"].to_numpy())
    pos = np.minimum(np.searchsorted(out["h"], q), len(out["h"]) - 1)
    hit = out["h"][pos] == q
    t = pd.DataFrame({"metric_key": keys["metric_key"].to_numpy(), "pp_found": hit.astype(np.int8)})
    for name in ("lsid", "lpmid", "lpatent"):
        t[f"pp_{name}"] = np.where(hit, out[name][pos], 0.0).astype(np.float32)
    npv = np.where(hit, out["np"][pos], 0).astype(np.uint8)
    t["pp_coconut"], t["pp_lotus"], t["pp_npatlas"] = [((npv >> b) & 1).astype(np.int8) for b in range(3)]
    # ключ метрики ↔ несколько стандартных ключей (таутомеры): максимум по ним
    t = t.groupby("metric_key").max()
    (art / "external").mkdir(exist_ok=True)
    t.to_parquet(art / "external" / "popprior.parquet")
    print(f"ключей метрики: {len(t)}, найдено в PubChem {t['pp_found'].mean():.3f}, LOTUS {t['pp_lotus'].mean():.3f}, "
          f"NPAtlas {t['pp_npatlas'].mean():.3f}, патенты > 0: {(t['pp_lpatent'] > 0).mean():.3f} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
