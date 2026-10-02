"""PubChem-популярность кандидатов (признаки pp_*) из публичного датасета dmitriigluzdov/casmi26-pubchem-popularity-prior.

Таблица (scripts/build_popprior.py → artifacts/external/popprior.parquet), по ключу метрики:
  pp_lsid / pp_lpmid / pp_lpatent — log1p числа записей SID / статей PubMed / патентов, суммы по всем CID скелета
  (наш pmid_log считан по одному CID); pp_found — скелет есть в PubChem; pp_coconut / pp_lotus / pp_npatlas —
  скелет есть в коллекции натуральных продуктов (LOTUS и NPAtlas — новые для нас источники).
Гипотеза: скрытый тест — экстракты, ответ чаще задокументированное соединение, а среди изомеров формулы — то, что
есть в NP-коллекциях. Популярность в PubChem-канале публичного форка вредила (LB 0.392), в пуле помогала —
как признак ранкера её вес выучивается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POPPRIOR_VERSION = "q1"
POP_COLUMNS = ["pp_found", "pp_lsid", "pp_lpmid", "pp_lpatent", "pp_coconut", "pp_lotus", "pp_npatlas"]


def h64(keys14) -> np.ndarray:
    """64-битный хеш InChIKey14 (как в таблицах популярности форка): первые 8 байт XOR последние 6 × константа."""
    b = np.asarray(keys14, dtype="S14").view(np.uint8).reshape(-1, 14)
    lo = b[:, :8].copy().view(np.uint64).ravel()
    hi = np.zeros((len(b), 8), np.uint8)
    hi[:, :6] = b[:, 8:]
    return lo ^ (hi.view(np.uint64).ravel() * np.uint64(0x9E3779B97F4A7C15))


def pop_features(df: pd.DataFrame, table: pd.DataFrame, qcol: str = "molecule_id") -> pd.DataFrame:
    """Признаки pp_* по cand_key (нет в таблице — NaN) + относительные: внутри запроса (ранг, отставание от лучшего)
    и внутри формулы (ранг, отставание; доля изомеров формулы в LOTUS / NPAtlas)."""
    f = table.reindex(df["cand_key"].to_numpy())[POP_COLUMNS].set_axis(df.index).astype(float)
    q = df[qcol].to_numpy()
    form = df["_form"].to_numpy() if "_form" in df.columns else np.zeros(len(df), int)
    f["pp_pop"] = f["pp_lsid"] + f["pp_lpmid"]           # как популярность пула у v29 (log1p SID + log1p PMID)
    for col in ("pp_pop", "pp_lpatent"):
        g = f[col].groupby(q)
        f[f"{col}_rank"] = g.rank(ascending=False, method="min")
        f[f"{col}_gap"] = f[col] - g.transform("max")
        gf = f[col].groupby([q, form])
        f[f"{col}_frank"] = gf.rank(ascending=False, method="min")
        f[f"{col}_fgap"] = f[col] - gf.transform("max")
    for col in ("pp_lotus", "pp_npatlas"):
        f[f"{col}_fshare"] = f[col].groupby([q, form]).transform("mean")
    return f
