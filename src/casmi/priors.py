"""NP-приоры кандидатов из COCONUT (признаки группы P): насколько соединение «известное» как натуральный продукт.

Гипотеза: среди изомеров одной формулы (там A3 теряет почти всё — формула верна в ≥95% случаев) правильный
ответ чаще названное, хорошо аннотированное соединение, а не предсказанная структура без имени. Популярность по
PubMed (pmid_log) смещена к лекарствам; эти приоры — NP-специфичные.

Таблица (build_external.py --priors → artifacts/external/coconut_priors.parquet), по ключу метрики:
  co_annot — максимальный annotation_level COCONUT (0–5), co_named — есть название, co_trivial — есть короткое
  тривиальное название (без цифр/скобок: «quercetin», не IUPAC и не каталожный код), co_n_entries — записей
  COCONUT (стереоизомеров и дублей) на структуру, co_glyco — гликозид по NP-classifier, co_pathway — путь
  биосинтеза NP-classifier (код, −1 — нет).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

PRIOR_VERSION = "p1"
PATHWAYS = ["Terpenoids", "Alkaloids", "Shikimates and Phenylpropanoids", "Fatty acids", "Polyketides",
            "Amino acids and Peptides", "Carbohydrates"]
PRIOR_COLUMNS = ["co_annot", "co_named", "co_trivial", "co_n_entries", "co_glyco", "co_pathway"]
_TRIVIAL = re.compile(r"^[A-Za-z][A-Za-z' \-]{2,39}$")
_CATALOG = re.compile(r"^[A-Z]{2,}[\-_ ]?\d")


def is_trivial_name(name) -> bool:
    if not isinstance(name, str):
        return False
    s = name.strip()
    return bool(_TRIVIAL.match(s)) and not _CATALOG.match(s) and not s.isupper()


def coconut_prior_table(raw: pd.DataFrame, ik14_to_key: pd.Series) -> pd.DataFrame:
    """raw: выгрузка COCONUT (standard_inchi_key, name, annotation_level, np_classifier_pathway,
    np_classifier_is_glycoside); ik14_to_key: стандартный InChIKey14 → ключ метрики (из coconut.parquet)."""
    d = pd.DataFrame({
        "ik14": raw["standard_inchi_key"].astype(str).str[:14],
        "annot": pd.to_numeric(raw["annotation_level"], errors="coerce"),
        "named": raw["name"].notna() & (raw["name"].astype(str).str.strip() != ""),
        "trivial": raw["name"].map(is_trivial_name),
        "glyco": raw["np_classifier_is_glycoside"].astype(str).str.lower().isin(["true", "1"]),
        "pathway": raw["np_classifier_pathway"].map({p: i for i, p in enumerate(PATHWAYS)}).fillna(-1),
    })
    d["metric_key"] = d["ik14"].map(ik14_to_key)
    d = d.dropna(subset=["metric_key"])
    g = d.groupby("metric_key")
    out = pd.DataFrame({"co_annot": g["annot"].max(), "co_named": g["named"].max().astype(np.int8),
                        "co_trivial": g["trivial"].max().astype(np.int8), "co_n_entries": g.size(),
                        "co_glyco": g["glyco"].max().astype(np.int8),
                        "co_pathway": g["pathway"].agg(lambda x: x.mode().iloc[0]).astype(np.int8)})
    out.index.name = "metric_key"
    return out


def prior_features(df: pd.DataFrame, table: pd.DataFrame, qcol: str = "molecule_id") -> pd.DataFrame:
    """Признаки P для кадра признаков LTR (кандидаты вне COCONUT — NaN) + относительные внутри формулы."""
    f = table.reindex(df["cand_key"].to_numpy())[PRIOR_COLUMNS].set_axis(df.index)
    f = f.astype(float)
    q = df[qcol].to_numpy()
    form = df["_form"].to_numpy() if "_form" in df.columns else np.zeros(len(df), int)
    for col in ("co_annot", "co_n_entries"):
        gf = f[col].groupby([q, form])
        f[f"{col}_frank"] = gf.rank(ascending=False, method="min")
        f[f"{col}_fgap"] = f[col] - gf.transform("max")
    gf = f["co_trivial"].groupby([q, form])
    f["co_trivial_fshare"] = gf.transform("mean")   # доля изомеров формулы с тривиальным названием
    return f
