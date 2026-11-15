"""Таксономический приор по тесту (EXPERIMENTS §109): кандидаты, описанные в тех же родах, что и лидеры других молекул теста.

Молекулы теста взяты из экстрактов, наборы Enveda таксономически сконцентрированы (np-examples: 78% «специфичных» структур
делят род с другой структурой набора против 39% у случайных библиотечных). Лидеры списков всех молекул теста, описанные в
LOTUS не более чем в GMAX родах («специфичные»), дают счётчик родов теста. Кандидат получает поддержку
k(c) = Σ_{g ∈ роды(c)} n(g) / sqrt(|роды(c)|), где n(g) — число специфичных лидеров ДРУГИХ молекул с родом g.
Слой: лидер не трогается, места 2–25 пересортированы по 1/(3 + место) + TAX_W · min(1, ln(1+k) / ln(1+K0)).

Таблица родов — dmitriigluzdov/casmi26-natural-product-knowledge-table (LOTUS CC0): natural_products.parquet (ik14 →
scorer_key) и lotus_structure_genus.parquet (ik14, genus). Модуль зависит только от numpy / pandas.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

GMAX = 5       # лидер «специфичен», если описан не более чем в GMAX родах
K0 = 5.0       # поддержка, при которой бонус полный
TAX_W = 0.12   # вес бонуса против 1/(3 + место), как у приоров форка (документы, библиотека, NP)
RRF_K = 3.0


def load_taxa(np_path, genus_path) -> Dict[str, frozenset]:
    """Ключ метрики → множество родов LOTUS."""
    import pandas as pd

    n = pd.read_parquet(np_path, columns=["ik14", "scorer_key"])
    g = pd.read_parquet(genus_path, columns=["ik14", "genus"]).dropna().drop_duplicates()
    g["key"] = g["ik14"].map(dict(zip(n["ik14"], n["scorer_key"])))
    g = g.dropna(subset=["key"])
    return {k: frozenset(v) for k, v in g.groupby("key")["genus"].agg(list).items()}


def support(cand_key: Optional[str], counts: Dict[str, int], own: frozenset, taxa: Dict[str, frozenset]) -> float:
    """k(c): счётчик родов без вклада собственного лидера молекулы (own — его роды, если он специфичен)."""
    g = taxa.get(cand_key) if cand_key else None
    if not g:
        return 0.0
    return sum(max(0, counts.get(t, 0) - (1 if t in own else 0)) for t in g) / math.sqrt(len(g))


def bonus(k: float, k0: float = K0) -> float:
    return min(1.0, math.log1p(k) / math.log1p(k0)) if k > 0 else 0.0


def apply_layer(sub, keys: Dict[str, str], taxa: Dict[str, frozenset], lib_max: Optional[Dict[str, float]] = None,
                strong_ids: Sequence[str] = (), lib_tau: float = 0.90, tax_w: float = TAX_W, gmax: int = GMAX, k0: float = K0,
                min_support: float = 1.0, log=print):
    """sub: DataFrame molecule_id, smiles; keys: SMILES → ключ метрики (кандидат без ключа бонуса не получает).
    Молекулы с библиотечным лидером (lib_max ≥ lib_tau или strong_ids) не трогаются. Возвращает (новый sub, отчёт)."""
    lib_max = lib_max or {}
    strong = {str(m) for m in strong_ids} | {str(m) for m, v in lib_max.items() if float(v) >= lib_tau}
    lists = {str(m): [x for x in str(v).split(";") if x] for m, v in zip(sub["molecule_id"], sub["smiles"])}
    own, counts = {}, {}
    for m, l in lists.items():
        g = taxa.get(keys.get(l[0])) if l else None
        if g and len(g) <= gmax:
            own[m] = g
            for t in g:
                counts[t] = counts.get(t, 0) + 1
    rep = dict(molecules=len(lists), strong=len(strong & set(lists)), leaders_in_lotus=int(sum(1 for l in lists.values() if l and keys.get(l[0]) in taxa)),
               specific_leaders=len(own), genera=len(counts), genera_shared=int(sum(v >= 2 for v in counts.values())),
               share_frac=round(sum(any(counts[t] >= 2 for t in g) for g in own.values()) / max(1, len(own)), 3),
               top_genera=sorted(counts.items(), key=lambda x: -x[1])[:8], targets=0, with_support=0, changed=0, second_changed=0)
    out = {}
    for m, l in lists.items():
        if m in strong or len(l) < 3:
            continue
        rep["targets"] += 1
        o = own.get(m, frozenset())
        ks = [support(keys.get(x), counts, o, taxa) for x in l]
        if max(ks[1:]) < min_support:
            continue
        rep["with_support"] += 1
        sc = [1.0 / (RRF_K + i) + tax_w * (bonus(ks[i], k0) if ks[i] >= min_support else 0.0) for i in range(len(l))]
        order = [0] + sorted(range(1, len(l)), key=lambda i: (-sc[i], i))
        new = [l[i] for i in order]
        if new != l:
            out[m] = new
            rep["changed"] += 1
            rep["second_changed"] += int(new[1] != l[1])
    res = sub.copy()
    res["smiles"] = [";".join(out.get(str(m), lists[str(m)])) if lists[str(m)] else v for m, v in zip(sub["molecule_id"], sub["smiles"])]
    assert list(res["molecule_id"]) == list(sub["molecule_id"])
    assert all(sorted(a.split(";")) == sorted(b.split(";")) and a.split(";")[0] == b.split(";")[0] for a, b in zip(res["smiles"], sub["smiles"]))
    log(f"TAXO molecules {rep['molecules']} strong {rep['strong']} leaders in LOTUS {rep['leaders_in_lotus']} specific {rep['specific_leaders']} "
        f"share {rep['share_frac']} targets {rep['targets']} with support {rep['with_support']} changed {rep['changed']} (2nd place {rep['second_changed']})")
    return res, rep
