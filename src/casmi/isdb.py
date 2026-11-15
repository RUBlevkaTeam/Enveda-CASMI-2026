"""ISDB-LOTUS как скорер кандидатов (EXPERIMENTS §112): косинус спектра молекулы с предсказанным спектром кандидата.

ISDB (Zenodo 8287341, CC BY 4.0): спектры [M+H]+ и [M-H]-, предсказанные CFM-ID 4.4.7 для структур LOTUS, один суммарный спектр на
структуру. Хранилище (scripts/build_isdb_store.py): по режиму — ключи (первый блок InChIKey), смещения, m/z и sqrt-интенсивности с
нормой 1 (до TOP пиков). Слой: лидер не меняется; места 2–25 пересортированы по z(−ln места) + LAM · z(косинус), кандидаты без
спектра получают средний косинус списка (z = 0). Молекулы с библиотечным лидером не трогаются. Зависит только от numpy / pandas / rdkit.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

MODES = {"[M+H]+": "pos", "[M-H]-": "neg"}
LAM = 0.5
TOL = 0.01


class Store:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.d = {}
        for m in ("pos", "neg"):
            if f"{m}_keys" in z:
                keys = z[f"{m}_keys"]
                self.d[m] = (dict(zip(keys.tolist(), range(len(keys)))), z[f"{m}_off"], z[f"{m}_mz"], z[f"{m}_w"])

    def get(self, mode: str, key: str):
        s = self.d.get(mode)
        if s is None:
            return None
        i = s[0].get(key)
        if i is None:
            return None
        a, b = s[1][i], s[1][i + 1]
        return s[2][a:b].astype(np.float64), s[3][a:b].astype(np.float64)


def query_spectrum(rows, top: int = 150):
    """Слитый спектр молекулы по строкам одного аддукта: максимум по пику (округление 0.01), top пиков, sqrt, норма 1."""
    mz = np.concatenate([np.asarray(r["ms2_mzs"], float) for r in rows])
    it = np.concatenate([np.asarray(r["ms2_normalized_intensities"], float) / max(float(np.max(r["ms2_normalized_intensities"])) if len(r["ms2_normalized_intensities"]) else 1.0, 1e-9) for r in rows])
    pm = float(np.median([float(r["precursor_mz"]) for r in rows]))
    k = (mz > 0) & (mz < pm + 0.5)
    mz, it = mz[k], it[k]
    if not len(mz):
        return np.zeros(0), np.zeros(0)
    u, inv = np.unique(np.round(mz, 2), return_inverse=True)
    w = np.zeros(len(u))
    np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:top]
    u, w = u[o], np.sqrt(w[o])
    oo = np.argsort(u)
    return u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo]


def cosine(q, p, tol: float = TOL) -> float:
    qm, qw = q
    pm, pw = p
    if not len(qm) or not len(pm):
        return 0.0
    lo, hi = np.searchsorted(qm, pm - tol, "left"), np.searchsorted(qm, pm + tol, "right")
    s = 0.0
    for j in np.flatnonzero(hi > lo):
        s += pw[j] * qw[lo[j]:hi[j]].max()
    return float(s)


def raw_key(smiles: str, cache: Dict[str, Optional[str]]) -> Optional[str]:
    if smiles not in cache:
        try:
            from rdkit import Chem

            m = Chem.MolFromSmiles(smiles)
            if m is not None:
                Chem.RemoveStereochemistry(m)
            cache[smiles] = Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:  # noqa: BLE001
            cache[smiles] = None
    return cache[smiles]


def apply_layer(sub, test, store: Store, lib_max: Optional[Dict[str, float]] = None, strong_ids: Sequence[str] = (), lam: float = LAM,
                lib_tau: float = 0.90, freeze: bool = True, min_scored: int = 2, log=print):
    """sub: molecule_id, smiles; test: спектры теста. Возвращает (новый sub, отчёт)."""
    lib_max = lib_max or {}
    strong = {str(m) for m in strong_ids} | {str(m) for m, v in lib_max.items() if float(v) >= lib_tau}
    lists = {str(m): [x for x in str(v).split(";") if x] for m, v in zip(sub["molecule_id"], sub["smiles"])}
    q = {}
    te = test[test["adduct"].isin(list(MODES))]
    for (m, ad), g in te.groupby([te["molecule_id"].astype(str), "adduct"], sort=False):
        if m in lists:
            q.setdefault(m, {})[MODES[ad]] = query_spectrum(g[["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]].to_dict("records"))
    kc: Dict[str, Optional[str]] = {}
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    rep = dict(molecules=len(lists), with_query=len(q), strong=len(strong & set(lists)), targets=0, scored_lists=0, changed=0, second_changed=0, top1_changed=0, cands_scored=0)
    out = {}
    for m, l in lists.items():
        if m in strong or m not in q or len(l) < 3:
            continue
        rep["targets"] += 1
        cos = np.full(len(l), np.nan)
        for i, c in enumerate(l):
            k = raw_key(c, kc)
            v = [cosine(qs, p) for mode, qs in q[m].items() for p in [store.get(mode, k)] if p is not None] if k else []
            if v:
                cos[i] = float(np.mean(v))
        ok = np.isfinite(cos)
        if ok.sum() < min_scored:
            continue
        rep["scored_lists"] += 1
        rep["cands_scored"] += int(ok.sum())
        zc = np.zeros(len(l))
        zc[ok] = z(cos[ok])
        sc = z(-np.log(np.arange(1, len(l) + 1))) + lam * zc
        order = ([0] + [int(i) for i in np.argsort(-sc, kind="stable") if i != 0]) if freeze else [int(i) for i in np.argsort(-sc, kind="stable")]
        new = [l[i] for i in order]
        if new != l:
            out[m] = new
            rep["changed"] += 1
            rep["second_changed"] += int(new[1] != l[1])
            rep["top1_changed"] += int(new[0] != l[0])
    res = sub.copy()
    res["smiles"] = [";".join(out.get(str(m), lists[str(m)])) if lists[str(m)] else v for m, v in zip(sub["molecule_id"], sub["smiles"])]
    assert list(res["molecule_id"]) == list(sub["molecule_id"])
    assert all(sorted(a.split(";")) == sorted(b.split(";")) for a, b in zip(res["smiles"], sub["smiles"]))
    log(f"ISDB molecules {rep['molecules']} with query {rep['with_query']} strong {rep['strong']} targets {rep['targets']} lists scored {rep['scored_lists']} "
        f"candidates scored {rep['cands_scored']} changed {rep['changed']} (2nd {rep['second_changed']}, 1st {rep['top1_changed']})")
    return res, rep
