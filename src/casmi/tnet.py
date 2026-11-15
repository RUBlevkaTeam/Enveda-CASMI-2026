"""Сеть внутри теста (EXPERIMENTS §108): соседи по спектру среди молекул одного теста и кандидаты от соседа.

Все конвейеры решают молекулы теста по одной. Скрытый тест — экстракты, молекулы родственны. Здесь:
  1. нейтральная масса молекулы по её спектрам (аддукт → масса);
  2. рёбра: пара молекул, у которых разность масс равна сдвигу одной-двух правок (casmi.gen3.edits.R1) или нулю
     и модифицированный косинус спектров одной группы аддуктов не ниже порога;
  3. продукты: правки структуры соседа (его лидера) под точную разность масс → кандидаты для молекулы;
  4. вставка: лидер не трогается, продукты встают сразу за ним (сначала те, что уже есть в списке).

Модуль не зависит от остального пакета, кроме casmi.e1.chem и casmi.gen3.edits: в кернел он вкладывается текстом.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from casmi.e1 import chem
from casmi.gen3 import edits

# группы аддуктов, у которых фрагменты — ионы одного вида: сдвиг фрагмента = разность нейтральных масс
GROUPS = {
    "[M+H]+": "pH", "[M+NH4]+": "pH", "[M-H2O+H]+": "pH", "[M-2H2O+H]+": "pH",
    "[M-H]-": "nH", "[M+CH2O2-H]-": "nH", "[M+HCOO]-": "nH", "[M+Cl]-": "nH", "[M-H2O-H]-": "nH",
    "[M+Na]+": "pNa", "[M+K]+": "pK",
}
TOL_FRAG = 0.01      # Да, совпадение фрагментов
TOL_MASS = 0.004     # Да, разность масс против сдвига правки (как в derive_r)
TOP_PEAKS = 120


def clean_peaks(mz, it, pmz: float, top: int = TOP_PEAKS) -> Tuple[np.ndarray, np.ndarray]:
    """Пики ниже прекурсора (без его остатка и изотопов), top по интенсивности, sqrt, норма 1, по возрастанию m/z."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = (mz > 0) & (it > 0) & (mz < pmz - 1.5)
    mz, it = mz[ok], it[ok]
    if len(mz) > top:
        o = np.argsort(-it)[:top]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    mz, w = mz[o], np.sqrt(it[o])
    n = float(np.linalg.norm(w))
    return mz, (w / n if n > 0 else w)


def modcos(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray], shift: float, tol: float = TOL_FRAG) -> Tuple[float, int, int]:
    """Модифицированный косинус: пик a совпадает с пиком b напрямую или со сдвигом shift (масса b − масса a).
    Жадное сопоставление по убыванию произведения. Возвращает (скор, совпавших пиков, из них сдвинутых)."""
    am, aw = a
    bm, bw = b
    if len(am) == 0 or len(bm) == 0:
        return 0.0, 0, 0
    pairs = []
    for k, s in enumerate((0.0, shift) if abs(shift) > tol else (0.0,)):
        lo = np.searchsorted(bm, am + s - tol, "left")
        hi = np.searchsorted(bm, am + s + tol, "right")
        for i in np.flatnonzero(hi > lo):
            for j in range(lo[i], hi[i]):
                pairs.append((aw[i] * bw[j], i, j, k))
    if not pairs:
        return 0.0, 0, 0
    pairs.sort(reverse=True)
    ui, uj, sc, n, ns = set(), set(), 0.0, 0, 0
    for p, i, j, k in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        sc += p
        n += 1
        ns += k
    return float(sc), n, ns


class Mol:
    """Молекула теста: нейтральная масса и очищенные спектры по группам аддуктов."""
    __slots__ = ("mid", "mass", "spec", "n_spec")

    def __init__(self, mid: str, rows: Sequence[dict]):
        self.mid = mid
        masses, self.spec = [], {}
        for r in rows:
            ad = str(r["adduct"])
            if ad not in chem.ADDUCTS or chem.ADDUCTS[ad][0] != 1:
                continue
            nm = float(chem.neutral_mass([float(r["precursor_mz"])], [ad])[0])
            masses.append((0 if ad in ("[M+H]+", "[M-H]-") else 1, nm))
            g = GROUPS.get(ad)
            if g is not None:
                self.spec.setdefault(g, []).append(clean_peaks(r["ms2_mzs"], r["ms2_normalized_intensities"], float(r["precursor_mz"])))
        # масса: медиана по основным аддуктам, если они есть, иначе по всем
        best = [m for p, m in masses if p == 0] or [m for _, m in masses]
        self.mass = float(np.median(best)) if best else float("nan")
        self.n_spec = len(rows)


def build_mols(test) -> Dict[str, Mol]:
    """test — DataFrame со столбцами molecule_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities."""
    out = {}
    cols = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for mid, g in test.groupby("molecule_id", sort=False):
        out[str(mid)] = Mol(str(mid), g[cols].to_dict("records"))
    return out


def pair_sim(a: Mol, b: Mol, min_peaks: int = 6) -> Tuple[float, int, int]:
    """Лучший модифицированный косинус по парам спектров одной группы аддуктов (сдвиг = масса b − масса a)."""
    best = (0.0, 0, 0)
    shift = b.mass - a.mass
    for g, sa in a.spec.items():
        for x in sa:
            for y in b.spec.get(g, ()):
                r = modcos(x, y, shift)
                if r[1] >= min_peaks and r[0] > best[0]:
                    best = r
    return best


def find_edges(mols: Dict[str, Mol], tau: float = 0.6, min_peaks: int = 6, max_delta: float = 330.0,
               tol: float = TOL_MASS, max_steps: int = 2) -> List[dict]:
    """Неориентированные рёбра i<j: |Δмассы| ≤ max_delta, Δ = 0 (изомеры) или сдвиг 1–max_steps правок, сходство ≥ tau."""
    ids = [m for m in mols if np.isfinite(mols[m].mass) and mols[m].spec]
    ids.sort(key=lambda m: mols[m].mass)
    mass = np.array([mols[m].mass for m in ids])
    out = []
    for i, a in enumerate(ids):
        hi = np.searchsorted(mass, mass[i] + max_delta, "right")
        for j in range(i + 1, hi):
            d = float(mass[j] - mass[i])
            iso = abs(d) <= tol
            if not iso and not edits.matching(d, tol, max_steps):
                continue
            s, n, ns = pair_sim(mols[a], mols[ids[j]], min_peaks)
            if s >= tau:
                out.append(dict(a=a, b=ids[j], delta=d, iso=iso, sim=s, n=n, n_shift=ns))
    return out


def products(parent_smiles: str, delta: float, tol: float = TOL_MASS, max_steps: int = 2, max_products: int = 60, keyfn=None) -> List[dict]:
    """Продукты правок родителя со сдвигом Δ (одиночные правила раньше пар)."""
    try:
        return edits.derive_r(parent_smiles, delta, tol=tol, max_steps=max_steps, max_products=max_products, keyfn=keyfn)
    except Exception:
        return []


def propose(mols: Dict[str, Mol], edges: Sequence[dict], leader: Dict[str, str], conf: Dict[str, float],
            keyfn=None, max_steps: int = 2, max_products: int = 60) -> Dict[str, List[dict]]:
    """Для каждой молекулы — продукты от лидеров её соседей: [{smiles, key, w, src, combo, n_from}], по убыванию веса.
    Вес продукта = Σ по соседям conf(сосед) · sim(ребро) / (число продуктов этого соседа)^0.5; изомерное ребро даёт
    самого лидера соседа (та же связность у стереоизомеров)."""
    out: Dict[str, Dict[str, dict]] = {}
    for e in edges:
        for src, dst, d in ((e["a"], e["b"], e["delta"]), (e["b"], e["a"], -e["delta"])):
            p = leader.get(src)
            c = float(conf.get(src, 0.0))
            if not p or c <= 0:
                continue
            if e["iso"]:
                std = chem.standardize_smiles(p)
                k = (keyfn or chem.score_key)(std) if std else None
                prods = [dict(smiles=std, key=k, combo="iso")] if k else []
            else:
                prods = products(p, d, max_steps=max_steps, max_products=max_products, keyfn=keyfn)
            if not prods:
                continue
            w = c * e["sim"] / np.sqrt(len(prods))
            bucket = out.setdefault(dst, {})
            for r in prods:
                q = bucket.setdefault(r["key"], dict(smiles=r["smiles"], key=r["key"], w=0.0, src=[], combo=r["combo"], n_from=0, n_par=10 ** 6))
                q["w"] += w * (1.0 if "+" not in r["combo"] else 0.5)
                q["src"].append(src)
                q["n_from"] += 1
                q["n_par"] = min(q["n_par"], len(prods))
    return {m: sorted(b.values(), key=lambda r: -r["w"]) for m, b in out.items()}


def insert(smiles: List[str], keys: List[Optional[str]], prods: Sequence[dict], max_new: int = 2, max_move: int = 2,
           pos: int = 1, limit: int = 25) -> Tuple[List[str], dict]:
    """Список после вставки: первые pos мест не трогаются; затем до max_move продуктов, уже стоящих в списке ниже
    (в порядке веса), затем до max_new новых; остальное — в прежнем порядке."""
    head, rest = list(smiles[:pos]), list(zip(smiles[pos:], keys[pos:]))
    head_keys = set(keys[:pos])
    moved, new = [], []
    in_rest = {k: s for s, k in rest if k}
    for r in prods:
        k = r["key"]
        if not k or k in head_keys or k in [x[1] for x in moved + new]:
            continue
        if k in in_rest:
            if len(moved) < max_move:
                moved.append((in_rest[k], k))
        elif len(new) < max_new:
            new.append((r["smiles"], k))
        if len(moved) >= max_move and len(new) >= max_new:
            break
    taken = {k for _, k in moved}
    out = head + [s for s, _ in moved] + [s for s, _ in new] + [s for s, k in rest if k not in taken]
    return out[:limit], dict(moved=len(moved), new=len(new))


# ------------------------------------------------------------------------------------------------ слой поверх списков
def apply_layer(sub, test, lib_max: Optional[Dict[str, float]] = None, strong_ids: Sequence[str] = (), tau: float = 0.7,
                lib_tau: float = 0.90, c_weak: float = 0.4, max_steps: int = 1, pos_strong: int = 1, pos_weak: int = 3,
                max_move: int = 2, new_strong: int = 2, new_weak: int = 1, npar_strong: int = 6, npar_weak: int = 3,
                keys: Optional[Dict[str, str]] = None, log=print):
    """Слой «сеть внутри теста» на готовых списках.

    sub: DataFrame molecule_id, smiles ('a;b;c'); test: спектры теста; lib_max: уверенность библиотечного совпадения
    конвейера; strong_ids: молекулы, чей лидер подтверждён внешней библиотекой; keys: SMILES → ключ метрики (кэш).
    Сосед «сильный», если его лидер библиотечный (lib_max ≥ lib_tau или strong_ids), иначе «слабый» (вес c_weak).
    Цель с библиотечным лидером не трогается. У остальных лидер остаётся на месте. Продукты от соседей:
      * уже стоящие в списке ниже (согласованы с соседом) — поднимаются: от сильных соседей на место pos_strong+1,
        от слабых на pos_weak+1, не больше max_move, в прежнем взаимном порядке;
      * новые — только если родитель дал мало вариантов (≤ npar_strong / npar_weak, иначе позиционных изомеров слишком
        много, чтобы угадать): до new_strong / new_weak штук сразу после поднятых.
    Возвращает (новый sub, отчёт)."""
    lib_max = lib_max or {}
    strong = {str(m) for m in strong_ids} | {str(m) for m, v in lib_max.items() if float(v) >= lib_tau}
    lists = {str(m): [x for x in str(v).split(";") if x] for m, v in zip(sub["molecule_id"], sub["smiles"])}
    mols = build_mols(test[test["molecule_id"].astype(str).isin(lists)])
    edges = find_edges(mols, tau=tau, max_steps=max_steps)
    leader = {m: l[0] for m, l in lists.items() if l}
    rep = dict(molecules=len(lists), with_spectra=len(mols), edges=len(edges), iso_edges=int(sum(e["iso"] for e in edges)),
               strong=len(strong & set(lists)), targets=0, changed=0, moved=0, new=0, new_strong=0, new_weak=0,
               moved_strong=0, moved_weak=0, rows=[])
    key_cache: Dict[str, Optional[str]] = dict(keys or {})    # ключи метрики кандидатов, уже посчитанные конвейером
    raw_cache: Dict[str, Optional[str]] = {}

    def mkey(x):
        if x not in key_cache:
            key_cache[x] = chem.score_key(x)
        return key_cache[x]

    def rkey(x):
        if x not in raw_cache:
            std = chem.standardize_smiles(x)
            raw_cache[x] = chem.raw_key(std) if std else None
        return raw_cache[x]

    props = {}
    for kind, conf in (("strong", {m: 1.0 for m in strong}), ("weak", {m: c_weak for m in lists if m not in strong})):
        props[kind] = propose(mols, edges, leader, conf, keyfn=chem.raw_key, max_steps=max_steps)
    out = {}
    for m, smi in lists.items():
        if m in strong or (m not in props["strong"] and m not in props["weak"]) or not smi:
            continue
        rep["targets"] += 1
        cur, st = list(smi), dict(mid=m)
        for kind, pos, n_new, npar in (("weak", pos_weak, new_weak, npar_weak), ("strong", pos_strong, new_strong, npar_strong)):
            pr = props[kind].get(m, [])
            if not pr:
                continue
            pos = min(pos, len(cur))
            pk = {r["key"] for r in pr}
            raw = [rkey(x) for x in cur]
            lead_raw = set(raw[:pos])
            mov = [i for i in range(pos, len(cur)) if raw[i] in pk and raw[i] not in lead_raw][:max_move]
            in_raw = set(raw)
            in_met = {mkey(x) for x in cur}
            new = []
            for r in pr:
                if len(new) >= n_new:
                    break
                if r["key"] in in_raw or r["n_par"] > npar:
                    continue
                k = mkey(r["smiles"])
                if k and k not in in_met and k not in [mkey(x) for x in new]:
                    new.append(r["smiles"])
            if not mov and not new:
                continue
            # поднятые, уже стоящие подряд сразу за pos, ничего не меняют
            cur = cur[:pos] + [cur[i] for i in mov] + new + [x for i, x in enumerate(cur) if i >= pos and i not in mov]
            cur = cur[:25]
            st[kind] = dict(moved=len(mov), new=len(new))
            rep["moved_" + kind] += len(mov)
            rep["new_" + kind] += len(new)
        if cur != smi:
            rep["changed"] += 1
            rep["moved"] += sum(v["moved"] for k, v in st.items() if k != "mid")
            rep["new"] += sum(v["new"] for k, v in st.items() if k != "mid")
            out[m] = cur
            rep["rows"].append(st)
    res = sub.copy()
    res["smiles"] = [";".join(out.get(str(m), lists[str(m)])) if lists[str(m)] else v for m, v in zip(sub["molecule_id"], sub["smiles"])]
    assert len(res) == len(sub) and list(res["molecule_id"]) == list(sub["molecule_id"])
    assert res["smiles"].str.split(";").map(len).max() <= 25
    assert all(a.split(";")[0] == b.split(";")[0] for a, b in zip(res["smiles"], sub["smiles"])), "лидер изменён"
    log(f"TNET molecules {rep['molecules']} edges {rep['edges']} (iso {rep['iso_edges']}) strong {rep['strong']} targets {rep['targets']} "
        f"changed {rep['changed']} moved {rep['moved_strong']}+{rep['moved_weak']} new {rep['new_strong']}+{rep['new_weak']} (strong+weak)")
    return res, rep
