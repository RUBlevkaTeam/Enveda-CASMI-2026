"""PubChem → внешний пул кандидатов (artifacts/pubchem/).

Источник: NCBI FTP pubchem/Compound/Extras (снимок 2026-09-27): CID-Mass, CID-Parent, CID-PMID, CID-SMILES,
CID-InChI-Key → data/external/pubchem/.

Этап stats: фильтры по CID — родительское соединение (parent == CID, без солей/смесей), только
органические элементы (C обязателен), масса 50–2000 Да; число публикаций (PMID) на CID.
Этап build: + InChIKey14 (дедуп стереоизомеров внутри PubChem: оставляем CID с max PMID, затем min CID;
флаги «есть в train / COCONUT» по стандартному InChIKey14), SMILES в бинарный блоб с оффсетами.
Результат в порядке массы (все структуры, дубликаты с train/COCONUT помечены флагами, а не удалены):
mass.npy, cid.npy, pmid.npy, ik14.npy, in_train.npy, in_coconut.npy
+ smiles.bin / smiles_off.npy (в том же порядке).
Этап tier: уровень «только PubChem» для Kaggle — структуры пула PubChem вне train/COCONUT/литературного слоя
(PMID = 0), в порядке массы, SMILES одним блобом в том же порядке (окно массы читается одним куском):
artifacts/pubchem/tier/tier_{mass.npy, cid.npy, off.npy, smiles.bin}.
Этап tier-pack: компактная копия уровня для Kaggle (канал медленный) — без структур с F/Si/B/Se (в натуральных
продуктах почти не встречаются, 23% уровня), масса float32, длины SMILES uint16, SMILES gzip →
artifacts/pubchem/tier_pack/{tier_mass32.npy, tier_len.npy, tier_smiles.bin.gz} (casmi.pubchem.PubChemTier.load).
Запуск: python scripts/build_pubchem.py stats | build | lit | tier | tier-pack
"""
from __future__ import annotations

import argparse
import gzip
import re
import time

import numpy as np
import pandas as pd

from casmi import config

SRC = "external/pubchem"
ALLOWED = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"}
MASS_MIN, MASS_MAX = 50.0, 2000.0
CHUNK = 5_000_000


def _read(name: str, names: list[str], usecols=None, dtype=None):
    path = config.find_data_dir() / SRC / name
    return pd.read_csv(path, sep="\t", header=None, names=names, usecols=usecols, dtype=dtype,
                       chunksize=CHUNK, compression="gzip", quoting=3, na_filter=False, engine="c")


def stage_masks(verbose: bool = True):
    t0 = time.time()
    cids, masses, formulas = [], [], []
    for ch in _read("CID-Mass.gz", ["cid", "formula", "mono", "exact"], usecols=["cid", "formula", "mono"],
                    dtype={"cid": np.int64, "formula": str, "mono": np.float64}):
        cids.append(ch["cid"].to_numpy())
        masses.append(ch["mono"].to_numpy())
        formulas.append(ch["formula"].to_numpy(object))
    cid = np.concatenate(cids)
    mass = np.concatenate(masses)
    formula = np.concatenate(formulas)
    if verbose:
        print(f"CID-Mass: {len(cid)} записей, max CID {cid.max()} ({time.time() - t0:.0f}s)", flush=True)
    uf, inv = np.unique(formula, return_inverse=True)
    tok = re.compile(r"[A-Z][a-z]?")
    ok_f = np.array([("C" in (els := set(tok.findall(f)))) and els <= ALLOWED for f in uf])
    keep = ok_f[inv] & (mass >= MASS_MIN) & (mass <= MASS_MAX)
    del formula, formulas
    n_cid = int(cid.max()) + 1
    parent = np.full(n_cid, -1, np.int64)
    for ch in _read("CID-Parent.gz", ["cid", "parent"], dtype={"cid": np.int64, "parent": np.int64}):
        parent[ch["cid"].to_numpy()] = ch["parent"].to_numpy()
    is_parent = (parent[cid] == cid) | (parent[cid] == -1)
    pmid = np.zeros(n_cid, np.int32)
    for ch in _read("CID-PMID.gz", ["cid", "pmid", "type"], usecols=["cid"], dtype={"cid": np.int64}):
        c = ch["cid"].to_numpy()
        pmid += np.bincount(c[c < n_cid], minlength=n_cid).astype(np.int32)
    if verbose:
        print(f"фильтры: элементы+масса {keep.mean():.3f}, родительские {is_parent.mean():.3f}; "
              f"({time.time() - t0:.0f}s)", flush=True)
    keep &= is_parent
    return cid[keep], mass[keep], pmid[cid[keep]], uf[inv[keep]]


def cmd_stats(_):
    cid, mass, pmid, formula = stage_masks()
    print(f"оставлено CID: {len(cid)}; с публикациями (PMID ≥ 1): {(pmid >= 1).sum()} ({(pmid >= 1).mean():.3f}); "
          f"PMID ≥ 5: {(pmid >= 5).sum()}; уникальных формул: {len(np.unique(formula))}")
    m = np.sort(mass)
    for t in (200.0, 300.0, 400.0, 600.0, 900.0):
        n = np.searchsorted(m, t * (1 + 10e-6)) - np.searchsorted(m, t * (1 - 10e-6))
        print(f"  кандидатов в окне ±10 ppm около {t:.0f} Да (до дедупа стереоизомеров): {n}")


def cmd_build(args):
    t0 = time.time()
    out = config.artifacts_dir() / "pubchem"
    out.mkdir(exist_ok=True)
    s1 = out / "stage1_cid.npy"
    if s1.exists():
        cid, mass, pmid = (np.load(out / f"stage1_{n}.npy") for n in ("cid", "mass", "pmid"))
    else:
        cid, mass, pmid, _ = stage_masks()
        for n, a in (("cid", cid), ("mass", mass), ("pmid", pmid)):
            np.save(out / f"stage1_{n}.npy", a)
    print(f"этап 1: {len(cid)} CID ({time.time() - t0:.0f}s)", flush=True)

    # InChIKey14 для отобранных CID
    n_cid = int(cid.max()) + 1
    keep = np.zeros(n_cid, bool)
    keep[cid] = True
    ik_dense = np.zeros(n_cid, "S14")
    for ch in _read("CID-InChI-Key.gz", ["cid", "inchi", "key"], usecols=["cid", "key"],
                    dtype={"cid": np.int64, "key": str}):
        c = ch["cid"].to_numpy()
        m = (c < n_cid)
        c = c[m]
        m2 = keep[c]
        ik_dense[c[m2]] = ch["key"].to_numpy(object)[m][m2].astype("S14")
    ik = ik_dense[cid]
    del ik_dense
    has_ik = ik != b""
    print(f"InChIKey: есть у {has_ik.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    cid, mass, pmid, ik = cid[has_ik], mass[has_ik], pmid[has_ik], ik[has_ik]

    # популярность (PMID) для структур train и COCONUT — по стандартному InChIKey14
    art = config.artifacts_dir()
    train_ik = set(pd.read_parquet(art / "structures.parquet", columns=["inchikey14"])["inchikey14"].astype(str))
    coco_ik = set(pd.read_parquet(art / "external" / "coconut.parquet", columns=["inchikey14"])["inchikey14"].astype(str))
    known_b = np.array(sorted(train_ik | coco_ik), dtype="S14")
    is_known = np.isin(ik, known_b)
    pm = (pd.DataFrame({"inchikey14": ik[is_known].astype(str), "pmid": pmid[is_known]})
          .groupby("inchikey14")["pmid"].max())
    pm.rename("pubchem_pmid").to_frame().to_parquet(out / "pmid_by_ik14.parquet")
    print(f"структур train в PubChem: {np.mean([k in pm.index for k in train_ik]):.3f}; "
          f"COCONUT: {np.mean([k in pm.index for k in coco_ik]):.3f} ({time.time() - t0:.0f}s)", flush=True)

    # пул PubChem: один CID на InChIKey14 (max PMID, затем min CID). Структуры train/COCONUT НЕ исключаются —
    # только помечаются: дубликаты с пулом снимаются при построении пула под маску режима (иначе в валидации
    # отложенная структура train никогда не нашлась бы через PubChem)
    order = np.lexsort((cid, -pmid, ik))
    first = np.ones(len(order), bool)
    first[1:] = ik[order][1:] != ik[order][:-1]
    sel = order[first]
    in_train_b = np.isin(ik, np.array(sorted(train_ik), dtype="S14"))
    in_coco_b = np.isin(ik, np.array(sorted(coco_ik), dtype="S14"))
    by_mass = sel[np.argsort(mass[sel], kind="stable")]
    for n, a in (("mass", mass), ("cid", cid), ("pmid", pmid), ("ik14", ik), ("in_train", in_train_b),
                 ("in_coconut", in_coco_b)):
        np.save(out / f"{n}.npy", a[by_mass])
    print(f"пул PubChem: {len(by_mass)} структур (один CID на InChIKey14); из них в train "
          f"{in_train_b[by_mass].sum()}, в COCONUT {in_coco_b[by_mass].sum()}; с PMID ≥ 1: "
          f"{(pmid[by_mass] >= 1).sum()} ({time.time() - t0:.0f}s)", flush=True)

    # SMILES в CID-порядке: блоб + оффсеты
    want = np.zeros(n_cid, bool)
    want[cid[by_mass]] = True
    cids_out, lens = [], []
    with open(out / "smiles.bin", "wb") as fh:
        last = -1
        for ch in _read("CID-SMILES.gz", ["cid", "smiles"], dtype={"cid": np.int64, "smiles": str}):
            c = ch["cid"].to_numpy()
            m = (c < n_cid)
            m[m] = want[c[m]]
            if not m.any():
                continue
            cc = c[m]
            assert cc[0] > last and np.all(np.diff(cc) > 0), "CID-SMILES не отсортирован по CID"
            last = cc[-1]
            b = [x.encode() for x in ch["smiles"].to_numpy(object)[m]]
            fh.write(b"".join(b))
            cids_out.append(cc)
            lens.append(np.fromiter((len(x) for x in b), np.int64, len(b)))
    np.save(out / "smiles_cid.npy", np.concatenate(cids_out))
    np.save(out / "smiles_off.npy", np.concatenate([[0], np.cumsum(np.concatenate(lens))]))
    print(f"SMILES: {sum(len(c) for c in cids_out)} из {len(by_mass)} ({time.time() - t0:.0f}s)", flush=True)

    # покрытие: сплиты и видимый тест (по стандартному InChIKey14)
    from casmi import validation
    st = pd.read_parquet(art / "structures.parquet", columns=["metric_key", "inchikey14"])
    iks_of = st.groupby("metric_key")["inchikey14"].agg(set)
    all_pc = set(pm.index)                       # структуры train/COCONUT, которые есть в PubChem
    lit_pc = set(pm.index[pm.to_numpy() >= 1])   # … и упоминаются в публикациях
    for name in ("enveda", "npx", "nph"):
        sp = validation.Split.load(art / "splits", name)
        ks = list(sp.holdout_keys)
        inpc = np.mean([bool(iks_of.get(k, set()) & all_pc) for k in ks])
        inlit = np.mean([bool(iks_of.get(k, set()) & lit_pc) for k in ks])
        print(f"покрытие {name}: в PubChem {inpc:.3f}, в PubChem с публикациями {inlit:.3f}")


def cmd_lit(args):
    """Литературный слой: структуры пула PubChem с PMID ≥ min_pmid → artifacts/pubchem/lit.parquet
    (ключ «PC:<InChIKey14>», SMILES, формула, масса, PMID, флаги train/COCONUT) — компактный пул для Kaggle."""
    t0 = time.time()
    d = config.artifacts_dir() / "pubchem"
    pc = __import__("casmi.pubchem", fromlist=["PubChemPool"]).PubChemPool.load(d)
    pmid = np.asarray(pc.pmid)
    idx = np.flatnonzero(pmid >= args.min_pmid)
    cid = np.asarray(pc.cid[idx])
    formula = {}
    want = set(cid.tolist())
    for ch in _read("CID-Mass.gz", ["cid", "formula", "mono", "exact"], usecols=["cid", "formula"],
                    dtype={"cid": np.int64, "formula": str}):
        m = ch["cid"].isin(want).to_numpy()
        formula.update(zip(ch["cid"].to_numpy()[m], ch["formula"].to_numpy(object)[m]))
    ik = np.asarray(pc.ik14[idx]).astype(str)
    df = pd.DataFrame({"metric_key": ["PC:" + k for k in ik], "inchikey14": ik, "cid": cid,
                       "smiles": pc.smiles(idx), "formula": [formula[c] for c in cid],
                       "mass": np.asarray(pc.mass[idx], np.float64), "pmid": pmid[idx],
                       "in_train": np.load(d / "in_train.npy", mmap_mode="r")[idx],
                       "in_coconut": np.load(d / "in_coconut.npy", mmap_mode="r")[idx]})
    df.to_parquet(d / "lit.parquet")
    print(f"литературный слой (PMID ≥ {args.min_pmid}): {len(df)} структур, из них в train {df.in_train.sum()}, "
          f"в COCONUT {df.in_coconut.sum()}; {time.time() - t0:.0f}s")


def cmd_tier(_):
    t0 = time.time()
    d = config.artifacts_dir() / "pubchem"
    out = d / "tier"
    out.mkdir(exist_ok=True)
    ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")  # noqa: E731
    pmid, in_tr, in_co = np.asarray(ld("pmid")), np.asarray(ld("in_train")), np.asarray(ld("in_coconut"))
    sel = np.flatnonzero((pmid == 0) & ~in_tr & ~in_co)          # уже в порядке массы
    cid = np.asarray(ld("cid"))[sel]
    mass = np.asarray(ld("mass"))[sel]
    s_cid, s_off = ld("smiles_cid"), np.asarray(ld("smiles_off"))
    pos = np.searchsorted(s_cid, cid)
    ok = (pos < len(s_cid)) & (np.asarray(s_cid)[np.minimum(pos, len(s_cid) - 1)] == cid)
    sel, cid, mass, pos = sel[ok], cid[ok], mass[ok], pos[ok]
    print(f"уровень: {len(sel)} из {len(pmid)} структур (без SMILES {(~ok).sum()}); {time.time() - t0:.0f}s", flush=True)
    blob = np.memmap(d / "smiles.bin", dtype=np.uint8, mode="r")
    a, ln = s_off[pos], s_off[pos + 1] - s_off[pos]
    offs = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
    with open(out / "tier_smiles.bin", "wb") as fh:
        for i in range(0, len(sel), 2_000_000):
            aa, ll = a[i:i + 2_000_000], ln[i:i + 2_000_000]
            idx = np.repeat(aa - np.cumsum(ll) + ll, ll) + np.arange(ll.sum())
            fh.write(np.asarray(blob[idx]).tobytes())
    np.save(out / "tier_mass.npy", mass)
    np.save(out / "tier_cid.npy", cid.astype(np.int32))
    np.save(out / "tier_off.npy", offs)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e9
    print(f"уровень PubChem: {len(sel)} структур, {size:.2f} ГБ; {time.time() - t0:.0f}s")


NON_NP_ELEMENTS = re.compile(r"F|\[Si|\[Se|\[se|\[B|\[b|B(?!r)|(?<!\[)b")


def cmd_tier_pack(_):
    import gzip as gz
    from casmi.pubchem import PubChemTier
    t0 = time.time()
    d = config.artifacts_dir() / "pubchem"
    tier = PubChemTier.load(d / "tier")
    out = d / "tier_pack"
    out.mkdir(exist_ok=True)
    n, masses, lens = len(tier.mass), [], []
    with gz.open(out / "tier_smiles.bin.gz", "wb", compresslevel=6) as fh:
        for lo in range(0, n, 2_000_000):
            hi = min(lo + 2_000_000, n)
            smi = tier.smiles(lo, hi)
            keep = np.fromiter((NON_NP_ELEMENTS.search(x) is None for x in smi), bool, len(smi))
            b = [x.encode() for x, k in zip(smi, keep) if k]
            fh.write(b"".join(b))
            masses.append(np.asarray(tier.mass[lo:hi])[keep].astype(np.float32))
            lens.append(np.fromiter((len(x) for x in b), np.uint16, len(b)))
    mass, ln = np.concatenate(masses), np.concatenate(lens)
    np.save(out / "tier_mass32.npy", mass)
    np.save(out / "tier_len.npy", ln)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e9
    print(f"уровень для Kaggle: {len(mass)} из {n} структур (без F/Si/B/Se), {size:.2f} ГБ; {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    sub.add_parser("build")
    sub.add_parser("tier")
    sub.add_parser("tier-pack")
    lit = sub.add_parser("lit")
    lit.add_argument("--min-pmid", type=int, default=1)
    args = ap.parse_args()
    {"tier": cmd_tier, "tier-pack": cmd_tier_pack, "stats": cmd_stats, "build": cmd_build, "lit": cmd_lit}[args.cmd](args)


if __name__ == "__main__":
    main()
