"""Симуляция строк ранкера E1-lite (casmi.e1.sim, WP7), ранкер (casmi.e1.rank) и сборщик кернелов.

Мир синтетический и крошечный, но химия настоящая (RDKit 2026.3.3): 14 структур train (бензойные кислоты, ксантины,
фенолы; изомеры — в одном окне ±10 ppm), 7 структур «COCONUT» без спектров и дубль ключа салициловой кислоты в пуле.
Спектры — ионы фрагментов MetFrag-lite (casmi.e1.frag) с шумом: enveda-180 (timsTOF, [M+H]+ на трёх CE и суммарный,
[M-H]-, [2M+H]+) и публичные библиотеки (massbank, gnps). Реальные train.parquet и casmi26-v2-pool есть только на
Kaggle; без numba ядра движка идут чистым Python.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from casmi.e1 import build, chem, engine, fpnet, frag, rank, sim  # noqa: E402
from casmi.e1 import spectra as e1spectra  # noqa: E402
from casmi.e1.engine import COL, FEATURES, Engine, EngineCfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = {  # sid → SMILES; спектры: E — enveda-180, M — massbank, G — gnps, X — только [2M+H]+
    0: ("CC(=O)Oc1ccccc1C(=O)O", "EM"), 1: ("O=C(O)c1ccccc1O", "EMG"), 2: ("COc1ccccc1C(=O)O", "EM"),
    3: ("O=C(O)c1ccc(O)cc1", "E"), 4: ("COc1cc(C=O)ccc1O", "EM"), 5: ("CC(=O)Oc1ccc(C(=O)O)cc1", "E"),
    6: ("O=C(O)c1ccc(O)c(O)c1", "MG"), 7: ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "EM"), 8: ("Cn1cnc2c1c(=O)[nH]c(=O)n2C", "E"),
    9: ("COc1ccc(C(=O)O)cc1", "MG"), 10: ("Oc1ccccc1O", "E"), 11: ("Oc1cccc(O)c1", "E"),
    12: ("O=C(O)c1cc(O)c(O)c(O)c1", "X"), 13: ("COC(=O)c1cc(O)c(O)c(O)c1", "E"),
}
COCONUT = ["O=C(O)c1cccc(O)c1", "Oc1ccc(O)cc1", "COc1ccccc1O", "O=C(O)c1ccc(O)cc1O", "COc1ccc(C=O)cc1O",
           "CC(=O)Oc1cccc(C(=O)O)c1", "Cn1cnc2c1c(=O)n(C)c(=O)[nH]2"]
FAKE = 5                         # у sid 5 ключ в train_structs/пуле подменён: исключение по v14 ловит план
SPLIT_HOLD, VAL_H, PSEUDO, FOLD1 = 11, 10, 13, 8
NBITS_MAX = 96


def _fold(sid: int) -> int:
    return 1 if sid == FOLD1 else 0


def _ions(fr: np.ndarray, delta: float, rng, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    ions = np.unique(np.round(fr + delta, 4))
    ions = ions[ions > 40]
    pick = rng.choice(ions, size=min(n, len(ions)), replace=False)
    return pick, rng.uniform(0.05, 1.0, len(pick))


def make_world(tmp: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    recs = []
    for sid, (smi, libs) in TRAIN.items():
        std = chem.standardize_smiles(smi)
        f, m, nh = chem.mol_props(std)
        k = chem.score_key(std)
        recs.append(dict(sid=sid, smiles=std, formula=f, mass=m, n_heavy=nh, key=k, libs=libs,
                         v14=sim.key_v14(std), raw=chem.raw_fingerprint(std)))
    st = pd.DataFrame(recs)
    st.loc[FAKE, "key"] = "FAKEKEYFIVEXXX"
    st["inchikey14"] = [f"IK{i:012d}" for i in st["sid"]]
    coco = []
    for smi in COCONUT + ["Oc1ccccc1C(O)=O"]:           # последняя — дубль ключа салициловой кислоты (sid 1)
        std = chem.standardize_smiles(smi)
        f, m, nh = chem.mol_props(std)
        coco.append(dict(smiles=std, formula=f, mass=m, n_heavy=nh, key=chem.score_key(std), raw=chem.raw_fingerprint(std)))
    raws = np.stack(list(st["raw"]) + [c["raw"] for c in coco])
    freq = raws.mean(0)
    bits = np.flatnonzero((freq > 0) & (freq < 1))[:NBITS_MAX].astype(np.int32)
    pool = pd.DataFrame([dict(mass=r.mass, key=r.key, smiles=r.smiles, formula=r.formula, n_heavy=r.n_heavy, src=0,
                              train_sid=r.sid) for r in st.itertuples()]
                        + [dict(mass=c["mass"], key=c["key"], smiles=c["smiles"], formula=c["formula"], n_heavy=c["n_heavy"],
                                src=1, train_sid=-1) for c in coco])
    praw = np.concatenate([np.stack(list(st["raw"])), np.stack([c["raw"] for c in coco])])
    o = np.argsort(pool["mass"].to_numpy(), kind="mergesort")
    pool, praw = pool.iloc[o].reset_index(drop=True), praw[o]
    pdir = tmp / "pool"
    pdir.mkdir()
    pool.to_parquet(pdir / "pool_meta.parquet", index=False)
    np.save(pdir / "pool_fp.npy", np.packbits(praw[:, bits], axis=1))
    np.save(pdir / "fp_bits.npy", bits)
    np.save(pdir / "train_fp_sel.npy", np.packbits(np.stack(list(st["raw"]))[:, bits], axis=1))
    frs = [frag.fragments_for_smiles(s) for s in pool["smiles"]]
    np.save(pdir / "pool_frag_off.npy", np.concatenate([[0], np.cumsum([len(x) for x in frs])]).astype(np.int64))
    np.save(pdir / "pool_frag_mass.npy", np.concatenate(frs).astype(np.float64))
    st[["sid", "key", "inchikey14", "mass", "smiles"]].to_parquet(pdir / "train_structs.parquet", index=False)

    rows = []
    E_SPECS = [("[M+H]+", "positive", [20.0]), ("[M+H]+", "positive", [40.0]), ("[M+H]+", "positive", [60.0]),
               ("[M+H]+", "positive", [20.0, 40.0, 60.0]), ("[M-H]-", "negative", [40.0]), ("[2M+H]+", "positive", [20.0])]
    for r in st.itertuples():
        fr = frag.fragments_for_smiles(r.smiles)
        specs = []
        if "E" in r.libs:
            specs += [("enveda-180", "timsTOF", *s) for s in E_SPECS]
        if "M" in r.libs:
            specs += [("massbank", "QTOF", "[M+H]+", "positive", [30.0]), ("massbank", "QTOF", "[M+Na]+", "positive", None)]
        if "G" in r.libs:
            specs += [("gnps", "Orbitrap", "[M+H]+", "positive", None)]
        if "X" in r.libs:
            specs += [("enveda-180", "timsTOF", "[2M+H]+", "positive", [20.0])]
        for lib, instr, ad, mode, ce in specs:
            prec = chem.precursor_mz_from_mass(float(r.mass), ad)
            delta = chem.PROTON if mode == "positive" else -chem.PROTON
            mz, it = _ions(fr, delta, rng)
            mz = np.concatenate([mz + rng.normal(0, 4e-4, len(mz)), [prec, prec + 7.3]])   # пик > прекурсор+2 — уберёт чистка
            it = np.concatenate([it, [0.3, 0.2]])
            o = np.argsort(mz)
            rows.append(dict(inchikey14=r.inchikey14, ingest_lib=lib, instrument_type=instr, adduct=ad,
                             ionization_mode=mode, precursor_mz=prec * (1 + 1.5e-6), precursor_error_ppm=1.5,
                             collision_energy_ev=ce, collision_energy_orig_units="eV", base_peak_intensity=1e5,
                             num_peaks=len(mz), ms2_mzs=mz[o].tolist(),
                             ms2_normalized_intensities=(it[o] / it.max()).tolist()))
    df = pd.DataFrame(rows)
    schema = pa.schema([("inchikey14", pa.string()), ("ingest_lib", pa.string()), ("instrument_type", pa.string()),
                        ("adduct", pa.string()), ("ionization_mode", pa.string()), ("precursor_mz", pa.float64()),
                        ("precursor_error_ppm", pa.float64()), ("collision_energy_ev", pa.list_(pa.float64())),
                        ("collision_energy_orig_units", pa.string()), ("base_peak_intensity", pa.float64()),
                        ("num_peaks", pa.int64()), ("ms2_mzs", pa.list_(pa.float64())),
                        ("ms2_normalized_intensities", pa.list_(pa.float64()))])
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), tmp / "train.parquet",
                   row_group_size=len(df) // 3 + 1)
    split = pd.DataFrame({"sid": st["sid"], "key": st["key"], "fold": [_fold(s) for s in st["sid"]],
                          "split_holdout": st["sid"] == SPLIT_HOLD, "val_H": st["sid"] == VAL_H})
    split.to_parquet(tmp / "e1_split.parquet", index=False)
    (tmp / "excl.txt").write_text(f"{st.loc[PSEUDO, 'v14']}\n{st.loc[FAKE, 'v14']}\n")
    hdir = tmp / "H"
    hdir.mkdir()
    torch.manual_seed(0)
    fpnet.save_ckpt(hdir / "holdout_H.pt", fpnet.FPNet(len(bits), d=32, layers=1, heads=2), 1)
    (hdir / "holdout_H.json").write_text(json.dumps({"recipe": {"holdout_folds": [0], "exclude_keys": "keys.txt"}}))
    return dict(st=st, pool=pool, train=tmp / "train.parquet", pool_dir=pdir, split=tmp / "e1_split.parquet",
                excl=tmp / "excl.txt", bank=hdir / "holdout_H.pt", n_spectra=len(df), bits=bits, tmp=tmp)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e1sim")
    w = make_world(tmp)
    w["work"] = tmp / "work"
    sim.main(["prepare", "--train", str(w["train"]), "--pool", str(w["pool_dir"]), "--work", str(w["work"])])
    W = sim.World(str(w["work"]), verbose=False)
    W.set_eligible(10.0, 3)
    E = Engine(W.L, W.P, W.tfp, EngineCfg(generate=True), fpnet.ModelBank([str(w["bank"])], device="cpu"), verbose=False)
    w.update(W=W, E=E)
    return w


def _engine_ctx(world, raw=None):
    sim._G.update(W=world["W"], E=world["E"], raw=raw, rep_fix=True, rep_pos=sim.rep_positions(world["E"]))


def _task(world, sid, cls, seed=0, **kw):
    cfg = sim.SimCfg(**kw)
    W = world["W"]
    t = sim.make_task(W, sid, cls, np.random.default_rng(seed), cfg)
    t["tv14"] = sim.key_v14(W.st_smiles[sid])
    t["drop"] = (np.unique(np.concatenate([W.pids_of(t["key"]), W.pids_of(t["tv14"])])) if t["cls"] == 3
                 else np.zeros(0, np.int64))
    t["gid"] = 7
    return t


# ------------------------------------------------------------------------------------------------ перенос
def test_ports_engine_features_and_kernels():
    assert len(FEATURES) == 94 and engine.N_FEAT == 94 and len(set(FEATURES)) == 94
    from casmi.e1 import search
    q = np.array([50.0, 61.0, 77.0]); p = np.array([0.2, 0.3, 1.0])
    m, w = search.prep_query(q, p, 0.002, 256, 1.0, True)
    assert search.entropy_sim(m, w, m, w, 0.01, 20.0) == pytest.approx(1.0)
    assert search.hybrid_sim(m, w, m - 14.01565, w, 0.01, 20.0, 14.01565) == pytest.approx(1.0)


def _merge_original(pairs, mz_tol=0.005, max_peaks=None):
    """merge_spectra оригинала (casmi/spectra.py ahmedberatozer, MIT) — эталон для перенесённого spectra.merge_spectra."""
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    mz, it = mz[keep], it[keep]
    if max_peaks is not None and len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]; top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)


def test_merge_spectra_port_matches_original():
    rng = np.random.default_rng(3)
    for _ in range(20):
        pairs = [(np.sort(rng.uniform(50, 60, rng.integers(0, 30))), rng.random(30)) for _ in range(3)]
        pairs = [(m, i[:len(m)]) for m, i in pairs]
        for mp in (None, 7):
            a, b = e1spectra.merge_spectra(pairs, max_peaks=mp), _merge_original(pairs, max_peaks=mp)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ------------------------------------------------------------------------------------------------ prepare, вселенная
def test_prepare_links_and_cache(world):
    work = world["work"]
    for f in sim.POOL_FILES:
        assert (work / f).is_symlink()
    meta = pd.read_parquet(work / "spec_meta.parquet")
    assert len(meta) == world["n_spectra"] and (meta["sid"] >= 0).all()
    raw = sim.read_raw_peaks(str(world["train"]), np.arange(len(meta)), meta["precursor_mz"].to_numpy())
    t = pq.read_table(world["train"]).to_pandas()
    for r in (0, 5, len(meta) - 1):
        assert np.array_equal(raw[r][0], np.asarray(t["ms2_mzs"][r]))
        assert np.array_equal(raw[r][1], np.asarray(t["ms2_normalized_intensities"][r]))
    bad = meta["precursor_mz"].to_numpy().copy()
    bad[2] += 1.0
    with pytest.raises(AssertionError, match="не выровнен"):
        sim.read_raw_peaks(str(world["train"]), np.array([2]), bad)


def test_universe_shards_and_exclusions(world):
    W = world["W"]
    split = pd.read_parquet(world["split"])
    excl = sim.load_keys([world["excl"]])
    U, stats = sim.universe(W, sim.SimCfg(), split, [0], excl)
    want = {s for s in TRAIN if _fold(s) == 0 and s not in (SPLIT_HOLD, VAL_H, PSEUDO, 12)}   # 12 — только [2M+H]+
    assert set(U.tolist()) == want
    assert stats["split_holdout"] == 1 and stats["val"] == 1 and stats["excl_keys"] == 1 and stats["no_query_spectra"] == 1
    # шарды делят вселенную без пересечений; хэш шарда не совпадает с фолдами crc32 % 4
    parts = [sim.universe(W, sim.SimCfg(shard=k, n_shards=3), split, [0], excl)[0] for k in range(3)]
    assert sorted(np.concatenate(parts).tolist()) == sorted(U.tolist())
    keys = [f"K{i:013d}" for i in range(4000)]
    from casmi.fpnet import fold_of
    f0 = np.array(keys)[fold_of(keys) == 0]
    assert len(set(sim.shard_of(f0, 4).tolist())) == 4                     # crc32 с префиксом дал бы один шард
    assert len(set(rank.cv_fold_of(f0, 4).tolist())) == 4
    s0 = f0[sim.shard_of(f0, 4) == 0]
    assert len(set(rank.cv_fold_of(s0, 4).tolist())) == 4                  # и фолды CV независимы от шардов
    # без e1_split — фолд по fold_of(ключ); исключение по v14 (sid FAKE: ключ подменён) — при планировании
    tasks, skipped = sim.plan(W, U, sim.SimCfg(n_queries=100), excl)
    assert skipped["excl_v14"] == 1 and FAKE not in {t["sid"] for t in tasks}
    assert len({t["sid"] for t in tasks}) == len(tasks) == len(U) - 1
    assert all(t["tv14"] not in excl and t["key"] not in excl for t in tasks)
    assert [t["gid"] for t in tasks] == list(range(len(tasks)))


def test_plan_deterministic_and_weighted(world):
    W = world["W"]
    U = np.array(sorted(s for s in TRAIN if s not in (FAKE, 12)), np.int64)
    a, _ = sim.plan(W, U, sim.SimCfg(n_queries=5, seed=1), set())
    b, _ = sim.plan(W, U, sim.SimCfg(n_queries=5, seed=1), set())
    assert [t["sid"] for t in a] == [t["sid"] for t in b]
    assert all(np.array_equal(x["rows"], y["rows"]) for x, y in zip(a, b))
    npw = [sum(W.struct_np[t["sid"]] for t in sim.plan(W, U, sim.SimCfg(n_queries=3, seed=s, w_np=50.0), set())[0])
           for s in range(20)]
    nnp = [sum(W.struct_np[t["sid"]] for t in sim.plan(W, U, sim.SimCfg(n_queries=3, seed=s, w_np=0.02), set())[0])
           for s in range(20)]
    assert np.mean(npw) > np.mean(nnp) + 1.0


# ------------------------------------------------------------------------------------------------ маски по классам
def test_task_masks_by_class(world):
    W, L = world["W"], world["W"].L
    rows0 = W.group_rows(0)
    # класс 1, enveda: скрыты ровно запросы; остальные спектры структуры (другие CE, [2M+H]+, massbank) — на месте
    t = _task(world, 0, 1, p_enveda=1.0)
    assert t["mode"] == "enveda" and t["cls"] == 1 and t["exclude_sid"] == -1
    assert np.array_equal(t["hide"], np.sort(t["rows"])) and (L.lib[t["rows"]] == sim.ENVEDA).all()
    assert all(W.meta_adduct[r] in sim.TEST_ADDUCTS for r in t["rows"]) and 1 <= len(t["rows"]) <= 16
    assert t["n_rest"] == len(rows0) - len(t["rows"]) > 0
    # класс 1, np: скрыта вся выбранная библиотека структуры
    t = _task(world, 0, 1, p_enveda=0.0)
    assert t["mode"] == "np" and t["src_lib"] == build.LIB_IX["massbank"]
    assert np.array_equal(t["hide"], rows0[L.lib[rows0] == t["src_lib"]]) and t["cls"] == 1
    t = _task(world, 0, 1, p_enveda=0.0, np_class1="query")
    assert np.array_equal(t["hide"], np.sort(t["rows"]))
    # sid 3 (только enveda-180): все спектры с тестовым аддуктом — запросы, [2M+H]+ остаётся → класс 1 возможен
    t = _task(world, 3, 1, query_frac=1.0)
    assert t["cls"] == 1 and t["n_rest"] == 1 and W.meta_adduct[np.setdiff1d(W.group_rows(3), t["hide"])[0]] == "[2M+H]+"
    # sid 6 (massbank и gnps), np_class1 lib: скрыта одна библиотека, другая остаётся
    t = _task(world, 6, 1)
    assert t["mode"] == "np" and t["cls"] == 1 and set(L.lib[np.setdiff1d(W.group_rows(6), t["hide"])]) == \
        {build.LIB_IX["massbank"], build.LIB_IX["gnps"]} - {t["src_lib"]}
    # классы 2 и 3: скрыта вся группа ключа, exclude_sid = sid
    for cls in (2, 3):
        t = _task(world, 1, cls)
        assert t["cls"] == cls and np.array_equal(t["hide"], W.group_rows(1)) and t["exclude_sid"] == 1
    # класс 3: из пула уходят все строки ключа истинной (у салициловой кислоты — дубль)
    t = _task(world, 1, 3)
    assert len(t["drop"]) == 2 and set(W.P.key[t["drop"]]) == {W.st_key[1]}


def test_class1_fallback_when_nothing_remains(world, tmp_path):
    W = world["W"]
    cfg = sim.SimCfg(query_frac=1.0)
    old = W.elig.copy()
    try:                                            # все спектры sid 3 — кандидаты запроса и все выбраны
        W.elig[W.group_rows(3)] = True
        t = sim.make_task(W, 3, 1, np.random.default_rng(0), cfg)
        assert t["cls"] == 2 and t["cls_req"] == 1 and t["n_rest"] == 0 and t["exclude_sid"] == 3
    finally:
        W.elig[:] = old


# ------------------------------------------------------------------------------------------------ прогон и метки
def test_run_task_matches_engine_and_labels(world):
    W, E = world["W"], world["E"]
    _engine_ctx(world)
    P = W.P
    for sid, cls, kw in [(2, 1, dict(p_enveda=1.0)), (2, 2, {}), (7, 1, dict(p_enveda=0.0)), (0, 2, {})]:
        t = _task(world, sid, cls, **kw)
        res = sim.run_task(t)
        assert not res["err"], res["err"]
        spectra = [sim.spectrum(W, int(r), None) for r in t["rows"]]
        mask = np.zeros(len(W.L.sid), bool); mask[t["hide"]] = True
        target = float(np.median(W.meta_nm[t["rows"]]))
        rp = sim.patched_rep(W, E, t["hide"], sim.rep_positions(E), mask) if cls == 1 else None
        rep0 = E.rep
        if rp is not None:
            E.rep = rp
        C, X, _ = E.run(spectra, target, exclude=mask, exclude_sid=t["exclude_sid"])
        E.rep = rep0
        assert np.array_equal(res["X"], X) and list(res["ckey"]) == list(C.key)
        tp = set(np.flatnonzero(P.key == W.st_key[sid]).tolist())
        pos = np.flatnonzero(res["y"] > 0)
        assert len(pos) >= 1 and set(res["pid"][pos].tolist()) <= tp      # положительные — строки пула истинной
        if cls == 2:                                                       # спектров истинной в библиотеке нет
            assert (X[pos, COL["lib_max"]] == 0).all() and (X[pos, COL["lib_hit"]] == 0).all()
            assert all(a[0] != sid for a in E.analogs(spectra, target, mask, t["exclude_sid"]))
        if cls == 1 and t["mode"] == "enveda":
            assert X[pos, COL["lib_max"]].max() > 0                          # другие спектры структуры на месте
    assert res["X"].shape[1] == 94


def test_class3_drops_all_truth_rows_and_allows_generation(world):
    W, E = world["W"], world["E"]
    _engine_ctx(world)
    for sid in (1, 2):
        t = _task(world, sid, 3)
        res = sim.run_task(t)
        assert not res["err"], res["err"]
        assert not np.isin(res["pid"], t["drop"]).any()                     # ни истинной, ни её дубля среди кандидатов
        assert W.st_key[sid] not in [k for k, p in zip(res["ckey"], res["pid"]) if p >= 0]
        pos = np.flatnonzero(res["y"] > 0)
        assert (res["pid"][pos] < 0).all()                                   # истинная — только сгенерированной
        assert E.pool is W.P                                                 # пул восстановлен
    # DropPool с одной строкой без дублей = штатный drop_pid
    t = _task(world, 2, 3)
    assert len(t["drop"]) == 1
    spectra = [sim.spectrum(W, int(r), None) for r in t["rows"]]
    mask = np.zeros(len(W.L.sid), bool); mask[t["hide"]] = True
    target = float(np.median(W.meta_nm[t["rows"]]))
    a = E.run(spectra, target, exclude=mask, exclude_sid=2, drop_pid=int(t["drop"][0]))
    E.pool = sim.DropPool(W.P, t["drop"])
    try:
        b = E.run(spectra, target, exclude=mask, exclude_sid=2, drop_pid=-1)
    finally:
        E.pool = W.P
    assert np.array_equal(a[1], b[1]) and list(a[0].key) == list(b[0].key)


def test_generated_truth_is_positive(world):
    """2-метоксибензойная кислота (sid 2) без пула: генерация от аналога (O-метилирование салициловой) возвращает её."""
    W = world["W"]
    _engine_ctx(world)
    t = _task(world, 2, 3, p_enveda=1.0)
    res = sim.run_task(t)
    gen = res["pid"] < 0
    keys_gen = {k for k, g in zip(res["ckey"], gen) if g}
    if W.st_key[2] in keys_gen:
        i = [k for k in range(len(gen)) if gen[k] and res["ckey"][k] == W.st_key[2]]
        assert (res["y"][i] == 1).all() and res["X"][i[0], COL["is_gen"]] == 1
    else:
        pytest.skip(f"генерация не дала истинную (аналоги: {res['info']})")


def test_labels_v14_only_key_matches():
    smi = "C[C@H](N)C(=O)O"                 # стереохимия: v14 снимает её до канонизации
    tv = sim.key_v14(smi)
    assert tv == sim.key_v14("CC(N)C(=O)O")
    y = sim.labels_v14([tv, "OTHERKEYXXXXXX", "TRUTHPOOLKEYXX"], ["CC(N)C(=O)O", "CC(N)C(=O)O", "CCO"], "TRUTHPOOLKEYXX", tv)
    assert y.tolist() == [1, 0, 0]          # второй — чужой ключ (v14 не пересчитывается), третий — SMILES не истинной


def test_rep_fix(world):
    W, E = world["W"], world["E"]
    L = W.L
    pos = sim.rep_positions(E)
    reps = E.rep["idx"][np.isin(E.rep["idx"], W.rows_of_sid(0))]
    r = int(reps[(L.lib[reps] == sim.ENVEDA) & (L.mode[reps] > 0)][0])     # представитель (0, +, enveda-180)
    mask = np.zeros(len(L.sid), bool); mask[r] = True
    rp = sim.patched_rep(W, E, np.array([r]), pos, mask)
    new = rp["idx"][pos[r]]
    grp = W.rows_of_sid(0)
    grp = grp[(L.lib[grp] == L.lib[r]) & (L.mode[grp] > 0) & (grp != r)]
    assert new != r and new in grp and L.n_clean[new] == L.n_clean[grp].max()
    assert np.array_equal(np.delete(rp["idx"], pos[r]), np.delete(E.rep["idx"], pos[r]))
    assert np.array_equal(rp["mass"], E.rep["mass"])
    mask[grp] = True                                      # вся группа скрыта — заменять нечем
    rp2 = sim.patched_rep(W, E, np.concatenate([[r], grp]), pos, mask)
    assert rp2 is None or rp2["idx"][pos[r]] == r


# ------------------------------------------------------------------------------------------------ CLI шарда
def _run_cli(world, out, *extra):
    return sim.main(["run", "--work", str(world["work"]), "--out", str(out), "--train", str(world["train"]),
                     "--bank", str(world["bank"]), "--split", str(world["split"]), "--exclude-keys", str(world["excl"]),
                     "--n-queries", "6", "--class-mix", "1,1,1", "--flush-every", "4", "--log-every", "2",
                     "--check-pool-keys", "30", *extra])


def test_run_cli_shard_outputs(world, tmp_path):
    out = tmp_path / "out"
    _run_cli(world, out, "--workers", "1")
    s = json.loads((out / "sim_s0.json").read_text())
    assert s["planned"] == s["done"] == 6 and not s["errors"] and s["n_parts"] == 2
    assert s["universe"]["shard"] == 9 and set(s["skipped"]) <= {"excl_v14"}   # 0–7, 9 без 8 (фолд 1); FAKE — по v14
    assert s["universe"]["split_holdout"] == s["universe"]["val"] == s["universe"]["excl_keys"] == 1
    assert s["bank"][0]["holdout_folds"] == [0] and len(s["bank"][0]["sha256"]) == 64
    assert s["pool_key_check"]["key_ne_v14"] >= 1                          # подменённый ключ sid 5 виден в проверке
    assert s["peaks"] == "raw" and s["features"] == list(FEATURES)
    rows = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("rows_s0_p*.parquet"))])
    g = pd.read_parquet(out / "groups_s0.parquet")
    assert list(rows.columns) == sim.META_COLS + list(FEATURES) and len(rows) == s["n_rows"]
    assert set(rows["gid"]) == set(g["gid"]) and g["done"].all()
    n_pos = rows.groupby("gid")["label"].sum()
    assert (n_pos.reindex(g["gid"]).to_numpy() == g["n_pos"].to_numpy()).all()
    excl = sim.load_keys([world["excl"]])
    split = pd.read_parquet(world["split"])
    assert not set(g["key_v14"]) & excl and not set(g["key"]) & excl
    bad = set(split.loc[split["split_holdout"] | split["val_H"] | (split["fold"] != 0), "sid"])
    assert not set(g["sid"]) & bad
    for c, x in g.groupby("cls"):
        if c in (1, 2):
            assert (x["n_pos"] >= 1).all()
        else:
            gx = rows[rows["gid"].isin(x["gid"])]
            assert (gx.loc[gx["label"] > 0, "pid"] < 0).all()
    # тот же план fork-работниками — те же строки
    out2 = tmp_path / "out2"
    _run_cli(world, out2, "--workers", "2")
    r2 = pd.concat([pd.read_parquet(p) for p in sorted(out2.glob("rows_s0_p*.parquet"))])
    a = rows.sort_values(["gid", "pid", "ckey"]).reset_index(drop=True)
    b = r2.sort_values(["gid", "pid", "ckey"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


_RUN_TASK = sim.run_task


def _dying_task(task):
    """Работник с запросом gid 2 умирает (как при OOM / segfault в RDKit)."""
    if task["gid"] == 2:
        os._exit(1)
    return _RUN_TASK(task)


def test_run_cli_dead_worker_does_not_hang(world, tmp_path, monkeypatch):
    monkeypatch.setattr(sim, "run_task", _dying_task)
    out = tmp_path / "dead"
    _run_cli(world, out, "--workers", "2", "--task-timeout", "8")
    s = json.loads((out / "sim_s0.json").read_text())
    assert s["stalled"] and s["lost"] == 1 and s["done"] == 5
    g = pd.read_parquet(out / "groups_s0.parquet")
    assert g.loc[g["gid"] == 2, "err"].item() == "not run" and g["done"].sum() == 5


def test_run_cli_dry_run_and_bank_guard(world, tmp_path):
    out = tmp_path / "dry"
    s = sim.main(["run", "--work", str(world["work"]), "--out", str(out), "--split", str(world["split"]), "--dry-run",
                  "--n-queries", "50", "--n-shards", "2", "--shard", "1"])
    assert s == 0
    plan = pd.read_parquet(out / "plan_s1.parquet")
    assert (plan["gid"] // sim.GID_STRIDE == 1).all() and not plan["done"].any()
    bad = world["tmp"] / "Hbad"
    bad.mkdir(exist_ok=True)
    (bad / "holdout_H.pt").write_bytes(world["bank"].read_bytes())
    (bad / "holdout_H.json").write_text(json.dumps({"recipe": {"holdout_folds": [1]}}))
    with pytest.raises(AssertionError, match="фолдах симуляции"):
        sim.main(["run", "--work", str(world["work"]), "--out", str(out), "--bank", str(bad / "holdout_H.pt"), "--dry-run"])


# ------------------------------------------------------------------------------------------------ ранкер
def _synthetic_rows(tmp: Path, n_groups: int = 120, seed: int = 0):
    """Строки с сигналом в fz и lib_max: у истинной они выше в среднем (шард 0, две части)."""
    df, groups = _synthetic_frames(n_groups, seed)
    df.iloc[: len(df) // 2].to_parquet(tmp / "rows_s0_p000.parquet", index=False)
    df.iloc[len(df) // 2:].to_parquet(tmp / "rows_s0_p001.parquet", index=False)
    groups.to_parquet(tmp / "groups_s0.parquet", index=False)


def _synthetic_frames(n_groups: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows, groups = [], []
    for g in range(n_groups):
        n = int(rng.integers(5, 40))
        X = rng.normal(0, 1, (n, len(FEATURES))).astype(np.float32)
        y = np.zeros(n, np.int8)
        cls = int(rng.integers(1, 4))
        if cls < 3 or rng.random() < 0.3:
            t = int(rng.integers(n)); y[t] = 1
            X[t, COL["fz"]] += 1.5; X[t, COL["lib_max"]] += 1.0 if cls == 1 else 0.0
        keys = [f"K{g:05d}_{i:03d}" for i in range(n)]
        rows.append(pd.DataFrame(X, columns=list(FEATURES)).assign(gid=g, label=y, pid=np.arange(n), ckey=keys))
        groups.append(dict(gid=g, cls=cls, mode="enveda" if g % 2 else "np", key=f"S{g:06d}", done=True, n_pos=int(y.sum())))
    return pd.concat(rows)[sim.META_COLS + list(FEATURES)], pd.DataFrame(groups)


def test_group_metrics_dedup_like_notebook():
    gid = np.array([0, 0, 0, 0, 1, 1])
    ckey = np.array(["A", "A", "B", "T", "X", "Y"], object)
    y = np.array([0, 0, 0, 1, 0, 0], np.int8)
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    M = rank.group_metrics(s, y, gid, ckey)
    assert M.loc[0, "rank"] == 3 and M.loc[0, "rr"] == pytest.approx(1 / 3) and M.loc[1, "rr"] == 0.0


def test_ranker_train_pickle_notebook_interface(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    _synthetic_rows(tmp_path)
    out = tmp_path / "rk" / "ranker_e1lite.pkl"
    rank.main(["train", "--rows", str(tmp_path / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "groups_s*.parquet"),
               "--out", str(out), "--rounds", "20", "--seeds", "0", "1", "--folds", "3", "--threads", "2",
               "--params", '{"min_data_in_leaf": 5, "num_leaves": 7}', "--oof", str(tmp_path / "oof.parquet")])
    rep = json.loads(Path(str(out) + ".json").read_text())
    assert rep["cv"]["all"]["n"] == 120 and rep["cv"]["all"]["mrr"] > 0.3
    assert {"cls=1", "cls=2", "cls=3", "mode=np", "mode=enveda"} <= set(rep["cv"])
    assert rep["baselines"]["fz"]["all"]["mrr"] > 0.2
    with open(out, "rb") as f:
        RK = pickle.load(f)
    assert RK["features"] == list(FEATURES) and len(RK["boosters"]) == 2 and RK["kind"] == "e1lite"
    assert RK["lightgbm"] == lgb.__version__
    # яч. 18 / 20 E006 (E1-lite): C, X, info = E.run(...); score = rank_score(X, list(FEATURES))
    X = np.random.default_rng(1).normal(0, 1, (9, len(FEATURES))).astype(np.float32)
    sc = rank.notebook_rank_score(RK, X, list(FEATURES))
    rb_pred = np.mean([lgb.Booster(model_str=s).predict(X) for s in RK["boosters"]], 0)
    assert np.allclose(sc, rb_pred)
    with pytest.raises(AssertionError, match="zero-filled"):
        rank.notebook_rank_score(RK, X[:, :90], list(FEATURES)[:90])
    assert rank.check(type("A", (), {"ranker": str(out)})())["n_boosters"] == 2


def test_ranker_on_simulated_rows(world, tmp_path):
    """Сквозной путь: шард симуляции → train ранкера → check."""
    pytest.importorskip("lightgbm")
    out = tmp_path / "sim"
    _run_cli(world, out, "--workers", "1", "--n-queries", "8")
    rk = tmp_path / "rk.pkl"
    rank.main(["train", "--rows", str(out / "rows_s*_p*.parquet"), "--groups", str(out / "groups_s*.parquet"),
               "--out", str(rk), "--rounds", "5", "--seeds", "0", "--folds", "1",
               "--params", '{"min_data_in_leaf": 1, "num_leaves": 4}'])
    assert rank.main(["check", str(rk)]) == 0


# ------------------------------------------------------------------------------- гиперпараметры ранкера и перебор
def _train(tmp: Path, out: Path, *extra: str) -> dict:
    rank.main(["train", "--rows", str(tmp / "rows_s*_p*.parquet"), "--groups", str(tmp / "groups_s*.parquet"),
               "--out", str(out), "--threads", "2", *extra])
    return json.loads(Path(str(out) + ".json").read_text())


def _tree_params(model_str: str) -> dict:
    """Раздел parameters строки модели LightGBM: [ключ: значение]."""
    sec = model_str.split("\nparameters:\n", 1)[1].split("\nend of parameters", 1)[0]
    return dict(ln.strip("[]").split(": ", 1) for ln in sec.splitlines() if ln.startswith("[") and ": " in ln)


def test_make_params_overrides_and_defaults():
    from casmi.e1.ranker import DEFAULT_PARAMS

    assert rank.make_params(3) == dict(DEFAULT_PARAMS, num_threads=3)          # без переопределений — как раньше
    assert rank.make_params(3, None, num_leaves=None, learning_rate=None) == dict(DEFAULT_PARAMS, num_threads=3)
    p = rank.make_params(2, '{"lambda_l2": 2.5}', num_leaves=7, min_data_in_leaf=5, learning_rate=0.1, max_depth=4)
    assert (p["num_leaves"], p["min_data_in_leaf"], p["learning_rate"], p["max_depth"], p["lambda_l2"]) == (7, 5, 0.1, 4, 2.5)
    assert {k: v for k, v in p.items() if k not in ("num_leaves", "min_data_in_leaf", "learning_rate", "max_depth",
                                                    "lambda_l2", "num_threads")} == \
        {k: v for k, v in DEFAULT_PARAMS.items() if k not in ("num_leaves", "min_data_in_leaf", "learning_rate",
                                                              "max_depth", "lambda_l2", "num_threads")}
    assert rank.make_params(2, '{"num_leaves": 7}', num_leaves=7)["num_leaves"] == 7      # совпадает — можно
    with pytest.raises(ValueError, match="num_leaves"):
        rank.make_params(2, '{"num_leaves": 15}', num_leaves=7)
    with pytest.raises(ValueError, match="неизвестный"):
        rank.make_params(2, None, bagging_fraction=0.5)
    # CLI train: флаги → те же ключи; без флагов — прежний params_for (DEFAULT_PARAMS + потоки + --params)
    base = ["train", "--rows", "r", "--groups", "g", "--out", "o", "--threads", "2"]
    a = rank.build_parser().parse_args(base)
    assert rank.params_for(a) == dict(DEFAULT_PARAMS, num_threads=2)
    a = rank.build_parser().parse_args(base + ["--num-leaves", "127", "--min-data-in-leaf", "200", "--learning-rate",
                                               "0.05", "--params", '{"feature_fraction": 0.5}'])
    assert rank.params_for(a) == dict(DEFAULT_PARAMS, num_threads=2, num_leaves=127, min_data_in_leaf=200,
                                      learning_rate=0.05, feature_fraction=0.5)


def test_ranker_train_overrides_reach_boosters(tmp_path):
    pytest.importorskip("lightgbm")
    _synthetic_rows(tmp_path)
    rep = _train(tmp_path, tmp_path / "a.pkl", "--rounds", "6", "--seeds", "0", "--folds", "1", "--num-leaves", "5",
                 "--min-data-in-leaf", "7", "--learning-rate", "0.2", "--max-depth", "3")
    with open(tmp_path / "a.pkl", "rb") as f:
        RK = pickle.load(f)
    assert (RK["params"]["num_leaves"], RK["params"]["min_data_in_leaf"], RK["params"]["learning_rate"],
            RK["params"]["max_depth"]) == (5, 7, 0.2, 3) and rep["params"] == RK["params"]
    tp = _tree_params(RK["boosters"][0])
    assert (tp["num_leaves"], tp["min_data_in_leaf"], tp["learning_rate"], tp["max_depth"]) == ("5", "7", "0.2", "3")
    leaves = [int(ln.split("=")[1]) for ln in RK["boosters"][0].splitlines() if ln.startswith("num_leaves=")]
    assert leaves and max(leaves) <= 5
    # без флагов — параметры по умолчанию (63 листа, min_data_in_leaf 40, темп 0.03)
    _train(tmp_path, tmp_path / "b.pkl", "--rounds", "2", "--seeds", "0", "--folds", "1")
    with open(tmp_path / "b.pkl", "rb") as f:
        RK = pickle.load(f)
    assert RK["params"] == rank.make_params(2) and (RK["params"]["num_leaves"], RK["params"]["min_data_in_leaf"],
                                                    RK["params"]["learning_rate"]) == (63, 40, 0.03)
    with pytest.raises(ValueError, match="num_leaves"):
        _train(tmp_path, tmp_path / "c.pkl", "--rounds", "2", "--folds", "1", "--num-leaves", "5", "--params",
               '{"num_leaves": 9}')


def test_fit_booster_matches_rankerbag_and_checkpoints():
    pytest.importorskip("lightgbm")
    from casmi.e1.ranker import RankerBag

    df, _ = _synthetic_frames(60, seed=3)
    X, y, g = df[list(FEATURES)].to_numpy(np.float32), df["label"].to_numpy(np.int8), df["gid"].to_numpy()
    params = rank.make_params(1, None, num_leaves=7, min_data_in_leaf=5, learning_rate=0.1)
    b = rank.fit_booster(X, y, g, params, 30, seed=2)
    ref = RankerBag(FEATURES, params, 30).fit_one(X, y, g, None, seed=2)
    assert b.model_to_string() == ref.model_to_string()                     # ровно RankerBag.fit_one
    pts = rank.predict_checkpoints(b, X, [12, 5, 30, 40], threads=1)
    assert sorted(pts) == [5, 12, 30, 40]
    for r in (5, 12, 30):
        assert np.allclose(pts[r], b.predict(X, num_iteration=r), atol=1e-10)
    assert np.allclose(pts[40], b.predict(X), atol=1e-10)                    # деревьев меньше точки — скор после всех
    b10 = rank.fit_booster(X, y, g, params, 10, seed=2)                      # первые 10 деревьев от числа раундов не зависят
    assert np.allclose(rank.predict_checkpoints(b, X, [10])[10], b10.predict(X), atol=1e-10)
    with pytest.raises(rank.Overtime):
        rank.fit_booster(X, y, g, params, 30, seed=2, deadline=0.0)


def test_sweep_grid_order_and_plan():
    g = rank.build_grid(rank.SWEEP_LEAVES, rank.SWEEP_MIN_DATA, rank.SWEEP_LR_ROUNDS)
    assert len(g) == 12 and len({c.name for c in g}) == 12
    assert {(c.rounds, c.extra) for c in g if c.learning_rate == 0.05} == {((500, 1000, 1500), ())}
    assert {(c.rounds, c.extra) for c in g if c.learning_rate == 0.03} == {((1000, 2000), (3000,))}
    assert rank.Config(63, 50, 0.03, (1000, 2000), (3000,)).extended() == rank.Config(63, 50, 0.03, (1000, 2000, 3000))
    assert rank.Config(63, 50, 0.03, (1000, 2000), (3000,)).extended().name == "nl63_md50_lr0.03"
    assert rank.checkpoints(g[0], 500) == [500, 1000, 1500]
    assert rank.checkpoints(g[-1], 500) == [500, 1000, 1500, 2000]                 # без расширения — без 3000
    assert rank.checkpoints(g[-1].extended(), 500) == [500, 1000, 1500, 2000, 2500, 3000]
    assert rank.parse_lr_rounds(["0.03:2000,1000+3000,2500"]) == [(0.03, (1000, 2000), (2500, 3000))]
    with pytest.raises(ValueError, match="max-configs"):
        rank.build_grid((15, 31, 63, 127), (50, 200), rank.SWEEP_LR_ROUNDS)
    for bad in (["0.05"], ["x:500"], ["0.05:"], ["0.05:500", "0.05:1000"], ["0:500"], ["0.03:1000+500"],
                ["0.03:1000+x"], ["0.03:+1000"]):
        with pytest.raises(ValueError):
            rank.parse_lr_rounds(bad)
    with pytest.raises(ValueError, match="фаза 1"):                             # '+' у самого быстрого темпа
        rank.build_grid((31,), (50,), ["0.05:500+1000", "0.03:1000"])
    p1, p2 = rank.split_phases(g)
    assert {c.learning_rate for c in p1} == {0.05} and len(p1) == len(p2) == 6
    o = rank.phase2_order(p2, {(127, 50): 0.95, (31, 200): 0.97, (63, 50): 0.96})
    assert [(c.num_leaves, c.min_data_in_leaf) for c in o[:3]] == [(31, 200), (63, 50), (127, 50)]
    assert [(c.num_leaves, c.min_data_in_leaf) for c in o[3:]] == [(31, 50), (63, 200), (127, 200)]   # без скора — по сложности
    # '+3000' — только у лучшего по фазе 1 (num_leaves, min_data_in_leaf); равный скор — меньшие; без скоров — никому
    p2x, ext = rank.extend_phase2(p2, {(127, 50): 0.95, (31, 200): 0.97, (63, 50): 0.96})
    assert ext == ["nl31_md200_lr0.03"] and [c.rounds for c in p2x if c.name in ext] == [(1000, 2000, 3000)]
    assert all(c.rounds == (1000, 2000) for c in p2x if c.name not in ext) and [c.name for c in p2x] == [c.name for c in p2]
    assert rank.extend_phase2(p2, {(127, 50): 0.9, (63, 200): 0.9})[1] == ["nl63_md200_lr0.03"]
    assert rank.extend_phase2(p2, {})[1] == [] and rank.extend_phase2(p2, {(31, 50): 1.0}, top=0)[1] == []
    assert len(rank.extend_phase2(p2, {(31, 50): 0.9, (63, 50): 0.8, (127, 50): 0.7}, top=2)[1]) == 2
    # вся сетка по умолчанию с худшим финалом (127 листьев × 3000 раундов × 4 сида) — в пределах 9 ч; прежняя
    # сетка 0.03: 1000/2000/3000 у всех — нет
    plan = rank.sweep_plan(g, 1.145, 1.527, curve_step=500, budget_h=8.25, start_h=0.05)
    assert plan["total_h"] <= 9.0 and plan["extended_worst"] == ["nl127_md50_lr0.03"]
    assert plan["configs"][6]["config"] == "nl127_md50_lr0.03" and plan["configs"][6]["max_rounds"] == 3000
    assert plan["n_fit"] >= 11 and plan["fit_total_h"] <= 8.25
    g_old = rank.build_grid(rank.SWEEP_LEAVES, rank.SWEEP_MIN_DATA, ("0.05:500,1000,1500", "0.03:1000,2000,3000"))
    assert rank.sweep_plan(g_old, 1.145, 1.527, curve_step=500)["total_h"] > 9.0
    # оценка по логу casmi-e1rank: 500 раундов 63 листьев на фолде 1.145 млн строк ≈ 130 с
    assert 500 * rank.RATE_S_PER_ROUND_MROW * 1.145 * rank.leaves_factor(63) == pytest.approx(130, rel=0.02)


def _cand(nl, md, r, rr):
    return dict(config=f"nl{nl}_md{md}", num_leaves=nl, min_data_in_leaf=md, rounds=r, sel_mrr=float(np.mean(rr)), rr=rr)


def test_select_tie_tol_floor_and_one_se_opt_in():
    n = 1000
    base = np.full(n, 0.9)
    near = base.copy(); near[:3] = 0.8                                         # −0.0003
    far = base.copy(); far[:100] = 0.8                                         # −0.01
    noisy = base + np.where(np.arange(n) % 2, 0.3, -0.306)                    # −0.003, SE ≈ 0.0095
    best, simple, worse = _cand(127, 50, 1500, base), _cand(31, 50, 500, near), _cand(63, 200, 500, far)
    ch, info = rank.select([best, simple, worse])                             # по умолчанию tie_tol 0.0005, без SE
    assert ch is simple and [i["tie"] for i in info] == [True, True, False] and info[0]["best"] and info[1]["chosen"]
    ch, _ = rank.select([best, simple, worse], tie_tol=0.0001)                # 0.0003 > 0.0001 — не ничья
    assert ch is best
    wide = _cand(31, 200, 500, noisy)
    ch, info = rank.select([best, wide])                                       # отставание 0.003 при SE 0.0095: не ничья
    assert ch is best and info[1]["se"] > 0.003 and not info[1]["tie"]
    ch, info = rank.select([best, wide], tie_tol=0.0001, tie_se=True)         # правило одной SE — только по флагу
    assert ch is wide and info[1]["tie"]
    # пол: лучшая выше текущего ранкера — ничья ниже него не берётся; лучшая не выше — пол не действует
    ch, info = rank.select([best, simple, worse], floor=0.8998)
    assert ch is best and info[1]["below_floor"] and not info[1]["tie"] and not info[0]["below_floor"]
    ch, info = rank.select([best, simple, worse], floor=0.8996)
    assert ch is simple and not info[1]["below_floor"]
    ch, info = rank.select([best, simple], floor=0.95)
    assert ch is simple and not any(i["below_floor"] for i in info)
    eq = _cand(63, 200, 1000, base)                                            # ничья по скору: меньше листьев всего
    assert rank.select([best, eq], tie_tol=0.0)[0] is eq


def test_select_heldout_scores_choice_on_unused_fold():
    """Выбор вне фолда, оценка на фолде: B в целом лучше A только за счёт фолда 0 — на фолде 0 (выбор по 1, 2) берётся A,
    на фолдах 1, 2 — B; оценка ниже смещённой выбором (оптимизм)."""
    fold = np.repeat([0, 1, 2], 100)
    a = np.full(300, 0.9)
    b = np.where(fold == 0, 1.0, 0.86)
    A, B = _cand(31, 50, 500, a), _cand(127, 50, 1500, b)
    assert rank.select([A, B])[0] is B                                         # в выборке: 0.9067 против 0.9
    ho = rank.select_heldout([A, B], fold, ref_rr=np.full(300, 0.88))
    assert [(h["fold"], h["index"], h["config"], h["rounds"], h["n"]) for h in ho] == [
        (0, 0, "nl31_md50", 500, 100), (1, 1, "nl127_md50", 1500, 100), (2, 1, "nl127_md50", 1500, 100)]
    assert [h["mrr"] for h in ho] == pytest.approx([0.9, 0.86, 0.86]) and all(h["ref_mrr"] == pytest.approx(0.88) for h in ho)
    assert np.average([h["mrr"] for h in ho], weights=[h["n"] for h in ho]) < B["sel_mrr"] - 0.03
    one = rank.select_heldout([A, B], np.zeros(300, int))                      # вне фолда групп нет: выбор по всем, без оценки
    assert len(one) == 1 and one[0]["index"] == 1 and one[0]["mrr"] is None


def test_sweep_end_to_end_matches_train_cv(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    _synthetic_rows(tmp_path)
    ref = _train(tmp_path, tmp_path / "ref.pkl", "--rounds", "10", "--seeds", "0", "--folds", "3", "--num-leaves", "7",
                 "--min-data-in-leaf", "5", "--learning-rate", "0.1", "--oof", str(tmp_path / "ref_oof.parquet"))
    out = tmp_path / "sw" / "ranker_e1lite_v2.pkl"
    rep = tmp_path / "sw" / "sweep.json"
    rank.main(["sweep", "--rows", str(tmp_path / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "groups_s*.parquet"),
               "--out", str(out), "--report", str(rep), "--oof", str(tmp_path / "sw" / "oof.parquet"),
               "--ref-oof", str(tmp_path / "ref_oof.parquet"), "--leaves", "3", "7", "--min-data", "5", "20",
               "--lr-rounds", "0.2:5,10", "0.1:10,20+30", "--folds", "3", "--curve-step", "5", "--seeds", "0", "1",
               "--threads", "2", "--select-cls", "1", "2", "--select-mode", "np"])
    R = json.loads(rep.read_text())
    assert R["grid"] == ["nl3_md5_lr0.2", "nl3_md20_lr0.2", "nl7_md5_lr0.2", "nl7_md20_lr0.2", "nl3_md5_lr0.1",
                         "nl3_md20_lr0.1", "nl7_md5_lr0.1", "nl7_md20_lr0.1"]
    assert R["order"][:4] == R["grid"][:4] and sorted(R["order"]) == sorted(R["grid"])   # фаза 1 — быстрый темп
    assert all(c["status"] == "ok" for c in R["configs"].values())
    G = pd.read_parquet(tmp_path / "groups_s0.parquet")
    assert R["select"]["n"] == int((G["cls"].isin([1, 2]) & (G["mode"] == "np")).sum()) > 0
    # CV перебора на точке = CV train с теми же параметрами и раундами (те же фолды, сид, Dataset)
    pt = R["configs"]["nl7_md5_lr0.1"]["points"]["10"]
    for k in ("all", "cls=1", "cls=2", "cls=3", "mode=np", "mode=enveda"):
        assert pt[k]["mrr"] == pytest.approx(ref["cv"][k]["mrr"], abs=1e-12), k
    assert R["ref"]["cv"]["sel"]["mrr"] == pytest.approx(pt["sel"]["mrr"], abs=1e-12)
    # '+30' — только у конфига темпа 0.1 с лучшими по фазе 1 (num_leaves, min_data_in_leaf); он первый в фазе 2
    s1 = {n: max(R["configs"][n]["points"][r]["sel"]["mrr"] for r in ("5", "10")) for n in R["grid"][:4]}
    top = max(s1, key=lambda n: (s1[n], -int(n.split("_")[0][2:]), -int(n.split("_")[1][2:])))
    assert R["extended"] == [top.replace("lr0.2", "lr0.1")] and R["order"][4] == R["extended"][0]
    for name, c in R["configs"].items():                                     # точки: сетка + кривая через 5
        assert sorted(map(int, c["points"])) == ([5, 10] if name.endswith("0.2") else
                                                 [5, 10, 15, 20, 25, 30] if name in R["extended"] else [5, 10, 15, 20])
        assert all(f["trees"] <= max(map(int, c["points"])) for f in c["folds"])
        assert all(f["fold_s"] >= f["fit_s"] for f in c["folds"])          # замер темпа — фолд целиком
    assert R["configs"][R["extended"][0]]["rounds_grid"] == [10, 20, 30]
    tab = pd.read_csv(rep.with_suffix(".csv"))
    assert len(tab) == 4 * 2 + 3 * 4 + 6 and tab["in_grid"].sum() == 17 and tab["chosen"].sum() == 1
    assert tab["best"].sum() == 1
    assert {"sel_mrr", "all_mrr", "all_rec60", "cls=1_mrr", "cls=3_mrr", "mode=np_mrr", "cv_min"} <= set(tab.columns)
    ch = R["chosen"]
    assert sum(i["chosen"] for i in R["selection"]) == 1 and len(R["selection"]) == 17
    row = tab[tab["chosen"]].iloc[0]
    assert (row["config"], int(row["rounds"])) == (ch["config"], ch["rounds"])
    best = max(i["sel_mrr"] for i in R["selection"])
    assert ch["sel"]["mrr"] >= best - rank.SWEEP_TIE_TOL - 1e-12 and ch["selection_biased"] is True
    assert R["best"]["sel"]["mrr"] == pytest.approx(best) and R["best"]["retrain"].startswith("train --num-leaves ")
    assert tab[tab["best"]].iloc[0]["config"] == R["best"]["config"]
    ref_sel = R["ref"]["cv"]["sel"]["mrr"]
    if best > ref_sel:                                                        # пол: выбор не ниже текущего ранкера
        assert ch["sel"]["mrr"] >= ref_sel
    assert R["ref"]["chosen_below_ref"] == (ch["sel"]["mrr"] < ref_sel) and R["ref"]["floor_applied"] == (best > ref_sel)
    assert R["ref"]["chosen_minus_ref_sel"] == pytest.approx(ch["sel"]["mrr"] - ref_sel, abs=1e-12)
    # без смещения выбора: выбор вне фолда, оценка на фолде; sel heldout — среднее по фолдам с весом групп
    H = R["heldout"]
    assert H["cv"]["all"]["n"] == 120 and H["cv"]["sel"]["n"] == R["select"]["n"] and len(H["per_fold"]) == 3
    assert H["cv"]["sel"]["mrr"] == pytest.approx(np.average([h["mrr"] for h in H["per_fold"]],
                                                             weights=[h["n"] for h in H["per_fold"]]), abs=1e-12)
    assert H["optimism_sel"] == pytest.approx(ch["sel"]["mrr"] - H["cv"]["sel"]["mrr"], abs=1e-12)
    assert H["minus_ref_sel"] == pytest.approx(H["cv"]["sel"]["mrr"] - ref_sel, abs=1e-12)
    assert R["ref"]["heldout_minus_ref_sel"] == H["minus_ref_sel"]
    # финал: формат ranker_e1lite.pkl (--e1-own), выбранный конфиг, 2 сида
    with open(out, "rb") as f:
        RK = pickle.load(f)
    assert RK["kind"] == "e1lite" and RK["features"] == list(FEATURES) and len(RK["boosters"]) == 2
    assert RK["seeds"] == [0, 1] and RK["rounds"] == ch["rounds"] and RK["lightgbm"] == lgb.__version__
    assert {k: RK["params"][k] for k in ("num_leaves", "min_data_in_leaf", "learning_rate")} == ch["params"]
    assert RK["cv"]["all"]["mrr"] == pytest.approx(ch["all"]["mrr"]) and RK["sweep"]["chosen"] == ch["config"]
    assert RK["sweep"]["cv_selection_biased"] is True and "смещ" in RK["sweep"]["cv_note"]
    assert RK["sweep"]["heldout"]["sel"]["mrr"] == pytest.approx(H["cv"]["sel"]["mrr"])
    assert RK["sweep"]["best"]["config"] == R["best"]["config"] and RK["sweep"]["extended"] == R["extended"]
    assert RK["sweep"]["chosen_below_ref"] == R["ref"]["chosen_below_ref"]
    assert all(isinstance(b, str) for b in RK["boosters"])
    assert _tree_params(RK["boosters"][0])["num_leaves"] == str(ch["params"]["num_leaves"])
    X = np.random.default_rng(1).normal(0, 1, (9, len(FEATURES))).astype(np.float32)
    assert np.isfinite(rank.notebook_rank_score(RK, X, list(FEATURES))).all()
    assert rank.check(type("A", (), {"ranker": str(out)})())["n_boosters"] == 2
    fin = json.loads(Path(str(out) + ".json").read_text())
    assert fin["sweep"]["chosen"] == ch["config"] and fin["baselines"]["fz"]["all"]["n"] == 120
    assert fin["cv_selection_biased"] is True and fin["cv_heldout"]["sel"]["mrr"] == pytest.approx(H["cv"]["sel"]["mrr"])
    assert len(pd.read_parquet(tmp_path / "sw" / "oof.parquet")) == R["n_rows"]


def test_sweep_budget_skips_and_rejects_swept_params(tmp_path):
    pytest.importorskip("lightgbm")
    _synthetic_rows(tmp_path)
    base = ["sweep", "--rows", str(tmp_path / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "groups_s*.parquet"),
            "--out", str(tmp_path / "x.pkl"), "--leaves", "3", "--min-data", "5", "--lr-rounds", "0.2:5", "0.1:10",
            "--folds", "3", "--threads", "1"]
    with pytest.raises(SystemExit, match="бюджет"):
        rank.main(base + ["--budget-hours", "0.001", "--hard-hours", "0.01"])
    R = json.loads((tmp_path / "x.pkl.sweep.json").read_text())
    assert R["status"] == "no_configs" and {c["status"] for c in R["configs"].values()} == {"skipped_budget"}
    assert not (tmp_path / "x.pkl").exists()
    with pytest.raises(ValueError, match="перебираемые"):
        rank.main(base + ["--params", '{"num_leaves": 9}'])
    with pytest.raises(ValueError, match="hard-hours"):
        rank.main(base + ["--budget-hours", "2", "--hard-hours", "1"])
    rank.main(base + ["--no-final", "--report", str(tmp_path / "nf.json")])            # только перебор
    R = json.loads((tmp_path / "nf.json").read_text())
    assert R["chosen"]["config"] in R["grid"] and "final" not in R and not (tmp_path / "x.pkl").exists()


# ------------------------------------------------------------------------------------------------ сборщик кернелов
def _load_builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("prepare_kaggle_e1sim", ROOT / "scripts" / "prepare_kaggle_e1sim.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_prepare_kaggle_e1sim_kernels(tmp_path):
    m = _load_builder()
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1", "p2"], "metric_key": ["AAAAAAAAAAAAAA", None]}).to_csv(ans, index=False)
    m.main(["--user", "kratosyan", "--root", str(tmp_path), "--shards", "3", "--n-queries", "100", "--answers", str(ans),
            "--ranker"])
    for k in range(3):
        d = tmp_path / f"casmi-e1sim-s{k}"
        meta = json.loads((d / "kernel-metadata.json").read_text())
        run = (d / "run.py").read_text()
        compile(run, "run.py", "exec")
        assert meta["id"] == f"kratosyan/casmi-e1sim-s{k}" and meta["enable_gpu"] is False
        assert meta["docker_image"] == m.GOOD_IMAGE and meta["enable_internet"] is False
        assert "kratosyan/casmi-e1fpnet-code" in meta["dataset_sources"]
        assert "ahmedberatozer/casmi26-v2-pool" in meta["dataset_sources"]
        assert "kratosyan/casmi-e1fpnet-hs0" in meta["kernel_sources"]
        assert not any(x in json.dumps(meta) for x in ("v3-models", "v4b-models", "fpnet-full1"))
        assert f"SHARD = {k}\n" in run and "N_SHARDS = 3\n" in run and "'AAAAAAAAAAAAAA'" in run
    rk = json.loads((tmp_path / "casmi-e1rank" / "kernel-metadata.json").read_text())
    assert rk["kernel_sources"] == [f"kratosyan/casmi-e1sim-s{k}" for k in range(3)] and rk["enable_gpu"] is False
    compile((tmp_path / "casmi-e1rank" / "run.py").read_text(), "run.py", "exec")


def test_prepare_kaggle_e1sim_sweep_kernel(tmp_path, capsys):
    m = _load_builder()
    m.main(["--user", "kratosyan", "--root", str(tmp_path), "--shards", "6", "--ranker-sweep"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["casmi-e1rank-sweep"]          # только перебор, без шардов
    d = tmp_path / "casmi-e1rank-sweep"
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == "kratosyan/casmi-e1rank-sweep" and meta["enable_gpu"] is False and not meta["enable_internet"]
    assert meta["kernel_sources"] == [f"kratosyan/casmi-e1sim-s{k}" for k in range(6)] + ["kratosyan/casmi-e1rank"]
    assert meta["dataset_sources"] == ["kratosyan/casmi-e1fpnet-code"] and meta["competition_sources"] == []
    assert meta["docker_image"] == m.GOOD_IMAGE
    run = (d / "run.py").read_text()
    ns = {}
    exec(compile(run.split("\nINPUT = ", 1)[0], "run.py", "exec"), ns)                  # константы шапки
    assert ns["RANK_SRC"] == (ROOT / "src" / "casmi" / "e1" / "rank.py").read_text(encoding="utf-8")
    assert ns["N_SHARDS"] == 6 and ns["SWEEP_ARGS"] == [] and ns["OUT_NAME"] == "ranker_e1lite_v2.pkl"
    out = capsys.readouterr().out
    assert "конфигов 12" in out and "nl127_md200_lr0.03" in out and "ВНИМАНИЕ" not in out    # сетка ≤ 9 ч
    # в E006 — через --e1-rank-kernel (только второй слаг --e1-own оставил бы имя ranker_e1lite.pkl)
    assert "E006: --e1-own --e1-rank-kernel casmi-e1rank-sweep  (" in out
    m.main(["--user", "kratosyan", "--root", str(tmp_path), "--shards", "6", "--ranker-sweep", "--sweep-args",
            "--lr-rounds 0.05:500,1000,1500 0.03:1000,2000,3000"])                       # прежняя сетка — > 9 ч
    assert "ВНИМАНИЕ: вся сетка по оценке" in capsys.readouterr().out
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "2", "--ranker-sweep", "--sweep-ref-kernel", "",
            "--sweep-out-name", "ranker_e1lite.pkl", "--sweep-args", "--leaves 31 63 --budget-hours 6 --hard-hours 7"])
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/casmi-e1sim-s0", "u/casmi-e1sim-s1"]
    assert "OUT_NAME = 'ranker_e1lite.pkl'" in (d / "run.py").read_text()
    assert "E006: --e1-own --e1-rank-kernel casmi-e1rank-sweep ranker_e1lite.pkl" in capsys.readouterr().out
    for bad in (["--sweep-args", "--rows x"], ["--sweep-out-name", "a/b.pkl"], ["--sweep-args", "--hard-hours 9.5"],
                ["--sweep-args", "--leaves 7 15 31 63 127"], ["--ranker"]):
        with pytest.raises((SystemExit, ValueError)):
            m.main(["--user", "u", "--root", str(tmp_path), "--shards", "2", "--ranker-sweep", *bad])


def test_sweep_kernel_runs_locally(tmp_path):
    """run.py перебора на поддельном /kaggle/input: код датасета со старым rank.py (заглушка — должен подмениться
    встроенным), два шарда строк, выход текущего ранкера (OOF-ориентир)."""
    pytest.importorskip("lightgbm")
    m = _load_builder()
    inp = tmp_path / "input"
    pkg = inp / "code" / "casmi"
    (pkg / "e1").mkdir(parents=True)
    for f in ("__init__.py", "fpnet.py"):
        (pkg / f).symlink_to(ROOT / "src" / "casmi" / f)
    for f in (ROOT / "src" / "casmi" / "e1").iterdir():
        if f.name not in ("rank.py", "__pycache__"):
            (pkg / "e1" / f.name).symlink_to(f)
    (pkg / "e1" / "rank.py").write_text("raise SystemExit('старый rank.py датасета')\n")
    df, groups = _synthetic_frames(90, seed=5)
    for k, part in enumerate((groups[groups["gid"] < 45], groups[groups["gid"] >= 45])):
        sd = inp / f"casmi-e1sim-s{k}"
        sd.mkdir()
        rows = df[df["gid"].isin(part["gid"])]
        rows.iloc[: len(rows) // 2].to_parquet(sd / f"rows_s{k}_p000.parquet", index=False)
        rows.iloc[len(rows) // 2:].to_parquet(sd / f"rows_s{k}_p001.parquet", index=False)
        part.to_parquet(sd / f"groups_s{k}.parquet", index=False)
        (sd / f"sim_s{k}.json").write_text(json.dumps(dict(planned=45, done=45, errors={}, n_rows=len(rows))))
    (inp / "casmi-e1rank").mkdir()
    refd = tmp_path / "refrows"        # ориентир: OOF train на тех же строках, записанных одним файлом
    refd.mkdir()
    df.to_parquet(refd / "rows_s0_p000.parquet", index=False)
    groups.to_parquet(refd / "groups_s0.parquet", index=False)
    _train(refd, tmp_path / "ref.pkl", "--rounds", "5", "--seeds", "0", "--folds", "3", "--num-leaves", "3",
           "--min-data-in-leaf", "5", "--learning-rate", "0.2", "--oof", str(inp / "casmi-e1rank" / "e1rank_oof.parquet"))
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "2", "--ranker-sweep", "--sweep-args",
            "--leaves 3 7 --min-data 5 --lr-rounds 0.2:5,10 0.1:10,20 --folds 3 --seeds 0 1 --threads 2 --curve-step 0"])
    outd, tmpd = tmp_path / "working", tmp_path / "tmp"
    outd.mkdir()
    tmpd.mkdir()
    env = dict(E1_INPUT=str(inp), E1_OUT=str(outd), E1_TMP=str(tmpd), PATH="/usr/bin:/bin", HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-e1rank-sweep" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert {p.name for p in outd.iterdir()} == {"ranker_e1lite_v2.pkl", "ranker_e1lite_v2.pkl.json", "e1rank_sweep.json",
                                                "e1rank_sweep.csv", "e1rank_sweep_oof.parquet", "e1rank_sweep_inputs.json"}
    R = json.loads((outd / "e1rank_sweep.json").read_text())
    assert R["n_groups"] == 90 and all(c["status"] == "ok" for c in R["configs"].values()) and len(R["configs"]) == 4
    assert R["ref"]["cv"]["all"]["n"] == 90                                  # ориентир найден и сопоставлен
    assert R["ref"]["cv"]["all"]["mrr"] == pytest.approx(R["configs"]["nl3_md5_lr0.2"]["points"]["5"]["all"]["mrr"],
                                                         abs=1e-12)
    with open(outd / "ranker_e1lite_v2.pkl", "rb") as f:
        RK = pickle.load(f)
    assert RK["kind"] == "e1lite" and len(RK["boosters"]) == 2 and RK["sweep"]["chosen"] == R["chosen"]["config"]
    assert R["ref"]["heldout_minus_ref_sel"] is not None and R["heldout"]["cv"]["all"]["n"] == 90
    assert "встроенный" in r.stdout and "выбор (CV смещён выбором):" in r.stdout and "check:" in r.stdout
    assert "без смещения выбора (heldout)" in r.stdout and "ниже ориентира:" in r.stdout


def test_sim_kernel_runs_locally(world, tmp_path):
    """run.py шарда на поддельном /kaggle/input: код (src/casmi), пул, train.parquet, выход hs0 (H, e1_split)."""
    m = _load_builder()
    inp = tmp_path / "input"
    (inp / "code").mkdir(parents=True)
    (inp / "code" / "casmi").symlink_to(ROOT / "src" / "casmi")
    (inp / "pool").symlink_to(world["pool_dir"])
    (inp / "comp").mkdir()
    (inp / "comp" / "train.parquet").symlink_to(world["train"])
    (inp / "comp" / "test.parquet").write_bytes(b"")
    (inp / "d").mkdir()                              # чужой train.parquet с более коротким путём не берётся
    (inp / "d" / "train.parquet").write_bytes(b"")
    (inp / "hs0" / "H").mkdir(parents=True)
    for f in ("holdout_H.pt", "holdout_H.json"):
        (inp / "hs0" / "H" / f).symlink_to(world["bank"].parent / f)
    (inp / "hs0" / "e1_split.parquet").symlink_to(world["split"])
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "metric_key": [sim.key_v14(TRAIN[PSEUDO][0])]}).to_csv(ans, index=False)
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "1", "--n-queries", "4", "--answers", str(ans),
            "--workers", "1", "--hours", "0.5", "--no-splits"])
    outd = tmp_path / "working"
    outd.mkdir()
    env = dict(E1_INPUT=str(inp), E1_OUT=str(outd), E1_TMP=str(tmp_path / "tmp"), PATH="/usr/bin:/bin",
               HOME=str(tmp_path))
    (tmp_path / "tmp").mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-e1sim-s0" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads((outd / "sim_s0.json").read_text())
    assert s["done"] == 4 and not s["errors"]
    assert sorted(p.name for p in outd.iterdir() if p.suffix == ".parquet")[0].startswith("groups_s0")
    assert not list(outd.glob("**/pool_meta.parquet"))       # рабочая папка — не в выводе (find() E006)


# ------------------------------------------------------------- ранкер на нескольких батчах симуляции (casmi-e1rank3)
def _write_batch(root: Path, prefix: str, n_shards: int, n_groups: int, seed: int, cfg_seed: int | None = None,
                 class_mix=(0.3, 0.35, 0.35)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Батч как выход шардов <prefix>-s<k>: gid как у sim (shard·10⁶ + номер запроса) — у разных батчей совпадают; ключи
    структур S000000… у батчей общие (одна структура — в обоих батчах)."""
    df, groups = _synthetic_frames(n_groups, seed)
    shard, idx = groups["gid"] % n_shards, groups["gid"] // n_shards
    newgid = dict(zip(groups["gid"], shard * sim.GID_STRIDE + idx))
    df["gid"] = df["gid"].map(newgid).astype(np.int64)
    groups = groups.assign(gid=groups["gid"].map(newgid).astype(np.int64), shard=shard)
    for k in range(n_shards):
        sd = root / f"{prefix}-s{k}"
        sd.mkdir(parents=True)
        g = groups[groups["shard"] == k]
        rows = df[df["gid"].isin(g["gid"])]
        rows.iloc[: len(rows) // 2].to_parquet(sd / f"rows_s{k}_p000.parquet", index=False)
        rows.iloc[len(rows) // 2:].to_parquet(sd / f"rows_s{k}_p001.parquet", index=False)
        g.to_parquet(sd / f"groups_s{k}.parquet", index=False)
        cfg = dict(n_queries=n_groups, shard=k, n_shards=n_shards, seed=seed if cfg_seed is None else cfg_seed,
                   class_mix=list(class_mix))
        (sd / f"sim_s{k}.json").write_text(json.dumps(dict(cfg=cfg, planned=len(g), done=len(g), errors={},
                                                           n_rows=len(rows))))
    return df, groups


def test_batch_of_paths():
    names = ["casmi-e1sim", "casmi-e1sim2"]
    assert rank.batch_of("/kaggle/input/casmi-e1sim-s0/rows_s0_p000.parquet", names) == 0
    assert rank.batch_of("/kaggle/input/notebooks/u/casmi-e1sim2-s5/groups_s5.parquet", names) == 1
    assert rank.batch_of("/x/b2/rows_s0_p000.parquet", ["b1", "b2"]) == 1                    # папка — имя батча
    for bad in ("/x/other-s0/rows_s0_p000.parquet", "/x/casmi-e1sim-s0x/r.parquet",
                "/x/casmi-e1sim-s0/casmi-e1sim2-s1/rows_s1_p000.parquet"):                # ни одного / оба
        with pytest.raises(ValueError, match="батч"):
            rank.batch_of(bad, names)


def test_load_batches_namespaces_colliding_gids(tmp_path):
    d1, g1 = _write_batch(tmp_path, "casmi-e1sim", 2, 40, seed=1)
    d2, g2 = _write_batch(tmp_path, "casmi-e1sim2", 2, 30, seed=2)
    assert set(g1["gid"]) & set(g2["gid"])                                          # gid шардов батчей совпадают
    rows = rank.expand([str(tmp_path / "**" / "rows_s*_p*.parquet")])
    groups = rank.expand([str(tmp_path / "**" / "groups_s*.parquet")])
    X, y, gid, ckey, G, info = rank.load_batches(rows, groups, ["casmi-e1sim", "casmi-e1sim2"])
    assert len(G) == 70 and G["gid"].is_unique and len(y) == len(d1) + len(d2)
    assert [b["n_groups"] for b in info] == [40, 30] and [b["offset"] for b in info] == [0, rank.BATCH_GID_STRIDE]
    b0, b1 = G[G["batch"] == "casmi-e1sim"], G[G["batch"] == "casmi-e1sim2"]
    assert (b0["gid"] == b0["gid_raw"]).all() and set(b0["gid_raw"]) == set(g1["gid"])     # батч 0 — прежние gid
    assert (b1["gid"] == b1["gid_raw"] + rank.BATCH_GID_STRIDE).all() and set(b1["gid_raw"]) == set(g2["gid"])
    # строки батча 1 — те же, что даёт load по его файлам (со сдвигом gid)
    X2, y2, gid2, ckey2, _ = rank.load([p for p in rows if "e1sim2" in p], [p for p in groups if "e1sim2" in p])
    m = gid >= rank.BATCH_GID_STRIDE
    assert np.array_equal(X[m], X2) and np.array_equal(gid[m] - rank.BATCH_GID_STRIDE, gid2)
    assert np.array_equal(y[m], y2) and list(ckey[m]) == list(ckey2)
    # один батч — ровно load
    Xa, ya, ga, ka, Ga = rank.load([p for p in rows if "e1sim-" in p], [p for p in groups if "e1sim-" in p])
    Xb, yb, gb, kb, Gb, _ = rank.load_batches([p for p in rows if "e1sim-" in p], [p for p in groups if "e1sim-" in p],
                                              ["casmi-e1sim"])
    assert np.array_equal(Xa, Xb) and np.array_equal(ga, gb) and np.array_equal(ya, yb) and list(ka) == list(kb)
    pd.testing.assert_frame_equal(Ga, Gb.drop(columns=["gid_raw", "batch"]))
    stray = tmp_path / "other" / "rows_s0_p000.parquet"
    stray.parent.mkdir()
    stray.write_bytes(b"")
    with pytest.raises(ValueError, match="батч"):
        rank.load_batches(rows + [str(stray)], groups, ["casmi-e1sim", "casmi-e1sim2"])
    with pytest.raises(ValueError, match="без строк или групп"):
        rank.load_batches(rows, groups, ["casmi-e1sim", "casmi-e1sim2", "casmi-e1sim3"])
    with pytest.raises(ValueError, match="без повторов"):
        rank.load_batches(rows, groups, ["casmi-e1sim", "casmi-e1sim"])


def test_train_multi_one_batch_matches_train(tmp_path):
    """Путь train_multi (fit_booster по сиду, отчёт summarize_multi) с одним батчем: бустеры, CV и OOF — как у train."""
    pytest.importorskip("lightgbm")
    (tmp_path / "b0").mkdir()
    _synthetic_rows(tmp_path / "b0")
    common = ["--rows", str(tmp_path / "b0" / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "b0" / "groups_s*.parquet"),
              "--rounds", "8", "--seeds", "0", "1", "--folds", "3", "--threads", "2",
              "--params", '{"min_data_in_leaf": 5, "num_leaves": 7}']
    rank.main(["train", *common, "--out", str(tmp_path / "a.pkl"), "--oof", str(tmp_path / "a.parquet")])
    rank.main(["train", *common, "--out", str(tmp_path / "b.pkl"), "--oof", str(tmp_path / "b.parquet"), "--batches", "b0"])
    A, B = (pickle.load(open(tmp_path / f"{n}.pkl", "rb")) for n in "ab")
    assert A["boosters"] == B["boosters"] and A["params"] == B["params"] and A["rounds"] == B["rounds"] == 8
    assert B["kind"] == "e1lite" and B["batches"] == ["b0"] and B["hp"]["source"] == "args"
    assert set(A) <= set(B) and B["seeds"] == [0, 1]
    ra, rb = (json.loads(Path(str(tmp_path / f"{n}.pkl") + ".json").read_text()) for n in "ab")
    for k in ra["cv"]:
        assert rb["cv"][k] == pytest.approx(ra["cv"][k], abs=1e-12)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a.parquet"), pd.read_parquet(tmp_path / "b.parquet"))
    cv = rb["cv"]
    assert cv["cls_bal"]["mrr"] == pytest.approx(np.mean([cv[f"cls={c}"]["mrr"] for c in (1, 2, 3)]))
    _, G0 = _synthetic_frames(120, 0)
    assert cv["sel"]["n"] == int((G0["cls"].isin([1, 2]) & (G0["mode"] == "np")).sum()) and cv["sel"]["cls"] == [1, 2]
    assert cv["batch=b0"]["n"] == 120 and cv["batch=b0"]["mrr"] == pytest.approx(cv["all"]["mrr"])
    assert rb["baselines"]["fz"]["cls_bal"]["mrr"] is not None


def test_train_multi_two_batches_reports_and_refs(tmp_path):
    pytest.importorskip("lightgbm")
    _write_batch(tmp_path / "in", "casmi-e1sim", 2, 60, seed=1)
    _write_batch(tmp_path / "in", "casmi-e1sim2", 2, 50, seed=2, class_mix=(0.2, 0.4, 0.4))
    hp = ["--rounds", "6", "--seeds", "0", "--folds", "3", "--threads", "2", "--num-leaves", "5", "--min-data-in-leaf",
          "5", "--learning-rate", "0.2"]
    ref = tmp_path / "ref_oof.parquet"                  # ориентир: train только на батче 1 (сырые gid)
    rank.main(["train", "--rows", str(tmp_path / "in" / "casmi-e1sim-s*" / "rows_s*_p*.parquet"),
               "--groups", str(tmp_path / "in" / "casmi-e1sim-s*" / "groups_s*.parquet"), "--out", str(tmp_path / "r.pkl"),
               "--oof", str(ref), *hp])
    alien = tmp_path / "alien_oof.parquet"               # те же сырые gid, но строки батча 2 — не те группы
    rank.main(["train", "--rows", str(tmp_path / "in" / "casmi-e1sim2-s*" / "rows_s*_p*.parquet"),
               "--groups", str(tmp_path / "in" / "casmi-e1sim2-s*" / "groups_s*.parquet"),
               "--out", str(tmp_path / "x.pkl"), "--oof", str(alien), *hp])
    out = tmp_path / "v3" / "ranker_e1lite_v3.pkl"
    rank.main(["train", "--rows", str(tmp_path / "in" / "**" / "rows_s*_p*.parquet"),
               "--groups", str(tmp_path / "in" / "**" / "groups_s*.parquet"), "--batches", "casmi-e1sim", "casmi-e1sim2",
               "--out", str(out), "--oof", str(tmp_path / "v3_oof.parquet"), *hp,
               "--ref-oof", f"e1rank={ref}", f"alien={alien}", f"none={tmp_path / 'nope.parquet'}"])
    R = json.loads(Path(str(out) + ".json").read_text())
    assert R["n_groups"] == 110 and [b["n_groups"] for b in R["batches"]] == [60, 50]
    cv = R["cv"]
    assert cv["all"]["n"] == 110 and cv["batch=casmi-e1sim"]["n"] == 60 and cv["batch=casmi-e1sim2"]["n"] == 50
    for b in ("casmi-e1sim", "casmi-e1sim2"):
        e = cv[f"batch={b}"]
        assert e["cls_bal_mrr"] == pytest.approx(np.mean([e[f"cls={c}_mrr"] for c in (1, 2, 3) if f"cls={c}_mrr" in e]))
    assert cv["cls_bal"]["classes"] == [1, 2, 3]
    oof = pd.read_parquet(tmp_path / "v3_oof.parquet")
    assert oof["gid"].nunique() == 110 and (oof["gid"] >= rank.BATCH_GID_STRIDE).any()
    r = R["ref"]["e1rank"]
    assert "error" not in r and r["n_common"] == 60 and r["n_ref_groups"] == 60
    Rf = pd.read_parquet(ref)
    Mr = rank.group_metrics(Rf["oof"].to_numpy(), Rf["label"].to_numpy(), Rf["gid"].to_numpy(),
                            Rf["ckey"].astype(str).to_numpy(object))
    assert r["all"]["ref_mrr"] == pytest.approx(Mr["rr"].mean())
    assert r["all"]["mrr"] == pytest.approx(cv["batch=casmi-e1sim"]["mrr"])
    assert r["all"]["diff"] == pytest.approx(r["all"]["mrr"] - r["all"]["ref_mrr"]) and r["all"]["se"] >= 0
    assert set(r["by_cls"]) == {"1", "2", "3"} and r["sel"]["n"] > 0
    assert "другими строками" in R["ref"]["alien"]["error"]
    assert "файлов ориентира 0" in R["ref"]["none"]["error"]
    with open(out, "rb") as f:
        RK = pickle.load(f)
    assert RK["kind"] == "e1lite" and RK["batches"] == ["casmi-e1sim", "casmi-e1sim2"] and RK["features"] == list(FEATURES)
    assert rank.check(type("A", (), {"ranker": str(out)})())["n_boosters"] == 1


def test_train_multi_params_from_sweep(tmp_path):
    pytest.importorskip("lightgbm")
    (tmp_path / "b0").mkdir()
    _synthetic_rows(tmp_path / "b0")
    sw = tmp_path / "casmi-e1rank-sweep" / "e1rank_sweep.json"
    sw.parent.mkdir()
    base = rank.make_params(4, '{"lambda_l2": 2.5}')
    sw.write_text(json.dumps(dict(base_params=base, chosen=dict(
        config="nl5_md7_lr0.2", params=dict(num_leaves=5, min_data_in_leaf=7, learning_rate=0.2), rounds=6,
        sel=dict(n=10, mrr=0.5), all=dict(n=20, mrr=0.4)), heldout=dict(cv=dict(sel=dict(mrr=0.45))))))
    common = ["--rows", str(tmp_path / "b0" / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "b0" / "groups_s*.parquet"),
              "--seeds", "0", "--folds", "1", "--threads", "2", "--rounds", "3"]
    rank.main(["train", *common, "--out", str(tmp_path / "s.pkl"), "--params-from-sweep",
               str(tmp_path / "**" / "e1rank_sweep.json")])
    RK = pickle.load(open(tmp_path / "s.pkl", "rb"))
    assert RK["rounds"] == 6 and RK["hp"]["source"] == "sweep" and RK["hp"]["config"] == "nl5_md7_lr0.2"
    assert (RK["params"]["num_leaves"], RK["params"]["min_data_in_leaf"], RK["params"]["learning_rate"],
            RK["params"]["lambda_l2"], RK["params"]["num_threads"]) == (5, 7, 0.2, 2.5, 2)
    assert RK["hp"]["params_extra"] == {"lambda_l2": 2.5}
    tp = _tree_params(RK["boosters"][0])
    assert (tp["num_leaves"], tp["min_data_in_leaf"], tp["learning_rate"], tp["lambda_l2"]) == ("5", "7", "0.2", "2.5")
    assert RK["boosters"][0].count("Tree=") == 6
    # нет отчёта / нет выбора — прежние гиперпараметры и --rounds
    rank.main(["train", *common, "--out", str(tmp_path / "d.pkl"), "--params-from-sweep", str(tmp_path / "no" / "*.json")])
    RK = pickle.load(open(tmp_path / "d.pkl", "rb"))
    assert RK["rounds"] == 3 and RK["params"] == rank.make_params(2) and RK["hp"]["source"] == "defaults"
    part = tmp_path / "part" / "e1rank_sweep.json"
    part.parent.mkdir()
    part.write_text(json.dumps(dict(base_params=base, configs={})))
    rank.main(["train", *common, "--out", str(tmp_path / "p.pkl"), "--params-from-sweep", str(part)])
    RK = pickle.load(open(tmp_path / "p.pkl", "rb"))
    assert RK["hp"]["source"] == "defaults" and "выбранной точки" in RK["hp"]["reason"] and RK["rounds"] == 3
    # конфликты с явными флагами
    with pytest.raises(ValueError, match="--num-leaves"):
        rank.main(["train", *common, "--out", str(tmp_path / "c.pkl"), "--params-from-sweep", str(sw),
                   "--num-leaves", "9"])
    with pytest.raises(ValueError, match="num_leaves"):
        rank.main(["train", *common, "--out", str(tmp_path / "c.pkl"), "--params-from-sweep", str(sw),
                   "--params", '{"num_leaves": 9}'])
    rank.main(["train", *common, "--out", str(tmp_path / "e.pkl"), "--params-from-sweep", str(sw),
               "--max-depth", "3", "--params", '{"feature_fraction": 0.5}'])                     # не из выбора — можно
    RK = pickle.load(open(tmp_path / "e.pkl", "rb"))
    assert (RK["params"]["max_depth"], RK["params"]["feature_fraction"], RK["params"]["num_leaves"]) == (3, 0.5, 5)


def test_train_multi_deadline_aborts_cv_and_trims_seeds(tmp_path):
    pytest.importorskip("lightgbm")
    import time

    (tmp_path / "b0").mkdir()
    _synthetic_rows(tmp_path / "b0")
    out = tmp_path / "t.pkl"
    rank.main(["train", "--rows", str(tmp_path / "b0" / "rows_s*_p*.parquet"),
               "--groups", str(tmp_path / "b0" / "groups_s*.parquet"), "--out", str(out), "--oof", str(tmp_path / "o.pq"),
               "--rounds", "5", "--seeds", "0", "1", "2", "--folds", "3", "--threads", "2", "--num-leaves", "5",
               "--min-data-in-leaf", "5", "--hard-hours", "1", "--started", repr(time.time() - 3600)])
    R = json.loads(Path(str(out) + ".json").read_text())
    assert R["cv_aborted"]["folds_done"] == 0 and "cv" not in R and not (tmp_path / "o.pq").exists()
    assert R["seeds"] == [0] and R["final_truncated"] == dict(seeds_done=[0], skipped=[1, 2])
    RK = pickle.load(open(out, "rb"))
    assert len(RK["boosters"]) == 1 and RK["cv"] is None and RK["final_truncated"]["skipped"] == [1, 2]


def test_prepare_kaggle_e1sim_multi_batch_ranker(tmp_path, capsys):
    m = _load_builder()
    m.main(["--user", "kratosyan", "--root", str(tmp_path), "--ranker-only", "--shard-prefixes", "casmi-e1sim",
            "casmi-e1sim2", "--shards", "6", "6", "--params-from-sweep", "casmi-e1rank-sweep"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["casmi-e1rank3"]                  # только ранкер
    d = tmp_path / "casmi-e1rank3"
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == "kratosyan/casmi-e1rank3" and meta["enable_gpu"] is False and not meta["enable_internet"]
    assert meta["kernel_sources"] == ([f"kratosyan/casmi-e1sim-s{k}" for k in range(6)]
                                      + [f"kratosyan/casmi-e1sim2-s{k}" for k in range(6)]
                                      + ["kratosyan/casmi-e1rank-sweep", "kratosyan/casmi-e1rank"])
    assert meta["dataset_sources"] == ["kratosyan/casmi-e1fpnet-code"] and meta["competition_sources"] == []
    assert meta["docker_image"] == m.GOOD_IMAGE
    run = (d / "run.py").read_text()
    ns = {}
    exec(compile(run.split("\nINPUT = ", 1)[0], "run.py", "exec"), ns)
    assert ns["BATCHES"] == [("casmi-e1sim", 6), ("casmi-e1sim2", 6)] and ns["OUT_NAME"] == "ranker_e1lite_v3.pkl"
    assert ns["SWEEP_SLUG"] == "casmi-e1rank-sweep" and ns["REF_SLUG"] == "casmi-e1rank" and ns["HARD_HOURS"] == 11.0
    assert ns["TRAIN_ARGS"] == ["--rounds", "500", "--seeds", "0", "1", "2", "3", "--folds", "4"]
    assert ns["RANK_SRC"] == (ROOT / "src" / "casmi" / "e1" / "rank.py").read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "E006: --e1-own --e1-rank-kernel casmi-e1rank3 ranker_e1lite_v3.pkl" in out and "оценка времени" in out
    # без перебора и ориентира, свои slug / имя
    m.main(["--user", "u", "--root", str(tmp_path), "--ranker-only", "--shard-prefixes", "a", "b", "c", "--shards", "1",
            "2", "3", "--rank-ref-kernel", "", "--rank-slug", "rk-x", "--rank-out-name", "r.pkl", "--rank-args",
            "--rounds 7 --num-leaves 15 --seeds 0"])
    meta = json.loads((tmp_path / "rk-x" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/a-s0", "u/b-s0", "u/b-s1", "u/c-s0", "u/c-s1", "u/c-s2"]
    ns = {}
    exec(compile((tmp_path / "rk-x" / "run.py").read_text().split("\nINPUT = ", 1)[0], "run.py", "exec"), ns)
    assert ns["SWEEP_SLUG"] is None and ns["REF_SLUG"] is None and ns["OUT_NAME"] == "r.pkl"
    base = ["--user", "u", "--root", str(tmp_path)]
    for bad in (["--shard-prefixes", "a", "b", "--shards", "6", "6"],                                # без --ranker-only
                ["--ranker-only", "--ranker", "--shard-prefixes", "a", "--shards", "1"],
                ["--ranker-only", "--shard-prefixes", "a", "b", "--shards", "6"],                    # шардов не по префиксам
                ["--ranker-only", "--shard-prefixes", "a", "a", "--shards", "1", "1"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-slug", "casmi-e1rank"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-slug", "casmi-e1rank-sweep"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-out-name", "x/y.pkl"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-args", "--batches z"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--params-from-sweep", "sw",
                 "--rank-args", "--num-leaves 7"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--params-from-sweep", "sw",
                 "--rank-args", "--params '{\"learning_rate\": 0.1}'"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-args", "--params {x}"],
                ["--ranker-only", "--shard-prefixes", "a", "--shards", "1", "--rank-hard-hours", "12"],
                ["--ranker-only", "--shards", "6", "6"],                                           # два числа без префиксов
                ["--ranker-only", "--shards", "6", "--params-from-sweep", "sw"]):
        with pytest.raises(SystemExit):
            m.main(base + bad)
    # прежний путь (--ranker-only без --shard-prefixes) не изменился: casmi-e1rank, одно число шардов
    m.main(base + ["--ranker-only", "--shards", "2"])
    meta = json.loads((tmp_path / "casmi-e1rank" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/casmi-e1sim-s0", "u/casmi-e1sim-s1"]
    assert "N_SHARDS = 2\n" in (tmp_path / "casmi-e1rank" / "run.py").read_text()


def _fake_code_input(inp: Path) -> None:
    """Код датасета со старым rank.py (заглушка: run.py должен подменить его встроенным)."""
    pkg = inp / "code" / "casmi"
    (pkg / "e1").mkdir(parents=True)
    for f in ("__init__.py", "fpnet.py"):
        (pkg / f).symlink_to(ROOT / "src" / "casmi" / f)
    for f in (ROOT / "src" / "casmi" / "e1").iterdir():
        if f.name not in ("rank.py", "__pycache__"):
            (pkg / "e1" / f.name).symlink_to(f)
    (pkg / "e1" / "rank.py").write_text("raise SystemExit('старый rank.py датасета')\n")


def test_multi_batch_ranker_kernel_runs_locally(tmp_path):
    """run.py casmi-e1rank3 на поддельном /kaggle/input: два батча (gid шардов совпадают), отчёт перебора с выбором и его
    OOF, OOF текущего ранкера; затем — батч с рецептом как у другого (кернел должен упасть)."""
    pytest.importorskip("lightgbm")
    m = _load_builder()
    inp = tmp_path / "input"
    _fake_code_input(inp)
    _write_batch(inp, "casmi-e1sim", 2, 60, seed=1)
    _write_batch(inp, "casmi-e1sim2", 2, 50, seed=2, class_mix=(0.2, 0.4, 0.4))
    hp = ["--num-leaves", "5", "--min-data-in-leaf", "5", "--learning-rate", "0.2"]
    b1 = ["--rows", str(inp / "casmi-e1sim-s*" / "rows_s*_p*.parquet"),
          "--groups", str(inp / "casmi-e1sim-s*" / "groups_s*.parquet"), "--folds", "3", "--threads", "2"]
    (inp / "casmi-e1rank").mkdir()
    rank.main(["train", *b1, "--out", str(tmp_path / "v1.pkl"), "--rounds", "4", "--seeds", "0",
               "--oof", str(inp / "casmi-e1rank" / "e1rank_oof.parquet"), *hp])
    sd = inp / "casmi-e1rank-sweep"
    sd.mkdir()
    rank.main(["train", *b1, "--out", str(tmp_path / "v2.pkl"), "--rounds", "6", "--seeds", "0",
               "--oof", str(sd / "e1rank_sweep_oof.parquet"), *hp])
    (sd / "e1rank_sweep.json").write_text(json.dumps(dict(base_params=rank.make_params(4), chosen=dict(
        config="nl5_md5_lr0.2", params=dict(num_leaves=5, min_data_in_leaf=5, learning_rate=0.2), rounds=6))))
    m.main(["--user", "u", "--root", str(tmp_path), "--ranker-only", "--shard-prefixes", "casmi-e1sim", "casmi-e1sim2",
            "--shards", "2", "2", "--params-from-sweep", "casmi-e1rank-sweep", "--rank-args",
            "--rounds 3 --seeds 0 1 --folds 3 --threads 2"])
    outd, tmpd = tmp_path / "working", tmp_path / "tmp"
    outd.mkdir()
    tmpd.mkdir()
    env = dict(E1_INPUT=str(inp), E1_OUT=str(outd), E1_TMP=str(tmpd), PATH="/usr/bin:/bin", HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-e1rank3" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert {p.name for p in outd.iterdir()} == {"ranker_e1lite_v3.pkl", "ranker_e1lite_v3.pkl.json", "e1rank_oof.parquet",
                                                "e1rank_inputs.json"}
    R = json.loads((outd / "ranker_e1lite_v3.pkl.json").read_text())
    assert R["hp"]["source"] == "sweep" and R["rounds"] == 6 and R["params"]["num_leaves"] == 5
    assert R["n_groups"] == 110 and R["cv"]["batch=casmi-e1sim2"]["n"] == 50 and R["hard_hours"] == 11.0
    for name in ("sweep", "casmi-e1rank"):
        assert "error" not in R["ref"][name] and R["ref"][name]["n_common"] == 60, R["ref"][name]
    with open(outd / "ranker_e1lite_v3.pkl", "rb") as f:
        RK = pickle.load(f)
    assert RK["kind"] == "e1lite" and len(RK["boosters"]) == 2 and RK["batches"] == ["casmi-e1sim", "casmi-e1sim2"]
    inputs = json.loads((outd / "e1rank_inputs.json").read_text())
    assert sorted(inputs) == ["casmi-e1sim", "casmi-e1sim2"] and sorted(inputs["casmi-e1sim2"]) == ["sim_s0.json",
                                                                                                    "sim_s1.json"]
    assert "встроенный" in r.stdout and "классы поровну:" in r.stdout and "check:" in r.stdout
    assert "ориентиры (наш − ориентир):" in r.stdout
    # батч с тем же рецептом, что у первого, — те же запросы дважды: кернел падает до обучения
    for k in range(2):
        p = inp / f"casmi-e1sim2-s{k}" / f"sim_s{k}.json"
        j = json.loads(p.read_text())
        j["cfg"].update(seed=1, class_mix=[0.3, 0.35, 0.35], n_queries=60)
        p.write_text(json.dumps(j))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-e1rank3" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode != 0 and "рецепт как у другого батча" in r.stderr
    # шарда не хватает — тоже падает
    for k in range(2):                                  # вернуть рецепт батча 2
        p = inp / f"casmi-e1sim2-s{k}" / f"sim_s{k}.json"
        j = json.loads(p.read_text())
        j["cfg"].update(seed=2, class_mix=[0.2, 0.4, 0.4], n_queries=50)
        p.write_text(json.dumps(j))
    (inp / "casmi-e1sim2-s1" / "sim_s1.json").unlink()
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-e1rank3" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode != 0 and "шарды [0]" in r.stderr
