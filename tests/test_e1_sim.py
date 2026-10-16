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
    """Строки с сигналом в fz и lib_max: у истинной они выше в среднем."""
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
    df = pd.concat(rows)[sim.META_COLS + list(FEATURES)]
    df.iloc[: len(df) // 2].to_parquet(tmp / "rows_s0_p000.parquet", index=False)
    df.iloc[len(df) // 2:].to_parquet(tmp / "rows_s0_p001.parquet", index=False)
    pd.DataFrame(groups).to_parquet(tmp / "groups_s0.parquet", index=False)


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
