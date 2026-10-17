"""pcrank (casmi.e1.pcrank): PubChem-кандидаты через ранкер E1-lite — канал, группа Engine.run с записями PubChem, слияние
E006, политики, оценка и вердикт, ранкер без cv-фолда, шард симуляции, сборщик кернелов.

Мир — игрушечный мир casmi.e1.sim (tests/test_e1_sim.py: 14 структур train, 7 «COCONUT», настоящая химия RDKit) + игрушечное
хранилище PubChem: все структуры пула (в настоящем PubChem они тоже есть) и изомеры вне пула тех же формул.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from casmi.e1 import chem, pcrank, sim  # noqa: E402
from casmi.e1.engine import COL, FEATURES  # noqa: E402
from test_e1_sim import _synthetic_rows, world  # noqa: E402,F401  (world — фикстура игрушечного мира E1)

ROOT = Path(__file__).resolve().parents[1]
PUBCHEM_ONLY = ["O=Cc1ccc(O)c(O)c1", "O=Cc1cc(O)cc(O)c1", "O=Cc1cc(O)ccc1O",          # C7H6O3, как салициловая кислота
                "COc1cccc(C(=O)O)c1", "COC(=O)c1ccccc1O", "CC(=O)c1ccc(O)cc1O",      # C8H8O3, как ванилин
                "Cn1c(=O)c2[nH]cnc2n(C)c1=O"]                                        # теофиллин (C7H8N4O2)


def build_store(root: Path, pool_smiles, extra=PUBCHEM_ONLY, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    recs = []
    for s in list(dict.fromkeys(list(pool_smiles) + list(extra))):
        p = chem.mol_props(s)
        recs.append((float(p[1]), s))
    recs.sort()
    d = root / "pc"
    d.mkdir(parents=True, exist_ok=True)
    smis = [s for _, s in recs]
    b = "".join(smis).encode("ascii")
    off = np.concatenate([[0], np.cumsum([len(s) for s in smis])]).astype(np.int64)
    np.save(d / "pc_mass.npy", np.array([m for m, _ in recs], np.float64))
    np.save(d / "pc_off.npy", off)
    np.save(d / "pc_smiles.npy", np.frombuffer(b, np.uint8))
    np.save(d / "pc_lsid.npy", rng.uniform(0, 4, len(recs)).astype(np.float16))
    np.save(d / "pc_lpmid.npy", rng.uniform(0, 3, len(recs)).astype(np.float16))
    return d


@pytest.fixture(scope="module")
def pw(world, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pcrank")
    W = world["W"]
    d = build_store(tmp, list(W.P.smiles))
    np.save(d / "pool_lsid.npy", np.linspace(0, 3, len(W.P.key)).astype(np.float16))
    np.save(d / "pool_lpmid.npy", np.zeros(len(W.P.key), np.float16))
    rows = tmp / "rk"
    rows.mkdir()
    _synthetic_rows(rows)
    rk = tmp / "ranker_cv0.pkl"
    pcrank.main(["train-ranker", "--rows", str(rows / "rows_s*_p*.parquet"), "--groups", str(rows / "groups_s*.parquet"),
                 "--out", str(rk), "--cv-fold", "0", "--rounds", "5", "--seeds", "0", "--threads", "2",
                 "--params", '{"min_data_in_leaf": 2, "num_leaves": 7}'])
    store = pcrank.PCStore(str(d), str(d))
    return dict(world, store=store, store_dir=d, ranker=rk, rows=rows, tmp=tmp)


def _z(world, sid=1, seed=0):
    W, E = world["W"], world["E"]
    t = _task(world, sid, 2, seed)
    spectra = [sim.spectrum(W, int(r), None) for r in t["rows"]]
    return pcrank.molecule_logits(E.bank, spectra), float(np.median(W.meta_nm[t["rows"]])), spectra, t


def _task(world, sid, cls, seed=0, **kw):
    W = world["W"]
    t = sim.make_task(W, sid, cls, np.random.default_rng(seed), sim.SimCfg(**kw))
    t["tv14"] = sim.key_v14(W.st_smiles[sid])
    t["drop"] = (np.unique(np.concatenate([W.pids_of(t["key"]), W.pids_of(t["tv14"])])) if t["cls"] == 3
                 else np.zeros(0, np.int64))
    t["gid"] = 3
    return t


# ------------------------------------------------------------------------------------------ канал PubChem (V17)
def _v17_reference(z, target, d, bits, pool_keys, lam=0.25, union=200, n1=5000, k=25):
    """probe_one V17 E006 (CORE + V17_PATCH), переписанный по исходнику ячейки 15 — эталон порядка операций."""
    r = chem._rdkit()
    gen = r["gen"].GetMorganGenerator(radius=2, fpSize=4096)
    mass = np.load(d / "pc_mass.npy")
    off = np.load(d / "pc_off.npy")
    buf = np.load(d / "pc_smiles.npy")
    tol = target * 10 * 1e-6
    a0 = int(np.searchsorted(mass, target - tol, "left"))
    b = int(np.searchsorted(mass, target + tol, "right"))
    smis = [bytes(buf[off[i]:off[i + 1]]).decode() for i in range(a0, b)]
    n = len(smis)
    sel = np.where(bits < 4096)[0]
    raw_e = bits[sel]
    E = np.zeros((n, len(raw_e)), np.float32)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = r["Chem"].MolFromSmiles(s)
        if m is not None:
            E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]
            ok[i] = True
    sc1 = E @ z[sel].astype(np.float32)
    sc1[~ok] = -np.inf
    m1 = min(n1, int(ok.sum()))
    top1 = np.argpartition(-sc1, m1 - 1)[:m1] if m1 < n else np.where(ok)[0]
    pop = np.load(d / "pc_lsid.npy")[a0:a0 + n].astype(np.float32) + np.load(d / "pc_lpmid.npy")[a0:a0 + n].astype(np.float32)
    pp = np.where(ok, pop, -np.inf)
    ku = min(union, int(ok.sum()))
    top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        fz.append(float(fp[bits].astype(np.float32) @ z))
        idx.append(int(i))
    fz = np.asarray(fz, np.float64)
    idx = np.asarray(idx)
    fz_top = None
    for j in np.argsort(-fz, kind="stable"):
        kk = chem.score_key(smis[idx[j]])
        if kk is not None and kk not in pool_keys:
            fz_top = float(fz[j])
            break
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + lam * pop[idx]
    out, outs, seen = [], [], set()
    for j in np.argsort(-sc, kind="stable"):
        kk = chem.score_key(smis[idx[j]])
        if kk is None or kk in seen:
            continue
        seen.add(kk)
        if kk in pool_keys:
            continue
        out.append(kk)
        outs.append(float(sc[j]))
        if len(out) >= k:
            break
    return out, outs, fz_top, (outs[0] if outs else 0.0)


def test_store_window(pw):
    st = pw["store"]
    m = np.asarray(st.mass)
    t = float(m[len(m) // 2])
    a, smis = st.window(t, 10.0)
    tol = t * 1e-5
    want = np.flatnonzero((m >= t - tol) & (m <= t + tol))
    assert a == want[0] and len(smis) == len(want)
    assert st.window(1.0, 10.0) == (0, [])


def test_channel_matches_v17(pw):
    W = pw["W"]
    z, target, _, _ = _z(pw)
    pk = set(W.P.key.tolist())
    ch = pcrank.pc_channel(z, target, pw["store"], W.P.bits, pk, pcrank.ChannelCfg())
    keys, scs, fz_top, S = _v17_reference(z, target, pw["store_dir"], W.P.bits, pk)
    assert [e["key"] for e in ch["sc"]][:25] == keys and np.allclose([e["sc"] for e in ch["sc"]][:25], scs)
    assert ch["fz_top"] == pytest.approx(fz_top) and ch["S"] == pytest.approx(S)
    assert keys and not set(keys) & pk                                   # только вне пула
    assert ch["n_in_pool"] > 0                                           # копии пула в окне есть и пропущены
    fz = [e["fz"] for e in ch["fz"]]
    assert fz == sorted(fz, reverse=True) and set(e["key"] for e in ch["fz"]) == set(keys)


def test_channel_allow_keys_and_truth(pw):
    """Класс 3: истинная (салициловая кислота, sid 1) убрана из пула — её копия в PubChem разрешена и помечена."""
    W = pw["W"]
    z, target, _, t = _z(pw, sid=1)
    pk = set(W.P.key.tolist())
    tv = t["tv14"]
    ch = pcrank.pc_channel(z, target, pw["store"], W.P.bits, pk, pcrank.ChannelCfg(), frozenset({t["key"], tv}),
                           (W.st_smiles[1], tv))
    assert ch["truth_in_window"] and ch["truth_best_tan"] == pytest.approx(1.0) and ch["truth_pass2"]
    labs = [e["key"] for e in ch["sc"] if e["lab"]]
    assert labs == [tv] and ch["truth_rank_sc"] >= 0 and ch["truth_rank_fz"] >= 0 and ch["truth_pop"] is not None
    ch0 = pcrank.pc_channel(z, target, pw["store"], W.P.bits, pk, pcrank.ChannelCfg(), frozenset(), (W.st_smiles[1], tv))
    assert ch0["truth_in_window"] and tv not in [e["key"] for e in ch0["sc"]]   # без allow — «в пуле», не в списке
    assert ch0["truth_rank_sc"] == -1


def test_channel_empty_window(pw):
    W = pw["W"]
    z, _, _, _ = _z(pw)
    ch = pcrank.pc_channel(z, 5.0, pw["store"], W.P.bits, set(), pcrank.ChannelCfg(), truth=("CCO", "X"))
    assert ch["n_window"] == 0 and ch["sc"] == [] and ch["S"] is None and ch["truth_in_window"] is False


def test_best_pool_fz_drop(pw):
    W = pw["W"]
    z, target, _, t = _z(pw, sid=1)
    w = W.P.window(target, 10.0)
    F = W.P.fps(w).astype(np.float64) @ z.astype(np.float64)
    assert pcrank.best_pool_fz(W.P, z, target) == pytest.approx(F.max())
    j = int(np.argmax(F))
    rest = np.delete(F, j)
    assert pcrank.best_pool_fz(W.P, z, target, [w[j]]) == pytest.approx(rest.max() if len(rest) else np.nan)


# ------------------------------------------------------------------------------------ группа Engine.run с PubChem
def test_run_augmented_identity_and_restore(pw):
    E = pw["E"]
    _, target, spectra, t = _z(pw)
    mask = np.zeros(len(pw["W"].L.sid), bool)
    mask[t["hide"]] = True
    a = E.run(spectra, target, exclude=mask, exclude_sid=t["exclude_sid"])
    C, X, info, is_pc = pcrank.run_augmented(E, spectra, target, [], exclude=mask, exclude_sid=t["exclude_sid"])
    assert np.array_equal(a[1], X) and list(a[0].key) == list(C.key) and not is_pc.any()
    assert "candidates" not in vars(E)                                   # метод класса восстановлен
    with pcrank.Memo(E) as m:
        E.run(spectra, target, exclude=mask, exclude_sid=t["exclude_sid"])
        assert m.a is not None
        b = E.run(spectra, target, exclude=mask, exclude_sid=t["exclude_sid"])
    assert np.array_equal(a[1], b[1]) and "analogs" not in vars(E) and "generate" not in vars(E)


def test_pool_member_as_pubchem_entry_parity(pw):
    """«Как член пула»: структура COCONUT убрана из пула и подана записью PubChem — группа та же, значит, все признаки,
    кроме рангов с равенствами (порядок строк: запись PubChem — в конце), совпадают с её строкой в полном прогоне."""
    W, E = pw["W"], pw["E"]
    _, target, spectra, t = _z(pw, sid=1)
    mask = np.zeros(len(W.L.sid), bool)
    mask[t["hide"]] = True
    kw = dict(exclude=mask, exclude_sid=t["exclude_sid"])
    gen0 = E.cfg.generate
    E.cfg.generate = False             # без пула генератор вернул бы ту же структуру ещё раз (в группе стало бы на строку больше)
    try:
        C0, X0, _ = E.run(spectra, target, **kw)
    finally:
        E.cfg.generate = gen0
    coco = [i for i, p in enumerate(C0.pid) if p >= 0 and W.P.src[p] != 0]
    assert coco, "в окне нет COCONUT"
    i0 = coco[0]
    p = int(C0.pid[i0])
    e = pcrank.make_entry(W.P.smiles[p], W.P.key[p], W.P.bits)
    assert e is not None and np.array_equal(e["fp"], W.P.fps([p])[0].astype(np.float32))
    pool0 = E.pool
    E.pool = sim.DropPool(pool0, [p])
    E.cfg.generate = False
    try:
        C1, X1, _, is_pc = pcrank.run_augmented(E, spectra, target, [e], **kw)
    finally:
        E.pool = pool0
        E.cfg.generate = gen0
    assert is_pc.sum() == 1 and len(C1.pid) == len(C0.pid)
    j = int(np.flatnonzero(is_pc)[0])
    assert C1.pid[j] == pcrank.PC_PID and X1[j, COL["is_gen"]] == 0 and X1[j, COL["lib_max"]] == 0
    rank_feats = [f for f in FEATURES if f.endswith("_rank")]
    same = [f for f in FEATURES if f not in rank_feats]
    np.testing.assert_allclose(X1[j, [COL[f] for f in same]], X0[i0, [COL[f] for f in same]], rtol=1e-5, atol=1e-6)
    for f in rank_feats:                                                  # ранги — та же раскладка значений по группе
        assert sorted(X1[:, COL[f]].round(6)) == sorted(X0[:, COL[f]].round(6))


def test_parity_check_toy_pool(pw):
    res = pcrank.parity_check(pw["W"].P, 50)
    tot = sum(v["n"] for v in res.values())
    assert tot == len(pw["W"].P.key) and all(v.get("fp_equal", 0) == v["n"] for v in res.values())
    assert all(v.get("frag_equal", 0) == v["n"] for v in res.values())


# ------------------------------------------------------------------------------------------ BASE и слияние E006
def _cell24(smis, keys, scs, pids, pop, mu=0.15, topn=60):
    """Яч. 24 E006 (E1-lite), дословно по логике: порядок, повторы ключа, POOLPOP."""
    order = np.argsort(-np.asarray(scs), kind="stable")
    seen, s_, k_, sc_, p_ = set(), [], [], [], []
    for i in order:
        k = keys[i]
        if k in seen:
            continue
        seen.add(k)
        s_.append(smis[i]); k_.append(k); sc_.append(float(scs[i])); p_.append(int(pids[i]))  # noqa: E702
        if len(s_) >= topn:
            break
    s_a = np.asarray(sc_, np.float64)
    z_ = (s_a - s_a.mean()) / (s_a.std() + 1e-9)
    pid_ = np.asarray(p_)
    isg_ = pid_ < 0
    f_ = z_ + mu * np.where(isg_, 0.0, pop[np.maximum(pid_, 0)])
    pool_i = np.where(~isg_)[0]
    o_ = np.empty(len(pid_), np.int64)
    o_[isg_] = np.where(isg_)[0]
    o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind="stable")]
    return [k_[i] for i in o_]


def test_poolpop_order_matches_cell24():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(5, 90))
        keys = [f"K{int(x)}" for x in rng.integers(0, n, n)]               # повторы ключей
        scs = np.round(rng.normal(0, 1, n), 1)                             # равенства скоров
        pids = np.where(rng.random(n) < 0.2, -1, rng.integers(0, 50, n))
        pop = rng.uniform(0, 5, 50)
        o = pcrank.poolpop_order(keys, scs, pids, np.where(pids >= 0, pop[np.maximum(pids, 0)], 0.0))
        assert [keys[i] for i in o] == _cell24(keys, keys, scs, pids, pop)


def test_e006_merge_promote_and_gate():
    b, p = ["A", "B", "C"], ["X", "Y"]
    assert pcrank.merge_slots(b, p, [2, 4]) == ["A", "X", "B", "Y", "C"]          # самопроверка яч. 22
    assert pcrank.promote_slots(b, p, [2, 4]) == ["X", "A", "B", "Y", "C"]
    assert pcrank.merge_slots(b, [], [2, 4]) == b and pcrank.promote_slots(b, [], [2, 4]) == b
    assert pcrank.merge_slots(b, ["B", "X"], [2]) == ["A", "X", "B", "C"]          # ключ уже в BASE — пропуск
    base = [f"B{i}" for i in range(30)]
    pc = [f"P{i}" for i in range(25)]
    f, d = pcrank.e006_final(base, pc, 0.95, 1000, 9, 9)
    assert d == "untouched" and f == base[:25]
    f, d = pcrank.e006_final(base, pc, 0.5, 100, 1, 0)
    assert d == "gentle" and f[3] == "P0" and f[0] == "B0" and len(f) == 25
    f, d = pcrank.e006_final(base, pc, 0.5, 700, 1, 0)
    assert d == "aggressive+promoted" and f[0] == "P0" and f[3] == "P1"
    f, d = pcrank.e006_final(base, pc, 0.5, 100, 7, 5)                          # S > 6 и pop ≥ 5
    assert d.endswith("+promoted") and f[0] == "P0"
    f, d = pcrank.e006_final(base, [], 0.1, 1e9, 9, 9)
    assert d == "no_pc"
    assert pcrank.gate_rel(None, 3.0, float("nan")) == 1e9 and pcrank.gate_rel(500.0, 3.0, 100.0) == 400.0
    assert pcrank.gate_rel(None, 3.0, 1.0) == 2.0


# ------------------------------------------------------------------------------------ синтетические записи и политики
def synth_records(n=600, seed=0, truth_s1=1.0, decoy_core_s1=-2.0, popular_s1=0.5, lib_known=0.5, raw=False, ax_shift=0.3):
    """Записи в формате шарда. Список канала sc — 50 структур; группа a — первые 25 (как в production), группа j — все 50
    (повтор j1). 3p: истинная PubChem — на 0–3-м месте обхода sc и в первых 10 обхода f·z, её s1 = s1 лучшей строки пула +
    truth_s1. Ложные PubChem: «ядро» (места 0–9 sc) — s1 = лучшая + decoy_core_s1; «популярные» (места 10–49 sc, в обходе
    f·z — после 25-го) — лучшая + popular_s1: их берёт j1. Группа ax (3p, истинная среди первых 25): первые 25 списка без
    истинной; у ложных s1 выше на ax_shift (истинная больше не отнимает у них fz_top / fz_gap)."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        cls = (1, 2, 3, 3)[i % 4]
        nb = 30
        b_key = np.array([f"B{i}_{j}" for j in range(nb)], object)
        b_s = np.sort(rng.normal(0, 1, nb))[::-1]
        b_lab = np.zeros(nb, np.int8)
        if cls in (1, 2):
            b_lab[0 if rng.random() < 0.6 else int(rng.integers(1, 5))] = 1
        is3p = cls == 3 and i % 8 != 2
        pkeys = [f"P{i}_{j}" for j in range(50)]
        if is3p:
            pkeys[int(rng.integers(0, 4))] = f"T{i}"
        core = pkeys[:10]
        fz_order = list(rng.permutation(core)) + pkeys[10:][::-1]
        top = float(b_s[0])
        s1_of = {}
        for j, k in enumerate(pkeys):
            s1_of[k] = top + (truth_s1 if k.startswith("T") else (decoy_core_s1 - rng.uniform(0, 1) if j < 10 else popular_s1))
        bs1 = list(b_s + rng.normal(0, 0.01, nb))
        bpop = list(rng.uniform(0, 3, nb))
        pc_pop = [1.0 if j < 10 else 6.0 for j in range(50)]

        def grp(g, keys, shift=0.0):
            return {f"{g}_key": list(b_key) + keys, f"{g}_s": bs1 + [s1_of[k] + shift for k in keys],
                    f"{g}_pid": list(range(nb)) + [pcrank.PC_PID] * len(keys),
                    f"{g}_lab": list(b_lab) + [int(k.startswith("T")) for k in keys],
                    f"{g}_pop": bpop + [pc_pop[pkeys.index(k)] for k in keys],
                    f"{g}_rsc": [-1] * nb + [pkeys.index(k) if g != "ax" else j for j, k in enumerate(keys)]}

        rec = dict(gid=i, cls=cls, cls_req=cls, sid=i, key=f"S{i:05d}", key_v14=f"T{i}", mode=("enveda", "np")[i % 2],
                   is_np=bool(i % 2), lib_max=lib_known if cls == 1 else 0.3, pc_fz_top=100.0, best_pool_fz=0.0, pc_S=3.0,
                   pc_top_pop=1.0, truth_in_window=bool(is3p) if cls == 3 else None, truth_pop=0.5 if i % 3 else 4.0,
                   truth_pass2=bool(is3p), sec_base=10.0, sec_pc=3.0, sec_entries=1.0, sec_aug=5.0, sec_j=5.0,
                   sec_ax=5.0 if is3p else None, sec_total=24.0, plan="synth", n_sc=25,
                   b_key=b_key, b_s=b_s, b_pid=np.arange(nb), b_lab=b_lab, b_pop=rng.uniform(0, 3, nb),
                   **grp("a", pkeys[:25]), **grp("j", pkeys),
                   pc_key=pkeys, pc_sc=list(np.linspace(5, 0, 50)), pc_fz=list(np.linspace(100, 50, 50)), pc_pop=pc_pop,
                   pc_lab=[int(k.startswith("T")) for k in pkeys],
                   pcf_key=fz_order, pcf_fz=list(np.linspace(100, 50, 50)), pcf_lab=[int(k.startswith("T")) for k in fz_order])
        rec["a_rfz"] = [-1] * nb + [fz_order.index(k) for k in pkeys[:25]]
        rec["j_rsc"] = [-1] * nb + list(range(50))
        if is3p:
            rec.update(grp("ax", [k for k in pkeys if not k.startswith("T")][:25], ax_shift), ax_run=True, ax_exact=True)
        else:
            rec.update(ax_run=False, ax_exact=True)
        recs.append(rec if raw else pcrank.as_record(rec))
    return recs


def test_policies_on_synthetic_record():
    r = [x for x in synth_records(16) if x["cls"] == 3 and x["truth_in_window"]][0]
    t = f"T{r['gid']}"
    base = pcrank.pol_base(r)
    assert base[0] == r["b_key"][0] or base[0] in set(r["b_key"])
    e = pcrank.pol_e006(r)                                                   # rel 100: мягкие слоты, без продвижения
    assert e[3] == r["pc_key"][0] and pcrank.rr_of(e, r["truth_keys"]) <= 0.25
    j = pcrank.pol_joint(r, n_pc=10, delta=0.0)
    assert j[0] == t and pcrank.rr_of(j, r["truth_keys"]) == 1.0
    assert t not in pcrank.pol_joint(r, n_pc=10, delta=-10.0)[:1]
    assert sum(k.startswith("P") for k in pcrank.pol_joint(r, n_pc=5, delta=0.0)) <= 5     # в порядке — первые 5 списка
    f = pcrank.pol_frozen(r, n_pc=10, delta=0.0)
    assert f[0] == t
    assert pcrank.pol_promote_rank(r, theta=0.0)[0] == t and pcrank.pol_promote_rank(r, theta=5.0)[0] != t
    assert pcrank.pol_reorder(r)[3] == t                                     # список по s1, слот 4
    assert pcrank.pol_oracle_switch(r)[0] == t
    s = pcrank.strip_pc_truth(r)                                             # 3x: истинной PubChem больше нет
    assert t not in s["truth_keys"] and t not in set(s["a_key"]) and t not in set(s["pc_key"]) and s["derived_exact"]
    assert pcrank.rr_of(pcrank.pol_joint(s, n_pc=10), s["truth_keys"]) == 0.0
    assert (s["a_rsc"][s["a_pid"] == pcrank.PC_PID] >= 0).all() and len(s["pc_key"]) == 49
    assert list(s["a_key"]) == list(r["ax_key"]) and np.array_equal(s["a_s"], r["ax_s"])   # группа — прогон ax
    assert t not in set(s["j_key"]) and len(s["j_key"]) == len(r["j_key"]) - 1
    r1 = [x for x in synth_records(16) if x["cls"] == 1][0]
    assert pcrank.pol_j1(r1)[0].startswith("P")                             # «популярные» ложные PubChem наверху
    assert all(k.startswith("B") for k in pcrank.pol_joint(r1, n_pc=10)[:20])   # ядро ниже строк пула


def test_gate_closed_keeps_e006():
    r = synth_records(8, lib_known=0.95)[0]                                  # класс 1, lib_max ≥ 0.9
    assert pcrank.pol_joint(r, n_pc=25, delta=10) == pcrank.pol_e006(r) == pcrank.pol_base(r)


def test_evaluate_go_on_helpful_ranker():
    recs = pcrank.expand_records(synth_records(600))
    assert sum(bool(r["bucket"] == "3x" and r.get("derived")) for r in recs) > 0
    rep = pcrank.evaluate(recs, n_boot=200)
    v = rep["verdict"]
    assert rep["delta"]["j1"]["e006"]["native"]["delta"] <= pcrank.GO_J1_MAX     # j1 вредит — вред LB повторён
    assert v["go"], v
    assert v["candidate"] in pcrank.PCRANK_FAMILIES and v["gates"]["G4_j1"]["status"] == "reproduced"
    assert all(p["n_pc"] in pcrank.GRID_NPC and "order" not in p for p in v["chosen"])
    o = rep["policies"]["oracle_switch"]["wmrr"]
    assert o >= max(rep["policies"]["e006"]["wmrr"], rep["policies"]["base"]["wmrr"]) - 1e-9
    assert rep["pc_source"]["n"] > 0 and rep["pc_source"]["sc"]["rec@5"] == 1.0
    wc = rep["pc_source"]["w3p_check"]                                       # 0.037 / MRR списка ≈ доля 3p
    assert wc["f_pc_implied"] == pytest.approx(pcrank.LB_PROBE_PC / rep["pc_source"]["sc"]["mrr@25"])
    assert "w3p=implied" in v["gates"]["G3_robust"]["scenarios"]
    assert rep["counts_native"]["3x"] == 75 and rep["derived_3x"] == 225 and rep["derived_approx"] == 0
    d = rep["delta"][v["candidate"]]["e006_tuned"]
    assert set(d["by_3x"]) == {"native", "derived"} and "native" in d and "base" in rep["delta"][v["candidate"]]
    md = pcrank.report_md(rep)
    assert "Вердикт: GO" in md


def test_evaluate_nogo_when_ranker_useless_or_harmful():
    rep = pcrank.evaluate(pcrank.expand_records(synth_records(600, truth_s1=-3.0)), n_boot=200)
    assert not rep["verdict"]["go"] and not rep["verdict"]["gates"]["G1_gain"]["ok"]
    rep = pcrank.evaluate(pcrank.expand_records(synth_records(600, popular_s1=-3.0)), n_boot=200)
    assert not rep["verdict"]["gates"]["G4_j1"]["ok"] and not rep["verdict"]["go"]   # j1 не вредит — не верим


def test_verdict_needs_class3_data():
    """Записи только классов 1/2 (нет 3p и родных 3x): вердикт о PubChem не выносится (G0), даже если остальное «ок»."""
    recs = pcrank.expand_records([r for r in synth_records(400) if r["cls"] in (1, 2)])
    rep = pcrank.evaluate(recs, n_boot=50)
    g = rep["verdict"]["gates"]
    assert not rep["verdict"]["go"] and not g["G0_data"]["ok"] and g["G0_data"]["n_3p"] == 0
    assert not g["G1_gain"]["ok"]                                            # Δ на 3p нет → G1 не пройден


def test_j1_gate_magnitude():
    assert pcrank.j1_gate(-0.05) == (True, "reproduced")
    assert pcrank.j1_gate(pcrank.GO_J1_MAX) == (True, "reproduced")
    assert pcrank.j1_gate(-0.002) == (False, "inconclusive")              # знак есть, величины нет — NO-GO
    assert pcrank.j1_gate(0.0) == (False, "contradicts") and pcrank.j1_gate(None)[0] is False


def test_derived_3x_exact_vs_approx():
    """Производная 3x: при прогоне ax — его группа (s1 ложных посчитан без истинной); без ax и с истинной среди строк
    PubChem — приближение, которое expand_records по умолчанию не берёт."""
    r = [x for x in synth_records(16, raw=True) if x["cls"] == 3 and x["truth_in_window"]][0]
    ex = pcrank.strip_pc_truth(pcrank.as_record(r))
    dec = ex["a_pid"] == pcrank.PC_PID
    assert ex["derived_exact"] and dec.sum() == 25                           # 26-я структура списка вошла в группу
    r_old = {k: v for k, v in r.items() if not k.startswith("ax_")}          # старый шард без ax
    ap = pcrank.strip_pc_truth(pcrank.as_record(r_old))
    assert not ap["derived_exact"] and (ap["a_pid"] == pcrank.PC_PID).sum() == 24
    top_ex = ex["a_s"][dec].max()
    top_ap = ap["a_s"][ap["a_pid"] == pcrank.PC_PID].max()
    assert top_ex == pytest.approx(top_ap + 0.3)                             # приближение занижало лучшую ложную
    assert len([q for q in pcrank.expand_records([pcrank.as_record(r_old)]) if q.get("derived")]) == 0
    assert len([q for q in pcrank.expand_records([pcrank.as_record(r_old)], approx_derived=True) if q.get("derived")]) == 1
    nt = dict(r_old, a_lab=[0] * len(r_old["a_lab"]))                       # истинной среди строк PubChem не было
    assert pcrank.strip_pc_truth(pcrank.as_record(nt))["derived_exact"]


def test_load_records_refuses_mixed_and_colliding(tmp_path):
    def dump(recs, name, **upd):
        p = tmp_path / name
        pd.DataFrame([{k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in dict(r, **upd).items()}
                      for r in recs]).to_parquet(p)
        return p

    raw = synth_records(12, raw=True)
    a = dump(raw[:6], "pcrank_groups_s0.parquet")
    dump(raw[:6], "copy_s0.parquet")                                           # тот же шард дважды — повторы снимаются
    assert len(pcrank.load_records([str(a), str(tmp_path / "copy_s0.parquet")])) == 6
    dev = dump([dict(r, key=f"D{i}") for i, r in enumerate(raw[:6])], "dev_s0.parquet", plan="dev")
    with pytest.raises(ValueError, match="разных прогонов"):
        pcrank.load_records([str(a), str(dev)])
    with pytest.raises(ValueError, match="повтор gid"):                       # даже с allow_mixed: gid совпали
        pcrank.load_records([str(a), str(dev)], allow_mixed=True)
    other = dump([dict(r, key=f"Z{i}") for i, r in enumerate(raw[:6])], "rerun_s0.parquet")
    with pytest.raises(ValueError, match="повтор gid"):
        pcrank.load_records([str(a), str(other)])


def test_e006_filter_uses_full_base():
    """Яч. 22: структура PubChem, ключ которой есть в BASE на местах 26–60, в слоты не идёт."""
    base = [f"B{i}" for i in range(60)]
    f, d = pcrank.e006_final(base, ["B40", "X"], 0.5, 100, 1, 0)
    assert d == "gentle" and f[3] == "X" and "B40" not in f and len(f) == 25
    r = synth_records(4)[2]
    assert len(pcrank.base_keys(r)) == 30 and len(pcrank.pol_e006(r)) == 25


def test_channel_entries_skip_generated_twins(pw):
    W = pw["W"]
    lst = [dict(smiles=W.P.smiles[p], key=W.P.key[p], lab=0) for p in range(6)]
    cache = {}
    ents, info, cnt = pcrank.channel_entries(lst, 4, {lst[1]["key"]}, W.P.bits, cache)
    assert [e["key"] for e in ents] == [lst[i]["key"] for i in (0, 2, 3)] and cnt["gen_dup"] == 1
    assert set(info) == {lst[i]["key"] for i in (0, 2, 3)} and len(cache) == 3
    ents2, _, _ = pcrank.channel_entries(lst, 6, set(), W.P.bits, cache)
    assert ents2[0] is ents[0] and len(ents2) == 6                           # кэш общий для прогонов запроса


def test_parity_gate():
    ok = {"train": {"n": 100, "fp_equal": 99, "frag_equal": 97}, "other": {"n": 100, "fp_equal": 10}}
    assert pcrank.parity_gate(ok, 0.95)["ok"]
    bad = {"train": {"n": 100, "fp_equal": 99, "frag_equal": 60}}
    assert not pcrank.parity_gate(bad, 0.95)["ok"]
    assert pcrank.parity_gate({"train": {"n": 5}}, 0.95)["checked"] is False   # мало строк — не проверяется
    assert pcrank.parity_gate(bad, 0.0)["ok"]


def test_eval_cli_wrapper_roundtrip(tmp_path):
    """Записи → parquet (как пишет шард) → scripts/pcrank_eval.py eval: чтение, None/NaN, отчёт и сводка."""
    raw = synth_records(120, raw=True)
    for r in raw[::5]:
        r.update(pc_fz_top=None, truth_pop=None, best_pool_fz=float("nan"))
    p = tmp_path / "pcrank_groups_s0.parquet"
    pd.DataFrame([{k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in raw]).to_parquet(p)
    recs = pcrank.load_records(str(p))
    assert len(recs) == 120 and recs[0]["pc_fz_top"] is None and recs[0]["truth_pop"] is None
    assert recs[0]["b_key"].dtype == object and recs[0]["a_rsc"].dtype == np.int64
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pcrank_eval.py"), "eval", "--groups", str(p), "--out",
                        str(tmp_path / "rep.json"), "--md", str(tmp_path / "rep.md"), "--boot", "20"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["n"] > 120 and "verdict" in rep and "Вердикт" in (tmp_path / "rep.md").read_text()


def test_crossfit_and_bootstrap():
    R = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    halves = np.array([0, 0, 1, 1])
    b = np.array(["3p"] * 4)
    rr, ch = pcrank.crossfit(R, halves, b, {"3p": 1.0})
    assert ch == [0, 1] and rr.tolist() == [0.0, 0.0, 0.0, 0.0]               # выбор по чужой половине — без оптимизма
    d = np.array([0.1] * 50 + [0.0] * 50)
    bb = np.array(["1"] * 50 + ["2"] * 50)
    r = pcrank.boot_delta(d, bb, {"1": 0.5, "2": 0.5}, 300, 0)
    assert r["delta"] == pytest.approx(0.05) and r["lo"] == pytest.approx(0.05) and r["hi"] == pytest.approx(0.05)
    w = pcrank.rec_weights(bb, {"1": 0.2, "2": 0.6, "3p": 0.2})
    assert w.sum() == pytest.approx(1.0) and w[0] == pytest.approx(0.25 / 50)  # пустая корзина — смесь нормируется


# ------------------------------------------------------------------------------------------- ранкер без cv-фолда
def test_train_ranker_excludes_cv_fold(pw):
    from casmi.e1 import rank

    with open(pw["ranker"], "rb") as f:
        RK = pickle.load(f)
    info = RK["pcrank"]
    assert RK["kind"] == "e1lite" and info["cv_fold"] == 0 and info["folds"] == 4
    G = pd.read_parquet(pw["rows"] / "groups_s0.parquet")
    folds = rank.cv_fold_of(G["key"].astype(str), 4)
    assert info["n_groups_held"] == int((folds == 0).sum()) > 0
    assert info["n_groups"] <= int(((folds != 0) & (G["n_pos"] > 0)).sum())
    assert pcrank.ranker_fold(pw["ranker"]) == info
    sc = pcrank.Scorer(str(pw["ranker"]))
    assert sc(np.zeros((3, len(FEATURES)), np.float32)).shape == (3,) and len(sc.meta["sha256"]) == 64


# -------------------------------------------------------------------------------------------- шард симуляции
def _run_args(pw, out, *extra, cv_fold="-1"):
    return ["run", "--work", str(pw["work"]), "--out", str(out), "--train", str(pw["train"]), "--bank", str(pw["bank"]),
            "--split", str(pw["split"]), "--exclude-keys", str(pw["excl"]), "--ranker", str(pw["ranker"]),
            "--pc-dir", str(pw["store_dir"]), "--pop-dir", str(pw["store_dir"]), "--pool-pop-dir", str(pw["store_dir"]),
            "--workers", "1", "--check-parity", "10", "--cv-fold", cv_fold, *extra]


def test_run_refuses_leaky_ranker(pw, tmp_path):
    with pytest.raises(AssertionError, match="утечка"):                     # ранкер без фолда 0, запросы — фолд 1
        pcrank.main(_run_args(pw, tmp_path / "o", "--n-queries", "2", "--dry-run", cv_fold="1"))
    with pytest.raises(AssertionError, match="утечка"):                     # запросы без ограничения фолда
        pcrank.main(_run_args(pw, tmp_path / "o", "--n-queries", "2", "--dry-run"))
    s = pcrank.main(_run_args(pw, tmp_path / "o", "--n-queries", "2", "--dry-run", cv_fold="0"))
    assert s == 0 and json.loads((tmp_path / "o" / "pcrank_s0.json").read_text())["universe"]["cv_fold"]["fold"] == 0


def test_run_refuses_bad_parity(pw, tmp_path):
    """Ворота паритета — до работников; сводка с parity_gate записана, прогон остановлен."""
    with pytest.raises(AssertionError, match="паритет"):
        pcrank.main(_run_args(pw, tmp_path / "o", "--n-queries", "2", "--allow-any-ranker", "--parity-min", "1.01",
                              "--parity-min-n", "1"))
    s = json.loads((tmp_path / "o" / "pcrank_s0.json").read_text())
    assert s["parity_gate"]["checked"] and not s["parity_gate"]["ok"] and "done" not in s


def test_run_shard_end_to_end(pw, tmp_path):
    out = tmp_path / "o"
    pcrank.main(_run_args(pw, out, "--n-queries", "8", "--class-mix", "0.2,0.2,0.6", "--allow-any-ranker"))
    s = json.loads((out / "pcrank_s0.json").read_text())
    assert s["done"] >= 4 and not s["errors"], s.get("err_examples")
    assert s["parity"] and s["parity_gate"]["ok"] and s["lib_max_aug_equal"] == 1.0   # библиотечный канал не задет
    assert s["ranker"]["sha256"] == pcrank.Scorer(str(pw["ranker"])).meta["sha256"] and s["n_sc"] == pcrank.N_SC
    recs = pcrank.load_records(str(out / "pcrank_groups_s*.parquet"))
    assert len(recs) == s["done"] and {r["plan"] for r in recs} == {s["plan"]}
    n_ax = 0
    for r in recs:
        assert len(r["b_key"]) == len(set(r["b_key"])) and (r["a_pid"] == pcrank.PC_PID).sum() == r["n_pc_rows"]
        assert r["n_pc_rows"] <= pcrank.N_SC and r["j_run"] and len(r["j_key"])
        pc_a = r["a_pid"] == pcrank.PC_PID
        assert set(r["a_rsc"][pc_a]) <= set(range(pcrank.N_SC))               # в группе — только первые n_sc списка sc
        assert not set(r["a_key"][pc_a]) & set(r["a_key"][r["a_pid"] == -1])   # без двойников генератора
        assert not set(r["pc_key"]) & set(pw["W"].P.key.tolist()) - {r["key"], r["key_v14"]}
        if r["cls"] == 3 and r["truth_in_window"]:
            assert r["key_v14"] in r["truth_keys"] and (r["pc_lab"].any() or r["pcf_lab"].any() or r["truth_rank_sc"] == -1)
        need_ax = r["cls"] == 3 and bool(r["pc_lab"][:pcrank.N_SC].any())
        assert r["ax_run"] == need_ax and r["ax_exact"]
        if need_ax:
            n_ax += 1
            pc_x = r["ax_pid"] == pcrank.PC_PID
            assert not r["ax_lab"][pc_x].any() and not set(r["ax_key"][pc_x]) & {r["key_v14"]}
            q = pcrank.strip_pc_truth(r)
            assert q["derived_exact"] and list(q["a_key"]) == list(r["ax_key"])
        if r["cls"] in (1, 2):
            assert not r["pc_lab"].any() or r["key_v14"] != r["key"]
    assert n_ax >= 1, "в игрушечном мире истинная класса 3 лежит в хранилище PubChem"
    rows = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("pcrank_rows_s0_p*.parquet"))])
    assert set(FEATURES) <= set(rows.columns) and {"gid", "is_pc", "s1", "label"} <= set(rows.columns)
    assert (rows.loc[rows["is_pc"] == 1, "is_gen"] == 0).all() and (rows.loc[rows["is_pc"] == 1, "lib_max"] == 0).all()
    rep = pcrank.evaluate(pcrank.expand_records(recs), n_boot=20)
    assert "verdict" in rep and rep["runtime"]["sec_base"]["p50"] > 0
    pcrank.main(["eval", "--groups", str(out / "pcrank_groups_s*.parquet"), "--out", str(tmp_path / "rep.json"),
                 "--md", str(tmp_path / "rep.md"), "--boot", "10"])
    assert json.loads((tmp_path / "rep.json").read_text())["n"] >= len(recs)
    pcrank.main(["shift", "--rows", str(out / "pcrank_rows_s0_p*.parquet"), "--out", str(tmp_path / "shift.json")])
    sh = json.loads((tmp_path / "shift.json").read_text())
    assert sh["n_pc"] > 0 and "fz_gap" in sh["features"]


def test_shift_report_detects_shift():
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(0, 1, (n, len(FEATURES))).astype(np.float32)
    is_pc = (np.arange(n) % 3 == 0).astype(np.int8)
    X[is_pc == 1, COL["fz_gap"]] += 2.0
    gid = np.arange(n) // 20
    label = np.zeros(n, np.int8)
    for g in range(n // 20):                     # чётные группы — истинная среди строк PubChem (3p), нечётные — среди пула
        rows_g = np.flatnonzero((gid == g) & (is_pc == (1 if g % 2 == 0 else 0)))
        label[rows_g[0]] = 1
    df = pd.DataFrame(X, columns=list(FEATURES)).assign(gid=gid, label=label, pid=np.where(is_pc, -2, 5),
                                                          is_pc=is_pc, s1=rng.normal(0, 1, n),
                                                          cls=np.where(gid % 2 == 0, 3, 1).astype(np.int8))
    rep = pcrank.shift_report(df)
    assert rep["top_smd"][0][0] == "fz_gap" and rep["adv_auc"] > 0.8 and len(rep["calibration"]) == 10
    cs = rep["calibration_sets"]
    assert cs["n_groups_pc"] == 15 and cs["n_groups_pool"] == 15 and "описательно" in rep["note"]
    assert sum(b["n_pc"] for b in rep["calibration"]) == cs["n_rows_pc"]
    assert sum(b["n_pool"] for b in rep["calibration"]) == cs["n_rows_pool"]
    assert pcrank.ks_stat(np.zeros(5), np.ones(5)) == 1.0 and pcrank.auc([0, 1], [0.1, 0.9]) == 1.0


# ---------------------------------------------------------------------------------------------- сборщик кернелов
def _load_builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("prepare_kaggle_pcrank", ROOT / "scripts" / "prepare_kaggle_pcrank.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_prepare_kaggle_pcrank_kernels(tmp_path):
    m = _load_builder()
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "metric_key": ["KEYAAAAAAAAAAA"]}).to_csv(ans, index=False)
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "2", "--n-queries", "10", "--answers", str(ans), "--eval"])
    for k in (0, 1):
        d = tmp_path / f"casmi-pcrank-s{k}"
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["id"] == f"u/casmi-pcrank-s{k}" and not meta["enable_gpu"] and not meta["enable_internet"]
        assert "dmitriigluzdov/casmi26-pubchem-popularity-prior" in meta["dataset_sources"]
        assert "u/casmi-e1fpnet-hs0" in meta["kernel_sources"] and "u/casmi-e1sim-s5" in meta["kernel_sources"]
        src = (d / "run.py").read_text()
        compile(src, "run.py", "exec")
        assert f"SHARD = {k}" in src and "KEYAAAAAAAAAAA" in src
        for mod in m.EMBED:
            assert m.sha(mod) in src
    ev = json.loads((tmp_path / "casmi-pcrank-eval" / "kernel-metadata.json").read_text())
    assert ev["kernel_sources"] == ["u/casmi-pcrank-s0", "u/casmi-pcrank-s1"] and not ev["competition_sources"]
    ev_src = (tmp_path / "casmi-pcrank-eval" / "run.py").read_text()
    assert "ALLOW_MIXED_RANKERS = False" in ev_src and "разными ранкерами" in ev_src
    assert "ворота паритета" in (tmp_path / "casmi-pcrank-s0" / "run.py").read_text()
    m.main(["--user", "u", "--root", str(tmp_path), "--dev", "--answers", str(ans)])
    assert (tmp_path / "casmi-pcrank-dev" / "run.py").exists()


def test_pcrank_kernel_runs_locally(pw, tmp_path):
    """run.py шарда на поддельном /kaggle/input: код (src/casmi), пул, train.parquet, hs0 (H, e1_split), строки батча 1
    симуляции (casmi-e1sim-s0), хранилище и популярность PubChem; затем кернел оценки по его выходу."""
    m = _load_builder()
    inp = tmp_path / "input"
    (inp / "code").mkdir(parents=True)
    (inp / "code" / "casmi").symlink_to(ROOT / "src" / "casmi")
    (inp / "pool").symlink_to(pw["pool_dir"])
    (inp / "comp").mkdir()
    (inp / "comp" / "train.parquet").symlink_to(pw["train"])
    (inp / "comp" / "test.parquet").write_bytes(b"")
    (inp / "hs0" / "H").mkdir(parents=True)
    for f in ("holdout_H.pt", "holdout_H.json"):
        (inp / "hs0" / "H" / f).symlink_to(pw["bank"].parent / f)
    (inp / "hs0" / "e1_split.parquet").symlink_to(pw["split"])
    (inp / "casmi-e1sim-s0").symlink_to(pw["rows"])
    (inp / "pop" / "casmi26-pubchem-tier").mkdir(parents=True)
    for f in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        (inp / "pop" / "casmi26-pubchem-tier" / f).symlink_to(pw["store_dir"] / f)
    for f in ("pc_lsid.npy", "pc_lpmid.npy", "pool_lsid.npy", "pool_lpmid.npy"):
        (inp / "pop" / f).symlink_to(pw["store_dir"] / f)
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "metric_key": ["KEYAAAAAAAAAAA"]}).to_csv(ans, index=False)
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "1", "--n-queries", "6", "--answers", str(ans),
            "--workers", "1", "--hours", "0.5", "--no-splits", "--cv-fold", "-1", "--rank-shards", "1",
            "--rank-args", "--rounds 5 --seeds 0 --params '{\"min_data_in_leaf\": 2, \"num_leaves\": 7}'", "--eval",
            "--extra", "--check-parity 5 --class-mix 0.2,0.2,0.6"])
    outd = tmp_path / "working"
    outd.mkdir()
    (tmp_path / "tmp").mkdir()
    env = dict(PCRANK_INPUT=str(inp), PCRANK_OUT=str(outd), PCRANK_TMP=str(tmp_path / "tmp"), PATH="/usr/bin:/bin",
               HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-pcrank-s0" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads((outd / "pcrank_s0.json").read_text())
    assert s["done"] >= 3 and not s["errors"]
    assert not list(outd.glob("**/pool_meta.parquet"))
    ev_in = tmp_path / "ev_in"
    (ev_in / "casmi-pcrank-s0").mkdir(parents=True)
    for p in outd.iterdir():
        if p.is_file():
            (ev_in / "casmi-pcrank-s0" / p.name).symlink_to(p)
    (ev_in / "code").symlink_to(inp / "code")
    evo = tmp_path / "ev_out"
    evo.mkdir()
    env.update(PCRANK_INPUT=str(ev_in), PCRANK_OUT=str(evo))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-pcrank-eval" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (evo / "pcrank_report.json").exists() and (evo / "pcrank_report.md").exists()


def test_eval_kernel_refuses_mixed_rankers(tmp_path):
    """Кернел оценки: шарды с разными sha256 ранкера — отказ до оценки."""
    m = _load_builder()
    m.main(["--user", "u", "--root", str(tmp_path), "--shards", "2", "--eval-only"])
    inp = tmp_path / "in"
    (inp / "code").mkdir(parents=True)
    (inp / "code" / "casmi").symlink_to(ROOT / "src" / "casmi")
    raw = synth_records(4, raw=True)
    for k in (0, 1):
        d = inp / f"casmi-pcrank-s{k}"
        d.mkdir()
        pd.DataFrame([{a: (list(b) if isinstance(b, np.ndarray) else b) for a, b in r.items()} for r in raw]).to_parquet(
            d / f"pcrank_groups_s{k}.parquet")
        (d / f"pcrank_s{k}.json").write_text(json.dumps(dict(plan="p", ranker=dict(sha256=f"sha{k}"))))
    outd = tmp_path / "out"
    outd.mkdir()
    (tmp_path / "tmp").mkdir()
    env = dict(PCRANK_INPUT=str(inp), PCRANK_OUT=str(outd), PCRANK_TMP=str(tmp_path / "tmp"), PATH="/usr/bin:/bin",
               HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-pcrank-eval" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode != 0 and "разными ранкерами" in r.stderr, r.stdout[-2000:] + r.stderr[-2000:]
    assert not (outd / "pcrank_report.json").exists()
