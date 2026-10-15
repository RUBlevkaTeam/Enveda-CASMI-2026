"""PubChem-канал на нашем FPNet (casmi.pubchem_channel, scripts/pc_channel_runner.py) на игрушечных входах:
окна хранилища, f·z, список и величины гейта, калибровка шкалы, формат выхода pc_runner, раннер подпроцессом."""
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import prepare_kaggle_pcchan as kp  # noqa: E402

from casmi import pubchem_channel as pcc  # noqa: E402
from casmi.metric import metric_ik14  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
GLU, FRU, INO, GLUP = "OCC(O)C(O)C(O)C(O)C=O", "OCC1OC(CO)(O)C(O)C1O", "OC1C(O)C(O)C(O)C(O)C1O", "OCC1OC(O)C(O)C(O)C1O"
FRU2 = "OCC1(O)OC(CO)C(O)C1O"                      # та же структура, что FRU, другой записью — один ключ
FRUP = "OCC1(O)OCC(O)C(O)C1O"                      # фруктопираноза: delta игрушечного хранилища
ASP, CAF = "CC(=O)OC1=CC=CC=C1C(=O)O", "OC(=O)C=CC1=CC(O)=C(O)C=C1"
M_HEX = kp._mass(GLU)


def bits(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=pcc.N_BITS)
    return np.flatnonzero(g.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles)))


def z_for(smiles, hi=3.0, lo=-2.0):
    """Логиты, при которых smiles — самая правдоподобная структура (её биты +hi, остальные lo)."""
    z = np.full(pcc.N_BITS, lo, np.float32)
    z[bits(smiles)] = hi
    return z


def make_store(smiles, pop=None):
    """Хранилище в порядке массы; неразборчивый SMILES кладётся на массу гексоз (внутрь окна)."""
    mass = np.array([kp._mass(s) if kp._mass(s) < 999 else M_HEX for s in smiles])
    o = np.argsort(mass, kind="stable")
    raw = [smiles[i].encode() for i in o]
    off = np.concatenate([[0], np.cumsum([len(b) for b in raw])]).astype(np.int64)
    buf = np.frombuffer(b"".join(raw), np.uint8)
    if pop is None:
        return pcc.PcStore(mass[o], off, buf), [smiles[i] for i in o]
    pop = np.asarray(pop, np.float16)[o]
    return pcc.PcStore(mass[o], off, buf, pop, np.zeros_like(pop)), [smiles[i] for i in o]


def make_pool(smiles):
    df = pd.DataFrame({"smiles": smiles, "mass": [kp._mass(s) for s in smiles]}).sort_values("mass", kind="stable")
    return pcc.PoolIndex(df["mass"], df["smiles"], [metric_ik14(s) for s in df["smiles"]])


# ------------------------------------------------------------------------------------------------ хранилище, f·z
def test_store_window_smiles_pop():
    hexa = "CCCCCCCCCCCCCCCC"
    st, order = make_store([GLU, "CCO", FRU, hexa], pop=[1.0, 2.0, 3.0, 4.0])
    a, b = st.window(M_HEX, 10.0)
    assert sorted(st.smiles(a, b)) == sorted([GLU, FRU])
    assert sorted(st.pop(a, b).tolist()) == [1.0, 3.0]
    a, b = st.window(kp._mass(hexa), 10.0)                # последняя строка: смещение n + 1
    assert st.smiles(a, b) == [hexa] and b == len(order) and order[-1] == hexa
    st2 = pcc.PcStore(st.mass, st.off[:-1], st.buf)        # только начала строк — конец добавляется
    assert st2.smiles(a, b) == [hexa] and not st2.has_pop and st2.pop(a, b).tolist() == [0.0]
    assert st.smiles(*st.window(100.0, 10.0)) == []


def test_fz_scores_match_bits_and_nan():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, pcc.N_BITS).astype(np.float32)
    fz = pcc.fz_scores([GLU, "C1CC(", ASP], z)
    assert fz[0] == pytest.approx(float(z[bits(GLU)].astype(np.float64).sum()))
    assert math.isnan(fz[1]) and fz[2] == pytest.approx(float(z[bits(ASP)].sum()), rel=1e-6)
    # таутомер: биты каноничного таутомера (как morgan2048_taut)
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    enol = "CC(O)=CC(C)=O"
    can = Chem.MolToSmiles(rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.MolFromSmiles(enol)))
    assert pcc.fz_scores([enol], z, taut=True)[0] == pytest.approx(float(z[bits(can)].sum()), rel=1e-6)


# ------------------------------------------------------------------------------------------------ одна молекула
def test_run_molecule_list_and_gate_quantities():
    st, _ = make_store([GLU, FRU, FRU2, INO, GLUP, "C1CC(", ASP, CAF])
    pool = make_pool([GLUP, "CCCCCC"])
    z = z_for(GLU)
    cfg = pcc.ChannelCfg(pop_lam=0.25)
    rec, d = pcc.run_molecule(z, M_HEX, [st], pool, cfg)
    assert rec["pc"][0] == GLU                              # правильная структура вне пула — первой
    keys = [metric_ik14(s) for s in rec["pc"]]
    assert rec["pc_keys"] == keys and len(set(keys)) == len(keys)            # без повторов ключа (FRU = FRU2)
    assert metric_ik14(GLUP) not in keys and d["n_in_pool"] == 1             # структура пула исключена
    assert set(rec["pc"]) <= {GLU, FRU, FRU2, INO} and len(rec["pc"]) == 3
    fz = dict(zip([GLU, FRU, FRU2, INO, GLUP], pcc.fz_scores([GLU, FRU, FRU2, INO, GLUP], z)))
    assert rec["fz_top"] == pytest.approx(fz[GLU])                           # лучшая вне пула по f·z
    assert rec["best_pool_fz"] == pytest.approx(fz[GLUP])                    # пул в окне: только GLUP
    sc = np.array([fz[s] for s in (GLU, FRU, FRU2, INO, GLUP)])
    zf = (sc - sc.mean()) / (sc.std() + 1e-9)                                # z внутри короткого списка (без «C1CC(»)
    assert rec["S"] == pytest.approx(zf[0]) and rec["pc_fz"][0] == rec["S"] and rec["top_pop"] == 0.0
    assert d["n_window"] == 6 and d["n_pass1"] == 5 and d["n_pass2"] == 5 and d["n_listed"] == 3


def test_run_molecule_popularity_prior_and_union():
    st, _ = make_store([GLU, FRU, INO], pop=[0.0, 0.0, 40.0])
    pool = make_pool(["CCCCCC"])
    z = z_for(GLU)
    rec, _ = pcc.run_molecule(z, M_HEX, [st], pool, pcc.ChannelCfg(pop_lam=0.25))
    assert rec["pc"][0] == INO and rec["top_pop"] == pytest.approx(40.0)    # популярность перевешивает z-оценку
    assert rec["fz_top"] == pytest.approx(pcc.fz_scores([GLU], z)[0])        # гейт — по f·z, без популярности
    assert math.isnan(rec["best_pool_fz"])                                   # пула нет даже в ±30 ppm
    rec0, _ = pcc.run_molecule(z, M_HEX, [st], pool, pcc.ChannelCfg(pop_lam=0.0))
    assert rec0["pc"][0] == GLU
    # короткий список n1 = 1: популярная структура попадает только через объединение
    rec1, d1 = pcc.run_molecule(z, M_HEX, [st], pool, pcc.ChannelCfg(n1=1, pop_union=1))
    assert d1["n_pass2"] == 2 and set(rec1["pc"]) == {GLU, INO}
    rec2, d2 = pcc.run_molecule(z, M_HEX, [st], pool, pcc.ChannelCfg(n1=1, pop_union=0))
    assert d2["n_pass2"] == 1 and rec2["pc"] == [GLU]


def test_run_molecule_empty_and_all_in_pool_and_delta():
    st, _ = make_store([GLU, ASP])
    rec, d = pcc.run_molecule(z_for(GLU), 300.0, [st], make_pool(["CCCCCC"]), pcc.ChannelCfg())
    assert rec["pc"] == [] and rec["S"] is None and rec["fz_top"] is None and d["n_window"] == 0
    rec, d = pcc.run_molecule(z_for(GLU), M_HEX, [st], make_pool([GLU]), pcc.ChannelCfg())
    assert rec["pc"] == [] and rec["S"] == 0.0 and rec["fz_top"] is None and d["n_in_pool"] == 1
    delta, _ = make_store([FRU])                            # вторая часть хранилища (delta_pc_*) — в том же окне
    rec, _ = pcc.run_molecule(z_for(FRU), M_HEX, [st, delta], make_pool([GLU]), pcc.ChannelCfg())
    assert rec["pc"] == [FRU]


def test_run_molecule_popularity_per_store_and_z_length():
    st, _ = make_store([GLU, FRU], pop=[0.0, 0.0])
    delta, _ = make_store([INO])                            # delta без delta_pc_lsid: популярность — нули
    st_pop, _ = make_store([GLU, FRU], pop=[0.0, 40.0])
    pool = make_pool(["CCCCCC"])
    rec, _ = pcc.run_molecule(z_for(GLU), M_HEX, [st_pop, delta], pool, pcc.ChannelCfg())
    assert rec["pc"][0] == FRU and rec["top_pop"] == pytest.approx(40.0)   # популярность основной части не выключена
    assert INO in rec["pc"]
    rec, _ = pcc.run_molecule(z_for(GLU), M_HEX, [st, delta], pool, pcc.ChannelCfg(n1=1, pop_union=1))
    assert rec["pc"][0] == GLU
    with pytest.raises(ValueError, match="логиты"):
        pcc.run_molecule(np.zeros(100, np.float32), M_HEX, [st], pool, pcc.ChannelCfg())


def test_best_pool_fz_fallback_window():
    pool = make_pool([GLU])
    z = z_for(GLU)
    off = M_HEX * (1 + 20e-6)                                # 20 ppm от пула: окно 10 пусто, 30 — нет
    bp, n, ppm = pcc.best_pool_fz(z, off, pool, pcc.ChannelCfg())
    assert n == 1 and ppm == 30.0 and bp == pytest.approx(pcc.fz_scores([GLU], z)[0])
    assert math.isnan(pcc.best_pool_fz(z, M_HEX * 1.001, pool, pcc.ChannelCfg())[0])


def test_molecule_targets_adducts_and_median():
    m = kp._mass(GLU)
    t = pd.DataFrame({"molecule_id": ["a", "a", "a", "b", "c"],
                      "precursor_mz": [m + kp.PROTON, m - kp.PROTON, m + kp.PROTON + 0.5, 100.0, 50.0],
                      "adduct": ["[M+H]+", "[M-H]-", "[M+H]+", "[M+Xx]+", "[M+Na]+"]})
    tg = pcc.molecule_targets(t)
    assert list(tg) == ["a", "c"] and tg["a"] == pytest.approx(m, abs=1e-4)     # медиана; неразобранный аддукт — мимо


# ------------------------------------------------------------------------------------------------ гейт, калибровка
def rec_(fz_top, bp, S=3.0, pop=1.0, pc=("X",)):
    return dict(pc=list(pc), pc_fz=[S] * len(pc), pc_keys=["k"] * len(pc), fz_top=fz_top, S=S, top_pop=pop,
                best_pool_fz=bp)


def test_gate_stats_mirror_merge_cell():
    recs = {"none": rec_(None, 1.0, pc=()), "lib": rec_(900.0, 0.0), "agg": rec_(700.0, 0.0),
            "gentle_promo": rec_(200.0, 0.0), "gentle": rec_(100.0, 0.0), "s_promo": rec_(0.0, 0.0, S=7.0, pop=5.0),
            "s_lowpop": rec_(0.0, 0.0, S=7.0, pop=4.9), "nopool": rec_(-5.0, float("nan")),
            "fallback": dict(rec_(None, 0.0), pc_fz=[650.0])}
    st = pcc.gate_stats(recs, {"lib": 0.95, "agg": 0.5})
    assert (st["no_pc"], st["untouched"], st["aggressive"], st["gentle"]) == (1, 1, 3, 4)
    assert st["promoted"] == 5                     # agg, gentle_promo, s_promo, nopool (rel 1e9), fallback (pc_fz[0])
    assert pcc.gate_stats(recs, {"lib": 0.95}, dict(rel_promo=250.0))["promoted"] == 4    # E006: rel > 250
    assert pcc.gate_stats(recs, None)["promoted"] == 6 and pcc.gate_stats(recs, None)["untouched"] == 0


def test_gate_agreement_and_signature():
    ref = {"a": rec_(700.0, 0.0), "b": rec_(200.0, 0.0), "c": rec_(100.0, 0.0), "d": rec_(-50.0, 0.0)}
    ours = {"a": rec_(650.0, 0.0), "b": rec_(120.0, 0.0), "c": rec_(110.0, 0.0), "d": rec_(-90.0, 0.0)}
    ag = pcc.gate_agreement(ours, ref, sorted(ref))
    assert ag["n"] == 4 and ag["agree_aggressive"] == 1.0 and ag["agree_promoted"] == 0.75 and ag["both_promoted"] == 1
    assert ag["rel_spearman"] == pytest.approx(1.0) and ag["n_rel"] == 4
    meta = dict(cfg=asdict(pcc.ChannelCfg()), instr=None, name="fpnet", models=[0, 1],
                model_sha256={"fpnet_f0.pt": "x"}, paths=dict(delta=False, pc_dir="/a"))
    sig = pcc.run_signature(meta)
    assert "cfg.k" not in sig and sig["cfg.pool_ppm"] == [10.0, 30.0] and sig["delta"] is False
    k60 = pcc.run_signature(dict(meta, cfg=asdict(pcc.ChannelCfg(k=60))))
    assert pcc.signature_diff(sig, k60) == []                                # длина списка не влияет
    d = pcc.signature_diff(sig, pcc.run_signature(dict(meta, instr="other", cfg=asdict(pcc.ChannelCfg(taut_top=200)))))
    assert len(d) == 2 and d[0].startswith("cfg.taut_top") and d[1].startswith("instr")


def test_calibration_apply_maps_rel():
    cal = pcc.Calibration(rel_x=[0.0, 10.0, 40.0], rel_y=[0.0, 150.0, 600.0], fz_scale=15.0, s_shift=-1.0)
    for raw in (-5.0, 3.0, 10.0, 25.0, 80.0):
        r = rec_(raw + 7.0, 7.0)
        out = cal.apply(r)
        assert pcc.gate_rel(out) == pytest.approx(cal.rel(raw))     # rel ноутбука = g(rel_raw)
        assert out["best_pool_fz"] == pytest.approx(105.0) and out["S"] == pytest.approx(2.0)
        assert out["pc_fz"] == [2.0] and r["S"] == 3.0                # вход не меняется
    assert cal.rel(25.0) == pytest.approx(375.0) and cal.rel(-5.0) == pytest.approx(-75.0)
    assert cal.rel(80.0) == pytest.approx(1200.0)
    nb = cal.apply(rec_(5.0, float("nan")))
    assert math.isnan(nb["best_pool_fz"]) and nb["fz_top"] == pytest.approx(75.0) and pcc.gate_rel(nb) == pcc.REL_NO_POOL
    empty = cal.apply(rec_(None, 1.0, S=0.0, pc=()))
    assert empty["S"] == 0.0 and empty["fz_top"] is None
    ident = pcc.Calibration()
    r = rec_(12.5, 2.0)
    assert ident.apply(r) == r
    with pytest.raises(AssertionError):
        pcc.Calibration(rel_x=[0.0, 0.0], rel_y=[0.0, 1.0])


def synthetic_pair(n=200, scale=8.0, seed=0):
    """ref — шкала A+B; ours — та же величина / scale + шум, S смещена на +1.5."""
    rng = np.random.default_rng(seed)
    rel = rng.normal(300, 350, n)
    pop = rng.uniform(0, 9, n)
    zt = rng.normal(3.0, 1.2, n)
    ref, ours, lib = {}, {}, {}
    for i in range(n):
        m = f"p{i}"
        bp = rng.normal(1000, 500)
        ref[m] = rec_(bp + rel[i], bp, S=zt[i] + 0.25 * pop[i], pop=pop[i])
        bo = rng.normal(-50, 20)
        ours[m] = rec_(bo + rel[i] / scale + rng.normal(0, 3), bo, S=zt[i] + 1.5 + 0.25 * pop[i], pop=pop[i])
        lib[m] = 0.95 if i % 17 == 0 else 0.3
    ref["p_nopool"], ours["p_nopool"] = rec_(1.0, float("nan")), rec_(1.0, float("nan"))
    return ours, ref, lib


@pytest.mark.parametrize("mode", ["anchors", "quantiles"])
def test_fit_calibration_matches_gate_shares(mode):
    ours, ref, lib = synthetic_pair()
    cal = pcc.fit_calibration(ours, ref, lib, mode=mode)
    assert cal.s_shift == pytest.approx(-1.5, abs=0.3)
    i = cal.info
    n = i["n"]
    assert n == sum(1 for m in ours if lib.get(m, 0.0) < 0.9)
    if mode == "anchors":
        assert cal.rel_x[0] == 0.0 and cal.rel_y == [0.0, 150.0, 600.0]
        assert abs(i["ours_calibrated"]["share_aggressive"] - i["share_aggressive_ref"]) <= 1.5 / n
        assert abs(i["ours_calibrated"]["share_promoted"] - i["share_promoted_ref"]) <= 1.5 / n
    assert 5.0 < cal.fz_scale < 12.0                                        # масштаб близок к истинному 8
    assert np.all(np.diff(cal.rel_x) > 0) and np.all(np.diff(cal.rel_y) > 0)
    assert pcc.gate_rel(cal.apply(ours["p_nopool"])) == pcc.REL_NO_POOL
    with pytest.raises(ValueError):
        pcc.fit_calibration({m: ours[m] for m in list(ours)[:5]}, ref, lib)


def test_fit_calibration_degenerate_and_s_mode_none():
    ours, ref, lib = synthetic_pair(n=60, seed=1)
    cal = pcc.fit_calibration(ours, ref, None, s_mode="none")
    assert cal.s_shift == 0.0 and cal.info["n"] == 61
    neg = {m: dict(p, fz_top=p["best_pool_fz"] - 1000 - (p["fz_top"] - p["best_pool_fz"]) if p["fz_top"] else None)
           for m, p in ours.items()}                                         # монотонность обращена: t_pro ≥ t_agg
    cal2 = pcc.fit_calibration(neg, ref, None)
    assert "anchors" in cal2.info["mode"] and np.all(np.diff(cal2.rel_y) > 0)


# ------------------------------------------------------------------------------------------------ файлы, CLI
def test_write_outputs_interface_and_roundtrip(tmp_path):
    recs = {"m1": rec_(10.0, 4.0, pc=("CCO",)), "m2": rec_(None, float("nan"), S=None, pc=())}
    recs["m2"]["S"] = None
    cal = pcc.Calibration(rel_x=[0.0, 1.0], rel_y=[0.0, 100.0], fz_scale=100.0, s_shift=0.5)
    out = tmp_path / "pc_lists.json"
    res = pcc.write_outputs(out, recs, {"m1": {"n_window": 3}}, {"m1": 46.0, "m2": 60.0}, cal, dict(x=1))
    back = json.loads(out.read_text())
    assert all(list(v) == list(pcc.OUT_FIELDS) for v in back.values())
    assert back["m1"]["fz_top"] - back["m1"]["best_pool_fz"] == pytest.approx(600.0) and back["m1"]["target"] == 46.0
    assert back["m2"]["S"] is None and math.isnan(back["m2"]["best_pool_fz"]) and back == json.loads(json.dumps(res))
    assert pcc.diag_path(out).name == "pc_lists.diag.json"
    raw = pcc.load_raw(pcc.diag_path(out))
    assert raw["m1"]["fz_top"] == 10.0 and raw["m1"]["target"] == 46.0
    assert pcc.load_raw(out)["m1"]["fz_top"] == back["m1"]["fz_top"]      # выход без diag читается как есть
    cf = tmp_path / "c.json"
    cal.save(cf)
    assert pcc.Calibration.load(cf).rel(2.0) == pytest.approx(200.0)
    applied = tmp_path / "applied.json"
    subprocess.run([sys.executable, "-m", "casmi.pubchem_channel", "apply", "--ours", str(pcc.diag_path(out)),
                    "--calib", str(cf), "--out", str(applied)], check=True, capture_output=True)
    a = json.loads(applied.read_text())
    assert a["m1"] == back["m1"]


def test_load_ref_dump_and_calibrate_cli(tmp_path):
    ours, ref, lib = synthetic_pair(n=80, seed=2)
    dump = dict(pc_meta={m: {k: p[k] for k in ("fz_top", "best_pool_fz", "S", "top_pop")} for m, p in ref.items()},
                lists=dict(pubchem={m: p["pc"] for m, p in ref.items()}), lib_max=lib)
    dp = tmp_path / "pseudo_dump.json"
    dp.write_text(json.dumps(dump))
    r, lm = pcc.load_ref(dp)
    assert lm == lib and r["p1"]["fz_top"] == ref["p1"]["fz_top"] and r["p1"]["pc"] == ["X"]
    op = tmp_path / "ours.json"
    op.write_text(json.dumps(ours))
    cp = tmp_path / "calib.json"
    subprocess.run([sys.executable, "-m", "casmi.pubchem_channel", "calibrate", "--ours", str(op), "--ref", str(dp),
                    "--out", str(cp)], check=True, capture_output=True)
    cal = pcc.Calibration.load(cp)
    assert cal.info["n"] == sum(1 for m in ours if lib.get(m, 0.0) < 0.9) and cal.rel_y[-1] == 600.0
    assert "fit_cfg" not in cal.info and 0.0 <= cal.info["agreement"]["agree_promoted"] <= 1.0
    # из <out>.diag.json раннера: настройки прогона попадают в калибровку
    meta = dict(cfg=asdict(pcc.ChannelCfg(taut_top=200)), instr="other", name="fpnet", models=[0], model_sha256={},
                paths=dict(delta=True))
    dg = tmp_path / "ours.diag.json"
    dg.write_text(json.dumps(dict(meta=meta, mols={m: dict(raw=p, diag={}) for m, p in ours.items()})))
    subprocess.run([sys.executable, "-m", "casmi.pubchem_channel", "calibrate", "--ours", str(dg), "--ref", str(dp),
                    "--out", str(cp)], check=True, capture_output=True)
    fit = pcc.Calibration.load(cp).info["fit_cfg"]
    assert fit == pcc.run_signature(meta) and fit["cfg.taut_top"] == 200 and fit["instr"] == "other" and fit["delta"]


def test_source_mrr():
    answers = pd.DataFrame({"molecule_id": ["a", "b", "c", "d"], "smiles": [GLU, ASP, "*C", CAF]})
    lists = {"a": [FRU, GLU], "b": [ASP], "d": [GLU]}
    r = pcc.source_mrr(lists, answers)
    assert r["n"] == 3 and r["hits"] == 2 and r["top1"] == 1 and r["mrr"] == pytest.approx((0.5 + 1.0) / 3)


# ------------------------------------------------------------------------------------------------ все молекулы, раннер
@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return kp.make_toy_inputs(tmp_path_factory.mktemp("pcchan") / "input")


def test_run_channel_serial_equals_processes(toy):
    paths = dict(pc_dir=toy["pc_dir"], pop_dir=toy["pop_dir"], pool_meta=toy["pool_meta"], delta=True)
    tasks = [("g", M_HEX, z_for(GLU)), ("a", kp._mass(ASP), z_for(CAF)), ("x", 300.0, z_for(GLU))]
    cfg = pcc.ChannelCfg()
    r1, d1 = pcc.run_channel(tasks, paths, cfg, workers=1, log=lambda *a: None)
    r2, d2 = pcc.run_channel(tasks, paths, cfg, workers=2, log=lambda *a: None)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True) and list(r1) == ["g", "a", "x"]
    assert r1["g"]["pc"][0] == GLU and FRUP in r1["g"]["pc"]                             # delta в окне
    assert metric_ik14(ASP) not in r1["a"]["pc_keys"] and r1["a"]["pc"][0] == CAF        # аспирин (и его копия из delta) — в пуле
    assert r1["x"]["pc"] == [] and d1["x"]["n_window"] == 0
    r3, _ = pcc.run_channel(tasks, paths, cfg, workers=1, deadline_s=-1.0, log=lambda *a: None)
    assert r3 == {}

    def bad_key(s):                                   # сбой одной молекулы не роняет канал
        if s == CAF:
            raise RuntimeError("boom")
        return metric_ik14(s)
    r4, d4 = pcc.run_channel(tasks, paths, cfg, workers=1, log=lambda *a: None, key_fn=bad_key)
    assert list(r4) == ["g", "x"] and "boom" in d4["a"]["error"] and r4["g"] == r1["g"]


def test_runner_subprocess_interface(toy, tmp_path):
    out = tmp_path / "pc_lists.json"
    cal = pcc.Calibration(rel_x=[0.0, 1.0], rel_y=[0.0, 10.0], fz_scale=10.0, s_shift=0.0)
    cal.save(tmp_path / "calib.json")
    cmd = [sys.executable, str(ROOT / "scripts" / "pc_channel_runner.py"), "--code", str(ROOT / "src"),
           "--input", toy["root"], "--test", toy["test"], "--out", str(out), "--workers", "2", "--max-mols", "5",
           "--calib", str(tmp_path / "calib.json"), "--k", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "ВНИМАНИЕ — калибровка подобрана при других настройках" in r.stdout and "нет fit_cfg" in r.stdout
    res = json.loads(out.read_text())
    test = pd.read_parquet(toy["test"])
    assert list(res) == list(dict.fromkeys(test["molecule_id"]))[:5]
    assert all(list(v) == list(pcc.OUT_FIELDS) and v["pc"] and len(v["pc"]) == len(v["pc_keys"]) == len(v["pc_fz"])
               and len(v["pc"]) <= 2 for v in res.values())
    raw = pcc.load_raw(pcc.diag_path(out))
    for m, v in res.items():
        rr = raw[m]
        assert v["target"] == pytest.approx(rr["target"]) and v["pc"] == rr["pc"]
        if math.isfinite(rr["best_pool_fz"]) and rr["fz_top"] is not None:
            assert pcc.gate_rel(v) == pytest.approx(10.0 * (rr["fz_top"] - rr["best_pool_fz"]), rel=1e-6, abs=1e-6)
    meta = json.loads(pcc.diag_path(out).read_text())["meta"]
    assert meta["models"] == [0, 1] and meta["calib"]["fz_scale"] == 10.0 and meta["cfg"]["k"] == 2
    assert sorted(meta["model_sha256"]) == ["fpnet_f0.pt", "fpnet_f1.pt"] and meta["inputs"]["n_pool"] == 4
    assert meta["paths"]["models"].endswith("casmi-artifacts") and "popularity-prior" in meta["paths"]["pc_dir"]
    # калибровка с настройками этого прогона — без предупреждения; с другими и --strict-calib — падение до канала
    cal.info["fit_cfg"] = pcc.run_signature(meta)
    cal.save(tmp_path / "calib.json")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "ВНИМАНИЕ — калибровка" not in r.stdout, r.stderr[-3000:]
    assert json.loads(pcc.diag_path(out).read_text())["meta"]["calib_mismatch"] == []
    cal.info["fit_cfg"] = dict(pcc.run_signature(meta), instr="other")
    cal.save(tmp_path / "calib.json")
    out.unlink()
    r = subprocess.run(cmd + ["--strict-calib"], capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "instr" in r.stderr and not out.exists()


def test_kernel_builder_run_py(tmp_path):
    src = kp.build_run(workers=3, full_test=True, runner_args=["--delta"], calib='{"a": 1}', tier=True, deadline=60,
                       pseudo_taut=0)
    assert "WORKERS = 3" in src and "FULL_TEST = True" in src and "RUNNER_ARGS = ['--delta']" in src
    assert "TIER = True" in src and "DEADLINE = 60.0" in src and "PSEUDO_TAUT = 0" in src
    assert "def run_molecule" in src and "def use_code" in src                 # модуль и раннер встроены
    assert "MODULE_SRC = None" in kp.build_run(embed=False)
    assert kp.TIER_DATASET not in kp.DATA_DATASETS                            # по умолчанию — зеркало dmitriigluzdov
    out = tmp_path / "k"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_kaggle_pcchan.py"), "--user", "u",
                    "--out", str(out), "--tier"], check=True, capture_output=True, cwd=str(ROOT / "scripts"))
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert kp.TIER_DATASET in meta["dataset_sources"] and "TIER = True" in (out / "run.py").read_text()


# ------------------------------------------------------------------------------------------------ устойчивость пула
def _probe(x):
    """Задача pool_run: -1 — процесс погибает, -2 — зависает, -3 — исключение; иначе 2x."""
    if x == -1:
        os._exit(3)
    if x == -2:
        time.sleep(600)
    if x == -3:
        raise RuntimeError("bad item")
    return 2 * x


def test_pool_run_worker_death_hang_and_errors():
    out, lost = pcc.pool_run(_probe, [1, 2, -1, 3, -3, 4, 5], 2, log=lambda *a: None)
    assert out == {0: 2, 1: 4, 3: 6, 5: 8, 6: 10}                         # соседи погибшей задачи пересчитаны
    assert set(lost) == {2, 4} and "погиб" in lost[2] and "bad item" in lost[4]
    t = time.time()
    seen = []
    out, lost = pcc.pool_run(_probe, [1, -2, 3, 4], 2, deadline_at=time.time() + 10, log=lambda *a: None,
                             on_result=lambda i, r: seen.append(i))
    assert time.time() - t < 60                                             # зависший процесс убит по сроку
    assert out == {0: 2, 2: 6, 3: 8} and lost == {1: pcc.SKIP_DEADLINE} and sorted(seen) == [0, 2, 3]

    def boom(i, r):
        raise pcc.WorkerInitError("init")
    t = time.time()
    with pytest.raises(pcc.WorkerInitError):
        pcc.pool_run(_probe, [1, -2, 3], 2, on_result=boom, log=lambda *a: None)
    assert time.time() - t < 60                                             # исключение не ждёт зависший процесс


def test_bad_inputs_fail_fast(toy, tmp_path):
    tasks = [("g", M_HEX, z_for(GLU))]
    cfg = pcc.ChannelCfg()
    good = dict(pc_dir=toy["pc_dir"], pop_dir=toy["pop_dir"], pool_meta=toy["pool_meta"], delta=False)
    bad_pool = tmp_path / "pool_meta.parquet"
    pd.read_parquet(toy["pool_meta"]).drop(columns=["smiles"]).to_parquet(bad_pool)
    for workers in (1, 2):
        t = time.time()
        with pytest.raises(Exception, match="smiles"):
            pcc.run_channel(tasks, dict(good, pool_meta=str(bad_pool)), cfg, workers=workers, log=lambda *a: None)
        assert time.time() - t < 30
    pop = tmp_path / "pop"                                  # популярность не выровнена с хранилищем
    pop.mkdir()
    for n in ("lsid", "lpmid"):
        np.save(pop / f"pc_{n}.npy", np.zeros(3, np.float16))
    with pytest.raises(ValueError, match="не выровнена"):
        pcc.run_channel(tasks, dict(good, pop_dir=str(pop)), cfg, workers=2, log=lambda *a: None)
    nodelta = tmp_path / "nodelta"                         # популярность выровнена, но delta_pc_* нет
    nodelta.mkdir()
    for n in ("lsid", "lpmid"):
        (nodelta / f"pc_{n}.npy").write_bytes((pathlib.Path(toy["pop_dir"]) / f"pc_{n}.npy").read_bytes())
    with pytest.raises(FileNotFoundError, match="delta_pc_"):  # --delta без delta_pc_*
        pcc.run_channel(tasks, dict(good, pop_dir=str(nodelta), delta=True), cfg, workers=2, log=lambda *a: None)
    with pytest.raises(ValueError, match="логиты"):
        pcc.run_channel([("g", M_HEX, np.zeros(10226, np.float32))], good, cfg, workers=2, log=lambda *a: None)
    info = {}
    r, _ = pcc.run_channel(tasks, good, cfg, workers=1, log=lambda *a: None, info=info)
    assert r["g"]["pc"] and info["n_store"] == [len(kp.TOY_PUBCHEM)] and info["store_pop"] == [True]
    # ошибка инициализации в дочернем процессе: отдаёт первая задача, без бесконечных перезапусков
    saved = dict(pcc._W)
    pcc._W.clear()
    try:
        pcc._init_worker(dict(good, pool_meta=str(bad_pool)), asdict(cfg))
        mid, rec, d = pcc._worker_task(tasks[0])
        assert mid == "g" and rec is None and d["init_error"] and "smiles" in d["error"]
    finally:
        pcc._W.clear()
        pcc._W.update(saved)


def test_discover_prefers_expected_datasets(tmp_path):
    for p in ["a/fpnet_f0.pt", "x/kratosyan/casmi-artifacts/fpnet_f0.pt", "t/pc_smiles.npy",
              "x/casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/pc_smiles.npy",
              "x/casmi26-pubchem-popularity-prior/pc_lsid.npy", "v/pool_meta.parquet"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"")
    d = pcc.discover(str(tmp_path))
    assert d["models"].endswith("casmi-artifacts") and d["pc_dir"].endswith("popularity-prior/casmi26-pubchem-tier")
    assert pcc.discover(str(tmp_path), prefer=dict(models=None))["models"].endswith("/a")   # без предпочтения
    (tmp_path / "x/kratosyan/casmi-artifacts/fpnet_f0.pt").write_bytes(b"abc")
    h = pcc.model_hashes(tmp_path / "x/kratosyan/casmi-artifacts")
    assert h == {"fpnet_f0.pt": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}


def test_kernel_run_py_fails_fast_on_broken_inputs(tmp_path):
    toy = kp.make_toy_inputs(tmp_path / "input")
    pd.read_parquet(toy["pool_meta"]).drop(columns=["smiles"]).to_parquet(toy["pool_meta"])
    t = time.time()
    r = kp.run_toy(toy, tmp_path / "working", timeout=300, workers=2, pseudo_taut=0, deadline=600.0)
    assert r.returncode == 1 and "SMOKE_FAIL" in r.stdout and time.time() - t < 240, r.stdout[-3000:]
    summary = json.loads((tmp_path / "working" / "pcchan_summary.json").read_text())
    assert len(summary["failures"]) == 2 and summary["commit_empty"]       # коммит и псевдотест прогнаны, оба упали
