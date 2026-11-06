"""Строки ранкеров Engine 2 на holdout-FPNet (casmi.e2rows, scripts/e2_rows.py, WP8b) и сборщик кернелов.

Мир синтетический и крошечный, но химия настоящая (RDKit 2026.3.3): 12 структур train (гидроксибензойные кислоты,
ванилины, ксантины, бензоилацетон и его енол — одна группа ключа метрики), изомеры «COCONUT» без спектров и второй енол
бензоилацетона в COCONUT (другой InChIKey14, тот же ключ v14 — таутомерный дубль пула). Спектры — ионы фрагментов
MetFrag-lite движка (pv.fragment_masses) с шумом: enveda-180 (timsTOF, [M+H]+ на трёх CE и суммарный, [M-H]-, [2M+H]+),
gnps, massbank. Фолды задаются синтетическими ключами (crc32 % 4) при сборке данных FPNet настоящим
scripts/build_pv_fpdata.py; затем ключи метрики в fp_meta.pkl заменяются настоящими v14 (как в реальных данных: mk —
официальный ключ структуры train; фолды и val остаются заданными). Holdout-модели — маленькие FPNet той же архитектуры с
meta.args и meta.data (счётчики info.json) как у кернела casmi-pvfp-hold0. ChEBI / LIPID MAPS — три структуры (одна уже в
пуле, одна дважды) в bio/ для кернелов (по умолчанию с --bio).
Движок — ячейка ENG_FILES скачанного E006 ($CASMI_E006_SRC или artifacts/kaggle/e006_src/; нет — пропуск); без numba
ядра pv идут чистым Python (заглушка casmi.e2rows.install_numba_stub)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import time
import types
import zlib

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

from casmi import config  # noqa: E402
from casmi import e2rows as R  # noqa: E402
from casmi import pv_fpmodel as pvm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_e2_banks as EB  # noqa: E402
import build_pv_fpdata as B  # noqa: E402
import e2banks_key as BK  # noqa: E402
import prepare_kaggle_e2rows as K  # noqa: E402

E006_NAME = "casmi26-e006-window-40-ice-fallback-true.ipynb"


def _e006_src() -> pathlib.Path | None:
    for p in (os.environ.get("CASMI_E006_SRC"), config.artifacts_dir() / "kaggle" / "e006_src" / E006_NAME):
        if p and pathlib.Path(p).is_file():
            return pathlib.Path(p)
    return None


SRC = _e006_src()
pytestmark = pytest.mark.skipif(SRC is None, reason="нет скачанного E006 ($CASMI_E006_SRC)")

# sid → (SMILES, библиотеки: E — enveda-180, G — gnps, M — massbank; фолд; группа ключа метрики)
TRAIN = {
    0: ("OC(=O)c1ccccc1O", "EG", 0, "g0"),            # салициловая: enveda и gnps → запросы обоих видов
    1: ("OC(=O)c1ccc(O)cc1", "E", 0, "g1"),           # 4-гидроксибензойная: только enveda
    2: ("CC(=O)CC(=O)c1ccccc1", "EM", 0, "g2"),       # бензоилацетон и его енол — одна группа ключа метрики
    3: ("CC(O)=CC(=O)c1ccccc1", "M", 0, "g2"),
    4: ("COc1cc(C=O)ccc1O", "G", 0, "g4"),            # ванилин: одна библиотека → класс 1 не пишется
    5: ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "EGM", 0, "g5"),  # кофеин
    6: ("COc1ccc(C(=O)O)cc1", "E", 0, "g6"),          # фолд 0, но в валидационном сплите → не запрос
    7: ("OC(=O)c1cccc(O)c1", "G", 1, "g7"),
    8: ("COc1ccc(C=O)cc1O", "E", 2, "g8"),
    9: ("COc1ccccc1C(=O)O", "EM", 3, "g9"),
    10: ("Cn1cnc2c1c(=O)[nH]c(=O)n2C", "E", 1, "g10"),
    11: ("CC(=O)Nc1ccc(O)cc1", "EG", 2, "g11"),
}
COCONUT = ["CC(=O)C=C(O)c1ccccc1",                    # второй енол бензоилацетона: InChIKey14 другой, v14 тот же
           "O=Cc1cc(O)ccc1O", "O=Cc1ccc(O)c(O)c1",     # изомеры C7H6O3
           "COc1ccccc1O", "CC(=O)c1ccc(O)cc1O",        # гваякол; пеонол-подобный C8H8O3
           "Cn1cnc2c1c(=O)n(C)c(=O)[nH]2",             # теофиллин C7H8N4O2
           "CC(=O)Cc1ccc(O)cc1", "O=C(CCc1ccccc1)O"]   # прочие
VAL_SID = 6
PROTON = 1.00727646688
NBITS = 96
SINGLE, MERGED = "fp_single_ours_h0.pt", "fp_merged_ours_h0.pt"
BIO = ["OC(=O)c1ccccc1O", "OCC(O)CO", "OC(=O)CCC(=O)O", "OCC(O)CO"]   # салициловая уже в пуле; глицерин дважды


def ik14(smi: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def mk_for(group: str, fold: int) -> str:
    """Ключ метрики группы с заданным фолдом crc32 % 4 (как build_pv_fpdata.fold_of)."""
    for i in range(10_000):
        k = f"MK{group.upper()}X{i:05d}"[:14].ljust(14, "Z")
        if zlib.crc32(k.encode()) % 4 == fold:
            return k
    raise AssertionError


def _ions(pv, smi: str, mode: int, rng, n: int = 10) -> np.ndarray:
    fr = pv.fragment_masses(smi)
    ions = np.unique(np.round(fr + mode * PROTON, 4))
    ions = ions[ions > 40]
    return np.sort(rng.choice(ions, size=min(n, len(ions)), replace=False))


def _spec(base: np.ndarray, rng, prec: float) -> tuple[list, list]:
    keep = base[rng.random(len(base)) < 0.85]
    if len(keep) < 4:
        keep = base[:4]
    noise = rng.uniform(40.0, prec, 2)
    mz = np.sort(np.concatenate([keep + rng.normal(0, 1e-4, len(keep)), noise]))
    it = rng.uniform(0.05, 1.0, len(mz))
    return mz.tolist(), it.tolist()


@pytest.fixture(scope="module")
def eng_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("eng")
    R.write_engine(d, R.engine_sources(SRC))
    return d


@pytest.fixture(scope="module")
def E(eng_dir):
    return R.import_engine(eng_dir)


def make_inputs(d: pathlib.Path, E, seed: int = 0) -> dict:
    """train.parquet + test.parquet (каталог соревнования), COCONUT prvsiyan, structures.parquet, сплит, данные FPNet
    (build_pv_fpdata), holdout-модели фолда 0. Раскладка как во входах кернела: comp/, coco/, pvfp-data/pvfp/, hold0/."""
    rng = np.random.default_rng(seed)
    pv = E.pv
    comp, coco, art = d / "comp", d / "coco", d / "art" / "splits"
    for p in (comp, coco, art):
        p.mkdir(parents=True, exist_ok=True)
    mks = {}
    for sid, (smi, libs, fold, grp) in TRAIN.items():
        mks.setdefault(grp, mk_for(grp, fold))
    rows = []
    instr = {"E": "timsTOF", "G": "Orbitrap", "M": "LC-ESI-QTOF"}
    libname = {"E": "enveda-180", "G": "gnps", "M": "massbank"}
    for sid, (smi, libs, fold, grp) in TRAIN.items():
        m = ExactMolWt(Chem.MolFromSmiles(smi))
        form = CalcMolFormula(Chem.MolFromSmiles(smi))
        bpos, bneg = _ions(pv, smi, 1, rng), _ions(pv, smi, -1, rng)
        for lib in libs:
            plan = ([("[M+H]+", [20.0]), ("[M+H]+", [40.0]), ("[M+H]+", [60.0]), ("[M+H]+", [20.0, 40.0, 60.0]),
                     ("[M-H]-", [20.0]), ("[2M+H]+", [40.0])] if lib == "E"
                    else [("[M+H]+", [35.0]), ("[M+H]+", None), ("[M-H]-", [35.0])])
            for ad, ce in plan:
                n, z, dd = pv.ADDUCTS[ad]
                prec = (n * m + dd) / z * (1 + 1e-6 * rng.normal())
                base = bneg if ad.endswith("-") else bpos
                mz, it = _spec(base, rng, prec)
                rows.append(dict(inchikey14=ik14(smi), normalized_smiles=smi, ingest_lib=libname[lib], adduct=ad,
                                 precursor_mz=prec, ionization_mode="negative" if ad.endswith("-") else "positive",
                                 instrument_type=instr[lib], collision_energy_ev=ce, ms2_mzs=mz,
                                 ms2_normalized_intensities=it, molecular_formula=form))
    df = pd.DataFrame(rows)
    schema = pa.schema([("inchikey14", pa.string()), ("normalized_smiles", pa.string()), ("ingest_lib", pa.string()),
                        ("adduct", pa.string()), ("precursor_mz", pa.float64()), ("ionization_mode", pa.string()),
                        ("instrument_type", pa.string()), ("collision_energy_ev", pa.list_(pa.float64())),
                        ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float32())),
                        ("molecular_formula", pa.string())])
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), comp / "train.parquet",
                   row_group_size=23)
    pq.write_table(pa.table({"molecule_id": ["m0"]}), comp / "test.parquet")
    bits = np.sort(rng.choice(10407, NBITS, replace=False)).astype(np.int64)
    np.save(coco / "fp_bits.npy", bits)
    B._fp_init(str(coco / "fp_bits.npy"))
    res = [B.fp_and_mass(s) for s in COCONUT]
    np.save(coco / "coco_fp.npy", np.stack([r[0] for r in res]))
    np.save(coco / "coco_mass.npy", np.array([r[1] for r in res]))
    pickle.dump({"keys": [ik14(s) for s in COCONUT], "smiles": COCONUT, "nbits": NBITS}, open(coco / "coco_meta.pkl", "wb"))
    st = pd.DataFrame({"normalized_smiles": [v[0] for v in TRAIN.values()],
                       "inchikey14": [ik14(v[0]) for v in TRAIN.values()],
                       "metric_key": [mks[v[3]] for v in TRAIN.values()]})
    st.to_parquet(d / "structures.parquet")
    pd.DataFrame({"metric_key": [mks[TRAIN[VAL_SID][3]]]}).to_parquet(art / "enveda.parquet")
    pvfp = d / "pvfp-data" / "pvfp"
    B.main(["--train", str(comp / "train.parquet"), "--coco", str(coco), "--structures", str(d / "structures.parquet"),
            "--splits", str(art / "enveda.parquet"), "--out", str(pvfp), "--jobs", "1"])
    # ключи метрики fp_meta → настоящие v14 (фолды / val — от синтетических ключей: раскладка фолдов задана таблицей)
    fm_path = pvfp / "up_train" / "fp_meta.pkl"
    fm = pickle.load(open(fm_path, "rb"))
    smi_of = {ik14(v[0]): v[0] for v in TRAIN.values()}
    grp_of = {ik14(v[0]): v[3] for v in TRAIN.values()}
    fm["metric_keys"] = [R.key_v14(smi_of[k]) for k in fm["keys"]]
    pickle.dump(fm, open(fm_path, "wb"))
    real = {}
    for k, m in zip(fm["keys"], fm["metric_keys"]):
        assert real.setdefault(grp_of[k], m) == m, (k, m)          # группа ↔ один ключ v14
    assert len(set(real.values())) == len(real) == len(mks)
    data = {k: json.loads((pvfp / "info.json").read_text()).get(k) for k in R.DATA_KEYS}
    hold = d / "hold0"
    hold.mkdir()
    for name, mp in ((SINGLE, 0.0), (MERGED, 0.6)):
        save_model(hold / name, f"--merge_p {mp} --max_minutes 110.0 --val_key is_val_f0", seed=1 + int(mp * 10),
                   data=data)
    bio = d / "bio"
    bio.mkdir()
    B._fp_init(str(coco / "fp_bits.npy"))
    res = [B.fp_and_mass(s) for s in BIO]
    np.save(bio / "bio_fp.npy", np.stack([r[0] for r in res]))
    np.save(bio / "bio_mass.npy", np.array([r[1] for r in res]))
    pickle.dump({"keys": [ik14(s) for s in BIO], "smiles": BIO}, open(bio / "bio_meta.pkl", "wb"))
    return dict(dir=d, comp=comp, coco=coco, pvfp=pvfp, hold=hold, mks=real, fake_mks=mks, df=df, data=data, bio=bio,
                bio_fp=[r[0] for r in res], models=[hold / SINGLE, hold / MERGED])


def save_model(path, args: str | None, seed: int = 0, data: dict | None = None):
    torch.manual_seed(seed)
    net = pvm.FPNet(NBITS, d=32, layers=1)
    ck = {"model": net.state_dict(), "step": 7, "nbits": NBITS, "d": 32, "layers": 1}
    if args is not None:
        ck["meta"] = {"args": args, "name": pathlib.Path(path).stem}
        if data is not None:
            ck["meta"]["data"] = dict(data)
    torch.save(ck, path)


@pytest.fixture(scope="module")
def world(tmp_path_factory, E):
    return make_inputs(tmp_path_factory.mktemp("e2in"), E)


@pytest.fixture(scope="module")
def W(world, E):
    return R.World(E, world["comp"] / "train.parquet", world["pvfp"])


@pytest.fixture(scope="module")
def models(world, E):
    return R.load_models(E, world["models"], "cpu", 0, None)[0]


def _const(run_py: str, name: str):
    """Значение константы модуля run.py (присваивание верхнего уровня)."""
    for node in ast.parse(run_py).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _sid_of_mk(world, mk):
    return [sid for sid, v in TRAIN.items() if world["mks"][v[3]] == mk]


def _tasks(W, n=50, seed=0, **kw):
    cfg = R.RowCfg(n_queries=n, seed=seed, **kw)
    groups, _ = W.groups(cfg, 0, set())
    return W.plan(groups, cfg, set())[0], cfg


# ------------------------------------------------------------------------------------------------ движок и вселенная
def test_engine_sources_and_stub(E):
    src = R.engine_sources(SRC)
    assert tuple(src) == R.ENGINE_FILES
    for fn in ("def molecule_channels(", "def compute_frag(", "BLOCKS = {", "def fit_pv_rankers(", "def fit_rankers("):
        assert fn in src["casmi_engine.py"]
    assert "def rank_features(" in src["pv.py"] and "def molecule_logits(" in src["pv_fp.py"]
    assert E.CFG.PPM_WIN == 10.0 and E.RANK.W_A == (0.35, 0.55)
    assert sum(R.BLOCK_WIDTH[b] for b in R.NOFP_BLOCKS) == 51 and sum(R.BLOCK_WIDTH[b] for b in R.PAIR_BLOCKS) == 39


def test_universe_fold_val_and_groups(world, W):
    cfg = R.RowCfg(n_queries=100)
    groups, st = W.groups(cfg, 0, set())
    got = {g["mk"]: g for g in groups}
    want = {world["mks"][TRAIN[s][3]] for s in TRAIN if TRAIN[s][2] == 0 and s != VAL_SID}
    assert set(got) == want and st["val"] == 1
    g2 = got[world["mks"]["g2"]]
    assert sorted(g2["member_keys"]) == sorted([ik14(TRAIN[2][0]), ik14(TRAIN[3][0])]) and len(g2["p_true"]) == 2
    # каждая структура группы отложена holdout-моделью (is_val_f0) и не из сплита
    S = W.S
    for g in groups:
        idx = [list(S["keys"]).index(k) for k in g["member_keys"]]
        assert S["hold"][0][idx].all() and not S["val"][idx].any() and (S["fold"][idx] == 0).all()
    # шарды: разбиение вселенной; исключённый ключ не берётся
    parts = [{g["mk"] for g in W.groups(R.RowCfg(shard=k, n_shards=3), 0, set())[0]} for k in range(3)]
    assert set().union(*parts) == want and sum(len(p) for p in parts) == len(want)
    ex = world["mks"]["g5"]
    assert ex not in {g["mk"] for g in W.groups(cfg, 0, {ex})[0]}
    # без FP (--no-fp): фолды по fp_meta, сплит по-прежнему исключён
    nofp = {g["mk"] for g in W.groups(R.RowCfg(folds=(0, 1, 2, 3)), None, set())[0]}
    assert nofp == {world["mks"][v[3]] for s, v in TRAIN.items() if s != VAL_SID}


def test_plan_masks_by_class(world, W):
    tasks, cfg = _tasks(W, n=100, seed=1)
    L = W.L
    assert len(tasks) == len({t["mk"] for t in tasks}) == 5
    lib = {v: k for k, v in W.lib_code.items()}
    seen_modes = set()
    for seed in range(6):
        for t in _tasks(W, n=100, seed=seed)[0]:
            rows_all = W.group_rows(t)
            assert np.array_equal(t["hide"][2], rows_all)                       # класс 2: все спектры группы
            assert set(t["rows"]) <= set(rows_all) and len(t["rows"]) <= cfg.max_spec
            ads = W.adducts(t["rows"])
            assert all(a in R.TEST_ADDUCTS for a in ads)
            seen_modes.add(t["mode"])
            if t["mode"] == "enveda":
                assert {lib[c] for c in W.lib[t["rows"]]} == {"enveda-180"}
                assert np.array_equal(t["hide"][1], np.sort(t["rows"]))         # класс 1: только сами запросы
            else:
                src = lib[t["src_lib"]]
                assert {lib[c] for c in W.lib[t["rows"]]} == {src} and src != "enveda-180"
                assert np.array_equal(t["hide"][1], rows_all[W.lib[rows_all] == t["src_lib"]])
            rest = np.setdiff1d(rows_all, t["hide"][1])
            assert (1 in t["classes"]) == (len(rest) > 0) and 2 in t["classes"]
            if t["mk"] == world["mks"]["g4"]:                                   # ванилин: только gnps
                assert t["classes"] == [2]
            if t["mk"] == world["mks"]["g2"]:
                assert set(np.unique(L["row_p"][rows_all])) == set(t["p_true"])
    assert seen_modes == {"enveda", "np"}
    a, _ = _tasks(W, n=100, seed=3)
    b, _ = _tasks(W, n=100, seed=3)
    assert [(t["mk"], t["rows"].tolist()) for t in a] == [(t["mk"], t["rows"].tolist()) for t in b]
    # --enveda-class1 lib: класс 1 enveda-запроса — все спектры группы в enveda-180 (A/B буквального чтения WP8b)
    env = W.lib_code["enveda-180"]
    n_env = n_c1 = 0
    for seed in range(6):
        for t in _tasks(W, n=100, seed=seed, enveda_class1="lib")[0]:
            if t["mode"] != "enveda":
                continue
            rows_all = W.group_rows(t)
            assert np.array_equal(t["hide"][1], rows_all[W.lib[rows_all] == env])
            rest = np.setdiff1d(rows_all, t["hide"][1])
            assert (1 in t["classes"]) == (len(rest) > 0)
            n_env += 1
            n_c1 += 1 in t["classes"]
    assert n_env and n_c1                     # салициловая / кофеин / бензоилацетон: спектры вне enveda-180 остаются
    with pytest.raises(SystemExit):
        R.build_parser().parse_args(["run", "--train", "t", "--pvfp", "p", "--engine-dir", "e", "--out", "o",
                                     "--enveda-class1", "all"])


# ------------------------------------------------------------------------------------------------ каналы против движка
def _query_inputs(W, t):
    rows = t["rows"]
    specs = [W.query_spec(int(r)) for r in rows]
    precs = W.L["prec"][rows].astype(np.float64)
    nms = W.pv.neutral_mass(precs, np.asarray(W.adducts(rows), dtype=object))
    target = float(np.median(nms[np.isfinite(nms)]))
    modes = W.L["pol"][rows].astype(np.float64)
    Q = [W.E.clean(a, b) for a, b in specs]
    keep = [i for i, (a, _) in enumerate(Q) if len(a)]
    return specs, precs, modes, target, [Q[i] for i in keep], precs[keep], modes[keep]


def _same_channels(a, b):
    (u1, *v1), ana1, pol1 = a
    (u2, *v2), ana2, pol2 = b
    assert np.array_equal(u1, u2)
    for x, y in zip(v1, v2):
        assert np.array_equal(x, y)
    assert ana1 == ana2 and pol1 == pol2


def test_channels_unmasked_match_engine(W, E):
    for seed in range(3):
        for t in _tasks(W, n=100, seed=seed)[0]:
            specs, precs, modes, target, Q, qp, qm = _query_inputs(W, t)
            ref = E.molecule_channels(W.L, W.I, specs, precs, modes, target)
            raw = W.analogs_raw(Q, qm, target)
            _same_channels(W.channels(Q, qp, qm, raw, target, None), ref)


def subset_library(L: dict, keep: np.ndarray) -> dict:
    """Библиотека движка без строк ~keep (как если бы их не было в train.parquet)."""
    rows = np.flatnonzero(keep)
    lens = np.diff(L["off"])[rows]
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    pk = np.repeat(keep, np.diff(L["off"]))
    out = dict(off=off, mz=L["mz"][pk], it=L["it"][pk])
    for k in ("prec", "nm", "pol", "tims", "row_p"):
        out[k] = L[k][rows]
    return out


def test_masked_channels_match_reduced_library(W, E):
    """Маски классов ≡ движок на физически урезанной библиотеке: библиотечный канал, аналоги all и по полярности
    (представитель задетой структуры заменён лучшим оставшимся спектром или выбыл)."""
    n_cmp = {1: 0, 2: 0}
    calls = {"replaced": 0, "dropped": 0}
    best_rep = W.best_rep

    def counting(p, name, hide):
        r = best_rep(p, name, hide)
        calls["replaced" if r >= 0 else "dropped"] += 1
        return r

    W.best_rep = counting
    for seed in range(4):
        for t in _tasks(W, n=100, seed=seed)[0]:
            specs, precs, modes, target, Q, qp, qm = _query_inputs(W, t)
            raw = W.analogs_raw(Q, qm, target)
            for cls in t["classes"]:
                keep = np.ones(W.n_rows, bool)
                keep[t["hide"][cls]] = False
                L2 = subset_library(W.L, keep)
                I2 = E.build_index(L2)
                ref = E.molecule_channels(L2, I2, specs, precs, modes, target)
                got = W.channels(Q, qp, qm, raw, target, t["hide"][cls])
                _same_channels(got, ref)
                lib_p = set(got[0][0].tolist())
                if cls == 2:                                        # истинная (все её ключи) не видна ни в одном канале
                    assert not (lib_p & set(t["p_true"]))
                    assert not ({p for p, _ in got[1]} & set(t["p_true"]))
                    assert not ({p for p, _ in got[2]} & set(t["p_true"]))
                else:                                               # у класса 1 остались другие спектры истинной
                    assert lib_p & set(t["p_true"])
                n_cmp[cls] += 1
    del W.best_rep
    assert n_cmp[1] >= 3 and n_cmp[2] >= 5
    assert calls["replaced"] >= 3 and calls["dropped"] >= 5, calls      # оба пути маски аналогов проверены


# ------------------------------------------------------------------------------------------------ метки и признаки
def test_labels_tautomer_duplicates(world, W):
    t = next(t for t in _tasks(W, n=100)[0] if t["mk"] == world["mks"]["g2"])
    cand = W.E.pool_window(t["mass"], 10.0)
    y = W.labels(cand, t, 1e-4)
    keys = W.P["keys"][cand]
    pos = set(keys[y > 0])
    assert pos == {ik14(TRAIN[2][0]), ik14(TRAIN[3][0]), ik14(COCONUT[0])}   # обе формы train + енол COCONUT
    assert R.key_v14(COCONUT[0]) == R.key_v14(TRAIN[2][0]) != ik14(COCONUT[0])
    t1 = next(t for t in _tasks(W, n=100)[0] if t["mk"] == world["mks"]["g0"])
    c1 = W.E.pool_window(t1["mass"], 10.0)
    y1 = W.labels(c1, t1, 1e-4)
    assert set(W.P["keys"][c1][y1 > 0]) == {ik14(TRAIN[0][0])} and len(c1) >= 4   # изомеры C7H6O3 — негативы
    # эталон — ключ метрики группы mk: член, чей SMILES пула даёт другой v14 (InChIKey14 ≠ ключ метрики), — Y = 0
    assert t["tv14"] == t["mk"] and t["n_member_v14_mismatch"] == 0
    enol = int(W.P["k2i"][ik14(TRAIN[3][0])])
    saved = W._v14.get(enol)
    W._v14[enol] = "XXXXXXXXXXXXXX"
    try:
        y2 = W.labels(cand, dict(t), 1e-4)
        assert set(keys[y2 > 0]) == {ik14(TRAIN[2][0]), ik14(COCONUT[0])}
        g = next(g for g in W.groups(R.RowCfg(n_queries=100), 0, set())[0] if g["mk"] == t["mk"])
        cfg = R.RowCfg(n_queries=100)
        t2 = next(x for x in W.plan([g], cfg, set())[0])
        assert t2["n_member_v14_mismatch"] == 1
    finally:
        W._v14[enol] = saved
    assert not W.labels(cand, dict(t, mk="YYYYYYYYYYYYYY"), 1e-4).any()     # не тот ключ метрики — ни одного Y


def test_query_features_layout_and_zlog(world, W, E, models):
    """rec запроса — как compute_channels + compute_frag; признаки — E.BLOCKS; zlog — molecule_logits holdout-моделей."""
    import pv_fp
    cfg = R.RowCfg()
    for t in _tasks(W, n=100, seed=2)[0]:
        q = W.query(t, models, cfg)
        assert q["recs"] and q["zlog"] is not None and q["zlog"].shape == (NBITS,)
        rows = t["rows"]
        ces = np.array([W.ce(int(r)) for r in rows], np.float32)
        assert np.isfinite(ces).all() and set(np.round(ces, 3)) <= {20.0, 25.0, 35.0, 40.0, 60.0}
        z = pv_fp.molecule_logits(models, q["specs"], W.L["prec"][rows].astype(np.float32), W.adducts(rows),
                                  W.instruments(rows), ces, W.L["pol"][rows].astype(np.float64))
        assert np.allclose(z, q["zlog"])
        fr = [dict(cand=q["cand"], specs=q["specs"], mode=float(np.mean(q["modes"])), modes=q["modes"],
                   adducts=q["adducts"])]
        E.compute_frag(fr, 1)
        for cls, rec in q["recs"].items():
            for k in ("frag", "frag_ad", "frag_mean", "frag_pol"):
                rec[k] = fr[0][k]
            f = W.features(rec)
            cfp = E.pool_fps(rec["cand"])
            for b in ("mass", "libx", "anapol", "fragx"):
                assert f[b].shape == (len(rec["cand"]), R.BLOCK_WIDTH[b])
            assert np.array_equal(f["base_fp"], E.blk_base(rec, cfp).astype(np.float32))
            nofp = np.hstack([E.BLOCKS[b](dict(rec, zlog=None), cfp) for b in R.NOFP_BLOCKS]).astype(np.float32)
            assert np.array_equal(np.hstack([f["base_nofp"], f["libx"], f["anapol"], f["fragx"]]), nofp)
            assert not f["base_nofp"][:, list(R.FP_COLS)].any() and f["base_fp"][:, list(R.FP_COLS)].any()
            assert np.array_equal(f["base_fp"][:, :15], f["base_nofp"][:, :15])


def test_model_holdout_guard(world, E, tmp_path):
    assert R.model_holdout(world["models"][0]) == 0
    bad = tmp_path / "fp_single_x_h1.pt"
    save_model(bad, "--merge_p 0.0 --val_key is_val_f1")
    with pytest.raises(SystemExit, match="утечка"):
        R.load_models(E, [bad, world["models"][1]], "cpu", 0, None)
    full = tmp_path / "fp_single_full.pt"
    save_model(full, "--merge_p 0.0 --max_minutes 110.0")        # полная модель (видела фолд 0)
    with pytest.raises(SystemExit, match="утечка"):
        R.load_models(E, [full, world["models"][1]], "cpu", 0, None)
    nometa = tmp_path / "fp_single_nometa.pt"
    save_model(nometa, None)
    with pytest.raises(SystemExit):
        R.load_models(E, [nometa, world["models"][1]], "cpu", 0, None)
    _, info = R.load_models(E, [nometa, world["models"][1]], "cpu", 0, 0)
    assert [m["holdout_source"] for m in info["models"]] == ["assumed", "meta"] and info["nbits"] == NBITS


def test_model_data_guard(world, E, tmp_path):
    """meta.data чекпойнта ↔ <pvfp>/info.json: та же версия данных casmi-pvfp-data — иначе выход (утечка: is_val_f0 и
    вселенная могли поменяться); --allow-data-mismatch — явно, расхождение записывается."""
    _, info = R.load_models(E, world["models"], "cpu", 0, None, pvfp_dir=world["pvfp"])
    assert info["data_checked"] and all(m["data_mismatch"] == [] for m in info["models"])
    assert info["data_pvfp"] == world["data"] and info["models"][0]["data"] == world["data"]
    other = tmp_path / "fp_single_other_h0.pt"
    save_model(other, "--merge_p 0.0 --val_key is_val_f0", data=dict(world["data"], spectra=world["data"]["spectra"] + 1))
    with pytest.raises(SystemExit, match="info.json"):
        R.load_models(E, [other, world["models"][1]], "cpu", 0, None, pvfp_dir=world["pvfp"])
    _, info = R.load_models(E, [other, world["models"][1]], "cpu", 0, None, pvfp_dir=world["pvfp"],
                            allow_data_mismatch=True)
    assert info["models"][0]["data_mismatch"] and info["models"][1]["data_mismatch"] == []
    nodata = tmp_path / "fp_single_nodata_h0.pt"
    save_model(nodata, "--merge_p 0.0 --val_key is_val_f0")
    with pytest.raises(SystemExit, match="meta.data"):
        R.load_models(E, [nodata, world["models"][1]], "cpu", 0, None, pvfp_dir=world["pvfp"])
    with pytest.raises(SystemExit, match="нет info.json"):          # каталог данных без info.json
        R.load_models(E, world["models"], "cpu", 0, None, pvfp_dir=tmp_path)


# ------------------------------------------------------------------------------------------------ CLI: run → merge
def _run(world, eng_dir, out, *extra):
    return R.main(["run", "--train", str(world["comp"] / "train.parquet"), "--pvfp", str(world["pvfp"]),
                   "--engine-dir", str(eng_dir), "--out", str(out), "--workers", "1", "--part-size", "2", *extra])


@pytest.fixture(scope="module")
def merged(world, eng_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("e2rows_out")
    shards = [_run(world, eng_dir, out, "--models", *map(str, world["models"]), "--shard", str(k), "--n-shards", "2",
                   "--n-queries", "50") for k in range(2)]
    summ = R.main(["merge", "--parts", str(out / "e2rows_s*_p*.npz"), "--out", str(out)])
    return dict(out=out, shards=shards, summ=summ)


def test_run_merge_formats(merged, world):
    out, summ = merged["out"], merged["summ"]
    for s in merged["shards"]:
        assert s["fp"] and s["fp_fold"] == 0 and not s["errors"] and s["done"] == s["plan"]["planned"]
        assert all(m["holdout_fold"] == 0 for m in s["models"]["models"]) and s["cfg"]["n_analog"] == 200
        assert s["models"]["data_checked"] and all(not m["data_mismatch"] for m in s["models"]["models"])
        assert s["partial"] is False and s["frag_pool"]["restarts"] == 0 and s["frag_pool"]["maps"] >= 1
        assert s["plan"]["member_v14_mismatch"]["members"] == 0 and s["cfg"]["enveda_class1"] == "query"
        js = json.loads((out / f"e2rows_s{s['cfg']['shard']}.json").read_text())
        assert js["partial"] is False and js["done"] == s["done"] and sorted(js["files"]) == sorted(s["files"])
    assert not list(out.glob("*.tmp"))                       # части и json пишутся атомарно
    assert summ["pv_rows"] == dict(max_rows=R.PV_MAX_ROWS, rows=summ["rows"], rows_all=summ["rows"],
                                   groups=summ["groups"], queries=summ["queries"])
    assert sum(s["done"] for s in merged["shards"]) == 5 and summ["queries"] == 5
    assert set(summ["files"]) == {R.NOFP, R.RANK_TRAIN, R.FPPAIR}
    rep = summ["check"]
    assert rep[R.RANK_TRAIN]["shape"][1] == 31 and rep[R.FPPAIR]["shape"][1] == 39 and rep[R.NOFP]["shape"][1] == 51
    assert all(r["groups_without_pos"] == 0 for r in rep.values())
    rt = np.load(out / R.RANK_TRAIN)                         # как fit_pv_rankers: без allow_pickle
    assert set(rt.files) == {"X", "Y", "M", "G"} and rt["X"].dtype == np.float32
    sim = np.load(out / R.FPPAIR)
    assert [str(b) for b in sim["blocks"]] == ["base", "libx"] and set(sim.files) >= {"X", "Y", "S", "G", "blocks"}
    nofp = np.load(out / R.NOFP)
    assert [str(b) for b in nofp["blocks"]] == list(R.NOFP_BLOCKS)
    G = rt["G"]
    assert np.all(np.diff(G) >= 0)
    starts = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    assert len(starts) == len(np.unique(G))                  # группы подряд (PairTail: np.unique(G, return_counts))
    assert set(np.unique(rt["M"])) == {0, 1} and (rt["M"] == (G % 2)).all()      # GID = 2·QID + (класс − 1)
    g = pd.read_parquet(out / "e2rows_groups.parquet")
    assert (g["n_pos"] > 0).all() and set(g["cls"]) == {1, 2}
    assert not (g["cls"].eq(1) & g["mk"].eq(world["mks"]["g4"])).any()           # ванилин — без класса 1
    assert (g.loc[g["cls"] == 2, "lib_truth"] == 0).all() and not g.loc[g["cls"] == 2, "ana_truth"].any()
    assert (g.loc[g["cls"] == 1, "lib_truth"] > 0).mean() > 0.5
    assert np.isfinite(g["rr_fp"]).all() and summ["diag"]["c2"]["groups"] == int((g["cls"] == 2).sum())
    assert R.check_outputs(out) == rep


def test_rows_feed_pairtail_lambdarank(merged):
    """PairTail (LambdaRank на группах np.unique(G, return_counts=True), веса по S) учится на строках fppair."""
    lgb = pytest.importorskip("lightgbm")
    out = merged["out"]
    z = np.load(out / R.FPPAIR, allow_pickle=True)
    _, group = np.unique(z["G"], return_counts=True)
    assert group.sum() == len(z["X"])                        # группы PairTail = подряд идущие G
    ds = lgb.Dataset(z["X"], z["Y"].astype(np.float64), group=group.astype(np.int32),
                     weight=np.where(z["S"] == 0, 0.35, 0.65))
    bst = lgb.train(dict(objective="lambdarank", lambdarank_truncation_level=25, min_data_in_leaf=1, verbosity=-1),
                    ds, num_boost_round=5)                   # LGBMRanker PairTail — та же цель (без sklearn локально)
    assert bst.predict(z["X"]).shape == (len(z["X"]),)


class _StubHGB:
    """Вместо HistGradientBoostingClassifier в E._hgb: запоминает обучающие данные, проверяет ширину при предсказании."""
    fits: list = []

    def __init__(self, X, Y, W, seed, gbm):
        self.width = X.shape[1]
        _StubHGB.fits.append(dict(shape=X.shape, Y=np.asarray(Y), W=np.asarray(W), seed=seed, gbm=gbm))

    def predict_proba(self, X):
        assert X.shape[1] == self.width, (X.shape, self.width)
        return np.column_stack([1 - X[:, 0], X[:, 0]])


def test_rows_feed_engine_rankers_contract(merged, W, E, models, monkeypatch):
    """fit_rankers / fit_pv_rankers движка без изменений (HGB — заглушка): ключи, веса по S / M, блоки; score_molecules
    движка по записям тех же запросов строит матрицу той же ширины (use_fp=False — nofp, True — pv)."""
    monkeypatch.setattr(E, "_hgb", _StubHGB)
    out = merged["out"]
    _StubHGB.fits.clear()
    ours, blocks = E.fit_rankers(str(out / R.NOFP))
    assert blocks == list(R.NOFP_BLOCKS) and len(ours) == 4
    S = np.load(out / R.NOFP)["S"]
    for f, wa in zip(_StubHGB.fits, [0.35, 0.35, 0.55, 0.55]):
        assert f["shape"][1] == 51 and np.allclose(f["W"], np.where(S == 0, wa, 1 - wa))
    _StubHGB.fits.clear()
    pvr, nfeat = E.fit_pv_rankers(str(out / R.RANK_TRAIN))
    assert nfeat == 31 and len(pvr) == 8 and {f["shape"][1] for f in _StubHGB.fits} == {31}
    M = np.load(out / R.RANK_TRAIN)["M"]
    assert np.allclose(_StubHGB.fits[0]["W"], np.where(M == 0, 0.30, 0.70))
    cfg = R.RowCfg(n_queries=50, shard=1, n_shards=2)          # тот же план, что у шарда 1 фикстуры merged
    t = W.plan(W.groups(cfg, 0, set())[0], cfg, set())[0][0]
    q = W.query(t, models, cfg)
    recs = list(q["recs"].values())
    fr = [dict(cand=q["cand"], specs=q["specs"], mode=float(np.mean(q["modes"])), modes=q["modes"],
               adducts=q["adducts"])]
    E.compute_frag(fr, 1)
    for rec in recs:
        rec.update({k: fr[0][k] for k in ("frag", "frag_ad", "frag_mean", "frag_pol")})
    s_ours = E.score_molecules(recs, ours, blocks, use_fp=False)
    s_pv = E.score_molecules(recs, pvr, ["base"], use_fp=True)
    assert set(s_ours) == set(s_pv) == {r["mid"] for r in recs}
    # строки шарда этих групп = матрица score_molecules (те же блоки и порядок кандидатов)
    rt, no = np.load(out / R.RANK_TRAIN), np.load(out / R.NOFP)
    for rec in recs:
        sel = rt["G"] == rec["mid"]
        assert sel.sum() == len(rec["cand"]) and np.array_equal(no["G"] == rec["mid"], sel)
        cfp = E.pool_fps(rec["cand"])
        assert np.allclose(rt["X"][sel], np.hstack([E.BLOCKS["base"](rec, cfp)]), atol=1e-6)
        xo = np.hstack([E.BLOCKS[b](dict(rec, zlog=None), cfp) for b in blocks])
        assert np.allclose(no["X"][sel], xo, atol=1e-6)


def test_rows_feed_engine_hgb_rankers(merged, E):
    """fit_rankers / fit_pv_rankers движка как есть (нужен sklearn: на Kaggle есть, локально — пропуск)."""
    pytest.importorskip("sklearn")
    out = merged["out"]
    rankers, blocks = E.fit_rankers(str(out / R.NOFP))
    assert blocks == list(R.NOFP_BLOCKS) and len(rankers) == 4
    pvr, nfeat = E.fit_pv_rankers(str(out / R.RANK_TRAIN))
    assert nfeat == 31 and len(pvr) == 8


def test_no_fp_mode(world, eng_dir, tmp_path):
    s = _run(world, eng_dir, tmp_path, "--no-fp", "--folds", "0", "1", "2", "3", "--n-queries", "50")
    assert not s["fp"] and s["done"] == 10 and s["universe"]["eligible_all_shards"] == 10
    summ = R.main(["merge", "--parts", str(tmp_path / "e2rows_s*_p*.npz"), "--out", str(tmp_path)])
    assert summ["files"] == [R.NOFP] and not (tmp_path / R.RANK_TRAIN).exists()
    with pytest.raises(SystemExit):
        _run(world, eng_dir, tmp_path / "x", "--n-queries", "5")                 # ни моделей, ни --no-fp


# ------------------------------------------------------------------------------------------------ кернелы
def test_kernel_builder(tmp_path):
    K.main(["--user", "u", "--root", str(tmp_path), "--e006-src", str(SRC), "--shards", "2", "--n-queries", "30",
            "--hours", "2", "--no-pseudo", "--merge"])
    for k in range(2):
        meta = json.loads((tmp_path / f"casmi-e2rows-s{k}" / "kernel-metadata.json").read_text())
        assert meta["id"] == f"u/casmi-e2rows-s{k}" and meta["kernel_sources"] == ["u/casmi-pvfp-data", K.HOLD_KERNEL]
        assert meta["competition_sources"] == [K.COMPETITION] and not meta["enable_gpu"]
        assert K.COCO_DS in meta["dataset_sources"] and K.RDKIT_DS in meta["dataset_sources"]
        assert K.BIO_DS in meta["dataset_sources"]                    # пул как у Engine 2 рантайма (--bio-src sergiomalv)
        run = (tmp_path / f"casmi-e2rows-s{k}" / "run.py").read_text()
        assert f"SHARD = {k}\n" in run and "N_SHARDS = 2\n" in run and "'eng/casmi_engine.py'" in run
        assert "'fold': 0" in run and "'bio': True" in run
        argv = _const(run, "BUILD_ARGV")
        assert "--root" not in argv and argv[:2] == ["--user", "u"]
    meta = json.loads((tmp_path / "casmi-e2rows" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/casmi-e2rows-s0", "u/casmi-e2rows-s1"] and not meta["competition_sources"]
    K.main(["--user", "u", "--root", str(tmp_path), "--e006-src", str(SRC), "--dev", "--gpu", "--no-pseudo",
            "--no-fp", "--bio", "sergiomalv/casmi-chebi-lmsd-structures"])
    meta = json.loads((tmp_path / "casmi-e2rows-dev" / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and meta["machine_shape"] == "NvidiaTeslaT4" and meta["kernel_sources"] == ["u/casmi-pvfp-data"]
    assert "sergiomalv/casmi-chebi-lmsd-structures" in meta["dataset_sources"]
    run = (tmp_path / "casmi-e2rows-dev" / "run.py").read_text()
    assert "'--n-queries', '40'" in run and "'--folds', '0', '1', '2', '3'" in run and "'fold': None" in run
    with pytest.raises(AssertionError):
        K.main(["--user", "u", "--root", str(tmp_path), "--e006-src", str(SRC), "--hours", "11.5", "--no-pseudo"])
    K.main(["--user", "u", "--root", str(tmp_path / "nb"), "--e006-src", str(SRC), "--shards", "1", "--no-pseudo",
            "--no-bio"])
    meta = json.loads((tmp_path / "nb" / "casmi-e2rows-s0" / "kernel-metadata.json").read_text())
    assert K.BIO_DS not in meta["dataset_sources"]
    assert "'bio': False" in (tmp_path / "nb" / "casmi-e2rows-s0" / "run.py").read_text()
    run = (tmp_path / "casmi-e2rows" / "run.py").read_text()
    assert _const(run, "MERGE_ARGS") == ["--cv", "3", "--cv-iter", "200", "--fit-timing"]


def test_kernels_run_locally(world, tmp_path):
    """run.py шардов и сборки как на Kaggle (входы — синтетика в раскладке /kaggle/input, без GPU)."""
    kroot = tmp_path / "k"
    K.main(["--user", "u", "--root", str(kroot), "--e006-src", str(SRC), "--shards", "2", "--n-queries", "50",
            "--hours", "1", "--no-pseudo", "--merge", "--extra", "--workers 1 --part-size 2",
            "--merge-args", "--cv 2 --cv-iter 5 --fit-timing"])
    inp = world["dir"]
    outs = []
    for k in range(2):
        o = tmp_path / f"out_s{k}"
        env = dict(os.environ, E2_INPUT=str(inp), E2_OUT=str(o), E2_TMP=str(tmp_path / f"tmp_s{k}"))
        r = subprocess.run([sys.executable, str(kroot / f"casmi-e2rows-s{k}" / "run.py")], env=env, capture_output=True,
                           text=True, cwd=tmp_path)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
        assert "fp_bits COCONUT = биты пула: 96" in r.stdout and "готово" in r.stdout
        sj = json.loads((o / f"e2rows_s{k}.json").read_text())
        assert sj["pool"]["n_bio"] == 3 and sj["models"]["data_checked"] and not sj["partial"]
        outs.append(o)
    minp = tmp_path / "merge_in"
    minp.mkdir()
    for o in outs:
        shutil.copytree(o, minp / o.name)
    env = dict(os.environ, E2_INPUT=str(minp), E2_OUT=str(tmp_path / "out_m"), E2_TMP=str(tmp_path / "tmp_m"))
    r = subprocess.run([sys.executable, str(kroot / "casmi-e2rows" / "run.py")], env=env, capture_output=True,
                       text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    s = json.loads((tmp_path / "out_m" / "e2rows_summary.json").read_text())
    assert s["queries"] == 5 and set(s["files"]) == {R.NOFP, R.RANK_TRAIN, R.FPPAIR} and "cv" in s
    assert "fit_timing" in s and "partial: []" in r.stdout
    assert json.loads((tmp_path / "out_m" / "e2rows_inputs.json").read_text()).keys() == {"e2rows_s0.json",
                                                                                          "e2rows_s1.json"}


BANKS_ARGS = ["--banks", "casmi-e2banks", "--no-fp", "--folds", "0", "--data-kernel", "casmi-pvfp-data-ob"]


def test_kernel_builder_banks(tmp_path):
    """--banks (E2-BANKS): шарды без датасетов prvsiyan / sergiomalv — банки и данные pvfp на них же из kernel_sources,
    BANKS_BODY перед SHARD_BODY; сборка сверяет справки шардов (BANKS); неверные сочетания флагов — отказ."""
    base = ["--user", "u", "--e006-src", str(SRC), "--shards", "2", "--n-queries", "30", "--hours", "2", "--no-pseudo"]
    K.main(base + ["--root", str(tmp_path)] + BANKS_ARGS + ["--merge"])
    for k in range(2):
        d = tmp_path / f"casmi-e2rows-s{k}"
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["dataset_sources"] == ["u/rdkit-wheel", K.RDKIT_DS] and not meta["enable_gpu"]
        assert meta["kernel_sources"] == ["u/casmi-pvfp-data-ob", "u/casmi-e2banks"]
        run = (d / "run.py").read_text()
        cfg = _const(run, "CFG")
        assert cfg == dict(fold=None, bio=True, coco_check=True, banks="u/casmi-e2banks", banks_nbits=6930,
                           banks_dropped=list(EB.THIRD_PARTY_DIRS), banks_manifest=EB.MANIFEST)
        assert "e2rows_banks_s" in run and run.index(K.BANKS_BODY) < run.index(K.SHARD_BODY)
        assert run.count(BK.BANKS_KEY_SRC) == 1 and run.index(BK.BANKS_KEY_SRC) < run.index(K.SHARD_BODY)
        assert "банки Engine 2 — u/casmi-e2banks" in run and "'--no-fp'" not in _const(run, "RUN_ARGS")
        assert "--banks" in _const(run, "BUILD_ARGV") and "--root" not in _const(run, "BUILD_ARGV")
    mrun = (tmp_path / "casmi-e2rows" / "run.py").read_text()
    assert _const(mrun, "BANKS") == "u/casmi-e2banks" and mrun.index(K.BANKS_MERGE_BODY) < mrun.index(K.MERGE_BODY)
    assert "e2banks_key" not in mrun                    # сборка сверяет banks_key справок шардов, манифест не читает
    K.main(base + ["--root", str(tmp_path / "mo")] + BANKS_ARGS + ["--merge-only"])
    assert _const((tmp_path / "mo" / "casmi-e2rows" / "run.py").read_text(), "BANKS") == "u/casmi-e2banks"
    assert not (tmp_path / "mo" / "casmi-e2rows-s0").exists()
    no_fp = [a for a in BANKS_ARGS if a != "--no-fp"]
    no_dk = BANKS_ARGS[:-2]
    for bad in (no_fp, BANKS_ARGS + ["--no-bio"], BANKS_ARGS + ["--no-coco"], BANKS_ARGS + ["--bio", K.BIO_DS],
                no_dk, no_dk + ["--data-kernel", "casmi-pvfp-data"], BANKS_ARGS + ["--banks", "a/b/c"]):
        with pytest.raises(SystemExit):
            K.main(base + ["--root", str(tmp_path / "bad")] + bad)
    # без --banks — как прежде (test_kernel_builder, test_kernel_folders_fresh): --bio по умолчанию — sergiomalv
    K.main(base + ["--root", str(tmp_path / "plain"), "--no-fp"])
    run = (tmp_path / "plain" / "casmi-e2rows-s0" / "run.py").read_text()
    assert "banks" not in _const(run, "CFG") and "e2rows_banks" not in run
    assert K.BIO_DS in json.loads((tmp_path / "plain" / "casmi-e2rows-s0" / "kernel-metadata.json").read_text())[
        "dataset_sources"]


def _sha(p) -> str:
    import hashlib
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def _banks_inputs(world, root, third=False, ref="rerun") -> tuple[pathlib.Path, dict]:
    """/kaggle/input шарда на банках: соревнование, выход кернела банков notebooks/u/casmi-e2banks (COCONUT и bio
    синтетического мира + манифест EB.file_record с изменчивыми полями), данные pvfp со справкой e2banks_ref.json.
    ref — справка pvfp: 'rerun' — pvfp собран на перезапуске кернела банков с теми же файлами (другой sha256 манифеста,
    тот же banks_key), 'other' — на банках с другим файлом (другой banks_key), 'old' — прежний формат (только sha256 того
    же манифеста). → (вход, {man, msha, key, ref — справка pvfp})."""
    from helpers import manifest_file_changed, manifest_rerun
    inp = root / "in"
    shutil.copytree(world["comp"], inp / "comp")
    bd = inp / "notebooks" / "u" / "casmi-e2banks"
    bd.mkdir(parents=True)
    for f in ("coco_fp.npy", "coco_mass.npy", "coco_meta.pkl", "fp_bits.npy"):
        shutil.copy(world["coco"] / f, bd / f)
    for f in ("bio_fp.npy", "bio_mass.npy", "bio_meta.pkl"):
        shutil.copy(world["bio"] / f, bd / f)
    info = json.loads((world["pvfp"] / "info.json").read_text())
    man = dict(format=EB.FORMAT, nbits=NBITS, coco=dict(rows=len(COCONUT)), bio=dict(rows=len(BIO)),
               train=dict(valid_structures=info["pool_train_fp"]), files={f: EB.file_record(bd / f) for f in EB.BANK_FILES},
               sources=dict(lmsd=dict(sha256="a" * 64, downloaded_utc="2026-10-23T10:00:00Z", last_modified=None)),
               created_utc="2026-10-23T10:30:00Z")
    (bd / EB.MANIFEST).write_text(json.dumps(man))
    msha, key = _sha(bd / EB.MANIFEST), BK.e2banks_key(man)
    shutil.copytree(world["pvfp"].parent, inp / "pvfp-data")
    ref_man = manifest_rerun(man) if ref == "rerun" else manifest_file_changed(man) if ref == "other" else man
    rec = dict(kernel="u/casmi-e2banks", manifest_sha256=hashlib.sha256(json.dumps(ref_man).encode()).hexdigest())
    if ref != "old":
        rec["banks_key"] = BK.e2banks_key(ref_man)
    (inp / "pvfp-data" / "pvfp" / "e2banks_ref.json").write_text(json.dumps(rec))
    if third:
        (inp / "datasets" / "prvsiyan" / "coconut-casmi26-candidates").mkdir(parents=True)
    return inp, dict(man=man, msha=msha, key=key, ref=rec)


def _run_kernel(script, inp, out, tmp, cwd):
    """run.py кернела на подставном /kaggle/input (E2_INPUT / E2_OUT / E2_TMP)."""
    env = dict(os.environ, E2_INPUT=str(inp), E2_OUT=str(out), E2_TMP=str(tmp))
    return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, cwd=cwd)


def test_kernels_run_locally_banks(world, tmp_path):
    """run.py шардов --banks и сборки на синтетике: банки — выход кернела (не датасеты), сверка по banks_key (sha256
    файлов банков и nbits). Перезапуск кернела банков с теми же файлами (другие created_utc / даты источников, другой
    sha256 манифеста) цепочку не рвёт: pvfp собран на одном прогоне банков, шард 0 — на другом, шард 1 — на третьем, а
    e2rows_banks.json — один banks_key. Другой файл банков — отказ шарда (pvfp) и сборки (шард); справки прежнего формата
    (только sha256 манифеста) — отказ с понятным текстом; сторонний банк во входах — отказ шарда."""
    from helpers import banks_key_ref, manifest_rerun
    kroot = tmp_path / "k"
    K.main(["--user", "u", "--root", str(kroot), "--e006-src", str(SRC), "--shards", "2", "--n-queries", "50",
            "--hours", "1", "--no-pseudo", "--merge", "--extra", "--workers 1 --part-size 2", "--merge-args",
            "--cv 2 --cv-iter 5", "--banks-nbits", str(NBITS)] + BANKS_ARGS)
    inp, t = _banks_inputs(world, tmp_path)
    assert t["ref"]["manifest_sha256"] != t["msha"] and t["ref"]["banks_key"] == t["key"] == banks_key_ref(t["man"])
    bd = inp / "notebooks" / "u" / "casmi-e2banks"
    minp = tmp_path / "merge_in"
    minp.mkdir()
    msha = []
    for k in range(2):
        if k == 1:                                       # шард 1 — на ещё одном прогоне кернела банков (те же файлы)
            (bd / EB.MANIFEST).write_text(json.dumps(manifest_rerun(t["man"], "s1"), indent=1))
        msha.append(_sha(bd / EB.MANIFEST))
        o = tmp_path / f"out_s{k}"
        r = _run_kernel(kroot / f"casmi-e2rows-s{k}" / "run.py", inp, o, tmp_path / f"tmp_s{k}", tmp_path)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
        assert "банки:" in r.stdout and f"fp_bits COCONUT = биты пула: {NBITS}" in r.stdout and "готово" in r.stdout
        rec = json.loads((o / f"e2rows_banks_s{k}.json").read_text())
        assert rec["banks_key"] == t["key"] and rec["manifest_sha256"] == msha[k]       # sha256 манифеста — справочно
        assert rec["kernel"] == "u/casmi-e2banks" and rec["nbits"] == NBITS
        sj = json.loads((o / f"e2rows_s{k}.json").read_text())
        assert not sj["fp"] and sj["pool"]["n_bio"] == 3 and "casmi-e2banks" in sj["pool"]["bio"].split("/")
        shutil.copytree(o, minp / o.name)
    assert msha[0] == t["msha"] and len({t["ref"]["manifest_sha256"], *msha}) == 3   # три манифеста, один banks_key
    r = _run_kernel(kroot / "casmi-e2rows" / "run.py", minp, tmp_path / "out_m", tmp_path / "tmp_m", tmp_path)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    b = json.loads((tmp_path / "out_m" / "e2rows_banks.json").read_text())
    assert b["banks_key"] == t["key"] and b["kernel"] == "u/casmi-e2banks" and b["manifest_sha256"] == sorted(msha)
    assert set(b["shards"]) == {"e2rows_banks_s0.json", "e2rows_banks_s1.json"}
    s = json.loads((tmp_path / "out_m" / "e2rows_summary.json").read_text())
    assert s["files"] == [R.NOFP] and set(json.loads((tmp_path / "out_m" / "e2rows_inputs.json").read_text())) == {
        "e2rows_s0.json", "e2rows_s1.json"}
    # сборка: справка шарда 1 о банках с другим файлом (другой banks_key) → отказ; справка прежнего формата → отказ
    p1 = minp / "out_s1" / "e2rows_banks_s1.json"
    for i, (bad, match) in enumerate(((dict(rec, banks_key="0" * 64), "шарды на разных банках"),
                                      ({k: v for k, v in rec.items() if k != "banks_key"},
                                       "справки шардов без banks_key: ['e2rows_banks_s1.json']"))):
        p1.write_text(json.dumps(bad))
        r = _run_kernel(kroot / "casmi-e2rows" / "run.py", minp, tmp_path / f"out_m{i + 2}", tmp_path / "tmp_m",
                        tmp_path)
        assert r.returncode != 0 and match in r.stderr, r.stderr[-2000:]
        assert not (tmp_path / f"out_m{i + 2}" / "e2rows_banks.json").exists()
    # шард: pvfp собран на банках с другим файлом / справка pvfp прежнего формата / сторонний банк — отказ до симуляции
    for ref, third, match in (("other", False, "pvfp собраны на других банках"),
                              ("old", False, "pvfp/e2banks_ref.json без banks_key"),
                              ("rerun", True, "сторонние банки")):
        inp3, _ = _banks_inputs(world, tmp_path / f"bad_{ref}", third=third, ref=ref)
        out3 = tmp_path / f"out_{ref}"
        r = _run_kernel(kroot / "casmi-e2rows-s0" / "run.py", inp3, out3, tmp_path / f"tmp_{ref}", tmp_path)
        assert r.returncode != 0 and match in r.stderr, r.stderr[-2000:]
        assert not (out3 / "e2rows_s0.json").exists() and not (out3 / "e2rows_banks_s0.json").exists()


# ------------------------------------------------------------------------------------------------ мелкие проверки
def test_bio_pool_merge(world):
    """--bio как build_pool движка: ключи ChEBI / LIPID MAPS не из пула добавляются (по массе) все, повторы внутри bio
    тоже (k2i — первое вхождение); уже имеющиеся в пуле — нет."""
    base = R.load_pool(world["pvfp"])
    P = R.load_pool(world["pvfp"], world["bio"])
    assert P["n_bio"] == 3 and len(P["keys"]) == len(base["keys"]) + 3 and np.all(np.diff(P["mass"]) >= 0)
    assert P["k2i"].index.is_unique and set(P["keys"]) == set(base["keys"]) | {ik14(s) for s in BIO}
    assert int((P["keys"] == ik14("OCC(O)CO")).sum()) == 2
    i = int(P["k2i"][ik14("OCC(O)CO")])
    assert P["smiles"][i] == "OCC(O)CO" and np.array_equal(P["fp"][i], world["bio_fp"][1])


def test_check_outputs_rejects_bad_files(merged, tmp_path):
    good = merged["out"]
    for name in (R.NOFP, R.RANK_TRAIN, R.FPPAIR):
        shutil.copy(good / name, tmp_path / name)
    assert R.check_outputs(tmp_path)
    z = dict(np.load(tmp_path / R.NOFP))
    bad = dict(z, G=z["G"][::-1].copy())                                   # группы не по возрастанию
    np.savez(tmp_path / R.NOFP, **bad)
    with pytest.raises(AssertionError):
        R.check_outputs(tmp_path)
    X = z["X"].copy()
    X[:, R.FP_COLS[0]] = 1.0                                               # FP-колонка в nofp-строках
    np.savez(tmp_path / R.NOFP, **dict(z, X=X))
    with pytest.raises(AssertionError, match="FP-колонки"):
        R.check_outputs(tmp_path)
    np.savez(tmp_path / R.NOFP, **dict(z, blocks=np.array(list(R.NOFP_BLOCKS), dtype=object)))   # object-массив
    with pytest.raises(ValueError):
        R.check_outputs(tmp_path)
    np.savez(tmp_path / R.NOFP, **z)
    rt = dict(np.load(good / R.RANK_TRAIN))
    u = set(np.unique(rt["G"]).tolist())
    g1 = min(g for g in u if g % 2 == 0 and g + 1 in u)
    keep = rt["G"] != g1                                                   # запрос без одного из классов
    np.savez(tmp_path / R.RANK_TRAIN, **{k: v[keep] for k, v in rt.items()})
    with pytest.raises(AssertionError, match="целые запросы"):
        R.check_outputs(tmp_path)
    assert R.first_hit_rr(np.array([0.1, 0.9, 0.9]), np.array([0, 0, 1])) == 0.5   # порядок mergesort при равенстве
    assert R.first_hit_rr(np.array([0.3]), np.array([0])) == 0.0


# ------------------------------------------------------------------------------------------------ доработки ревью
def _clean_forbidden() -> list[str]:
    """CLEAN_FORBIDDEN сборщика E006 (scripts/prepare_kaggle_e006.py, чужой пакет — читается через ast, не импорт)."""
    src = (ROOT / "scripts" / "prepare_kaggle_e006.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CLEAN_FORBIDDEN":
            return list(ast.literal_eval(node.value))
    raise AssertionError("CLEAN_FORBIDDEN не найден")


def test_output_names_pass_clean_check():
    """Имена выходов и строки подключения из докстринга (шаги 2, 4, 5) не содержат токенов CLEAN_FORBIDDEN: --clean
    сборка, подключившая строки, не упадёт на check_clean из-за имён файлов."""
    bad = _clean_forbidden()
    assert "sim_rank_rows_fppair" in bad and "E.find('rank_train.npz')" in bad
    wiring = [*R.OUTPUT_NAMES, "E.find('rank_train_ours.npz'), fp_models,",
              "pair_rank_path=E.find('e2_pair_rows_ours.npz')", "E.find('sim_rank_rows_nofp_ours.npz')",
              "pvr, nfeat = fit_pv_rankers(_ours_rows(pv_rank_path))", "fp_single_ours.pt", "fp_merged_ours.pt"]
    assert not [(w, t) for w in wiring for t in bad if t in w]
    assert len(set(R.OUTPUT_NAMES)) == 3 and all(n.endswith("_ours.npz") for n in R.OUTPUT_NAMES)


def test_frag_pool_matches_engine_and_times_out(W, E, models):
    """FragPool: compute_frag движка без изменений на одном пуле процессов (≡ E.compute_frag); зависшая пачка —
    TimeoutError, пул пересоздаётся и работает дальше."""
    t = _tasks(W, n=100, seed=2)[0][0]
    q = W.query(t, models, R.RowCfg())

    def recs():
        return [dict(cand=q["cand"], specs=list(q["specs"]), mode=float(np.mean(q["modes"])), modes=q["modes"],
                     adducts=q["adducts"])]
    import multiprocessing
    orig = multiprocessing.Pool
    a, b = recs(), recs()
    E.compute_frag(a, 1)
    fp = R.FragPool(2, 60)
    try:
        fp.compute_frag(E, b)
        fp.compute_frag(E, recs())                            # тот же пул: второй вызов без нового fork
        assert fp.n_maps == 2 and fp.n_restarts == 0 and multiprocessing.Pool is orig     # подмена снята
        for k in ("frag", "frag_ad", "frag_mean", "frag_pol"):
            assert np.array_equal(a[0][k], b[0][k])
    finally:
        fp.close()
    slow = R.FragPool(1, 0.5)
    try:
        with pytest.raises(TimeoutError):
            slow.map(time.sleep, [5])
        assert slow.n_restarts == 1 and slow.map(abs, [-2, 3]) == [2, 3]
    finally:
        slow.close()


def test_part_writer_checks_before_append(tmp_path):
    """Ошибка формы любого класса запроса — ValueError до записи: в части нет половины запроса и массивов разной длины;
    часть пишется атомарно (без .tmp), on_flush — после записи."""
    calls = []
    w = R.PartWriter(tmp_path, 3, True, part_size=2, on_flush=lambda: calls.append(w.part))

    def entry(gid, n, bad=None):
        feats = {k: np.zeros((n, R.BLOCK_WIDTH[k.replace("_fp", "").replace("_nofp", "")]), np.float32)
                 for k in R.STORED}
        if bad:
            feats[bad] = np.zeros((n, 1), np.float32)
        return (gid, gid % 2 + 1, 0, np.arange(n), np.ones(n, np.int8), feats, dict(gid=gid, qid=gid // 2))
    with pytest.raises(ValueError, match="fragx"):
        w.add_query([entry(0, 3), entry(1, 3, bad="fragx")])
    assert all(len(v) == 0 for v in w.rows.values()) and not w.groups
    with pytest.raises(ValueError, match="меток"):
        e = list(entry(2, 4))
        e[4] = np.ones(3, np.int8)
        w.add_query([tuple(e)])
    w.add_query([entry(4, 3), entry(5, 2)])
    assert not w.maybe_flush()
    w.add_query([entry(6, 1)])
    assert w.maybe_flush()                                    # part_size = 2 → запись
    assert calls == [1] and w.files == ["e2rows_s3_p000.npz"] and not list(tmp_path.glob("*.tmp"))
    z = np.load(tmp_path / "e2rows_s3_p000.npz")
    assert len(z["G"]) == 6 and z["G"].tolist() == [4, 4, 4, 5, 5, 6]
    assert pd.read_parquet(tmp_path / "e2rows_s3_p000.groups.parquet")["gid"].tolist() == [4, 5, 6]
    assert not w.flush()


def test_run_shard_reports_partial_and_budget(W, models, tmp_path):
    """report после каждой части (partial = True), итог — partial = False; бюджет --hours исчерпан — новых запросов нет."""
    tasks, cfg = _tasks(W, n=100, seed=0)
    cfg.part_size, cfg.workers = 1, 1
    got = []
    res = R.run_shard(W, tasks, models, cfg, tmp_path, report=got.append)
    assert res["partial"] is False and res["done"] == len(tasks) == len(got)
    assert all(r["partial"] for r in got) and [r["done"] for r in got] == list(range(1, len(tasks) + 1))
    assert [len(r["files"]) for r in got] == list(range(1, len(tasks) + 1))
    cfg.hours = 1e-9
    (tmp_path / "b").mkdir()
    res = R.run_shard(W, tasks, models, cfg, tmp_path / "b")
    assert res["stopped_by_budget"] and res["done"] == 0 and res["files"] == []


def test_merge_pv_cap_whole_queries(merged, tmp_path):
    """--pv-max-rows: rank_train_ours — целые запросы (оба класса) в порядке хеша QID, не больше лимита строк;
    fppair / nofp — все строки; check_outputs сверяет base подмножества с fppair."""
    out = merged["out"]
    total = merged["summ"]["rows"]
    cap = total // 2
    summ = R.merge([str(out / "e2rows_s*_p*.npz")], tmp_path, pv_max_rows=cap)
    rep = R.check_outputs(tmp_path)
    rt, no = np.load(tmp_path / R.RANK_TRAIN), np.load(tmp_path / R.NOFP)
    assert 0 < len(rt["G"]) <= cap and len(no["G"]) == total and summ["pv_rows"]["rows"] == len(rt["G"])
    q_in = set((rt["G"] // 2).tolist())
    assert set(no["G"][np.isin(no["G"] // 2, list(q_in))].tolist()) == set(rt["G"].tolist())   # целые запросы
    assert rep[R.RANK_TRAIN]["queries"] == len(q_in) < merged["summ"]["queries"]
    g = pd.read_parquet(tmp_path / "e2rows_groups.parquet")
    assert int(g["in_pv"].sum()) == summ["pv_rows"]["groups"]
    again = R.pv_rows_mask(no["G"], cap)
    assert np.array_equal(again, np.isin(no["G"], rt["G"]))     # детерминировано
    assert R.pv_rows_mask(no["G"], 0).all()


class _HGBStub:
    """sklearn.ensemble.HistGradientBoostingClassifier для CV без sklearn: логистика первой колонки."""

    def __init__(self, random_state=0, **kw):
        self.kw = kw

    def fit(self, X, Y, sample_weight=None):
        assert len(X) == len(Y) == len(sample_weight)
        return self

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.column_stack([1 - p, p])


def test_cv_eval_and_fit_timing(merged, E, tmp_path, monkeypatch):
    """CV merge (заглушка HGB): pv учится только на строках rank_train_ours, оценка — на всех группах; MRR по классам и
    режимам; время обучения ранкеров рантайма (HGB — заглушка, PairTail — настоящий LightGBM)."""
    ens = types.ModuleType("sklearn.ensemble")
    ens.HistGradientBoostingClassifier = _HGBStub
    skl = types.ModuleType("sklearn")
    skl.ensemble = ens
    monkeypatch.setitem(sys.modules, "sklearn", skl)
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", ens)
    out = merged["out"]
    cv = R.cv_eval(out, E, k=2, max_iter=3)
    assert set(cv["mrr"]) == {"pv", "fz", "blend", "ours", "lib"} and cv["pv_train_rows"] == merged["summ"]["rows"]
    for v in cv["mrr"].values():
        assert v["n"] == merged["summ"]["groups"] and set(v["by_mode"]) <= {"enveda", "np"} and 0 <= v["all"] <= 1
        assert set(next(iter(v["by_mode"].values()))) == {"c1", "c2"}
    capped = tmp_path / "capped"
    R.merge([str(out / "e2rows_s*_p*.npz")], capped, pv_max_rows=merged["summ"]["rows"] // 2)
    cv2 = R.cv_eval(capped, E, k=2, max_iter=3)
    assert cv2["pv_train_rows"] < merged["summ"]["rows"] and cv2["mrr"]["pv"]["n"] == merged["summ"]["groups"]
    pytest.importorskip("lightgbm")
    ft = R.fit_timing(out, E)
    assert {"ours", "pv", "pair"} <= set(ft) and ft["pv"]["n_fit"] == 8 and ft["ours"]["n_fit"] == 4
    assert ft["pair"]["width"] == 39 and ft["sec_total"] >= 0


def test_kernel_folders_fresh(tmp_path):
    """Папки кернелов в artifacts/kaggle совпадают со свежей сборкой по их BUILD_ARGV (код в run.py — текущий)."""
    root = config.artifacts_dir() / "kaggle"
    dirs = sorted(d for d in root.glob("casmi-e2rows*") if (d / "run.py").is_file())
    if not dirs:
        pytest.skip("папок кернелов casmi-e2rows* нет")
    for d in dirs:
        run = (d / "run.py").read_text()
        argv = _const(run, "BUILD_ARGV")
        if "--no-pseudo" not in argv and "--answers" not in argv and \
                not (config.artifacts_dir() / "pseudo" / "answers.csv").exists():
            pytest.skip("нет artifacts/pseudo/answers.csv")
        fresh = tmp_path / d.name
        K.main([*argv, "--root", str(fresh)])
        for f in ("run.py", "kernel-metadata.json"):
            assert (fresh / d.name / f).read_bytes() == (d / f).read_bytes(), f"{d.name}/{f} устарел: пересобери"


def test_npex_query_comes_from_npex_and_class2_hides_all():
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("e2_rows_npex", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "e2_rows_npex.py")
    N = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(N)
    lib = np.array([0, 1, 1, 0])
    W = SimpleNamespace(lib=lib, lib_code={N.NPEX: 1}, group_rows=lambda g: np.array([0, 1, 2, 3]), eligible=lambda r, c: np.ones(len(r), bool))
    t = N.make_task(W, dict(mk="K"), np.random.default_rng(0), SimpleNamespace(max_q_np=6, classes=(2,)))
    assert set(t["rows"]) == {1, 2} and t["classes"] == [2] and list(t["hide"][2]) == [0, 1, 2, 3] and list(t["hide"][1]) == [1, 2]
