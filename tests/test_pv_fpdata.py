"""WP8a: подготовка данных FPNet prvsiyan (scripts/build_pv_fpdata.py) на синтетическом train, совместимость с
перенесённым кодом обучения (casmi.pv_fpmodel) и прогон обоих run.py кернелов (scripts/prepare_kaggle_pvfp.py) на CPU."""
import hashlib
import json
import os
import re
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import build_e2_banks as EB  # noqa: E402
import build_pv_fpdata as B  # noqa: E402
import e2banks_key as BK  # noqa: E402
import prepare_kaggle_pvfp as K  # noqa: E402
from rdkit import Chem  # noqa: E402

from casmi import fpnet, tracking  # noqa: E402
from casmi import pv_fpmodel as pvm  # noqa: E402

TINY = ["--steps", "6", "--bs", "4", "--d", "32", "--layers", "1", "--K", "3", "--warm", "2", "--val_every", "3"]

# структуры train: (SMILES, библиотека); изомеры C2H6O / C3H8O / C7H6O3 дают негативы в окне ±10 ppm
TRAIN_SMI = [("CCO", "enveda-180"), ("COC", "gnps"), ("CCCO", "enveda-180"), ("CC(C)O", "mona"),
             ("Oc1ccccc1", "gnps"), ("OC(=O)c1ccccc1O", "enveda-180"), ("OC(=O)c1ccc(O)cc1", "gnps"),
             ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "mona"), ("CC(=O)Nc1ccc(O)cc1", "enveda-180"), ("c1ccncc1", "gnps")]
BAD_SMI = "C1CC(("                      # RDKit не разберёт → структуры нет в пуле → её спектры выброшены
COCO_SMI = ["Oc1ccccc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCCCO", "CC(C)CO", "OCCCO", "COc1ccccc1"]


def ik14(smi):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def _spectrum(rng, n, prec):
    mz = np.sort(rng.uniform(20.0, prec + 5.0, n))
    return mz.tolist(), rng.uniform(0.0, 1.0, n).tolist()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Синтетические входы: train.parquet (2 row group), каталог COCONUT prvsiyan, таблица структур, два сплита."""
    d = tmp_path_factory.mktemp("pvfp_in")
    rng = np.random.default_rng(0)
    bits = np.sort(rng.choice(10407, 96, replace=False)).astype(np.int64)
    coco = d / "coco"
    coco.mkdir()
    np.save(coco / "fp_bits.npy", bits)
    B._fp_init(str(coco / "fp_bits.npy"))
    res = [B.fp_and_mass(s) for s in COCO_SMI]
    co_fp = np.stack([r[0] for r in res])
    co_fp[0] = 0xFF                      # фенол: у COCONUT свой фингерпринт — пул обязан взять его, а не train
    np.save(coco / "coco_fp.npy", co_fp)
    np.save(coco / "coco_mass.npy", np.array([r[1] for r in res]))
    pickle.dump({"keys": [ik14(s) for s in COCO_SMI], "smiles": COCO_SMI, "nbits": len(bits)},
                open(coco / "coco_meta.pkl", "wb"))

    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[2M+Na]+", "[M+Li]+", "[M+CH2O2-H]-"]
    instr = ["timsTOF", "Orbitrap", "LC-ESI-QTOF", None, "ion trap"]
    ces = [[20.0], [20.0, 40.0, 60.0], None, [-35.0], [float("nan")]]
    rows = []
    for si, (smi, lib) in enumerate(TRAIN_SMI + [(BAD_SMI, "gnps")]):
        key = ik14(smi) if smi != BAD_SMI else "BADBADBADBADBA"
        prec = 100.0 + 37.0 * si
        for j in range(3 + si % 3):
            n = [12, 40, 300, 5, 150][(si + j) % 5]
            mz, it = _spectrum(rng, n, prec)
            rows.append(dict(inchikey14=key, normalized_smiles=smi, ingest_lib=lib, adduct=adducts[(si + j) % 6],
                             precursor_mz=prec, ionization_mode="negative" if (si + j) % 4 == 1 else "positive",
                             instrument_type=instr[(si + j) % 5], collision_energy_ev=ces[(si + j) % 5],
                             ms2_mzs=mz, ms2_normalized_intensities=it))
    # спектр, все пики которого выше прекурсора → после prep_peaks пуст и выброшен
    rows.append(dict(rows[0], ms2_mzs=[500.0, 600.0], ms2_normalized_intensities=[1.0, 0.5]))
    df = pd.DataFrame(rows)
    schema = pa.schema([("inchikey14", pa.string()), ("normalized_smiles", pa.string()), ("ingest_lib", pa.string()),
                        ("adduct", pa.string()), ("precursor_mz", pa.float64()), ("ionization_mode", pa.string()),
                        ("instrument_type", pa.string()), ("collision_energy_ev", pa.list_(pa.float64())),
                        ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float32()))])
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), d / "train.parquet",
                   row_group_size=17)
    st = pd.DataFrame({"normalized_smiles": [s for s, _ in TRAIN_SMI],
                       "inchikey14": [ik14(s) for s, _ in TRAIN_SMI]})
    st["metric_key"] = st["inchikey14"]
    st.loc[1, "metric_key"] = "TAUTOMERKEYXXX"           # ключ метрики ≠ InChIKey14: сплит ссылается на него
    st.to_parquet(d / "structures.parquet")
    (d / "art" / "splits").mkdir(parents=True)
    pd.DataFrame({"metric_key": ["TAUTOMERKEYXXX"]}).to_parquet(d / "art" / "splits" / "enveda.parquet")
    pd.DataFrame({"metric_key": [ik14("CC(=O)Nc1ccc(O)cc1")]}).to_parquet(d / "splits__npx.parquet")
    return dict(dir=d, df=df, bits=bits, st=st, coco=coco)


def _build(world, out, *extra):
    d = world["dir"]
    B.main(["--train", str(d / "train.parquet"), "--coco", str(world["coco"]), "--structures",
            str(d / "structures.parquet"), "--splits", str(d / "art" / "splits" / "enveda.parquet"),
            str(d / "splits__npx.parquet"), "--out", str(out), "--jobs", "1", *extra])
    return np.load(out / "ds" / "spec.npz"), pickle.load(open(out / "up_train" / "fp_meta.pkl", "rb"))


def test_fold_and_ce_helpers():
    keys = ["AAAAAAAAAAAAAA", "TAUTOMERKEYXXX", "QTBSBXVTEAMEQO"]
    assert B.fold_of(keys).tolist() == fpnet.fold_of(keys).tolist()
    assert B.parse_ce([20.0, 40.0, 60.0]) == 40.0 and B.parse_ce([-35.0]) == 35.0 and B.parse_ce(30.0) == 30.0
    assert B.parse_ce(None) == -1.0 and B.parse_ce([]) == -1.0 and B.parse_ce([float("nan")]) == -1.0


def test_prep_peaks_window_cap():
    rng = np.random.default_rng(1)
    mz = rng.uniform(50, 400, 600); it = rng.uniform(0, 1, 600)
    a, b = pvm.prep_peaks(mz, it, 380.0)
    assert len(a) == pvm.MAX_PEAKS and np.all(np.diff(a) >= 0) and a.max() <= 381.5
    assert b.max() == pytest.approx(1.0) and b.dtype == np.float32
    assert pvm.prep_peaks([500.0], [1.0], 100.0)[0].size == 0


def test_build_layout_and_values(world, tmp_path):
    out = tmp_path / "pvfp"
    z, meta = _build(world, out)
    df = world["df"]
    n = len(z["six"])
    assert z["off"][0] == 0 and z["off"][-1] == len(z["mz"]) == len(z["it"]) and len(z["off"]) == n + 1
    for k in ("prec", "ad", "ins", "ce", "mode", "is_val", "row", "is_val_f0", "is_val_f3"):
        assert len(z[k]) == n, k
    # выброшены: структура, которой нет в пуле, и спектр без пиков после prep_peaks
    kept = df.loc[z["row"]]
    assert (kept["normalized_smiles"] != BAD_SMI).all() and (len(df) - 1) not in set(z["row"].tolist())
    expect = [r for r in df.index if df.at[r, "normalized_smiles"] != BAD_SMI
              and len(pvm.prep_peaks(df.at[r, "ms2_mzs"], df.at[r, "ms2_normalized_intensities"],
                                     df.at[r, "precursor_mz"])[0])]
    assert z["row"].tolist() == expect
    # пики и признаки строк — ровно как их увидит модель на инференсе
    for i, r in enumerate(z["row"]):
        a, b = pvm.prep_peaks(df.at[r, "ms2_mzs"], np.float32(df.at[r, "ms2_normalized_intensities"]),
                              df.at[r, "precursor_mz"])
        np.testing.assert_array_equal(z["mz"][z["off"][i]:z["off"][i + 1]], a)
        np.testing.assert_array_equal(z["it"][z["off"][i]:z["off"][i + 1]], b)
        assert z["ad"][i] == pvm.ADDUCT_IX.get(df.at[r, "adduct"], pvm.ADDUCT_IX["<unk>"])
        assert z["ins"][i] == pvm.instr_family(df.at[r, "instrument_type"])
        assert z["mode"][i] == (1.0 if df.at[r, "ionization_mode"] == "positive" else -1.0)
        assert z["ce"][i] == pytest.approx(B.parse_ce(df.at[r, "collision_energy_ev"]))
        assert meta["keys"][z["six"][i]] == df.at[r, "inchikey14"]
    assert pvm.ADDUCT_IX["<unk>"] in set(z["ad"].tolist()) and -1.0 in set(z["ce"].tolist())
    # is_val — по структурам сплитов (через ключ метрики и напрямую), на уровне структуры
    val_ik = {ik14("COC"), ik14("CC(=O)Nc1ccc(O)cc1")}
    s_val = np.array([k in val_ik for k in meta["keys"]])
    np.testing.assert_array_equal(z["is_val"], s_val[z["six"]])
    np.testing.assert_array_equal(meta["val"], s_val)
    for k in range(4):
        f = B.fold_of(meta["metric_keys"]) == k
        np.testing.assert_array_equal(z[f"is_val_f{k}"], (s_val | f)[z["six"]])
    assert meta["metric_keys"][meta["keys"].index(ik14("COC"))] == "TAUTOMERKEYXXX"
    # пул: COCONUT ∪ train, уникальные ключи по возрастанию массы; фингерпринт train-структур по рецепту
    pm = pickle.load(open(out / "pool_meta.pkl", "rb"))
    mass, pfp = np.load(out / "pool_mass.npy"), np.load(out / "pool_fp.npy")
    assert np.all(np.diff(mass) >= 0) and len(set(pm["keys"])) == len(pm["keys"]) == len(mass) == len(pfp)
    assert pm["nbits"] == meta["nbits"] == len(world["bits"]) and pfp.shape[1] == (len(world["bits"]) + 7) // 8
    assert set(pm["keys"]) == {ik14(s) for s in COCO_SMI} | {ik14(s) for s, _ in TRAIN_SMI}
    B._fp_init(str(world["coco"] / "fp_bits.npy"))
    for smi, _ in TRAIN_SMI:
        j = pm["keys"].index(ik14(smi))
        if smi == "Oc1ccccc1":
            assert (pfp[j] == 0xFF).all()                 # структура COCONUT — его фингерпринт, как в E006
        else:
            np.testing.assert_array_equal(pfp[j], B.fp_and_mass(smi)[0])
            assert mass[j] == pytest.approx(B.fp_and_mass(smi)[1])
    info = json.loads((out / "info.json").read_text())
    assert info["spectra"] == n and info["val_structures"] == 2 and info["pool_train_rdkit_fail"] == 1


def test_cap_keeps_enveda(world, tmp_path):
    z, meta = _build(world, tmp_path / "cap", "--cap", "1")
    kept = world["df"].loc[z["row"]]
    per = kept.groupby("inchikey14").size()
    pub = kept[kept["ingest_lib"] != "enveda-180"].groupby("inchikey14").size()
    assert pub.max() == 1
    env = world["df"][(world["df"]["ingest_lib"] == "enveda-180")]
    assert (per.reindex(env["inchikey14"].unique()) >= 3).all()


def test_spawn_jobs_match_serial(world, tmp_path):
    z1, m1 = _build(world, tmp_path / "a")
    z2, m2 = _build(world, tmp_path / "b", "--jobs", "2")
    for k in z1.files:
        np.testing.assert_array_equal(z1[k], z2[k])
    assert m1["keys"] == m2["keys"]
    np.testing.assert_array_equal(np.load(tmp_path / "a" / "pool_fp.npy"), np.load(tmp_path / "b" / "pool_fp.npy"))


class RecRun:
    """casmi.tracking.Run-запись (W&B в тестах)."""
    def __init__(self, project, name, config, group=None, tags=None):
        self.project, self.name, self.config, self.group = project, name, config, group
        self.logs, self.summ, self.finished = [], {}, False

    def log(self, m, step=None):
        self.logs.append((step, dict(m)))

    def summary(self, m):
        self.summ.update(m)

    def finish(self):
        self.finished = True


def test_data_loads_and_trains(world, tmp_path, monkeypatch):
    out = tmp_path / "pvfp"
    z, meta = _build(world, out)
    D = pvm.Data(str(out / "ds" / "spec.npz"), str(out / "up_train"), str(out), device="cpu")
    assert (D.s2p >= 0).all() and len(D.tr) + len(D.va) == len(z["six"]) and len(D.va) > 0
    rng = np.random.default_rng(0)
    inp, ypos, cand = D.batch(D.tr[:4], K=5, rng=rng, aug=True, merge_p=1.0)
    assert ypos.shape == (4, D.nbits) and tuple(cand.shape) == (4, 6) and len(inp) == 8
    assert (cand[:, 0].numpy() == D.s2p[D.six[D.tr[:4]]]).all()
    Dh = pvm.Data(str(out / "ds" / "spec.npz"), str(out / "up_train"), str(out), val_key="is_val_f1")
    assert len(Dh.va) >= len(D.va)
    ck = tmp_path / "raw.pt"
    torch.manual_seed(0)                       # init модели — до сида main (как в оригинале): для сравнения с W&B
    pvm.main(["--spec", str(out / "ds" / "spec.npz"), "--fpdir", str(out / "up_train"), "--pooldir", str(out),
              "--out", str(ck), "--merge_p", "0.6", *TINY])
    raw = torch.load(ck, map_location="cpu", weights_only=False)
    # W&B ($CASMI_WANDB) — только запись: тот же чекпойнт; шаги, контроль hardneg-top1 и итог — в прогоне группы pvfp
    runs = []
    monkeypatch.setattr(tracking, "init", lambda *a, **k: runs.append(RecRun(*a, **k)) or runs[-1])
    monkeypatch.setenv("CASMI_WANDB", "p")
    torch.manual_seed(0)
    pvm.main(["--spec", str(out / "ds" / "spec.npz"), "--fpdir", str(out / "up_train"), "--pooldir", str(out),
              "--out", str(tmp_path / "raw_wb.pt"), "--merge_p", "0.6", *TINY])
    wb = torch.load(tmp_path / "raw_wb.pt", map_location="cpu", weights_only=False)
    assert wb["step"] == raw["step"] and all(torch.equal(wb["model"][k], raw["model"][k]) for k in raw["model"])
    (r,) = runs
    assert (r.project, r.name, r.group, r.finished) == ("p", "raw_wb", "pvfp", True) and r.config["merge_p"] == 0.6
    assert [s for s, m in r.logs if "train/bce" in m] == [0]
    assert {"train/ctr", "train/top1", "train/lr", "train/elapsed_s", "train/spec_per_s"} <= set(r.logs[0][1])
    val = [(s, m) for s, m in r.logs if "val/hardneg_top1" in m]
    assert [s for s, _ in val] == [3, 6] and r.summ["best_step"] == raw["step"]      # шаг чекпойнта, как wandb_backfill
    assert raw["step"] in [s for s, m in val if m["val/best"] == 1]
    assert r.summ["best_hardneg_top1"] == max(m["val/hardneg_top1"] for _, m in val) and r.summ["nbits"] == D.nbits
    assert "opt" in raw and raw["nbits"] == D.nbits
    dst = tmp_path / "fp_merged_ours.pt"
    pvm.export_checkpoint(ck, dst, best_hardneg_top1=0.5)
    ex = torch.load(dst, map_location="cpu", weights_only=False)
    assert "opt" not in ex and set(pvm.CKPT_KEYS) <= set(ex) and ex["meta"]["best_hardneg_top1"] == 0.5
    net = pvm.FPNet(ex["nbits"], d=ex["d"], layers=ex["layers"]).eval()   # как load_fp_models движка E006
    net.load_state_dict(ex["model"])
    a, b = pvm.prep_peaks([50.0, 80.0, 120.0], [1.0, 0.3, 0.6], 150.0)
    T = torch.as_tensor
    with torch.no_grad():
        y = net(T(a[None]), T(b[None]), T(np.zeros((1, 3), bool)), T([150.0]), T([0]), T([0]), T([25.0]), T([1.0]))
    assert y.shape == (1, D.nbits) and torch.isfinite(y).all()


def test_val_history():
    text = ("step 0 bce 0.69 ctr 4.1 top1 0.020\n  VAL step 1999 bce 0.1234 hardneg-top1 0.412  <- best\n"
            "  VAL step 3999 bce 0.1100 hardneg-top1 0.455  <- best\n")
    text += "  VAL step 5999 bce 0.1300 hardneg-top1 0.455\n  VAL step 7999 bce 0.1400 hardneg-top1 0.455  <- best\n"
    assert pvm.val_history(text)[:2] == [(1999, 0.1234, 0.412, True), (3999, 0.11, 0.455, True)]
    assert pvm.val_history(text)[2][3] is False
    assert pvm.best_from_log(text) == (8000, 0.455)       # равенство в логе (округление) — решает отметка
    assert pvm.best_from_log("step 0 bce 0.69") is None


def test_kernel_builders(tmp_path):
    K.main(["--user", "u", "--stage", "data", "--root", str(tmp_path)])
    K.main(["--user", "u", "--stage", "train", "--root", str(tmp_path)])
    K.main(["--user", "u", "--stage", "train", "--holdout-fold", "2", "--root", str(tmp_path), "--models", "merged"])
    md = json.loads((tmp_path / "pvfp_data" / "kernel-metadata.json").read_text())
    assert not md["enable_gpu"] and md["kernel_sources"] == ["u/casmi-train-base"]
    assert "prvsiyan/coconut-casmi26-candidates" in md["dataset_sources"]
    mt = json.loads((tmp_path / "pvfp_train" / "kernel-metadata.json").read_text())
    assert mt["enable_gpu"] and mt["machine_shape"] == "NvidiaTeslaT4" and mt["kernel_sources"] == ["u/casmi-pvfp-data"]
    for k in ("pvfp_data", "pvfp_train", "pvfp_hold2"):
        compile((tmp_path / k / "run.py").read_text(), k, "exec")
    tr, da = (tmp_path / "pvfp_train" / "run.py").read_text(), (tmp_path / "pvfp_data" / "run.py").read_text()
    assert "'wandb': 'casmi26'" in tr and "'wandb_group': 'pvfp'" in tr and "WANDB_DIR=WORK" in tr   # W&B обучения
    assert "'casmi/tracking.py'" in tr and "'casmi/tracking.py'" not in da
    jobs = K.train_jobs(["single", "merged"], 110, None, "")
    assert [j["name"] for j in jobs] == ["fp_single_ours", "fp_merged_ours"] and jobs[1]["crit"] == 0.47
    assert jobs[0]["args"][:2] == ["--merge_p", "0.0"] and jobs[1]["args"][:2] == ["--merge_p", "0.6"]
    h = K.train_jobs(["merged"], 50, 2, "--steps 9")
    assert h[0]["name"] == "fp_merged_ours_h2" and "is_val_f2" in h[0]["args"] and h[0]["args"][-2:] == ["--steps", "9"]
    assert "--steps" not in jobs[0]["args"] and _consts(tmp_path / "pvfp_train")["CFG"]["interim"] is False
    assert _consts(tmp_path / "pvfp_train")["CFG"]["min_gpus"] == 0      # 2 × 110 мин друг за другом укладываются


def test_kernel_builders_banks(tmp_path):
    """--stage data --banks (E2-BANKS): новый кернел casmi-pvfp-data-ob, COCONUT и fp_bits — выход кернела банков
    (kernel_sources), сторонних датасетов нет; --bio, --slug casmi-pvfp-data, --stage train — отказ; без флага — прежний."""
    K.main(["--user", "u", "--stage", "data", "--root", str(tmp_path), "--banks", "casmi-e2banks"])
    kd = tmp_path / "pvfp_data_ob"
    md = json.loads((kd / "kernel-metadata.json").read_text())
    assert md["id"] == "u/casmi-pvfp-data-ob" and not md["enable_gpu"] and not md["enable_internet"]
    assert md["kernel_sources"] == ["u/casmi-train-base", "u/casmi-e2banks"]
    assert md["dataset_sources"] == ["u/casmi-static", "u/casmi-gen-data", "u/rdkit-wheel", K.RDKIT_DS]
    assert not set(md["dataset_sources"]) & set(EB.THIRD_PARTY)
    run = (kd / "run.py").read_text()
    compile(run, "run.py", "exec")
    cfg = _consts(kd)["CFG"]
    assert cfg["banks"] == "u/casmi-e2banks" and cfg["banks_manifest"] == EB.MANIFEST and not cfg["bio"]
    assert cfg["banks_dropped"] == list(EB.THIRD_PARTY_DIRS) and "e2banks_ref.json" in run
    assert run.index(K.BANKS_DATA_HEAD) < run.index(K.DATA_BODY) < run.index(K.BANKS_DATA_TAIL)
    assert run.count(BK.BANKS_KEY_SRC) == 1 and run.index(BK.BANKS_KEY_SRC) < run.index(K.DATA_BODY)   # ключ банков
    K.main(["--user", "u", "--stage", "data", "--root", str(tmp_path), "--banks", "kartu72/casmi-e2banks", "--slug",
            "casmi-pvfp-data-ob2"])
    assert json.loads((tmp_path / "pvfp_data_ob2" / "kernel-metadata.json").read_text())["kernel_sources"][-1] == \
        "kartu72/casmi-e2banks"
    for bad in (["--bio"], ["--slug", "casmi-pvfp-data"]):
        with pytest.raises(SystemExit):
            K.main(["--user", "u", "--stage", "data", "--root", str(tmp_path / "x"), "--banks", "casmi-e2banks", *bad])
    with pytest.raises(SystemExit):
        K.main(["--user", "u", "--stage", "train", "--root", str(tmp_path / "x"), "--banks", "casmi-e2banks"])
    K.main(["--user", "u", "--stage", "data", "--root", str(tmp_path / "plain")])
    plain = (tmp_path / "plain" / "pvfp_data" / "run.py").read_text()
    assert "e2banks" not in plain and "banks" not in _consts(tmp_path / "plain" / "pvfp_data")["CFG"]
    assert K.COCO_DS in json.loads((tmp_path / "plain" / "pvfp_data" / "kernel-metadata.json").read_text())[
        "dataset_sources"]


def test_data_kernel_on_banks_cpu(world, tmp_path):
    """run.py кернела данных --banks на CPU: банк — настоящий выход build_e2_banks (train мира + синтетические источники)
    в раскладке выхода кернела, COCONUT prvsiyan во входах нет → пул = банк COCONUT ∪ train, справка e2banks_ref.json.
    Ключ справки — banks_key (sha256 файлов банков и nbits): манифест перезапуска кернела банков с теми же файлами (другие
    created_utc и даты / ETag источников) даёт тот же ключ, sha256 манифеста — только для сведения; файл банка ≠
    манифесту — отказ до сборки."""
    import shutil

    from helpers import banks_key_ref, manifest_rerun, write_bank_sources
    d = world["dir"]
    inp = tmp_path / "in"
    bd = inp / "notebooks" / "u" / "casmi-e2banks"
    src = write_bank_sources(tmp_path / "src", [s for s, _ in TRAIN_SMI])
    man = EB.main(["--train", str(d / "train.parquet"), "--coconut", str(src["coconut"]), "--chebi", str(src["chebi"]),
                   "--lmsd", str(src["lmsd"]), "--out", str(bd), "--jobs", "1"])
    m0 = json.loads((bd / EB.MANIFEST).read_text())             # манифест текущего build_e2_banks.py (как у версии 1)
    key0, sha0 = banks_key_ref(m0), hashlib.sha256((bd / EB.MANIFEST).read_bytes()).hexdigest()
    assert BK.e2banks_key(m0) == BK.e2banks_key(man) == key0 and "created_utc" in m0
    (bd / EB.MANIFEST).write_text(json.dumps(manifest_rerun(m0), indent=1, ensure_ascii=False))   # перезапуск банков
    (inp / "comp").mkdir()
    for f in ("train.parquet", "structures.parquet", "splits__npx.parquet"):
        shutil.copy(d / f, inp / "comp" / f)
    shutil.copytree(d / "art", inp / "base" / "art")
    kroot = tmp_path / "kernels"
    K.main(["--user", "u", "--stage", "data", "--root", str(kroot), "--splits", "enveda", "npx", "--data-extra",
            "--jobs 1", "--banks", "casmi-e2banks"])
    env = dict(os.environ, PVFP_INPUT=str(inp), PVFP_WORKING=str(tmp_path / "w"), PVFP_TMP=str(tmp_path / "t"))
    r = subprocess.run([sys.executable, str(kroot / "pvfp_data_ob" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "w" / "pvfp"
    info = json.loads((out / "info.json").read_text())
    ref = json.loads((out / "e2banks_ref.json").read_text())
    assert info["pool_coconut"] == man["coco"]["rows"] > 0 and info["pool_bio"] == 0 and info["nbits"] == 6930
    assert info["pool_train_fp"] == man["train"]["valid_structures"] == len(TRAIN_SMI)
    assert ref["banks_key"] == key0 and "banks_key" in r.stdout            # тот же ключ, что у исходного манифеста
    assert ref["manifest_sha256"] == hashlib.sha256((bd / EB.MANIFEST).read_bytes()).hexdigest() != sha0   # справочно
    assert ref["kernel"] == "u/casmi-e2banks" and ref["dir"] == str(bd) and ref["pool"] == info["pool"]
    # COCONUT prvsiyan во входах — отказ до сборки
    (inp / "datasets" / "prvsiyan" / "coconut-casmi26-candidates").mkdir(parents=True)
    env = dict(env, PVFP_WORKING=str(tmp_path / "w2"))
    r = subprocess.run([sys.executable, str(kroot / "pvfp_data_ob" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "сторонние банки" in r.stderr and not (tmp_path / "w2" / "pvfp" / "info.json").exists()
    # файл банка ≠ манифесту (другой снимок без нового манифеста) — отказ до сборки
    (inp / "datasets" / "prvsiyan" / "coconut-casmi26-candidates").rmdir()
    with open(bd / "bio_meta.pkl", "ab") as f:
        f.write(b"\0")
    env = dict(env, PVFP_WORKING=str(tmp_path / "w3"))
    r = subprocess.run([sys.executable, str(kroot / "pvfp_data_ob" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "sha256 банков ≠ манифесту: ['bio_meta.pkl']" in r.stderr
    assert not (tmp_path / "w3" / "pvfp" / "info.json").exists()


# Сборки по умолчанию (casmi-pvfp-train, -hold0): задания — ровно как у сборщика HEAD (обучение прежнее), байты run.py
# без строки SOURCES (исходники pv_fpmodel/tracking меняются независимо) и kernel-metadata.json закреплены sha256 — правка
# общего TRAIN_BODY должна быть осознанной (пересчитать эталон и скопировать docs/team-gpu/*_run.py заново).
HEAD_JOBS = {
    "pvfp_train": [{"name": "fp_single_ours", "args": ["--merge_p", "0.0", "--max_minutes", "110.0"], "crit": 0.43},
                   {"name": "fp_merged_ours", "args": ["--merge_p", "0.6", "--max_minutes", "110.0"], "crit": 0.47}],
    "pvfp_hold0": [{"name": "fp_single_ours_h0", "args": ["--merge_p", "0.0", "--max_minutes", "110.0", "--val_key",
                                                          "is_val_f0"], "crit": 0.43},
                   {"name": "fp_merged_ours_h0", "args": ["--merge_p", "0.6", "--max_minutes", "110.0", "--val_key",
                                                          "is_val_f0"], "crit": 0.47}]}
GOLDEN = {   # (run.py без строки SOURCES, kernel-metadata.json); метаданные — как у HEAD
    "pvfp_train": ("bfa347870d89e782abe6f739991f5a557b8819a4e05397adcd46636f3a91539d",
                   "25b8e3e28bdad8d01800fbe2107c6977e3e8f4bf48d66f9ab817e53d21a6966d"),
    "pvfp_hold0": ("f80ecf69fffa0cca26ed88d4146bfad6af39657064dfb64badf487704e272166",
                   "ba6fd4d3923f522abe9fcafff61e27d058d833d155815e93b81b6743672f3714")}


def _run_sha(kdir):
    text = (pathlib.Path(kdir) / "run.py").read_text()
    return hashlib.sha256(re.sub(r"(?m)^SOURCES = .*\n", "", text).encode()).hexdigest()


def test_default_train_builds_golden(tmp_path, capsys):
    K.main(["--user", "u", "--stage", "train", "--root", str(tmp_path)])
    K.main(["--user", "u", "--stage", "train", "--holdout-fold", "0", "--root", str(tmp_path)])
    for kd, (run_sha, meta_sha) in GOLDEN.items():
        c = _consts(tmp_path / kd)
        assert c["JOBS"] == HEAD_JOBS[kd]
        assert not c["CFG"]["interim"] and c["CFG"]["min_gpus"] == 0 and c["CFG"]["plan"]["steps"] == K.DEFAULT_STEPS
        assert _run_sha(tmp_path / kd) == run_sha, kd
        assert hashlib.sha256((tmp_path / kd / "kernel-metadata.json").read_bytes()).hexdigest() == meta_sha, kd
    assert "ВНИМАНИЕ: расписание длиннее стопа" in capsys.readouterr().out   # 80 тыс. шагов не влезают в 110 мин


def _consts(kdir):
    """JOBS и CFG из run.py кернела (литералы в начале файла; сам run.py не исполняем)."""
    import ast
    tree = ast.parse((pathlib.Path(kdir) / "run.py").read_text())
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("JOBS", "CFG")}


def _pv_log(sec_per_step, val_sec, last=10000, val_every=2000):
    """Лог модели pv_fpmodel: строки шагов раз в 200 (время — целые секунды), контроль после шагов val_every - 1, …"""
    out = []
    for s in range(0, last + 1, 200):
        t = 2.0 + s * sec_per_step + (s // val_every) * val_sec
        out.append(f"step {s} bce 0.3500 ctr 1.0000 top1 0.700 lr 3.00e-04 {t:.0f}s 640 spec/s")
        if (s + 200) % val_every == 0 and s + 200 <= last:
            out.append(f"  VAL step {s + 199} bce 0.3700 hardneg-top1 0.450  <- best")
    return "device cuda\nparams 36.0M\n" + "\n".join(out) + "\ntime budget reached; keeping best-val checkpoint\n"


def test_speed_and_plan():
    sp = K.speed_from_log(_pv_log(0.4, 5.0))
    assert sp["sec_per_step"] == pytest.approx(0.4, abs=2e-3) and sp["val_sec"] == pytest.approx(5.0, abs=1.0)
    assert sp["last_step"] == 10000 and sp["n_val"] == 5
    # строки лога кернела с префиксом модели (другой скорости) замер не трогают; без окон — ошибка
    mixed = _pv_log(0.4, 5.0) + "".join(f"fp_x {ln}\n" for ln in _pv_log(0.9, 1.0).splitlines())
    assert K.speed_from_log(mixed)["sec_per_step"] == pytest.approx(0.4, abs=2e-3)
    with pytest.raises(ValueError):
        K.speed_from_log("step 0 bce 0.69 ctr 4.1 top1 0.03 lr 0.00e+00 2s 158 spec/s\n")
    # план: кратно val_every, укладывается в бюджет, следующий кратный — уже нет
    assert K.plan_steps(1.0, 0.5, 0.0, 2000) == 6000 and K.plan_steps(0.0001, 0.5, 0.0) == K.VAL_EVERY
    steps = K.plan_steps(K.LONG_HOURS)
    assert steps % K.VAL_EVERY == 0 and steps > K.DEFAULT_STEPS
    assert K.plan_hours(steps) <= K.LONG_HOURS < K.plan_hours(steps + K.VAL_EVERY)
    # стоп по времени: машина на 5% медленнее худшего замера ещё проходит расписание; сессия Kaggle — 12 ч
    assert K.plan_hours(steps, 1.05 * K.SEC_PER_STEP) * 60 < K.LONG_MINUTES <= K.KAGGLE_MAX_MINUTES < 720 - 20


def test_kernel_builders_long(tmp_path, capsys):
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path)])
    K.main(["--user", "u", "--stage", "train", "--long", "--holdout-fold", "0", "--root", str(tmp_path)])
    steps = str(K.plan_steps(K.LONG_HOURS))
    for kd, slug, sfx in (("pvfp_long", "casmi-pvfp-long", ""), ("pvfp_long_hold0", "casmi-pvfp-long-hold0", "_h0")):
        md = json.loads((tmp_path / kd / "kernel-metadata.json").read_text())
        assert md["id"] == f"u/{slug}" and md["enable_gpu"] and md["machine_shape"] == "NvidiaTeslaT4"
        assert md["kernel_sources"] == ["u/casmi-pvfp-data"] and not md["enable_internet"]
        compile((tmp_path / kd / "run.py").read_text(), kd, "exec")
        c = _consts(tmp_path / kd)
        assert [j["name"] for j in c["JOBS"]] == [f"fp_single_long{sfx}", f"fp_merged_long{sfx}"]
        for j, mp in zip(c["JOBS"], ("0.0", "0.6")):
            a = j["args"]
            assert a[:2] == ["--merge_p", mp] and a[a.index("--steps") + 1] == steps
            assert a[a.index("--max_minutes") + 1] == str(K.LONG_MINUTES)
            assert ("--val_key" in a) == bool(sfx) and (not sfx or a[a.index("--val_key") + 1] == "is_val_f0")
        assert c["CFG"]["interim"] is True and c["CFG"]["plan"]["steps"] == int(steps)
        assert c["CFG"]["plan"]["expected_hours"] <= K.LONG_HOURS
        assert c["CFG"]["min_gpus"] == 2              # по карте на модель: друг за другом не уложатся в 12 ч
    # e2rows ищет holdout-пару по fp_*_h<K>.pt и узнаёт merged по имени
    import fnmatch
    names = [j["name"] + ".pt" for j in _consts(tmp_path / "pvfp_long_hold0")["JOBS"]]
    assert all(fnmatch.fnmatch(n, "fp_*_h0.pt") for n in names) and ["merged" in n for n in names] == [False, True]
    assert "ВНИМАНИЕ" not in capsys.readouterr().out
    # --extra перекрывает план; --minutes сверх 12-часовой сессии — отказ; --no-interim
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path), "--slug", "casmi-x", "--extra",
            "--steps 9", "--no-interim"])
    c = _consts(tmp_path / "x")
    assert c["JOBS"][0]["args"][-2:] == ["--steps", "9"] and c["CFG"]["plan"]["steps"] == 9 and not c["CFG"]["interim"]
    assert c["CFG"]["min_gpus"] == 0                  # 9 шагов уложатся и на одной карте
    # --key=value → два токена (план и итог видят --steps); сокращение --steps — отказ (план бы его не увидел)
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path), "--slug", "casmi-y", "--extra",
            "--steps=91000 --val_key=is_val_f1 --val_every=1000"])
    c = _consts(tmp_path / "y")
    assert c["JOBS"][1]["args"][-6:] == ["--steps", "91000", "--val_key", "is_val_f1", "--val_every", "1000"]
    assert c["CFG"]["plan"]["steps"] == 91000 and c["CFG"]["min_gpus"] == 2 and c["CFG"]["plan"]["val_every"] == 1000
    assert c["CFG"]["plan"]["expected_hours"] == round(K.plan_hours(91000, val_every=1000), 2)
    for bad in ("--step 9", "--ste=9"):
        with pytest.raises(SystemExit):
            K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path), "--slug", "casmi-z",
                    "--extra", bad])
    # одна модель — одна карта; длинное расписание без --long (--hours) тоже требует по карте на модель
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path), "--slug", "casmi-s", "--models",
            "single"])
    assert _consts(tmp_path / "s")["CFG"]["min_gpus"] == 0
    K.main(["--user", "u", "--stage", "train", "--hours", "8", "--minutes", "600", "--root", str(tmp_path), "--slug",
            "casmi-h"])
    assert _consts(tmp_path / "h")["CFG"]["min_gpus"] == 2
    with pytest.raises(SystemExit):
        K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path), "--minutes", "700"])


def test_long_kernel_refuses_one_gpu(tmp_path):
    """--long на одной карте (Kaggle P100 / T4 ×1): run.py падает сразу, до данных и обучения — иначе модели пошли бы
    друг за другом, вторую оборвал бы 12-часовой лимит сессии без итоговых файлов."""
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(tmp_path / "k")])
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "sitecustomize.py").write_text("import torch\ntorch.cuda.device_count = lambda: 1\n"
                                           "torch.cuda.get_device_name = lambda i=0: 'Tesla P100-PCIE-16GB'\n")
    (tmp_path / "in").mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PVFP_CPU_OK"}
    env.update(PYTHONPATH=str(fake), PVFP_INPUT=str(tmp_path / "in"), PVFP_WORKING=str(tmp_path / "w"),
               PVFP_TMP=str(tmp_path / "t"))
    r = subprocess.run([sys.executable, str(tmp_path / "k" / "pvfp_long" / "run.py")], env=env, capture_output=True,
                       text=True, cwd=tmp_path)
    assert r.returncode != 0 and "Tesla P100" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert "GPU 1 < 2: нужен Accelerator GPU T4 ×2" in r.stderr and "нет ds/spec.npz" not in r.stderr
    assert not (tmp_path / "w" / "pvfp_summary.json").exists()


def _loop_log(steps, upto=None, val_every=2000):
    """Строки цикла pv_fpmodel до шага upto (не включая): «step N» раз в 200, «VAL step N» после шагов val_every - 1, …"""
    out = []
    for s in range(min(steps, upto or steps)):
        if s % 200 == 0:
            out.append(f"step {s} bce 0.3 ctr 1.0 top1 0.7 lr 1e-05 {s}s 640 spec/s")
        if (s + 1) % val_every == 0:
            out.append(f"  VAL step {s} bce 0.3 hardneg-top1 0.5")
    return "device cuda\nparams 36.0M\n" + "".join(x + "\n" for x in out)


def test_schedule_from_log():
    """SCHEDULE_SRC (часть run.py обучения): «пройдено целиком» — по самому логу, а не по кратности строк шагов."""
    ns = {"re": re}
    exec(K.SCHEDULE_SRC, ns)
    schedule, arg_of = ns["schedule"], ns["arg_of"]
    stop, done = "time budget reached; keeping best-val checkpoint\n", "done. best hardneg-top1 = 0.500\n"
    # --steps 91000 не кратно ни 200, ни val_every: последние строки — step 90800 / VAL 89999, но цикл дошёл до конца
    assert schedule(_loop_log(91000) + done, 91000) == (91000, True, False)
    # стоп по времени (как у коротких прогонов 16.10: «time budget reached», затем «done.»)
    assert schedule(_loop_log(91000, upto=40100) + stop + done, 91000) == (40001, False, True)
    # стоп по времени ровно на последнем шаге — расписание всё же пройдено (VAL после шага steps - 1)
    assert schedule(_loop_log(92000) + stop + done, 92000) == (92000, True, True)
    # процесс упал (нет «done.»): пройдено — по последней строке
    assert schedule(_loop_log(91000, upto=49990), 91000) == (49801, False, False)
    assert schedule("", 92000) == (0, False, False)
    assert arg_of(["--steps", "92000", "--max_minutes", "660.0", "--steps", "9"], "--steps", 80000) == "9"
    assert arg_of(["--merge_p", "0.6"], "--steps", 80000) == 80000


def test_interim_export(tmp_path):
    """INTERIM_SRC (часть run.py обучения): экспорт только устоявшегося чекпойнта, без повторов, битый — не роняет;
    имя interim_fp_*.pt не ловят glob'ы потребителей (E006 fp_*.pt, e2rows fp_*_h<K>.pt)."""
    raw_dir, work = tmp_path / "raw", tmp_path / "work"
    raw_dir.mkdir()
    work.mkdir()
    logs = []
    jobs = [{"name": "fp_single_long", "args": ["--merge_p", "0.0", "--steps", "92000"]},
            {"name": "fp_merged_long", "args": ["--merge_p", "0.6", "--steps", "92000"]}]
    ns = dict(os=os, JOBS=jobs, RAW=str(raw_dir), WORK=str(work), CFG={"recipe": "r"}, DATA={"spectra": 3}, pvm=pvm,
              log=logs.append)
    exec(K.INTERIM_SRC, ns)
    interim = ns["interim"]
    net = pvm.FPNet(16, d=32, layers=1)
    opt = torch.optim.AdamW(net.parameters())

    def save(step):
        p = raw_dir / "fp_single_long.pt"
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "nbits": 16, "d": 32,
                    "layers": 1}, p)
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + step * 10**9))   # новое сохранение — новый mtime

    interim()
    assert not logs and not list(work.iterdir())
    save(5)
    interim()                                            # первый взгляд: файл мог ещё писаться — ждём тик
    assert not list(work.iterdir())
    interim()
    ip = work / "interim_fp_single_long.pt"
    ck = torch.load(ip, map_location="cpu", weights_only=False)
    assert ck["step"] == 5 and "opt" not in ck and ck["meta"]["interim"] is True
    assert ck["meta"]["data"] == {"spectra": 3}
    assert "--steps 92000" in ck["meta"]["args"] and logs == ["промежуточный interim_fp_single_long.pt: шаг 5"]
    interim()
    assert len(logs) == 1                                # тот же чекпойнт — без повторного экспорта
    save(7)
    interim()
    assert torch.load(ip, map_location="cpu", weights_only=False)["step"] == 5
    interim()
    assert torch.load(ip, map_location="cpu", weights_only=False)["step"] == 7
    (raw_dir / "fp_merged_long.pt").write_bytes(b"not a checkpoint")
    interim()
    interim()
    interim()
    assert len([m for m in logs if "не удался" in m]) == 1 and not (work / "interim_fp_merged_long.pt").exists()
    assert sorted(p.name for p in work.iterdir()) == ["interim_fp_single_long.pt"]   # без .tmp, без fp_*.pt
    import glob as _glob
    assert not _glob.glob(f"{work}/**/fp_*.pt", recursive=True) and not _glob.glob(f"{work}/**/fp_*_h0.pt",
                                                                                     recursive=True)


def test_kernels_end_to_end_cpu(world, tmp_path):
    """Оба run.py как на Kaggle (входы — синтетика, без GPU): данные → обучение single+merged → файлы без opt."""
    kroot = tmp_path / "kernels"
    K.main(["--user", "u", "--stage", "data", "--root", str(kroot), "--splits", "enveda", "npx",
            "--data-extra", "--jobs 1"])
    K.main(["--user", "u", "--stage", "train", "--root", str(kroot), "--minutes", "5", "--extra", " ".join(TINY),
            "--tail-every", "1"])
    d = world["dir"]
    env = dict(os.environ, PVFP_INPUT=str(d), PVFP_WORKING=str(tmp_path / "w1"), PVFP_TMP=str(tmp_path / "t1"))
    r = subprocess.run([sys.executable, str(kroot / "pvfp_data" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (tmp_path / "w1" / "pvfp" / "ds" / "spec.npz").exists()
    env = dict(os.environ, PVFP_INPUT=str(tmp_path / "w1"), PVFP_WORKING=str(tmp_path / "w2"),
               PVFP_TMP=str(tmp_path / "t2"), PVFP_CPU_OK="1", WANDB_MODE="disabled")   # код W&B без файлов прогона
    r = subprocess.run([sys.executable, str(kroot / "pvfp_train" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "W&B: проект casmi26" in r.stdout and "режим disabled" in r.stdout and "W&B выключен" not in r.stdout
    summ = json.loads((tmp_path / "w2" / "pvfp_summary.json").read_text())
    assert set(summ) == {"fp_single_ours", "fp_merged_ours"}
    for name, s in summ.items():
        assert s["file"] == f"{name}.pt" and not s["has_opt"] and s["n_val"] == 2 and s["rc"] == 0
        ck = torch.load(tmp_path / "w2" / s["file"], map_location="cpu", weights_only=False)
        assert ck["step"] == s["best_step"] and ck["meta"]["name"] == name
        assert s["steps"] == 6 and s["steps_done"] == 6 and s["schedule_complete"] and not s["time_budget_reached"]
    assert "ИТОГ fp_merged_ours" in r.stdout and not list((tmp_path / "w2").glob("*raw*"))
    assert "РАСПИСАНИЕ fp_merged_ours: пройдено 6 из 6 шагов (полностью)" in r.stdout
    # длинный вариант (--long; расписание перекрыто TINY): имена fp_*_long, промежуточный экспорт включён, итог — без
    # meta.interim и без недописанных .tmp
    K.main(["--user", "u", "--stage", "train", "--long", "--root", str(kroot), "--minutes", "5", "--extra",
            " ".join(TINY), "--tail-every", "0.5"])
    env = dict(env, PVFP_WORKING=str(tmp_path / "w3"), PVFP_TMP=str(tmp_path / "t3"))
    r = subprocess.run([sys.executable, str(kroot / "pvfp_long" / "run.py")], env=env, capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    summ = json.loads((tmp_path / "w3" / "pvfp_summary.json").read_text())
    assert set(summ) == {"fp_single_long", "fp_merged_long"} and "расписание: {'steps': 6" in r.stdout
    for name, s in summ.items():
        ck = torch.load(tmp_path / "w3" / s["file"], map_location="cpu", weights_only=False)
        assert s["file"] == f"{name}.pt" and s["schedule_complete"] and ck["step"] == s["best_step"]
        assert "interim" not in ck["meta"] and ck["meta"]["data"]["nbits"] == ck["nbits"]
    assert not list((tmp_path / "w3").glob(".*.tmp")) and "промежуточный экспорт" not in r.stdout
    assert not list((tmp_path / "w3").glob("interim_*"))          # итоговый экспорт убрал страховку
