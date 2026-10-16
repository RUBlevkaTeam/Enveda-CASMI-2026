"""WP8a: подготовка данных FPNet prvsiyan (scripts/build_pv_fpdata.py) на синтетическом train, совместимость с
перенесённым кодом обучения (casmi.pv_fpmodel) и прогон обоих run.py кернелов (scripts/prepare_kaggle_pvfp.py) на CPU."""
import json
import os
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
import build_pv_fpdata as B  # noqa: E402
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
    assert "ИТОГ fp_merged_ours" in r.stdout and not list((tmp_path / "w2").glob("*raw*"))
