"""FPNet Engine 1 (casmi.e1, WP6): подготовка рабочей папки, Data, шаг обучения, формат чекпойнта, паритет, кернел.

Мир синтетический и крошечный (пул 60 структур, 64 бита, 48 спектров): реальные train.parquet и casmi26-v2-pool
есть только на Kaggle. Без numba кэш спектров строится теми же функциями чистым Python.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from casmi import tracking  # noqa: E402
from casmi.e1 import chem, fpnet, parity, spectra, traindata, train  # noqa: E402
from casmi.fpnet import fold_of  # noqa: E402

NBITS = 64
TINY = ["--d", "32", "--layers", "1", "--heads", "2"]
ROOT = Path(__file__).resolve().parents[1]
CAFFEINE, ASPIRIN = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)OC1=CC=CC=C1C(=O)O"


def _keys(n: int, need_fold0: int, rng) -> list[str]:
    """n разных «ключей метрики», из них ≥ need_fold0 в фолде 0 (crc32 % 4, как у LTR)."""
    out, f0 = [], 0
    while len(out) < n:
        k = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 14))
        f = int(fold_of([k])[0])
        if f == 0 and f0 >= need_fold0 and len(out) - f0 < n - need_fold0:
            out.append(k)
        elif f == 0 and f0 < need_fold0:
            out.append(k); f0 += 1
        elif f != 0 and len(out) - f0 < n - need_fold0:
            out.append(k)
    return out


def make_world(tmp: Path, n_train: int = 12, n_decoy: int = 48, seed: int = 0) -> dict:
    """train.parquet (2 группы строк) + папка пула как casmi26-v2-pool: pool_meta (по массе), pool_fp (packbits),
    fp_bits, train_structs (sid = номер строки). Структуры train — по 4 спектра: два [M+H]+ (enveda-180), [M-H]-,
    [M+Na]+ (massbank)."""
    rng = np.random.default_rng(seed)
    keys = _keys(n_train + n_decoy, 4, rng)
    tkeys, dkeys = keys[:n_train], keys[n_train:]
    formulas = ["C10H12N2O", "C9H8O4", "C12H22O11", "C8H10N4O2", "C6H12O6", "C15H10O5"]
    tmass = 180.0 + 7.0 * np.arange(n_train) + rng.random(n_train)
    # декои — в ±8 ppm от масс train (окна ±10 ppm непустые), часть — далеко
    dmass = np.array([tmass[i % n_train] * (1 + rng.uniform(-8e-6, 8e-6)) if i < 36 else 150 + rng.random() * 200
                      for i in range(n_decoy)])
    pool = pd.DataFrame({"key": tkeys + dkeys, "mass": np.concatenate([tmass, dmass]),
                         "formula": [formulas[i % len(formulas)] for i in range(n_train + n_decoy)],
                         "smiles": ["C"] * (n_train + n_decoy), "n_heavy": 10, "src": 0,
                         "train_sid": list(range(n_train)) + [-1] * n_decoy})
    pool = pool.sort_values("mass", kind="mergesort").reset_index(drop=True)
    bits = (rng.random((len(pool), NBITS)) < 0.25).astype(np.uint8)
    pdir = tmp / "pool"
    pdir.mkdir()
    pool.to_parquet(pdir / "pool_meta.parquet", index=False)
    np.save(pdir / "pool_fp.npy", np.packbits(bits, axis=1))           # порядок битов как у np.packbits (big)
    np.save(pdir / "fp_bits.npy", np.arange(NBITS, dtype=np.int32))
    st = pd.DataFrame({"sid": np.arange(n_train), "key": tkeys, "inchikey14": [f"IK{k[:12]}" for k in tkeys],
                       "mass": tmass, "smiles": ["C"] * n_train})
    st.to_parquet(pdir / "train_structs.parquet", index=False)

    rows = []
    for s in range(n_train):
        for j, (ad, mode, lib, ce) in enumerate([("[M+H]+", "positive", "enveda-180", [20.0]),
                                                 ("[M+H]+", "positive", "enveda-180", [20.0, 40.0, 60.0]),
                                                 ("[M-H]-", "negative", "massbank", [40.0]),
                                                 ("[M+Na]+", "positive", "massbank", None)]):
            prec = chem.precursor_mz_from_mass(float(tmass[s]), ad)
            n = int(rng.integers(3, 25))
            mz = np.sort(rng.uniform(40, prec + 5, n))                     # часть пиков выше прекурсора — чистка уберёт
            rows.append(dict(inchikey14=st.inchikey14[s], ingest_lib=lib, instrument_type="timsTOF", adduct=ad,
                             ionization_mode=mode, precursor_mz=prec, precursor_error_ppm=1.0, collision_energy_ev=ce,
                             collision_energy_orig_units="eV", base_peak_intensity=1e5, num_peaks=n,
                             ms2_mzs=mz.tolist(), ms2_normalized_intensities=rng.random(n).tolist()))
    df = pd.DataFrame(rows)
    schema = pa.schema([("inchikey14", pa.string()), ("ingest_lib", pa.string()), ("instrument_type", pa.string()),
                        ("adduct", pa.string()), ("ionization_mode", pa.string()), ("precursor_mz", pa.float64()),
                        ("precursor_error_ppm", pa.float64()), ("collision_energy_ev", pa.list_(pa.float64())),
                        ("collision_energy_orig_units", pa.string()), ("base_peak_intensity", pa.float64()),
                        ("num_peaks", pa.int64()), ("ms2_mzs", pa.list_(pa.float64())),
                        ("ms2_normalized_intensities", pa.list_(pa.float64()))])
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), tmp / "train.parquet",
                   row_group_size=len(df) // 2)
    return dict(pool_dir=pdir, train=tmp / "train.parquet", keys=tkeys, n_spectra=len(df), pool=pool, bits=bits)


def pseudo_test(rng, mids_smiles) -> pd.DataFrame:
    """Псевдотест в формате test.parquet: у первой молекулы 2 × [M+H]+ и [M-H]-, у остальных — [M-H]-."""
    rows = []
    for k, (mid, smi) in enumerate(mids_smiles):
        props = chem.mol_props(smi)
        mass = props[1] if props else 300.0
        ads = [("[M+H]+", "positive"), ("[M+H]+", "positive"), ("[M-H]-", "negative")] if k == 0 else [("[M-H]-", "negative")]
        for j, (ad, mode) in enumerate(ads):
            prec = chem.precursor_mz_from_mass(mass, ad)
            mz = np.sort(rng.uniform(40, prec, 15))
            rows.append(dict(molecule_id=mid, spectrum_id=f"{mid}_{j}", ms2_mzs=mz, ms2_normalized_intensities=rng.random(15),
                             adduct=ad, ionization_mode=mode, instrument_type="timsTOF", precursor_mz=prec,
                             collision_energy_ev=[20.0 * (j + 1)] if j < 2 else []))
    return pd.DataFrame(rows)


def tiny_ckpt(path: Path, nbits: int = NBITS, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    train.save_ckpt(path, fpnet.FPNet(nbits, d=32, layers=1, heads=2), 1)
    return path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e1")
    w = make_world(tmp)
    w["work"] = tmp / "work"
    train.main(["prepare", "--train", str(w["train"]), "--pool", str(w["pool_dir"]), "--work", str(w["work"])])
    return w


def test_prepare_split_and_spec_cache(world):
    work = world["work"]
    split = pd.read_parquet(work / "split.parquet")
    assert split["sid"].tolist() == list(range(len(world["keys"])))
    assert split["fold"].tolist() == fold_of(world["keys"]).tolist()          # наши фолды IK14
    meta = pd.read_parquet(work / "spec_meta.parquet")
    assert len(meta) == world["n_spectra"] and (meta["sid"] >= 0).all()
    off, mz = np.load(work / "spec_off.npy"), np.load(work / "spec_mz.npy")
    assert off[0] == 0 and off[-1] == len(mz) and len(off) == len(meta) + 1
    i = int(np.argmax(np.diff(off)))
    assert (mz[off[i]:off[i + 1]] <= meta["precursor_mz"][i] + 2.0).all()     # чистка build.clean_peaks
    assert meta["adduct_ix"].max() < chem.ADDUCT_IX["<unk>"]
    info = json.loads((work / "prepare.json").read_text())
    assert info["n_spectra"] == world["n_spectra"] and info["spectra_sid_missing"] == 0 and info["pool_dup_keys"] == 0
    assert {"casmi/__init__.py", "casmi/fpnet.py", "casmi/e1/train.py", "casmi/e1/LICENSE-MIT-ahmedberatozer.txt"} \
        <= set(info["code_sha256"])


def test_data_holdout_negatives_and_batch(world):
    D = traindata.Data("cpu", K=7, seed=0, holdout_folds=(0,), workdir=str(world["work"]))
    fold = fold_of(world["keys"])
    assert set(D.sid[D.tr].tolist()) == set(np.flatnonzero(fold != 0).tolist())   # фолд 0 в обучение не попал
    pool = world["pool"]
    k2p = dict(zip(pool["key"], range(len(pool))))
    assert D.sid2pid.tolist() == [k2p[k] for k in world["keys"]]
    assert D.nbits == NBITS and D.PFP.shape == (len(pool), NBITS // 8) and D.n_dup_keys == 0
    items, pos, cand = D.batch_np(D.sample_ids(8), merge_p=0.5, aug=True)
    assert len(items) == 8 and cand.shape == (8, 8) and (cand[:, 0] == pos).all()
    assert (cand[:, 1:] != pos[:, None]).all()                                    # истинная не попадает в негативы
    bits = fpnet.unpack_gpu(D.PFP[torch.as_tensor(pos)], D.nbits).numpy()
    assert (bits == world["bits"][pos]).all()                                     # распаковка = исходные биты
    v = train.val_ids(D, 2, (0,), per_struct=3)                                 # 2 структуры фолда 0 × ≤ 3 спектра
    assert len(v) == 6 and len(np.unique(D.sid[v])) == 2 and (fold[D.sid[v]] == 0).all()
    assert (train.val_ids(D, 2, (0,), per_struct=3) == v).all()                 # одна и та же выборка у всех моделей
    f0 = np.flatnonzero(fold == 0)[:2]
    excl = traindata.Data("cpu", K=7, seed=0, holdout_folds=(), workdir=str(world["work"]), exclude_sids=f0)
    assert not np.isin(excl.sid[excl.tr], f0).any() and len(excl.tr) > len(D.tr)
    assert not np.isin(excl.sid[train.val_ids(excl, 50, (0,))], f0).any()       # исключённые — и не в контроле


def test_sid_missing_and_duplicate_keys(world, tmp_path):
    """sid < 0 (inchikey14 нет в train_structs) — не в обучении и не в контроле; дубль ключа истинной в пуле — не
    негатив и не соперник при оценке."""
    work = tmp_path / "work"
    shutil.copytree(world["work"], work, symlinks=False)
    meta = pd.read_parquet(work / "spec_meta.parquet")
    lost = int(np.flatnonzero(meta["sid"].to_numpy() == meta["sid"].max())[0])   # спектр последней структуры
    meta.loc[lost, "sid"] = -1
    meta.to_parquet(work / "spec_meta.parquet", index=False)
    pm = pd.read_parquet(work / "pool_meta.parquet")
    pid0 = int(pm.index[pm["key"] == world["keys"][0]][0])
    m = pm["mass"].to_numpy()
    near = [i for i in np.flatnonzero(np.abs(m - m[pid0]) <= m[pid0] * 10e-6) if i != pid0]
    assert near
    pm.loc[near[0], "key"] = world["keys"][0]                                   # дубль ключа структуры 0 в её окне
    pm.to_parquet(work / "pool_meta.parquet", index=False)
    D = traindata.Data("cpu", K=31, seed=0, holdout_folds=(), workdir=str(work))
    assert lost not in set(D.tr.tolist()) and not D.valid[lost] and D.n_dup_keys == 1
    assert lost not in set(train.val_ids(D, 100, (0, 1, 2, 3), per_struct=8).tolist())
    s0 = np.flatnonzero(D.sid == 0)
    for _ in range(5):
        _, pos, cand = D.batch_np(np.repeat(s0, 4), 0.0, False)
        assert not (D.pkid[cand[:, 1:]] == D.pkid[pos][:, None]).any()

    class Fixed(torch.nn.Module):          # z: +1 на битах дубля — без исключения дубль обошёл бы истинную
        def __init__(self, z):
            super().__init__()
            self.z = z

        def forward(self, mz, *a):
            return self.z.expand(mz.shape[0], -1), torch.zeros(mz.shape[0], 10)

    truth = int(D.sid2pid[0])                       # k2p автора: при дубле ключа истинная — последняя строка
    dup = pid0 if truth != pid0 else int(near[0])
    z = torch.as_tensor(np.where(world["bits"][dup] > 0, 1.0, -1.0), dtype=torch.float32)
    first, rw, rf = traindata.window_ranks(Fixed(z), D, s0, "cpu")
    F = np.unpackbits(np.load(work / "pool_fp.npy"), axis=1)[:, :NBITS].astype(np.float32)
    sc = F @ z.numpy()
    assert sc[dup] > sc[truth]                      # без исключения дубль обошёл бы истинную
    win = np.flatnonzero(np.abs(m - m[truth]) <= m[truth] * 10e-6)
    win = win[pm["key"].to_numpy()[win] != world["keys"][0]]                    # без истинной и её дубля
    exp_w = int((sc[win] > sc[truth]).sum()) + 1
    exp_f = int((sc[win[pm["formula"].to_numpy()[win] == pm["formula"][truth]]] > sc[truth]).sum()) + 1
    assert (rw == exp_w).all() and (rf == exp_f).all() and (rf <= rw).all()


def test_window_ranks_match_window_mrr(world):
    """window_ranks (наш, ранги в окне и в формуле за один проход) даёт тот же MRR в окне, что window_mrr автора."""
    D = traindata.Data("cpu", K=7, seed=0, holdout_folds=(0,), workdir=str(world["work"]))
    torch.manual_seed(1)
    model = fpnet.FPNet(D.nbits, d=32, layers=1, heads=2)
    ids = train.val_ids(D, 20, (0,))
    for merged in (False, True):
        m, n = traindata.window_mrr(model, D, ids, "cpu", merged=merged)
        first, rw, rf = traindata.window_ranks(model, D, ids, "cpu", merged=merged)
        assert len(rw) == n and traindata.mrr_at(rw) == pytest.approx(m, abs=1e-6) and (rf <= rw).all()
    ev = train.evaluate(model, D, ids, torch.device("cpu"))
    assert {"wmrr", "fmrr", "single", "merged", "f_single", "f_merged"} <= set(ev) and ev["fmrr"] >= ev["wmrr"] - 1e-9


def test_merge_keep_matches_original_loop():
    """Цикл слияния, вынесенный в _merge_keep (numba), = исходный цикл merge_spectra."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        n = int(rng.integers(0, 60))
        mz = np.sort(rng.uniform(50, 52, n)); it = rng.random(n)
        keep = np.ones(n, bool)
        last = 0
        for j in range(1, n):
            if mz[j] - mz[last] < 0.005:
                if it[j] >= it[last]:
                    keep[last] = False; last = j
                else:
                    keep[j] = False
            else:
                last = j
        assert (spectra._merge_keep(mz, it, 0.005) == keep).all()


def test_one_training_step_cpu(world):
    D = traindata.Data("cpu", K=7, seed=0, holdout_folds=(0,), workdir=str(world["work"]))
    torch.manual_seed(0)
    model = fpnet.FPNet(D.nbits, d=32, layers=1, heads=2)
    train.init_head_bias(model, D)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    batch = D.batch_np(D.sample_ids(8), merge_p=0.3, aug=True)
    loss, parts = train.batch_loss(model, D, batch, torch.device("cpu"), tau=2.0, w_el=1.0, w_bce=0.02,
                                   amp_dtype=torch.float32)
    assert torch.isfinite(loss) and set(parts) == {"ce", "mse", "top1", "bce"}
    assert all(isinstance(v, torch.Tensor) and not v.requires_grad for v in parts.values())   # без .item() на шаге
    assert 0 <= float(parts["top1"]) <= 1 and float(parts["ce"]) <= math.log(8) + 5
    opt.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    opt.step()
    after = model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before if not k.endswith(".inv"))
    m, n = traindata.window_mrr(model, D, train.val_ids(D, 20, (0,)), "cpu", merged=True)
    assert 0.0 <= m <= 1.0 and n > 0


def _fit(world, name, out, extra=()):
    return train.fit(train.build_parser().parse_args(
        ["fit", "--work", str(world["work"]), "--name", name, "--out", str(out), "--device", "cpu", "--steps", "4",
         "--eval-every", "2", "--batch", "8", "--K", "7", "--n-val", "20", "--hours", "0", "--warmup", "2",
         "--log-every", "2", "--threads", "1", *TINY, *extra]))


def test_fit_presets_and_checkpoint_format(world, tmp_path):
    keys = tmp_path / "keys.txt"
    f0 = [k for k, f in zip(world["keys"], fold_of(world["keys"])) if f == 0][:1]
    other = next(k for k in world["keys"] if k not in f0)
    keys.write_text("\n".join(f0 + [other, "NOTINTRAINXXXX"]))
    res = _fit(world, "H", tmp_path / "H", ["--exclude-keys", str(keys)])
    prod = tmp_path / "H" / "holdout_H.pt"                                     # отложенные фолды → префикс holdout
    assert sorted(p.name for p in (tmp_path / "H").iterdir()) == ["ckpt_H_last.pt", "holdout_H.json", "holdout_H.pt",
                                                                   "val_H.parquet"]
    assert res["select"] == "wmrr" and res["recipe"]["holdout_folds"] == [0] and not res["val_in_train"]
    assert len(res["history"]) == 2 and 1 <= res["best_step"] <= 4 and res["n_excluded_structs"] == 2
    assert res["complete"] and not res["cut"] and not res["stopped_early"] and "fmrr" in res["final"]
    val = set(pd.read_parquet(tmp_path / "H" / "val_H.parquet")["sid"])
    assert val and not val & {world["keys"].index(k) for k in f0}                # исключённые — не в выборе чекпойнта
    ck = torch.load(prod, map_location="cpu", weights_only=False)
    assert tuple(ck) == train.CKPT_KEYS                                      # ровно {model, step, nbits, d, layers, heads}
    assert (ck["nbits"], ck["d"], ck["layers"], ck["heads"]) == (NBITS, 32, 1, 2) and ck["step"] == res["best_step"]
    assert all(v.device.type == "cpu" for v in ck["model"].values())
    assert res["sha256"] == hashlib.sha256(prod.read_bytes()).hexdigest()
    side = json.loads((tmp_path / "H" / "holdout_H.json").read_text())
    assert side["product"] == "holdout_H.pt" and side["recipe"]["seed"] == 0
    # загрузка кодом ModelBank (дословная копия fpnet.py ahmedberatozer) — как fpnet_full1.pt в E006
    bank = fpnet.ModelBank([str(prod)], device="cpu")
    D = traindata.Data("cpu", K=7, workdir=str(world["work"]))
    items = [D.item(i) for i in range(3)]
    z, el = bank.logits_el(items)
    assert z.shape == (3, NBITS) and el.shape == (3, 10) and np.isfinite(z).all()
    train.main(["check", str(prod)])
    with pytest.raises(AssertionError):
        train.main(["check", "--strict", str(prod)])                         # не 10226/512/8/8

    res_s = _fit(world, "S1", tmp_path / "S1")
    files = sorted(p.name for p in (tmp_path / "S1").iterdir())
    assert files == ["fpnet_S1.json", "fpnet_S1.pt"]                         # под glob fpnet_*.pt pc_runner — один файл
    assert res_s["select"] == "last" and res_s["recipe"]["seed"] == 1 and res_s["val_in_train"]
    assert res_s["best_step"] == res_s["step"] == 4 and res_s["complete"]


class RecRun:
    """casmi.tracking.Run-запись (W&B в тестах): вызовы log / summary / finish."""
    def __init__(self, project, name, config, group=None, tags=None):
        self.project, self.name, self.config, self.group, self.tags = project, name, config, group, tags
        self.logs, self.summ, self.finished = [], {}, False

    def log(self, m, step=None):
        self.logs.append((step, dict(m)))

    def summary(self, m):
        self.summ.update(m)

    def finish(self):
        self.finished = True


def test_fit_wandb_only_records(world, tmp_path, monkeypatch):
    """W&B — только запись: продукт и история те же, что без него; каждые --log-every шагов — потери, gnorm, lr, мс/шаг;
    контроль — wmrr / fmrr; итог — лучший wmrr, sha256; ключей W&B нет в рецепте."""
    off = _fit(world, "H", tmp_path / "off")
    runs = []
    monkeypatch.setattr(tracking, "init", lambda *a, **k: runs.append(RecRun(*a, **k)) or runs[-1])
    on = _fit(world, "H", tmp_path / "on", ["--wandb", "p", "--wandb-group", "e1fpnet-dev"])
    a, b = (torch.load(tmp_path / d / "holdout_H.pt", map_location="cpu", weights_only=False) for d in ("off", "on"))
    assert a["step"] == b["step"] and all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    strip = lambda h: [{k: v for k, v in e.items() if k != "minutes"} for e in h]  # noqa: E731
    assert strip(on["history"]) == strip(off["history"]) and on["best_step"] == off["best_step"]
    assert {k: v for k, v in on["recipe"].items() if k != "out"} == {k: v for k, v in off["recipe"].items() if k != "out"}
    assert "wandb" not in on["recipe"] and "wandb_group" not in on["recipe"]
    (r,) = runs
    assert (r.project, r.group, r.name, r.finished) == ("p", "e1fpnet-dev", "e1fpnet_dev_H", True)   # как wandb_backfill
    assert r.config["holdout_folds"] == [0] and r.config["select"] == "wmrr" and "wandb" not in r.config
    tr = [(s, m) for s, m in r.logs if "train/ce" in m]
    assert [s for s, _ in tr] == [2, 4] and all({"train/ce", "train/mse", "train/top1", "train/bce", "train/gnorm",
                                                 "train/lr", "train/queue", "train/ms_per_step"} <= set(m) for _, m in tr)
    assert tr[0][1]["train/steps_total"] == 4
    va = [(s, m) for s, m in r.logs if "val/wmrr" in m]
    assert [s for s, _ in va] == [2, 4] and [m["val/wmrr"] for _, m in va] == [h["wmrr"] for h in on["history"]]
    assert all("val/fmrr" in m and "val/best_wmrr" in m for _, m in va)
    assert r.summ["best_wmrr"] == on["best_wmrr"] and r.summ["sha256"] == on["sha256"] and r.summ["step"] == 4
    assert r.summ["final/fmrr"] == on["final"]["fmrr"]
    monkeypatch.setattr(tracking, "init", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("wandb сломан")))
    res = _fit(world, "S0", tmp_path / "broken", ["--wandb", "p"])            # сбой W&B не роняет обучение
    assert res["complete"] and (tmp_path / "broken" / "fpnet_S0.pt").exists()


def test_fit_time_budget_stops_but_does_not_cut(world, tmp_path):
    # бюджет ~7 с: без --allow-cut план не урезается (одинаковые шаги у H/S0/S1) — аварийная остановка, stopped_early
    args = ["--steps", "100000", "--hours", "0.002", "--probe-steps", "25", "--log-every", "1000", "--eval-every", "100000"]
    res = _fit(world, "S0", tmp_path / "S0", args)
    assert res["steps_final_plan"] == 100000 and not res["cut"] and res["stopped_early"] and not res["complete"]
    assert 1 <= res["step"] < 100000 and (tmp_path / "S0" / "fpnet_S0.pt").exists() and res["final"] is not None
    res = _fit(world, "S0", tmp_path / "S0c", args + ["--allow-cut"])                # перебор рецептов: план урезается
    assert res["cut"] and 25 < res["steps_final_plan"] < 100000 and not res["complete"]


def test_fit_aborts_on_nonfinite_loss(world, tmp_path, monkeypatch):
    real = train.batch_loss

    def nan_loss(*a, **k):
        loss, parts = real(*a, **k)
        return loss * float("nan"), parts

    monkeypatch.setattr(train, "batch_loss", nan_loss)
    with pytest.raises(RuntimeError, match="не число"):
        _fit(world, "S0", tmp_path / "S0", ["--steps", "50", "--max-nonfinite", "3"])


# ---------------------------------------------------------------------------------------------------- паритет
class FixedBank:
    """Банк с постоянным z (на любой вход): ранги считаются вручную."""
    def __init__(self, z):
        self.z, self.nbits = np.asarray(z, np.float32), len(z)

    def logits_el(self, items):
        return np.tile(self.z, (len(items), 1)), np.zeros((len(items), 10), np.float32)


def make_parity_world(tmp: Path) -> dict:
    """Пул в духе casmi26-v2-pool вокруг кофеина и аспирина: биты = выбранные биты raw_fingerprint; у кофеина в окне
    строка с его ключом (исключается), изомер формулы и чужая формула выше истины по popcount, пустой декой ниже."""
    pytest.importorskip("rdkit")
    rng = np.random.default_rng(5)
    raw = {s: chem.raw_fingerprint(s) for s in (CAFFEINE, ASPIRIN)}
    on = np.unique(np.concatenate([np.flatnonzero(v) for v in raw.values()]))
    bits = np.sort(np.concatenate([on[:48], np.setdiff1d(np.arange(chem.FP_RAW_BITS), on)[:NBITS - min(48, len(on))]]))
    assert len(bits) == NBITS
    tc = {s: raw[s][bits] for s in raw}
    pc, pa_ = chem.mol_props(CAFFEINE), chem.mol_props(ASPIRIN)
    t = int(tc[CAFFEINE].sum())
    assert 0 < t < NBITS - 10 and int(tc[ASPIRIN].sum()) > 3
    def pop(n):                                                                  # строка с n единицами
        v = np.zeros(NBITS, np.uint8); v[rng.choice(NBITS, n, replace=False)] = 1; return v
    rows = [(chem.score_key(CAFFEINE), pc[1] * (1 + 1e-6), pc[0], np.ones(NBITS, np.uint8)),   # её ключ: исключается
            ("ISOMERCAFFEIN", pc[1] * (1 - 3e-6), pc[0], pop(t + 5)),                          # изомер выше
            ("OTHERFORMULAA", pc[1] * (1 + 4e-6), "C9H12N3O2", pop(t + 10)),                    # чужая формула выше
            ("LOWDECOYXXXXX", pc[1] * (1 + 2e-6), pc[0], pop(0)),                               # ниже истины
            ("FARAWAYXXXXXX", pc[1] * (1 + 50e-6), pc[0], np.ones(NBITS, np.uint8)),           # вне окна
            ("ASPIRINDECOY1", pa_[1] * (1 + 1e-6), pa_[0], pop(3))]
    rows.sort(key=lambda r: r[1])
    pdir = tmp / "ppool"
    pdir.mkdir()
    pd.DataFrame({"key": [r[0] for r in rows], "mass": [r[1] for r in rows], "formula": [r[2] for r in rows]}) \
        .to_parquet(pdir / "pool_meta.parquet", index=False)
    np.save(pdir / "pool_fp.npy", np.packbits(np.stack([r[3] for r in rows]), axis=1))
    np.save(pdir / "fp_bits.npy", bits.astype(np.int32))
    ans = pd.DataFrame({"molecule_id": ["m1", "m2", "m3"], "smiles": [CAFFEINE, ASPIRIN, "*NC1=NC(Cl)=NC(N*)=N1"],
                        "metric_key": [chem.score_key(CAFFEINE), chem.score_key(ASPIRIN), None],
                        "formula": [pc[0], pa_[0], ""], "contributor": ["EAWAG", "MLU", None]})
    ans.to_csv(tmp / "answers.csv", index=False)
    test = pseudo_test(rng, [("m1", CAFFEINE), ("m2", ASPIRIN), ("m3", CAFFEINE)])
    test.to_parquet(tmp / "pseudo_test.parquet", index=False)
    return dict(pool=pdir, answers=tmp / "answers.csv", test=tmp / "pseudo_test.parquet", t=t)


def test_parity_ranks_formula_and_gate(tmp_path):
    w = make_parity_world(tmp_path)
    pool = parity.load_pool(w["pool"])
    truths = parity.truth_records(pd.read_csv(w["answers"]), pool["bits"])
    assert set(truths) == {"m1", "m2"}                                         # маркушева пропущена
    mols = parity.molecule_spectra(pd.read_parquet(w["test"]))
    single, merged = parity.molecule_items(mols["m1"])
    assert len(single) == 3 and len(merged) == 2 and merged[0]["adduct_ix"] == chem.adduct_index("[M+H]+")
    assert merged[0]["ce_known"] == 1.0 and merged[1]["ce_known"] == 0.0 and single[2]["ce_known"] == 0.0
    windows = {m: parity.window(pool, t) for m, t in truths.items()}
    assert windows["m1"]["in_pool"] and len(windows["m1"]["F"]) == 3            # без строки с ключом истины и дальней
    res = parity.score_bank(FixedBank(np.ones(NBITS)), mols, truths, windows)  # f·z = popcount
    # кофеин: выше — изомер и чужая формула (ранг 2 → 1/3 в окне), в формуле — только изомер (1/2); аспирин — ранг 1
    assert res["mol_window"] == pytest.approx((1 / 3 + 1) / 2) and res["mol_formula"] == pytest.approx((1 / 2 + 1) / 2)
    assert res["single_window"] == res["mol_window"] and res["n_mol"] == 2
    g = parity.gate({"S0": {"mol_window": 0.50, "mol_formula": 0.60}, "full1": {"mol_window": 0.505, "mol_formula": 0.62},
                     "A": {"mol_window": 0.40, "mol_formula": 0.40}}, ["S0=full1,A", "S0=AB", "X=full1"], 0.01)
    assert g["S0=full1,A"]["ok"] is False and g["S0=AB"]["ok"] is None and g["X=full1"]["ok"] is None
    assert [r["ok"] for r in g["S0=full1,A"]["rows"]] == [True, False, True, True]


def test_parity_cli_with_checkpoints(tmp_path):
    w = make_parity_world(tmp_path)
    a, b = tiny_ckpt(tmp_path / "a.pt", seed=0), tiny_ckpt(tmp_path / "b.pt", seed=1)
    out = tmp_path / "parity.json"
    train.main(["parity", "--test", str(w["test"]), "--answers", str(w["answers"]), "--pool", str(w["pool"]),
                "--bank", f"A={a}", "--bank", f"A2={a}", "--bank", f"AB={a},{b}", "--gate", "A2=A",
                "--device", "cpu", "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["info"]["n_mol"] == 2 and r["info"]["truth_in_pool"] == 1 and r["info"]["rdkit"] == "2026.03.3"
    assert r["results"]["A"]["mol_window"] == r["results"]["A2"]["mol_window"] and r["gate"]["A2=A"]["ok"] is True
    for k in ("mol_window", "mol_formula", "single_window", "merged_formula"):
        assert 0.0 < r["results"]["AB"][k] <= 1.0


# ---------------------------------------------------------------------------------------------------- архитектура
def test_e1_architecture_matches_full1():
    # размер слоя аддуктов зависит от chem.ADDUCT_LIST: менять список = несовместимый чекпойнт
    assert hashlib.sha256("|".join(chem.ADDUCT_LIST).encode()).hexdigest() == \
        "ab2ec1c624383ea13c49741de534b757ccedf63dc12d69f5c905e3deed554e9c"
    with torch.device("meta"):
        m = fpnet.FPNet(train.E1_NBITS, d=train.E1_D, layers=train.E1_LAYERS, heads=train.E1_HEADS)
    sd = m.state_dict()
    assert len(sd) == 117 and sum(v.numel() for v in sd.values()) == 49_687_612   # ≈ 199 МБ fp32, как fpnet_full1.pt
    assert tuple(sd["head.3.weight"].shape) == (10226, 2048) and tuple(sd["ad.weight"].shape) == (60, 512)
    assert tuple(sd["elem_head.2.weight"].shape) == (10, 256) and "blocks.7.qkv.weight" in sd
    p = train.build_parser().parse_args(["fit", "--work", "w", "--name", "S0", "--out", "o"])
    assert (p.d, p.layers, p.heads, p.K, p.ppm, p.merge_p) == (512, 8, 8, 63, 10.0, 0.3)
    assert not p.allow_cut and p.max_nonfinite == 200


def test_lr_schedule():
    a = train.build_parser().parse_args(["fit", "--work", "w", "--name", "H", "--out", "o", "--warmup", "10"])
    assert train.lr_at(0, 100, a) == pytest.approx(a.lr * 0.1, rel=1e-3)
    assert train.lr_at(10, 100, a) < a.lr and train.lr_at(100, 100, a) == pytest.approx(a.lr * a.min_lr)


# ---------------------------------------------------------------------------------------------------- кернел
def _builder():
    spec = importlib.util.spec_from_file_location("prep_e1", ROOT / "scripts" / "prepare_kaggle_e1fpnet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jobs(run: str) -> list[dict]:
    return next(ast.literal_eval(n.value) for n in ast.parse(run).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "JOBS")


def test_kaggle_kernel_builder(tmp_path):
    mod = _builder()
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "smiles": [CAFFEINE], "metric_key": ["K"], "formula": ["C8H10N4O2"],
                  "contributor": ["EAWAG"]}).to_csv(ans, index=False)
    mod.main(["--user", "u", "--slug", "k-hs0", "--models", "H", "S0", "--steps", "1000", "--root", str(tmp_path),
              "--answers", str(ans)])
    meta = json.loads((tmp_path / "k-hs0" / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and meta["machine_shape"] == "NvidiaTeslaT4" and meta["code_file"] == "run.py"
    assert meta["dataset_sources"] == ["u/casmi-e1fpnet-code", "ahmedberatozer/casmi26-v2-pool", "u/casmi-gen-data",
                                       "u/casmi-pseudo", "u/rdkit-wheel", "ahmedberatozer/casmi26-fpnet-full1",
                                       "ahmedberatozer/casmi26-v3-models"]
    assert meta["kernel_sources"] == ["u/casmi-train-base"]                    # сплит enveda
    assert meta["competition_sources"] == ["enveda-CASMI26-molecule-id-mass-spectra"]
    run = (tmp_path / "k-hs0" / "run.py").read_text()
    jobs = _jobs(run)
    assert [j["name"] for j in jobs] == ["H", "S0"] and all("--steps 1000" in j["args"] for j in jobs)
    assert "WANDB = 'casmi26'" in run and "WANDB_GROUP = 'e1fpnet-k-hs0'" in run   # W&B fit / parity: env процессов
    assert mod.wandb_group("casmi-e1fpnet-hs0") == "e1fpnet-hs0"                  # группа как у wandb_backfill
    assert "--exclude-keys @splits" in jobs[0]["args"] and "@splits" not in jobs[1]["args"]   # сплиты не видит только H
    assert "PARITY = True" in run and "'p1'" in run and "STRICT = True" in run
    for j in jobs:   # аргументы заданий разбираются парсером fit
        a = train.build_parser().parse_args(["fit", "--work", "w", "--name", j["name"], "--out", "o",
                                             *j["args"].replace("@splits", "k.txt").split()])
        assert a.steps == 1000 and not a.allow_cut
    # сессия 12 ч: H + S1 на одной карте по 10.5 ч не влезают; S1 отдельно — да
    with pytest.raises(AssertionError, match="сессии"):
        mod.main(["--user", "u", "--slug", "k3", "--models", "H", "S0", "S1", "--root", str(tmp_path), "--no-parity"])
    mod.main(["--user", "u", "--slug", "k-s1", "--models", "S1", "--root", str(tmp_path), "--no-parity", "--wandb", ""])
    assert "WANDB = None" in (tmp_path / "k-s1" / "run.py").read_text()
    meta = json.loads((tmp_path / "k-s1" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["u/casmi-e1fpnet-code", "ahmedberatozer/casmi26-v2-pool"] and not meta["kernel_sources"]
    # перебор рецептов: 4 варианта H по 1.25 ч (по 2 на карту), план урезается, сплиты исключены
    mod.main(["--user", "u", "--slug", "k-var", "--sweep", "--root", str(tmp_path), "--answers", str(ans)])
    jobs = _jobs((tmp_path / "k-var" / "run.py").read_text())
    assert [j["name"] for j in jobs] == [n for n, _ in mod.SWEEP]
    assert all("--allow-cut" in j["args"] and "--exclude-keys @splits" in j["args"] and "--hours 1.25" in j["args"]
               for j in jobs) and mod.session_hours(jobs) == pytest.approx(3.0)
    mod.main(["--user", "u", "--slug", "k-dev", "--dev", "--jobs", '[{"name": "Hb", "args": "--holdout-folds 0 '
              '--select wmrr --tau 1"}]', "--root", str(tmp_path), "--no-parity"])
    run = (tmp_path / "k-dev" / "run.py").read_text()
    assert "--max-row-groups" in run and "--tau 1" in run and "--steps 400" in run and "PARITY = False" in run
    with pytest.raises(AssertionError):
        mod.make_jobs([], '[{"name": "H"}, {"name": "H"}]', "")
    with pytest.raises(SystemExit):
        mod.main(["--user", "u", "--slug", "k-x", "--root", str(tmp_path), "--answers", str(tmp_path / "nope.csv")])
    with pytest.raises(AssertionError):
        mod.main(["--user", "u", "--slug", "k-p", "--root", str(tmp_path), "--answers", str(ans), "--parity-only"])
    mod.main(["--user", "u", "--slug", "k-s1b", "--models", "S1", "--root", str(tmp_path), "--answers", str(ans),
              "--with-kernel", "casmi-e1fpnet-hs0"])
    assert json.loads((tmp_path / "k-s1b" / "kernel-metadata.json").read_text())["kernel_sources"] == ["u/casmi-e1fpnet-hs0"]


def test_code_dataset_is_minimal(tmp_path):
    code = _builder().write_code(tmp_path, "u", "casmi-e1fpnet-code")
    files = sorted(str(p.relative_to(code)) for p in code.rglob("*") if p.is_file())
    e1 = sorted(f"casmi/e1/{p.name}" for p in (ROOT / "src" / "casmi" / "e1").iterdir() if p.is_file())
    assert files == sorted(["dataset-metadata.json", "casmi/__init__.py", "casmi/fpnet.py", "casmi/tracking.py", *e1])
    assert not {"casmi/pipeline.py", "casmi/library.py"} & set(files)          # casmi/e1/library.py — порт E1, можно


def test_kernel_run_py_end_to_end(world, tmp_path):
    """run.py кернела целиком на крошечном мире (CPU, пути через E1_INPUT/E1_OUT/E1_TMP): prepare → H, S0, S1 →
    check → e1_split → parity против «эталонов» → договор шагов. Код берётся из собранного датасета кода."""
    pytest.importorskip("rdkit")
    mod = _builder()
    inp, out, tmp = tmp_path / "input", tmp_path / "working", tmp_path / "tmp"
    for d in (inp, out, tmp):
        d.mkdir()
    mod.write_code(inp, "u", "casmi-e1fpnet-code")
    shutil.copytree(world["pool_dir"], inp / "casmi26-v2-pool")
    (inp / "comp").mkdir()
    shutil.copy(world["train"], inp / "comp" / "train.parquet")
    (inp / "casmi-gen-data").mkdir()
    pd.DataFrame({"metric_key": [world["keys"][1]]}).to_parquet(inp / "casmi-gen-data" / "splits__npx.parquet")
    (inp / "casmi-train-base" / "art" / "splits").mkdir(parents=True)
    pd.DataFrame({"metric_key": [world["keys"][2], world["keys"][3]]}).to_parquet(
        inp / "casmi-train-base" / "art" / "splits" / "enveda.parquet")
    (inp / "casmi-pseudo").mkdir()
    pseudo_test(np.random.default_rng(0), [("p1", CAFFEINE), ("p2", ASPIRIN)]).to_parquet(
        inp / "casmi-pseudo" / "pseudo_test.parquet", index=False)
    (inp / "casmi26-fpnet-full1").mkdir()
    (inp / "casmi26-v3-models" / "models").mkdir(parents=True)
    tiny_ckpt(inp / "casmi26-fpnet-full1" / "fpnet_full1.pt", seed=3)
    tiny_ckpt(inp / "casmi26-v3-models" / "models" / "fpnet_0.pt", seed=4)
    tiny_ckpt(inp / "casmi26-v3-models" / "models" / "fpnet_1.pt", seed=5)
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1", "p2"], "smiles": [CAFFEINE, ASPIRIN], "metric_key": [None, None],
                  "formula": ["", ""], "contributor": ["EAWAG", "MLU"]}).to_csv(ans, index=False)
    tiny = "--d 32 --layers 1 --heads 2 --batch 8 --K 7 --n-val 20 --eval-every 2 --log-every 2 --warmup 2 --threads 1"
    mod.main(["--user", "u", "--slug", "k", "--root", str(tmp_path), "--answers", str(ans), "--steps", "4",
              "--hours", "0.1", "--splits", "enveda", "npx", "--extra", tiny, "--models", "H", "S0", "S1"])
    run = (tmp_path / "k" / "run.py").read_text().replace("STRICT = True", "STRICT = False")
    (tmp_path / "k" / "run.py").write_text(run)
    # W&B (проект casmi26 по умолчанию) — режим disabled: код логирования fit / parity проходится, файлов прогона нет
    env = dict(os.environ, E1_INPUT=str(inp), E1_OUT=str(out), E1_TMP=str(tmp), CUDA_VISIBLE_DEVICES="",
               WANDB_MODE="disabled")
    r = subprocess.run([sys.executable, str(tmp_path / "k" / "run.py")], env=env, cwd=tmp_path, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "W&B: проект casmi26, группа e1fpnet-k," in r.stdout and "tracking.py True" in r.stdout
    assert not any("W&B" in (out / f"train_{n}.log").read_text() for n in ("H", "S0", "S1"))   # init без сбоя
    summary = json.loads((out / "e1_run.json").read_text())
    assert summary["rcs"] == {"H": 0, "S0": 0, "S1": 0} and summary["check_rc"] == 0 and summary["parity_rc"] == 0
    assert summary["n_split_holdout_keys"] == 3
    assert all(c["step"] == c["steps_planned"] == 4 for c in summary["contract"].values())
    assert Path(summary["products"]["H"]).name == "holdout_H.pt" and Path(summary["products"]["S1"]).name == "fpnet_S1.pt"
    sp = pd.read_parquet(out / "e1_split.parquet")
    assert list(sp.columns) == ["sid", "key", "fold", "split_holdout", "val_H"]
    assert sp["split_holdout"].sum() == 3 and not (sp["split_holdout"] & sp["val_H"]).any()
    assert not (sp["val_H"] & (sp["fold"] != 0)).any()
    h = json.loads((out / "H" / "holdout_H.json").read_text())
    assert h["n_excluded_structs"] == 3 and h["recipe"]["exclude_keys"].endswith("e1_holdout_keys.txt")
    par = json.loads((out / "e1_parity.json").read_text())
    assert set(par["results"]) == {"H", "S0", "S1", "S01", "full1", "A", "AB"}
    assert set(par["gate"]) == {"H=full1,A", "S0=full1,A", "S1=full1,A", "S01=AB"}
    assert all(v["ok"] in (True, False) for v in par["gate"].values())
    prep = json.loads((out / "e1_prepare.json").read_text())
    assert "casmi/e1/parity.py" in prep["code_sha256"] and not any("pipeline" in k for k in prep["code_sha256"])
    assert not list(out.glob("**/pool_meta.parquet")) and not list(out.glob("**/fp_bits.npy"))

    # только parity по выходу прошлого кернела (S0 и S1 из разных сессий → пара S01 против A+B)
    for n in ("H", "S0", "S1"):
        shutil.copytree(out / n, inp / "casmi-e1fpnet-hs0" / n)
    mod.main(["--user", "u", "--slug", "kp", "--root", str(tmp_path), "--answers", str(ans), "--parity-only",
              "--with-kernel", "casmi-e1fpnet-hs0"])
    meta = json.loads((tmp_path / "kp" / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["u/casmi-e1fpnet-hs0"] and "u/casmi-gen-data" not in meta["dataset_sources"]
    out2 = tmp_path / "working2"
    out2.mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "kp" / "run.py")], env=dict(env, E1_OUT=str(out2)), cwd=tmp_path,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s2 = json.loads((out2 / "e1_run.json").read_text())
    assert s2["jobs"] == [] and set(s2["external"]) == {"H", "S0", "S1"} and s2["parity_rc"] == 0
    par2 = json.loads((out2 / "e1_parity.json").read_text())
    assert set(par2["results"]) == {"H", "S0", "S1", "S01", "full1", "A", "AB"} and "S01=AB" in par2["gate"]
    assert par2["results"]["S01"]["mol_window"] == par["results"]["S01"]["mol_window"]
    assert not (out2 / "e1_split.parquet").exists()
