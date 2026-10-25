"""Трек B: вендор ms-pred и свои замены (casmi.glft.msp), спектральные ядра скорера (casmi.glr.kernels / peaks), свой
скорер (casmi.glft.score на ядре casmi.glr) и цикл дообучения (casmi.glft.train) — на крошечной модели GLACIER со
случайными весами на CPU."""
import json
import math
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from casmi.glft import msp, score, train  # noqa: E402
from casmi.glr import core as glr_core  # noqa: E402
from casmi.glr import kernels as glr_kernels  # noqa: E402
from casmi.glr import peaks as glr_peaks  # noqa: E402

msp.load()
from ms_pred.glacier import dataset as gl_ds  # noqa: E402
from ms_pred import nn_utils  # noqa: E402


def tiny_hp() -> dict:
    tp = gl_ds.TreeProcessor(pe_embed_k=4, root_encode="graphormer", embed_elem_group=False, multi_hop_max_dist=3)
    return dict(hidden_size=32, graphormer_layers=1, frag_decoder_layers=1, inten_decoder_layers=1,
                inten_encoder_layers=1, max_breakpoints=8, embed_adduct=True, embed_collision=True,
                embed_instrument=True, encode_forms=True, embed_elem_group=False, pe_embed_k=4, multi_hop_max_dist=3,
                node_feats=tp.get_node_feats(), edge_feats=tp.get_edge_feats(), num_bins=15000, upper_limit=1500,
                max_broken_bonds=6, inten_dropout=0.0, graphormer_dropout=0.0, frag_dropout=0.0)


@pytest.fixture
def ckpt(tmp_path):
    torch.manual_seed(0)
    hp = tiny_hp()
    m = score.build_model(hp)
    p = tmp_path / "tiny.pt"
    torch.save({"hyper_parameters": hp, "state_dict": m.state_dict()}, p)
    return p, hp


# ---------------- замены сторонних пакетов ----------------

def test_vendor_is_verbatim_and_loaded_from_vendor():
    import LinSATNet
    import ms_pred
    assert str(msp.VENDOR) in ms_pred.__file__ and str(msp.VENDOR) in LinSATNet.__file__
    assert (msp.VENDOR / "LICENSE-ms-pred").read_text().startswith("MIT License")
    assert (msp.VENDOR / "NOTICE.md").exists()
    notice = (msp.VENDOR / "NOTICE.md").read_text()
    assert msp.MS_PRED_COMMIT in notice and msp.LINSAT_COMMIT in notice
    # хэши файлов вендора — в NOTICE (правки вендора видны)
    import hashlib
    for p in msp.vendor_files():
        rel = p.relative_to(msp.VENDOR).as_posix()
        assert hashlib.sha256(p.read_bytes()).hexdigest() in notice, rel


def test_torch_scatter_standin():
    import torch_scatter
    src = torch.tensor([1.0, 5.0, 2.0, 7.0, 3.0])
    idx = torch.tensor([0, 0, 2, 2, 2])
    v, a = torch_scatter.scatter_max(src, idx, dim=0, dim_size=4)
    assert v.tolist() == [5.0, 0.0, 7.0, 0.0] and a.tolist() == [1, 5, 3, 5]
    assert torch_scatter.scatter(src, idx, dim=0, dim_size=4, reduce="sum").tolist() == [6.0, 0.0, 12.0, 0.0]


def test_pygmtools_standin_sinkhorn_hungarian():
    import pygmtools as pygm
    s = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(0))
    p = pygm.sinkhorn(s, n1=torch.tensor([4, 3]), n2=torch.tensor([4, 3]), tau=0.5, max_iter=200, backend="pytorch")
    # последняя итерация (нечётная) нормирует столбцы — они точные, строки сходятся
    assert torch.allclose(p[0].sum(0), torch.ones(4), atol=1e-6) and torch.allclose(p[0].sum(1), torch.ones(4), atol=1e-3)
    assert torch.allclose(p[1, :3, :3].sum(0), torch.ones(3), atol=1e-6) and p[1, 3].abs().sum() == 0
    assert p[1, :, 3].abs().sum() == 0
    h = pygm.hungarian(torch.eye(3).unsqueeze(0) * 5, backend="pytorch")
    assert torch.equal(h[0], torch.eye(3))


def test_random_walk_pe_with_dgl_standin():
    import dgl
    # граф из docstring ms-pred / DGL: рёбра 0→1, 1→1, 1→0 → PE [[0, .5], [.5, .75]]
    g = dgl.graph(([0, 1, 1], [1, 1, 0]))
    pe = nn_utils.random_walk_pe(g, 2)
    assert torch.allclose(pe, torch.tensor([[0.0, 0.5], [0.5, 0.75]]))
    # с весами (порядок связи) — плотная формула: RW = D⁻¹A, PE[:, k] = diag(RW^(k+1))
    a = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], float)
    src, dst = np.nonzero(a)
    g = dgl.graph((src, dst), num_nodes=3)
    g.edata["w"] = torch.tensor(a[src, dst], dtype=torch.float32)
    pe = nn_utils.random_walk_pe(g, 3, eweight_name="w")
    rw = a / a.sum(1, keepdims=True)
    ref = np.stack([np.diag(np.linalg.matrix_power(rw, k + 1)) for k in range(3)], 1)
    assert np.allclose(pe.numpy(), ref, atol=1e-6)


def test_lightning_standin_hparams_and_freeze(ckpt):
    p, hp = ckpt
    m = score.build_model(hp)
    assert m.hparams["hidden_size"] == 32 and m.hparams["num_bins"] == 15000
    m.freeze()
    assert not any(q.requires_grad for q in m.parameters()) and not m.training


# ---------------- спектральные ядра ----------------

def _ref_entropy_sim(qmz, qp, cmz, cp, tol=0.01, ppm=20.0):
    """Независимая запись энтропийного сходства: то же слияние списков."""
    def h(p):
        p = np.asarray(p, float)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    merged, i, j = [], 0, 0
    while i < len(qmz) and j < len(cmz):
        t = max(tol, qmz[i] * ppm * 1e-6)
        d = qmz[i] - cmz[j]
        if d < -t:
            merged.append(qp[i] / 2)
            i += 1
        elif d > t:
            merged.append(cp[j] / 2)
            j += 1
        else:
            merged.append((qp[i] + cp[j]) / 2)
            i += 1
            j += 1
    merged += [x / 2 for x in qp[i:]] + [x / 2 for x in cp[j:]]
    s = 1 - (2 * h(merged) - h(qp) - h(cp)) / math.log(4)
    return min(1.0, max(0.0, s if s >= 1e-9 else 0.0))


def test_entropy_sim_matches_reference_and_identity():
    rng = np.random.default_rng(0)
    for _ in range(20):
        qm = np.sort(rng.uniform(50, 500, 15))
        cm = np.sort(np.r_[qm[:7] + rng.normal(0, 0.003, 7), rng.uniform(50, 500, 6)])
        qp = rng.random(15)
        qp /= qp.sum()
        cp = rng.random(len(cm))
        cp /= cp.sum()
        assert glr_kernels.entropy_sim(qm, qp, cm, cp, 0.01, 20.0) == pytest.approx(_ref_entropy_sim(qm, qp, cm, cp))
    assert glr_kernels.entropy_sim(qm, qp, qm, qp, 0.01, 20.0) == pytest.approx(1.0)
    assert glr_kernels.entropy_sim(qm, qp, np.zeros(0), np.zeros(0), 0.01, 20.0) == 0.0


def test_clean_and_prep_query_rules():
    mz = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 210.0])
    it = np.array([100.0, 0.05, 50.0, 20.0, 25.0, 1000.0])
    m, i = glr_kernels.clean_peaks(mz, it, 100.0, 0.001, 3, 2.0)
    # 210 > прекурсор + 2 (и не задаёт максимум); 0.05 < 0.001 · 100; топ-3 по интенсивности (порядок равных не
    # фиксируется: в ядре e1 неустойчивый argsort, у numba и numpy он свой)
    assert m.dtype == np.float32 and m.tolist() == [50.0, 70.0, 90.0] and np.allclose(i, [1.0, 0.5, 0.25])
    qm, qp = glr_kernels.prep_query(mz[:5], it[:5], 0.002, 256, 1.0, True)
    assert qm.tolist() == [50.0, 70.0, 80.0, 90.0]                         # 0.05 < 0.002 · 100
    it2 = np.array([100.0, 0.5, 50.0, 25.0, 25.0])
    qm, qp = glr_kernels.prep_query(mz[:5], it2, 0.002, 256, 1.0, True)
    assert qm.tolist() == [50.0, 60.0, 70.0, 80.0, 90.0] and qp.sum() == pytest.approx(1.0)
    p = it2 / it2.sum()
    s = -(p * np.log(p)).sum()
    w = (p ** (0.25 + 0.25 * s))
    assert np.allclose(qp, w / w.sum())                                   # энтропийное взвешивание (S < 3)
    u, v = glr_peaks.post(np.array([[100.00001, 0.2], [100.00002, 0.5], [50.0, 0.0], [70.0, 0.25]]), k=100)
    assert u.tolist() == pytest.approx([70.0, 100.0]) and np.allclose(v, [0.5, 1.0])
    mu, mi = glr_peaks.merge([(np.array([10.0, 20.0]), np.array([1.0, 2.0])), (np.array([20.0]), np.array([4.0]))])
    assert mu.tolist() == [10.0, 20.0] and np.allclose(mi, [0.5 / 2.0, 1.0])


# ---------------- скорер ----------------

def _spec(ce_ev=(20.0,), orig="20", units="eV", adduct="[M+H]+", mode="positive", instr="timsTOF"):
    return {"mz": [31.0178, 41.0386, 43.0542, 57.0699], "it": [10, 30, 100, 40], "prec": 75.0804, "adduct": adduct,
            "mode": mode, "instrument": instr, "ce_ev": list(ce_ev), "ce_orig": orig, "ce_units": units}


def test_scorer_plan_jobs_and_scoring():
    mol = {"mid": "m", "cands": ["CCCCO"], "spectra": [_spec(), _spec((20.0, 40.0, 60.0), "20,40,60"),
                                                       _spec(adduct="[M-H]-", mode="negative"),
                                                       _spec((1.0,), "30% (nominal)", "NCE", instr="Orbitrap")]}
    plan = glr_core.molecule_plan(mol["spectra"])
    assert [(p[2], p[3], p[4]) for p in plan] == [("[M+H]+", "QTOF", 20.0), ("[M+H]+", "QTOF", 40.0),
                                                  ("[M+H]+", "Orbitrap", 30.0)]
    plan2 = glr_core.molecule_plan([_spec((), None)])
    assert math.isnan(plan2[0][4])                                       # нет CE → суммарное предсказание
    jobs = glr_core.molecule_jobs(plan2, ["X"])
    assert jobs == {("X", "[M+H]+", "QTOF", ce) for ce in (20.0, 40.0, 60.0)}
    pred = (np.array([31.0178, 43.0542, 57.0699]), np.array([0.1, 1.0, 0.4]))
    cache = {("X", "[M+H]+", "QTOF", ce): pred for ce in (20.0, 40.0, 60.0)}
    s = glr_core.score_molecule(plan2, ["X", "Y"], cache)
    assert 0 < s["X"] <= 1 and s["Y"] is None
    assert glr_core.canon("C[Na]") is not None and glr_core.canon("[U]") is None and glr_core.canon("xx") is None
    assert score.canon_heavy("CCCCO") == ("CCCCO", 5) and score.canon_heavy("[U]") == (None, 0)
    assert glr_core.batch_size(32, 40) == 32 and glr_core.batch_size(32, 80) == 8


def test_scorer_end_to_end_contract(ckpt, tmp_path):
    p, hp = ckpt
    mols = [{"mid": "m1", "cands": ["CCCCO", "CCOCC", "[U]"], "spectra": [_spec(), _spec((20.0, 40.0, 60.0), "20,40,60")]},
            {"mid": "m2", "cands": ["CCO"], "spectra": [_spec(adduct="[M-H]-", mode="negative")]}]
    out = str(tmp_path / "out.json")
    meta = score.run(mols, str(p), out, device="cpu", bs=4, log=score.Log(quiet=True))
    res = json.load(open(out))
    assert meta["status"] == "ok" and meta["n_mols_covered"] == 1 and meta["n_bad_smiles"] == 1
    assert set(res) == {"m1", "m2"} and res["m2"]["CCO"] is None and res["m1"]["[U]"] is None
    assert all(0 <= res["m1"][c] <= 1 for c in ("CCCCO", "CCOCC"))
    assert json.load(open(out + ".meta.json"))["status"] == "ok"
    # детерминизм: тот же чекпойнт — те же скоры
    out2 = str(tmp_path / "out2.json")
    score.run(mols, str(p), out2, device="cpu", bs=1, log=score.Log(quiet=True))
    r2 = json.load(open(out2))
    assert all(abs(res["m1"][c] - r2["m1"][c]) < 1e-6 for c in ("CCCCO", "CCOCC"))
    # бюджет 0 с — статус budget, валидный out.json
    meta = score.run(mols, str(p), str(tmp_path / "o3.json"), device="cpu", budget=1e-9, log=score.Log(quiet=True))
    assert meta["status"] == "budget" and json.load(open(tmp_path / "o3.json"))["m1"]["CCCCO"] is None


def test_scorer_linsat_variant(ckpt, tmp_path):
    from casmi.glr import linsat
    from casmi.glr.pins import DEFAULT_LINSAT
    p, hp = ckpt
    jm = sys.modules[linsat.JOINT_MODEL]
    vendor = jm.linsat_layer
    mols = [{"mid": "m1", "cands": ["CCCCO", "CCOCC", "CC(C)CO"],
             "spectra": [_spec(), _spec((20.0, 40.0, 60.0), "20,40,60")]}]
    got = {}
    for name in (None, "official"):
        out = str(tmp_path / f"o_{name}.json")
        meta = score.run(mols, str(p), out, device="cpu", bs=4, log=score.Log(quiet=True), linsat=name)
        assert meta["status"] == "ok" and meta["linsat"] == (name or DEFAULT_LINSAT)
        assert jm.linsat_layer is vendor                                   # после прогона — снова функция вендора
        got[name] = json.load(open(out))["m1"]
    assert all(0 <= v <= 1 for d in got.values() for v in d.values())
    assert got[None] != got["official"]                 # вариант действует на выбор фрагментов (крошечная модель)
    with score.linsat_scope("official") as name:
        assert name == "official" and linsat.active_linsat() == "official"
    assert jm.linsat_layer is vendor
    meta = score.run(mols, str(p), str(tmp_path / "bad.json"), device="cpu", log=score.Log(quiet=True), linsat="nope")
    assert meta["status"] == "error" and json.load(open(tmp_path / "bad.json"))["m1"]["CCCCO"] is None
    assert jm.linsat_layer is vendor


def _qrow(mol, adduct="[M+H]+", ce=(20.0,), orig="20", units="eV", sid="s"):
    return {"molecule_id": mol, "spectrum_id": sid, "ms2_mzs": np.array([31.0178, 43.0542]),
            "ms2_normalized_intensities": np.array([0.5, 1.0], np.float32), "precursor_mz": np.float64(75.0804),
            "adduct": adduct, "ionization_mode": "negative" if adduct.endswith("-") else "positive",
            "instrument_type": "timsTOF", "collision_energy_ev": None if ce is None else np.array(ce),
            "collision_energy_orig": orig, "collision_energy_orig_units": units}


def test_items_from_queries_and_scores_frame():
    q = pd.DataFrame([_qrow("a", sid="s1"), _qrow("a", "[M-H]-", sid="s2"), _qrow("b", "[M-H]-", sid="s3"),
                      _qrow("c", ce=None, orig=None, units=None, sid="s4"), _qrow("c", "[M+Na]+", sid="s5"),
                      _qrow("z", sid="s6")])
    c = pd.DataFrame({"molecule_id": ["c", "a", "a", "a", "b", "d"],
                      "cand_smiles": ["CCO", "CCCCO", "CCOCC", "CCCCO", "CC", "CCN"]})
    items = score.items_from_queries(c, q)
    # порядок молекул — по cands, кандидаты без повторов, только [M+H]+; молекула без таких спектров — с пустым списком
    assert [(it["mid"], it["cands"], [s["sid"] for s in it["spectra"]]) for it in items] == [
        ("c", ["CCO"], ["s4"]), ("a", ["CCCCO", "CCOCC"], ["s1"]), ("b", ["CC"], []), ("d", ["CCN"], [])]
    sp = items[1]["spectra"][0]
    assert sp == {"mz": [31.0178, 43.0542], "it": [0.5, 1.0], "prec": 75.0804, "adduct": "[M+H]+", "mode": "positive",
                  "instrument": "timsTOF", "ce_ev": [20.0], "ce_orig": "20", "ce_units": "eV", "sid": "s1"}
    assert all(type(x) is float for x in sp["mz"] + sp["it"] + [sp["prec"]])
    json.dumps(items, allow_nan=False)                                     # вход сериализуется без NaN
    sp4 = items[0]["spectra"][0]
    assert sp4["ce_ev"] is None and sp4["ce_orig"] is None and math.isnan(glr_core.spectrum_ce(sp4))
    every = score.items_from_queries(c, q, adducts=None)
    assert [len(it["spectra"]) for it in every] == [2, 2, 1, 0]
    # разбор out.json: ok — число, none — null, missing — нет пары; индекс — индекс cands
    res = {"a": {"CCCCO": 0.5, "CCOCC": None}, "c": {"CCO": 0}, "b": {}}
    sub = c.iloc[::-1]
    f = score.scores_frame(res, sub)
    assert list(f.index) == list(sub.index) and list(f.columns) == ["gl", "status"]
    assert f["status"].tolist() == ["missing", "missing", "ok", "none", "ok", "ok"]
    assert f["gl"].tolist()[2:] == [0.5, pytest.approx(np.nan, nan_ok=True), 0.5, 0.0]


# ---------------- обучение ----------------

def items_dir(tmp_path, n_keys=6):
    rng = np.random.default_rng(0)
    smis = ["CCCCO", "CCOCC", "CC(C)CO", "OCCCCO", "CCN(CC)CC", "c1ccccc1O", "CC(=O)OC", "CCCC(=O)O"]
    rows = []
    for k, s in enumerate(smis[:n_keys]):
        for ce in (20.0, 40.0, 60.0):
            mz = np.sort(rng.uniform(20, 90, 6))
            rows.append({"row_id": len(rows), "key": f"K{k}", "smiles": s, "form": "F", "adduct": "[M+H]+",
                         "instr": "QTOF", "ce": ce, "src": "A" if k % 2 == 0 else "B", "msg": "OUT", "lib": "x",
                         "prec": 100.0, "e_shift": True, "val": k == 0, "shard": 0, "n_peaks": 6, "mz": mz,
                         "it": rng.random(6).astype(np.float32)})
    d = tmp_path / "items"
    d.mkdir()
    pd.DataFrame(rows).to_parquet(d / "items_00of01.parquet", index=False)
    return d


def test_set_trainable_modes(ckpt):
    p, hp = ckpt
    m = score.build_model(hp)
    fixed = train.mark_fixed(m)
    assert "adduct_embedder" in fixed and "instrument_embedder" in fixed
    full = train.set_trainable(m, "full")
    dec = train.set_trainable(m, "dec")
    assert not any(q.requires_grad for n, q in m.named_parameters() if n.startswith("root_module."))
    cal = train.set_trainable(m, "cal")
    on = {n for n, q in m.named_parameters() if q.requires_grad}
    assert on and all(n.startswith(train.CAL_PREFIXES) or "norm" in n.lower() for n in on)
    assert cal["n_train"] < dec["n_train"] < full["n_train"] and not (fixed & on)
    assert all(n not in on for n in fixed)


def test_epoch_batches_groups_and_mix(tmp_path):
    d = train.load_items(items_dir(tmp_path, 8), "AB")
    cfg = train.TrainConfig(bs=4, atom_budget=10 ** 6, mix_b=1.0)
    b = train.epoch_batches(d, cfg, 0)
    flat = [i for x in b for i in x]
    assert all(len(x) <= 4 for x in b)
    # группа (ключ, аддукт) не рвётся, если помещается: 3 CE одного ключа — в одном батче
    for x in b:
        keys = d.loc[x, "key"].tolist()
        assert all(keys.count(k) in (1, 2, 3) for k in set(keys))
    n_a = int((d.loc[flat, "src"] == "A").sum())
    assert n_a == int((d["src"] == "A").sum())
    assert train.epoch_batches(d, cfg, 0) == b and train.epoch_batches(d, cfg, 1) != b     # порядок — от эпохи
    only_a = train.epoch_batches(d, train.TrainConfig(bs=4, src="A"), 0)
    assert set(d.loc[[i for x in only_a for i in x], "src"]) == {"A"}


def test_train_steps_export_strict_and_resume(ckpt, tmp_path):
    p, hp = ckpt
    it = items_dir(tmp_path)
    cfg = train.TrainConfig(mode="dec", bs=6, val_items=6, val_every=2, num_workers=0, amp=False, lr=1e-3, warmup=1,
                            l2sp=1e-2, log_every=1, ckpt_minutes=1e9)
    out = tmp_path / "run"
    s = train.train(cfg, it, p, out, device="cpu", log=lambda *a: None, max_batches=3)
    assert s["step"] == 3 and s["stop"] == "max_batches" and np.isfinite(s["val_loss_last"])
    assert (out / "export_best.pt").exists() and (out / "export_last.pt").exists() and (out / "state.pt").exists()
    # экспорт грузится раннером строго; граформер в режиме dec не изменился, декодер — изменился
    m0 = score.load_model(str(p), "cpu", log=lambda *a: None)
    m1 = score.load_model(str(out / "export_last.pt"), "cpu", log=lambda *a: None)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    assert all(torch.equal(sd0[k], sd1[k]) for k in sd0 if k.startswith("root_module."))
    assert any(not torch.equal(sd0[k], sd1[k]) for k in sd0 if k.startswith("inten_decoder."))
    assert all(torch.equal(sd0[k], sd1[k]) for k in ("adduct_embedder", "instrument_embedder"))
    hp1 = torch.load(out / "export_last.pt", weights_only=False)["hyper_parameters"]
    assert hp1 == hp
    # резюме продолжает счёт шагов
    s2 = train.train(cfg, it, p, out, resume=out / "state.pt", device="cpu", log=lambda *a: None, max_batches=5)
    assert s2["step"] == 5
    # L2-SP: на старте ноль
    m = score.build_model(hp, torch.load(p, weights_only=False)["state_dict"])
    train.mark_fixed(m)
    train.set_trainable(m, "full")
    assert float(train.l2sp(m, train.anchor(m)).detach()) == 0.0
    assert train.lr_factor(0, 0.0, cfg) == pytest.approx(1.0) and train.lr_factor(10 ** 9, 0.0, cfg) == pytest.approx(0.0)


def test_iso_pairs_and_cluster_order():
    form = np.array(["F", "F", "F", "G", "F", ""], object)
    key = np.array(["k1", "k1", "k2", "k3", "k2", "k4"], object)
    add = np.array(["[M+H]+"] * 6, object)
    ce = np.array([20.0, 40.0, 20.0, 20.0, 40.0, 20.0])
    ins = np.array(["QTOF"] * 6, object)
    pr = train.iso_pairs(form, key, add, ce, ins)
    # одна формула, CE, аддукт, прибор и разные ключи: (0,2), (2,0), (1,4), (4,1); пустая формула — не пара
    assert sorted(map(tuple, pr.tolist())) == [(0, 2), (1, 4), (2, 0), (4, 1)]
    assert train.iso_pairs(form[:1], key[:1], add[:1], ce[:1], ins[:1]).shape == (0, 2)
    rng = np.random.default_rng(0)
    order = np.arange(12)
    ck = np.array(["a", "b", "c"] * 4, object)
    o = train.cluster_order(order, ck, 2, rng)
    assert sorted(o.tolist()) == order.tolist()
    # куски по 2 группы одного ключа подряд
    runs = [ck[o[i]] == ck[o[i + 1]] for i in range(0, 12, 2)]
    assert all(runs)
    assert train.cluster_order(order, ck, 1, rng) is order


def test_frag_kd_jaccard_and_l2sp_pull(ckpt, tmp_path):
    p, hp = ckpt
    hp_, sd = score.read_checkpoint(str(p))
    teacher = train.build_teacher(hp_, sd, torch.device("cpu"))
    m = score.build_model(hp_, sd)
    train.mark_fixed(m)
    train.set_trainable(m, "cal")
    train.fp32_linsat(m)
    m.eval()
    d = train.load_items(items_dir(tmp_path), "AB")
    cfg = train.TrainConfig(bs=6, iso_w=0.5)
    b = train.BatchData(d, hp_, train.epoch_batches(d, cfg, 0))[0]
    assert b["iso_pairs"].shape[1] == 2 and len(b["iso_pairs"]) > 0     # кластер формулы F — пары изомеров
    with torch.no_grad():
        r = train.step_losses(m, b, cfg, teacher)
    # ученик = учитель: KD = 0, наборы фрагментов совпадают
    assert float(r["kd"]) == pytest.approx(0.0, abs=1e-6) and r["iso_n"] == len(b["iso_pairs"])
    t = teacher.forward(**train._fwd_kwargs(teacher, b), include_magma=False)
    fs, ft = train.frag_sets(r["pred"]), train.frag_sets(t)
    assert len(fs) == len(b["num_atoms"]) and all(train.jaccard(x, y) == 1.0 for x, y in zip(fs, ft))
    assert train.jaccard(frozenset({b"a"}), frozenset({b"a", b"b"})) == 0.5 and train.jaccard(frozenset(), frozenset()) == 1
    # сдвиг входа граформера (обучаемого в cal) — KD > 0 и даёт градиент входу граформера
    m.train()
    with torch.no_grad():
        for n, q in m.named_parameters():
            if n.startswith("root_module.graph_node_feature."):
                q.add_(torch.randn_like(q) * 0.5)
    r = train.step_losses(m, b, train.TrainConfig(bs=6, iso_w=0.0, frag_kd=1.0), teacher)
    assert float(r["kd"].detach()) > 0
    r["kd"].backward()
    g = [q.grad for n, q in m.named_parameters() if n.startswith("root_module.graph_node_feature.") and q.requires_grad]
    assert g and any(x is not None and float(x.abs().sum()) > 0 for x in g)
    # развязанная L2-SP: θ ← θ − lr·λ·(θ − θ₀)
    w = torch.nn.Parameter(torch.tensor([1.0, 3.0]))
    opt = torch.optim.SGD([w], lr=0.1)
    train.l2sp_pull(opt, {id(w): torch.tensor([1.0, 1.0])}, 0.5)
    assert torch.allclose(w.detach(), torch.tensor([1.0, 3.0 - 0.05 * 2.0]))
    assert train.reserve_minutes(train.TrainConfig(hours=1.0)) == 6.0
    assert train.reserve_minutes(train.TrainConfig(hours=9.5)) == 20.0
    assert train.reserve_minutes(train.TrainConfig(hours=0.2)) == 5.0
    assert train.reserve_minutes(train.TrainConfig(reserve_min=0.0)) == 0.0


def test_train_cal_summary_oom_and_resume_copy(ckpt, tmp_path, monkeypatch):
    p, hp = ckpt
    it = items_dir(tmp_path)
    cfg = train.TrainConfig(mode="cal", bs=6, val_items=6, val_every=2, num_workers=0, amp=False, lr=1e-3, warmup=1,
                            log_every=1, ckpt_minutes=1e9, reserve_min=0.0)
    logs = []
    real = train.step_losses
    calls = {"n": 0}

    def flaky(model, b, c, teacher=None):              # второй шаг обучения — OOM (учитель в KD = шаг обучения)
        if teacher is not None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise torch.OutOfMemoryError("fake")
        return real(model, b, c, teacher)

    monkeypatch.setattr(train, "step_losses", flaky)
    out = tmp_path / "run"
    s = train.train(cfg, it, p, out, device="cpu", log=lambda *a: logs.append(" ".join(map(str, a))), max_batches=3)
    assert s["step"] == 3 and s["n_oom"] == 1 and s["frag_kd_active"]
    assert s["val0"]["jac_min"] == 1.0 and s["frag_jaccard_best"] is not None
    assert 0 <= s["loader_wait_share"] <= 1 and s["items_per_s_wall"] <= s["items_per_s_train"]
    assert s["train_minutes"] >= 0 and s["setup_minutes"] >= 0 and s["amp_skipped"] == 0
    recs = [json.loads(x) for x in logs if x.startswith("{")]
    assert recs and all("kd" in r and "iso_n" in r for r in recs) and any(r["iso_n"] > 0 for r in recs)
    # резюме в другую папку: export_best.pt прошлой сессии переносится, счёт шагов продолжается
    monkeypatch.setattr(train, "step_losses", real)
    out2 = tmp_path / "run2"
    s2 = train.train(cfg, it, p, out2, resume=out / "state.pt", device="cpu", log=lambda *a: None, max_batches=4)
    assert s2["step"] == 4 and (out2 / "export_best.pt").exists()
    assert s2["train_minutes_total"] >= s["train_minutes_total"]
