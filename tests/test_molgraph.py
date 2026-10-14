import json
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from casmi import fpnet, graph_data, molgraph  # noqa: E402
from casmi.msnet import MSNet, load_model, save_model, score_molecule  # noqa: E402
from test_msnet import TINY, _fake_data  # noqa: E402


def random_csr(n: int, seed: int = 0, max_atoms: int = 12) -> dict[str, np.ndarray]:
    """Синтетические графы: цепочка + случайные хорды, признаки — случайные категории в пределах ATOM_DIMS."""
    rng = np.random.default_rng(seed)
    gs = []
    for _ in range(n):
        k = int(rng.integers(1, max_atoms + 1))
        atoms = np.stack([rng.integers(0, d, k) for d in molgraph.ATOM_DIMS], 1).astype(np.int8)
        e = [(i, i + 1) for i in range(k - 1)]
        if k > 3:
            e += [(int(a), int(b)) for a, b in rng.integers(0, k, (2, 2)) if a != b]
        bonds = np.array(e, np.int16).reshape(-1, 2)
        gs.append({"atoms": atoms, "bonds": bonds, "bfeat": rng.integers(0, molgraph.BOND_DIM, len(bonds)).astype(np.int8)})
    return molgraph.pack(gs)


def save_graphs(d, csr):
    for k, v in csr.items():
        np.save(d / f"graph_{k}.npy", v)


def test_store_batch_matches_single_and_order():
    torch.manual_seed(0)
    csr = random_csr(20)
    gs = molgraph.GraphStore(csr)
    net = molgraph.MolGNN(32, 3, 16, dropout=0.0).eval()
    ids = torch.tensor([7, 3, 3, 19, 0])
    z = net(gs.batch(ids))
    for i, g in enumerate(ids.tolist()):
        assert torch.allclose(z[i], net(gs.batch(torch.tensor([g])))[0], atol=1e-5)
    b = gs.batch(torch.tensor([2]))
    assert b["src"].max() < b["n_atoms"].sum() and len(b["src"]) == 2 * (csr["bond_off"][3] - csr["bond_off"][2])


def test_gnn_permutation_invariant():
    torch.manual_seed(0)
    csr = random_csr(1, seed=3, max_atoms=10)
    n = len(csr["atoms"])
    perm = np.random.default_rng(1).permutation(n)
    inv = np.argsort(perm)
    csr2 = {**csr, "atoms": csr["atoms"][perm], "bonds": inv[csr["bonds"].astype(int)].astype(np.int16)}
    net = molgraph.MolGNN(32, 3, 16, dropout=0.0).eval()
    assert torch.allclose(net(molgraph.to_batch(csr)), net(molgraph.to_batch(csr2)), atol=1e-4)


def test_featurize_chemistry():
    pytest.importorskip("rdkit")
    # позиционные изомеры — разные графы (их Morgan-биты часто почти совпадают)
    iso = molgraph.from_smiles(["Cc1ccc(O)cc1", "Cc1cccc(O)c1", "Cc1ccccc1O"])
    net = molgraph.MolGNN(32, 4, 16, dropout=0.0).eval()
    z = net(molgraph.to_batch(iso))
    assert torch.cdist(z, z)[~torch.eye(3, dtype=torch.bool)].min() > 1e-4
    # таутомеры одной структуры → один каноничный таутомер → один граф
    a, b = molgraph.featurize("Oc1ccccn1"), molgraph.featurize("O=c1cccc[nH]1")
    assert a["smiles"] == b["smiles"] and np.array_equal(a["atoms"], b["atoms"])
    assert a["formula"] == "C5H5NO" and a["ok"]
    bad = molgraph.featurize("not a smiles")
    assert not bad["ok"] and len(bad["atoms"]) == 0
    # пустой граф в батче не ломает считывание
    csr = molgraph.pack([bad, a])
    assert torch.isfinite(net(molgraph.to_batch(csr))).all()


def test_recover_decoy_rows_and_concat():
    rng = np.random.default_rng(0)
    N = 500
    fps = rng.integers(0, 2**63, (N, 4), dtype=np.uint64)
    fps[11] = fps[10]                                     # строки с одинаковыми битами
    fps[200] = fps[100]
    mass = rng.random(N) * 500
    mass[200] = 77.0
    used = np.array([3, 10, 50, 200, 201, 499])
    dfp = np.ascontiguousarray(fps[used]).view(np.uint8)
    tmass = mass[used]
    got, st = graph_data.recover_decoy_rows(fps, dfp, mass, tmass)
    assert st["ambiguous"] == 2
    assert np.array_equal(got[[0, 2, 3, 4, 5]], used[[0, 2, 3, 4, 5]]) and got[1] in (10, 11)
    a, b = random_csr(5, 1), random_csr(7, 2)
    c = graph_data.concat_csr([a, b])
    full = molgraph.GraphStore(c)
    g = full.batch(torch.tensor([6]))
    gb = molgraph.GraphStore(b).batch(torch.tensor([1]))
    assert all(torch.equal(g[k], gb[k]) for k in ("x", "src", "dst", "ea"))


def test_featurize_many_watchdog(monkeypatch):
    """Зависшая канонизация (SLOW) → процесс убит, молекула — без канонизации; порядок сохраняется."""
    import time as _t
    real = molgraph.featurize

    def fake(s, taut=True, te=None):
        if s == "SLOW" and taut:
            _t.sleep(30)
        return {"atoms": np.zeros((len(s), 7), np.int8), "bonds": np.zeros((0, 2), np.int16),
                "bfeat": np.zeros(0, np.int8), "smiles": s + ("/t" if taut else ""), "formula": "", "ok": True}

    monkeypatch.setattr(molgraph, "featurize", fake)
    monkeypatch.setattr(molgraph, "_te", lambda: None)
    sm = [f"M{i}" for i in range(23)]
    sm[7] = "SLOW"
    gs, nfb = graph_data.featurize_many(sm, jobs=2, batch=5, timeout=1.0)
    assert nfb == 1 and [g["smiles"] for g in gs] == [s + ("" if s == "SLOW" else "/t") for s in sm]
    assert real is not fake


def _taut_fps(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fpnet.N_BITS)
    te = molgraph._te()
    out = np.zeros((len(smiles), 32), np.uint64)
    for i, s in enumerate(smiles):
        b = gen.GetFingerprintAsNumPy(te.Canonicalize(Chem.MolFromSmiles(s))).astype(np.uint8)
        out[i] = np.packbits(b, bitorder="little").view(np.uint64)
    return out


def test_graph_data_pipeline(tmp_path):
    """shard → merge → hard → merge-hard на маленьком пуле изомеров: номера графов, биты, жёсткие декои."""
    pytest.importorskip("rdkit")
    import pandas as pd
    static, fpd, out = tmp_path / "static", tmp_path / "fp", tmp_path / "ds"
    static.mkdir(); fpd.mkdir()
    co = ["Cc1ccc(O)cc1", "Cc1cccc(O)c1", "COc1ccccc1", "CCc1ccc(O)cc1", "CCc1cccc(O)c1"]   # COCONUT
    tr = ["Cc1ccccc1O", "OCc1ccccc1", "CCc1ccccc1O", "Cc1cc(C)ccc1O", "CC(O)c1ccccc1"]     # train
    lit = ["COCc1ccccc1", "CCOc1ccccc1"]
    keys = [f"K{i}" for i in range(len(co) + len(tr) + len(lit))]
    smiles = co + tr + lit
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    form = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    pd.DataFrame({"metric_key": keys[:5], "smiles": co, "formula": form[:5]}).to_parquet(static / "coconut.parquet")
    pd.DataFrame({"metric_key": keys[5:10], "normalized_smiles": tr}).to_parquet(static / "structures.parquet")
    pd.DataFrame({"metric_key": keys[10:], "smiles": lit, "formula": form[10:]}).to_parquet(static / "lit.parquet")
    pd.DataFrame({"metric_key": keys, "mass": [len(f) * 1.0 + ("C8" in f) * 14 for f in form]}).to_parquet(
        static / "fp_keys.parquet")
    fps = _taut_fps(smiles)
    np.save(static / "morgan2048_taut.npy", fps)
    trow = np.array([5, 7, 1])                                  # цели: o-крезол, 2-этилфенол, m-крезол (COCONUT)
    pd.DataFrame({"metric_key": [keys[r] for r in trow]}).to_parquet(fpd / "target_keys.parquet")
    np.save(fpd / "targets.npy", np.ascontiguousarray(fps[trow]).view(np.uint8))
    used = np.array([0, 2, 3, 6])                              # случайные декои (строки пула по возрастанию)
    np.save(fpd / "decoy_fps.npy", np.ascontiguousarray(fps[used]).view(np.uint8))
    np.save(fpd / "decoy_idx.npy", np.array([[0, 1, 3], [2, -1, -1], [0, 3, -1]], np.int32))
    run = lambda *a: subprocess.run([sys.executable, "-m", "casmi.graph_data", *a], capture_output=True,  # noqa: E731
                                    text=True, timeout=300)
    for k in range(2):
        r = run("shard", "--static", str(static), "--fpdata", str(fpd), "--shard", str(k), "--n-shards", "2",
                "--jobs", "2", "--out", str(tmp_path / f"s{k}"))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    r = run("merge", "--shards", str(tmp_path / "s1"), str(tmp_path / "s0"), "--fpdata", str(fpd), "--out", str(out))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    info = json.loads((out / "graph_info.json").read_text())
    assert info["decoy_formula_match"] == 1.0 and info["molecules"] == 7
    for k in range(2):
        r = run("hard", "--static", str(static), "--fpdata", str(fpd), "--shard", str(k), "--n-shards", "2",
                "--jobs", "1", "--d", "3", "--out", str(tmp_path / f"h{k}"))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    r = run("merge-hard", "--shards", str(tmp_path / "h0"), str(tmp_path / "h1"), "--out", str(out))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    mols = pd.read_parquet(out / "graph_mols.parquet")
    hard = np.load(out / "hard_idx.npy")
    extra = np.load(out / "extra_fps.npy")
    T, D = 3, 4
    allfps = np.concatenate([np.load(fpd / "targets.npy"), np.load(fpd / "decoy_fps.npy"), extra])
    assert len(allfps) == len(mols) == len(np.load(out / "graph_atom_off.npy")) - 1
    bits_of_row = np.ascontiguousarray(fps).view(np.uint8)
    assert (allfps == bits_of_row[mols["fp_row"].to_numpy()]).all()         # биты ↔ строки пула по номерам графов
    f = mols["formula"].to_numpy()
    excluded = {8, 9}                                           # структуры train, не ставшие целями
    for t in range(T):
        h = hard[t][hard[t] >= 0]
        assert len(h) and (f[h] == f[t]).all() and t not in h.tolist()
        rows = set(mols["fp_row"].to_numpy()[h].tolist())
        assert not rows & excluded and trow[t] not in rows
    # o-крезол: жёсткие — m/p-крезолы (Танимото к ним выше, чем к анизолу/бензиловому спирту)
    tan = np.load(out / "hard_tan.npy")
    assert (np.diff(tan[0][hard[0] >= 0].astype(float)) <= 1e-3).all()
    assert len(mols) > T + D or (hard < T + D).all()


@pytest.mark.parametrize("cand", ["gnn", "both"])
def test_msnet_cand_modes(tmp_path, cand):
    torch.manual_seed(0)
    cfg = {**TINY, "cand": cand, "gnn_hidden": 16, "gnn_layers": 2}
    m = MSNet(cfg).eval()
    assert m.uses_graph and m.uses_bits == (cand == "both")
    csr = random_csr(4)
    bits = torch.as_tensor(np.random.default_rng(0).random((4, fpnet.N_BITS)) < 0.05)
    e = m.embed_candidates(bits, molgraph.to_batch(csr))
    assert e.shape == (4, TINY["emb"]) and torch.allclose(e.norm(dim=1), torch.ones(4), atol=1e-5)
    save_model(m, tmp_path / "m.pt")
    m2 = load_model(tmp_path / "m.pt")
    assert torch.allclose(m2.embed_candidates(bits, molgraph.to_batch(csr)), e, atol=1e-2)
    if cand == "gnn":
        pytest.importorskip("rdkit")
        import pandas as pd
        rows = pd.DataFrame({"ms2_mzs": [np.array([100.0, 150.0])], "ms2_normalized_intensities": [np.array([1.0, 0.5])],
                             "precursor_mz": [300.0], "adduct": ["[M+H]+"], "collision_energy_ev": [np.array([20.0])]})
        s = score_molecule(m2, fpnet.encode_rows(rows), bits.numpy(), cand_graphs=["CCO", "OCC", "CCN", "c1ccccc1"])
        assert len(s["emb"]) == 4 and abs(s["emb"][0] - s["emb"][1]) < 1e-5   # один и тот же граф


def test_old_checkpoint_without_cand_loads(tmp_path):
    m = MSNet(TINY)
    ck = {"cfg": {k: v for k, v in m.cfg.items() if k not in ("cand", "gnn_hidden", "gnn_layers")},
          "state": m.state_dict(), "meta": {}}
    torch.save(ck, tmp_path / "old.pt")
    m2 = load_model(tmp_path / "old.pt")
    assert m2.uses_bits and not m2.uses_graph and not hasattr(m2, "cand_gnn")


@pytest.mark.parametrize("cand,decoys,hard", [("both", "rand", False), ("gnn", "both", True), ("mlp", "hard", True)])
def test_train_smoke_gnn(tmp_path, cand, decoys, hard):
    n_struct, n_dec, n_extra = 40, 5, 30
    _fake_data(tmp_path, n_struct=n_struct, n_dec=n_dec)
    T, D = n_struct, n_struct * n_dec
    save_graphs(tmp_path, random_csr(T + D + (n_extra if hard else 0), seed=5))
    if hard:
        rng = np.random.default_rng(1)
        h = rng.integers(0, T + D + n_extra, (T, 4))
        h[h == np.arange(T)[:, None]] = T + D                  # не сама цель
        h[::3, 2:] = -1
        np.save(tmp_path / "hard_idx.npy", h.astype(np.int32))
        np.save(tmp_path / "extra_fps.npy", np.packbits(rng.random((n_extra, fpnet.N_BITS)) < 0.05, axis=1,
                                                        bitorder="little"))
    out = tmp_path / "out"
    cfg = {**TINY, "gnn_hidden": 16, "gnn_layers": 2}
    r = subprocess.run([sys.executable, "-m", "casmi.msnet_train", "--data", str(tmp_path), "--out", str(out),
                        "--folds", "0", "--epochs", "2", "--batch", "8", "--device", "cpu", "--val", "100",
                        "--cfg", json.dumps(cfg), "--cand", cand, "--graph-data", str(tmp_path), "--log-every", "5",
                        "--decoys", decoys],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    hist = json.loads((out / "history_f0.json").read_text())
    keys = ["iso_mrr_emb", "iso_mrr_shuf", "iso_mrr_rand", "pub_iso_mrr_emb", "s1_iso_mrr_emb"]
    if hard:
        keys += ["hard_iso_mrr_emb", "hard_iso_mrr_rand", "pub_hard_iso_mrr_emb", "s1_hard_iso_mrr_ll"]
    else:
        assert "hard_iso_mrr_emb" not in hist[-1]
    for k in keys:
        assert 0 <= hist[-1][k] <= 1, (k, hist[-1][k])
    m = load_model(out / "msnet_f0.pt")
    assert m.cfg["cand"] == cand and m.uses_graph == (cand != "mlp")
