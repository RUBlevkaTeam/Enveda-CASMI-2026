import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from casmi import fpnet  # noqa: E402
from casmi.msnet import MSNet, load_model, save_model, score_molecule  # noqa: E402

TINY = {"d": 32, "layers": 1, "heads": 2, "ff": 64, "head_hidden": 64, "n_fourier": 8, "set_layers": 1, "emb": 16,
        "cand_hidden": 32}


def _fake_data(d, n_struct=40, per=3, n_dec=5, seed=0):
    """Синтетический датасет в формате scripts/build_fpnet_data.py + build_fpnet_decoys.py."""
    rng = np.random.default_rng(seed)
    n = n_struct * per
    lens = rng.integers(3, 20, n)
    offsets = np.r_[0, np.cumsum(lens)].astype(np.int64)
    np.save(d / "offsets.npy", offsets)
    np.save(d / "mz.npy", (50 + 400 * rng.random(offsets[-1])).astype(np.float32))
    np.save(d / "it.npy", rng.random(offsets[-1]).astype(np.float16) + np.float16(0.01))
    np.save(d / "ce.npy", rng.random((n, 4)).astype(np.float32))
    bits = rng.random((n_struct, fpnet.N_BITS)) < 0.05
    np.save(d / "targets.npy", np.packbits(bits, axis=1, bitorder="little"))
    tgt = np.repeat(np.arange(n_struct), per)
    pd.DataFrame({"row_id": np.arange(n), "pmz": 500.0, "adduct": 0, "instr": 0, "pol": 1,
                  "fold": tgt % 2, "target": tgt.astype(np.int32), "env": (tgt % 3 == 0).astype(np.int8),
                  "n_peaks": lens, "ok": True}).to_parquet(d / "meta.parquet")
    dec_bits = rng.random((n_struct * n_dec, fpnet.N_BITS)) < 0.05
    np.save(d / "decoy_fps.npy", np.packbits(dec_bits, axis=1, bitorder="little"))
    idx = np.arange(n_struct * n_dec).reshape(n_struct, n_dec).astype(np.int32)
    idx[::4, 2:] = -1                                     # у части структур декоев меньше
    np.save(d / "decoy_idx.npy", idx)


def test_forward_shapes_and_padding():
    torch.manual_seed(0)
    m = MSNet(TINY).eval()
    N, L = 5, 7
    x = (torch.rand(N, L) * 300 + 50, torch.rand(N, L), torch.full((N,), 400.0), torch.zeros(N, dtype=torch.long),
         torch.zeros(N, dtype=torch.long), torch.ones(N, dtype=torch.long), torch.rand(N, 4))
    smask = torch.tensor([[True, True, True], [True, True, False]])      # 3 + 2 = 5 спектров
    lg, z = m(*x, smask)
    assert lg.shape == (2, fpnet.N_BITS) and z.shape == (2, TINY["emb"])
    assert torch.allclose(z.norm(dim=1), torch.ones(2), atol=1e-5)
    # молекула 2 не зависит от того, с кем она в батче
    lg2, z2 = m(*(t[3:] for t in x), smask[1:, :2])
    assert torch.allclose(z[1], z2[0], atol=1e-5) and torch.allclose(lg[1], lg2[0], atol=1e-4)


def test_save_load_and_score(tmp_path):
    m = MSNet(TINY).eval()
    save_model(m, tmp_path / "m.pt", {"x": 1})
    m2 = load_model(tmp_path / "m.pt")
    rows = pd.DataFrame({"ms2_mzs": [np.array([100.0, 150.0, 210.0])] * 2,
                         "ms2_normalized_intensities": [np.array([1.0, 0.5, 0.2])] * 2,
                         "precursor_mz": [300.0, 300.0], "adduct": ["[M+H]+", "[M+H]+"],
                         "collision_energy_ev": [np.array([20.0]), np.array([40.0])]})
    s = score_molecule(m2, fpnet.encode_rows(rows), (np.random.default_rng(0).random((4, fpnet.N_BITS)) < 0.05))
    assert set(s) == {"emb", "ll", "cos"} and all(len(v) == 4 for v in s.values())
    assert m2.meta == {"x": 1}


def test_train_smoke(tmp_path):
    _fake_data(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "casmi.msnet_train", "--data", str(tmp_path), "--out", str(out),
                        "--folds", "0", "--epochs", "2", "--batch", "8", "--device", "cpu", "--val", "100",
                        "--cfg", json.dumps(TINY), "--noise-peaks", "4", "--log-every", "5"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    hist = json.loads((out / "history_f0.json").read_text())
    assert len(hist) == 2
    for k in ("iso_mrr_emb", "iso_mrr_shuf", "iso_mrr_rand", "iso_mrr_ll", "iso_mrr_cos", "pub_iso_mrr_emb", "s1_iso_mrr_ll", "bce"):
        assert 0 <= hist[-1][k] <= (1 if "iso" in k else 10), (k, hist[-1][k])
    assert (out / "msnet_f0.pt").exists() and (out / "msnet_f0_last.pt").exists()
