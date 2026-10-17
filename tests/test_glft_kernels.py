"""Трек B, сборщики кернелов Kaggle (scripts/prepare_kaggle_glft_*.py): метаданные и входы, разбор команд, а GPU-кернелы
скоринга (valid / parity) и дообучения — прогоном отрендеренного run.py отдельным процессом на CPU на поддельном дереве
/kaggle/input (код — ссылка на src/casmi, крошечная модель GLACIER со случайными весами)."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import glft_eval  # noqa: E402
import prepare_kaggle_glft_data as pkd  # noqa: E402
import prepare_kaggle_glft_eval as pke  # noqa: E402
import prepare_kaggle_glft_score as pks  # noqa: E402
import prepare_kaggle_glft_train as pkt  # noqa: E402

from casmi.glft import runner  # noqa: E402
from test_glft_model import items_dir, tiny_hp  # noqa: E402


def _ckpt(path: pathlib.Path):
    torch.manual_seed(0)
    hp = tiny_hp()
    m = runner.build_model(hp)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hyper_parameters": hp, "state_dict": m.state_dict()}, path)
    return path


def _queries(mols):
    rows = []
    for i, m in enumerate(mols):
        for ce, orig in (([20.0], "20"), ([20.0, 40.0, 60.0], "20,40,60")):
            rows.append({"row_id": 100 + len(rows), "molecule_id": m, "spectrum_id": f"r{100 + len(rows)}",
                         "ms2_mzs": [31.0178, 41.0386, 43.0542, 57.0699], "ms2_normalized_intensities": [10, 30, 100, 40],
                         "precursor_mz": 75.0804, "adduct": "[M+H]+", "ionization_mode": "positive",
                         "instrument_type": "timsTOF", "collision_energy_ev": ce, "collision_energy_orig": orig,
                         "collision_energy_orig_units": "eV"})
    return pd.DataFrame(rows)


def _fake_input(tmp: pathlib.Path) -> pathlib.Path:
    inp = tmp / "input"
    (inp / "casmi-train-code").mkdir(parents=True)
    os.symlink(ROOT / "src" / "casmi", inp / "casmi-train-code" / "casmi")
    os.symlink(ROOT / "scripts", inp / "casmi-train-code" / "casmi_scripts")
    _ckpt(inp / "casmi26-glacier" / "x" / "ckpt" / "glacier.pt")
    b = inp / "casmi-train-bccore" / "art" / "bc" / "bc1"
    b.mkdir(parents=True)
    mols = [f"v{i}" for i in range(4)]
    c = pd.DataFrame([{"molecule_id": m, "cand_smiles": s, "set": "valid", "split": "sv", "fold": -1, "modes": "a,c"}
                      for m in mols for s in ("CCCCO", "CCOCC", "CC(C)CO")])
    c.to_parquet(b / "gl_cands.parquet", index=False)
    _queries(mols).to_parquet(b / "gl_queries.parquet", index=False)
    (b / "gl_inputs.json").write_text(json.dumps({"build_id": "b0"}))
    return inp


def _run(d: pathlib.Path, inp: pathlib.Path, tmp: pathlib.Path, cfg_patch: dict | None = None, timeout=900):
    src = (d / "run.py").read_text()
    if cfg_patch:
        src = src.replace("\nINPUT = ", f"\nCFG.update({cfg_patch!r})\nINPUT = ", 1)
        (d / "run.py").write_text(src)
    out, work = tmp / "out", tmp / "work"
    env = dict(os.environ, GLFT_INPUT=str(inp), GLFT_OUT=str(out), GLFT_WORK=str(work), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(d / "run.py")], env=env, capture_output=True, text=True, timeout=timeout)
    return r, out


def test_eval_and_data_kernel_folders(tmp_path):
    st = pke.stage("g0")
    d = pke.build("kratosyan", st, out=tmp_path)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == "kratosyan/casmi-glft-g0" and not meta["enable_gpu"]
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4pfeat", "kratosyan/casmi-train-evalbb",
                                      "kratosyan/casmi-train-bccore", "kartu72/casmi-train-bcsim0",
                                      "kartu72/casmi-train-bcsim1"]
    assert "kratosyan/casmi-msg-keys" in meta["dataset_sources"]
    run = (d / "run.py").read_text()
    assert "'--k0'" in run and "prepare_kaggle_bcsim.py" in run and "трека B" in run
    g5 = pke.stage("g5", ft_tag="F2", ft_kernels=["casmi-glft-score-valid-f2-0of2"])
    assert any(c[:2] == ["glft_eval.py", "merge"] for c in g5["cmds"])
    # G5: манифест данных (сверка исключённых сплитов, NP-OUT-LHO) и итог G0 (ветка GO-NP) — всегда
    ev5 = g5["cmds"][-1]
    assert ev5[:2] == ["glft_eval.py", "eval"] and "--manifest" in ev5 and "--k0-json" in ev5
    assert {"casmi-glft-data", "casmi-glft-g0"} <= set(g5["after"])
    m5 = pke.metadata("kratosyan", g5)
    assert {"kratosyan/casmi-glft-data", "kratosyan/casmi-glft-g0"} <= set(m5["kernel_sources"])
    g5n = pke.stage("g5", ft_tag="F2", ft_kernels=["x"], k0_kernel=None,
                    v2_kernels=["casmi-glft-score-v2-official-0of1"])
    assert "--k0-json" not in g5n["cmds"][-1] and g5n["after"].count("casmi-glft-data") == 1
    with pytest.raises(SystemExit):
        pke.stage("g5")
    with pytest.raises(SystemExit, match="не разбирается"):
        pke.stage("g0", extra="--bogus 1")
    ds = pkd.stage({"K1": "C6H14O"}, v2_a=10, v2_b=10)
    assert ds["after"] == ["base", "bccore"] and ds["products"] == ["glft/data"]
    assert "K1" in ds["cmds"][0][1] and ds["cmds"][1][:2] == ["glft_prep.py", "items"]


def test_score_kernel_valid_and_merge(tmp_path, monkeypatch):
    inp = _fake_input(tmp_path)
    [d] = pks.build("kratosyan", "valid", "T", "official", shards=1, out=tmp_path / "k", hours=0.5, chunk_mols=2,
                    bs=4)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and meta["kernel_sources"] == ["kratosyan/casmi-train-bccore"]
    assert pks.GLACIER_DS in meta["dataset_sources"] and pks.ICEBERG_DS not in meta["dataset_sources"]
    r, out = _run(d, inp, tmp_path, {"device": "cpu"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "GLFT SCORE OK" in r.stdout
    sh = pd.read_parquet(out / "art" / "bc" / "glft" / "T" / "gl_scores_0of1.parquet")
    assert len(sh) == 12 and set(sh["status"]) == {"ok"} and set(sh["build"]) == {"b0"}
    assert sh["gl"].between(0, 1).all() and set(sh["chunk"]) == {0, 1}
    # слияние для оценки G5: пары = пары валидации gl_cands, сборка — из meta.json bc
    art = tmp_path / "art"
    (art / "bc" / "bc1").mkdir(parents=True)
    (art / "bc" / "bc1" / "meta.json").write_text(json.dumps({"train": {"build_id": "b0"}}))
    pd.read_parquet(inp / "casmi-train-bccore" / "art" / "bc" / "bc1" / "gl_cands.parquet").to_parquet(
        art / "bc" / "bc1" / "gl_cands.parquet")
    (art / "bc" / "glft" / "T").mkdir(parents=True)
    shard = pathlib.Path("bc") / "glft" / "T" / "gl_scores_0of1.parquet"
    os.replace(out / "art" / shard, art / shard)
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    info = glft_eval.main(["merge", "--bc-tag", "bc1", "--src", "bc/glft/T", "--out", str(art / "bc" / "gl_T.parquet")])
    assert info["n_pairs"] == 12 and info["scored"] == 1.0
    # пары не те — ошибка
    bad = pd.read_parquet(art / "bc" / "glft" / "T" / "gl_scores_0of1.parquet").iloc[1:]
    bad.to_parquet(art / "bc" / "glft" / "T" / "gl_scores_0of1.parquet")
    with pytest.raises(ValueError, match="пары"):
        glft_eval.main(["merge", "--bc-tag", "bc1", "--src", "bc/glft/T", "--out", str(art / "x.parquet")])


def test_score_kernel_parity_against_own_scores(tmp_path):
    inp = _fake_input(tmp_path)
    # «официальные» шарды — скоры того же раннера на том же входе: паритет пути обязан пройти
    b = inp / "casmi-train-bccore" / "art" / "bc" / "bc1"
    c = pd.read_parquet(b / "gl_cands.parquet")
    items = runner.items_from_queries(c, pd.read_parquet(b / "gl_queries.parquet"))
    out = str(tmp_path / "ref.json")
    runner.run(items, str(inp / "casmi26-glacier" / "x" / "ckpt" / "glacier.pt"), out, device="cpu", bs=4,
               log=runner.Log(quiet=True))
    f = runner.scores_frame(json.load(open(out)), c)
    g = c.assign(gl=f["gl"].to_numpy(), status=f["status"].to_numpy())
    (inp / "k72" / "art" / "bc" / "gl").mkdir(parents=True)
    g.to_parquet(inp / "k72" / "art" / "bc" / "gl" / "gl_scores_0of1.parquet", index=False)
    [d] = pks.build("kratosyan", "parity", "official", "official", out=tmp_path / "k", hours=0.5, parity_n=3, bs=4)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert pks.ICEBERG_DS in meta["dataset_sources"] and "kartu72/casmi-train-bcsim0" in meta["kernel_sources"]
    r, outd = _run(d, inp, tmp_path, {"device": "cpu"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    res = json.loads((outd / "glft" / "parity" / "parity.json").read_text())
    assert res["n_mols"] == 3 and res["verdict"]["PARITY_PIPE"] == "PASS"
    assert res["cmp"]["ours_main-official"]["max"] < 1e-6
    assert res["verdict"]["PARITY_RUNNER"] is None and "site_error" in res          # нет casmi26-iceberg — без site


def test_train_kernel_end_to_end(tmp_path):
    inp = tmp_path / "input"
    (inp / "casmi-train-code").mkdir(parents=True)
    os.symlink(ROOT / "src" / "casmi", inp / "casmi-train-code" / "casmi")
    os.symlink(ROOT / "scripts", inp / "casmi-train-code" / "casmi_scripts")
    _ckpt(inp / "casmi26-glacier" / "x" / "ckpt" / "glacier.pt")
    data = inp / "casmi-glft-data" / "art" / "glft" / "data"
    data.parent.mkdir(parents=True)
    os.replace(items_dir(tmp_path), data)
    (data / "manifest.json").write_text("{}")
    v2 = pd.DataFrame([{"molecule_id": m, "split": sp, "cand_smiles": s, "cand_key": s, "label": int(i == 0),
                        "set": "valid", "fold": -1, "modes": "v2"}
                       for m, sp in (("a0", "V2-A"), ("a1", "V2-A"), ("b0", "V2-B"))
                       for i, s in enumerate(("CCCCO", "CCOCC", "CC(C)CO"))])
    v2.to_parquet(data / "v2_cands.parquet", index=False)
    _queries(["a0", "a1", "b0"]).to_parquet(data / "v2_queries.parquet", index=False)
    cfg_args = ["--reserve-min", "0", "--max-batches", "2", "--num-workers", "0", "--amp", "false", "--val-items", "6",
                "--bs", "6"]
    with pytest.raises(ValueError, match="не оставляет"):
        pkt.kernel_config("x", "dec", "AB", 1.0, 0.9)
    cfg = pkt.kernel_config("t", "dec", "AB", 0.5, 0.1, v2_n=2, train_args=cfg_args)
    d = tmp_path / "k"
    d.mkdir()
    (d / "run.py").write_text(pkt.kernel_source(cfg))
    r, out = _run(d, inp, tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    run = out / "glft" / "t"
    s = json.loads((run / "summary.json").read_text())
    assert s["step"] == 2 and (run / "export_best.pt").exists()
    v = json.loads((run / "v2mini.json").read_text())
    assert set(v["splits"]) == {"V2-A", "V2-B"} and v["splits"]["V2-A"]["n_eval"] == 2
    k1 = json.loads((run / "k1.json").read_text())
    assert k1["verdict"] in ("PASS", "KILL", "ONLY_F1", "INCOMPLETE") and "GLFT TRAIN DONE" in r.stdout
    # вторая сессия: резюме из выхода прошлой (вход кернела), новая рабочая папка — лучший экспорт, сводка и журнал
    # переносятся, счёт шагов продолжается
    prev = inp / "casmi-glft-train-t"
    prev.mkdir()
    os.replace(out / "glft", prev / "glft")
    r2, out2 = _run(d, inp, tmp_path / "s2", {"train_args": cfg_args[:2] + ["--max-batches", "3"] + cfg_args[4:]})
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    run2 = out2 / "glft" / "t"
    s2 = json.loads((run2 / "summary.json").read_text())
    assert s2["step"] == 3 and (run2 / "export_best.pt").exists() and "резюме из" in r2.stdout
    assert "резюме: шаг 2" in (run2 / "train.log").read_text()
    md = pkt.kernel_metadata("kartu72", "casmi-glft-train-t", "kartu72/casmi-glft-train-t", res_user="kratosyan")
    assert md["kernel_sources"] == ["kratosyan/casmi-glft-data", "kartu72/casmi-glft-train-t"]
    assert md["dataset_sources"][0] == "kratosyan/casmi-train-code" and md["id"] == "kartu72/casmi-glft-train-t"


def test_k1_verdict_rules():
    import glft_train
    s = {"items_per_s_wall": 40.0, "items_per_s_train": 60.0, "n_oom": 0, "step": 100, "amp_skip_share": 0.0,
         "frag_jaccard_best": 0.97, "d_cos_best": {"A": 0.002}}

    def v2(a, b):
        return {"splits": {"V2-A": {"cmp": {"delta": a}}, "V2-B": {"cmp": {"delta": b}}}}

    assert glft_train.k1_verdict(s, v2(0.02, 0.0))["verdict"] == "PASS"
    # сигнал — по порядку изомеров: V2-A ниже +0.01 или V2-B ниже −0.01 — KILL (косинус не спасает)
    assert glft_train.k1_verdict({**s, "d_cos_best": {"A": 0.05}}, v2(0.005, 0.0))["verdict"] == "KILL"
    k = glft_train.k1_verdict(s, v2(0.02, -0.02))
    assert k["verdict"] == "KILL" and any("V2-B" in r for r in k["reasons"])
    # ресурсы по стене (с ожиданием загрузчика), AMP-пропуски, дрейф фрагментов — ONLY_F1
    assert glft_train.k1_verdict({**s, "items_per_s_wall": 10.0}, v2(0.02, 0.0))["verdict"] == "ONLY_F1"
    assert glft_train.k1_verdict({**s, "amp_skip_share": 0.2}, v2(0.02, 0.0))["verdict"] == "ONLY_F1"
    k = glft_train.k1_verdict({**s, "frag_jaccard_best": 0.8}, v2(0.02, 0.0))
    assert k["verdict"] == "ONLY_F1" and any("Jaccard" in r for r in k["reasons"])
    assert glft_train.k1_verdict(s, None)["verdict"] == "INCOMPLETE"
    assert glft_train.k1_verdict({**s, "frag_jaccard_best": None}, v2(0.02, 0.0))["verdict"] == "INCOMPLETE"
    # старая сводка без items_per_s_wall — по items_per_s_train
    old = {k_: v for k_, v in s.items() if k_ != "items_per_s_wall"}
    assert glft_train.k1_verdict(old, v2(0.02, 0.0))["values"]["items_per_s_wall"] == 60.0
