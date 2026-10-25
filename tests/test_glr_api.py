"""Раннер GLACIER casmi.glr (core + api) по docs/glr-spec.md: CLI, порядок работы main() и статусы, цикл чанков, страж
SMILES, Predictor (дедупликация, батчи, OOM, fail-fast), загрузка модели (пин sha, weights_only, LinSAT), site колёс.

Модель — крошечный GLACIER со случайными весами на CPU (вендор через casmi.glft.msp, как в test_glft_model). main()
в этом процессе — с подменённым setup_env (вендор уже загружен); настоящий setup_env, который сам грузит вендор и
трогает sys.path / sys.modules, — только в подпроцессах.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from casmi.glft import msp  # noqa: E402

msp.load()
from ms_pred import common as ms_common  # noqa: E402
from ms_pred.glacier import dataset as gl_ds  # noqa: E402
from ms_pred.glacier import joint_model as jm  # noqa: E402

from casmi.glr import api, core  # noqa: E402
from casmi.glr import linsat as LS  # noqa: E402
from casmi.glr import pins  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C16_OUT = Path(os.environ.get("GLR_C16_OUT", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                              "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/c16_out"))
META_KEYS = ["model", "status", "n_mols", "n_mols_scored", "n_mols_covered", "n_cands", "n_scored", "errors",
             "rdkit", "torch", "device", "t_load", "n_pred", "n_pred_fail", "n_feat_fail", "t_pred", "n_bad_smiles",
             "pred_per_s", "bs_final", "seconds", "log_tail"]
OUR_KEYS = ["runner", "linsat", "ckpt_sha256", "numba", "llvmlite", "cpu_model", "torch_cpu_capability", "pl"]


# ---------------- крошечная модель и вход ----------------

def tiny_hp() -> dict:
    tp = gl_ds.TreeProcessor(pe_embed_k=4, root_encode="graphormer", embed_elem_group=False, multi_hop_max_dist=3)
    return dict(hidden_size=32, graphormer_layers=1, frag_decoder_layers=1, inten_decoder_layers=1,
                inten_encoder_layers=1, max_breakpoints=8, embed_adduct=True, embed_collision=True,
                embed_instrument=True, encode_forms=True, embed_elem_group=False, pe_embed_k=4, multi_hop_max_dist=3,
                node_feats=tp.get_node_feats(), edge_feats=tp.get_edge_feats(), num_bins=15000, upper_limit=1500,
                max_broken_bonds=6, inten_dropout=0.0, graphormer_dropout=0.0, frag_dropout=0.0)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Пакет с крошечным чекпойнтом <pkg>/ckpt/glacier.pt ({'hyper_parameters', 'state_dict'}, как у GLACIER)."""
    pkg = tmp_path_factory.mktemp("glr") / "pkg"
    (pkg / "ckpt").mkdir(parents=True)
    torch.manual_seed(0)
    hp = tiny_hp()
    model = jm.JointModel(**hp)
    ckpt = pkg / "ckpt" / "glacier.pt"
    torch.save({"hyper_parameters": dict(hp, _private="dropped"), "state_dict": model.state_dict()}, ckpt)
    return SimpleNamespace(pkg=pkg, ckpt=ckpt, sha=sha256(ckpt), hp=hp)


def spec(**kw) -> dict:
    sp = dict(mz=[45.0335, 27.0229, 29.0386, 31.0178, 47.0491], it=[1.0, 0.3, 0.2, 0.5, 0.05], prec=47.0491,
              adduct="[M+H]+", mode="positive", instrument="timsTOF", ce_ev=[20.0, 40.0, 60.0], ce_orig="20,40,60",
              ce_units="eV")
    sp.update(kw)
    return sp


def synthetic(bad=False) -> list:
    """3 молекулы: [M+H]+ (CE 20/40/60 → корзина 40) + непокрытый [M-H]-; только непокрытый [M+NH4]+ (mid — число);
    [M+H]+ с пустым ce_ev (корзина NaN → SUM_CE). OCC и CCO — один канонический ключ; повтор CCO в cands."""
    c1 = ["CCO", "OCC", "c1ccccc1O", "CCO", "CC(=O)Nc1ccc(O)cc1"] + (["C1CC"] if bad else [])
    return [dict(mid="m_pos", cands=c1, spectra=[spec(), spec(adduct="[M-H]-", mode="negative")]),
            dict(mid=5, cands=["CCN", "CCC"], spectra=[spec(adduct="[M+NH4]+")]),
            dict(mid="m_sum", cands=["CC(C)O", "OCCO"],
                 spectra=[spec(ce_ev=[], ce_orig="", prec=61.0648, mz=[43.0542, 61.0648, 45.0335],
                               it=[1.0, 0.5, 0.2])])]


@pytest.fixture
def inproc(monkeypatch):
    """main() в процессе pytest: setup_env подменён (вендор уже загружен casmi.glft.msp), глобальное состояние torch,
    вендора (linsat_layer) и окружения восстанавливается после теста."""
    import rdkit
    monkeypatch.setattr(api, "setup_env", lambda a, log: rdkit.__version__)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(jm, "linsat_layer", jm.linsat_layer)
    det, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    yield
    torch.use_deterministic_algorithms(det, warn_only=warn)
    torch.set_num_threads(threads)


def run_main(d: Path, tiny, mols=None, *extra, raw=None, sha=True, device=("--device", "cpu")):
    """main() на in.json в каталоге d → (код, out, meta, текст out.json)."""
    d.mkdir(parents=True, exist_ok=True)
    inp, out = d / "in.json", d / "out.json"
    inp.write_text(raw if raw is not None else json.dumps(mols))
    argv = [str(tiny.pkg), str(inp), str(out), "--site", "none", "--any-rdkit", "--quiet", *device,
            "--ckpt", str(tiny.ckpt)] + (["--ckpt-sha", tiny.sha] if sha else []) + list(extra)
    rc = api.main(argv)
    text = out.read_text() if out.exists() else None
    meta_p = Path(str(out) + ".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    return rc, (json.loads(text) if text is not None else None), meta, text


# ---------------- CLI ----------------

def test_parse_all_options(monkeypatch):
    monkeypatch.setenv("ICE_SITE", "/x/site")
    a = api.parse(["P", "I", "O", "--device", "cpu", "--budget", "12.5", "--site", "NONE", "--wheels", "W",
                   "--bs", "16", "--chunk-jobs", "7", "--threads", "3", "--memfrac", "0.5", "--nondeterministic",
                   "--any-rdkit", "--ckpt", "C", "--quiet", "--linsat", "lae", "--ckpt-sha", "abc"])
    assert (a.pkg, a.inp, a.out, a.device, a.budget, a.site, a.wheels, a.bs, a.chunk_jobs, a.threads, a.memfrac) == (
        "P", "I", "O", "cpu", 12.5, "NONE", "W", 16, 7, 3, 0.5)
    assert a.nondeterministic and a.any_rdkit and a.quiet and (a.ckpt, a.linsat, a.ckpt_sha) == ("C", "lae", "abc")
    d = api.parse(["P", "I", "O"])
    assert (d.device, d.budget, d.site, d.wheels, d.bs, d.chunk_jobs, d.threads, d.memfrac) == (
        "cuda", 0.0, "/x/site", None, 32, 3000, 0, 0.0)
    assert not (d.nondeterministic or d.any_rdkit or d.quiet) and d.ckpt is d.linsat is d.ckpt_sha is None
    monkeypatch.delenv("ICE_SITE")
    assert api.parse(["P", "I", "O"]).site == "/tmp/ice_site"   # умолчание читается при разборе, не при импорте


def test_parse_own_options_full_name_only(capsys):
    """Наши --linsat / --ckpt-sha — только полным именем: их префиксы не становятся сокращениями (у эталона --l и
    --ckpt- — ошибка разбора); сокращения опций эталона работают как у него."""
    a = api.parse(["P", "I", "O", "--dev", "cpu", "--linsat=lae", "--ckpt", "C", "--ckpt-sha", "abc", "--qui"])
    assert (a.device, a.linsat, a.ckpt, a.ckpt_sha, a.quiet) == ("cpu", "lae", "C", "abc", True)
    a = api.parse(["--linsat", "f64", "P", "--budget", "-1", "I", "O"])          # порядок и отрицательные числа
    assert (a.pkg, a.inp, a.out, a.budget, a.linsat) == ("P", "I", "O", -1.0, "f64")
    for bad in (["--l", "x"], ["--lin", "x"], ["--ckpt-", "x"], ["--ckpt-s", "x"], ["--c", "x"], ["--linsat"]):
        with pytest.raises(SystemExit) as e:
            api.parse(["P", "I", "O", *bad])
        assert e.value.code == 2, bad
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        api.parse(["-h"])
    assert e.value.code == 0 and "--linsat" in capsys.readouterr().out


def test_argparse_error_exits_2_without_files(tmp_path):
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as e:
        api.main([str(tmp_path), str(tmp_path / "in.json"), str(out), "--bs", "many"])
    assert e.value.code == 2 and not out.exists() and not Path(str(out) + ".meta.json").exists()


def test_api_import_is_torch_free():
    code = ("import sys; from casmi.glr import api; "
            "print(int('torch' in sys.modules), int('rdkit' in sys.modules), int('casmi.glr.msp' in sys.modules), "
            "api.DEFAULT_LINSAT, api.GLR_CKPT_SHA256, api.HAVE_NUMBA, "
            "api._CANON is sys.modules['casmi.glr.core']._CANON)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert r.stdout.split() == ["0", "0", "0", pins.DEFAULT_LINSAT, pins.GLR_CKPT_SHA256, "False", "True"]
    assert LS.DEFAULT_LINSAT == api.DEFAULT_LINSAT == "paper"
    assert api.GLR_CKPT_SHA256 == "9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12"


# ---------------- main: статусы ----------------

def test_main_ok_synthetic(tmp_path, tiny, inproc):
    rc, out, meta, text = run_main(tmp_path / "a", tiny, synthetic(), device=())   # --device по умолчанию cuda
    assert rc == 0 and meta["status"] == "ok", meta
    assert list(out) == ["m_pos", "5", "m_sum"]
    assert list(out["m_pos"]) == ["CCO", "OCC", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1"]
    assert out["5"] == {"CCN": None, "CCC": None}                     # непокрытая молекула: все null
    vals = [v for d in (out["m_pos"], out["m_sum"]) for v in d.values()]
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in vals), out
    assert out["m_pos"]["CCO"] == out["m_pos"]["OCC"]                 # один канонический ключ — одно предсказание
    assert text == json.dumps(json.loads(text)) and not text.endswith("\n")
    assert meta["errors"] == [] and meta["n_pred_fail"] == 0 and meta["n_feat_fail"] == 0
    assert (meta["n_mols"], meta["n_mols_covered"], meta["n_mols_scored"], meta["n_cands"], meta["n_scored"]) == (
        3, 2, 2, 8, 6)
    # ключи CE 40: CCO, фенол, парацетамол; SUM_CE: 2 кандидата × 20 / 40 / 60
    assert meta["n_pred"] == 9 and meta["n_bad_smiles"] == 0 and meta["bs_final"] == 32
    assert meta["device"] == ("cuda" if torch.cuda.is_available() else "cpu")
    assert list(meta) == META_KEYS[:19] + (["max_mem_gb"] if meta["device"].startswith("cuda") else []) + \
        META_KEYS[19:] + OUR_KEYS
    assert meta["model"] == "glacier" and meta["linsat"] == "paper" and meta["ckpt_sha256"] == tiny.sha
    assert any("chunk: 2 mols 10 jobs" in s for s in meta["log_tail"])    # задания — над исходными SMILES
    # повтор — побитно тот же out.json
    _, _, meta2, text2 = run_main(tmp_path / "b", tiny, synthetic())
    assert text2 == text and meta2["n_pred"] == 9


def test_main_bad_smiles_counted_and_reported(tmp_path, tiny, inproc):
    rc, out, meta, _ = run_main(tmp_path, tiny, synthetic(bad=True))
    assert rc == 0 and meta["status"] == "ok"
    assert list(out["m_pos"])[-1] == "C1CC" and out["m_pos"]["C1CC"] is None   # отклонённый SMILES — ключ с null
    assert meta["n_bad_smiles"] == 1 and meta["n_cands"] == 9 and meta["n_scored"] == 6
    assert len(meta["errors"]) == 1 and "C1CC" in meta["errors"][0]


def test_setup_env_failure_leaves_all_null(tmp_path, tiny, monkeypatch):
    """Настоящий setup_env: site без маркера и нет колёс → status error, out.json — all-null (запись 1)."""
    monkeypatch.delenv("GL_WHEELS", raising=False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(synthetic()))
    rc = api.main([str(pkg), str(inp), str(out), "--site", str(tmp_path / "bogus_site"), "--quiet"])
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert rc == 0 and meta["status"] == "error"
    assert json.loads(out.read_text()) == {str(m["mid"]): dict.fromkeys(m["cands"]) for m in synthetic()}
    assert list(meta) == META_KEYS[:8] + ["seconds", "log_tail"] + OUR_KEYS
    assert "no wheels" in meta["errors"][-1] and len(meta["errors"]) == 1


@pytest.mark.parametrize("raw", ["{not json", None, "{}", "5", '[{"mid": 1}, 7]'])
def test_bad_input(tmp_path, tiny, raw, monkeypatch):
    """Вход не открылся / не разобрался / не список словарей → out.json = {}, status bad_input, только ключи 1–8."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    if raw is not None:
        inp.write_text(raw)
    rc = api.main([str(tiny.pkg), str(inp), str(out), "--site", "none", "--quiet"])
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert rc == 0 and out.read_text() == "{}"
    assert list(meta) == META_KEYS[:8] and meta["status"] == "bad_input" and len(meta["errors"]) == 1
    assert all(meta[k] == 0 for k in META_KEYS[2:7]) and len(meta["errors"][0]) <= 500


def test_bad_input_write_failure_raises(tmp_path, tiny, monkeypatch):
    """bad_input и запись out / meta не удалась (каталога нет) → исключение наружу: в CLI код 1 с traceback, файлов
    нет (как у эталона)."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    out = tmp_path / "missing_dir" / "out.json"
    with pytest.raises(FileNotFoundError):
        api.main([str(tiny.pkg), str(tmp_path / "nope.json"), str(out), "--site", "none", "--quiet"])
    r = subprocess.run([sys.executable, "-m", "casmi.glr.api", str(tiny.pkg), str(tmp_path / "nope.json"), str(out),
                        "--site", "none", "--quiet"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 1 and "Traceback" in r.stderr and not out.parent.exists()


def test_budget_status(tmp_path, tiny, inproc):
    rc, out, meta, _ = run_main(tmp_path, tiny, synthetic(), "--budget", "1e-9")
    assert rc == 0 and meta["status"] == "budget"
    assert all(v is None for d in out.values() for v in d.values())
    assert meta["n_mols_scored"] == 0 and meta["n_scored"] == 0 and meta["n_pred"] == 0 and meta["errors"] == []
    assert "n_bad_smiles" in meta and "bs_final" in meta


def test_wrong_ckpt_sha_is_error(tmp_path, tiny, inproc):
    rc, out, meta, _ = run_main(tmp_path, tiny, synthetic(), sha=False)        # пин по умолчанию
    assert rc == 0 and meta["status"] == "error" and "sha256" in meta["errors"][-1]
    assert all(v is None for d in out.values() for v in d.values())
    assert meta["ckpt_sha256"] == tiny.sha and meta["linsat"] is None and "n_pred" not in meta


def test_unknown_linsat_is_error(tmp_path, tiny, inproc):
    rc, _, meta, _ = run_main(tmp_path, tiny, synthetic(), "--linsat", "no_such_variant")
    assert rc == 0 and meta["status"] == "error" and "no_such_variant" in meta["errors"][-1]
    rc, _, meta, _ = run_main(tmp_path / "lae", tiny, synthetic(), "--linsat", "lae")
    assert meta["status"] == "ok" and meta["linsat"] == "lae" and jm.linsat_layer is LS.VARIANTS["lae"]


def test_smiles_guard_main(tmp_path, tiny, inproc):
    mols = [dict(mid=f"g{i}", cands=[f"X{j}Q" for j in range(10 * i, 10 * i + 10)], spectra=[spec()]) for i in range(6)]
    rc, out, meta, _ = run_main(tmp_path, tiny, mols)
    assert rc == 0 and meta["status"] == "error" and "guard" in meta["errors"][-1]
    assert len(meta["errors"]) == 6 and all(e.startswith("smiles rejected") for e in meta["errors"][:5])
    assert all(v is None for d in out.values() for v in d.values())


def test_chunked_run_equals_single_chunk(tmp_path, tiny, inproc):
    """--chunk-jobs 5: несколько чанков (out.json перезаписывается после каждого); при --bs 1 состав батчей не зависит
    от чанков, поэтому скоры побитно равны прогону одним чанком."""
    mols = synthetic() + [dict(mid="m4", cands=["CCCO", "CCO"], spectra=[spec(ce_ev=[30.0], ce_orig="30")])]
    _, out1, meta1, text1 = run_main(tmp_path / "one", tiny, mols, "--bs", "1")
    _, out5, meta5, text5 = run_main(tmp_path / "five", tiny, mols, "--bs", "1", "--chunk-jobs", "5")
    assert meta1["status"] == meta5["status"] == "ok" and text1 == text5
    chunks1 = [s for s in meta1["log_tail"] if "chunk:" in s]
    chunks5 = [s for s in meta5["log_tail"] if "chunk:" in s]
    # m_pos: 4 задания (CCO и OCC — разные задания) < 5; m_sum: + 6 → 10 ≥ 5 → flush {m_pos, m_sum}; mid 5 без плана;
    # m4: 2 задания → flush остатка
    assert len(chunks1) == 1 and "chunk: 3 mols 12 jobs" in chunks1[0]
    assert len(chunks5) == 2 and "chunk: 2 mols 10 jobs" in chunks5[0] and "chunk: 1 mols 2 jobs" in chunks5[1]
    assert meta1["n_pred"] == meta5["n_pred"] == 11                     # + CCCO@30 и CCO@30


def test_weights_only_rejects_custom_class(tmp_path, tiny, inproc):
    marker = tmp_path / "unpickled.flag"
    evil = Payload.__new__(Payload)
    evil.marker = str(marker)
    ck = tmp_path / "evil.pt"
    sd = torch.load(tiny.ckpt, map_location="cpu", weights_only=True)
    torch.save(dict(sd, extra=evil), ck)
    with pytest.raises(Exception) as e:
        api.load_model(str(tiny.pkg), "cpu", lambda *a: None, ckpt=str(ck), expect_sha=sha256(ck))
    assert "weights_only" in str(e.value) or "Unsupported" in str(e.value)
    assert not marker.exists()
    rc, _, meta, _ = run_main(tmp_path / "run", tiny, synthetic(), "--ckpt", str(ck), "--ckpt-sha", sha256(ck))
    assert meta["status"] == "error" and not marker.exists()
    torch.load(ck, map_location="cpu", weights_only=False)       # без weights_only полезная нагрузка исполняется
    assert marker.exists()


class Payload:
    """Свой класс в pickle чекпойнта: при распаковке создаёт файл-метку."""

    def __init__(self, marker):
        self.marker = marker
        Path(marker).touch()

    def __reduce__(self):
        return Payload, (self.marker,)


# ---------------- загрузка модели ----------------

def test_load_model_contract(tiny, monkeypatch):
    monkeypatch.setattr(jm, "linsat_layer", jm.linsat_layer)
    lines = []
    journal = tiny.pkg / api.LOADS_NAME
    n0 = len(journal.read_text().splitlines()) if journal.exists() else 0
    m = api.load_model(str(tiny.pkg), "cpu", lines.append, expect_sha=tiny.sha)   # ckpt по умолчанию: <pkg>/ckpt
    assert isinstance(m, jm.JointModel) and not m.training and m._predict_prepared
    assert not any(p.requires_grad for p in m.parameters())
    assert "_private" not in m.hparams and m.hparams["hidden_size"] == 32
    assert jm.linsat_layer is LS.VARIANTS[api.DEFAULT_LINSAT]
    assert any("linsat=paper" in s and "params" in s for s in lines)
    rows = [json.loads(s) for s in journal.read_text().splitlines()]
    assert len(rows) == n0 + 1 and set(rows[-1]) == {"pid", "linsat", "ckpt_sha256", "numba", "cpu"}
    assert rows[-1]["pid"] == os.getpid() and rows[-1]["linsat"] == "paper" and rows[-1]["ckpt_sha256"] == tiny.sha
    api.load_model(str(tiny.pkg), "cpu", lines.append, linsat="f64", expect_sha=tiny.sha)
    assert jm.linsat_layer is LS.VARIANTS["f64"]
    with pytest.raises(RuntimeError, match="sha256"):
        api.load_model(str(tiny.pkg), "cpu", lines.append)
    with pytest.raises(KeyError):
        api.load_model(str(tiny.pkg), "cpu", lines.append, linsat="nope", expect_sha=tiny.sha)


def test_align_onehot_rules():
    t = lambda n: np.zeros((n, n))  # noqa: E731
    tabs = lambda: SimpleNamespace(instrument2onehot_pos={"Orbitrap": 0, "QTOF": 1, "IT-FT": 2, "Unknown": 3},  # noqa
                                   ion2onehot_pos={"[M+H]+": 0, "[M+Na]+": 1, "[M+NH4]+": 1})
    c = tabs()
    api.align_onehot(c, {"instrument_embedder": t(4), "adduct_embedder": t(2)})
    assert c.instrument2onehot_pos == {"Orbitrap": 0, "QTOF": 1, "IT-FT": 2, "Unknown": 3}
    tab = c.instrument2onehot_pos
    api.align_onehot(c, {"instrument_embedder": t(2)})
    assert c.instrument2onehot_pos is tab and tab == {"Orbitrap": 0, "QTOF": 1}   # на месте: видят все модули
    with pytest.raises(ValueError):
        api.align_onehot(tabs(), {"instrument_embedder": t(3)})
    with pytest.raises(ValueError):
        api.align_onehot(tabs(), {"adduct_embedder": t(3)})
    api.align_onehot(tabs(), {})


TWO_ROW = r"""
import json, sys, torch
from casmi.glft import msp
msp.load()
from ms_pred import common
from ms_pred.glacier import joint_model as jm
hp = json.loads(sys.argv[2])
for k in [k for k, v in common.instrument2onehot_pos.items() if v >= 2]:
    del common.instrument2onehot_pos[k]
torch.manual_seed(1)
m = jm.JointModel(**hp)
assert m.instrument_embedder.shape[0] == 2
torch.save({'hyper_parameters': hp, 'state_dict': m.state_dict()}, sys.argv[1])
"""


def test_two_row_instrument_checkpoint_end_to_end(tmp_path, tiny):
    """Чекпойнт с instrument_embedder из 2 строк (как у GLACIER MassSpecGym): в свежем процессе load_model обрезает
    таблицу вендора до {Orbitrap, QTOF} до создания модели, строгая загрузка проходит. Настоящий setup_env,
    --site none."""
    ck = tmp_path / "two.pt"
    subprocess.run([sys.executable, "-c", TWO_ROW, str(ck), json.dumps(tiny.hp)], cwd=ROOT, check=True,
                   capture_output=True)
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(synthetic()))
    r = subprocess.run([sys.executable, "-m", "casmi.glr.api", str(tiny.pkg), str(inp), str(out), "--site", "none",
                        "--any-rdkit", "--quiet", "--ckpt", str(ck), "--ckpt-sha", sha256(ck)],
                       cwd=ROOT, capture_output=True, text=True)
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert r.returncode == 0 and meta["status"] == "ok", (meta, r.stdout[-2000:])
    assert meta["device"] == "cpu" and meta["n_scored"] == 6 and meta["errors"] == []


def test_cli_subprocess_matches_inprocess(tmp_path, tiny, inproc):
    """python -m casmi.glr.api с настоящим setup_env (--site none, вендор грузит glr/msp.py) → тот же out.json.
    Число потоков torch — одно и то же (--threads): от него зависят младшие биты на CPU, а другие тесты процесса pytest
    его меняют."""
    _, _, _, text = run_main(tmp_path / "in_proc", tiny, synthetic(), "--threads", "2")
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(synthetic()))
    r = subprocess.run([sys.executable, "-m", "casmi.glr.api", str(tiny.pkg), str(inp), str(out), "--site", "none",
                        "--any-rdkit", "--device", "cpu", "--threads", "2", "--ckpt-sha", tiny.sha], cwd=ROOT,
                       capture_output=True, text=True)
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert r.returncode == 0 and meta["status"] == "ok", r.stderr[-2000:]
    assert out.read_text() == text
    assert "[glr" in r.stderr and any("GLACIER loaded" in s for s in meta["log_tail"])


# ---------------- site колёс ----------------

def ns(tmp_path, **kw):
    d = dict(pkg=str(tmp_path / "pkg"), site=str(tmp_path / "site"), wheels=None, any_rdkit=True)
    d.update(kw)
    return argparse.Namespace(**d)


@pytest.fixture
def wheels(tmp_path):
    w = tmp_path / "wheels"
    w.mkdir()
    for n in ("b_pkg-1.0-py3-none-any.whl", "a_pkg-2.0-py3-none-any.whl.ice", "notes.txt"):
        (w / n).write_bytes(b"wheel")
    return w, "a_pkg-2.0-py3-none-any.whl.ice\nb_pkg-1.0-py3-none-any.whl"


@pytest.fixture
def pip(monkeypatch):
    """subprocess.run раннера подменён: вызовы pip записываются (команда, каталог .wheels в момент вызова, опции)."""
    st = SimpleNamespace(calls=[], rc=0)

    def fake_run(cmd, **kw):
        staged = sorted(os.listdir(os.path.join(cmd[cmd.index("--target") + 1], ".wheels")))
        st.calls.append((cmd, staged, kw))
        return SimpleNamespace(returncode=st.rc, stdout="pip output")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    monkeypatch.delenv("GL_WHEELS", raising=False)
    return st


def test_site_marker_equal_skips_pip(tmp_path, wheels, pip):
    w, want = wheels
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text(want)
    api.install_site(ns(tmp_path, wheels=str(w)), str(site), lambda *a: None)
    assert pip.calls == [] and (site / ".ice_site_ok").read_text() == want


def test_site_marker_mismatch_installs(tmp_path, wheels, pip):
    w, want = wheels
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text(want + "\n")                  # лишний перевод строки — уже не совпадение
    api.install_site(ns(tmp_path, wheels=str(w)), str(site), lambda *a: None)
    (cmd, staged, kw), = pip.calls
    assert cmd[:11] == [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
                        "--disable-pip-version-check", "--upgrade", "--target", str(site)]
    assert [os.path.basename(x) for x in cmd[11:]] == staged == ["a_pkg-2.0-py3-none-any.whl",
                                                                  "b_pkg-1.0-py3-none-any.whl"]
    assert kw["stderr"] == subprocess.STDOUT and kw["stdout"] == subprocess.PIPE
    assert not (site / ".wheels").exists() and (site / ".ice_site_ok").read_text() == want


def test_site_pip_failure_and_no_wheels(tmp_path, wheels, pip):
    w, _ = wheels
    site = tmp_path / "site"
    pip.rc = 1
    with pytest.raises(RuntimeError, match="pip install"):
        api.install_site(ns(tmp_path, wheels=str(w)), str(site), lambda *a: None)
    assert len(pip.calls) == 1 and not (site / ".ice_site_ok").exists()
    pip.calls.clear()
    with pytest.raises(RuntimeError, match="no wheels"):               # нет колёс и нет маркера
        api.install_site(ns(tmp_path), str(site), lambda *a: None)
    (site / ".ice_site_ok").write_text("anything")                     # нет колёс, маркер есть — без проверки
    api.install_site(ns(tmp_path), str(site), lambda *a: None)
    assert pip.calls == []


def test_find_wheels_order(tmp_path, wheels, monkeypatch):
    w, _ = wheels
    monkeypatch.delenv("GL_WHEELS", raising=False)
    pkg_w = tmp_path / "pkg" / "wheels"
    pkg_w.mkdir(parents=True)
    assert api.find_wheels(ns(tmp_path)) is None                        # пустой каталог пропускается
    (pkg_w / "x-1-py3-none-any.whl").write_bytes(b"")
    monkeypatch.setenv("GL_WHEELS", str(w))
    assert api.find_wheels(ns(tmp_path)) == str(pkg_w)
    assert api.find_wheels(ns(tmp_path, wheels=str(w))) == str(w)
    (pkg_w / "x-1-py3-none-any.whl").unlink()
    assert api.find_wheels(ns(tmp_path, wheels=str(tmp_path / "missing"))) == str(w)


SETUP_SITE = r"""
import argparse, json, os, sys
from casmi.glr import api
site = sys.argv[1]
sys.path += [site, site]                                     # прежние вхождения site убираются
try:
    api.setup_env(argparse.Namespace(pkg=sys.argv[2], site=site, wheels=None, any_rdkit=False), lambda *x: None)
    strict = 'passed'
except RuntimeError as e:
    strict = str(e)
count, first = sys.path.count(site), sys.path.index(site) < sys.path.index(sys.modules['rdkit'].__path__[0][:-6])
v = api.setup_env(argparse.Namespace(pkg=sys.argv[2], site='None', wheels=None, any_rdkit=True), lambda *x: None)
print(json.dumps(dict(strict=strict, v=v, count=count, first=first, vendor=sys.modules['ms_pred'].__file__)))
"""


def test_setup_env_site_on_sys_path(tmp_path, monkeypatch):
    """Настоящий setup_env в подпроцессе: site с маркером без колёс переиспользуется, стоит в sys.path один раз и раньше
    каталога, откуда пришёл RDKit; без any_rdkit RDKit не 2025.03 — исключение; site 'None' — текущее окружение."""
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text("x.whl")
    env = {k: v for k, v in os.environ.items() if k != "GL_WHEELS"}
    r = subprocess.run([sys.executable, "-c", SETUP_SITE, str(site), str(tmp_path / "pkg")], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    import rdkit
    assert got["v"] == rdkit.__version__ and got["count"] == 1 and got["first"]
    assert ("passed" if rdkit.__version__.startswith("2025.03") else "2025.03") in got["strict"]
    assert got["vendor"].startswith(str(ROOT / "src" / "casmi" / "glft" / "vendor"))


def test_setup_env_site_none_value_is_error():
    """site=None (не строка) — исключение до любых действий с окружением, в main это status error (как у эталона);
    строка 'none' в любом регистре — текущее окружение."""
    with pytest.raises(AttributeError):
        api.setup_env(argparse.Namespace(pkg=".", site=None, wheels=None, any_rdkit=True), lambda *a: None)
    assert api._site_dir("None") is None and api._site_dir("NONE") is None
    assert api._site_dir("x") == os.path.abspath("x")


SETUP_MODULES = r"""
import argparse, json, sys
pre = sys.argv[1] == 'pre'
if pre:                                       # модули уже загружены до setup_env: rdkit, вендор и замены msp
    import rdkit.Chem
    from casmi.glr import msp
    msp.load()
    before = {k: id(sys.modules[k]) for k in ('rdkit', 'rdkit.Chem', 'ms_pred', 'LinSATNet', 'dgl', 'torch_scatter')}
from casmi.glr import api
lines = []
v = api.setup_env(argparse.Namespace(pkg='.', site='none', wheels=None, any_rdkit=True), lines.append)
import ms_pred.common as common
pu = sys.modules['ms_pred.common.plot_utils']
res = dict(v=v, lines=lines,
           heavy=sorted(k for k in ('matplotlib', 'seaborn', 'rdkit.Chem.Draw', 'ray', 'yaml', 'cairosvg')
                        if k in sys.modules),
           placeholders=sorted(k for k, m in sys.modules.items()
                               if getattr(m, '__dict__', {}).get('__casmi_placeholder__')),
           plot=[common.plot_ms(1, 2, ax=None), common.plot_compare_ms(), common.plot_mol_as_vector(None),
                 getattr(pu, '__file__', None)],
           vendor=sys.modules['ms_pred'].__file__, linsat=sys.modules['LinSATNet'].__file__,
           reloaded=None if not pre else sorted(k for k, i in before.items() if id(sys.modules.get(k)) != i))
print(json.dumps(res))
"""


@pytest.mark.parametrize("mode", ["fresh", "pre"])
def test_setup_env_inference_modules_and_reload(mode):
    """Настоящий setup_env в подпроцессе (--site none): модули графиков и тюнинга ms-pred — пустые (plot_* — пустышки),
    matplotlib / seaborn / rdkit.Chem.Draw / ray / yaml не импортируются; строка про заглушки в логе есть всегда.
    Уже загруженные rdkit, ms_pred, LinSATNet, dgl, torch_scatter выгружаются и грузятся заново и без site."""
    r = subprocess.run([sys.executable, "-c", SETUP_MODULES, mode], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    import rdkit
    vendor = str(ROOT / "src" / "casmi" / "glft" / "vendor")
    assert got["v"] == rdkit.__version__ and got["vendor"].startswith(vendor) and got["linsat"].startswith(vendor)
    assert got["placeholders"] == ["ms_pred.common.plot_utils", "ms_pred.nn_utils.base_hyperopt",
                                   "ms_pred.nn_utils.tune_utils"]
    assert got["plot"] == [None, None, None, None]
    assert any(s.startswith("stubbed (absent) modules:") for s in got["lines"]), got["lines"]
    if mode == "fresh":
        assert got["heavy"] == []
    else:
        assert got["reloaded"] == ["LinSATNet", "dgl", "ms_pred", "rdkit", "rdkit.Chem", "torch_scatter"]


# ---------------- SMILES ----------------

def test_smiles_ok_table(monkeypatch):
    assert core.smiles_ok("OCC") == (True, "") and core._CANON["OCC"] == ("CCO", 3, "")
    assert core.smiles_ok("c1ccccc1O")[0] and core._CANON["c1ccccc1O"][1] == 7
    for bad, why in (("", "empty"), (None, "empty"), (5, "empty"), ("C1CC", "parse"), ("C[Hg]C", "element"),
                     ("C" * 101, "size"), ("[U]" + "C" * 101, "size")):
        ok, reason = core.smiles_ok(bad)
        assert not ok and reason.startswith(why), (bad, reason)
        assert core._CANON[bad][:2] == (None, 0)
    assert core.smiles_ok("[2H]C([2H])([2H])O")[0]                    # изотопы H — допустимый элемент
    monkeypatch.setattr(core, "canon", lambda s: (_ for _ in ()).throw(ValueError("boom")))
    ok, reason = core.smiles_ok("CCCCN")
    assert not ok and reason.startswith("exception") and "boom" in reason and len(reason) <= 200
    assert core.smiles_ok("OCC") == (True, "")                         # из _CANON, канонизация не вызывается


def test_smiles_ok_reason_when_vendor_elements_unavailable(monkeypatch):
    """Таблица элементов вендора не импортируется → исключение уходит из канонизации в smiles_ok: причина «исключение»,
    а не «элемент» (как у эталона); SMILES отклонён."""
    def broken():
        raise ImportError("No module named 'ms_pred.common.chem_utils'")
    monkeypatch.setattr(core, "_valid_atoms", broken)
    with pytest.raises(ImportError):
        core.canon("CCO")
    smi = "OCCCCCCCCCCCN"
    assert smi not in core._CANON
    ok, reason = core.smiles_ok(smi)
    assert not ok and reason.startswith("exception") and "chem_utils" in reason
    assert core._CANON[smi][:2] == (None, 0)
    del core._CANON[smi]


def test_canon_is_default_rdkit_canonical():
    from rdkit import Chem
    for s in ("OCC", "C(=O)(O)c1ccccc1", "[H]OC([H])([H])C", "F/C=C/F"):
        assert core.canon(s) == Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(s)))
    assert core.canon("C" * 100) == "C" * 100 and core.canon("C" * 101) is None


# ---------------- план, задания, скор ----------------

def test_molecule_plan_and_jobs():
    sps = [spec(), spec(adduct="[M+Na]+", mode=1, instrument="Orbitrap Exploris", ce_ev=None, ce_units=None, ce=None),
           spec(mode="negative"), spec(adduct="[M+NH4]+")]
    plan = core.molecule_plan(sps)
    assert [e[2:] for e in plan][0] == ("[M+H]+", "QTOF", 40.0)
    assert plan[1][2:4] == ("[M+Na]+", "Orbitrap") and math.isnan(plan[1][4]) and len(plan) == 2
    assert plan[0][0].dtype == np.float64 and plan[0][1].dtype == np.float64
    jobs = core.molecule_jobs(plan, ["A", "B"])
    assert jobs == {(c, "[M+H]+", "QTOF", 40.0) for c in "AB"} | {(c, "[M+Na]+", "Orbitrap", ce) for c in "AB"
                                                                 for ce in (20.0, 40.0, 60.0)}
    shared = core.molecule_jobs([plan[0], plan[0][:4] + (math.nan,)], ["A"])    # корзина 40 и NaN — общее задание 40
    assert shared == {("A", "[M+H]+", "QTOF", ce) for ce in (20.0, 40.0, 60.0)}
    assert core.molecule_plan(None) == [] and core.molecule_jobs([], ["A"]) == set()
    with pytest.raises(Exception):
        core.molecule_plan([spec(), spec(ce_ev=40.0)])                 # скалярный ce_ev — ошибка всего плана
    errors = []
    plans = core.build_plans([dict(mid=1, spectra=[spec(prec=None)]), dict(mid="a", spectra=[spec()]),
                              dict(mid="a", spectra=[]), dict(spectra=[spec()])], errors)
    assert list(plans) == ["1", "a", "None"] and plans["1"] == [] and plans["a"] == [] and len(plans["None"]) == 1
    assert len(errors) == 1 and errors[0].startswith("1:")


def _pred(mz, it):
    return np.asarray(mz, np.float64), np.asarray(it, np.float64)


def test_score_molecule_semantics():
    from casmi.glr import peaks
    q1 = core.prep_spectrum(spec())
    q2 = core.prep_spectrum(spec(mz=[45.0335, 29.0386], it=[1.0, 1.0]))
    plan = [q1 + ("[M+H]+", "QTOF", 40.0), q2 + ("[M+H]+", "QTOF", math.nan), (np.empty(0), np.empty(0), "[M+H]+",
                                                                             "QTOF", 20.0)]
    p = {ce: _pred([29.0386, 45.0335 + ce / 1000], [0.5, 1.0]) for ce in (20.0, 40.0, 60.0)}
    cache = {("A", "[M+H]+", "QTOF", ce): v for ce, v in p.items()}
    cache.update({("B", "[M+H]+", "QTOF", 40.0): p[40.0], ("B", "[M+H]+", "QTOF", 20.0): p[20.0]})

    def sim(q, pr):
        pm, pp = core.prep_query(pr[0], pr[1], peaks.FLOOR, peaks.TOPK, peaks.POWER, peaks.ENTW)
        return float(core.entropy_sim(q[0], q[1], pm, pp, peaks.TOL, peaks.PPM))

    sc = core.score_molecule(plan, ["A", "B", "C"], cache)
    assert list(sc) == ["A", "B", "C"] and sc["C"] is None
    merged = core.merge([p[20.0], p[40.0], p[60.0]])
    assert sc["A"] == float(np.mean([sim(q1, p[40.0]), sim(q2, merged), 0.0]))   # пустой запрос — 0.0 в среднем
    assert sc["B"] == float(np.mean([sim(q1, p[40.0]), 0.0]))          # SUM_CE без 60 → спектр пропущен
    assert type(sc["A"]) is float


# ---------------- цикл чанков ----------------

class RecPred:
    """Предиктор-заглушка: записывает чанки (множества заданий), stop_at-й вызов возвращает False (бюджет)."""

    def __init__(self, stop_at=None):
        self.cache, self.calls, self.stop_at = {}, [], stop_at

    def predict(self, jobs, deadline):
        self.calls.append(set(jobs))
        if self.stop_at is not None and len(self.calls) >= self.stop_at:
            return False
        for j in jobs:
            self.cache.setdefault(j, _pred([100.0], [1.0]))
        return True


QUERY = (np.array([100.0]), np.array([1.0]), "[M+H]+", "QTOF", 40.0)


def chunk_input():
    """Пример §2.13 при chunk_jobs = 5: B делит с A два задания; D повторяет задания A (в порог идут и они)."""
    mols = [dict(mid="A", cands=["a1", "a2", "a3"]), dict(mid="B", cands=["a1", "a2", "b1"]),
            dict(mid="E", cands=["e1"]), dict(mid="F", cands=["bad1", "bad2"]), dict(mid="C", cands=["c1"]),
            dict(mid="D", cands=["a1", "a2", "a3", "d1", "d2", "d1"]), dict(mid="G", cands=["g1", "bad1"])]
    plans = {m["mid"]: ([] if m["mid"] == "E" else [QUERY]) for m in mols}
    out = {m["mid"]: dict.fromkeys(m["cands"]) for m in mols}
    meta = dict(n_mols_scored=0, n_scored=0, errors=[], n_mols_covered=6)
    return mols, plans, out, meta


def fake_check(seen):
    def check(c):
        seen.append(c)
        return (not c.startswith("bad"), "bad" if c.startswith("bad") else "")
    return check


def test_chunk_rule_boundaries():
    mols, plans, out, meta = chunk_input()
    pred, seen, saves = RecPred(), [], []
    finished, n_bad = core.score_all(mols, plans, pred, out, meta, chunk_jobs=5, deadline=math.inf,
                                     save=lambda: saves.append(1), check=fake_check(seen))
    assert finished and n_bad == 2
    assert [len(c) for c in pred.calls] == [5, 5, 1]                   # {A, B, C}, {D}, {G}
    assert {j[0] for j in pred.calls[0]} == {"a1", "a2", "a3", "b1", "c1"}
    assert {j[0] for j in pred.calls[1]} == {"a1", "a2", "a3", "d1", "d2"} and {j[0] for j in pred.calls[2]} == {"g1"}
    assert "e1" not in seen and seen.count("a1") == 1 and seen.count("bad1") == 1   # E без плана не проверяется
    assert len(saves) == 3 and meta["n_mols_scored"] == 5 and meta["n_scored"] == 3 + 3 + 1 + 5 + 1
    assert out["F"] == {"bad1": None, "bad2": None} and out["E"] == {"e1": None}
    assert out["G"] == {"g1": 1.0, "bad1": None} and meta["errors"] == [
        "smiles rejected (bad): bad1", "smiles rejected (bad): bad2"]


def test_budget_keeps_finished_chunks():
    mols, plans, out, meta = chunk_input()
    pred, saves, lines = RecPred(stop_at=2), [], []
    finished, _ = core.score_all(mols, plans, pred, out, meta, chunk_jobs=5, deadline=math.inf,
                                 save=lambda: saves.append(1), log=lambda *a: lines.append(" ".join(map(str, a))),
                                 check=fake_check([]))
    assert not finished and len(pred.calls) == 2 and len(saves) == 1   # G не запускается
    assert len(lines) == 1 and lines[0].startswith("chunk: 3 mols")     # остановка по дедлайну строки не даёт
    assert out["A"]["a1"] == 1.0 and out["C"]["c1"] == 1.0 and all(v is None for v in out["D"].values())
    assert out["G"]["g1"] is None and meta["n_mols_scored"] == 3


def test_score_exception_only_that_molecule(monkeypatch):
    mols, plans, out, meta = chunk_input()
    real = core.score_molecule

    def flaky(plan, cands, cache):
        if "b1" in cands:
            raise ValueError("scoring failed")
        return real(plan, cands, cache)

    monkeypatch.setattr(core, "score_molecule", flaky)
    finished, _ = core.score_all(mols, plans, RecPred(), out, meta, chunk_jobs=5, deadline=math.inf,
                                 check=fake_check([]))
    assert finished and meta["n_mols_scored"] == 4 and out["B"]["b1"] is None and out["A"]["a1"] == 1.0
    assert sum("scoring failed" in e for e in meta["errors"]) == 1


def test_smiles_guard_and_unique_counting():
    def mols_of(cands_lists):
        mols = [dict(mid=str(i), cands=c) for i, c in enumerate(cands_lists)]
        return mols, {m["mid"]: [QUERY] for m in mols}, {m["mid"]: dict.fromkeys(m["cands"]) for m in mols}

    meta = dict(n_mols_scored=0, n_scored=0, errors=[])
    mols, plans, out = mols_of([[f"bad{i}" for i in range(30)], [f"bad{i}" for i in range(20, 50)]])
    with pytest.raises(RuntimeError, match="guard"):
        core.score_all(mols, plans, RecPred(), out, meta, chunk_jobs=10 ** 6, deadline=math.inf, check=fake_check([]))
    assert len(meta["errors"]) == 5
    meta = dict(n_mols_scored=0, n_scored=0, errors=[])
    mols, plans, out = mols_of([["ok"] + [f"bad{i}" for i in range(30)], [f"bad{i}" for i in range(60)]])
    finished, n_bad = core.score_all(mols, plans, RecPred(), out, meta, chunk_jobs=10 ** 6, deadline=math.inf,
                                     check=fake_check([]))
    assert finished and n_bad == 60 and meta["n_scored"] == 1          # уникальные: bad0..bad59
    assert len(meta["errors"]) == 5


# ---------------- Predictor ----------------

class FakeModel:
    """Модель-заглушка с интерфейсом GLACIER для Predictor: два пика на элемент, запись размеров батчей."""
    pe_embed_k, embed_elem_group, multi_hop_max_dist = 4, False, 3

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def predict_inten_frag_batch(self, batch):
        n = len(batch["smis"])
        self.calls.append(n)
        if self.fail is not None and self.fail(n):
            raise self.fail(n)
        ce = batch["collision_engs"]
        return {"spec": [torch.tensor([[50.0, 0.5], [100.0 + float(ce[i]), 1.0]], dtype=torch.float64)
                         for i in range(n)]}


def accept(*smis):
    for s in smis:
        assert core.smiles_ok(s)[0], s


def test_predictor_dedup_and_rejected():
    accept("CCO", "OCC")
    p = core.Predictor(FakeModel(), "cpu", 32, lambda *a: None)
    jobs = {("CCO", "[M+H]+", "QTOF", 40.0), ("OCC", "[M+H]+", "QTOF", 40.0), ("C1CC", "[M+H]+", "QTOF", 40.0),
            ("never_checked", "[M+H]+", "QTOF", 40.0), ("CCO", "[M+H]+", "QTOF", 20.0)}
    core.smiles_ok("C1CC")
    assert p.predict(jobs, math.inf) is True
    assert p.n_pred == 2 and p.n_fail == 0 and p.n_feat_fail == 0 and p.model.calls == [2]
    assert p.cache[("C1CC", "[M+H]+", "QTOF", 40.0)] is None
    assert p.cache[("never_checked", "[M+H]+", "QTOF", 40.0)] is None
    a, b = p.cache[("CCO", "[M+H]+", "QTOF", 40.0)], p.cache[("OCC", "[M+H]+", "QTOF", 40.0)]
    assert a is b and a[0].dtype == np.float64 and list(a[0]) == [50.0, 140.0] and list(a[1]) == [0.5, 1.0]
    assert p.predict(jobs, 0.0) is True and p.model.calls == [2]       # всё в кэше: дедлайн не проверяется
    assert p.predict({("OCC", "[M+H]+", "QTOF", 60.0)}, 0.0) is False and p.n_pred == 2
    p.predict({("OCC", "[M+Na]+", "Orbitrap", 60.0), ("CCO", "[M+Foo]+", "QTOF", 60.0)}, math.inf)
    assert p.n_feat_fail == 1 and p.n_fail == 1 and p.n_pred == 4      # неизвестный аддукт: сбой фичеризации
    assert p.cache[("CCO", "[M+Foo]+", "QTOF", 60.0)] is None


def test_batch_size_table():
    table = {32: [32, 30, 25, 20, 15, 14, 10, 8, 6, 5], 16: [16, 15, 12, 10, 7, 7, 5, 4, 3, 2],
             8: [8, 7, 6, 5, 3, 3, 2, 2, 1, 1], 4: [4, 3, 3, 2, 1, 1, 1, 1, 1, 1]}
    for B, row in table.items():
        assert [core.batch_size(B, L) for L in (40, 41, 45, 50, 57, 60, 70, 80, 90, 100)] == row
        assert core.batch_size(B, 0) == core.batch_size(B, 1) == B


def test_predictor_atom_budget_window():
    small = ["CCO", "CCN", "CCC", "CCCl", "OCCO", "CC(C)O"]
    big = "C" * 45
    accept(*small, big)
    jobs = {(s, "[M+H]+", "QTOF", ce) for s in small for ce in (10.0, 20.0, 30.0, 40.0, 50.0)}
    jobs |= {(big, "[M+H]+", "QTOF", ce) for ce in (10.0, 20.0, 30.0, 40.0, 50.0)}
    p = core.Predictor(FakeModel(), "cpu", 32, lambda *a: None)
    assert p.predict(jobs, math.inf)
    # ключи по (heavy, …): 30 малых, затем 5 по 45 атомов; окно [0, 32) захватывает 2 больших → L = 45 → b = 25
    assert p.model.calls == [25, 10] and p.n_pred == 35


def test_predictor_oom_split_and_bs():
    smis = ["CCO", "CCN", "CCC", "CCCl", "OCCO"]
    accept(*smis)
    oom = lambda n: RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB") if n > 4 else None  # noqa: E731
    p = core.Predictor(FakeModel(fail=oom), "cpu", 32, lambda *a: None)
    assert p.predict({(s, "[M+H]+", "QTOF", ce) for s in smis for ce in (20.0, 40.0)}, math.inf)
    assert p.model.calls == [10, 2, 2, 2, 2, 2] and p.bs == 5 and p.n_pred == 10 and p.n_fail == 0
    assert p.predict({(s, "[M+H]+", "QTOF", 60.0) for s in smis}, math.inf)
    assert p.model.calls[6:] == [5, 1, 1, 1, 1, 1] and p.bs == 4      # окно уже по bs = 5; OOM → bs = 4
    other = lambda n: ValueError("shape mismatch") if n > 1 else None  # noqa: E731
    q = core.Predictor(FakeModel(fail=other), "cpu", 32, lambda *a: None)
    assert q.predict({(s, "[M+Na]+", "QTOF", 20.0) for s in smis}, math.inf)
    assert q.bs == 32 and q.model.calls == [5, 1, 1, 1, 1, 1] and q.n_fail == 0   # не OOM: bs не меняется


def test_predictor_fail_fast():
    smis = [f"C{'C' * i}O" for i in range(70)]
    accept(*smis)
    p = core.Predictor(FakeModel(fail=lambda n: RuntimeError("model broke")), "cpu", 32, lambda *a: None)
    with pytest.raises(RuntimeError, match="fail-fast"):
        p.predict({(s, "[M+H]+", "QTOF", 40.0) for s in smis}, math.inf)
    assert p.n_pred == p.n_fail == 64
    q = core.Predictor(FakeModel(fail=lambda n: RuntimeError("model broke")), "cpu", 32, lambda *a: None)
    assert q.predict({(s, "[M+H]+", "QTOF", 40.0) for s in smis[:63]}, math.inf)    # 63 < 64: без исключения
    assert q.n_fail == 63


def test_predictor_t_pred_is_batch_loop_only(monkeypatch):
    """t_pred — только цикл батчей, от первой проверки дедлайна до конца: распределение заданий по ключам и сортировка
    не входят; нечего предсказывать — t_pred не растёт; остановка по дедлайну — время до неё."""
    accept("CCO", "CCN")
    clock = [1000.0]
    monkeypatch.setattr(core, "time", SimpleNamespace(time=lambda: clock[0]))
    p = core.Predictor(FakeModel(), "cpu", 32, lambda *a: None)
    assign, run = p._assign, p._run

    def slow_assign(jobs):
        clock[0] += 100.0
        return assign(jobs)

    def slow_run(keys):
        clock[0] += 2.5
        return run(keys)

    p._assign, p._run = slow_assign, slow_run
    jobs = {("CCO", "[M+H]+", "QTOF", 40.0), ("CCN", "[M+H]+", "QTOF", 40.0)}
    assert p.predict(jobs, math.inf) and p.t_pred == 2.5 and p.n_pred == 2
    assert p.predict(jobs, math.inf) and p.t_pred == 2.5                       # всё в кэше
    assert p.predict({("CCO", "[M+H]+", "QTOF", 20.0)}, 0.0) is False and p.t_pred == 2.5


def test_predictor_logs_failures():
    """В лог — строка на каждый сбой батча (число ключей, repr исключения) и на первые пять сбоев фичеризации."""
    smis = ["CCO", "CCN", "CCC", "CCCl", "OCCO"]
    accept(*smis)
    lines = []
    log = lambda *a: lines.append(" ".join(map(str, a)))  # noqa: E731
    q = core.Predictor(FakeModel(fail=lambda n: ValueError("shape mismatch") if n > 1 else None), "cpu", 32, log)
    assert q.predict({(s, "[M+Na]+", "QTOF", 20.0) for s in smis}, math.inf)
    fails = [s for s in lines if "failed" in s]
    assert len(fails) == 1 and "5 keys" in fails[0] and "ValueError('shape mismatch')" in fails[0]
    lines.clear()
    p = core.Predictor(FakeModel(), "cpu", 32, log)
    assert p.predict({(s, "[M+Foo]+", "QTOF", ce) for s in smis for ce in (20.0, 40.0)}, math.inf)
    assert p.n_feat_fail == 10 and p.n_fail == 10
    feat = [s for s in lines if s.startswith("featurization failed")]
    assert len(feat) == 5 and all("KeyError" in s for s in feat)


def test_featurizer_item():
    accept("CCO")
    f = core.Featurizer(FakeModel())
    a = f(("CCO", "[M+Na]+", "QTOF", 40.0))
    b = f(("CCO", "[M+Na]+", "Weird", 20.0))
    assert (a["name"], a["adduct"], a["precursor"], a["instrument"], a["collision_energy"]) == (
        "", ms_common.ion2onehot_pos["[M+Na]+"], 0.0, ms_common.instrument2onehot_pos["QTOF"], 40.0)
    assert b["instrument"] == ms_common.instrument2onehot_pos["Orbitrap"] and b["collision_energy"] == 20.0
    assert a["graphormer_input"] is b["graphormer_input"] and len(f._feats) == 1   # кэш по (canonical, adduct)


# ---------------- эталонный вход c16 ----------------

@pytest.mark.skipif(not (C16_OUT / "gl_work" / "gl_in.json").exists(), reason="нет выходов c16")
def test_reference_gl_in_counts():
    """gl_in.json c16: план, задания и канонические ключи дают счётчики эталонного meta (11 молекул, 748 кандидатов,
    1507 заданий в одном чанке = 1507 предсказаний). RDKit здесь не 2025.03 — сверяются только количества."""
    mols = json.loads((C16_OUT / "gl_work" / "gl_in.json").read_text())
    ref = json.loads((C16_OUT / "gl_work" / "gl_out.json.meta.json").read_text())
    errors = []
    plans = core.build_plans(mols, errors)
    jobs, keys, n_bad = set(), set(), 0
    for m in mols:
        acc = [c for c in dict.fromkeys(m["cands"]) if core.smiles_ok(c)[0]]
        n_bad += len(set(m["cands"])) - len(acc)
        jobs |= core.molecule_jobs(plans[str(m["mid"])], acc)
    for s, ad, ins, ce in jobs:
        keys.add((core._CANON[s][0], ad, ins, ce))
    out = {str(m["mid"]): dict.fromkeys(m["cands"]) for m in mols}
    assert errors == [] and n_bad == ref["n_bad_smiles"] == 0
    assert len(out) == ref["n_mols"] and sum(len(v) for v in out.values()) == ref["n_cands"]
    assert sum(1 for p in plans.values() if p) == ref["n_mols_covered"]
    assert len(jobs) == len(keys) == ref["n_pred"] == 1507
