"""CLI, окружение, загрузка моделей и main() раннера ICEBERG (src/casmi/icr/api.py, facade.py; docs/icr-spec.md §1,
§2.1, §2.9, §3.1; docs/icr-design.md §2.2, §2.3, §6).

- CLI: умолчания эталона, сокращения (--chunk, --any, --dev), неоднозначное --b → код 2, наши опции — только полным
  именем; атрибуты результата parse, которые читает _glr.api._torch_runtime (F-ice-2).
- prepare_site: все правила маркера и установки (pip подменён).
- main() в этом процессе — с подменёнными setup_env / load_models (фейковая модель) и проверкой SMILES: порядок ключей
  meta по статусам, коды выхода, запись all-null до setup_env, финал внутри защищённой области (повтор со статусом
  error, код 2), чтение входа (BOM, UTF-16, неподходящий верхний уровень — код 1 без файлов), структурный replay на
  шести эталонных ice_in (порядок ключей out, рисунок null, счётчики meta).
- Подпроцессы: фасад не тянет torch и не пишет __pycache__; крошечные чекпойнты (hp нашего экспорта, hidden_size 16,
  один слой, seed 0) — строгая загрузка, отказ от '_'-ключей, пины sha, проверки атрибутов построенных моделей; сквозной
  прогон фасада через fuse.run_ice (--site none --any-rdkit --icr-stub-pl --gen-sha / --inten-sha) → status ok.
  Настоящий pytorch_lightning — только если он установлен.
"""
from __future__ import annotations

import functools
import hashlib
import json
import locale
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from casmi.icr import api, core  # noqa: E402
from casmi.icr import fuse as FU  # noqa: E402
from casmi.icr import pins  # noqa: E402
from casmi.icr._glr import api as gapi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / "src/casmi/icr"
EINOPS_FIXTURE = ROOT / "tests/fixtures/icr_einops"
SCRATCH = Path(os.environ.get("ICR_REF_DIR", "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                                             "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad"))
CLASSES = ("c16h", "c13", "c14", "m11", "m12", "m14")
BASE_KEYS = ["status", "n_mols", "n_mols_scored", "n_mols_covered", "n_cands", "n_scored", "errors"]
ENV_KEYS = ["rdkit", "torch", "device", "t_load"]
STAT_KEYS = ["n_pred", "n_pred_fail", "t_pred", "n_bad_smiles", "pred_per_s"]
TAIL_KEYS = ["seconds", "log_tail"]
OUR_KEYS = ["runner", "gen_sha256", "inten_sha256", "numba", "llvmlite", "cpu_model", "torch_cpu_capability", "pl",
            "ggc", "dgl", "torch_scatter", "n_unsupported"]
OK_CPU_KEYS = BASE_KEYS + ENV_KEYS + STAT_KEYS + TAIL_KEYS + OUR_KEYS


# ------------------------------------------------------------------------------------------------------- CLI ----
def test_parse_defaults_and_all_options(monkeypatch):
    monkeypatch.setenv("ICE_SITE", "/x/site")
    d = api.parse(["P", "I", "O"])
    assert vars(d) == dict(pkg="P", inp="I", out="O", device="cuda", budget=0.0, site="/x/site", bs=96, chunk_jobs=3000,
                           threads=0, memfrac=0.0, nondeterministic=False, any_rdkit=False, quiet=False, gen_sha=None,
                           inten_sha=None, icr_stub_pl=False, icr_vendor_ggc=False)
    a = api.parse(["P", "I", "O", "--device", "cpu", "--budget", "12.5", "--site", "NONE", "--bs", "16", "--chunk-jobs",
                   "7", "--threads", "3", "--memfrac", "0.5", "--nondeterministic", "--any-rdkit", "--quiet",
                   "--gen-sha", "g", "--inten-sha", "i", "--icr-stub-pl", "--icr-vendor-ggc"])
    assert vars(a) == dict(pkg="P", inp="I", out="O", device="cpu", budget=12.5, site="NONE", bs=16, chunk_jobs=7,
                           threads=3, memfrac=0.5, nondeterministic=True, any_rdkit=True, quiet=True, gen_sha="g",
                           inten_sha="i", icr_stub_pl=True, icr_vendor_ggc=True)
    monkeypatch.delenv("ICE_SITE")
    assert api.parse(["P", "I", "O"]).site == "/tmp/ice_site"            # умолчание читается при разборе


def test_parse_attributes_for_torch_runtime():
    """F-ice-2: _glr.api._torch_runtime читает ровно device, threads, memfrac, nondeterministic — у результата parse они
    есть (store_true с dest nondeterministic), и функция на нём работает."""
    a = api.parse(["P", "I", "O", "--device", "cpu", "--nondeterministic"])
    assert {"device", "threads", "memfrac", "nondeterministic"} <= set(vars(a)) and a.nondeterministic is True
    meta, lines = {}, []
    t, dev = gapi._torch_runtime(a, meta, lines.append)
    assert t is torch and dev == "cpu" and meta == {"torch": torch.__version__, "device": "cpu"}
    assert api._torch_runtime is gapi._torch_runtime and api.write_json is gapi.write_json


def test_parse_abbreviations_and_own_options_full_name_only(capsys):
    """Сокращения эталона — как argparse по умолчанию; наши опции — только полным именем (allow_abbrev=False), их
    префиксы — ошибка разбора; опций --wheels / --ckpt / --linsat нет."""
    a = api.parse(["P", "I", "O", "--chunk", "7", "--any", "--dev", "cpu", "--qui", "--non", "--mem", "0.25",
                   "--thr", "2", "--bu", "5", "--si", "S", "--bs", "8"])
    assert (a.chunk_jobs, a.any_rdkit, a.device, a.quiet, a.nondeterministic, a.memfrac, a.threads, a.budget, a.site,
            a.bs) == (7, True, "cpu", True, True, 0.25, 2, 5.0, "S", 8)
    a = api.parse(["--gen-sha=x", "P", "--budget", "-1", "I", "--icr-stub-pl", "O"])   # порядок, '=', отрицательные
    assert (a.pkg, a.inp, a.out, a.budget, a.gen_sha, a.icr_stub_pl) == ("P", "I", "O", -1.0, "x", True)
    for bad in (["--b", "3"], ["--gen", "x"], ["--gen-s", "x"], ["--inten", "x"], ["--icr-stub"], ["--icr"],
                ["--icr-vendor"], ["--wheels", "W"], ["--ckpt", "C"], ["--linsat", "paper"], ["--gen-sha"],
                ["--bs", "many"]):
        with pytest.raises(SystemExit) as e:
            api.parse(["P", "I", "O", *bad])
        assert e.value.code == 2, bad
    with pytest.raises(SystemExit) as e:
        api.parse(["P", "I"])
    assert e.value.code == 2
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        api.parse(["-h"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "icr_runner.py" in out and "--icr-stub-pl" in out


def test_argparse_error_and_help_write_no_files(tmp_path):
    out = tmp_path / "out.json"
    for argv, code in (([str(tmp_path), str(tmp_path / "in.json"), str(out), "--b", "1"], 2), (["--help"], 0)):
        with pytest.raises(SystemExit) as e:
            api.main(argv)
        assert e.value.code == code
    assert os.listdir(tmp_path) == []


def test_api_import_is_torch_free():
    code = ("import sys; from casmi.icr import api; "
            "print(sorted(k for k in ('torch', 'rdkit', 'casmi.icr.dglsub', 'casmi.icr.tscatter', 'casmi.icr.loader', "
            "'casmi.icr.patches', 'casmi.icr.stubs', 'ms_pred', 'dgl', 'torch_scatter') if k in sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert r.stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------------ prepare_site ----
@pytest.fixture
def wheels(tmp_path):
    w = tmp_path / "pkg" / "wheels"
    w.mkdir(parents=True)
    for n in ("b_pkg-1.0-py3-none-any.whl", "a_pkg-2.0-py3-none-any.whl.ice", "notes.txt"):
        (w / n).write_bytes(b"wheel")
    return tmp_path / "pkg", "a_pkg-2.0-py3-none-any.whl.ice\nb_pkg-1.0-py3-none-any.whl"


@pytest.fixture
def pip(monkeypatch):
    """subprocess.run подменён: вызовы pip записываются (команда, каталог .wheels в момент вызова, опции)."""
    st = SimpleNamespace(calls=[], rc=0)

    def fake_run(cmd, **kw):
        staged = sorted(os.listdir(os.path.join(cmd[cmd.index("--target") + 1], ".wheels")))
        st.calls.append((cmd, staged, kw))
        return SimpleNamespace(returncode=st.rc, stdout="pip output " + "x" * 3000 + "END")

    monkeypatch.setattr(api.subprocess, "run", fake_run)
    return st


def test_site_marker_equal_skips_pip(tmp_path, wheels, pip):
    pkg, want = wheels
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text(want)
    lines = []
    api.prepare_site(str(pkg), str(site), lines.append)
    assert pip.calls == [] and (site / ".ice_site_ok").read_text() == want and "marker matches" in lines[0]


def test_site_marker_mismatch_installs(tmp_path, wheels, pip, monkeypatch):
    """Маркер с лишним '\\n' — уже не совпадение: колёса копируются в <site>/.wheels без .ice, pip с флагами PIP_INSTALL
    и --target, колёса по порядку полного пути; .wheels удаляется, маркер = want; строка лога — до pip. Колёса — только
    из <abspath(pkg)>/wheels (относительный путь pkg тоже)."""
    pkg, want = wheels
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text(want + "\n")
    lines = []

    def log(*a):
        lines.append((" ".join(map(str, a)), len(pip.calls)))
    monkeypatch.chdir(tmp_path)
    api.prepare_site("pkg", str(site), log)
    (cmd, staged, kw), = pip.calls
    assert cmd[:11] == [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
                        "--disable-pip-version-check", "--upgrade", "--target", str(site)]
    assert [os.path.basename(x) for x in cmd[11:]] == staged == ["a_pkg-2.0-py3-none-any.whl",
                                                                  "b_pkg-1.0-py3-none-any.whl"]
    assert os.path.dirname(cmd[11]) == str(site / ".wheels")
    assert kw == dict(text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
    assert not (site / ".wheels").exists() and (site / ".ice_site_ok").read_text() == want
    assert any(t.startswith("installing 2 wheels") and n == 0 for t, n in lines)


def test_site_pip_failure_and_no_wheels(tmp_path, wheels, pip, monkeypatch):
    """Ненулевой код pip → исключение с хвостом вывода PIP_TAIL, маркер не пишется. Колёс нет: маркер не совпал или
    отсутствует → исключение; маркер '' (пустой список) → site готов. Каталоги вне <pkg>/wheels (ICE_SITE, GL_WHEELS)
    не ищутся."""
    pkg, _ = wheels
    site = tmp_path / "site"
    pip.rc = 1
    with pytest.raises(RuntimeError, match="pip install") as e:
        api.prepare_site(str(pkg), str(site), lambda *a: None)
    assert str(e.value).endswith("END") and len(str(e.value).split(": ", 1)[1]) == api.PIP_TAIL
    assert len(pip.calls) == 1 and not (site / ".ice_site_ok").exists()
    pip.calls.clear()
    empty = tmp_path / "empty_pkg"
    empty.mkdir()
    monkeypatch.setenv("GL_WHEELS", str(pkg / "wheels"))
    with pytest.raises(RuntimeError, match="no wheels"):
        api.prepare_site(str(empty), str(site), lambda *a: None)
    (site / ".ice_site_ok").write_text("anything")
    with pytest.raises(RuntimeError, match="no wheels"):
        api.prepare_site(str(empty), str(site), lambda *a: None)
    (site / ".ice_site_ok").write_text("")
    api.prepare_site(str(empty), str(site), lambda *a: None)
    assert pip.calls == []


# -------------------------------------------------------------------------------- main() в процессе pytest ----
class FakeModel:
    """predict_mol, как у JointModel: n непустых спектров (m/z первого пика зависит от длины SMILES)."""

    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)
        self.calls = []

    def predict_mol(self, **kw):
        self.calls.append(kw)
        if self.fail_on & set(kw["smi"]):
            raise ValueError("fake model failure")
        return {"spec": [torch.tensor([[50.0 + len(s), 1.0], [100.0, 0.5], [150.0, 0.25]]) for s in kw["smi"]]}


@pytest.fixture
def inproc(monkeypatch):
    """main() в этом процессе: setup_env и load_models подменены (вендора нет), проверка SMILES — фейковая (отклоняет
    SMILES с 'Li'); глобальное состояние torch восстанавливается после теста."""
    st = SimpleNamespace(model=FakeModel(), setup=[], loads=[])

    def setup_env(a, log):
        st.setup.append(a)
        log("stubbed (absent) modules: []")
        return "2025.03.6"

    def load_models(pkg, dev, log, gen_sha=None, inten_sha=None, vendor_ggc=False):
        st.loads.append((pkg, dev, gen_sha, inten_sha, vendor_ggc))
        api.LOAD_INFO.update(gen_sha256="g" * 64, inten_sha256="i" * 64, ggc="vendor" if vendor_ggc else "icr")
        return st.model

    monkeypatch.setattr(api, "setup_env", setup_env)
    monkeypatch.setattr(api, "load_models", load_models)
    monkeypatch.setattr(core, "accept_smiles", lambda s: (False, "elements: Li") if "Li" in str(s) else (True, ""))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    det, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    yield st
    torch.use_deterministic_algorithms(det, warn_only=warn)
    torch.set_num_threads(threads)


def spec(**kw):
    sp = dict(mz=[45.0335, 27.0229, 29.0386, 31.0178, 47.0491], it=[1.0, 0.3, 0.2, 0.5, 0.05], prec=47.0491,
              adduct="[M+H]+", mode="positive", instrument="timsTOF", ce_ev=[20.0, 40.0, 60.0], ce_orig="20,40,60",
              ce_units="eV")
    sp.update(kw)
    return sp


def synthetic():
    """m_pos: [M+H]+ (CE 20/40/60 → корзина 40) + непокрытый [M-H]-, отклонённый [Li+], повтор CCO; 5 (mid — число):
    только непокрытый [M+NH4]+; m_sum: [M+Na]+ с пустым ce_ev (корзина NaN → 20 / 40 / 60)."""
    return [dict(mid="m_pos", cands=["CCO", "OCC", "c1ccccc1O", "CCO", "[Li+]"],
                 spectra=[spec(), spec(adduct="[M-H]-", mode="negative")]),
            dict(mid=5, cands=["CCN", "CCC"], spectra=[spec(adduct="[M+NH4]+")]),
            dict(mid="m_sum", cands=["CC(C)O", "OCCO"], spectra=[spec(adduct="[M+Na]+", ce_ev=[], ce_orig="")])]


def run_main(d: Path, mols=None, *extra, raw=None, device=("--device", "cpu")):
    """main() на in.json в каталоге d → (код, out, meta, текст out.json)."""
    d.mkdir(parents=True, exist_ok=True)
    inp, out = d / "in.json", d / "out.json"
    if raw is None:
        inp.write_text(json.dumps(mols))
    elif isinstance(raw, bytes):
        inp.write_bytes(raw)
    elif raw is not False:
        inp.write_text(raw)
    rc = api.main([str(d / "pkg"), str(inp), str(out), "--site", "none", "--any-rdkit", "--quiet", *device, *extra])
    return rc, *read_out(out)


def read_out(out: Path):
    text = out.read_text() if out.exists() else None
    meta_p = Path(str(out) + ".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    return (json.loads(text) if text is not None else None), meta, text


def test_main_ok(tmp_path, inproc):
    rc, out, meta, text = run_main(tmp_path, synthetic())
    assert rc == 0 and meta["status"] == "ok", meta
    assert list(meta) == OK_CPU_KEYS
    assert list(out) == ["m_pos", "5", "m_sum"]
    assert list(out["m_pos"]) == ["CCO", "OCC", "c1ccccc1O", "[Li+]"] and out["m_pos"]["[Li+]"] is None
    assert out["5"] == {"CCN": None, "CCC": None}
    assert all(isinstance(v, float) for m in ("m_pos", "m_sum") for k, v in out[m].items() if k != "[Li+]")
    assert text == json.dumps(out) and not text.endswith("\n")
    assert (meta["n_mols"], meta["n_mols_covered"], meta["n_mols_scored"], meta["n_cands"], meta["n_scored"]) == (
        3, 2, 2, 8, 5)
    # задания: CE 40 × (CCO, OCC, фенол) + NaN-корзина × 2 кандидата × 3 = 9; ключ кэша — исходный SMILES
    assert (meta["n_pred"], meta["n_pred_fail"], meta["n_bad_smiles"]) == (9, 0, 1)
    assert len(meta["errors"]) == 1 and "[Li+]" in meta["errors"][0]
    assert (meta["rdkit"], meta["torch"], meta["device"]) == ("2025.03.6", torch.__version__, "cpu")
    assert meta["runner"] == "casmi-icr" and meta["gen_sha256"] == "g" * 64 and meta["inten_sha256"] == "i" * 64
    assert (meta["ggc"], meta["dgl"], meta["torch_scatter"], meta["n_unsupported"]) == ("icr", "icr.dglsub",
                                                                                         "icr.tscatter", 0)
    assert meta["log_tail"][0].startswith("[icr ") and any("chunk: 2 mols 9 jobs" in s for s in meta["log_tail"])
    assert not any(s.split("] ", 1)[1].startswith("status") for s in meta["log_tail"])   # строка о статусе — после
    a = inproc.setup[0]
    assert (a.site, a.any_rdkit, a.icr_stub_pl) == ("none", True, False)
    assert inproc.loads == [(str(tmp_path / "pkg"), "cpu", None, None, False)]
    assert all(kw["device"] == "cpu" and isinstance(kw["smi"], list) for kw in inproc.model.calls)
    # повтор — побитно тот же out.json
    _, _, meta2, text2 = run_main(tmp_path / "b", synthetic(), "--icr-vendor-ggc", "--gen-sha", "G")
    assert text2 == text and meta2["ggc"] == "vendor" and inproc.loads[-1][2:] == ("G", None, True)


def test_main_default_device_cuda_falls_back(tmp_path, inproc):
    rc, out, meta, _ = run_main(tmp_path, synthetic(), device=())
    assert rc == 0 and meta["status"] == "ok"
    if torch.cuda.is_available():
        assert meta["device"] == "cuda" and list(meta).index("max_mem_gb") == list(meta).index("pred_per_s") + 1
    else:
        assert meta["device"] == "cpu" and list(meta) == OK_CPU_KEYS
        assert any("cuda unavailable -> cpu" in s for s in meta["log_tail"])


def test_main_budget(tmp_path, inproc):
    rc, out, meta, _ = run_main(tmp_path, synthetic(), "--budget", "1e-9")
    assert rc == 0 and meta["status"] == "budget" and list(meta) == OK_CPU_KEYS
    assert all(v is None for d in out.values() for v in d.values())
    assert meta["n_mols_scored"] == 0 and meta["n_scored"] == 0 and meta["n_pred"] == 0
    assert len(meta["errors"]) == 1 and "[Li+]" in meta["errors"][0]       # отказ записан до остановки по бюджету


def test_main_chunked_equals_single_chunk(tmp_path, inproc):
    _, _, m1, t1 = run_main(tmp_path / "a", synthetic())
    _, _, m2, t2 = run_main(tmp_path / "b", synthetic(), "--chunk-jobs", "1", "--bs", "1")
    assert t1 == t2 and m2["n_pred"] == m1["n_pred"] == 9
    assert sum("chunk:" in s for s in m2["log_tail"]) == 2


def test_all_null_written_before_setup_env_and_error_keys(tmp_path, inproc, monkeypatch):
    """Запись 1 (all-null) — до setup_env; сбой setup_env → status error, ключи 1–7, seconds, log_tail, наш провенанс;
    errors — хвост traceback (≤ ERR_TAIL); код 0."""
    seen = {}

    def setup_env(a, log):
        seen["out"] = json.loads(Path(a.out).read_text())
        seen["meta"] = os.path.exists(a.out + ".meta.json")
        raise RuntimeError("no wheels in pkg/wheels" + "y" * 5000)
    monkeypatch.setattr(api, "setup_env", setup_env)
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    exp = {str(m["mid"]): dict.fromkeys(m["cands"]) for m in synthetic()}
    assert seen == {"out": exp, "meta": False} and list(seen["out"]["m_pos"]) == ["CCO", "OCC", "c1ccccc1O", "[Li+]"]
    assert rc == 0 and meta["status"] == "error" and out == exp
    assert list(meta) == BASE_KEYS + TAIL_KEYS + OUR_KEYS
    assert len(meta["errors"]) == 1 and len(meta["errors"][0]) == api.ERR_TAIL and "Traceback" not in meta["errors"][0]
    assert meta["n_unsupported"] is None and meta["gen_sha256"] is None and meta["ggc"] is None
    assert meta["n_mols"] == 3 and meta["n_cands"] == 8 and meta["n_mols_covered"] == 0


@pytest.mark.parametrize("where,keys", [
    ("load", BASE_KEYS + ["rdkit", "torch", "device"]),
    ("plans", BASE_KEYS + ENV_KEYS),
])
def test_error_keys_filled_so_far(tmp_path, inproc, monkeypatch, where, keys):
    """error: ключи 1–7, затем заполненные из 8–11, затем seconds, log_tail и провенанс; ключей 12–17 нет."""
    if where == "load":
        monkeypatch.setattr(api, "load_models", lambda *a, **k: (_ for _ in ()).throw(ValueError("strict load")))
    else:
        monkeypatch.setattr(api, "build_plans", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    assert rc == 0 and meta["status"] == "error" and list(meta) == keys + TAIL_KEYS + OUR_KEYS
    assert ("KeyboardInterrupt" if where == "plans" else "strict load") in meta["errors"][-1]
    assert all(v is None for d in out.values() for v in d.values())


def test_smiles_guard_is_error(tmp_path, inproc, monkeypatch):
    """Страж «≥ 50 отказов и все проверенные отклонены» → исключение → error (§4.6); первые пять отказов — в errors."""
    monkeypatch.setattr(core, "accept_smiles", lambda s: (False, "parse"))
    mols = [dict(mid="m", cands=[f"C{i}" for i in range(60)], spectra=[spec()])]
    rc, out, meta, _ = run_main(tmp_path, mols)
    assert rc == 0 and meta["status"] == "error" and len(meta["errors"]) == 6 and "SMILES guard" in meta["errors"][-1]
    assert "n_pred" not in meta and meta["n_mols_covered"] == 1


def test_model_failures_no_fail_fast(tmp_path, inproc):
    """Fail-fast нет (§3.6): модель падает на всех батчах → дробление до одиночек, все null, status ok, n_pred_fail."""
    inproc.model = FakeModel(fail_on={"CCO", "OCC", "c1ccccc1O", "CC(C)O", "OCCO"})
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    assert rc == 0 and meta["status"] == "ok" and meta["n_pred"] == 9 and meta["n_pred_fail"] == 9
    assert meta["n_scored"] == 0 and meta["n_mols_scored"] == 2 and all(v is None for d in out.values()
                                                                        for v in d.values())


class FailingWrites:
    """write_json, который падает на заданных по счёту записях meta (класс исключения — exc)."""

    def __init__(self, fail_meta, exc=OSError):
        self.fail_meta, self.exc, self.n_meta, self.paths = set(fail_meta), exc, 0, []

    def __call__(self, path, obj):
        self.paths.append(os.path.basename(path))
        if str(path).endswith(".meta.json"):
            self.n_meta += 1
            if self.n_meta in self.fail_meta:
                raise self.exc("disk full")
        gapi.write_json(path, obj)


def test_final_write_failure_retries_as_error(tmp_path, inproc, monkeypatch):
    """§1.5 п.8: сбой записи meta в финале ok — в защищённой области: хвост traceback в errors, повтор финала со
    статусом error (seconds и log_tail на своих местах, ключи 12–16 остаются), код 0."""
    w = FailingWrites({1})
    monkeypatch.setattr(api, "write_json", w)
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    assert rc == 0 and meta["status"] == "error" and list(meta) == OK_CPU_KEYS
    assert meta["n_pred"] == 9 and "disk full" in meta["errors"][-1] and len(meta["errors"]) == 2
    assert w.paths == ["out.json", "out.json", "out.json", "out.json.meta.json", "out.json", "out.json.meta.json"]
    assert any("ERROR" in s for s in meta["log_tail"])


def test_final_error_write_failure_is_code_2(tmp_path, inproc, monkeypatch):
    """Финал error бросил Exception → код 2 (meta нет); BaseException вне Exception в финале error выходит из main."""
    monkeypatch.setattr(api, "write_json", FailingWrites({1, 2}))
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    assert rc == 2 and meta is None and out is not None
    monkeypatch.setattr(api, "write_json", FailingWrites({1, 2}, exc=SystemExit))
    with pytest.raises(SystemExit):
        run_main(tmp_path / "b", synthetic())
    monkeypatch.setattr(api, "write_json", FailingWrites({1, 2}, exc=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        run_main(tmp_path / "c", synthetic())


def test_status_log_line_failure(tmp_path, inproc, monkeypatch):
    """Строка лога о статусе — тоже внутри финала: её сбой в финале ok → повтор со статусом error; повторный сбой той
    же строки в финале error → код 2 (meta уже записан со статусом error)."""
    class BadLog(api.Log):
        def __call__(self, *args):
            if args and args[0] == "status":
                raise ValueError("stderr closed")
            super().__call__(*args)
    monkeypatch.setattr(api, "Log", BadLog)
    rc, out, meta, _ = run_main(tmp_path, synthetic())
    assert rc == 2 and meta["status"] == "error" and "stderr closed" in meta["errors"][-1] and meta["n_pred"] == 9


def test_write_1_failure_is_uncaught(tmp_path, inproc, monkeypatch):
    def fail(path, obj):
        raise OSError("read-only")
    monkeypatch.setattr(api, "write_json", fail)
    with pytest.raises(OSError, match="read-only"):
        run_main(tmp_path, synthetic())
    assert inproc.setup == []


# ------------------------------------------------------------------------------------- чтение входа, коды ----
@pytest.mark.parametrize("raw", ["{not json", False, b"\xef\xbb\xbf[]", '[{"mid": "m", "cands": [NaN'])
def test_bad_input(tmp_path, inproc, raw):
    """Вход не открылся / не разобрался (в том числе BOM UTF-8: текстовый путь json его не принимает) → out = {},
    status bad_input, только ключи 1–7, errors — один repr исключения ≤ 500; setup_env не вызывается."""
    rc, out, meta, text = run_main(tmp_path, raw=raw)
    assert rc == 0 and text == "{}" and list(meta) == BASE_KEYS and meta["status"] == "bad_input"
    assert all(meta[k] == 0 for k in BASE_KEYS[1:6]) and len(meta["errors"]) == 1 and len(meta["errors"][0]) <= 500
    assert meta["errors"][0].startswith(("JSONDecodeError", "FileNotFoundError")) and inproc.setup == []


@pytest.mark.skipif(locale.getpreferredencoding(False).lower().replace("-", "") != "utf8",
                    reason="кодировка по умолчанию не UTF-8")
@pytest.mark.parametrize("raw", ['[]'.encode("utf-16"), '[]'.encode("utf-32"), b'[{"mid": "\xff"}]'])
def test_bad_input_encodings(tmp_path, inproc, raw):
    """F-ice-16: UTF-16 / UTF-32 и недекодируемые байты — bad_input (файл читается текстом в кодировке по умолчанию,
    а не байтами, как glr)."""
    rc, out, meta, text = run_main(tmp_path, raw=raw)
    assert rc == 0 and text == "{}" and meta["status"] == "bad_input" and "Decode" in meta["errors"][0]


def test_crlf_and_nan_tokens_are_fine(tmp_path, inproc):
    raw = json.dumps(synthetic(), indent=1).replace("\n", "\r\n").replace('"prec": 47.0491', '"prec": NaN', 1)
    rc, out, meta, _ = run_main(tmp_path, raw=raw)
    assert rc == 0 and meta["status"] == "ok" and list(out) == ["m_pos", "5", "m_sum"]


def test_bad_input_write_failure_raises(tmp_path, inproc):
    out = tmp_path / "missing_dir" / "out.json"
    with pytest.raises(FileNotFoundError):
        api.main([str(tmp_path), str(tmp_path / "nope.json"), str(out), "--site", "none", "--quiet"])
    assert not out.parent.exists()


def test_keyboard_interrupt_while_reading_input(tmp_path, inproc, monkeypatch):
    monkeypatch.setattr(api, "_read_input", lambda p: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        run_main(tmp_path, synthetic())
    assert not (tmp_path / "out.json").exists() and not (tmp_path / "out.json.meta.json").exists()


@pytest.mark.parametrize("raw,exc", [("5", TypeError), ("true", TypeError), ("null", TypeError),
                                     ('{"a": 1}', AttributeError), ('"xy"', AttributeError), ("[1]", AttributeError),
                                     ('[{"mid": "m", "cands": [["x"]]}]', TypeError),
                                     ('[{"mid": "m", "cands": 5}]', TypeError)])
def test_unsuitable_top_level_is_uncaught(tmp_path, inproc, raw, exc):
    """§1.2 (F-ice-9): не итерируемое значение, непустой объект / строка, элемент не словарь, нехешируемый кандидат,
    истинные не итерируемые cands — неперехваченное исключение до записи 1 (в CLI код 1), файлов нет."""
    with pytest.raises(exc):
        run_main(tmp_path, raw=raw)
    assert not (tmp_path / "out.json").exists() and not (tmp_path / "out.json.meta.json").exists()


@pytest.mark.parametrize("raw", ["[]", "{}", '""'])
def test_empty_iterable_input_is_ok(tmp_path, inproc, raw):
    """Пустое итерируемое значение любого JSON-типа — обычный прогон без молекул: окружение и модель поднимаются,
    out {}, status ok."""
    rc, out, meta, text = run_main(tmp_path, raw=raw)
    assert rc == 0 and text == "{}" and meta["status"] == "ok" and list(meta) == OK_CPU_KEYS
    assert len(inproc.setup) == 1 and len(inproc.loads) == 1 and meta["n_pred"] == 0


def test_repeated_mid(tmp_path, inproc):
    """Повторный mid: ключ — на месте первого вхождения, начальный словарь и n_cands — по последнему вхождению; каждое
    вхождение оценивается со своими кандидатами (новые ключи — в конец), n_mols_scored — на каждое."""
    mols = [dict(mid="m", cands=["CCO", "CCN"], spectra=[spec()]), dict(mid="z", cands=["C"], spectra=[]),
            dict(mid="m", cands=["CCC", "CCO"], spectra=[spec()])]
    rc, out, meta, _ = run_main(tmp_path, mols)
    assert rc == 0 and list(out) == ["m", "z"] and list(out["m"]) == ["CCC", "CCO", "CCN"]
    assert (meta["n_mols"], meta["n_cands"], meta["n_mols_scored"], meta["n_mols_covered"]) == (2, 3, 2, 1)


# ----------------------------------------------------------------------------------------- структурный replay ----
def ref_files(k):
    d = SCRATCH / f"{k}_out" / "ice_work"
    if not (d / "ice_in.json").exists():
        pytest.skip(f"нет эталона {k}")
    return d


@pytest.mark.parametrize("k", CLASSES)
def test_structural_replay_reference(tmp_path, inproc, k):
    """Шесть эталонных ice_in с фейковой моделью (все кандидаты приняты, как в эталоне): порядок ключей out верхнего и
    внутреннего уровня и рисунок null равны эталонному ice_out (m_06e13d — 18 null), n_mols, n_cands, n_scored,
    n_mols_covered, n_mols_scored, n_pred, n_pred_fail, n_bad_smiles, errors равны эталонной meta; порядок ключей meta
    до seconds — как у эталона (без max_mem_gb: CPU)."""
    d = ref_files(k)
    ref_out = json.loads((d / "ice_out.json").read_text())
    ref_meta = json.loads((d / "ice_out.json.meta.json").read_text())
    rc, out, meta, _ = run_main(tmp_path, raw=(d / "ice_in.json").read_text())
    assert rc == 0 and meta["status"] == "ok"
    assert list(out) == list(ref_out)
    for mid in ref_out:
        assert list(out[mid]) == list(ref_out[mid]), mid
        assert [v is None for v in out[mid].values()] == [v is None for v in ref_out[mid].values()], mid
    assert sum(v is None for v in out["m_06e13d"].values()) == 18 == len(out["m_06e13d"])
    for key in ("n_mols", "n_cands", "n_scored", "n_mols_covered", "n_mols_scored", "n_pred", "n_pred_fail",
                "n_bad_smiles", "errors"):
        assert meta[key] == ref_meta[key], key
    ref_keys = [x for x in ref_meta if x != "max_mem_gb"]
    assert list(meta)[:len(ref_keys)] == ref_keys and list(meta)[len(ref_keys):] == OUR_KEYS


# ------------------------------------------------------------------------------------------- фасад (подпроцесс) ----
FACADE_IMPORT = r"""
import importlib.util, json, sys
pkg = sys.argv[1]
before = list(sys.path)
spec = importlib.util.spec_from_file_location('icr_runner', pkg + '/icr_runner.py')
R = importlib.util.module_from_spec(spec)
sys.modules['icr_runner'] = R
spec.loader.exec_module(R)
heavy = sorted(k for k in ('torch', 'rdkit', 'ms_pred', 'dgl', 'torch_scatter', 'pytorch_lightning', 'casmi',
                           '_icr_pkg.dglsub', '_icr_pkg.tscatter', '_icr_pkg.loader', '_icr_pkg.patches',
                           '_icr_pkg.stubs') if k in sys.modules)
print(json.dumps(dict(heavy=heavy, main=callable(R.main), path_same=sys.path == before,
                      pkg_dir=sys.modules['_icr_pkg'].__path__, no_bytecode=sys.dont_write_bytecode,
                      names=sorted(n for n in ('parse', 'prepare_site', 'setup_env', 'load_models', 'write_json', 'Log')
                                   if hasattr(R, n)))))
"""


def facade_layout(base: Path, copy=False):
    """<base>/pkg/icr_runner.py — копия facade.py; pkg/icr — симлинк на src/casmi/icr (или копия без __pycache__)."""
    pkg = base / "pkg"
    pkg.mkdir(parents=True)
    shutil.copyfile(ICR / "facade.py", pkg / "icr_runner.py")
    if copy:
        shutil.copytree(ICR, pkg / "icr", ignore=shutil.ignore_patterns("__pycache__"))
    else:
        (pkg / "icr").symlink_to(ICR, target_is_directory=True)
    fake = base / "fake" / "casmi"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise ImportError('fake casmi package imported')\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPATH")}
    env["PYTHONPATH"] = os.pathsep.join([str(base / "fake"), str(EINOPS_FIXTURE)])
    return pkg, env


def test_facade_import_is_torch_free(tmp_path):
    """Импорт фасада (по пути, как модуль) не тянет torch, RDKit, вендор, замены, loader / patches / stubs и casmi;
    sys.path не меняется; запись байткода выключена; пакет — <pkg>/icr под именем _icr_pkg."""
    pkg, env = facade_layout(tmp_path)
    r = subprocess.run([sys.executable, "-c", FACADE_IMPORT, str(pkg)], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["heavy"] == [] and got["main"] and got["path_same"] and got["no_bytecode"] is True
    assert got["pkg_dir"] == [str(pkg / "icr")]
    assert got["names"] == ["Log", "load_models", "parse", "prepare_site", "setup_env", "write_json"]


def test_facade_writes_no_bytecode_and_exit_codes(tmp_path):
    """CLI фасада: bad_input → код 0 и ни одного __pycache__ в копии пакета; ошибка argparse → 2, -h → 0, неподходящий
    верхний уровень входа → 1 — файлов нет. Единственный .pyc при загрузке модулем — самого фасада (его пишет
    загрузчик importlib до исполнения файла)."""
    pkg, env = facade_layout(tmp_path, copy=True)

    def caches():
        return sorted(str(p.relative_to(pkg)) for p in pkg.rglob("__pycache__"))

    def cli(*args, inp=None):
        work = tmp_path / f"w{len(list(tmp_path.glob('w*')))}"
        work.mkdir()
        if inp is not None:
            (work / "in.json").write_text(inp)
        r = subprocess.run([sys.executable, str(pkg / "icr_runner.py"), str(pkg), str(work / "in.json"),
                            str(work / "out.json"), *args], capture_output=True, text=True, env=env, cwd=work)
        return r, sorted(os.listdir(work))

    r, files = cli("--site", "none", "--quiet")
    assert r.returncode == 0 and files == ["out.json", "out.json.meta.json"], r.stderr[-2000:]
    assert caches() == []
    r, files = cli("--b", "1")
    assert r.returncode == 2 and "usage: icr_runner.py" in r.stderr and files == []
    r, files = cli("--help")
    assert r.returncode == 0 and "--chunk-jobs" in r.stdout and files == []
    r, files = cli("--site", "none", "--quiet", inp="5")
    assert r.returncode == 1 and "TypeError" in r.stderr and files == ["in.json"]
    r, files = cli("--site", "none", "--quiet", inp='{"m": 1}')
    assert r.returncode == 1 and files == ["in.json"]
    assert caches() == []
    r = subprocess.run([sys.executable, "-c", FACADE_IMPORT, str(pkg)], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert caches() == ["__pycache__"] and [p.name.split(".")[0] for p in (pkg / "__pycache__").iterdir()] == [
        "icr_runner"]


# ---------------------------------------------------------------------------- крошечные чекпойнты (подпроцесс) ----
PRELUDE = r'''
import argparse, importlib.util, json, os, sys, warnings
ICR = sys.argv[1]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.api as A
LINES = []
A.setup_env(argparse.Namespace(pkg='.', site='none', any_rdkit=True, icr_stub_pl=sys.argv[2] == 'stub'), LINES.append)
import torch
'''

# hp нашего экспорта (официальные hparams.yaml msg_all, docs/icr-design.md §1.2), но hidden_size 16 и один слой
GEN_HP = dict(hidden_size=16, layers=1, set_layers=0, learning_rate=0.000996, lr_decay_rate=0.7214, weight_decay=0.0,
              dropout=0.2, mpnn_type="GGNN", pool_op="avg", node_feats=46, pe_embed_k=14, max_broken=6,
              root_encode="gnn", inject_early=False, warmup=1000, embed_adduct=True, embed_collision=True,
              embed_instrument=True, embed_elem_group=True, encode_forms=True, add_hs=True)
INTEN_HP = dict(hidden_size=16, gnn_layers=1, mlp_layers=1, set_layers=0, learning_rate=0.000736, lr_decay_rate=0.825,
                weight_decay=1e-07, dropout=0.1, mpnn_type="GGNN", pool_op="avg", node_feats=32, pe_embed_k=0,
                max_broken=6, frag_set_layers=1, loss_fn="cosine", track_cosine=False, root_encode="gnn",
                inject_early=False, warmup=1000, embed_adduct=True, embed_collision=True, embed_elem_group=True,
                embed_instrument=True, include_unshifted_mz=True, binned_targs=True, encode_forms=True, add_hs=True,
                sk_tau=0.05, contr_weight=1.0, ppm_tol=20.0)

MAKE = PRELUDE + r'''
import ms_pred.iceberg.gen_model as gm, ms_pred.iceberg.inten_model as im
base, GEN, INTEN = sys.argv[3], json.loads(sys.argv[4]), json.loads(sys.argv[5])


class Payload:                                    # не из белого списка weights_only
    pass


def save(pkg, gen_hp, inten_hp, gen_sd_extra=None, gen_hp_saved=None):
    os.makedirs(os.path.join(base, pkg, 'ckpt'), exist_ok=True)
    for name, cls, hp, saved in (('gen', gm.FragGNN, gen_hp, gen_hp_saved), ('inten', im.IntenGNN, inten_hp, None)):
        torch.manual_seed(0)
        m = cls(**hp)
        sd = m.state_dict()
        if name == 'gen' and gen_sd_extra:
            sd = dict(sd, **gen_sd_extra)
        torch.save({'hyper_parameters': saved or hp, 'state_dict': sd}, os.path.join(base, pkg, 'ckpt', name + '.pt'))


save('ok', GEN, INTEN)
save('underscore', GEN, INTEN, gen_hp_saved=dict(GEN, _private=1))
save('set_layers', dict(GEN, set_layers=1), INTEN)
save('pna', GEN, {k: v for k, v in INTEN.items() if k != 'mpnn_type'})
save('strict', GEN, INTEN, gen_sd_extra={'bogus.weight': torch.zeros(1)})
save('pickle', GEN, INTEN, gen_hp_saved=dict(GEN, payload=Payload()))
print('{}')
'''

LOAD = PRELUDE + r'''
import hashlib
import _icr_pkg.patches as P
base = sys.argv[3]


def sha(pkg, name):
    with open(os.path.join(base, pkg, 'ckpt', name + '.pt'), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def attempt(pkg, gen_sha='own', inten_sha='own', vendor_ggc=False):
    lines = []
    gs = sha(pkg, 'gen') if gen_sha == 'own' else gen_sha
    ins = sha(pkg, 'inten') if inten_sha == 'own' else inten_sha
    try:
        m = A.load_models(os.path.join(base, pkg), 'cpu', lines.append, gen_sha=gs, inten_sha=ins,
                          vendor_ggc=vendor_ggc)
    except Exception as e:
        return dict(outcome=type(e).__name__, msg=str(e)[:400], info=dict(A.LOAD_INFO))
    return dict(outcome='ok', type=type(m).__name__, training=m.training, info=dict(A.LOAD_INFO), lines=lines,
                installed=P.installed(), gen=type(m.gen_model_obj).__name__, inten=type(m.inten_model_obj).__name__,
                hp=[m.gen_model_obj.hidden_size, m.inten_model_obj.hidden_size])


res = dict(
    ok=attempt('ok'), vendor=attempt('ok', vendor_ggc=True), ok2=attempt('ok'),
    pins=attempt('ok', gen_sha=None, inten_sha=None), inten_pin=attempt('ok', inten_sha='0' * 64),
    underscore=attempt('underscore'), set_layers=attempt('set_layers'), pna=attempt('pna'),
    strict=attempt('strict'), pickle=attempt('pickle'), missing=attempt('nope', gen_sha='0' * 64, inten_sha='0' * 64),
    sha=dict(gen=sha('ok', 'gen'), inten=sha('ok', 'inten')), pl=A._pl_version(), lines=LINES)
print(json.dumps(res))
'''


def run_sub(code, *args, cwd, env=None, timeout=900):
    env = env or dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(EINOPS_FIXTURE))
    r = subprocess.run([sys.executable, "-B", "-c", code, str(ICR), *map(str, args)], capture_output=True, text=True,
                       env=env, cwd=cwd, timeout=timeout)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@functools.lru_cache(maxsize=None)
def real_pl_available():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", "import pytorch_lightning"], capture_output=True, env=env)
    return r.returncode == 0


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Каталоги пакетов с крошечными чекпойнтами {'hyper_parameters', 'state_dict'} (seed 0): ok, '_'-ключ в hp,
    set_layers 1, IntenGNN без mpnn_type (умолчание вендора PNA), лишний ключ state_dict, не-белый класс в hp."""
    base = tmp_path_factory.mktemp("icr_tiny")
    run_sub(MAKE, "stub", base, json.dumps(GEN_HP), json.dumps(INTEN_HP), cwd=base)
    ok = base / "ok" / "ckpt"
    return SimpleNamespace(base=base, gen_sha=hashlib.sha256((ok / "gen.pt").read_bytes()).hexdigest(),
                           inten_sha=hashlib.sha256((ok / "inten.pt").read_bytes()).hexdigest())


@pytest.mark.parametrize("pl", ["stub", "real"])
def test_load_models_tiny_checkpoints(tiny, pl):
    """load_models (§3.1, дизайн §2.3): пины sha (подменяемые только тестом) сверяются до torch.load; weights_only;
    '_'-ключ hp — исключение, а не фильтр; строгая загрузка; проверки по атрибутам ПОСТРОЕННЫХ моделей (set_layers 1;
    PNA по умолчанию у IntenGNN); JointModel в eval; патчи GGC и pack стоят (или forward вендора при vendor_ggc);
    строка в <pkg>/icr_loads.jsonl на каждую загрузку."""
    if pl == "real" and not real_pl_available():
        pytest.skip("pytorch_lightning не установлен")
    got = run_sub(LOAD, pl, tiny.base, cwd=tiny.base)
    assert got["pl"] == ("icr stub" if pl == "stub" else got["pl"]) and got["pl"]
    ok = got["ok"]
    assert ok["outcome"] == "ok" and ok["type"] == "JointModel" and ok["training"] is False, ok
    assert (ok["gen"], ok["inten"], ok["hp"]) == ("FragGNN", "IntenGNN", [16, 16])
    assert ok["info"] == {"gen_sha256": tiny.gen_sha, "inten_sha256": tiny.inten_sha, "ggc": "icr"}
    assert ok["installed"] == {"ggc": "icr", "pack": "icr"} and "ICEBERG loaded" in ok["lines"][-1]
    assert got["vendor"]["installed"] == {"ggc": "vendor", "pack": "icr"} and got["vendor"]["info"]["ggc"] == "vendor"
    assert got["ok2"]["installed"] == {"ggc": "icr", "pack": "icr"}            # обратно на нашу замену
    pins_fail = got["pins"]
    assert pins_fail["outcome"] == "RuntimeError" and pins.ICR_GEN_SHA256 in pins_fail["msg"]
    assert pins_fail["info"] == {"gen_sha256": tiny.gen_sha}                  # inten не читался
    assert got["inten_pin"]["outcome"] == "RuntimeError" and "inten.pt" in got["inten_pin"]["msg"]
    assert got["underscore"]["outcome"] == "ValueError" and "_private" in got["underscore"]["msg"]
    assert got["set_layers"]["outcome"] == "ValueError" and "gen: built model {'set_layers': 1}" in \
        got["set_layers"]["msg"]
    assert got["pna"]["outcome"] == "ValueError" and "inten: built model {'mpnn_type': 'PNA'}" in got["pna"]["msg"]
    assert got["strict"]["outcome"] == "RuntimeError" and "bogus.weight" in got["strict"]["msg"]
    assert got["pickle"]["outcome"] == "UnpicklingError"
    assert got["missing"]["outcome"] == "FileNotFoundError"
    assert any(s.startswith("stubbed (absent) modules:") for s in got["lines"])
    rows = FU.loads_audit(str(tiny.base / "ok"))
    assert rows and {r["ggc"] for r in rows} == {"icr", "vendor"} and rows[-1]["gen_sha256"] == tiny.gen_sha
    assert all(r["inten_sha256"] == tiny.inten_sha and r["pid"] != os.getpid() for r in rows)


def e2e_items():
    sp = spec()
    return [dict(mid="m1", spectra=[sp, dict(sp, adduct="[M-H]-", mode="negative")],
                 cands=["CCO", "c1ccccc1O", "[Li+]", "CC(=O)O"]),
            dict(mid="m2", spectra=[dict(sp, mode="negative")], cands=["CCN"]),
            dict(mid="m3", spectra=[dict(sp, adduct="[M+Na]+", ce_ev=[], ce_orig="")], cands=["OCCO", "CCO"])]


@pytest.mark.parametrize("pl", ["stub", "real"])
def test_end_to_end_facade_through_run_ice(tiny, tmp_path, monkeypatch, pl):
    """Сквозной прогон, как в ноутбуке: fuse.run_ice → python <pkg>/icr_runner.py PKG IN OUT --device … --budget …
    --site none + --any-rdkit, PL-ветка, --gen-sha / --inten-sha; чужой casmi в PYTHONPATH ребёнка. Настоящий
    setup_env (вендор из icr/vendor, наши dgl / torch_scatter), крошечные модели на CPU → status ok, скоры — float у
    принятых SMILES покрытых молекул, [Li+] и непокрытая молекула — null, провенанс meta."""
    if pl == "real" and not real_pl_available():
        pytest.skip("pytorch_lightning не установлен")
    pkg, env = facade_layout(tmp_path)
    (pkg / "ckpt").symlink_to(tiny.base / "ok" / "ckpt", target_is_directory=True)
    logs = []
    extra = ["--any-rdkit", "--gen-sha", tiny.gen_sha, "--inten-sha", tiny.inten_sha] + (
        ["--icr-stub-pl"] if pl == "stub" else [])
    monkeypatch.setenv("PYTHONPATH", env["PYTHONPATH"])                    # окружение ребёнка run_ice
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    out = FU.run_ice(str(pkg), e2e_items(), workdir=str(tmp_path / "ice_work"), device="cpu", budget_s=0.0,
                     site="none", python=sys.executable, extra_args=extra, log=logs.append)
    meta = json.loads((tmp_path / "ice_work" / "ice_out.json.meta.json").read_text())
    assert meta["status"] == "ok", logs
    assert list(meta) == OK_CPU_KEYS
    assert list(out) == ["m1", "m2", "m3"] and list(out["m1"]) == ["CCO", "c1ccccc1O", "[Li+]", "CC(=O)O"]
    assert out["m1"]["[Li+]"] is None and out["m2"] == {"CCN": None}
    assert all(isinstance(out[m][c], float) for m, c in (("m1", "CCO"), ("m1", "c1ccccc1O"), ("m1", "CC(=O)O"),
                                                          ("m3", "OCCO"), ("m3", "CCO")))
    assert (meta["n_mols"], meta["n_mols_covered"], meta["n_mols_scored"], meta["n_bad_smiles"]) == (3, 2, 2, 1)
    assert meta["n_pred"] == 3 + 2 * 3 and meta["n_pred_fail"] == 0 and meta["n_scored"] == 5
    assert meta["device"] == "cpu" and meta["gen_sha256"] == tiny.gen_sha and meta["inten_sha256"] == tiny.inten_sha
    assert (meta["runner"], meta["ggc"], meta["dgl"], meta["torch_scatter"], meta["n_unsupported"]) == (
        "casmi-icr", "icr", "icr.dglsub", "icr.tscatter", 0)
    assert meta["pl"] == "icr stub" if pl == "stub" else meta["pl"] not in (None, "icr stub")
    assert logs[-1]["status"] == "ok" and "[icr" in logs[0]
    rows = FU.loads_audit(str(pkg))
    assert rows and rows[-1]["gen_sha256"] == tiny.gen_sha and rows[-1]["pid"] != os.getpid()


def test_end_to_end_pin_mismatch_is_error(tiny, tmp_path):
    """Без --gen-sha / --inten-sha действует пин нашего экспорта: крошечный чекпойнт → status error, out all-null."""
    pkg, env = facade_layout(tmp_path)
    (pkg / "ckpt").symlink_to(tiny.base / "ok" / "ckpt", target_is_directory=True)
    work = tmp_path / "w"
    work.mkdir()
    (work / "in.json").write_text(json.dumps(e2e_items()))
    r = subprocess.run([sys.executable, str(pkg / "icr_runner.py"), str(pkg), str(work / "in.json"),
                        str(work / "out.json"), "--site", "none", "--any-rdkit", "--icr-stub-pl", "--device", "cpu",
                        "--quiet"], capture_output=True, text=True, env=env, cwd=work, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    out, meta, _ = read_out(work / "out.json")
    assert meta["status"] == "error" and "sha256" in meta["errors"][-1] and pins.ICR_GEN_SHA256 in meta["errors"][-1]
    assert list(meta) == BASE_KEYS + ["rdkit", "torch", "device"] + TAIL_KEYS + OUR_KEYS
    assert meta["gen_sha256"] == tiny.gen_sha and meta["inten_sha256"] is None and meta["n_unsupported"] is None
    assert all(v is None for d in out.values() for v in d.values())
    assert math.isfinite(meta["seconds"])


def test_wrong_rdkit_without_any_rdkit_is_error(tmp_path):
    """Без --any-rdkit требуется RDKit 2025.03 (§2.4): здесь RDKit другой → status error (если локально 2025.03 —
    пропуск)."""
    import rdkit
    if rdkit.__version__.startswith("2025.03"):
        pytest.skip("локальный RDKit — 2025.03")
    pkg, env = facade_layout(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    (work / "in.json").write_text(json.dumps(e2e_items()))
    r = subprocess.run([sys.executable, str(pkg / "icr_runner.py"), str(pkg), str(work / "in.json"),
                        str(work / "out.json"), "--site", "none", "--icr-stub-pl", "--device", "cpu", "--quiet"],
                       capture_output=True, text=True, env=env, cwd=work, timeout=600)
    out, meta, _ = read_out(work / "out.json")
    assert r.returncode == 0 and meta["status"] == "error" and "2025.03" in meta["errors"][-1]
    assert list(meta) == BASE_KEYS + TAIL_KEYS + OUR_KEYS


@pytest.mark.parametrize("stage,root", [("torch", "torch"), ("vendor", "einops")])
def test_torch_or_vendor_import_failure_error_keys(tmp_path, stage, root):
    """F-ice-20 (§1.4, принятое расхождение): у нас torch и вендор ms_pred импортируются в setup_env
    (loader.load_iceberg, дизайн §2.3 шаг 5), раньше записи rdkit / torch / device в meta. Сбой импорта torch или
    вендора (здесь — подставной пакет torch или einops, который бросает ImportError) → status error, в meta нет ни
    одного из ключей 8–10 (rdkit, torch, device) и t_load; out — все null, код 0. Эталон в этих стадиях пишет ключ 8 или
    8–10; ноутбук при error падает на яч.32:18 при любом наборе ключей."""
    pkg, env = facade_layout(tmp_path)
    fake = tmp_path / "planted" / root
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(f"raise ImportError('planted: no {root}')\n")
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "planted"), env["PYTHONPATH"]])
    work = tmp_path / "w"
    work.mkdir()
    (work / "in.json").write_text(json.dumps(e2e_items()))
    r = subprocess.run([sys.executable, str(pkg / "icr_runner.py"), str(pkg), str(work / "in.json"),
                        str(work / "out.json"), "--site", "none", "--any-rdkit", "--icr-stub-pl", "--device", "cpu",
                        "--quiet"], capture_output=True, text=True, env=env, cwd=work, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    out, meta, _ = read_out(work / "out.json")
    assert meta["status"] == "error" and f"planted: no {root}" in meta["errors"][-1]
    assert list(meta) == BASE_KEYS + TAIL_KEYS + OUR_KEYS
    assert meta["n_unsupported"] is None and meta["gen_sha256"] is None
    assert (meta["torch_cpu_capability"] is None) is (stage == "torch")
    assert all(v is None for d in out.values() for v in d.values())


# Подставной корень h5py (необязательный корень §2.3: при сбое импорта его обслуживает absent-заглушка, как и без
# h5py в окружении). Его импорт в loader.load_iceberg идёт на шаге 2 — после замен dgl / torch_scatter, но до
# перенаправления кэша правил (шаг 4) и проверки происхождения (шаг 6); код ниже готовит сбой одного из этих шагов
# и бросает ImportError.
PLANTED_H5PY = {
    # чужая запись ms_pred.* в sys.modules в обход вендора → VendorProvenanceError
    "provenance": "import sys, types\n"
                  "mod = types.ModuleType('ms_pred.planted')\n"
                  "mod.__file__ = {elsewhere!r}\n"
                  "sys.modules['ms_pred.planted'] = mod\n",
    # запрещённым корнем кэша становится /tmp → защита redirect_cache (§2.8) бросает ValueError
    "redirect": "import sys\n"
                "sys.modules['_icr_pkg.patches'].FORBIDDEN_CACHE_ROOT = '/tmp'\n",
}
PLANTED_ERRORS = {"provenance": ("VendorProvenanceError", "ms_pred.planted"),
                  "redirect": ("ValueError", "redirect_cache")}


@pytest.mark.parametrize("stage", sorted(PLANTED_H5PY))
def test_setup_env_step5_other_failures_error_keys(tmp_path, stage):
    """F-ice-22 (§1.4, §10; уточняет F-ice-20): принятое расхождение покрывает сбой любого действия шага 5 setup_env,
    а не только импорт torch и вендора. Здесь падает перенаправление кэша правил (§2.8) или наша проверка
    происхождения вендора → status error, в meta нет ни одного из ключей rdkit / torch / device / t_load; out — все
    null, код 0; строк лога о заглушённых корнях и о каталоге кэша нет (load_iceberg не дошёл до конца). Эталон в
    этих случаях пишет 8–10 (проверки происхождения у него нет)."""
    pkg, env = facade_layout(tmp_path)
    planted = tmp_path / "planted" / "h5py"
    planted.mkdir(parents=True)
    body = PLANTED_H5PY[stage].format(elsewhere=str(tmp_path / "elsewhere" / "planted.py"))
    (planted / "__init__.py").write_text(body + "raise ImportError('planted h5py')\n")
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "planted"), env["PYTHONPATH"]])
    work = tmp_path / "w"
    work.mkdir()
    (work / "in.json").write_text(json.dumps(e2e_items()))
    r = subprocess.run([sys.executable, str(pkg / "icr_runner.py"), str(pkg), str(work / "in.json"),
                        str(work / "out.json"), "--site", "none", "--any-rdkit", "--icr-stub-pl", "--device", "cpu",
                        "--quiet"], capture_output=True, text=True, env=env, cwd=work, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    out, meta, _ = read_out(work / "out.json")
    exc_name, needle = PLANTED_ERRORS[stage]
    assert meta["status"] == "error" and exc_name in meta["errors"][-1] and needle in meta["errors"][-1]
    assert not any(k in meta for k in ENV_KEYS)
    assert list(meta) == BASE_KEYS + TAIL_KEYS + OUR_KEYS
    assert meta["n_unsupported"] is None and meta["gen_sha256"] is None and meta["torch_cpu_capability"] is not None
    assert not any(s in line for line in meta["log_tail"]
                   for s in ("stubbed (absent) modules", "tautomer rules cache dir"))
    assert all(v is None for d in out.values() for v in d.values())
    assert sorted(os.listdir(work)) == ["in.json", "out.json", "out.json.meta.json"]


def test_setup_env_site_path_order(tmp_path):
    """setup_env в подпроцессе: site с маркером '' и без колёс готов; sys.path = [icr/vendor, site, …] без повторов;
    ms_pred — из icr/vendor; строка лога о заглушённых корнях."""
    site = tmp_path / "site"
    site.mkdir()
    (site / ".ice_site_ok").write_text("")
    code = r'''
import argparse, importlib.util, json, sys
ICR, site, pkg = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR + '/__init__.py', submodule_search_locations=[ICR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
import _icr_pkg.api as A
sys.path += [site, A.vendor_root()]
lines = []
v = A.setup_env(argparse.Namespace(pkg=pkg, site=site, any_rdkit=True, icr_stub_pl=True), lines.append)
print(json.dumps(dict(head=sys.path[:2], count=[sys.path.count(site), sys.path.count(A.vendor_root())],
                      vendor=sys.modules['ms_pred'].__file__, lines=lines, v=v)))
'''
    got = run_sub(code, site, tmp_path / "pkg", cwd=tmp_path)
    assert got["head"] == [str(ICR / "vendor"), str(site)] and got["count"] == [1, 1]
    assert got["vendor"] == str(ICR / "vendor" / "ms_pred" / "__init__.py")
    assert got["lines"][0].startswith("site ready") and any(s.startswith("stubbed (absent) modules:")
                                                            for s in got["lines"])
