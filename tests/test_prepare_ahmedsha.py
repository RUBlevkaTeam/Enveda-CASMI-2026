"""scripts/prepare_kaggle_ahmedsha.py: кернел casmi-ahmed-sha (WP11 T15, docs/icr-design.md §4.4) — сборка побайтно равна
пушенной v1, его run.py на фальшивом /kaggle/input, выпуск снимка scripts/ahmed_sha.json и его проверки. Всё offline.
Пушенные файлы и выход v1 лежат вне репозитория ($CASMI_AHSHA_KERNEL, $CASMI_AHSHA_OUT; по умолчанию — scratchpad сессии,
где кернел собирали) — нет их, тест пропускается."""
import ast
import hashlib
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_ahmedsha as pah  # noqa: E402
from prepare_kaggle_glr import GOOD_IMAGE  # noqa: E402

_SCRATCH = Path("/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad")
PUSHED = Path(os.environ.get("CASMI_AHSHA_KERNEL") or _SCRATCH / "ahsha_kernel")   # run.py + kernel-metadata.json v1
OUT_V1 = Path(os.environ.get("CASMI_AHSHA_OUT") or _SCRATCH / "ahsha_out")         # kaggle kernels output v1
C16I_META = ROOT / "artifacts" / "kaggle" / "e006_c16i_kernel" / "kernel-metadata.json"


@pytest.mark.skipif(not (PUSHED / "run.py").is_file() or not (PUSHED / "kernel-metadata.json").is_file(),
                    reason="нет пушенных файлов casmi-ahmed-sha v1 ($CASMI_AHSHA_KERNEL)")
def test_build_matches_pushed(tmp_path):
    """build --user kratosyan = файлы, которые пушились как kratosyan/casmi-ahmed-sha v1, побайтно."""
    d = pah.main(["build", "--user", "kratosyan", "--dir", str(tmp_path / "k")])
    for f in ("run.py", "kernel-metadata.json"):
        assert (d / f).read_bytes() == (PUSHED / f).read_bytes(), f


def test_kernel_contract(tmp_path):
    """run.py: SLUGS = пять датасетов ahmed + приор dmitriigluzdov (для сведения), только чтение, выход ahmed_sha.json;
    метаданные: приватный CPU-кернел без интернета, те же датасеты, образ GOOD_IMAGE."""
    d = pah.build("someone", tmp_path / "k")
    src = (d / "run.py").read_text()
    compile(src, "run.py", "exec")
    slugs = next(ast.literal_eval(n.value) for n in ast.parse(src).body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SLUGS")
    assert slugs == list(pah.AHMED_SLUGS) + [pah.PRIOR_SLUG]
    assert f'"/kaggle/working/{pah.OUTPUT}"' in src and "open(p, \"rb\")" in src and "urllib" not in src
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == f"someone/{pah.SLUG}" and meta["code_file"] == "run.py" and meta["kernel_type"] == "script"
    assert (meta["is_private"], meta["enable_gpu"], meta["enable_internet"]) == (True, False, False)
    assert meta["dataset_sources"] == slugs and meta["kernel_sources"] == [] and meta["competition_sources"] == []
    assert meta["docker_image"] == GOOD_IMAGE


@pytest.mark.skipif(not C16I_META.is_file(), reason="нет собранного e006_c16i_kernel")
def test_ahmed_slugs_cover_c16i():
    """Все датасеты ahmedberatozer, которые монтирует c16i, — ровно AHMED_SLUGS (непинованных нет); приор — тоже там."""
    ds = json.loads(C16I_META.read_text())["dataset_sources"]
    assert sorted(d for d in ds if d.startswith("ahmedberatozer/")) == sorted(pah.AHMED_SLUGS)
    assert pah.PRIOR_SLUG in ds


def _run_kernel(tmp_path, layout="datasets", extra=None):
    """run.py на фальшивом /kaggle/input (пять датасетов ahmed и приор, раскладка layout) → папка выхода (ahmed_sha.json
    и лог в формате Kaggle: JSON-массив строк stdout)."""
    inp, work = tmp_path / "input", tmp_path / "working"
    work.mkdir(parents=True)
    for k, slug in enumerate(list(pah.AHMED_SLUGS) + [pah.PRIOR_SLUG]):
        owner, name = slug.split("/")
        d = inp / "datasets" / owner / name if layout == "datasets" else inp / name
        files = {"a.npy": bytes([k]) * (100 + k), "code/casmi/engine.py": f"# {name}\n".encode()}
        files.update((extra or {}).get(slug, {}))
        for r, b in files.items():
            (d / r).parent.mkdir(parents=True, exist_ok=True)
            (d / r).write_bytes(b)
    src = pah.RUN_PY.replace("/kaggle/input", str(inp)).replace("/kaggle/working/", str(work) + "/")
    assert "/kaggle/" not in src
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(src, "run.py", "exec"), {"__name__": "__main__"})
    (work / pah.LOG).write_text(json.dumps([{"stream_name": "stdout", "time": 0.1, "data": ln + "\n"}
                                            for ln in buf.getvalue().splitlines()]))
    return work


@pytest.mark.parametrize("layout", ["datasets", "flat"])
def test_run_and_release(tmp_path, layout):
    """run.py на фальшивом входе (обе раскладки) → release: только пять датасетов ahmed, {files: {rel: {sha256, bytes}},
    n_files, bytes, seconds}, ссылка на кернел и версию, seconds_total ахмед-части, sha256 входного ahmed_sha.json; лог
    сверен; load_release принимает снимок."""
    out = _run_kernel(tmp_path, layout)
    dest = tmp_path / "ahmed_sha.json"
    rel = pah.main(["release", "--out", str(out), "--version", "3", "--user", "u", "--dest", str(dest)])
    assert json.loads(dest.read_text()) == rel and dest.read_text().endswith("}\n")
    assert list(rel["datasets"]) == list(pah.AHMED_SLUGS) and pah.PRIOR_SLUG not in rel["datasets"]
    assert (rel["kernel"], rel["kernel_version"], rel["log_checked"]) == (f"u/{pah.SLUG}", 3, True)
    assert rel["source_sha256"] == hashlib.sha256((out / pah.OUTPUT).read_bytes()).hexdigest()
    raw = json.loads((out / pah.OUTPUT).read_text())["slugs"]
    for s, d in rel["datasets"].items():
        assert set(d) == {"files", "n_files", "bytes", "seconds"}
        assert d["files"] == {r: {"sha256": v["sha256"], "bytes": v["bytes"]} for r, v in raw[s]["files"].items()}
        assert set(d["files"]) == {"a.npy", "code/casmi/engine.py"} and d["n_files"] == 2
        for r, v in d["files"].items():
            root = Path(raw[s]["root"])
            assert v == {"sha256": hashlib.sha256((root / r).read_bytes()).hexdigest(), "bytes": (root / r).stat().st_size}
    assert rel["n_files"] == 10 and rel["bytes"] == sum(d["bytes"] for d in rel["datasets"].values())
    assert rel["seconds_total"] == round(sum(d["seconds"] for d in rel["datasets"].values()), 1)
    assert pah.load_release(dest) == rel


def test_release_rejects(tmp_path):
    """release: нет выхода, нет датасета ahmed, датасет не найден кернелом, битый sha / n_files / bytes, лог ≠ JSON,
    ворота §4.4 (> 120 с) — ValueError; без лога — снимок с log_checked False."""
    out = _run_kernel(tmp_path)
    good = json.loads((out / pah.OUTPUT).read_text())

    def rel_of(mut=None, log=True):
        d = tmp_path / f"o{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        data = json.loads(json.dumps(good))
        if mut:
            mut(data["slugs"])
        (d / pah.OUTPUT).write_text(json.dumps(data))
        if log:
            (d / pah.LOG).write_text((out / pah.LOG).read_text())
        return pah.release(d, "kratosyan", 1, dest=None)

    assert rel_of()["log_checked"] is True and rel_of(log=False)["log_checked"] is False
    with pytest.raises(ValueError, match="нет"):
        pah.release(tmp_path / "none", "kratosyan", 1, dest=None)
    s0 = pah.AHMED_SLUGS[0]
    for mut, match in ((lambda s: s.pop(s0), "нет датасетов"),
                       (lambda s: s[s0].update(root=None), "не найден"),
                       (lambda s: s[s0]["files"]["a.npy"].update(sha256="x"), "нет sha256"),
                       (lambda s: s[s0].update(n_files=3), "n_files"),
                       (lambda s: s[s0].update(bytes=1), "bytes"),
                       (lambda s: s[s0]["files"]["a.npy"].update(sha256="0" * 64), "лог")):
        with pytest.raises(ValueError, match=match):
            rel_of(mut)
    with pytest.raises(ValueError, match="ворота"):
        rel_of(lambda s: s[s0].update(seconds=121.0))
    assert rel_of(lambda s: s[pah.PRIOR_SLUG].update(seconds=500.0))["seconds_total"] < pah.GATE_S   # приор не в счёт


def test_load_release_rejects(tmp_path):
    """load_release: нет файла, не те датасеты, битый sha / source_sha256 / ссылка на кернел — ValueError."""
    out = _run_kernel(tmp_path)
    rel = pah.release(out, "kratosyan", 1, dest=None)
    with pytest.raises(ValueError, match="нет"):
        pah.load_release(tmp_path / "none.json")
    s0 = pah.AHMED_SLUGS[0]
    for mut, match in ((lambda r: r["datasets"].pop(s0), "датасеты"),
                       (lambda r: r["datasets"].update({"x/y": r["datasets"][s0]}), "датасеты"),
                       (lambda r: r["datasets"][s0]["files"]["a.npy"].update(bytes="1"), "bytes"),
                       (lambda r: r.update(source_sha256="x"), "source_sha256"),
                       (lambda r: r.update(kernel="u/other"), "kernel"),
                       (lambda r: r.update(n_files=1), "n_files")):
        bad = json.loads(json.dumps(rel))
        mut(bad)
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):
            pah.load_release(tmp_path / "bad.json")


def test_committed_release():
    """scripts/ahmed_sha.json: kratosyan/casmi-ahmed-sha v1, пять датасетов ahmed, 95 файлов, ахмед-часть ≤ 120 с (§4.4)."""
    rel = pah.load_release()
    assert (rel["kernel"], rel["kernel_version"], rel["log_checked"]) == ("kratosyan/casmi-ahmed-sha", 1, True)
    assert list(rel["datasets"]) == list(pah.AHMED_SLUGS)
    assert {s: d["n_files"] for s, d in rel["datasets"].items()} == {
        "ahmedberatozer/casmi26-fpnet-full1": 1, "ahmedberatozer/casmi26-pubchem-tier": 3,
        "ahmedberatozer/casmi26-v2-pool": 7, "ahmedberatozer/casmi26-v3-models": 18,
        "ahmedberatozer/casmi26-v4b-models": 66}
    assert rel["n_files"] == 95 and rel["seconds_total"] <= pah.GATE_S
    # docs/compliance-2026-10-23.md §1: начала sha256 весов (= README casmi26-training-code)
    f = {s.split("/")[1]: d["files"] for s, d in rel["datasets"].items()}
    for ds, r, head in (("casmi26-fpnet-full1", "fpnet_full1.pt", "d13a3611"), ("casmi26-v3-models", "fpnet_0.pt",
                        "edccf479"), ("casmi26-v4b-models", "fe_A.pt", "edccf479"),
                        ("casmi26-v4b-models", "fpnet_0.pt", "edccf479"), ("casmi26-v3-models", "fpnet_1.pt", "6f60a22b"),
                        ("casmi26-v4b-models", "fe_B.pt", "6f60a22b"), ("casmi26-v4b-models", "fe_D.pt", "8ae5bee2"),
                        ("casmi26-v4b-models", "ranker_v4b.pkl", "6172e926"),
                        ("casmi26-v4b-models", "code/fe_v4/res/derivation/prior_tables.pkl", "21790581"),
                        ("casmi26-v4b-models", "code/fe_v4/res/fragnet/stageA.npz", "3a501ecb"),
                        ("casmi26-v4b-models", "code/fe_v4/res/fragnet/stageB.txt", "6916c25c")):
        assert f[ds][r]["sha256"].startswith(head), (ds, r)


@pytest.mark.skipif(not (OUT_V1 / pah.OUTPUT).is_file(), reason="нет выхода casmi-ahmed-sha v1 ($CASMI_AHSHA_OUT)")
def test_committed_release_is_v1_output():
    """scripts/ahmed_sha.json = release выхода v1 (и лог v1 сверен с JSON)."""
    assert pah.release(OUT_V1, "kratosyan", 1, dest=None) == pah.load_release()


def test_notebook_gate(tmp_path):
    """Ворота §4.4 на машине ноутбука — по строке блока AHMED-SHA в логе коммита (текст или JSON-поток Kaggle): одна строка,
    N / B / начало sha256 пинов = снимку; T ≤ 120 с — ok, больше — ok False и gate выходит с кодом 1."""
    rel = pah.load_release()
    line = lambda t, n=rel["n_files"], p=rel["source_sha256"][:12]: (  # noqa: E731
        f"AHMED-SHA OK: {n} files, {rel['bytes']} bytes, {t} s (pins {p})")
    log = tmp_path / "c16i.log"
    log.write_text(json.dumps([{"stream_name": "stdout", "time": 30.1, "data": "rdkit 2026.03.3\n"},
                               {"stream_name": "stdout", "time": 110.4, "data": line("80.2") + "\n"}]))
    assert pah.notebook_gate(log) == {"n_files": 95, "bytes": rel["bytes"], "seconds": 80.2, "gate_s": 120.0, "ok": True}
    log.write_text("x\n" + line("120.0") + "\n")
    assert pah.notebook_gate(log)["ok"] is True
    log.write_text(line("141.7") + "\n")
    assert pah.notebook_gate(log)["ok"] is False
    with redirect_stdout(io.StringIO()), pytest.raises(SystemExit):
        pah.main(["gate", "--log", str(log)])
    for text, match in (("rdkit\n", "строк «AHMED-SHA OK» 0"), (line("1.0") + "\n" + line("2.0") + "\n", "строк «AHMED-SHA OK» 2"),
                        (line("1.0", n=94) + "\n", "≠ снимку"), (line("1.0", p="0" * 12) + "\n", "≠ снимку")):
        log.write_text(text)
        with pytest.raises(ValueError, match=match):
            pah.notebook_gate(log)
