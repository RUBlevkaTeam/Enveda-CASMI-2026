"""scripts/prepare_kaggle_icr.py: датасет casmi-icr (раскладка, манифест, имена, NOTICE, снимок выпуска) и replay-кернел
casmi-icr-replay (исходник компилируется, метаданные с --s7 и без, срез кода N1, помощники кода кернела).

Тесты, которым нужен собранный ноутбук c16h (цели find(), glb_core / glb_driver, код N1), без него пропускаются; цели
find() тогда — короткий список FAKE_TARGETS."""
import ast
import glob
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_glr as glr  # noqa: E402
import prepare_kaggle_icr as pkg  # noqa: E402

HAVE_NB = pkg.C16H_NB.exists()
needs_nb = pytest.mark.skipif(not HAVE_NB, reason="нет собранного ноутбука c16h (artifacts)")
FAKE_TARGETS = ["MANIFEST.json", "test.parquet", "pool_*.npy", "rdkit-*.whl", "ice_runner.py", "glacier.pt"]
STDLIB_TOP = {"fnmatch", "glob", "hashlib", "importlib", "json", "math", "os", "platform", "re", "shutil", "subprocess",
              "sys", "time", "traceback"}


@pytest.fixture(scope="module")
def targets():
    return pkg.scan_targets() if HAVE_NB else list(FAKE_TARGETS)


@pytest.fixture(scope="module")
def built(tmp_path_factory, targets):
    return pkg.build_dataset("someone", out=tmp_path_factory.mktemp("icr") / "ds", targets=targets)


def source_files() -> dict[str, Path]:
    """Файлы пакета src/casmi/icr так, как они должны лечь в icr/ датасета (симлинки — по своим именам)."""
    out = {}
    for cur, dirs, names in os.walk(pkg.SRC, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for n in names:
            p = Path(cur, n)
            rel = p.relative_to(pkg.SRC).as_posix()
            if rel != "facade.py" and p.suffix != ".pyc":
                out[rel] = p
    return out


# ------------------------------------------------------------------------------------------------ датасет ----
def test_dataset_layout_and_manifest(built):
    assert sorted(p.name for p in built.iterdir()) == [pkg.PACK, "dataset-metadata.json"]
    d = built / pkg.PACK
    raw = (d / pkg.MANIFEST).read_text()
    man = json.loads(raw)
    assert set(man) == {"format", "files"} and man["format"] == 1
    assert raw == json.dumps(man, indent=1, sort_keys=True) + "\n"
    files = man["files"]
    on_disk = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {pkg.MANIFEST}
    assert set(files) == on_disk
    for rel, h in files.items():
        b = (d / rel).read_bytes()
        assert h == {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    assert not [p for p in d.rglob("*") if p.is_symlink()]                         # симлинки разыменованы
    assert {"icr_facade.py", "LICENSE", "NOTICE.md", "icr/api.py", "icr/core.py", "icr/fuse.py", "icr/selfcheck.py",
            "icr/pins.py", "icr/_glr/api.py", "icr/_glr/kernels.py", "icr/_glr/LICENSE-MIT-ahmedberatozer.txt",
            "icr/vendor/LICENSE-ms-pred", "icr/vendor/NOTICE.md", "icr/vendor/ms_pred/iceberg/gen_model.py",
            "icr/vendor/ms_pred/magma/run_magma.py"} <= set(files)
    assert "icr/facade.py" not in files and "icr/_glr/msp.py" not in files
    assert not any("__pycache__" in r or r.endswith((".pyc", ".pyo")) or "/tests/" in r
                   or Path(r).name.startswith("test_") for r in files)
    assert not any(".whl" in r or Path(r).name in glr.FORBIDDEN for r in files)


def test_dataset_files_equal_sources(built):
    """icr/** — побайтные копии src/casmi/icr (симлинки _glr и vendor — по целям), фасад — facade.py."""
    d = built / pkg.PACK
    files = json.loads((d / pkg.MANIFEST).read_text())["files"]
    src = source_files()
    assert {r[len("icr/"):] for r in files if r.startswith("icr/")} == set(src)
    for rel, p in src.items():
        assert (d / "icr" / rel).read_bytes() == p.resolve().read_bytes(), rel
    assert (d / pkg.FACADE).read_bytes() == (pkg.SRC / "facade.py").read_bytes()
    for name in ("api.py", "conds.py", "core.py", "kernels.py", "peaks.py", "pins.py", "__init__.py"):
        assert (d / "icr" / "_glr" / name).read_bytes() == (pkg.GLR_SRC / name).read_bytes()


def test_license_notice_metadata(built):
    d = built / pkg.PACK
    assert (d / "LICENSE").read_text() == glr.LICENSE and "RUBlevka" in glr.LICENSE
    notice = (d / "NOTICE.md").read_text()
    files = json.loads((d / pkg.MANIFEST).read_text())["files"]
    assert pkg.MS_PRED_COMMIT in notice and "clean-room" in notice and "LICENSE-MIT-ahmedberatozer.txt" in notice
    assert "kratosyan/casmi-iceberg-ckpt" in notice and "kratosyan/casmi-sim-wheels" in notice      # не от --user
    pins = pkg._ns_literals(pkg.SRC / "pins.py")
    assert pins["ICR_GEN_SHA256"] in notice and pins["ICR_INTEN_SHA256"] in notice
    for rel, h in files.items():                       # таблицы sha: вендор (без его NOTICE.md) и _glr
        if rel.startswith(("icr/vendor/", "icr/_glr/")) and rel != "icr/vendor/NOTICE.md":
            name = rel.split("/", 2)[2]
            assert f"| `{name}` | `{h['sha256']}` | {h['bytes']} |" in notice, rel
    meta = json.loads((built / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/casmi-icr" and meta["title"] == "casmi-icr" and meta["isPrivate"] is True


def test_check_names_catches_planted(targets):
    planted = ["icr/ice_runner.py", "icr/MANIFEST.json", "icr/vendor/MANIFEST.json/x.py", "icr/x/TEST.Parquet",
               "w/rdkit-2025.3.6-cp312.whl.ice", "a.whl", "icr/pool_lsid.npy", "glacier.pt"]
    for rel in planted:
        assert pkg.name_problems([rel], targets), rel
        with pytest.raises(SystemExit):
            pkg.check_names({rel: {}}, targets)
    clean = ["icr_facade.py", "icr/fuse.py", "icr/_glr/api.py", "NOTICE.md", "LICENSE",
             "icr/vendor/ms_pred/__init__.py"]
    assert pkg.name_problems(clean, targets) == []
    pkg.check_names({r: {} for r in clean}, targets)


def test_build_stops_on_planted_name(tmp_path, targets):
    src = tmp_path / "icr"
    shutil.copytree(pkg.SRC, src, ignore=shutil.ignore_patterns("__pycache__"))     # симлинки → файлы
    (src / "vendor" / "ms_pred" / "Test.parquet").write_text("x")
    with pytest.raises(SystemExit, match="Test.parquet"):
        pkg.build_dataset("someone", out=tmp_path / "ds", targets=targets, src=src)
    (src / "vendor" / "ms_pred" / "Test.parquet").unlink()
    (src / "vendor" / "rdkit-1.whl").write_text("x")
    with pytest.raises(SystemExit, match="whl"):
        pkg.build_dataset("someone", out=tmp_path / "ds", targets=targets, src=src)


def test_tests_in_source_are_not_shipped(tmp_path, targets):
    src = tmp_path / "icr"
    shutil.copytree(pkg.SRC, src, ignore=shutil.ignore_patterns("__pycache__"))
    (src / "test_planted.py").write_text("x = 1\n")
    (src / "tests").mkdir()
    (src / "tests" / "a.py").write_text("x = 1\n")
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "api.cpython-312.pyc").write_bytes(b"\0")
    d = pkg.build_dataset("someone", out=tmp_path / "ds", targets=targets, src=src) / pkg.PACK
    files = json.loads((d / pkg.MANIFEST).read_text())["files"]
    assert not any("test" in Path(r).name or "__pycache__" in r for r in files)


def test_manifest_deterministic(tmp_path, targets):
    a = pkg.build_dataset("someone", out=tmp_path / "a", targets=targets) / pkg.PACK
    b = pkg.build_dataset("someone", out=tmp_path / "b", targets=targets) / pkg.PACK
    assert (a / pkg.MANIFEST).read_bytes() == (b / pkg.MANIFEST).read_bytes()
    assert (a / "NOTICE.md").read_bytes() == (b / "NOTICE.md").read_bytes()
    assert pkg.release_info(a) == pkg.release_info(b)
    assert "UTC" not in (a / pkg.MANIFEST).read_text() and "2026-" not in (a / "NOTICE.md").read_text()


def test_icr_snapshot_current(tmp_path, targets):
    """scripts/icr_release.json (пины --own-ice) соответствует текущему src/casmi/icr: иначе выпустить новую версию
    casmi-icr (prepare_kaggle_icr.py dataset --release, datasets version) и пересобрать replay / c16i."""
    rel = json.loads(pkg.RELEASE.read_text())
    assert set(rel) == {"manifest_sha256", "facade_sha256", "n_files", "bytes"}
    d = pkg.build_dataset("someone", out=tmp_path / "ds", targets=targets) / pkg.PACK
    files = json.loads((d / pkg.MANIFEST).read_text())["files"]
    assert rel["manifest_sha256"] == hashlib.sha256((d / pkg.MANIFEST).read_bytes()).hexdigest()
    assert rel["facade_sha256"] == files[pkg.FACADE]["sha256"]
    assert (rel["n_files"], rel["bytes"]) == (len(files), sum(f["bytes"] for f in files.values()))


@needs_nb
def test_find_targets_scan_of_c16h():
    t = pkg.scan_targets()
    assert {"test.parquet", "ice_runner.py", "MANIFEST.json", "gl_runner.py"} <= set(t)
    assert pkg.name_problems(["icr/x/" + n.replace("*", "a") for n in t], t)


# ------------------------------------------------------------------------------------------------- replay ----
def minimal_cfg(**kw):
    cfg = {"s7": False, "find_targets": list(FAKE_TARGETS), "forbidden": sorted(glr.FORBIDDEN),
           "all_slugs": ["casmi-icr", "casmi26-e006-c16h", pkg.COMPETITION], "competition": pkg.COMPETITION,
           "max_hours": 11.5, "ref_runner_prefix": pkg.REF_RUNNER_PREFIX, "mem_ratio": 1.10, "speed_ratio": 0.95}
    cfg.update(kw)
    return cfg


def test_replay_source_compiles_stdlib_only():
    src = pkg.replay_source(minimal_cfg())
    assert "__CONFIG__" not in src
    tree = ast.parse(src)
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0])
    assert top <= STDLIB_TOP, top - STDLIB_TOP                  # pandas / numpy — только внутри стадий
    last = tree.body[-1]
    assert isinstance(last, ast.If) and "__main__" in ast.unparse(last.test)
    ns = pkg.replay_ns(minimal_cfg())
    compile(ns["TRACE"], "icr_trace.py", "exec")
    assert ns["STAGES"] == ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")


@pytest.fixture(scope="module")
def cfg(targets):
    if not HAVE_NB:
        pytest.skip("нет собранного ноутбука c16h (artifacts)")
    return pkg.replay_cfg("someone", check_release=False, targets=targets)


@needs_nb
@pytest.mark.parametrize("s7", [False, True])
def test_replay_metadata(tmp_path, targets, s7):
    d = pkg.build_replay("someone", s7=s7, out=tmp_path / "k", check_release=False, targets=targets)
    assert sorted(p.name for p in d.iterdir()) == ["kernel-metadata.json", "run.py"]
    compile((d / "run.py").read_text(), "run.py", "exec")
    m = json.loads((d / "kernel-metadata.json").read_text())
    assert m["id"] == "someone/casmi-icr-replay" and m["code_file"] == "run.py" and m["kernel_type"] == "script"
    assert m["is_private"] is True and m["enable_gpu"] is True and m["enable_internet"] is False
    assert m["machine_shape"] == "NvidiaTeslaT4" and m["docker_image"] == glr.GOOD_IMAGE
    assert m["competition_sources"] == [pkg.COMPETITION]
    want_ds = {"someone/casmi-icr", "someone/casmi-glr"} | ({pkg.ICEBERG_DS} if s7 else set())
    assert set(m["dataset_sources"]) == want_ds
    ks = set(m["kernel_sources"])
    assert {"someone/casmi-iceberg-ckpt", "someone/casmi-sim-wheels", "someone/casmi-glacier-ckpt"} <= ks
    assert {f"someone/{slug}" for slug, _ in pkg.REF_KERNELS.values()} <= ks
    assert {f"someone/{s}" for s in pkg.S5_KERNELS.values()} <= ks
    sources = json.dumps(m["dataset_sources"] + m["kernel_sources"])
    assert ("casmi26-iceberg" in sources) == s7 and "casmi26-glacier\"" not in sources
    assert ("'s7': True" in (d / "run.py").read_text()) == s7


@needs_nb
def test_replay_cfg(cfg, targets):
    assert cfg["ice_classes"] == ["c16h", "c13", "c14", "m11", "m12", "m14"]
    assert cfg["n1_classes"] == ["c16h", "c13", "c15", "m13"] and set(cfg["s2_classes"]) == set(pkg.REF_KERNELS)
    assert cfg["ref_kernels"]["c16h"] == "casmi26-e006-c16h" and cfg["expect"]["c16h"]["gl_work/gl_out.json"] \
        .startswith("d0d5d6a5")
    assert cfg["gate_inputs"] == ["casmi-icr", "casmi-iceberg-ckpt", "casmi-sim-wheels"]
    assert cfg["find_targets"] == sorted(targets) and cfg["pl_modes"] == ["real", "stub"]
    assert cfg["pip_preseed"] == ["install", "-q", "--no-index", "--no-deps", "--no-compile",
                                  "--disable-pip-version-check", "--upgrade"]
    assert (cfg["s1_budget"], cfg["s6_budget"], cfg["smoke_n"]) == (300.0, 5400.0, 12)
    assert cfg["n1_sha"] == {"glb_core.py": glr.N1_CORE_SHA256, "glb_driver.py": glr.N1_DRIVER_SHA256}
    pins = pkg._ns_literals(pkg.SRC / "pins.py")
    assert cfg["ckpt_sha256"] == {"gen": pins["ICR_GEN_SHA256"], "inten": pins["ICR_INTEN_SHA256"]}
    sw = json.loads(pkg.SIMWHEELS_RELEASE.read_text())
    assert cfg["wheels_manifest_sha256"] == sw["manifest_sha256"]
    assert cfg["glr_manifest_sha256"] == json.loads(glr.RELEASE.read_text())["manifest_sha256"]
    assert pkg.replay_source(cfg) == pkg.replay_source(pkg.replay_cfg("someone", check_release=False, targets=targets))


@needs_nb
def test_n1_programs_from_notebooks(cfg):
    """Срез кода N1 из ноутбуков c16h / c13 / c15 / m13: функции n1_*, константы и операторы от _n1_items_all до
    _n1_run; свободные имена — только то, что даёт run.py."""
    assert set(cfg["n1_prog_of"]) <= set(pkg.N1_CLASSES) and "c16h" in cfg["n1_prog_of"]
    for h, text in cfg["n1_prog"].items():
        assert hashlib.sha256(text.encode()).hexdigest() == h
        tree = ast.parse(text)
        names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert names == list(pkg.N1_FUNCS)
        assigned = set().union(*(pkg._assigned(n) for n in tree.body if isinstance(n, ast.Assign)))
        assert {"N1_ARM", "N1_GAP_GUARD", "_n1_items_all", "_n1_run"} <= assigned
        assert pkg._free_names(tree) <= pkg.N1_FREE


def fake_nb(path: Path, cells: list[str]) -> Path:
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": c} for c in cells], "metadata": {},
                                "nbformat": 4, "nbformat_minor": 5}))
    return path


N1_CELL = '''N1_ARM = 'A'
N1_COMPLEMENT = False
N1_GAP_GUARD, N1_GAP_LEFT = True, set()
def n1_ice_finite(x):
    return 0
def n1_complement(s, i):
    return s, set()
def n1_gap_guard(s, i):
    return n1_complement(s, i)[0], set()
def n1_select(items, K):
    return [it for it in items if it['spectra']], {'n1': 0}
def n1_synthetic_te(te_df, mids, K):
    return te_df, {}
def n1_check_proxies(x, ref, K):
    return 0
def unrelated():
    return 1
try:
    import math
    _n1_items_all = ice_fuse.build_ice_input(te, cands, covered_only=False)
    _n1_items, N1_STATS = n1_select(_n1_items_all, N1K)
    _n1_gk, N1_GAP_LEFT = n1_gap_guard({it['mid']: it for it in _n1_items}, ICE_SCORES)
    _n1_run = [it for it in _n1_items if it['mid'] in _n1_gk]
    print('after')
except Exception as e:
    print(e)
'''


def test_n1_program_slice_synthetic(tmp_path):
    text = pkg.n1_program(fake_nb(tmp_path / "a.ipynb", ["x = 1", N1_CELL]))
    assert "unrelated" not in text and "after" not in text and "import math" not in text
    assert "_n1_run = " in text and text.index("N1_ARM") < text.index("def n1_ice_finite")

    class Fuse:
        @staticmethod
        def build_ice_input(te, cands, covered_only=True):
            return [{"mid": m, "spectra": [1] if m != "b" else [], "cands": c} for m, c in cands.items()]

    ns = {"ice_fuse": Fuse, "te": None, "cands": {"a": ["C"], "b": ["O"]}, "N1K": None, "ICE_SCORES": {}}
    exec(compile(text, "n1", "exec"), ns)
    assert ns["_n1_run"] == [{"mid": "a", "spectra": [1], "cands": ["C"]}]
    with pytest.raises(SystemExit, match="GL covered"):
        pkg.n1_program(fake_nb(tmp_path / "b.ipynb", [N1_CELL + "\n_gc_z = 1\n"]))
    with pytest.raises(SystemExit, match="unknown_name"):
        pkg.n1_program(fake_nb(tmp_path / "c.ipynb", [N1_CELL.replace("ice_fuse.build", "unknown_name.build")]))
    with pytest.raises(SystemExit, match="n1_check_proxies"):
        pkg.n1_program(fake_nb(tmp_path / "d.ipynb", [N1_CELL.replace("def n1_check_proxies", "def other")]))


@pytest.fixture
def kernel_ns(tmp_path, monkeypatch):
    """Код кернела как модуль; /kaggle/input → tmp_path/in, выход и /tmp — в tmp_path."""
    monkeypatch.setenv("ICR_REPLAY_INPUT", str(tmp_path / "in"))
    monkeypatch.setenv("ICR_REPLAY_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("ICR_REPLAY_WORK", str(tmp_path / "work"))
    (tmp_path / "in").mkdir()
    return pkg.replay_ns(minimal_cfg())


def touch(p: Path, text="x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_kernel_find_like_notebook_glob(tmp_path, kernel_ns):
    """find / find_all кернела = glob('/kaggle/input/**/<шаблон>', recursive=True) ноутбука (кратчайший путь первым),
    по симлинкам каталогов, без зацикливания; mount_roots — каталоги известных слагов."""
    inp = tmp_path / "in"
    touch(inp / "datasets" / "u" / "casmi-icr" / "casmi_icr" / "icr_manifest.json")
    touch(inp / "casmi26-e006-c16h" / "ice_work" / "ice_in.json")
    touch(inp / "casmi26-e006-c16h" / "ice_site" / "rdkit" / "x.py")
    touch(inp / "competitions" / pkg.COMPETITION.lower() / "test.parquet")
    touch(inp / "other" / "deep" / "casmi-icr" / "icr_manifest.json")
    (inp / "loop").mkdir()
    (inp / "loop" / "self").symlink_to(inp / "loop", target_is_directory=True)
    (inp / "link-c16h").symlink_to(inp / "casmi26-e006-c16h", target_is_directory=True)
    ns = kernel_ns
    for pattern in ("casmi-icr/**/icr_manifest.json", "ice_work/ice_in.json", "test.parquet", "rdkit/*.py", "*.json"):
        want = sorted(glob.glob(str(inp / "**" / pattern), recursive=True))
        got = ns["find_all"](pattern)
        assert set(want) <= set(got), pattern            # glob не заходит в петлю; кернел — тоже, но видит всё
        assert got == sorted(got, key=lambda p: (len(p), p))
    assert ns["find"]("casmi-icr/**/icr_manifest.json").endswith("datasets/u/casmi-icr/casmi_icr/icr_manifest.json") \
        or ns["find"]("casmi-icr/**/icr_manifest.json").endswith("other/deep/casmi-icr/icr_manifest.json")
    with pytest.raises(FileNotFoundError):
        ns["find"]("casmi-icr/**/nothing.json")
    roots = ns["mount_roots"]()
    assert roots["casmi-icr"].endswith("datasets/u/casmi-icr") and roots["casmi26-e006-c16h"].endswith(
        "casmi26-e006-c16h") and roots[pkg.COMPETITION].endswith(pkg.COMPETITION.lower())
    assert ns["test_parquet"]().endswith(f"{pkg.COMPETITION.lower()}/test.parquet")


def test_kernel_name_hits(tmp_path, kernel_ns):
    root = tmp_path / "in" / "casmi-sim-wheels"
    for rel in ("wheels/rdkit-2025.3.6-cp312.whl.ice", "licenses/rdkit/LICENSE.md", "NOTICE.md"):
        touch(root / rel)
    assert kernel_ns["name_hits"](str(root)) == []
    for rel in ("wheels/rdkit-2025.3.6-cp312.whl", "x/Test.Parquet", "MANIFEST.json/a.txt", "pool_lsid.npy"):
        touch(root / rel)
    hits = kernel_ns["name_hits"](str(root))
    assert {h.split(":")[0] for h in hits} == {"wheels/rdkit-2025.3.6-cp312.whl", "x/Test.Parquet",
                                              "MANIFEST.json/a.txt", "pool_lsid.npy"}


def ref_dir(tmp_path: Path, out: dict, meta: dict) -> Path:
    d = tmp_path / "ref" / "ice_work"
    d.mkdir(parents=True)
    (d / "ice_in.json").write_text(json.dumps([{"mid": "m1", "spectra": [], "cands": list(out["m1"])}]))
    (d / "ice_out.json").write_text(json.dumps(out))
    (d / "ice_out.json.meta.json").write_text(json.dumps(meta))
    return d


def test_kernel_judge_and_diff_keys_only(tmp_path, kernel_ns):
    ns = kernel_ns
    out = {"m1": {"CCO": 0.25, "CCN": None, "c1ccccc1": 0.5}}
    meta = {"status": "ok", "n_mols": 1, "n_mols_scored": 1, "n_mols_covered": 1, "n_cands": 3, "n_scored": 2,
            "errors": [], "rdkit": "2025.03.6", "torch": "2.10.0+cu128", "device": "cuda", "pred_per_s": 40.0,
            "max_mem_gb": 3.8}
    d = ref_dir(tmp_path, out, meta)
    ours = tmp_path / "ours"
    ours.mkdir()
    shutil.copyfile(d / "ice_in.json", ours / "ice_in.json")
    shutil.copyfile(d / "ice_out.json", ours / "ice_out.json")
    r = {"fin": str(ours / "ice_in.json"), "fout": str(ours / "ice_out.json"),
         "in_sha": ns["sha256"](ours / "ice_in.json"), "out_sha": ns["sha256"](ours / "ice_out.json"),
         "meta": dict(meta, n_unsupported=0, pred_per_s=39.0, max_mem_gb=4.1), "seconds": 1.0}
    c = ns["judge_ice"](r, str(d))
    assert c["pass"] and c["byte_equal"] and c["mem_ok"] and c["speed_ok"]
    assert not ns["judge_ice"](dict(r, meta=dict(r["meta"], max_mem_gb=4.3)), str(d))["pass"]       # > 1.10 ×
    assert not ns["judge_ice"](dict(r, meta=dict(r["meta"], pred_per_s=37.0)), str(d))["pass"]      # < 0.95 ×
    assert not ns["judge_ice"](dict(r, meta=dict(r["meta"], n_unsupported=1)), str(d))["pass"]
    assert not ns["judge_ice"](dict(r, meta=dict(r["meta"], rdkit="2026.03.3")), str(d))["pass"]
    (ours / "ice_out.json").write_text(json.dumps({"m1": {"CCO": 0.25000001, "CCN": 0.1, "c1ccccc1": 0.5}}))
    c = ns["judge_ice"](dict(r, out_sha=ns["sha256"](ours / "ice_out.json")), str(d))
    assert not c["pass"] and c["diff"]["n_diff"] == 2 and c["diff"]["nulls_mismatch"] == 1
    assert c["diff"]["keys"] == ["m1|CCO", "m1|CCN"]
    assert "0.25" not in json.dumps(c["diff"]["keys"])                  # ключи без значений


def test_kernel_verdict(kernel_ns):
    ns = kernel_ns
    st = ns["RES"]["stages"]
    for k in ("S0", "S1", "S2", "S3", "S4", "S6"):
        st[k] = {"status": "PASS"}
    st["S5"], st["S7"] = {"status": "NODATA"}, {"status": "SKIP"}
    assert ns["verdict"]()[0] == "PASS"
    st["S5"] = {"status": "SKIP"}
    assert ns["verdict"]()[0] == "FAIL"
    st["S5"] = {"status": "PASS"}
    st["S6"] = {"status": "FAIL"}
    assert ns["verdict"]() == ("FAIL", {**{k: "PASS" for k in ("S0", "S1", "S2", "S3", "S4", "S5")}, "S6": "FAIL",
                                        "S7": "SKIP"})
    st["S6"] = {"status": "PASS"}
    st["S5"] = {"status": "INCONCLUSIVE"}                               # раннер эталона S5 не подтверждён
    assert ns["verdict"]()[0] == "PASS"
    st["S5"] = {"status": "PASS"}
    ns["CFG"]["s7"] = True
    assert ns["verdict"]()[0] == "FAIL"                                  # --s7 заказан, но S7 не прошёл
    st["S7"] = {"status": "PASS"}
    assert ns["verdict"]()[0] == "PASS"


def test_kernel_s5_gates_only_same_runner(tmp_path, kernel_ns):
    """S5: в ворота входят только источники с provenance 'match' (sha раннера эталона = c16h). Провал на источнике с
    provenance 'unknown' остаётся в отчёте (gate False), стадия — INCONCLUSIVE, вердикт от неё не зависит."""
    ns = kernel_ns
    ns["CFG"].update(s5_budget=5400.0, max_hours=11.5)
    ns["CTX"]["ready"] = True
    ok_meta = {"status": "ok", "seconds": 100.0}

    def world(prov):
        ns["CTX"]["s5"] = {name: {"slug": f"casmi26-{name}", "mounted": True, "ice_dir": str(tmp_path / name),
                                  "meta": ok_meta, "runner": p} for name, p in prov.items()}

    verdicts = {"bench-m7h": False, "clean-m6-pseudo": True}         # bench-m7h — побайтно не совпал

    def fake_judge(r, ref_dir, speed=True, **kw):
        good = verdicts[os.path.basename(ref_dir)]
        return {"byte_equal": good, "speed_ok": True, "n_unsupported": 0, "pass": good, "ref_meta": {},
                "meta": {}, "speed_ratio": 1.0, "in_equal": True}

    ns["run_ours"] = lambda tag, fin, extra, budget, trace=None: {"out_sha": "x", "meta": {}, "seconds": 1.0}
    ns["judge_ice"] = fake_judge
    ns["save_report"] = lambda: None

    def run():
        ns["run_stage"]("S5", ns["stage_s5"])
        return ns["RES"]["stages"]["S5"]
    world({"bench-m7h": "unknown", "clean-m6-pseudo": "unknown"})
    st = run()
    assert st["status"] == "INCONCLUSIVE" and st["ungated"] == ["bench-m7h", "clean-m6-pseudo"] and st["gated"] == []
    assert st["rows"]["bench-m7h"]["pass"] is False and st["rows"]["bench-m7h"]["gate"] is False
    assert "bench-m7h" in st["reason"] and "provenance unknown" in st["reason"]
    ns["RES"]["stages"].clear()
    world({"bench-m7h": "unknown", "clean-m6-pseudo": "match"})
    st = run()
    assert st["status"] == "PASS" and st["gated"] == ["clean-m6-pseudo"] and "bench-m7h" in st["reason"]
    ns["RES"]["stages"].clear()
    world({"bench-m7h": "match", "clean-m6-pseudo": "match"})
    assert run()["status"] == "FAIL"


def test_kernel_s6_forecast(kernel_ns):
    """S6: прогноз на 400 молекул — по своему времени на входе (t_load + остальное × 400 / n_mols); отношение скоростей —
    только к эталону на том же входе; отношение к pred/s коммита c16h — для сведения, в ворота не входит."""
    ns = kernel_ns
    ns["CFG"].update(ref_est_400_s=4100.0, forecast_ratio=1.05, ref_pred_per_s=41.26)
    f = ns["s6_forecast"]
    # синтетика 400 молекул: 3000 с своего времени — ворота проходят, хотя pred/s вдвое ниже коммита c16h
    got = f({"seconds": 3000.0, "t_load": 30.0, "pred_per_s": 20.0}, 3100.0, 400)
    assert got["forecast_basis"] == "own_timing" and got["forecast_400_s"] == 3000.0 and got["forecast_ok"] is True
    assert got["info_vs_commit_speed_400_s"] == round(4100.0 * 41.26 / 20.0, 1)    # 8458.7 с — только сведения
    # 300 молекул за 3300 с: (3300 − 30) × 400 / 300 + 30 = 4390 > 4305 — FAIL, хотя pred/s выше коммита
    got = f({"seconds": 3300.0, "t_load": 30.0, "pred_per_s": 60.0}, 3400.0, 300)
    assert got["forecast_400_s"] == 4390.0 and got["forecast_ok"] is False
    # без seconds в meta — время прогона целиком
    assert f({"pred_per_s": 10.0}, 2000.0, 200)["forecast_400_s"] == 4000.0
    # эталон на том же входе: перенос его оценки отношением скоростей
    got = f({"seconds": 9999.0, "t_load": 0.0, "pred_per_s": 40.0}, 9999.0, 400, ref_sp=41.0)
    assert got["forecast_basis"] == "same_input_ref" and got["forecast_400_s"] == 4202.5
    assert got["forecast_ok"] is True and got["forecast_own_400_s"] == 9999.0
    assert f({}, None, 400)["forecast_ok"] is False
    ns["CTX"]["s5"] = {"a": {"ice_dir": "/x/a", "runner": "unknown", "meta": {"pred_per_s": 42.0}},
                       "b": {"ice_dir": "/x/b", "runner": "match", "meta": {"pred_per_s": 39.0}}}
    assert ns["same_input_ref_speed"]("/x/a/ice_in.json") is None          # раннер эталона не подтверждён
    assert ns["same_input_ref_speed"]("/x/b/ice_in.json") == 39.0
    assert ns["same_input_ref_speed"]("/x/c/ice_in.json") is None


def test_kernel_preseed_site(tmp_path, kernel_ns, monkeypatch):
    """preseed_site: колёса пакета без rdkit + RDKit 2025.3.6 под интерпретатор, стейджинг без суффикса .ice, флаги pip
    CFG['pip_preseed'] (= PIP_INSTALL glr.api с -q), маркер — все колёса пакета через '\\n', .wheels удалён."""
    from pip._vendor.packaging.tags import sys_tags
    tag = next(iter(sys_tags()))
    ns = kernel_ns
    ns["CFG"]["pip_preseed"] = pkg.pip_preseed()
    pk = tmp_path / "pkg"
    names = ["einops-0.8.2-py3-none-any.whl.ice", f"rdkit-2025.3.6-{tag.interpreter}-{tag.abi}-{tag.platform}.whl.ice",
             "rdkit-2025.3.6-cp39-cp39-win_amd64.whl.ice", "torchmetrics-1.9.0-py3-none-any.whl"]
    for n in names:
        touch(pk / "wheels" / n, n)
    site = tmp_path / "site"
    touch(site / "old.txt")
    calls = []

    class Done:
        returncode, stdout = 0, ""

    def fake_run(cmd, **kw):
        staged = [Path(p) for p in cmd if str(p).startswith(str(site / ".wheels"))]
        calls.append((cmd, sorted(p.name for p in staged), [p.read_text() for p in staged]))
        return Done()

    monkeypatch.setattr(ns["subprocess"], "run", fake_run)
    got = ns["preseed_site"](str(pk), str(site))
    (cmd, staged, texts), = calls
    assert cmd[:3] == [sys.executable, "-m", "pip"] and cmd[3:3 + len(pkg.pip_preseed())] == pkg.pip_preseed()
    assert pkg.pip_preseed()[:2] == ["install", "-q"] and "--no-index" in pkg.pip_preseed()
    assert cmd[3 + len(pkg.pip_preseed()):5 + len(pkg.pip_preseed())] == ["--target", str(site)]
    assert staged == sorted(n.removesuffix(".ice") for n in names[:2] + names[3:])
    assert sorted(texts) == sorted(names[:2] + names[3:])                  # копии исходных колёс
    assert (site / ".ice_site_ok").read_text() == "\n".join(sorted(names))
    assert not (site / ".wheels").exists() and not (site / "old.txt").exists()
    assert got == {"site": str(site), "wheels": sorted(names), "rdkit_wheel": names[1]}
    Done.returncode, Done.stdout = 1, "boom"
    with pytest.raises(RuntimeError, match="boom"):
        ns["preseed_site"](str(pk), str(site))


def test_kernel_trace_summary(tmp_path, kernel_ns):
    tp = tmp_path / "t.jsonl"
    rows = [(["[M+H]+", "timsTOF", "40.0"], ["C", "CC", "CCC"], True, 1.5),
            (["[M+H]+", "timsTOF", "40.0"], ["CO"], True, 1.2),
            (["[M+Na]+", "timsTOF", "20.0"], ["CCO", "CCN"], False, 2.0)]
    tp.write_text("".join(json.dumps({"cond": c, "smis": s, "ok": ok, "mem_gb": m}) + "\n" for c, s, ok, m in rows))
    got = kernel_ns["trace_summary"](str(tp), {"CO", "CCO", "CCN"})
    assert got["by_cond"] == {"[M+H]+|timsTOF|40.0": [3, 1], "[M+Na]+|timsTOF|20.0": [2]}
    assert got["n_batches"] == 3 and got["max_mem_gb"] == 2.0 and len(got["failed_batches"]) == 1
    assert [b["i"] for b in got["mismatch_batches"]] == [1, 2] and got["whole_batches"] is True


def test_cli_dataset(tmp_path, monkeypatch, targets):
    monkeypatch.setattr(pkg, "TOP", tmp_path / "top")
    monkeypatch.setattr(pkg, "scan_targets", lambda nb=None: list(targets))
    monkeypatch.setattr(pkg, "RELEASE", tmp_path / "icr_release.json")
    d = pkg.main(["dataset", "--user", "someone", "--release"])
    assert d == tmp_path / "top" and (d / pkg.PACK / pkg.MANIFEST).is_file()
    rel = json.loads((tmp_path / "icr_release.json").read_text())
    assert rel == pkg.release_info(d / pkg.PACK)
