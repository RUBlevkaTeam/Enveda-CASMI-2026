"""scripts/prepare_kaggle_glr.py: датасет casmi-glr (манифест, имена, раскладка) и исходник replay-кернела."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_glr as pkg  # noqa: E402


def test_dataset_layout_and_manifest(tmp_path):
    top = pkg.build_dataset("someone", out=tmp_path / "ds")
    assert sorted(p.name for p in top.iterdir()) == [pkg.PACK, "dataset-metadata.json"]
    d = top / pkg.PACK
    man = json.loads((d / "glr_manifest.json").read_text())
    assert man["format"] == 1
    files = man["files"]
    on_disk = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {"glr_manifest.json"}
    assert set(files) == on_disk
    for rel, h in files.items():
        b = (d / rel).read_bytes()
        assert h == {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    assert {"glr_facade.py", "LICENSE", "NOTICE.md", "glr/api.py", "glr/fuse.py", "glr/kernels.py", "glr/msp.py",
            "glr/vendor/LICENSE-ms-pred", "glr/vendor/LICENSE-LinSATNet"} <= set(files)
    assert "glr/facade.py" not in files
    assert not any("__pycache__" in r or r.endswith(".pyc") for r in files)
    assert not any(Path(r).name in pkg.FORBIDDEN or ".whl" in r for r in files)
    assert (d / "glr_facade.py").read_bytes() == (pkg.SRC / "facade.py").read_bytes()
    meta = json.loads((top / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/casmi-glr"


def test_check_names_rejects_find_targets():
    with pytest.raises(SystemExit):
        pkg.check_names({"glr/gl_runner.py": {}})
    with pytest.raises(SystemExit):
        pkg.check_names({"glr/x.whl.ice": {}})


def test_replay_source_compiles():
    src = pkg.replay_source({"variants": [], "top": 2, "gl_refs": pkg.GL_REFS, "n1_refs": pkg.N1_REFS, "n1_src": {}})
    compile(src, "run.py", "exec")
    assert "__CONFIG__" not in src


@pytest.mark.skipif(not pkg.C16_NB.exists(), reason="нет собранного ноутбука c16 (artifacts)")
def test_n1_sources_pinned():
    got = pkg.n1_sources()
    assert hashlib.sha256(got["glb_core.py"].encode()).hexdigest() == pkg.N1_CORE_SHA256
    assert hashlib.sha256(got["glb_driver.py"].encode()).hexdigest() == pkg.N1_DRIVER_SHA256


def test_glr_snapshot_current(tmp_path):
    """scripts/glr_release.json (пины --own-gl) соответствует текущему src/casmi/glr: иначе выпустить новую версию
    casmi-glr (prepare_kaggle_glr.py dataset --release, datasets version) и пересобрать сборки --own-gl."""
    rel = json.loads(pkg.RELEASE.read_text())
    d = pkg.build_dataset("someone", out=tmp_path / "ds") / pkg.PACK
    files = json.loads((d / "glr_manifest.json").read_text())["files"]
    assert rel["manifest_sha256"] == hashlib.sha256((d / "glr_manifest.json").read_bytes()).hexdigest()
    assert rel["facade_sha256"] == files["glr_facade.py"]["sha256"]
    assert (rel["n_files"], rel["bytes"]) == (len(files), sum(f["bytes"] for f in files.values()))
