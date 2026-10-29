"""c12-R builder (scripts/prepare_kaggle_c12r.py, scripts/c12r/*.py, scripts/kg_wait.py; docs/c12r-runbook.md).

ahmed's code is only READ here (bytes / text / ast), never imported or executed. Tests that need his package use the local
copy of ahmedberatozer/casmi26-training-code ($CASMI_AHMED_TC, else the copy of the c12-R session) and skip without it.
Our own kernel code (driver, patches, parsers) runs locally on fake inputs; run.py smoke runs stop before any of ahmed's
code would be started (pins / inputs).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import urllib.error

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "c12r"))

import prepare_kaggle_c12r as B  # noqa: E402
import c12r_driver as D  # noqa: E402
import c12r_patch as P  # noqa: E402
import kg_wait as KW  # noqa: E402
import res_cmp  # noqa: E402
import simlane  # noqa: E402
import speccache_cmp  # noqa: E402
import trainlog  # noqa: E402

_SESSION_COPY = ("/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/"
                 "ahmed_code")


def _ahmed():
    for p in (os.environ.get("CASMI_AHMED_TC"), _SESSION_COPY):
        if p and (pathlib.Path(p) / "dreams_ft" / "review_fixes" / "train_dreams_fp.py").is_file():
            return pathlib.Path(p)
    return None


A = _ahmed()
needs_ahmed = pytest.mark.skipif(A is None, reason="нет локальной копии casmi26-training-code ($CASMI_AHMED_TC)")
STDLIB = set(sys.stdlib_module_names)
IMAGE_PKGS = {"numpy", "pandas", "pyarrow", "torch", "lightgbm"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------------------------------- patches
@needs_ahmed
@pytest.mark.parametrize("variant", sorted(B.PATCH_SETS))
def test_patch_sets_on_local_copy(variant):
    """Каждый якорь встречается один раз, на строке из таблицы; результат разбирается ast (Python 3.12) и его sha256 =
    константе сборщика; sha оригинала = пину; EOL как в ранбуке (§0 п.3)."""
    spec = B.PATCH_SETS[variant]
    data = (A / spec["file"]).read_bytes()
    assert _sha(data) == spec["orig_sha"]
    res, rows = P.apply(data, spec)
    assert _sha(res) == spec["sha_after"] and res != data
    assert [r["id"] for r in rows] == [p["id"] for p in spec["patches"]]
    assert [r["line"] for r in rows] == [p["line"] for p in spec["patches"]]
    lf = {"np_split", "evalsets", "priors_build", "priors", "split_fallback"}
    assert {r["eol"] for r in rows} == ({"LF"} if variant in lf else {"CRLF"})
    ast.parse(res.decode("utf-8"), feature_version=(3, 12))
    # строки вне якорей не тронуты: удаление вставленного возвращает оригинал по числу строк
    n_new = sum(len(p["new"]) - 1 for p in spec["patches"])
    assert res.count(b"\n") == data.count(b"\n") + n_new


@needs_ahmed
def test_patch_eol_and_new_lines_crlf():
    """Многострочные new склеиваются EOL своей строки (тренер CRLF): вставленные строки тренера кончаются на \\r\\n."""
    res, _ = P.apply((A / B.TRAINER).read_bytes(), B.PATCH_SETS["trainer"])
    lines = res.split(b"\n")
    i = next(k for k, ln in enumerate(lines) if b"scaler.update()" in ln)
    assert lines[i] == b"    scaler.update()   # C12R-FP16\r" and lines[i + 1].startswith(b"    seen += len(ids)")
    j = next(k for k, ln in enumerate(lines) if b"scaler.load_state_dict(ck['scaler'])" in ln)
    assert lines[j - 1].startswith(b"    model.load_state_dict(ck['model'])") and lines[j].endswith(b"\r")
    txt = res.decode()
    for s in ("scaler.scale(loss).backward(); scaler.unscale_(opt)", "        scaler.step(opt)",
              "scaler = torch.amp.GradScaler('cuda')", "dtype=torch.float16", "scaler=scaler.state_dict()), last)",
              "ROOT = os.environ['C12R_ROOT']; os.chdir(ROOT)"):
        assert txt.count(s) == 1, s
    assert "bfloat16" not in txt and "C:/Users/omen" not in txt


def test_patch_rules_synthetic():
    data = b"import os\r\nx = 1\r\ny = 2\nz = 3\n"
    spec = dict(file="t.py", orig_sha=_sha(data), sha_after=None,
                patches=[dict(id="a", line=2, old="x = 1", new=["x = 10", "w = 0"]),
                         dict(id="b", line=4, old="z = 3", new=["z = 30"])])
    res, rows = P.apply(data, spec, check_sha_after=False)
    assert res == b"import os\r\nx = 10\r\nw = 0\r\ny = 2\nz = 30\n" and [r["eol"] for r in rows] == ["CRLF", "LF"]
    for bad, match in ((dict(spec, orig_sha="0" * 64), "sha256"),
                       (dict(spec, patches=[dict(id="c", line=1, old="=", new=["x"])]), "count"),
                       (dict(spec, patches=[dict(id="c", line=3, old="x = 1", new=["x"])]), "line"),
                       (dict(spec, patches=[dict(id="c", line=2, old="x =", new=["a", "b"])]), "ends its line"),
                       (dict(spec, patches=[dict(id="c", line=2, old="x = 1", new=["x = (", ""])]), "parse"),
                       (dict(spec, patches=[dict(id="c", line=2, old="x = 1", new=["x = 1\nq"])]), "EOL"),
                       (dict(spec, patches=[dict(id="c", line=2, old="x = 1", new=["x = 2"]),
                                            dict(id="d", line=2, old="= 1", new=["= 3"])]), "overlap")):
        with pytest.raises(P.PatchError, match=match):
            P.apply(data, bad, check_sha_after=False)
    with pytest.raises(P.PatchError, match="after"):
        P.apply(data, dict(spec, sha_after="0" * 64))


def test_patch_shas_match_other_pins():
    """Общие с V4B файлы: sha оригинала = пину scripts/ahmed_sha.json; E1-DET — та же замена, что в c19."""
    import prepare_kaggle_e006 as pk
    v4b = B.load_json(B.AHMED_SHA)["datasets"][B.V4B]["files"]
    assert B.PATCH_SETS["traindata"]["orig_sha"] == v4b["code/casmi/traindata.py"]["sha256"]
    assert B.PATCH_SETS["engine_e1det"]["orig_sha"] == v4b["code/casmi/engine.py"]["sha256"]
    p = B.PATCH_SETS["engine_e1det"]["patches"][0]
    assert (p["old"], p["new"]) == (pk.E1DET_OLD, [pk.E1DET_NEW])
    tc = B.load_json(B.TC_SHA)
    if tc:                                                   # после release k0: пины TC = таблица патчей
        for spec in B.PATCH_SETS.values():
            assert tc["files"][spec["file"]]["sha256"] == spec["orig_sha"]


EXECUTED = ("casmi/*.py", "scripts/01_build_train_structs.py", "scripts/03_build_spec_cache.py", "scripts/04_make_split.py",
            "dreams_ft/review_fixes/train_dreams_fp.py", "dreams_ft/dreams_model.py", "dreams_ft/extract_step20k_ema.py",
            "fpnet_v2/v2lib.py", "fpnet_v2/np_split.py", "fpnet_v2/evalsets.py", "fe_v4/*.py", "fe_v4/fams/*.py",
            "v1fe_code_casmi/*.py", "engine_v6_casmi/*.py", "class3_v2/priors_build.py", "class3_v2/priors.py")


@needs_ahmed
def test_no_windows_root_in_executed_files_after_patches():
    """В файлах, которые исполняются в кернелах, нет C:/Users/omen, кроме исправленных якорями (§2.1)."""
    patched = {s["file"]: P.apply((A / s["file"]).read_bytes(), s)[0] for v, s in B.PATCH_SETS.items()
               if v not in ("simulate_cpu", "split_fallback")}
    files = sorted({p for g in EXECUTED for p in A.glob(g)})
    assert len(files) > 100
    bad, fixed = [], []
    for p in files:
        rel = str(p.relative_to(A))
        raw = p.read_bytes()
        if b"C:/Users/omen" in raw:
            fixed.append(rel)
        if b"C:/Users/omen" in patched.get(rel, raw):
            bad.append(rel)
        ast.parse(patched.get(rel, raw).decode("utf-8"), feature_version=(3, 12))
    assert not bad
    assert sorted(fixed) == sorted([B.TRAINER, "fpnet_v2/v2lib.py", "fpnet_v2/np_split.py", "fpnet_v2/evalsets.py",
                                    "class3_v2/priors_build.py", "class3_v2/priors.py"])


@needs_ahmed
def test_license_texts_match_local_copy():
    assert (A / "LICENSE").read_text(encoding="utf-8") == B.AHMED_LICENSE
    assert (A / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8") == B.THIRD_PARTY_NOTICES
    assert "Ahmed Berat \u00d6zer" in B.NOTICE and "Roman Bushuiev" in B.NOTICE and "CC BY 4.0" in B.NOTICE


# ---------------------------------------------------------------------------------------------------- builds
def _build_all(root: pathlib.Path) -> dict:
    out = {k: B.build(k, out_root=root) for k in B.KERNELS}
    out["k6_01"] = B.build("k6", out_root=root, shards=[0, 1])
    out["k6_cpu"] = B.build("k6", out_root=root, shards=[2, 3, 4], device="cpu")
    out["k6_r"] = B.build("k6", out_root=root, shards=[0, 1], resume_from="casmi-c12r-sim-s01")
    out["k5_r"] = B.build("k5", out_root=root, resume_from="casmi-c12r-fed", grad_ckpt=False)
    out["k7_r"] = B.build("k7", out_root=root, resume_from="casmi-c12r-dview")
    out["k8a_r"] = B.build("k8a", out_root=root, resume_from="casmi-c12r-rank-a")
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return _build_all(tmp_path_factory.mktemp("c12r"))


def _meta(d):
    return json.loads((d / "kernel-metadata.json").read_text())


def _cfg(d):
    tree = ast.parse((d / "run.py").read_text(encoding="utf-8"))
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("CFG", "LIB",
                                                                                                       "LIB_SHA")}
    return vals["CFG"], vals["LIB"], vals["LIB_SHA"]


def test_metadata_flags(built):
    """Всё приватное, образ GOOD_IMAGE; интернет только в k1; GPU (2×T4) — k3, k5, k6 на GPU (k7 — на устройстве k6, по
    пинам CPU); RDK — у всех, кто исполняет RDKit (k2, k2r, k3, k4c, k6, k7, k8a) и у k8b; соревнование — только k2;
    ни одного ARC."""
    rdk_users = {"k2", "k2r", "k3", "k4c", "k6", "k6_01", "k6_cpu", "k6_r", "k7", "k8a", "k8b", "k7_r", "k8a_r"}
    gpu = {"k3", "k5", "k6", "k6_01", "k6_r", "k5_r"}
    for name, d in built.items():
        m = _meta(d)
        assert m["is_private"] is True and m["enable_tpu"] is False and m["docker_image"] == B.GOOD_IMAGE
        assert m["enable_internet"] is (name == "k1"), name
        assert m["enable_gpu"] is (name in gpu), name
        assert (m.get("machine_shape") == "NvidiaTeslaT4") is (name in gpu), name
        assert m["id"] == f"kratosyan/{m['title']}" and m["code_file"] == "run.py" and m["kernel_type"] == "script"
        assert (B.RDK in m["dataset_sources"]) is (name in rdk_users), name
        assert m["competition_sources"] == ([B.COMPETITION] if name == "k2" else []), name
        assert not [s for s in m["dataset_sources"] + m["kernel_sources"] if "arc" in s.lower()]
        assert all(k.startswith("kratosyan/casmi-") for k in m["kernel_sources"])
    assert _meta(built["k0"])["dataset_sources"] == sorted([B.TC, B.SC, B.POOL, B.V4B])
    assert _meta(built["k0"])["kernel_sources"] == ["kratosyan/casmi-train-a4ptrain"]
    assert _meta(built["k1"])["dataset_sources"] == [B.MIR] and _meta(built["k1"])["kernel_sources"] == []
    assert _meta(built["k3"])["kernel_sources"] == ["kratosyan/casmi-c12r-dreams-ckpt", "kratosyan/casmi-c12r-snap",
                                                    "kratosyan/casmi-c12r-speccache"]
    assert _meta(built["k6_01"])["id"] == "kratosyan/casmi-c12r-sim-s01"
    assert _meta(built["k6_r"])["id"] == "kratosyan/casmi-c12r-sim-s01-r"
    assert "kratosyan/casmi-c12r-sim-s01" in _meta(built["k6_r"])["kernel_sources"]
    assert _meta(built["k5_r"])["id"] == "kratosyan/casmi-c12r-fed-r"
    k6 = ["kratosyan/casmi-c12r-sim-s01", "kratosyan/casmi-c12r-sim-s23", "kratosyan/casmi-c12r-sim-s45"]
    assert _meta(built["k7"])["id"] == "kratosyan/casmi-c12r-dview"
    assert _meta(built["k7"])["kernel_sources"] == sorted(["kratosyan/casmi-c12r-fed", "kratosyan/casmi-c12r-snap",
                                                           "kratosyan/casmi-c12r-speccache"] + k6)
    assert _meta(built["k8a"])["id"] == "kratosyan/casmi-c12r-rank-a"
    assert _meta(built["k8a"])["kernel_sources"] == sorted(["kratosyan/casmi-c12r-res", "kratosyan/casmi-c12r-snap",
                                                            "kratosyan/casmi-c12r-speccache"] + k6)
    # k8b / k9 mount the accepted (PASS) k8a of the real pins: casmi-c12r-rank-a-r since 28.10 (v1 FAIL, resumed)
    k8a_src = "kratosyan/" + B.accepted_source("kratosyan", B.kernel_pins(), "k8a")
    assert _meta(built["k8b"])["id"] == "kratosyan/casmi-c12r-rank-b"
    assert _meta(built["k8b"])["kernel_sources"] == sorted(["kratosyan/casmi-c12r-dview", k8a_src,
                                                            "kratosyan/casmi-c12r-snap"] + k6)
    assert _meta(built["k9"])["id"] == "kratosyan/casmi-c12r-v4b" and _meta(built["k9"])["dataset_sources"] == []
    assert _meta(built["k9"])["kernel_sources"] == sorted(
        [f"kratosyan/{x}" for x in ("casmi-c12r-dreams-ckpt", "casmi-c12r-fed", "casmi-c12r-rank-b", "casmi-c12r-res",
                                    "casmi-c12r-snap")] + [k8a_src])
    for k in ("k7", "k8a", "k8b", "k9", "k7_r", "k8a_r"):
        assert not _meta(built[k])["enable_gpu"] and "machine_shape" not in _meta(built[k])
    assert _meta(built["k7_r"])["id"] == "kratosyan/casmi-c12r-dview-r"
    assert "kratosyan/casmi-c12r-dview" in _meta(built["k7_r"])["kernel_sources"]
    assert _meta(built["k8a_r"])["id"] == "kratosyan/casmi-c12r-rank-a-r"
    assert "kratosyan/casmi-c12r-rank-a" in _meta(built["k8a_r"])["kernel_sources"]


def test_run_py_self_contained(built):
    """run.py компилируется; верхний уровень импортирует только stdlib; LIB — с sha; модули LIB на верхнем уровне
    импортируют только stdlib, пакеты образа и модули LIB (никакого scripts… / casmi…)."""
    for name, d in built.items():
        src = (d / "run.py").read_text(encoding="utf-8")
        compile(src, "run.py", "exec")
        tree = ast.parse(src)
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        mods = {a.name.split(".")[0] for n in top for a in n.names} if top else set()
        mods |= {n.module.split(".")[0] for n in top if isinstance(n, ast.ImportFrom) and n.module}
        assert mods <= STDLIB | {"c12r_driver"}, (name, mods)
        cfg, lib, lib_sha = _cfg(d)
        assert set(lib) == set(B.LIB_COMMON) | set(B.LIB_BY_KERNEL[cfg["kernel"]]) and cfg["module"] in lib
        for n, s in lib.items():
            assert _sha(s.encode()) == lib_sha[n] and s == (B.LIB_DIR / f"{n}.py").read_text(encoding="utf-8")
            for node in ast.parse(s).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""])
                    for nm in names:
                        root = nm.split(".")[0]
                        assert root in STDLIB | IMAGE_PKGS | set(lib) | {"__future__"}, (name, n, nm)
                        assert root not in ("casmi", "scripts"), (name, n, nm)
        for i, s in cfg["inputs"].items():
            if s["kind"] == "kernel" and s.get("verify"):
                assert set(s) >= {"ref", "consume", "accept", "pin"} and s["consume"]


def test_lib_modules_import_ahmed_code_only_inside_functions():
    """Наши модули не импортируют код ahmed на верхнем уровне (только внутри функций, после раскладки R)."""
    ahmed_mods = {"casmi", "v2lib", "dreams_model", "ctxlib", "v1engine", "simulate_v1ctx", "fams", "derive6", "evalfe",
                  "build_feats", "train_v4_ranker", "res_derivation"}
    for p in sorted(B.LIB_DIR.glob("*.py")):
        for node in ast.parse(p.read_text()).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not {n.split(".")[0] for n in names} & ahmed_mods, (p.name, names)
        src = p.read_text()
        assert "weights_only=False" not in src.replace("weights_only=False inside", "")
        assert "allow_pickle=True" not in src


def test_no_token_leakage(built):
    """В собранных папках нет ничего похожего на учётные данные Kaggle (файл токена не читается)."""
    for d in built.values():
        for f in d.iterdir():
            t = f.read_text(encoding="utf-8")
            for bad in ("access_token", "kaggle.json", "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KGAT_",
                        "Authorization", "Bearer "):
                assert bad not in t, (f, bad)


def test_build_deterministic(tmp_path):
    a, b = _build_all(tmp_path / "a"), _build_all(tmp_path / "b")
    for k in a:
        for n in ("run.py", "kernel-metadata.json"):
            assert (a[k] / n).read_bytes() == (b[k] / n).read_bytes(), (k, n)


def test_configs(built):
    c3 = _cfg(built["k3"])[0]
    assert c3["trainer_args"]["P0"] == ["--name", "probe_p60_bs128_ckpt", "--steps", "40", "--bs", "128", "--n_peaks",
                                        "60", "--warm", "20", "--log_every", "10", "--val_every", "0", "--no_save",
                                        "--grad_ckpt", "--mem_cap_gb", "6"]
    assert "--attn_bf16" not in sum(c3["trainer_args"].values(), [])
    assert c3["ssl_sha256"] == B.SSL_SHA256 and c3["mode"] == "gpu" and [x[0] for x in c3["sim_plan"]] == [
        "S1", "S2a", "S2b", "S3a", "S3b", "S3c", "S1c"]
    patched = {op["variant"] for op in c3["layout"] if op["op"] == "patch"}
    assert patched == {"traindata", "trainer", "v2lib", "np_split", "evalsets", "priors_build", "priors", "engine_e1det",
                       "evalfe"}
    assert {op["variant"] for op in _cfg(built["k4c"])[0]["layout"] if op["op"] == "patch"} == patched | {"simulate_cpu"}
    c6 = _cfg(built["k6_cpu"])[0]
    assert c6["device"] == "cpu" and 7 in c6["deviations"] and c6["shards"] == [2, 3, 4]
    assert "simulate_cpu" in {op.get("variant") for op in c6["layout"]}
    c5 = _cfg(built["k5"])[0]
    assert c5["train_args"] == B.K5_ARGS and "--attn_bf16" not in c5["train_args"] and c5["g1_gates"] == B.G1_GATES
    assert not [op for op in c5["layout"] if op["dst"].endswith("pilot_d1_step20k_ema.pt")]   # extract пишет сам
    c5r = _cfg(built["k5_r"])[0]
    assert "--grad_ckpt" not in c5r["train_args"] and c5r["train_args"][c5r["train_args"].index("--mem_cap_gb") + 1] == "14"
    assert c5r["inputs"]["K5PREV"]["accept"] == ["PARTIAL"] and set(c5r["meta_allowed_args"]) >= {"grad_ckpt", "mem_cap_gb"}
    c1 = _cfg(built["k1"])[0]
    assert c1["gd"]["sha256"] == B.SSL_SHA256 and c1["gd"]["size"] == 1392710212
    assert c1["gd"]["record_url"] == "https://zenodo.org/api/records/10997887"
    c0 = _cfg(built["k0"])[0]
    assert len(c0["pins_ahmed"]["POOL"]) == 7 and c0["pins_ahmed"]["V4B"]["fe_D.pt"][0].startswith("8ae5bee2")
    for d in built.values():
        cfg = _cfg(d)[0]
        assert cfg["patches"]["trainer"]["sha_after"] == B.PATCH_SHA["trainer"][1]


def test_draft_without_pins(built, tmp_path, monkeypatch):
    """Без пинов upstream сборка — DRAFT (пин None, кернел остановится UPSTREAM FAIL); с пином — не DRAFT. Сейчас (29.10,
    после k7 v2 PASS): k8a, k7 и k8b собираются полностью (k0, k2, k2r, k5, k6, k7 приняты), k9 ждёт k8b."""
    assert not _cfg(built["k8a"])[0]["draft"]
    assert not _cfg(built["k7"])[0]["draft"]
    assert not _cfg(built["k8b"])[0]["draft"]
    assert _cfg(built["k7"])[0]["inputs"]["K5"]["ref"] == "kratosyan/casmi-c12r-fed"
    assert _cfg(built["k8b"])[0]["inputs"]["K7"]["ref"] == "kratosyan/casmi-c12r-dview"
    assert _cfg(built["k9"])[0]["draft_missing"] == ["K8B"]
    assert _cfg(built["k8b"])[0]["inputs"]["K8A"]["ref"] == "kratosyan/casmi-c12r-rank-a-r"
    assert "DRAFT build: missing pins K8B" in (built["k9"] / "run.py").read_text()
    monkeypatch.setattr(B, "PINS", tmp_path / "none.json")
    c = B.config("k2r")
    assert c["draft"] and c["inputs"]["K0"]["pin"] is None
    for k in ("k7", "k8a", "k8b", "k9"):
        c = B.config(k)
        assert c["draft"] and all(s.get("pin") is None for s in c["inputs"].values() if s["kind"] == "kernel"), k
    pins = {"format": 1, "kernels": {f"kratosyan/{B.SLUGS[k]}": dict(version=1, run_id=f"r{k}", status="PASS",
                                                                       files={"out/x": "0" * 64}) for k in ("k0", "k2")}}
    (tmp_path / "p.json").write_text(json.dumps(pins))
    monkeypatch.setattr(B, "PINS", tmp_path / "p.json")
    c = B.config("k2r")
    assert not c["draft"] and c["inputs"]["K2"]["pin"]["run_id"] == "rk2"


# ---------------------------------------------------------------------------------------------------- local runs
def _fake_kernel_out(root: pathlib.Path, files: dict, status="PASS", run_id="rid") -> dict:
    out = root / "out"
    for rel, data in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, pathlib.Path):
            p.write_bytes(data.read_bytes())
        else:
            p.write_bytes(data)
    (out / "gates.json").write_text(json.dumps(dict(status=status, run_id=run_id)))
    (out / "manifest.json").write_text(json.dumps(dict(run_id=run_id)))
    files = {r: v["sha256"] for r, v in D.hash_tree(str(root)).items() if r != "out/manifest.json"}
    return dict(version=1, run_id=run_id, status=status, files=files)


FAMS6 = ("ids", "derivation", "frag2", "analog_struct", "model_views", "fragnet")
K1_RECORD = ROOT / "docs" / "c12r-records" / "k1" / "zenodo_record.json"


def _npz(**arrays) -> bytes:
    import io
    import numpy as np
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def _parquet(**cols) -> bytes:
    import io
    import pandas as pd
    b = io.BytesIO()
    pd.DataFrame(cols).to_parquet(b, index=False)
    return b.getvalue()


def _pack(members: dict) -> bytes:
    """A feature pack as featlib.pack_feats writes it: stored zip of {ctx_s<k>_c<NNN>.npz: bytes}."""
    import io
    import zipfile
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_STORED) as z:
        for n, data in sorted(members.items()):
            z.writestr(zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0)), data)
    return b.getvalue()


def _feats_npz(shard: int, k: int, names=("a", "b")) -> bytes:
    import numpy as np
    ug = np.array([shard * 10_000_000 + 2 * k, shard * 10_000_000 + 2 * k + 1], np.int64)
    return _npz(ug=ug, n=np.array([2, 1], np.int64), F=np.zeros((3, len(names)), np.float32), names=np.array(names))


def _k6_files(shards) -> dict:
    """Подложный выход k6: по 2 части / ctx на шард, слитые rows / meta, shard_report.json."""
    import numpy as np
    files, rep = {}, {"device": "cpu", "shards": {}}
    for s in shards:
        files[f"sim1x/rows_{s}.npz"] = _npz(X=np.zeros((3, 2), np.float32), y=np.zeros(3, np.int8),
                                            g=np.zeros(3, np.int32), features=np.array(["f0", "f1"]))
        files[f"sim1x/rows_{s}_meta.parquet"] = _parquet(gid=[0, 1, 2, 3], has_truth=[1, 0, 1, 1], n_cand=[3, 4, 5, 6],
                                                         sid=[10 * s + i for i in range(4)],
                                                         fold=["np", "nplib", "syn", "plusk"],
                                                         regime=["c1", "c2", "c3", "c1"])
        for k in range(2):
            files[f"sim1x/ctx/ctx_s{s}_c{k:03d}.pkl"] = b"ctx"
            files[f"sim1x/rows_{s}_p{k:03d}.npz"] = b"part"
        rep["shards"][str(s)] = {"ok": True, "outputs": {"ctx": 2, "parts": 2, "queries": 4, "has_truth": 3}}
    files["shard_report.json"] = json.dumps(rep).encode()
    return files


@pytest.fixture(scope="module")
def fake_inputs(tmp_path_factory):
    """Подложные входы всех кернелов (K0 — снимок с TC из локальной копии ahmed). -> (input root, {имя входа: пин},
    {имя входа: slug})."""
    if A is None:
        pytest.skip("нет локальной копии casmi26-training-code")
    inp = tmp_path_factory.mktemp("input")
    nb = inp / "notebooks" / "kratosyan"
    tc = {f"snap/tc/{p.relative_to(A)}": p for p in A.rglob("*") if p.is_file()}
    pool = {f"snap/pool/{n}": n.encode() for n in B.POOL_WORK + ("train_structs.parquet", "fp_bits.npy")}
    v4b = {f"snap/v4b/{n}": n.encode() for n in ("fe_A.pt", "fe_B.pt", "fe_D.pt", "ranker_v4b.pkl",
                                                  "code/fe_v4/res/frag2/caps.txt")}
    v4b["snap/v4b/MANIFEST.json"] = json.dumps({"families": list(FAMS6[1:]), "engine": "v1 (v3.6 backbone)"}).encode()
    slugs = {"K0": B.SLUGS["k0"], "K1": B.SLUGS["k1"], "K2": B.SLUGS["k2"], "K2R": B.SLUGS["k2r"], "K5": B.SLUGS["k5"],
             "K7": B.SLUGS["k7"], "K8A": B.accepted_source("kratosyan", B.kernel_pins(), "k8a"),    # PASS pin: rank-a-r
             "K8B": B.SLUGS["k8b"], "K6S01": "casmi-c12r-sim-s01",
             "K6S23": "casmi-c12r-sim-s23", "K6S45": "casmi-c12r-sim-s45"}
    one = {f"ctx_s{s}_c{k:03d}.npz": _feats_npz(s, k) for s in range(6) for k in range(2)}
    feats = {f"feats_A/{f}.c12rpack": _pack(one) for f in FAMS6}               # k8a: one pack per family (featlib)
    feats.update({f"feats_O/{f}.c12rpack": _pack(one) for f in ("derivation", "fragnet")})
    files = {
        "K0": {**tc, **pool, **v4b},
        "K1": {"ssl_model.ckpt": b"ckpt", "zenodo_record.json": K1_RECORD.read_bytes()},
        "K2": {f"data/{n}": n.encode() for n in B.K2_WORK + ("np_split.parquet", "evalq.parquet")},
        "K2R": {f"res/{r}": r.encode() for r in ("frag2/caps.txt", "frag2/pool_cap.npy", "analog_struct/pool_hash.npy",
                                                 "fragnet/stageB.txt", "derivation/prior_tables.pkl")},
        "K5": {"fe_Dp.pt": b"dprime", "g1.json": b"{}"},
        "K7": {**{f"feats_Dp/model_views/ctx_s{s}_c{k:03d}.npz": _feats_npz(s, k) for s in range(6) for k in range(2)},
               "gv.json": b"{}"},
        "K8A": {**feats, "feats_O_links.json": json.dumps(dict(built=["derivation", "fragnet"], from_feats_A=[
            "ids", "frag2", "analog_struct", "model_views"])).encode(), "eval/base_0123.npy": b"b",
            "eval/v4b_O_rr.parquet": b"r", "ranker_R0.pkl": b"r0", "ranker_R0.json": b"{}",
            "res_O/derivation/parity_fixture.pkl": b"fixture"},
        "K8B": {"ranker_R1.pkl": b"r1", "ranker_R1.json": json.dumps(dict(
            fams=list(FAMS6[1:]), rounds=500, seeds="0,1,2,3", n_groups=11086, n_rows=1204705,
            features=[f"b{i}" for i in range(94)] + [f"derivation__x{i}" for i in range(66)])).encode()},
        **{n: _k6_files(sh) for n, sh in (("K6S01", (0, 1)), ("K6S23", (2, 3)), ("K6S45", (4, 5)))}}
    pins = {n: _fake_kernel_out(nb / slugs[n], f, run_id=f"r{n}") for n, f in files.items()}
    for n in ("K6S01", "K6S23", "K6S45"):
        pins[n]["device"] = "cpu"
    for dp, dn, fn in os.walk(nb):                           # /kaggle/input is read-only: copies must be writable
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o444)
        os.chmod(dp, 0o555)
    for ds in (B.SC, B.RDK):
        (inp / "datasets" / ds).mkdir(parents=True)
    comp = inp / "competitions" / B.COMPETITION
    comp.mkdir(parents=True)
    (comp / "train.parquet").write_bytes(b"x")
    return inp, pins, slugs


def _fake_pins_file(tmp_path, fake) -> pathlib.Path:
    _, pins, slugs = fake
    p = tmp_path / "pins.json"
    p.write_text(json.dumps({"format": 1, "kernels": {f"kratosyan/{slugs[n]}": v for n, v in pins.items()}}))
    return p


@needs_ahmed
@pytest.mark.parametrize("kernel", ["k2", "k2r", "k3", "k4c", "k5", "k6", "k7", "k8a", "k8b"])
def test_layout_on_local_copy(kernel, fake_inputs, tmp_path, monkeypatch):
    """Раскладка R (§1.4) по снимку K0 из локальной копии: копии, ссылки, байтовые патчи с sha после = константам; пины
    upstream сверяются; код ahmed не исполняется."""
    inp, pins, _ = fake_inputs
    cfg = B.config(kernel)
    for name, s in cfg["inputs"].items():
        if s["kind"] == "kernel":
            s["pin"] = pins[name]
    monkeypatch.setattr(D, "INPUT", str(inp))
    monkeypatch.setattr(D, "R", str(tmp_path / "R"))
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    run = D.Run(cfg)
    roots = D.open_inputs(run)
    D.layout(run, roots, cfg["layout"])
    R = tmp_path / "R"
    for op in cfg["layout"]:
        dst = R / op["dst"]
        if op["op"] == "patch":
            assert _sha(dst.read_bytes()) == cfg["patches"][op["variant"]]["sha_after"]
            assert not dst.is_symlink()
        elif op["op"] == "link":
            assert dst.is_symlink() and dst.exists()
        else:
            assert dst.exists()
    assert len(run.manifest["patches"]) == len([op for op in cfg["layout"] if op["op"] == "patch"])
    assert (R / "work/analysis/dreams_ft/review_fixes/train_dreams_fp.py").is_file()
    assert (R / "work/analysis/dreams_ft/train_dreams_fp.py").is_file()             # верхний — другой файл, не патчится
    assert not (R / "work/analysis/fpnet_v2/np_split.parquet").exists() or kernel != "k2"
    if kernel == "k2r":
        assert (R / "work/analysis/fe_v4/res").is_dir() and not os.listdir(R / "work/analysis/fe_v4/res")
    if kernel in ("k3", "k4c", "k6", "k8a"):
        assert (R / "work/analysis/fe_v4/res").is_symlink()
    if kernel in ("k3", "k4c", "k6"):
        assert (R / "work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt").is_symlink()
    # чужой пин -> UPSTREAM FAIL
    bad = dict(cfg["inputs"]["K0"], pin=dict(pins["K0"], run_id="other"))
    with pytest.raises(D.C12RFail, match="UPSTREAM FAIL"):
        D.verify_upstream(run, "K0", bad, roots["K0"])
    f = next(iter(pins["K0"]["files"]))
    bad = dict(cfg["inputs"]["K0"], consume=["*"], pin=dict(pins["K0"], files={f: "0" * 64}))
    with pytest.raises(D.C12RFail, match="sha256 != pin"):
        D.verify_upstream(run, "K0", bad, roots["K0"])


def _run_py(d: pathlib.Path, tmp: pathlib.Path, inp: pathlib.Path):
    env = dict(os.environ, C12R_OUT=str(tmp / "out"), C12R_R=str(tmp / "R"), C12R_INPUT=str(inp),
               C12R_LIB=str(tmp / "lib"))
    r = subprocess.run([sys.executable, "-I", str(d / "run.py")], env=env, capture_output=True, text=True, timeout=600)
    g = json.loads((tmp / "out" / "gates.json").read_text())
    m = json.loads((tmp / "out" / "manifest.json").read_text())
    return r, g, m


def test_run_py_draft_stops_cleanly(built, tmp_path):
    """Черновая сборка без входов: код возврата 0, gates FAIL с причиной, манифест с run_id и sha выходов."""
    (tmp_path / "input").mkdir()
    for k in ("k2", "k3", "k5", "k6"):
        r, g, m = _run_py(built[k], tmp_path / k, tmp_path / "input")
        assert r.returncode == 0, r.stderr[-2000:]
        assert g["status"] == "FAIL" and "INPUT FAIL" in g["gates"]["fatal"]["error"]
        assert m["run_id"] == g["run_id"] and "out/gates.json" in m["files"] and "out/NOTICE" in m["files"]
        assert "C12R LIB c12r_driver" in r.stdout


@needs_ahmed
def test_run_py_k0_on_fake_inputs(built, tmp_path):
    """k0 целиком на подложных входах: TC — локальная копия, POOL / V4B — подделки -> пины POOL / V4B не проходят
    (status FAIL), оригиналы патчей сходятся, снимок TC скопирован побайтно, A4R.json захэширован."""
    inp = tmp_path / "input"
    ds = inp / "datasets" / "ahmedberatozer"
    ds.mkdir(parents=True)
    (ds / "casmi26-training-code").symlink_to(A)
    for n in ("casmi26-spec-cache", "casmi26-v2-pool", "casmi26-v4b-models"):
        (ds / n).mkdir()
    (ds / "casmi26-spec-cache" / "split.parquet").write_bytes(b"s")
    (ds / "casmi26-v2-pool" / "fp_bits.npy").write_bytes(b"f")
    a4 = inp / "notebooks" / "kratosyan" / "casmi-train-a4ptrain" / "models"
    a4.mkdir(parents=True)
    (a4 / "A4R.json").write_text("{}")
    r, g, m = _run_py(built["k0"], tmp_path / "run", inp)
    assert r.returncode == 0, r.stderr[-2000:]
    assert g["status"] == "FAIL"
    assert g["gates"]["tc_patch_originals"]["ok"] and g["gates"]["a4r"]["ok"] and not g["gates"]["pins_pool_v4b"]["ok"]
    out = tmp_path / "run" / "out"
    snap = json.loads((out / "snap" / "MANIFEST.json").read_text())["files"]
    assert snap[f"tc/{B.TRAINER}"]["sha256"] == B.PATCH_SHA["trainer"][0]
    assert (out / "snap" / "tc" / B.TRAINER).read_bytes() == (A / B.TRAINER).read_bytes()
    tc = json.loads((out / "tc_sha.json").read_text())
    assert tc["n_files"] == len([p for p in A.rglob("*") if p.is_file()])
    assert B.g0_local(tc, A)["ok"]


# ---------------------------------------------------------------------------------------------------- release
def test_release_roundtrip(tmp_path, monkeypatch):
    out = tmp_path / "dl" / "out"
    out.mkdir(parents=True)
    (out / "gates.json").write_text(json.dumps(dict(status="PASS", run_id="R1")))
    sha = _sha((out / "gates.json").read_bytes())
    (out / "manifest.json").write_text(json.dumps(dict(run_id="R1", kernel="k2", slug="casmi-c12r-speccache",
                                                       files={"out/gates.json": dict(sha256=sha, bytes=1),
                                                              "out/data/a.npy": dict(sha256="a" * 64, bytes=2)})))
    pins = tmp_path / "pins.json"
    rel = B.release("k2", tmp_path / "dl", 3, pins_path=pins)
    got = json.loads(pins.read_text())["kernels"]["kratosyan/casmi-c12r-speccache"]
    assert got == rel["entry"] and got["version"] == 3 and got["files"]["out/data/a.npy"] == "a" * 64
    monkeypatch.setattr(B, "PINS", pins)
    assert B.config("k2r")["inputs"]["K2"]["pin"]["run_id"] == "R1"
    (out / "gates.json").write_text(json.dumps(dict(status="FAIL", run_id="R1")))
    with pytest.raises(ValueError, match="status"):
        B.release("k2", tmp_path / "dl", 3, pins_path=pins)
    with pytest.raises(ValueError, match="kernel"):
        B.release("k3", tmp_path / "dl", 3, pins_path=pins)


def test_g0_local(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.py").write_bytes(b"1")
    tc = dict(files={"a/x.py": dict(sha256=_sha(b"1"), bytes=1)})
    assert B.g0_local(tc, tmp_path)["ok"]
    tc["files"]["a/x.py"]["sha256"] = _sha(b"2")
    assert B.g0_local(tc, tmp_path)["diff"] == ["a/x.py"]


# ---------------------------------------------------------------------------------------------------- parsers
@needs_ahmed
def test_trainlog_on_ahmed_logs():
    ref = trainlog.parse((A / "dreams_ft/logs/probe_p60_bs128_ckpt.log").read_text().splitlines())
    assert len(ref["head"]) == 5 and [s["step"] for s in ref["steps"]] == [10, 20, 30, 40]
    assert ref["done"]["neg_stats"] == [206916, 0, 139836] and trainlog.finite_losses(ref)
    ok = trainlog.p0_parity(ref, ref, [206916, 0, 139836])
    assert ok["ok"] and ok["loss_ok"] and ok["head_ok"] and ok["neg_ok"]
    assert trainlog.p0_parity(ref, ref, [8064 * 41 - 5, 0, 5])["ok"]                # 41 батч вытянут
    assert not trainlog.p0_parity(ref, ref, [8064 * 43 - 1, 1, 0])["ok"]
    shifted = dict(ref, steps=[dict(s, bce=s["bce"] + 0.02) for s in ref["steps"]])
    assert not trainlog.p0_parity(shifted, ref, [206916, 0, 139836])["ok"]
    pil = trainlog.parse((A / "dreams_ft/logs/pilot_d1.txt").read_text().splitlines())
    v10 = next(v for v in pil["val"] if v["step"] >= 10000)
    assert (v10["step"], v10["np"]) == (10000, 0.5945) and pil["done"]["neg_stats"] == [96187861, 0, 65124395]
    assert any(e.startswith("[Evaluator] 15517 queries, 3247 windows") for e in pil["evaluator"])
    ours = dict(pil, head=pil["head"][:4] + [pil["head"][4].replace("attn fp32 False", "attn fp32 True")])
    assert trainlog.p1_parity(ours, pil)["ok"] and not trainlog.p1_parity(pil, pil)["ok"]


@needs_ahmed
def test_simlane_parse_on_ahmed_logs():
    p0 = simlane.parse((A / "v1fe_sim1x/log_0.txt").read_text().splitlines())
    assert p0["init"][:3] == B.SIM_EXPECT["init"]
    assert simlane.check_init(p0, B.SIM_EXPECT, structures=892)["ok"]
    assert not simlane.check_init(p0, B.SIM_EXPECT, structures=35)["ok"]
    p3 = simlane.parse((A / "v1fe_sim1x/log_3.txt").read_text().splitlines())
    dones = [simlane.DONE.match(ln) for ln in (A / "v1fe_sim1x/log_3.txt").read_text().splitlines()]
    assert 2607 in [int(m.group(2)) for m in dones if m] and p3["head"]["shard"] == 3


def test_sample_plan_deterministic():
    import numpy as np
    shards = [np.arange(s, 5350, 6) for s in range(6)]
    a = simlane.sample_plan(shards, [("S1", 0, 35), ("S1c", 0, 20), ("S2a", 1, 25)], 20261027)
    b = simlane.sample_plan(shards, [("S1", 0, 35), ("S1c", 0, 20), ("S2a", 1, 25)], 20261027)
    assert a == b and len(a["S1"]) == 35 and not set(a["S1"]) & set(a["S1c"])
    assert all(x % 6 == 0 for x in a["S1"]) and a["S1"] == sorted(a["S1"])


def test_watchdog_stops_after_save(monkeypatch):
    import k5_fed
    monkeypatch.setattr(D, "T0", D.time.time() - 11 * 3600)          # 11 ч сессии уже прошло
    w = k5_fed.Watchdog(20000, 128, 2000, 11.4, 200)
    line = "step {} bce 0.3 ctr 1.0 top1 0.7 el 0.03 gn 5.0 lr 1e-5/1e-4 100s 100 spec/s maxmem 4.5/5.3 GB"
    w.on_line(line.format(2000))
    assert w.saved is None and not w.evt.is_set()
    w.on_line(line.format(2200))
    assert w.saved == 2000 and w.stop_at == 2000 and w.evt.is_set()
    monkeypatch.setattr(D, "T0", D.time.time())
    w = k5_fed.Watchdog(20000, 128, 2000, 11.4, 200)
    w.on_line(line.format(2200).replace(" 100 spec/s", " 400 spec/s"))
    assert w.saved == 2000 and w.stop_at is None


def test_k5_stop_h_option():
    """29.10: k5 pushed before the weekly reset gets a lower watchdog stop (--stop-h) so that a slow run ends PARTIAL at a
    saved checkpoint instead of being cut by the GPU quota; the default stays 11.4 / 11.6 h."""
    c = B.config("k5")
    assert (c["stop_h"], c["hard_timeout_h"]) == (B.K5_STOP_H, B.K5_STOP_H + 0.2) == (11.4, 11.4 + 0.2)
    c = B.config("k5", stop_h=7.5)
    assert (c["stop_h"], round(c["hard_timeout_h"], 6)) == (7.5, 7.7)
    assert B.run_source(c) != B.run_source(B.config("k5"))


def test_k1_helpers():
    import k1_ckpt
    rec = {"files": [{"key": "ssl_model.ckpt", "size": 1392710212, "checksum": "md5:abc",
                      "links": {"self": "https://zenodo.org/api/records/10997887/files/ssl_model.ckpt",
                                "content": "https://zenodo.org/api/records/10997887/files/ssl_model.ckpt/content"}},
                     {"key": "other", "size": 1, "checksum": "md5:x", "links": {}}]}
    f = k1_ckpt.pick_file(rec, "ssl_model.ckpt")
    assert f == dict(size=1392710212, md5="abc", link=rec["files"][0]["links"]["content"])
    k1_ckpt.check_url(f["link"], "zenodo.org")
    for u in ("http://zenodo.org/x", "https://zenodo.org.evil.com/x", "https://example.org/x"):
        with pytest.raises(D.C12RFail):
            k1_ckpt.check_url(u, "zenodo.org")
    with pytest.raises(D.C12RFail):
        k1_ckpt.pick_file({"files": []}, "ssl_model.ckpt")
    with pytest.raises(urllib.error.HTTPError):
        k1_ckpt.NoRedirect().redirect_request(type("Q", (), {"full_url": "u"})(), None, 302, "Found", {}, "https://x")


def test_compare_helpers(tmp_path):
    import numpy as np
    import pandas as pd
    np.save(tmp_path / "a.npy", np.arange(5, dtype=np.int64))
    np.save(tmp_path / "b.npy", np.arange(5, dtype=np.int64))
    np.save(tmp_path / "c.npy", np.arange(5, dtype=np.uint8))
    assert speccache_cmp.compare(str(tmp_path / "a.npy"), str(tmp_path / "b.npy"))["equal"]
    df = pd.DataFrame(dict(sid=[1, 2], fold=["np", "train"]))
    df.to_parquet(tmp_path / "x.parquet", index=False)
    df.to_parquet(tmp_path / "y.parquet", index=False)
    df.assign(fold=["np", "twin"]).to_parquet(tmp_path / "z.parquet", index=False)
    assert speccache_cmp.compare(str(tmp_path / "x.parquet"), str(tmp_path / "y.parquet"))["equal"]
    r = speccache_cmp.compare(str(tmp_path / "x.parquet"), str(tmp_path / "z.parquet"))
    assert not r["equal"] and r["diff_columns"]["fold"]["n_diff"] == 1
    assert not speccache_cmp.compare(str(tmp_path / "x.parquet"), str(tmp_path / "nope.parquet"))["equal"]
    # res_cmp: значения rec_bond сравниваются, а не dtype; таблица с другим значением — не равна
    for side, arr in (("ours", np.arange(5, dtype=np.int64)), ("ref", np.arange(5, dtype=np.uint8))):
        (tmp_path / side / "fragnet").mkdir(parents=True)
        np.save(tmp_path / side / "fragnet" / "rec_bond.npy", arr)
        (tmp_path / side / "fragnet" / "stageB.txt").write_text("tree\n" if side == "ours" else "tree2\n")
    rep = res_cmp.compare(str(tmp_path / "ours"), str(tmp_path / "ref"))
    assert rep["a_ok"] and rep["a"]["fragnet/rec_bond.npy"]["values_equal"]
    assert rep["b"]["fragnet/stageB.txt"]["lines_differing"] == 1
    np.save(tmp_path / "ours" / "fragnet" / "rec_bond.npy", np.arange(1, 6, dtype=np.int64))
    assert not res_cmp.compare(str(tmp_path / "ours"), str(tmp_path / "ref"))["a_ok"]


def test_kg_wait_helpers(tmp_path):
    assert KW.terminal_status('kratosyan/x has status "KernelWorkerStatus.COMPLETE"') == "COMPLETE"
    assert KW.terminal_status('has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "CANCEL_ACKNOWLEDGED"
    assert KW.terminal_status('has status "KernelWorkerStatus.RUNNING"') is None
    assert KW.terminal_status("ERROR: something") is None                     # голое ERROR — не терминальный статус
    assert KW.RATE.search("429 Client Error: Too Many Requests for url") and KW.RATE.search("HTTP Error 429")
    assert not KW.RATE.search("out/data/rows_4_p429.npz downloaded")
    csv_text = ("fileName,date,description,status,publicScore,privateScore\n"
                "submission.csv,2026-10-28,c20 = c19 + A4R,SubmissionStatus.COMPLETE,0.443,\n")
    row = KW.submission_row(csv_text, "c20 ")
    assert row["publicScore"] == "0.443" and KW.submission_row(csv_text, "c21 ") is None
    KW.add(dict(kind="kernel", ref="kratosyan/a", out=str(tmp_path / "o")), tmp_path)
    with pytest.raises(SystemExit):
        KW.add(dict(kind="kernel", ref="kratosyan/a", out=str(tmp_path / "o")), tmp_path)
    assert [i["ref"] for i in KW.load_queue(tmp_path)] == ["kratosyan/a"]
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "f").write_text("x")
    assert KW.fresh_dir(str(tmp_path / "o")).name == "o-2"


# ---------------------------------------------------------------------------------------------------- review 28.10
def test_kg_wait_small_pattern():
    """Ожидатель скачивает все малые записи, нужные release / решениям (tc_sha, sc_sha для release k0; probe_sim,
    interference для k3 / k4c), и ничего из снимка k0 (out/snap/**: файлы ahmed, в т.ч. его *_summary.json и логи)."""
    import re
    p = re.compile(KW.SMALL)
    need = ["out/manifest.json", "out/gates.json", "out/tc_sha.json", "out/sc_sha.json", "out/a4r_sha.json",
            "out/probe_summary.json", "out/probe_sim.json", "out/probe_sim_cpu.json", "out/interference.json",
            "out/g1_control.json", "out/gv_probe.json", "out/sim_plan.json", "out/speccache_report.json",
            "out/res_report.json", "out/k5_report.json", "out/watchdog.json", "out/meta_cmp.json", "out/g1.json",
            "out/shard_report.json", "out/zenodo_record.json", "out/k1_report.json", "out/PROVENANCE.txt",
            "out/logs/train.log", "out/logs/s01_train_structs.err.log", "out/logs_train/pilot_d1_summary.json",
            # k7–k9 (28.10)
            "out/gv.json", "out/gv_p0.json", "out/gv_pass_p0.json", "out/dview_Dp_p1.json", "out/dview_report.json",
            "out/g2.json", "out/gr_d.json", "out/g3.json", "out/g3_od.json", "out/g4.json", "out/g4b.json", "out/k8a_report.json",
            "out/k8b_report.json", "out/k9_report.json", "out/feats_O_links.json", "out/ranker_R0.json",
            "out/ranker_R1.json", "out/eval/v1_all5_b3.json", "out/eval/v4b_OD.json", "out/v4b_own/MANIFEST.json",
            "out/logs/feats_A.log", "out/logs/evalfe_v4b_O.err.log"]
    never = ["out/snap/tc/dreams_ft/logs/pilot_d1_summary.json", "out/snap/tc/fe_v4/build_feats.log",
             "out/snap/MANIFEST.json", "out/data/spec_meta.parquet", "out/fe_Dp.pt", "out/ssl_model.ckpt",
             "out/sim1x/ctx/ctx_s0_c000.pkl", "out/ckpt/pilot_d1_last.pt",
             "out/snap/v4b/MANIFEST.json", "out/feats_A/ids/ctx_s0_c000.npz", "out/eval/base_0123abcd.npy",
             "out/eval/v4b_O_rr.parquet", "out/ranker_R0.pkl", "out/v4b_own/fe_Dp.pt", "out/v4b_own/ranker_R1.pkl",
             "out/v4b_own/res/fragnet/stageB.txt", "out/res/frag2/caps.txt", "out/res_O/derivation/parity_fixture.pkl",
             "out/feats_A/ids.c12rpack", "out/feats_O/fragnet.c12rpack", "out/ctx_Dp/ctx_s0_c000.pkl",
             "out/ctx_Dp/ctx_s0_c001.pkl.part"]
    assert [n for n in need if not p.search(n)] == []
    assert [n for n in never if p.search(n)] == []


def test_k2r_steps_need_no_contexts():
    """k2r не запускает res_derivation.py: его проверка паритета собирает тройки из контекстов симуляции
    (ctxlib.load_meta_all / iter_views(ctx_files()[:12])), которых в k2r нет; таблицы копируются драйвером, фикстура и
    self_test — в k8. Ни один шаг k2r не читает FE_SIM / FE_CTX."""
    import k2r_res
    scripts = [a[0] for _, a in k2r_res.STEPS]
    assert not [s for s in scripts if "res_derivation" in s or "build_feats" in s or "evalfe" in s]
    assert [n for n, _ in k2r_res.STEPS][-2:] == ["r11_priors_build", "r12_priors_tables"]
    assert k2r_res.DEFERRED_K8 == ("derivation/parity_fixture.pkl",)
    src = (B.LIB_DIR / "k2r_res.py").read_text()
    assert "SELF_TEST" not in src and "prior_tables.pkl" in src
    if A is not None:                                        # контексты нужны именно res_derivation.py (текст ahmed)
        rd = (A / "fe_v4" / "res_derivation.py").read_text(encoding="utf-8")
        assert "ctxlib.load_meta_all()" in rd and "ctxlib.ctx_files()" in rd
        for _, a in k2r_res.STEPS:
            txt = (A / a[0].replace("work/analysis/", "")).read_text(encoding="utf-8")
            assert "load_meta_all" not in txt and "ctx_files" not in txt, a[0]


def test_proc_timeout_capped_by_kernel_budget(tmp_path, monkeypatch):
    """Таймаут шага не выходит за бюджет кернела (12 ч Kaggle): шаг, которому осталось 2 с бюджета, снимается."""
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(D, "R", str(tmp_path))
    monkeypatch.setattr(D, "BUDGET_S", D.time.time() - D.T0 + 2.0)
    run = D.Run(dict(kernel="kx", slug="s"))
    p = D.Proc(run, "sleepy", [sys.executable, "-c", "import time; time.sleep(60)"], timeout=600)
    assert p.timeout <= 2.0
    t = D.time.time()
    p.wait()
    assert p.timed_out and D.time.time() - t < 30


def test_k6_resume_keeps_only_committed_parts(tmp_path):
    """-r копирует только части, записанные целиком (npz + meta + ctx, sid в done_sids.txt); часть, оборванная
    таймаутом посреди commit(), отбрасывается вместе с ctx; обрезанная последняя строка done_sids не считается."""
    import pandas as pd
    import k6_sim
    src = tmp_path / "sim1x"
    (src / "ctx").mkdir(parents=True)
    for k, sids in ((0, [6, 12]), (1, [18, 24]), (2, [30])):
        (src / f"rows_1_p{k:03d}.npz").write_bytes(b"z")
        pd.DataFrame(dict(sid=sids)).to_parquet(src / f"rows_1_p{k:03d}_meta.parquet")
    (src / "ctx" / "ctx_s1_c000.pkl").write_bytes(b"c")
    (src / "ctx" / "ctx_s1_c001.pkl").write_bytes(b"c")                       # p002: ctx не записан
    (src / "rows_1_done_sids.txt").write_text("6\n12\n18\n24\n3")              # «3» — обрезанное «30»
    kept, dropped = k6_sim.committed_parts(str(src), 1)
    assert [os.path.basename(t[0]) for t in kept] == ["rows_1_p000.npz", "rows_1_p001.npz"] and dropped == ["rows_1_p002"]
    assert k6_sim.done_lines(str(src), 1) == "6\n12\n18\n24\n"
    (src / "ctx" / "ctx_s1_c002.pkl").write_bytes(b"c")                       # ctx есть, но sid 30 не в done
    assert k6_sim.committed_parts(str(src), 1)[1] == ["rows_1_p002"]
    (src / "rows_1_done_sids.txt").write_text("6\n12\n18\n24\n30\n")
    assert k6_sim.committed_parts(str(src), 1)[1] == []


def test_resume_slugs_never_collide(tmp_path):
    """Повторное возобновление получает новый slug (<прежний>-r), а не slug кернела, выход которого монтирует."""
    for k, prev, want in (("k5", "casmi-c12r-fed", "casmi-c12r-fed-r"), ("k5", "casmi-c12r-fed-r", "casmi-c12r-fed-r-r"),
                          ("k6", "casmi-c12r-sim-s01", "casmi-c12r-sim-s01-r"),
                          ("k6", "casmi-c12r-sim-s01-r", "casmi-c12r-sim-s01-r-r")):
        kw = dict(resume_from=prev) | (dict(shards=[0, 1]) if k == "k6" else {})
        c = B.config(k, **kw)
        assert c["slug"] == want and c["inputs"][("K5PREV" if k == "k5" else "K6PREV")]["ref"] == f"kratosyan/{prev}"


# ---------------------------------------------------------------------------------------------------- k7 / k8a / k8b / k9
def _pins_with(tmp_path, entries: dict) -> pathlib.Path:
    p = tmp_path / "pins_x.json"
    p.write_text(json.dumps({"format": 1, "kernels": entries}))
    return p


def _pin(status="PASS", **kw):
    return dict(version=1, run_id="r", status=status, files={"out/x": "0" * 64}, **kw)


def test_k6_k5_sources(tmp_path, monkeypatch):
    """k6: шарды 0–5 ровно по разу, из двух кернелов с одними шардами — поздний -r; PARTIAL не берётся; без пинов —
    s01 / s23 / s45 (DRAFT). k5: единственный принятый fed / fed-r / fed-v2, иначе --k5-slug."""
    k = lambda *a: {f"kratosyan/{s}": _pin(**kw) for s, kw in a}
    pins = k(("casmi-c12r-sim-s01", {}), ("casmi-c12r-sim-s01-r", {}), ("casmi-c12r-sim-s23", {}),
             ("casmi-c12r-sim-s45", dict(status="PARTIAL")), ("casmi-c12r-sim-s45-r", {}), ("casmi-c12r-fed-r", {}),
             ("casmi-c12r-fed", dict(status="PARTIAL")))
    assert B.k6_sources("kratosyan", pins) == [("K6S01", "casmi-c12r-sim-s01-r", [0, 1]),
                                               ("K6S23", "casmi-c12r-sim-s23", [2, 3]),
                                               ("K6S45", "casmi-c12r-sim-s45-r", [4, 5])]
    assert B.k5_source("kratosyan", pins) == "casmi-c12r-fed-r"
    assert [x[1] for x in B.k6_sources("kratosyan", {})] == ["casmi-c12r-sim-s01", "casmi-c12r-sim-s23",
                                                             "casmi-c12r-sim-s45"]
    assert B.k5_source("kratosyan", {}) == "casmi-c12r-fed"
    with pytest.raises(ValueError, match="cover"):
        B.k6_sources("kratosyan", k(("casmi-c12r-sim-s01", {}), ("casmi-c12r-sim-s12", {}), ("casmi-c12r-sim-s345", {})))
    with pytest.raises(ValueError, match="several"):
        B.k5_source("kratosyan", k(("casmi-c12r-fed", {}), ("casmi-c12r-fed-v2", {})))
    assert B.k5_source("kratosyan", k(("casmi-c12r-fed", {}), ("casmi-c12r-fed-v2", {})), "casmi-c12r-fed-v2") == \
        "casmi-c12r-fed-v2"
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, pins))
    c = B.config("k8a")
    assert [s["ref"] for s in c["k6"]] == ["kratosyan/casmi-c12r-sim-s01-r", "kratosyan/casmi-c12r-sim-s23",
                                           "kratosyan/casmi-c12r-sim-s45-r"]
    assert c["inputs"]["K5" if "K5" in c["inputs"] else "K6S01"]["ref"] == "kratosyan/casmi-c12r-sim-s01-r"


def test_k7_device_follows_k6(tmp_path, monkeypatch, built):
    """k7 считает вид D' на устройстве симуляции (§3.8): по пинам k6 (28.10) — CPU (P-CPU, отступление 7, без GPU в
    метаданных); если бы k6 шёл на GPU — GPU-кернел 2×T4 без P-CPU; смешанные устройства — ошибка сборки."""
    c = _cfg(built["k7"])[0]
    assert c["device"] == "cpu" and 7 in c["deviations"] and set(c["k6_devices"].values()) == {"cpu"}
    assert "simulate_cpu" in {op.get("variant") for op in c["layout"]} and c["dview_procs"] == 2
    real = B.kernel_pins()
    assert c["build_procs"] == B.BUILD_PROCS == 2 == B.config("k8a")["build_procs"]   # k8a v1 OOM at --procs 3
    gpu = {r: (dict(v, device="gpu") if "sim-s" in r else v) for r, v in real.items()}
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, gpu))
    c = B.config("k7")
    m = B.kernel_metadata(c)
    assert c["device"] == "gpu" and m["enable_gpu"] and m["machine_shape"] == "NvidiaTeslaT4" and 7 not in c["deviations"]
    assert "simulate_cpu" not in {op.get("variant") for op in c["layout"]}
    mixed = dict(real)
    mixed["kratosyan/casmi-c12r-sim-s01"] = dict(real["kratosyan/casmi-c12r-sim-s01"], device="gpu")
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, mixed))
    with pytest.raises(ValueError, match="different devices"):
        B.config("k7")


def test_k7_build_feats_uses_build_procs():
    """29.10: every build_feats call of k7 takes --procs from cfg['build_procs'] (2), as k8a after its v1 OOM."""
    src = (pathlib.Path(B.__file__).parent / "c12r" / "k7_dview.py").read_text()
    assert src.count("F.build_feats(") == src.count("procs=NP)") == 4 and 'NP = cfg.get("build_procs", 3)' in src


def test_k6_pins_carry_device():
    """Пины принятых шардов k6 несут устройство (release k6; 28.10 — CPU у всех трёх)."""
    k6 = {r: v for r, v in B.kernel_pins().items() if "/casmi-c12r-sim-s" in r}
    assert len(k6) == 3 and {v.get("device") for v in k6.values()} == {"cpu"}


def test_release_device(tmp_path):
    """release k6 пишет в пин устройство по devices манифеста (все cpu -> cpu, все cuda:i -> gpu, иначе ошибка);
    release k7 — устройство вида D'."""
    out = tmp_path / "dl" / "out"
    out.mkdir(parents=True)
    (out / "gates.json").write_text(json.dumps(dict(status="PASS", run_id="R6")))
    sha = _sha((out / "gates.json").read_bytes())
    for devs, want in (({"sim_s0": "cpu", "sim_s1": "cpu"}, "cpu"), ({"sim_s0": "cuda:0", "sim_s1": "cuda:1"}, "gpu"),
                       ({"sim_s0": "cpu", "sim_s1": "cuda:1"}, None)):
        (out / "manifest.json").write_text(json.dumps(dict(run_id="R6", kernel="k6", slug="casmi-c12r-sim-s01",
                                                           devices=devs, files={"out/gates.json": dict(sha256=sha)})))
        if want is None:
            with pytest.raises(ValueError, match="one device"):
                B.release("k6", tmp_path / "dl", 1, pins_path=tmp_path / "p.json")
        else:
            assert B.release("k6", tmp_path / "dl", 1, pins_path=tmp_path / "p.json")["entry"]["device"] == want
    (out / "manifest.json").write_text(json.dumps(dict(run_id="R6", kernel="k7", slug="casmi-c12r-dview",
                                                       devices=dict(device="cpu"),
                                                       files={"out/gates.json": dict(sha256=sha)})))
    assert B.release("k7", tmp_path / "dl", 1, pins_path=tmp_path / "p.json")["entry"]["device"] == "cpu"


def test_k8_configs(built):
    """k8a: входы K0 (код, пул, res V4B, ranker_v4b.pkl), k2, k2r, три k6 (с ctx); раскладка с res -> V4B (переключает
    модуль); эталоны G3 / G2 / G4 из ранбука. k8b: k8a, k7, k6 только rows / meta, pool_meta. k9: пины fe_A / fe_B =
    scripts/ahmed_sha.json, тексты лицензий."""
    a = _cfg(built["k8a"])[0]
    assert set(a["inputs"]) == {"RDK", "K0", "K2", "K2R", "K6S01", "K6S23", "K6S45"}
    assert f"{B.SNAP}/v4b/ranker_v4b.pkl" in a["inputs"]["K0"]["consume"] and a["inputs"]["K2R"]["consume"] == ["out/res/*"]
    assert all(a["inputs"][n]["consume"] == B.K6_CONSUME for n in ("K6S01", "K6S23", "K6S45"))
    assert a["g2_expect"] == dict(queries=15701, has_truth=11086, rows_truth_groups=1204705, tol=0.005)
    assert a["g3_tol"] == 0.003 and a["g3_paired_min"] == -0.003 and a["g4"] == dict(dmrr=0.003, top1=0.95)
    assert a["n_features"] == 160 and [s["shards"] for s in a["k6"]] == [[0, 1], [2, 3], [4, 5]]
    assert any(op["op"] == "link" and op["dst"] == "work/analysis/fe_v4/res" for op in a["layout"])
    n_ctx = sum(1 for n in ("K6S01", "K6S23", "K6S45") for r in a["inputs"][n]["pin"]["files"]
                if r.startswith("out/sim1x/ctx/"))
    assert n_ctx == 138
    b = _cfg(built["k8b"])[0]
    assert all(b["inputs"][n]["consume"] == B.K6_CONSUME_ROWS for n in ("K6S01", "K6S23", "K6S45"))
    assert {"out/feats_A/*.c12rpack", "out/feats_O/*.c12rpack", "out/eval/*"} <= set(b["inputs"]["K8A"]["consume"])
    assert b["inputs"]["K7"]["consume"][0] == "out/feats_Dp/*"
    k9 = _cfg(built["k9"])[0]
    v4b = B.load_json(B.AHMED_SHA)["datasets"][B.V4B]["files"]
    assert k9["v4b_pins"] == {n: v4b[n]["sha256"] for n in ("fe_A.pt", "fe_B.pt")}
    assert k9["license_text"].count("Permission is hereby granted") == 2
    assert "Copyright (c) 2026 Ahmed Berat Özer" in k9["license_text"] and "Copyright (c) 2024 Roman Bushuiev" in \
        k9["license_text"] and "derivative works" in k9["bundle_notice"]


@needs_ahmed
def test_g3_refs_match_ahmed_records():
    """Эталоны G3 = строка fold 'all' / regime 'ALL' ahmed (v1fe_sim1x/eval/v1_all{4,5}_b3.json); 66 признаков v1_all5_b3 =
    v4b_only.txt (поэтому v4b_A — тот же набор, что v1_all5_b3); 160 признаков ranker_v4b.json = 94 + 66."""
    for tag, ref in B.G3_REF.items():
        js = json.loads((A / "v1fe_sim1x" / "eval" / f"{tag}.json").read_text())
        row = next(r for r in js["table"] if r["fold"] == "all" and r["regime"] == "ALL")
        assert (row["base"], row["new"]) == (ref["base"], ref["new"]) and js["bag"] == 3 and js["n_groups"] == 11086
    v4b = (A / "fe_v4" / "v4b_only.txt").read_text().strip().split(",")
    js5 = json.loads((A / "v1fe_sim1x" / "eval" / "v1_all5_b3.json").read_text())
    assert sorted(f.replace("__", ":") for f in js5["new_feats"]) == sorted(v4b) and len(v4b) == 66
    rk = json.loads((A / "fe_v4" / "ranker_v4b.json").read_text())
    assert len(rk["features"]) == B.N_RANKER_FEATURES and rk["n_groups"] == B.G2_EXPECT["has_truth"]
    assert rk["n_rows"] == B.G2_EXPECT["rows_truth_groups"] and rk["rounds"] == 500 and rk["seeds"] == "0,1,2,3"


def test_featlib_helpers(tmp_path, monkeypatch):
    """featlib на подложных данных: сборка sim1x по пинам k6 (лишний ctx вне пина — UPSTREAM FAIL), суммы G2, вид из
    ссылок, сверка наборов признаков (имена файлов, ug), равенство ресурсов (.txt по LF), парная разность _rr."""
    import numpy as np
    import pandas as pd
    import featlib as F
    monkeypatch.setattr(D, "R", str(tmp_path / "R"))
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    roots, k6, inputs = {}, [], {}
    for name, sh in (("K6S01", (0, 1)), ("K6S23", (2, 3)), ("K6S45", (4, 5))):
        root = tmp_path / "in" / name
        pin = _fake_kernel_out(root, _k6_files(sh), run_id=name)
        roots[name] = str(root)
        inputs[name] = dict(kind="kernel", ref=f"kratosyan/x-{name}", pin=pin)
        k6.append(dict(name=name, ref=f"kratosyan/x-{name}", shards=list(sh)))
    run = D.Run(dict(kernel="k8a", slug="x", inputs=inputs))
    asm = F.assemble(run, roots, k6, with_ctx=True)
    assert asm["n_ctx"] == asm["n_ctx_report"] == 12 and asm["ctx_ok"] and asm["parts_ok"]
    assert os.path.islink(tmp_path / "R" / F.SIM_DIR / "rows_3_meta.parquet")
    g2 = F.g2_sum(dict(queries=24, has_truth=18, rows_truth_groups=84, tol=0.005))
    assert g2["ok"] and g2["total"] == dict(queries=24, has_truth=18, rows_truth_groups=84, rows=108)
    assert not F.g2_sum(dict(queries=25, has_truth=18, rows_truth_groups=84, tol=0.005))["ok"]
    # ctx в выходе, но не в пине -> UPSTREAM FAIL
    extra = tmp_path / "in" / "K6S01" / "out" / "sim1x" / "ctx" / "ctx_s0_c009.pkl"
    extra.write_bytes(b"x")
    with pytest.raises(D.C12RFail, match="differ from the pin"):
        F.assemble(run, roots, k6, with_ctx=True)
    extra.unlink()
    # наборы признаков и вид
    fa, fd = tmp_path / "fa", tmp_path / "fd"
    for f in ("ids", "model_views"):
        for s in range(2):
            for d in (fa, fd):
                (d / f).mkdir(parents=True, exist_ok=True)
                (d / f / f"ctx_s{s}_c000.npz").write_bytes(_feats_npz(s, 0))
    v = F.view(run, str(tmp_path / "v"), {"ids": str(fa / "ids"), "model_views": str(fd / "model_views")})
    assert F.check_feats({f: os.path.join(v, f) for f in ("ids", "model_views")}, 2)["ok"]
    (fd / "model_views" / "ctx_s1_c000.npz").write_bytes(_feats_npz(1, 5))
    assert F.check_feats({f: os.path.join(v, f) for f in ("ids", "model_views")}, 2)["ug_mismatch"] == [
        "model_views/ctx_s1_c000.npz"]
    assert F.npz_names(str(fa / "ids" / "ctx_s0_c000.npz")) == ["a", "b"]
    # ресурсы
    ra, rb = tmp_path / "ra", tmp_path / "rb"
    for d, eol in ((ra, b"\r\n"), (rb, b"\n")):
        d.mkdir()
        (d / "caps.txt").write_bytes(b"1" + eol + b"2" + eol)
        np.save(d / "t.npy", np.arange(3))
    assert F.res_equal(str(ra), str(rb))["equal"]
    np.save(rb / "t.npy", np.arange(3, dtype=np.uint8))
    assert F.res_equal(str(ra), str(rb))["diff"] == ["t.npy: differs"]
    # парная разность по группам
    ev = tmp_path / "ev"
    ev.mkdir()
    base = dict(ug=[1, 2, 3], fold=["np", "np", "nplib"], regime=["c1", "c2", "c3"], rr_base=[0.5, 1.0, 0.0])
    pd.DataFrame(dict(base, rr_new=[0.5, 1.0, 0.25])).to_parquet(ev / "a.parquet")
    pd.DataFrame(dict(base, rr_new=[1.0, 1.0, 0.0])).to_parquet(ev / "b.parquet")
    pr = F.paired(str(ev / "a.parquet"), str(ev / "b.parquet"))
    assert pr["same_groups"] and abs(pr["d"] - 0.25 / 3) < 1e-12 and pr["n_changed"] == 2 and pr["base_equal"]
    rows = F.table_rows(dict(n_groups=3, new_feats=["x"], table=[dict(fold="all", regime="ALL", n=3, base=0.9, new=0.91,
                                                                      d=0.01, lo90=0, hi90=0.02)]))
    assert rows["all"]["new"] == 0.91 and rows["np_ALL"] is None
    ref = F.g3_ref(dict(ok=True, all=dict(base=0.9071, new=0.9171)), dict(base=0.9051, new=0.9171), 0.003)
    assert ref["ok"] and not F.g3_ref(dict(ok=True, all=dict(base=0.9091, new=0.9171)), dict(base=0.9051, new=0.9171),
                                       0.003)["ok"]


def test_featlib_wait_old(tmp_path, monkeypatch):
    """Файлы моложе 60 с build_feats молча пропускает: wait_old ждёт (ограниченно) и падает на «будущем» mtime."""
    import featlib as F
    f = tmp_path / "ctx_s0_c000.pkl"
    f.write_bytes(b"x")
    t = D.time.time() - 200
    os.utime(f, (t, t))
    assert F.wait_old([str(f)])["waited"] == 0
    t = D.time.time() + 3600
    os.utime(f, (t, t))
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    with pytest.raises(D.C12RFail, match="MTIME"):
        F.wait_old([str(f)], max_wait=0.0)


# our stand-in for build_feats.py with a pool that loses a worker (k8a v1 28.10: OOM-killed worker, Pool.map waits forever):
# with --procs > 1 it builds one file, leaves a cut npz of the next one and then hangs (STUB_MODE=stall), dies by SIGKILL
# (oom) or exits with an error (error); with --procs 1 it builds every file that is missing (build_feats.py:34)
STUB_BF_STALL = r'''
import argparse, glob, os, sys, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--fams'); ap.add_argument('--procs', type=int); a = ap.parse_args()
OUT, CTX = os.environ['FE_FEATS'], os.environ['FE_CTX']
files = sorted(glob.glob(CTX + '/ctx_*.pkl')); fams = a.fams.split(',')
print(f'{len(files)} ctx files, families {fams}, procs {a.procs}', flush=True)
mode = os.environ.get('STUB_MODE', 'stall')
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, '.slot0'), 'w').write(str(os.getpid()))
done = 0
for i, fn in enumerate(files):
    bn = os.path.basename(fn)[:-4]
    todo = [f for f in fams if not os.path.exists(f'{OUT}/{f}/{bn}.npz')]
    if not todo:
        continue
    if a.procs > 1 and done >= 1:
        os.makedirs(f'{OUT}/{todo[0]}', exist_ok=True)
        open(f'{OUT}/{todo[0]}/{bn}.npz', 'wb').write(b'PK\x03\x04cut')
        if mode == 'oom':
            os.kill(os.getpid(), 9)
        if mode == 'error':
            sys.exit(3)
        time.sleep(3600)
    for f in todo:
        os.makedirs(f'{OUT}/{f}', exist_ok=True)
        np.savez(f'{OUT}/{f}/{bn}.npz', ug=np.array([i], np.int64), n=np.array([1], np.int64),
                 F=np.zeros((1, 1), np.float32), names=np.array(['x']))
    done += 1
    print(f'  [p0] {bn} {done} queries 1s (100 ms/q)', flush=True)
print('done', done)
'''


@pytest.mark.parametrize("mode", ["stall", "oom", "error"])
def test_build_feats_stall_restart(tmp_path, monkeypatch, mode):
    """k8a v1 (28.10): воркер пула build_feats убит (OOM), Pool.map ждёт вечно -> таймаут шага. Сторож featlib.build_feats:
    нет строки прогресса stall_s секунд (stall) или смерть от сигнала не по нашему таймауту (oom) -> kill группы, обрезанные
    npz удаляются, перезапуск с --procs 1 (готовые npz пропускаются); ошибка с кодом > 0 (error) не перезапускается."""
    import featlib as F
    R = tmp_path / "R"
    (R / F.FE).mkdir(parents=True)
    (R / F.FE / "build_feats.py").write_text(STUB_BF_STALL)
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    for k in range(4):
        (ctx / f"ctx_s0_c00{k}.pkl").write_bytes(b"x")
    feats = tmp_path / "feats"
    monkeypatch.setattr(D, "R", str(R))
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    monkeypatch.setenv("STUB_MODE", mode)
    run = D.Run(dict(kernel="k8a", slug="x"))
    t0 = D.time.time()
    rep = F.build_feats(run, "fx", ["ids", "fragnet"], str(feats), 4, timeout=300, ctx=str(ctx), procs=2, stall_s=3)
    assert D.time.time() - t0 < 120
    assert not list(feats.glob(".slot*"))
    a0 = rep["attempts"][0]
    assert a0["procs"] == 2 and a0["step"] == "fx"
    if mode == "error":
        assert not rep["ok"] and rep["restarts"] == 0 and a0["rc"] == 3 and not a0["stalled"]
        assert rep["dropped_after"] == ["ids/ctx_s0_c001.npz"] and rep["npz"] == dict(ids=1, fragnet=1)
        return
    assert rep["ok"], rep
    assert rep["restarts"] == 1 and rep["n_ctx"] == 4 and rep["procs"] == 2
    a1 = rep["attempts"][1]
    assert a1["procs"] == 1 and a1["rc"] == 0 and a1["step"] == "fx_r1" and not a1["stalled"]
    assert a1["dropped_before"] == ["ids/ctx_s0_c001.npz"] and a1["n_dropped"] == 1
    if mode == "stall":
        assert a0["stalled"] and a0["rc"] in (-15, -9) and not a0["timed_out"]
        assert any(n.startswith("STALL fx:") for n in run.manifest["notes"])
    else:
        assert a0["rc"] == -9 and not a0["stalled"]
    assert rep["npz"] == dict(ids=4, fragnet=4)
    assert all(F.npz_ok(str(p)) for p in feats.glob("*/*.npz"))
    assert (tmp_path / "out" / "logs" / "fx_r1.log").is_file()


def _run_py_env(d: pathlib.Path, tmp: pathlib.Path, inp: pathlib.Path, **extra):
    env = dict(os.environ, C12R_OUT=str(tmp / "out"), C12R_R=str(tmp / "R"), C12R_INPUT=str(inp),
               C12R_LIB=str(tmp / "lib"), **extra)
    r = subprocess.run([sys.executable, "-I", str(d / "run.py")], env=env, capture_output=True, text=True, timeout=900)
    g = json.loads((tmp / "out" / "gates.json").read_text())
    m = json.loads((tmp / "out" / "manifest.json").read_text())
    return r, g, m


@needs_ahmed
@pytest.mark.parametrize("kernel", ["k7", "k8a", "k8b"])
def test_run_py_dry_run_on_fake_inputs(kernel, fake_inputs, tmp_path, monkeypatch):
    """run.py k7 / k8a / k8b на подложных входах с C12R_DRY_RUN=1: пины сверены, RDKit (2026.03.3 из .venv), раскладка
    с патчами, сборка sim1x (12 ctx по пинам) и суммы G2 (подложные — не сходятся с эталоном), у k8b — вид feats_OD;
    затем остановка ДО первого шага с кодом ahmed (ни одного лога шага)."""
    inp, _, _ = fake_inputs
    monkeypatch.setattr(B, "PINS", _fake_pins_file(tmp_path, fake_inputs))
    d = B.build(kernel, out_root=tmp_path / "b")
    assert not B.config(kernel)["draft"]
    r, g, m = _run_py_env(d, tmp_path / "run", inp, C12R_DRY_RUN="1")
    assert r.returncode == 0, r.stderr[-3000:]
    assert g["status"] == "FAIL" and "dry_run" in g["gates"] and "fatal" not in g["gates"], g["gates"].get("fatal")
    assert not g["gates"]["G2_sum"]["ok"] and g["gates"]["G2_sum"]["queries"] == 24
    assert len(m["upstream"]) == len([1 for s in B.config(kernel)["inputs"].values() if s["kind"] == "kernel"])
    assert not m["steps"] and not (tmp_path / "run" / "out" / "logs").exists()
    if kernel in ("k7", "k8a"):
        assert g["gates"]["assembly"]["ok"] and g["gates"]["assembly"]["n_ctx"] == 12
        assert len(os.listdir(tmp_path / "run" / "R" / "work/analysis/v1fe/sim1x/ctx")) == 12
    if kernel == "k8b":
        assert g["gates"]["feats_OD_rows"]["ok"], g["gates"]["feats_OD_rows"]
        rep = json.loads((tmp_path / "run" / "out" / "k8b_report.json").read_text())
        assert rep["feats"]["links"]["built"] == ["derivation", "fragnet"]
    if kernel == "k7":
        assert any(p["variant"] == "simulate_cpu" for p in m["patches"])


@pytest.mark.skipif(not K1_RECORD.is_file(), reason="нет записи k1 (docs/c12r-records/k1/zenodo_record.json)")
def test_run_py_k9_bundle_on_fake_inputs(tmp_path, monkeypatch):
    """k9 целиком (кода ahmed в нём нет) на подложных входах: бандл out/v4b_own — fe_Dp, R1, res k2r + фикстура k8a,
    LICENSE (два полных MIT), NOTICE со строкой CC BY 4.0 (title / creators из записи k1 дословно, «fine-tuned
    (modified) by kratosyan, 2026»), MANIFEST в формате V4B (fe_models [A, B, D'] с пинами V4B, ranker, files = sha256)."""
    inp = tmp_path / "input"
    nb = inp / "notebooks" / "kratosyan"
    fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
    feats = [f"b{i}" for i in range(94)] + [f"{fams[i % 5]}__x{i}" for i in range(66)]
    files = {
        "K0": {"snap/v4b/MANIFEST.json": json.dumps(dict(families=fams, engine="v1 (v3.6 backbone)")).encode()},
        "K1": {"zenodo_record.json": K1_RECORD.read_bytes()},
        "K2R": {f"res/{r}": r.encode() for r in ("frag2/caps.txt", "analog_struct/pool_hash.npy",
                                                 "fragnet/stageB.txt", "derivation/prior_tables.pkl")},
        "K5": {"fe_Dp.pt": b"dprime"},
        "K8A": {"res_O/derivation/parity_fixture.pkl": b"fixture"},
        "K8B": {"ranker_R1.pkl": b"r1", "ranker_R1.json": json.dumps(dict(fams=fams, rounds=500, seeds="0,1,2,3",
                                                                          n_groups=11086, n_rows=1204705,
                                                                          features=feats)).encode()}}
    slugs = {"K0": B.SLUGS["k0"], "K1": B.SLUGS["k1"], "K2R": B.SLUGS["k2r"], "K5": B.SLUGS["k5"], "K8A": B.SLUGS["k8a"],
             "K8B": B.SLUGS["k8b"]}
    pins = {f"kratosyan/{slugs[n]}": _fake_kernel_out(nb / slugs[n], f, run_id=f"r{n}") for n, f in files.items()}
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, pins))
    d = B.build("k9", out_root=tmp_path / "b")
    r, g, m = _run_py_env(d, tmp_path / "run", inp)
    assert r.returncode == 0, r.stderr[-3000:]
    assert g["status"] == "PASS", g["gates"]
    out = tmp_path / "run" / "out" / "v4b_own"
    man = json.loads((out / "MANIFEST.json").read_text())
    v4b = B.load_json(B.AHMED_SHA)["datasets"][B.V4B]["files"]
    assert [(x["name"], x["src"], x["file"]) for x in man["fe_models"]] == [("A", "v4b", "fe_A.pt"), ("B", "v4b", "fe_B.pt"),
                                                                            ("D'", "bundle", "fe_Dp.pt")]
    assert [x["sha256"] for x in man["fe_models"]] == [v4b["fe_A.pt"]["sha256"], v4b["fe_B.pt"]["sha256"],
                                                       _sha(b"dprime")]
    assert man["ranker"]["file"] == "ranker_R1.pkl" and man["ranker"]["sha256"] == _sha(b"r1") and \
        man["ranker"]["n_boosters"] == 4 and man["ranker"]["n_features"] == 160
    assert man["families"] == fams and len(man["family_features"]) == 66 and man["run_id"] == g["run_id"]
    for rel, h in man["files"].items():
        assert _sha((out / rel).read_bytes()) == h, rel
    assert set(man["files"]) == {"fe_Dp.pt", "ranker_R1.pkl", "ranker_R1.json", "LICENSE", "NOTICE",
                                 "res/frag2/caps.txt", "res/analog_struct/pool_hash.npy", "res/fragnet/stageB.txt",
                                 "res/derivation/prior_tables.pkl", "res/derivation/parity_fixture.pkl"}
    assert (out / "LICENSE").read_text(encoding="utf-8") == B.LICENSE_TEXT
    notice = (out / "NOTICE").read_text(encoding="utf-8")
    rec = json.loads(K1_RECORD.read_text())["metadata"]
    assert notice.startswith(B.BUNDLE_NOTICE) and f"{rec['title']} (Bushuiev, Roman), Zenodo record 10997887" in notice
    assert "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); fine-tuned (modified) by " \
           "kratosyan, 2026" in notice
    assert set(man["sources"]) == set(slugs) and man["sources"]["K8B"]["run_id"] == "rK8B"
    # путь бандла длиннее корня V4B: find('MANIFEST.json') без префикса его не предпочтёт
    assert len("/kaggle/input/notebooks/kratosyan/casmi-c12r-v4b/out/v4b_own/MANIFEST.json") > len(
        "/kaggle/input/datasets/ahmedberatozer/casmi26-v4b-models/MANIFEST.json")
    # c21 (--v4b-own), ячейка 8: блок MANIFEST бандла (prepare_kaggle_e006.V4B_OWN_MAN_NEW) на этом выходе k9 с его
    # пинами: A / B — из V4B, D' и R1 — из бандла, fe_v4/res дерева кода — res бандла; правка файла бандла — assert
    _v4b_own_block_on_bundle(tmp_path, monkeypatch, tmp_path / "run" / "out", g["run_id"])


def _v4b_own_block_on_bundle(tmp_path, monkeypatch, k9_out: pathlib.Path, run_id: str) -> None:
    import glob as _glob
    import shutil as _sh
    import prepare_kaggle_e006 as pk
    inp = tmp_path / "input_c21"
    broot = inp / "notebooks" / "kratosyan" / pk.V4B_OWN_KERNEL
    _sh.copytree(k9_out, broot / "out")
    bundle = broot / "out" / "v4b_own"
    pins = {"format": 1, "kernels": {f"kratosyan/{pk.V4B_OWN_KERNEL}": dict(
        version=1, run_id=run_id, status="PASS",
        files={f"out/v4b_own/{f}": _sha((bundle / f).read_bytes()) for f in pk.V4B_OWN_FILES})}}
    (tmp_path / "pins_c21.json").write_text(json.dumps(pins))
    monkeypatch.setattr(pk, "C12R_PINS", tmp_path / "pins_c21.json")
    v4mod = inp / "datasets" / "ahmedberatozer" / "casmi26-v4b-models"
    code = v4mod / "code"
    for rel, text in (("fe_v4/ctxlib.py", "# ctxlib"), ("fe_v4/fams/derivation.py", "# derivation"),
                      ("fe_v4/res/frag2/caps.txt", "ahmed caps"), ("casmi/engine.py", "# engine")):
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text)
    blk = pk.v4b_own_man_block("kratosyan")
    assert blk.count("'/tmp/v4b_own_code'") == 1 and "DRAFT" not in blk
    tree = tmp_path / "v4b_own_code"
    blk = blk.replace("'/tmp/v4b_own_code'", repr(str(tree)))

    def find(pat):                                           # as find() of the notebook: the shortest match
        hits = sorted(_glob.glob(os.path.join(str(inp), "**", pat), recursive=True), key=len)
        assert hits, pat
        return hits[0]

    def run_block():
        ns = dict(os=os, json=json, find=find, sha256=lambda p: _sha(pathlib.Path(p).read_bytes()),
                  AHMED_SHA_PINS=pk.ahmed_sha_pins(v4b_own=True), V4MOD=str(v4mod), V4CODE=str(code))
        exec(compile(blk, "<c21 cell 8: V4B-OWN>", "exec"), ns)
        return ns
    ns = run_block()
    assert ns["V4B_OWN_FE"] == [str(v4mod / "fe_A.pt"), str(v4mod / "fe_B.pt"), str(bundle / "fe_Dp.pt")]
    assert ns["V4B_OWN_RANKER"] == str(bundle / "ranker_R1.pkl") and ns["MAN"]["run_id"] == run_id
    assert ns["V4CODE"] == str(tree) and os.path.islink(tree / "fe_v4" / "res")
    assert os.path.realpath(tree / "fe_v4" / "res") == os.path.realpath(bundle / "res")
    assert os.path.realpath(tree / "fe_v4" / "ctxlib.py") == str(code / "fe_v4" / "ctxlib.py")
    assert (tree / "fe_v4" / "res" / "frag2" / "caps.txt").read_text() != "ahmed caps"   # the bundle's res, not V4B's
    assert os.path.realpath(tree / "casmi" / "engine.py") == str(code / "casmi" / "engine.py")
    (bundle / "res" / "frag2" / "caps.txt").write_text("edited")
    with pytest.raises(AssertionError, match="differ from its MANIFEST"):
        run_block()


def test_dview_gv_compare_tolerance():
    """GV (поправка 29.10 после k7 v1): допуск 2 ulp fp16 при max(|z|, 1); старое правило (2 ulp при |z|) считается как
    n_over_2ulp. Шум fp32 у нуля (k7 v1: |dz| до 6.1e-5) проходит; сдвиг логитов от чужого чекпойнта — нет."""
    import numpy as np
    import dview

    fresh = dview.gv_stat
    old = np.array([[1e-4, 0.0, 200.0, -3.0], [0.5, -0.002, 7.0, 221.0]], np.float32)
    st = fresh()
    dview.gv_compare(old.copy(), old, st)
    assert st["n_dz_nonzero"] == 0 and st["n_over_tol"] == 0 and st["n_over_2ulp"] == 0 and st["max_abs_dz"] == 0.0
    noise = np.array([[6e-5, 1e-5, 6e-5, 1e-3], [3e-5, 2e-5, 0.0, 6.1e-5]], np.float32)
    st = fresh()
    dview.gv_compare(old + noise, old, st)
    assert st["n_over_tol"] == 0 and st["n_dz_nonzero"] == 7
    assert st["n_over_2ulp"] == 3                                  # 1e-4, 0.0, -0.002 (old rule); 0.5 stays within
    assert st["max_abs_z_over_2ulp"] == np.float32(0.002) and 0 < st["max_ratio_tol"] < 1
    assert len(st["worst"]) == dview.GV_WORST and st["worst"][0][1] == max(w[1] for w in st["worst"])
    assert st["max_abs_z"] == np.float32(221.0)
    st2 = dict(st)                                                 # a second array accumulates
    dview.gv_compare(old + noise, old, st2)
    assert st2["n_over_2ulp"] == 6 and st2["n_dz_nonzero"] == 14 and len(st2["worst"]) == dview.GV_WORST
    wrong = old + np.float32(0.01) * np.sign(old + np.float32(1e-9)) + np.float32(0.05) * (np.abs(old) < 8)
    st = fresh()
    dview.gv_compare(wrong, old, st)
    assert st["n_over_tol"] >= 5 and st["max_ratio_tol"] > 1      # |z| < 8: 2 ulp <= 0.0156 < 0.05
    assert 2 * float(np.spacing(np.float16(1.0))) == 2 ** -9 and dview.GV_FLOOR == 1.0
    # non-finite: the same NaN / inf on both sides is reproduced (reported); a mismatch is over both tolerances
    z = np.array([0.5, 3.0, -2.0, 10.0], np.float32)
    for bad, n_tol in ((np.array([0.5, np.nan, -2.0, 10.0], np.float32), 1),
                       (np.full(4, np.nan, np.float32), 4), (np.array([0.5, 3.0, np.inf, 10.0], np.float32), 1)):
        st = fresh()
        dview.gv_compare(bad, z, st)
        assert st["n_over_tol"] == n_tol and st["n_over_2ulp"] == n_tol and st["n_dz_nonzero"] == n_tol, bad
        assert st["n_nonfinite"] == n_tol and st["max_abs_dz"] == float("inf") and st["max_abs_z"] == 10.0
    both = np.array([np.nan, 1.0, np.inf, -np.inf], np.float32)
    st = fresh()
    dview.gv_compare(both.copy(), both, st)
    assert st["n_over_tol"] == 0 and st["n_dz_nonzero"] == 0 and st["n_nonfinite"] == 3 and st["max_abs_dz"] == 0.0
    st = fresh()                                                   # |z| above the fp16 range: clipped, not inf spacing
    dview.gv_compare(np.array([7.05e4, 1.0e5], np.float32), np.array([7.0e4, 1.0e5], np.float32), st)
    assert st["n_over_tol"] == 1 and st["max_abs_z"] == 1.0e5
    # per-file counters fold into the part's stat
    tot, f1, f2 = dview.gv_stat(), dview.gv_stat(), dview.gv_stat()
    dview.gv_compare(old + noise, old, f1)
    dview.gv_compare(old.copy(), old, f2)
    dview.gv_fold(tot, f1); dview.gv_fold(tot, f2)
    assert tot["n_elements"] == 16 and tot["n_dz_nonzero"] == 7 and tot["n_over_2ulp"] == 3 and tot["worst"][0][1] > 0
    assert set(dview.gv_stat()) == set(dview.GV_SUM) | set(dview.GV_MAX) | {"worst"}


def test_dview_cli_compat():
    """dview.py: k3 (GV-пробник на GPU) вызывает его прежней командой (умолчания --device cuda, --part 0/1);
    k7 — с --device по k6 и двумя частями; запись ctx в режиме check (GV2) и обязательный --out_ctx у recompute."""
    import ast as _ast
    src = (B.LIB_DIR / "dview.py").read_text()
    tree = _ast.parse(src)
    adds = {_ast.literal_eval(n.args[0]): {k.arg: _ast.unparse(k.value) for k in n.keywords} for n in _ast.walk(tree)
            if isinstance(n, _ast.Call) and getattr(n.func, "attr", "") == "add_argument"}
    assert adds["--device"]["default"] == "'cuda'" and adds["--part"]["default"] == "0" and adds["--nparts"]["default"] == "1"
    assert "bank = fpnet6.ModelBank([a.model], device=a.device)" in src and 'device="cuda"' not in src
    assert "torch.set_num_threads(" in src and "return files[a.part::a.nparts]" in src
    assert adds["--model"]["default"] == "''" and "passthrough" in _ast.unparse(tree)
    # passthrough (GV2 of k7) returns before any import of ahmed's code
    main_src = _ast.get_source_segment(src, next(n for n in tree.body if isinstance(n, _ast.FunctionDef)
                                                 and n.name == "main"))
    assert main_src.index("return passthrough(a)") < main_src.index("import simulate_v1ctx")
    pt = next(n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == "passthrough")
    assert not [n for n in _ast.walk(pt) if isinstance(n, (_ast.Import, _ast.ImportFrom))]
    k7 = (B.LIB_DIR / "k7_dview.py").read_text()
    assert '"--device",' in k7 and '"--part", str(i), "--nparts", str(n)' in k7


# ------------------------------------------------------------------- k8a / k8b: orchestration on stub scripts (not ahmed's)
# Our own stand-ins for build_feats.py / evalfe.py / train_v4_ranker.py / res_derivation.py / ctxlib.py / fams.derivation /
# casmi.ranker with the same CLI, env (FE_*), output files and log lines the kernel modules parse. They let the k8a / k8b
# step logic (res switching, views, gates, outputs for k8b / k9) run end to end locally without executing ahmed's code.
STUB_CTXLIB = r'''
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'work', 'analysis', 'engine_v6', 'code'))
SIM = os.environ['FE_SIM']
def load_meta_all():
    ms = []
    for f in sorted(glob.glob(SIM + '_[0-9]_meta.parquet')):
        m = pd.read_parquet(f); m['shard'] = int(f[len(SIM) + 1]); ms.append(m)
    m = pd.concat(ms, ignore_index=True)
    m['ug'] = m.shard.values * 10_000_000 + m.gid.values
    return m.sort_values('ug').reset_index(drop=True)
class BaseRows:
    features = ['b0', 'b1', 'b2']
    def __init__(self):
        self.n = dict(zip(load_meta_all().ug, load_meta_all().n_cand))
    def get(self, ug):
        n = int(self.n[ug]); X = np.tile(np.arange(n, dtype=np.float32)[:, None], (1, 3)); y = np.zeros(n, np.float32)
        y[0] = 1
        return X, y
'''
STUB_BUILD_FEATS = r'''
import argparse, glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--fams'); ap.add_argument('--procs', type=int); a = ap.parse_args()
OUT, CTX, SIM = os.environ['FE_FEATS'], os.environ['FE_CTX'], os.environ['FE_SIM']
files = sorted(glob.glob(CTX + '/ctx_*.pkl')); fams = a.fams.split(',')
print(f'{len(files)} ctx files, families {fams}, procs {a.procs}', flush=True)
nc = {}
for f in glob.glob(SIM + '_[0-9]_meta.parquet'):
    m = pd.read_parquet(f)
    nc.update({(int(f[len(SIM) + 1]), int(g)): int(n) for g, n in zip(m.gid, m.n_cand)})
NAMES = {'ids': ['pid'], 'fragnet': ['fn_a', 'fn_b'], 'model_views': ['fzD_gap', 'fzD_rank'], 'derivation': ['dp_hit'],
         'frag2': ['mix_rank'], 'analog_struct': ['st_rank']}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'res_seen_' + '_'.join(fams) + '.txt'), 'w') as fh:
    fh.write(os.path.realpath(os.path.join(HERE, 'res')))
done = 0
for fn in files:
    bn = os.path.basename(fn)[:-4]; s = int(bn.split('_')[1][1:]); k = int(bn.split('_c')[1])
    ug = [s * 10_000_000 + g for g in (2 * k, 2 * k + 1)]; n = [nc[(s, g)] for g in (2 * k, 2 * k + 1)]
    todo = [f for f in fams if not os.path.exists(f'{OUT}/{f}/{bn}.npz')]     # as build_feats.py:34
    drift = open(fn, 'rb').read().startswith(b'drift')                         # k7 stub: a near-tie swapped by drift
    for fam in todo:
        os.makedirs(f'{OUT}/{fam}', exist_ok=True)
        F = np.full((sum(n), len(NAMES[fam])), 0.5, np.float32)
        if fam == 'model_views' and drift:
            F[0, 1] = 0.75
        np.savez(f'{OUT}/{fam}/{bn}.npz', ug=np.array(ug, np.int64), n=np.array(n, np.int64), F=F, names=np.array(NAMES[fam]))
    if todo:
        done += 2
        print(f'  [p0] {bn} 2 queries 1s (100 ms/q)', flush=True)
print('done', done)
'''
STUB_EVALFE = r'''
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import ctxlib
FE = os.environ.get('FE_FEATS'); EV = os.environ.get('FE_EVAL')
def load_family(name):
    d, names = {}, None
    for f in sorted(glob.glob(f'{FE}/{name}/*.npz')):
        with np.load(f, allow_pickle=False) as z:
            names = [str(x) for x in z['names']]; off = np.r_[0, np.cumsum(z['n'])]
            for i, u in enumerate(z['ug']):
                d[int(u)] = z['F'][off[i]:off[i + 1]]
    return d, names or []
def rr_groups(score, y, starts, ends):
    out = np.zeros(len(starts))
    for i, (a, b) in enumerate(zip(starts, ends)):
        ys, ss = y[a:b], score[a:b]
        if ys.max() <= 0:
            continue
        ts = ss[ys > 0].max(); r = 1 + (ss > ts).sum() + 0.5 * ((ss == ts).sum() - 1)
        out[i] = 1.0 / r if r <= 25 else 0.0
    return out
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('--bag', '--fams', '--only', '--tag', '--threads'):
        ap.add_argument(k)
    a = ap.parse_args()
    m = ctxlib.load_meta_all(); m = m[m.has_truth > 0].reset_index(drop=True)
    new = {'v1_all4_b3': 0.9156590143752009, 'v1_all5_b3': 0.9171384487040553}.get(a.tag, 0.917)
    os.makedirs(EV, exist_ok=True)
    bc = os.path.join(EV, 'base_0123abcd.npy')
    if not os.path.exists(bc):
        np.save(bc, np.zeros(3))
    json.dump(dict(tag=a.tag, n_groups=len(m), new_feats=a.only.split(','), fams=a.fams.split(','), feats=FE,
                   table=[dict(fold='all', regime='ALL', n=len(m), base=0.9051020733132245, new=new, d=new - 0.9051,
                               lo90=0.0, hi90=0.02)]), open(f'{EV}/{a.tag}.json', 'w'))
    rr = np.full(len(m), 0.5) + {'v4b_O': 0.01, 'v4b_OD': 0.012}.get(a.tag, 0.0)
    pd.DataFrame(dict(ug=m.ug, sid=m.gid, fold='np', regime='c1', rr_base=0.4, rr_new=rr, w_temp=1.0)).to_parquet(
        f'{EV}/{a.tag}_rr.parquet', index=False)
    print(f'groups {len(m)} rows {int(m.n_cand.sum())} new feats {len(a.only.split(","))} (0s)', flush=True)
'''
STUB_TRAIN = r'''
import argparse, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ctxlib
sys.argv.remove('--no_lock')
ap = argparse.ArgumentParser()
for k in ('--fams', '--only', '--rounds', '--lr', '--seeds', '--threads', '--out'):
    ap.add_argument(k)
a = ap.parse_args()
assert os.path.isabs(a.out)
m = ctxlib.load_meta_all(); t = m[m.has_truth > 0]
nf = 3 + len(a.only.split(','))
print(f'groups {len(t)} of {len(m)} (coverage {len(m)}), rows {int(t.n_cand.sum())}, features {nf} (0s)', flush=True)
pickle.dump(dict(features=[], params={}, rounds=500, boosters=[], feats=os.environ['FE_FEATS']), open(a.out, 'wb'))
json.dump(dict(fams=a.fams.split(','), n_groups=len(t), features=['b0'] * nf), open(a.out.replace('.pkl', '.json'), 'w'))
'''
STUB_RES_DERIVATION = r'''
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
src = os.path.join(ROOT, 'work', 'analysis', 'class3_v2', 'prior_tables.pkl')
dst = os.path.join(HERE, 'res', 'derivation', 'prior_tables.pkl')
assert open(src, 'rb').read() == open(dst, 'rb').read()
fx = os.path.join(HERE, 'res', 'derivation', 'parity_fixture.pkl')
open(fx, 'wb').write(b'fixture-from-' + os.environ['FE_CTX'].encode())
print('tables', dst, 'md5', flush=True)
print('fixture', fx, 200, 'cases, rdkit', '2026.03.3', flush=True)
print('parity: 1500 products, 1429 with prior features, 71 not reproduced, 26369 sibling entries compared; mismatches 0; port 1.0s')
'''
STUB_RANKER = r'''
import pickle
import numpy as np
class RankerBag:
    def __init__(self):
        self.features, self.params, self.boosters = [], {}, [1, 2, 3, 4]
    @classmethod
    def load(cls, path):
        pickle.load(open(path, 'rb')); return cls()
    def predict(self, X, names=None):
        return -X[:, 0] + 1e-3 * X[:, -1]
'''


def _stub_tree(R: pathlib.Path) -> None:
    fe = R / "work" / "analysis" / "fe_v4"
    (fe / "fams").mkdir(parents=True)
    (R / "work" / "analysis" / "class3_v2").mkdir(parents=True)
    (R / "work" / "analysis" / "engine_v6" / "code" / "casmi").mkdir(parents=True)
    for n, t in (("ctxlib.py", STUB_CTXLIB), ("build_feats.py", STUB_BUILD_FEATS), ("evalfe.py", STUB_EVALFE),
                 ("train_v4_ranker.py", STUB_TRAIN), ("res_derivation.py", STUB_RES_DERIVATION)):
        (fe / n).write_text(t)
    (fe / "fams" / "__init__.py").write_text("")
    (fe / "fams" / "derivation.py").write_text("def self_test():\n    return 0\n")
    (R / "work" / "analysis" / "engine_v6" / "code" / "casmi" / "__init__.py").write_text("")
    (R / "work" / "analysis" / "engine_v6" / "code" / "casmi" / "ranker.py").write_text(STUB_RANKER)
    (fe / "v4_only.txt").write_text("derivation:dp_hit,frag2:mix_rank,analog_struct:st_rank,model_views:fzD_gap\n")
    (fe / "v4b_only.txt").write_text("derivation:dp_hit,frag2:mix_rank,analog_struct:st_rank,model_views:fzD_gap,"
                                     "fragnet:fn_a,fragnet:fn_b\n")


def _stub_inputs(tmp_path) -> tuple[dict, dict]:
    """Inputs of k8a / k8b as mounted roots + their pins (the fake k6 outputs, k2r res, K0 v4b res / ranker / eval refs)."""
    import pickle as _pk
    import numpy as np
    files = {
        "K0": {"snap/v4b/ranker_v4b.pkl": _pk.dumps({"features": []}),
               **{f"snap/v4b/code/fe_v4/res/{r}": r.encode() for r in ("frag2/caps.txt", "analog_struct/pool_hash.npy",
                                                                       "fragnet/stageB.txt",
                                                                       "derivation/prior_tables.pkl")},
               **{f"snap/tc/v1fe_sim1x/eval/{t}.json": json.dumps(dict(table=[dict(fold="all", regime="ALL", **ref)]))
                  .encode() for t, ref in B.G3_REF.items()}},
        "K2R": {f"res/{r}": r.encode() for r in ("frag2/caps.txt", "analog_struct/pool_hash.npy", "fragnet/stageB.txt")},
        **{n: _k6_files(sh) for n, sh in (("K6S01", (0, 1)), ("K6S23", (2, 3)), ("K6S45", (4, 5)))}}
    files["K2R"]["res/derivation/prior_tables.pkl"] = b"OUR TABLES"
    files["K2R"]["res/frag2/caps.txt"] = b"frag2/caps.txt".replace(b"/", b"/")   # = V4B
    roots, pins = {}, {}
    for n, f in files.items():
        root = tmp_path / "in" / n
        pins[n] = _fake_kernel_out(root, f, run_id=f"r{n}")
        roots[n] = str(root)
        t = D.time.time() - 600
        for dp, _, fn in os.walk(root):
            for x in fn:
                os.utime(os.path.join(dp, x), (t, t))
    np.random.seed(0)
    return roots, pins


def test_k8a_k8b_orchestration_on_stubs(tmp_path, monkeypatch):
    """k8a и k8b до конца на заглушках (наш код вместо скриптов ahmed, тот же CLI / env / выходы / строки логов): res
    переключается (feats_A — на ресурсах V4B, GR(г) и feats_O — на своих), feats_O собирает только derivation + fragnet
    (frag2 / analog_struct равны V4B), R0 / G4 / G3 / парные разности считаются и попадают в ворота, выходы для k8b / k9
    на месте; k8b собирает feats_OD (model_views k7), v4b_OD, R1 и g4b на выходах k8a. Статус PASS у обоих."""
    import k8a_rank
    import k8b_rank
    import pandas as pd
    roots, pins = _stub_inputs(tmp_path)
    R = tmp_path / "w" / "R"
    _stub_tree(R)
    monkeypatch.setattr(D, "R", str(R))
    monkeypatch.setattr(D, "OUT", str(tmp_path / "w" / "out_a"))
    monkeypatch.setattr(D, "open_inputs", lambda run: {n: roots.get(n, "/nonexistent") for n in run.cfg["inputs"]})
    monkeypatch.setattr(D, "install_rdkit", lambda root: "2026.03.3")
    monkeypatch.setattr(D, "layout", lambda run, r, ops: (R / "work/analysis/fe_v4/res").symlink_to(
        os.path.join(roots["K0"], "out/snap/v4b/code/fe_v4/res")))
    expect = dict(queries=24, has_truth=18, rows_truth_groups=84, tol=0.005)
    cfg = B.config("k8a")
    cfg.update(g2_expect=expect, n_features=9)
    for n in ("K0", "K2R", "K6S01", "K6S23", "K6S45"):
        cfg["inputs"][n]["pin"] = pins[n]
    run = D.Run(cfg)
    st = k8a_rank.main(cfg, run)
    out = tmp_path / "w" / "out_a"
    assert st == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    tfa, tfo = tmp_path / "w" / "feats_A", tmp_path / "w" / "feats_O"           # sets built in /tmp/c12r
    assert (tfa / "res_seen_ids_derivation_frag2_analog_struct_model_views_fragnet.txt").read_text() == \
        os.path.realpath(os.path.join(roots["K0"], "out/snap/v4b/code/fe_v4/res"))
    assert (tfo / "res_seen_derivation_fragnet.txt").read_text() == os.path.realpath(tmp_path / "w" / "res_O")
    links = json.loads((out / "feats_O_links.json").read_text())
    assert links["built"] == ["derivation", "fragnet"] and links["res_equal"]["frag2"]["equal"]
    # out/: one pack per family (no npz files), members = the npz of the set, byte for byte
    assert sorted(os.listdir(out / "feats_O")) == ["derivation.c12rpack", "fragnet.c12rpack"]
    assert sorted(os.listdir(out / "feats_A")) == sorted(f"{f}.c12rpack" for f in FAMS6)
    assert not list(out.rglob("*.npz")) and not list(out.rglob("*.part"))
    import zipfile
    with zipfile.ZipFile(out / "feats_A" / "model_views.c12rpack") as z:
        assert sorted(z.namelist()) == sorted(os.listdir(tfa / "model_views")) and len(z.namelist()) == 12
        assert z.read("ctx_s3_c001.npz") == (tfa / "model_views" / "ctx_s3_c001.npz").read_bytes()
    assert run.gates["feats_A"]["packed"] == {f: 12 for f in FAMS6}
    assert run.gates["feats_O"]["packed"] == {"derivation": 12, "fragnet": 12}
    n_out = sum(1 for p in out.rglob("*") if p.is_file())
    assert n_out < 60, n_out                                               # does not grow with the ctx files
    assert (out / "res_O" / "derivation" / "parity_fixture.pkl").read_bytes().startswith(b"fixture-from-")
    assert run.gates["GR_d"]["mismatches"] == 0 and run.gates["GR_d"]["self_test"] == 0
    assert run.gates["G2_sum"]["queries"] == 24 and run.gates["meta_all"]["got"] == 24
    assert run.gates["R0"]["groups"] == 18 and run.gates["R0"]["features"] == 9
    assert run.gates["G4"]["top1_agree"] == 1.0 and run.gates["G4"]["d_mrr"] == 0.0
    assert run.gates["G3_ref"]["ok"] and run.gates["G3_ref"]["refs_match_snapshot"]
    assert abs(run.gates["G3_O_minus_A"]["d"] - 0.01) < 1e-12
    for t in ("v1_all4_b3", "v1_all5_b3", "v4b_A", "v4b_O"):
        js = json.loads((out / "eval" / f"{t}.json").read_text())
        assert js["feats"] == (str(tmp_path / "w" / "fv_O") if t == "v4b_O" else str(tfa)), t
    assert json.loads((out / "eval" / "v1_all5_b3.json").read_text())["new_feats"][-2:] == ["fragnet:fn_a",
                                                                                           "fragnet:fn_b"]
    assert len(json.loads((out / "eval" / "v4b_A.json").read_text())["new_feats"]) == 6
    g4 = json.loads((out / "g4.json").read_text())
    assert set(g4["models"]) == {"v4b", "R0"} and g4["n_groups"] == 18
    for f in ("g2.json", "gr_d.json", "g3.json", "k8a_report.json", "ranker_R0.pkl", "ranker_R0.json"):
        assert (out / f).is_file(), f
    # k8b on the k8a output (+ k7 model_views) -----------------------------------------------------------------------
    k8a_root = tmp_path / "in" / "K8A"
    (k8a_root / "out").parent.mkdir(parents=True, exist_ok=True)
    import shutil as _sh
    _sh.copytree(out, k8a_root / "out", symlinks=False)
    (k8a_root / "out" / "gates.json").write_text(json.dumps(dict(status="PASS", run_id="rK8A")))
    (k8a_root / "out" / "manifest.json").write_text(json.dumps(dict(run_id="rK8A")))
    k7_root = tmp_path / "in" / "K7"
    _sh.copytree(tfa / "model_views", k7_root / "out" / "feats_Dp" / "model_views")
    (k7_root / "out" / "gates.json").write_text(json.dumps(dict(status="PASS", run_id="rK7")))
    (k7_root / "out" / "manifest.json").write_text(json.dumps(dict(run_id="rK7")))
    roots.update(K8A=str(k8a_root), K7=str(k7_root))
    _sh.rmtree(R)
    _stub_tree(R)
    monkeypatch.setattr(D, "OUT", str(tmp_path / "w" / "out_b"))
    monkeypatch.setattr(D, "layout", lambda run, r, ops: None)
    cfg = B.config("k8b")
    cfg.update(g2_expect=expect, n_features=9)
    for n in ("K0", "K6S01", "K6S23", "K6S45"):
        cfg["inputs"][n]["pin"] = pins[n]
    run = D.Run(cfg)
    st = k8b_rank.main(cfg, run)
    ob = tmp_path / "w" / "out_b"
    assert st == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    assert (ob / "eval" / "base_0123abcd.npy").is_file()                   # base OOF cache copied from k8a
    assert json.loads((ob / "eval" / "v4b_OD.json").read_text())["feats"] == str(tmp_path / "w" / "fv_OD")
    assert os.path.realpath(tmp_path / "w" / "fv_OD" / "model_views") == str(k7_root / "out/feats_Dp/model_views")
    assert os.path.realpath(tmp_path / "w" / "fv_OD" / "derivation") == str(tmp_path / "w" / "k8a/feats_O/derivation")
    assert os.path.realpath(tmp_path / "w" / "fv_OD" / "frag2") == str(tmp_path / "w" / "k8a/feats_A/frag2")
    rep_b = json.loads((ob / "k8b_report.json").read_text())
    assert rep_b["unpacked"] == dict(feats_A={f: 12 for f in FAMS6}, feats_O={"derivation": 12, "fragnet": 12})
    assert (tmp_path / "w" / "k8a/feats_O/fragnet/ctx_s2_c000.npz").read_bytes() == \
        (tfo / "fragnet" / "ctx_s2_c000.npz").read_bytes()
    assert run.gates["G3_OD_minus_O"]["d"] == pytest.approx(0.002)        # stub: v4b_O +0.01, v4b_OD +0.012
    assert run.gates["R1"]["groups"] == 18 and (ob / "ranker_R1.pkl").is_file() and (ob / "ranker_R1.json").is_file()
    g4b = json.loads((ob / "g4b.json").read_text())
    assert set(g4b["models"]) == {"v4b", "R0", "R1"} and g4b["pairs"]["R1"]["top1_agree"] == 1.0
    assert run.gates["g4b_report"]["f_top1_R1_vs_v4b"] == 0.0
    rr = pd.read_parquet(ob / "eval" / "v4b_OD_rr.parquet")
    assert len(rr) == 18


STUB_DVIEW = r"""
import argparse, glob, json, os, re, shutil, sys, time
ap = argparse.ArgumentParser()
for k in ('--mode', '--rows', '--ctx', '--out_ctx', '--out', '--device', '--expect_meta'):
    ap.add_argument(k)
ap.add_argument('--model', default='')
ap.add_argument('--files_per_shard', type=int, default=0); ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--skip_existing', action='store_true')
a = ap.parse_args()
assert (a.mode == 'passthrough') == (a.model == '')
files = sorted(glob.glob(os.path.join(a.ctx, 'ctx_s*_c[0-9][0-9][0-9].pkl')))
if a.mode in ('check', 'passthrough') and a.files_per_shard:
    by = {}
    for f in files:
        by.setdefault(re.search(r'ctx_s(\d+)_c', os.path.basename(f)).group(1), []).append(f)
    files = [f for s in sorted(by) for f in by[s][:a.files_per_shard]]
files = files[a.part::a.nparts]
os.makedirs(a.out_ctx, exist_ok=True)
skipped = [f for f in files if a.mode == 'recompute' and a.skip_existing
           and os.path.exists(os.path.join(a.out_ctx, os.path.basename(f)))]
files = [f for f in files if f not in skipped]
drift = a.mode == 'check' and os.environ.get('STUB_DRIFT') in ('1', 'silent')   # logits of another CPU type
fail_after = int(os.environ.get('STUB_FAIL_AFTER', '-1')) if a.mode == 'recompute' else -1
for i, f in enumerate(files):
    if i == fail_after:
        open(os.path.join(a.out_ctx, os.path.basename(f)) + '.part', 'wb').write(b'cut')   # killed mid-write
        sys.exit(3)
    d = os.path.join(a.out_ctx, os.path.basename(f)); data = open(f, 'rb').read()
    open(d, 'wb').write((b'drift' if drift else b'') + data); t = time.time() - 120; os.utime(d, (t, t))
dz = drift and os.environ.get('STUB_DRIFT') == '1'
# as k7 v1: the files of the shards from another k6 host (4, 5) are not bit-identical, the others are
pf = [dict(file=os.path.basename(f), queries=2, n_elements=1000, n_over_2ulp=0, n_over_tol=0, n_nonfinite=0,
           n_dz_nonzero=150 if dz and re.search(r'ctx_s[45]_', os.path.basename(f)) else 0, max_abs_z=1.0,
           max_abs_dz=6.1e-05 if dz and re.search(r'ctx_s[45]_', os.path.basename(f)) else 0.0) for f in files]
vs_d = 777 if a.mode == 'recompute' else 0                      # D' vs the stored D: far over the GV tolerance
json.dump(dict(files=len(files), skipped=len(skipped), queries=2 * len(files), max_abs_dz=6.1e-05 if dz else 0.0,
               max_abs_z=1.0, n_over_2ulp=264 if dz else 0, n_over_tol=vs_d, n_dz_nonzero=sum(r['n_dz_nonzero'] for r in pf),
               n_elements=1000 * len(files), n_nonfinite=0, per_file=pf, max_abs_del=0.0,
               n_items_s=4, n_items_m=2, max_ratio_tol=0.03 if dz else 0.0, tol_rule='2 ulp fp16 at max(|z|, 1.0)',
               worst=[[0.001, 6.1e-05]] if dz else [], max_abs_z_over_2ulp=0.02 if dz else 0.0,
               recipe=[dict(path=a.model)], device=a.device, threads=2, secs=1.0, mode=a.mode,
               file_names=[os.path.basename(f) for f in files], ok=True), open(a.out, 'w'))
"""


def _k7_stub_env(tmp_path, monkeypatch):
    """Inputs / stub tree of k7 (dview.py and build_feats.py are our stand-ins). -> (cfg, roots, pins, R, out)."""
    import k7_dview
    monkeypatch.setattr(k7_dview, "STAGGER_S", 0.0)
    roots, pins = _stub_inputs(tmp_path)
    for n, f in (("K5", {"fe_Dp.pt": b"dprime", "g1.json": b"{}"}), ("K2", {"data/x": b"x"})):
        pins[n] = _fake_kernel_out(tmp_path / "in" / n, f, run_id=f"r{n}")
        roots[n] = str(tmp_path / "in" / n)
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "dview.py").write_text(STUB_DVIEW)
    R = tmp_path / "w" / "R"
    _stub_tree(R)
    monkeypatch.setattr(D, "__file__", str(lib / "c12r_driver.py"))
    monkeypatch.setattr(D, "R", str(R))
    monkeypatch.setattr(D, "OUT", str(tmp_path / "w" / "out"))
    monkeypatch.setattr(D, "open_inputs", lambda run: _stub_open(run, roots, pins))
    monkeypatch.setattr(D, "install_rdkit", lambda root: "2026.03.3")
    monkeypatch.setattr(D, "layout", lambda run, r, ops: None)
    cfg = B.config("k7")
    cfg.update(g2_expect=dict(queries=24, has_truth=18, rows_truth_groups=84, tol=0.005))
    for n in ("K0", "K2", "K5", "K6S01", "K6S23", "K6S45"):
        cfg["inputs"][n]["pin"] = pins[n]
    return cfg, roots, pins, R, tmp_path / "w" / "out"


def _stub_open(run, roots, pins):
    """open_inputs on the stubs: roots, and run.manifest['upstream'] as verify_upstream records it (run_id of the pin)."""
    for n, s in run.cfg["inputs"].items():
        if s["kind"] == "kernel" and n in pins:
            run.manifest["upstream"][n] = dict(ref=s["ref"], run_id=pins[n]["run_id"], status=pins[n]["status"])
    return {n: roots.get(n, "/nonexistent") for n in run.cfg["inputs"]}


def _reset_k7(R, out):
    import shutil as _sh
    _sh.rmtree(out, ignore_errors=True)
    _sh.rmtree(R)
    _stub_tree(R)


def test_k7_orchestration_on_stubs(tmp_path, monkeypatch):
    """k7 до конца на заглушке dview.py (наш stand-in: копирует ctx, пишет статистику) и заглушке build_feats.py: GV на
    12 файлах (2 процесса по 6, по 2 на шард); GV2 — passthrough (хранимый слот 2, без модели) = исходные; GV2_D —
    пересчитанные с D = исходные (строго: GV побитно); D' по всем файлам в out/ctx_Dp, feats_Dp; при PASS out/ctx_Dp и
    tmp удалены; при провале GV — стоп без пересчёта D'."""
    import k7_dview
    cfg, roots, pins, R, out = _k7_stub_env(tmp_path, monkeypatch)
    run = D.Run(cfg)
    st = k7_dview.main(cfg, run)
    assert st == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    assert run.gates["GV"]["files"] == 12 and run.gates["GV2"]["n"] == 12 and run.gates["GV2"]["max_abs"] == 0.0
    assert run.gates["GV2"]["queries"] == 24 and run.gates["GV2_D"]["mode"].startswith("strict")
    assert run.gates["GV2_D"]["max_abs"] == 0.0 and run.gates["GV2_D"]["rows_rank_changed"] == 0
    assert run.gates["dview_Dp"]["files"] == 12 and run.gates["dview_Dp"]["computed"] == 12
    assert run.gates["dview_Dp"]["vs_D"]["n_over_tol"] == 2 * 777 and run.gates["GV"]["n_elements"] == 12000
    assert run.gates["GV"]["files_not_identical"] == [] and len(run.gates["GV"]["worst"]) == 0
    assert len(os.listdir(out / "feats_Dp" / "model_views")) == 12
    gv = json.loads((out / "gv.json").read_text())
    assert gv["GV"]["parts"] == 2 and sorted(gv["GV"]["file_names"]) == gv["GV"]["file_names"]
    assert gv["GV2"]["passthrough"]["parts"] == 1 and gv["GV2"]["passthrough"]["mode"] == "passthrough"
    assert {json.loads((out / f"gv_p{i}.json").read_text())["files"] for i in (0, 1)} == {6}
    p0 = json.loads((out / "dview_Dp_p0.json").read_text())
    assert p0["device"] == "cpu" and p0["recipe"][0]["path"].endswith("out/fe_Dp.pt")
    assert not (tmp_path / "w" / "k7").exists() and not (out / "ctx_Dp").exists()     # tmp and D' contexts removed
    # GV провален -> D' не считается
    bad = STUB_DVIEW.replace("vs_d = 777 if a.mode == 'recompute' else 0", "vs_d = 777 if a.mode == 'recompute' else 3")
    assert bad != STUB_DVIEW
    (tmp_path / "lib" / "dview.py").write_text(bad)
    _reset_k7(R, out)
    run = D.Run(cfg)
    assert k7_dview.main(cfg, run) == "FAIL"
    assert not run.gates["GV"]["ok"] and "dview_Dp" not in run.gates and not (out / "feats_Dp").exists()
    assert not (out / "ctx_Dp").exists()


def test_k7_gv2_d_report_when_logits_drift(tmp_path, monkeypatch):
    """Логиты D на другом типе CPU отличаются в последних битах (GV: в допуске 2 ulp fp16 при max(|z|, 1), n_dz_nonzero > 0;
    по старому правилу — 2 ulp при |z| — у нуля 528 элементов, как k7 v1 29.10: это отчёт), ранговый
    признак model_views на почти-ничьей переставился: GV2 (passthrough) проходит, GV2_D — отчёт (не ворота), k7 PASS.
    Тот же сдвиг признаков при побитном GV (n_dz_nonzero = 0) — GV2_D строгий и падает (FAIL, D' не считается)."""
    import k7_dview
    cfg, roots, pins, R, out = _k7_stub_env(tmp_path, monkeypatch)
    monkeypatch.setenv("STUB_DRIFT", "1")
    run = D.Run(cfg)
    assert k7_dview.main(cfg, run) == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    g = run.gates["GV2_D"]
    assert g["mode"].startswith("report") and g["max_abs_rank"] == 0.25 and g["max_abs_other"] == 0.0
    assert g["rows_rank_changed"] == 12 and g["features_changed"] == ["fzD_rank"] and g["max_abs"] == 0.25
    assert run.gates["GV2"]["max_abs"] == 0.0 and run.gates["GV"]["n_dz_nonzero"] == 600
    gv = run.gates["GV"]
    assert gv["ok"] and gv["n_over_tol"] == 0 and gv["n_over_2ulp"] == 528 and gv["max_abs_z_over_2ulp"] == 0.02
    assert gv["max_abs_dz"] == 6.1e-05 and gv["n_elements"] == 12000 and gv["n_nonfinite"] == 0
    assert gv["files_not_identical"] == [f"ctx_s{s}_c00{c}.pkl" for s in (4, 5) for c in (0, 1)]
    assert g["mode"] == "report (GV within tolerance, not bit-identical)"
    assert gv["tol_rule"] == "2 ulp fp16 at max(|z|, 1.0)" and gv["worst"] == [[0.001, 6.1e-05], [0.001, 6.1e-05]]
    monkeypatch.setenv("STUB_DRIFT", "silent")
    _reset_k7(R, out)
    run = D.Run(cfg)
    assert k7_dview.main(cfg, run) == "FAIL"
    assert run.gates["GV2_D"]["mode"].startswith("strict") and not run.gates["GV2_D"]["ok"]
    assert run.gates["GV2"]["ok"] and "dview_Dp" not in run.gates


def test_k7_partial_and_resume(tmp_path, monkeypatch):
    """dview_Dp оборван (бюджет): готовые файлы D' остаются в out/ctx_Dp (обрезанный .part удалён), статус PARTIAL, без
    feats_Dp. k7-r (--resume-from, вход K7PREV, принимает PARTIAL, те же upstream run_id) копирует их, пересчитывает
    только остальные (--skip_existing) и проходит; другой run_id upstream у прежнего кернела — RESUME FAIL."""
    import k7_dview
    import shutil as _sh
    cfg, roots, pins, R, out = _k7_stub_env(tmp_path, monkeypatch)
    monkeypatch.setenv("STUB_FAIL_AFTER", "3")
    run = D.Run(cfg)
    assert k7_dview.main(cfg, run) == "PARTIAL"
    kept = sorted(os.listdir(out / "ctx_Dp"))
    assert len(kept) == 6 and all(k.endswith(".pkl") for k in kept) and not (out / "feats_Dp").exists()
    assert run.gates["GV"]["ok"] and run.gates["GV2"]["ok"] and not run.gates["dview_Dp"]["ok"]
    assert any("PARTIAL" in n for n in run.manifest["notes"])
    # the PARTIAL output as the input of k7-r
    prev = tmp_path / "in" / "K7PREV"
    _sh.copytree(out, prev / "out")
    (prev / "out" / "gates.json").write_text(json.dumps(dict(status="PARTIAL", run_id="rK7")))
    (prev / "out" / "manifest.json").write_text(json.dumps(dict(run_id="rK7", upstream=run.manifest["upstream"])))
    pin = dict(version=1, run_id="rK7", status="PARTIAL",
               files={r: v["sha256"] for r, v in D.hash_tree(str(prev)).items() if r != "out/manifest.json"})
    pins_file = _pins_with(tmp_path, {"kratosyan/casmi-c12r-dview": pin})
    monkeypatch.setattr(B, "PINS", pins_file)
    cfg_r = B.config("k7", resume_from="casmi-c12r-dview")
    assert cfg_r["slug"] == "casmi-c12r-dview-r" and cfg_r["inputs"]["K7PREV"]["accept"] == ["PARTIAL"]
    assert cfg_r["inputs"]["K7PREV"]["consume"] == ["out/ctx_Dp/*"] and "K7PREV" not in cfg_r["draft_missing"]
    cfg_r.update(g2_expect=cfg["g2_expect"], inputs=dict(cfg["inputs"], K7PREV=cfg_r["inputs"]["K7PREV"]))
    roots["K7PREV"] = str(prev)
    monkeypatch.delenv("STUB_FAIL_AFTER")
    _reset_k7(R, out)
    run = D.Run(cfg_r)
    st = k7_dview.main(cfg_r, run)
    assert st == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    assert run.gates["dview_Dp"]["computed"] == 6 and run.gates["dview_Dp"]["skipped"] == 6
    assert len(os.listdir(out / "feats_Dp" / "model_views")) == 12 and not (out / "ctx_Dp").exists()
    # the previous kernel ran on another k6 output -> RESUME FAIL
    m = json.loads((prev / "out" / "manifest.json").read_text())
    m["upstream"]["K6S23"]["run_id"] = "other"
    (prev / "out" / "manifest.json").write_text(json.dumps(m))
    _reset_k7(R, out)
    with pytest.raises(D.C12RFail, match="RESUME FAIL"):
        k7_dview.main(cfg_r, D.Run(cfg_r))



def test_run_py_k9_draft_stops_on_missing_pin(tmp_path, monkeypatch):
    """DRAFT-сборка (нет пинов k5 / k8a / k8b) на смонтированных входах: k0 / k1 / k2r сверены по пинам, затем
    UPSTREAM FAIL на первом входе без пина; бандл не пишется, код возврата 0, gates FAIL."""
    inp = tmp_path / "input"
    nb = inp / "notebooks" / "kratosyan"
    pins = {}
    for n, slug, f in (("K0", B.SLUGS["k0"], {"snap/v4b/MANIFEST.json": b"{}"}),
                       ("K1", B.SLUGS["k1"], {"zenodo_record.json": b"{}"}),
                       ("K2R", B.SLUGS["k2r"], {"res/frag2/caps.txt": b"c"})):
        pins[f"kratosyan/{slug}"] = _fake_kernel_out(nb / slug, f, run_id=f"r{n}")
    for slug in (B.SLUGS["k5"], B.SLUGS["k8a"], B.SLUGS["k8b"]):
        _fake_kernel_out(nb / slug, {"x": b"x"}, run_id="unpinned")
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, pins))
    d = B.build("k9", out_root=tmp_path / "b")
    assert B.config("k9")["draft_missing"] == ["K5", "K8A", "K8B"]
    assert "DRAFT build: missing pins K5, K8A, K8B" in (d / "run.py").read_text()
    r, g, m = _run_py_env(d, tmp_path / "run", inp)
    assert r.returncode == 0, r.stderr[-2000:]
    assert g["status"] == "FAIL" and "UPSTREAM FAIL kratosyan/casmi-c12r-fed: no pin" in g["gates"]["fatal"]["error"]
    assert set(m["upstream"]) == {"K0", "K1", "K2R"} and not (tmp_path / "run" / "out" / "v4b_own").exists()


# ---------------------------------------------------------------------------------------------------- review 28.10 (2)
def test_pack_unpack_feats(tmp_path, monkeypatch):
    """Пачка семейства (featlib.pack_feats): один файл на семейство вместо файла на ctx; в неё идут только npz, записанные
    до конца (обрезанный таймаутом — нет: его пересоберёт возобновлённый k8a); байты пачки не зависят от времени;
    распаковка отдаёт те же байты; чужие имена, сжатые члены, испорченный CRC и не-zip — PACK FAIL."""
    import io
    import zipfile
    import featlib as F
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    src = tmp_path / "feats" / "ids"
    src.mkdir(parents=True)
    for s in range(3):
        (src / f"ctx_s{s}_c000.npz").write_bytes(_feats_npz(s, 0))
    (src / "ctx_s3_c000.npz").write_bytes(_feats_npz(3, 0)[:200])            # cut by a timeout
    (src / "notes.txt").write_text("x")
    rep = F.pack_feats(str(tmp_path / "feats"), str(tmp_path / "out" / "feats_A"), ["ids"])["ids"]
    assert rep["members"] == 3 and rep["skipped"] == ["ctx_s3_c000.npz"] and rep["file"] == "feats_A/ids.c12rpack"
    pk = tmp_path / "out" / "feats_A" / "ids.c12rpack"
    assert rep["sha256"] == _sha(pk.read_bytes()) and not list((tmp_path / "out").rglob("*.part"))
    first = pk.read_bytes()
    os.utime(src / "ctx_s0_c000.npz", (1, 1))
    F.pack_feats(str(tmp_path / "feats"), str(tmp_path / "out" / "feats_A"), ["ids"])
    assert pk.read_bytes() == first                                         # fixed member timestamps
    got = F.unpack_feats(str(tmp_path / "out" / "feats_A"), str(tmp_path / "un"))
    assert got == {"ids": 3} and sorted(os.listdir(tmp_path / "un" / "ids")) == [f"ctx_s{s}_c000.npz" for s in range(3)]
    assert all((tmp_path / "un" / "ids" / n).read_bytes() == (src / n).read_bytes() for n in os.listdir(src)
               if n.endswith(".npz") and n != "ctx_s3_c000.npz")
    assert F.unpack_feats(str(tmp_path / "out" / "feats_A"), str(tmp_path / "un2"), ["fragnet"]) == {}

    def bad_pack(name, members, compress=zipfile.ZIP_STORED):
        d = tmp_path / f"bad_{name}"
        d.mkdir()
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", compress) as z:
            for n, data in members.items():
                z.writestr(n, data)
        (d / "ids.c12rpack").write_bytes(b.getvalue())
        return d
    for name, members, comp in (("evil", {"../ctx_s0_c000.npz": b"x"}, zipfile.ZIP_STORED),
                                ("other", {"ctx_s0_c000.pkl": b"x"}, zipfile.ZIP_STORED),
                                ("deflated", {"ctx_s0_c000.npz": b"x" * 100}, zipfile.ZIP_DEFLATED)):
        with pytest.raises(D.C12RFail, match="PACK FAIL"):
            F.unpack_feats(str(bad_pack(name, members, comp)), str(tmp_path / "x"))
    crc = tmp_path / "bad_crc"
    crc.mkdir()
    data = bytearray(first)
    i = data.index(b"ug.npy") + 40                                           # inside the stored npz of a member
    data[i] ^= 0xFF
    (crc / "ids.c12rpack").write_bytes(bytes(data))
    with pytest.raises(D.C12RFail, match="PACK FAIL"):
        F.unpack_feats(str(crc), str(tmp_path / "x2"))
    (crc / "ids.c12rpack").write_bytes(b"not a zip")
    with pytest.raises(D.C12RFail, match="PACK FAIL"):
        F.unpack_feats(str(crc), str(tmp_path / "x3"))


def test_k8a_resume_reuses_packs(tmp_path, monkeypatch):
    """k8a-r (--resume-from, вход K8APREV принимает FAIL / ERROR / PARTIAL, пин — release --resume-input): при тех же
    upstream run_id пачки прежнего k8a распаковываются в /tmp/c12r/feats_{A,O} до сборок, build_feats пересобирает только
    недостающие npz (здесь — один файл семейства ids), итог PASS; другой run_id upstream — RESUME FAIL."""
    import shutil as _sh
    import k8a_rank
    roots, pins = _stub_inputs(tmp_path)
    R = tmp_path / "w" / "R"
    out = tmp_path / "w" / "out_a"
    monkeypatch.setattr(D, "R", str(R))
    monkeypatch.setattr(D, "OUT", str(out))
    monkeypatch.setattr(D, "open_inputs", lambda run: _stub_open(run, roots, pins))
    monkeypatch.setattr(D, "install_rdkit", lambda root: "2026.03.3")
    monkeypatch.setattr(D, "layout", lambda run, r, ops: (R / "work/analysis/fe_v4/res").symlink_to(
        os.path.join(roots["K0"], "out/snap/v4b/code/fe_v4/res")))

    def fresh():
        _sh.rmtree(out, ignore_errors=True)
        _sh.rmtree(R, ignore_errors=True)
        _stub_tree(R)
    expect = dict(queries=24, has_truth=18, rows_truth_groups=84, tol=0.005)
    cfg = B.config("k8a")
    cfg.update(g2_expect=expect, n_features=9)
    for n in ("K0", "K2R", "K6S01", "K6S23", "K6S45"):
        cfg["inputs"][n]["pin"] = pins[n]
    fresh()
    run = D.Run(cfg)
    assert k8a_rank.main(cfg, run) == "PASS"
    assert run.gates["feats_A"]["done"] == 24 and "resume" not in json.loads((out / "k8a_report.json").read_text())
    # the output as a FAIL k8a (e.g. a budget kill in evalfe), with one npz of ids missing from its pack
    prev = tmp_path / "in" / "K8APREV"
    _sh.copytree(out, prev / "out")
    import zipfile
    with zipfile.ZipFile(prev / "out" / "feats_A" / "ids.c12rpack") as z:
        members = {n: z.read(n) for n in z.namelist() if n != "ctx_s4_c001.npz"}
    (prev / "out" / "feats_A" / "ids.c12rpack").write_bytes(_pack(members))
    (prev / "out" / "gates.json").write_text(json.dumps(dict(status="FAIL", run_id="rK8A")))
    (prev / "out" / "manifest.json").write_text(json.dumps(dict(run_id="rK8A", upstream=run.manifest["upstream"])))
    pin = dict(version=1, run_id="rK8A", status="FAIL",
               files={r: v["sha256"] for r, v in D.hash_tree(str(prev)).items() if r != "out/manifest.json"})
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, {"kratosyan/casmi-c12r-rank-a": pin}))
    cfg_r = B.config("k8a", resume_from="casmi-c12r-rank-a")
    k8p = cfg_r["inputs"]["K8APREV"]
    assert cfg_r["slug"] == "casmi-c12r-rank-a-r" and k8p["accept"] == ["FAIL", "ERROR", "PARTIAL"]
    assert k8p["consume"] == B.K8A_PACKS and "K8APREV" not in cfg_r["draft_missing"]
    assert B.config("k8b")["draft"] and "K8A" in B.config("k8b")["draft_missing"]     # a FAIL k8a feeds no k8b
    cfg_r.update(g2_expect=expect, n_features=9, inputs=dict(cfg["inputs"], K8APREV=k8p))
    roots["K8APREV"] = str(prev)
    fresh()
    run = D.Run(cfg_r)
    assert k8a_rank.main(cfg_r, run) == "PASS", {k: v for k, v in run.gates.items() if not v["ok"]}
    rep = json.loads((out / "k8a_report.json").read_text())
    assert rep["resume"]["unpacked"]["feats_A"] == dict({f: 12 for f in FAMS6}, ids=11)
    assert rep["resume"]["unpacked"]["feats_O"] == {"derivation": 12, "fragnet": 12}
    assert run.gates["feats_A"]["done"] == 2 and run.gates["feats_O"]["done"] == 0     # only ctx_s4_c001 for ids
    assert run.gates["feats_A"]["packed"]["ids"] == 12
    m = json.loads((prev / "out" / "manifest.json").read_text())
    m["upstream"]["K2R"]["run_id"] = "other"
    (prev / "out" / "manifest.json").write_text(json.dumps(m))
    fresh()
    with pytest.raises(D.C12RFail, match="RESUME FAIL"):
        k8a_rank.main(cfg_r, D.Run(cfg_r))


def test_resume_release_and_sources(tmp_path, monkeypatch):
    """release --resume-input принимает FAIL / ERROR только у k7 / k8a; без него FAIL не пинуется. k8b / k9 берут принятый
    k8a (PASS: rank-a-r, а не FAIL rank-a), k8b — принятый k7 (dview-r); вход с пином не того статуса — DRAFT."""
    real, real_bytes = B.kernel_pins(), B.PINS.read_bytes()
    out = tmp_path / "dl" / "out"
    out.mkdir(parents=True)
    (out / "gates.json").write_text(json.dumps(dict(status="FAIL", run_id="R8")))
    sha = _sha((out / "gates.json").read_bytes())
    (out / "manifest.json").write_text(json.dumps(dict(run_id="R8", kernel="k8a", slug="casmi-c12r-rank-a",
                                                       files={"out/gates.json": dict(sha256=sha)})))
    with pytest.raises(ValueError, match="status FAIL"):
        B.release("k8a", tmp_path / "dl", 1, pins_path=tmp_path / "p.json")
    monkeypatch.setattr(B, "PINS", tmp_path / "p.json")
    B.main(["release", "k8a", "--out", str(tmp_path / "dl"), "--version", "1", "--resume-input"])
    assert B.kernel_pins()["kratosyan/casmi-c12r-rank-a"]["status"] == "FAIL"
    with pytest.raises(SystemExit):
        B.main(["release", "k6", "--out", str(tmp_path / "dl"), "--version", "1", "--resume-input"])
    pins = {"kratosyan/casmi-c12r-rank-a": _pin("FAIL"), "kratosyan/casmi-c12r-rank-a-r": _pin(),
            "kratosyan/casmi-c12r-dview": _pin("PARTIAL"), "kratosyan/casmi-c12r-dview-r": _pin()}
    assert B.accepted_source("kratosyan", pins, "k8a") == "casmi-c12r-rank-a-r"
    assert B.accepted_source("kratosyan", pins, "k7") == "casmi-c12r-dview-r"
    with pytest.raises(ValueError, match="--k8a-slug"):
        B.accepted_source("kratosyan", dict(pins, **{"kratosyan/casmi-c12r-rank-a-v2": _pin()}), "k8a")
    monkeypatch.setattr(B, "PINS", _pins_with(tmp_path, dict(real, **pins)))
    b = B.config("k8b")
    assert b["inputs"]["K8A"]["ref"] == "kratosyan/casmi-c12r-rank-a-r"
    assert b["inputs"]["K7"]["ref"] == "kratosyan/casmi-c12r-dview-r" and not b["draft"]
    assert B.config("k9")["inputs"]["K8A"]["ref"] == "kratosyan/casmi-c12r-rank-a-r"
    assert B.config("k8b", k8a_slug="casmi-c12r-rank-a")["draft_missing"] == ["K8A"]
    assert (ROOT / "scripts" / "c12r_pins.json").read_bytes() == real_bytes      # release wrote only the patched PINS


def test_driver_cpu_info_and_output_count(tmp_path, monkeypatch):
    """manifest.versions несёт модель CPU и флаги AVX / AVX-512 (/proc/cpuinfo); finish() отмечает выход больше
    OUT_FILES_WARN файлов (Kaggle держит ~500)."""
    v = D.cpu_info()
    assert v["cpu_model"] and set(v.get("cpu_flags", [])) <= set(D.CPU_FLAGS)
    assert {"cpu_model", "cpu_flags"} <= set(D.versions())
    monkeypatch.setattr(D, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(D, "OUT_FILES_WARN", 3)
    (tmp_path / "out").mkdir()
    for i in range(3):
        (tmp_path / "out" / f"f{i}.json").write_text("{}")
    run = D.Run(dict(kernel="kx", slug="s"))
    D.finish(run, "PASS")
    assert any("OUTPUT FILES 5 > 3" in n for n in json.loads((tmp_path / "out" / "manifest.json").read_text())["notes"])


def test_kg_wait_output_pages(tmp_path):
    """Листинг выхода кернела постраничный: CLI 2.2.4 сам идёт по next_page_token, если --page-token не задан (иначе
    manifest / gates за 20-м файлом не скачались бы); если CLI напечатает «Next page token», ожидатель пойдёт по нему."""
    import inspect
    from kaggle.api.kaggle_api_extended import KaggleApi
    src = inspect.getsource(KaggleApi.kernels_output)
    assert "while token and page_token is None:" in src and "page_token=token" in src
    calls = []
    outs = iter(["Next page token: A\n", "x\nNext page token: B\n", "done\n"])

    def fake(args, state):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, next(outs), "")
    assert KW.output_pages("kratosyan/x", tmp_path, "pat", tmp_path, call=fake) == 3
    assert [c[c.index("--page-token") + 1] if "--page-token" in c else None for c in calls] == [None, "A", "B"]
    calls.clear()
    assert KW.output_pages("kratosyan/x", tmp_path, "pat", tmp_path,
                           call=lambda a, s: calls.append(a) or subprocess.CompletedProcess(a, 1, "", "429")) == 1
    loop = lambda a, s: subprocess.CompletedProcess(a, 0, "Next page token: SAME\n", "")   # noqa: E731
    assert KW.output_pages("kratosyan/x", tmp_path, "pat", tmp_path, call=loop) == 2
