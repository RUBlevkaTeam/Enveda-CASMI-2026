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
    """Всё приватное, образ GOOD_IMAGE; интернет только в k1; GPU (2×T4) — k3, k5, k6 на GPU; RDK — у всех, кто исполняет
    RDKit (k2, k2r, k3, k4c, k6); соревнование — только k2; ни одного ARC."""
    rdk_users = {"k2", "k2r", "k3", "k4c", "k6", "k6_01", "k6_cpu", "k6_r"}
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
    ahmed_mods = {"casmi", "v2lib", "dreams_model", "ctxlib", "v1engine", "simulate_v1ctx", "fams", "derive6"}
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
    """Без пинов upstream сборка — DRAFT (пин None, кернел остановится UPSTREAM FAIL); с пином — не DRAFT."""
    monkeypatch.setattr(B, "PINS", tmp_path / "none.json")
    c = B.config("k2r")
    assert c["draft"] and c["inputs"]["K0"]["pin"] is None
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


@pytest.fixture(scope="module")
def fake_inputs(tmp_path_factory):
    if A is None:
        pytest.skip("нет локальной копии casmi26-training-code")
    inp = tmp_path_factory.mktemp("input")
    nb = inp / "notebooks" / "kratosyan"
    tc = {f"snap/tc/{p.relative_to(A)}": p for p in A.rglob("*") if p.is_file()}
    pool = {f"snap/pool/{n}": n.encode() for n in B.POOL_WORK + ("train_structs.parquet", "fp_bits.npy")}
    v4b = {f"snap/v4b/{n}": n.encode() for n in ("fe_A.pt", "fe_B.pt", "fe_D.pt", "code/fe_v4/res/frag2/caps.txt")}
    pins = {"K0": _fake_kernel_out(nb / B.SLUGS["k0"], {**tc, **pool, **v4b}, run_id="r0"),
            "K1": _fake_kernel_out(nb / B.SLUGS["k1"], {"ssl_model.ckpt": b"ckpt", "zenodo_record.json": b"{}"},
                                   run_id="r1"),
            "K2": _fake_kernel_out(nb / B.SLUGS["k2"], {f"data/{n}": n.encode() for n in
                                                       B.K2_WORK + ("np_split.parquet", "evalq.parquet")}, run_id="r2")}
    for dp, dn, fn in os.walk(nb):                           # /kaggle/input is read-only: copies must be writable
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o444)
        os.chmod(dp, 0o555)
    for ds in (B.SC, B.RDK):
        (inp / "datasets" / ds).mkdir(parents=True)
    comp = inp / "competitions" / B.COMPETITION
    comp.mkdir(parents=True)
    (comp / "train.parquet").write_bytes(b"x")
    return inp, pins


@needs_ahmed
@pytest.mark.parametrize("kernel", ["k2", "k2r", "k3", "k4c", "k5", "k6"])
def test_layout_on_local_copy(kernel, fake_inputs, tmp_path, monkeypatch):
    """Раскладка R (§1.4) по снимку K0 из локальной копии: копии, ссылки, байтовые патчи с sha после = константам; пины
    upstream сверяются; код ahmed не исполняется."""
    inp, pins = fake_inputs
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
    if kernel in ("k3", "k4c", "k6"):
        assert (R / "work/analysis/fe_v4/res").is_symlink()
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
            "out/logs/train.log", "out/logs/s01_train_structs.err.log", "out/logs_train/pilot_d1_summary.json"]
    never = ["out/snap/tc/dreams_ft/logs/pilot_d1_summary.json", "out/snap/tc/fe_v4/build_feats.log",
             "out/snap/MANIFEST.json", "out/data/spec_meta.parquet", "out/fe_Dp.pt", "out/ssl_model.ckpt",
             "out/sim1x/ctx/ctx_s0_c000.pkl", "out/ckpt/pilot_d1_last.pt"]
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
