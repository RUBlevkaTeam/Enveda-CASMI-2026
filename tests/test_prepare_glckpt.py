"""scripts/prepare_kaggle_glckpt.py: сборка кернела casmi-glacier-ckpt и сквозной прогон его кода на крошечных фальшивых
чекпойнтах. «Официальный» — чекпойнт Lightning с AttributeDict несуществующего модуля в zip «папки Dropbox» (file://),
«ahmed» — {hyper_parameters, state_dict} (самое естественное пересохранение ck['state_dict'], с _metadata).
Всё offline, CPU."""
import ast
import collections
import hashlib
import os
import zipfile
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_glckpt as pkg  # noqa: E402
import prepare_kaggle_mspcheck as msp  # noqa: E402

OUT_FILES = ["LICENSE-ms-pred", "NOTICE.md", "ckpt/glacier.pt", "glacier_ckpt_export.json"]
COPYRIGHT = "Copyright (c) 2023 Samuel Goldman"


def out_files(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def last_line(capsys) -> str:
    return capsys.readouterr().out.rstrip("\n").splitlines()[-1]


# ---------------- сборка ----------------

def test_build_kernel(tmp_path):
    d = pkg.main(["--user", "someone", "--out", str(tmp_path / "k")])
    assert sorted(p.name for p in d.iterdir()) == ["kernel-metadata.json", "run.py"]
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta == {"id": "someone/casmi-glacier-ckpt", "title": "casmi-glacier-ckpt", "code_file": "run.py",
                    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
                    "enable_tpu": False, "enable_internet": True, "dataset_sources": ["ahmedberatozer/casmi26-glacier"],
                    "competition_sources": [], "kernel_sources": [], "model_sources": [],
                    "docker_image": pkg.GOOD_IMAGE}
    import prepare_kaggle_glr
    assert pkg.GOOD_IMAGE == prepare_kaggle_glr.GOOD_IMAGE
    src = (d / "run.py").read_text()
    tree = ast.parse(src)
    compile(src, "run.py", "exec")
    # только stdlib + torch
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods - set(sys.stdlib_module_names) == {"torch"}, mods
    # функции casmi-mspcheck — дословно, по одному определению каждого имени
    msp_tree = ast.parse(msp.RUN)
    for node in msp_tree.body:
        if pkg._defined(node) & set(pkg.SHARED):
            assert ast.get_source_segment(msp.RUN, node) in src
    for a, b in (("log", "_STUB_TYPES"), ("_tensor_sig", "_plain")):      # подряд идущие определения — куском
        first = next(n.lineno for n in msp_tree.body if a in pkg._defined(n))
        last = next(n.end_lineno for n in msp_tree.body if b in pkg._defined(n))
        assert "\n".join(msp.RUN.splitlines()[first - 1:last]) in src
    top = [n for node in tree.body for n in pkg._defined(node)]
    assert all(top.count(n) == 1 for n in pkg.SHARED), top
    # неограниченный загрузчик mspcheck в кернел не входит
    assert not {"load_ckpt", "_StubUnpickler", "PICKLE"} & set(top) and "load_ckpt(" not in src
    # pickle без weights_only — только в load_official (официальный файл после проверки sha, разрешённые глобалы),
    # файл ahmed и экспорт — weights_only=True
    assert src.count("weights_only=False") == 1
    loader = next(ast.get_source_segment(src, n) for n in tree.body if getattr(n, "name", "") == "load_official")
    assert "weights_only=False" in loader and "pickle_module=ALLOW_PICKLE" in loader and "sha256(path)" in loader
    assert 'torch.load(p, map_location="cpu", weights_only=True)' in src
    # лицензия ms-pred — дословно
    assert pkg._literal(src, "MS_PRED_LICENSE") == pkg.MS_PRED_LICENSE_FILE.read_text()
    assert COPYRIGHT in pkg.MS_PRED_LICENSE_FILE.read_text()
    assert pkg._literal(src, "OFFICIAL_SHA") == "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11"
    assert pkg._literal(src, "AHMED_SHA") == "9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12"
    assert pkg._literal(src, "SOURCES")["glacier"] == pkg._literal(msp.RUN, "SOURCES")["glacier"]


def test_build_is_pinned(tmp_path):
    """Сборка для kratosyan — байт в байт та, что прошла на Kaggle (экспорт 83356654…): общий код с casmi-iceberg-ckpt
    (prepare_kaggle_iceckpt.py берёт определения отсюда по имени) не должен менять кернел GLACIER. Меняется run.py
    осознанно — пин переписывается вместе с новым прогоном на Kaggle."""
    d = pkg.main(["--user", "kratosyan", "--out", str(tmp_path / "k")])
    assert hashlib.sha256((d / "run.py").read_bytes()).hexdigest() == \
        "25b76fe35efd6f37586bb8a039f058130747a8fdcba51ff4e1c197cb412c654d"
    assert hashlib.sha256((d / "kernel-metadata.json").read_bytes()).hexdigest() == \
        "992f0a76ac94cd14a281857359b29d83a90da86ec4bbba4adb47c293e42192e6"
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == "kratosyan/casmi-glacier-ckpt"
    assert meta["dataset_sources"] == ["ahmedberatozer/casmi26-glacier"]


def test_shared_source_fails_loudly(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no_such_name"):
        pkg.shared_source(("unpack", "no_such_name"))
    for extra in ("\n\ndef unpack(path, dest):\n    return None\n", "\n\nMS_PRED_LICENSE = 'x'\n"):
        monkeypatch.setattr(pkg, "BODY", pkg.BODY + extra)
        with pytest.raises(SystemExit, match="переопределяет"):
            pkg.run_source()
        monkeypatch.undo()
    bad = tmp_path / "LICENSE"
    bad.write_text("Apache License\n")
    with pytest.raises(SystemExit, match="MIT"):
        pkg.licence_source(bad)


# ---------------- части кода кернела ----------------

def test_official_needs_stub_loader(tmp_path):
    fx = pkg.make_fixture(tmp_path / "fx")
    with pytest.raises(Exception):
        torch.load(fx["best"], map_location="cpu", weights_only=True)
    ns = pkg._ns()
    with pytest.raises(ValueError, match="не распаковывается"):
        ns["load_official"](fx["best"], "0" * 64)
    assert not ns["STUBBED"]
    sd, hp, meta = ns["load_official"](fx["best"], fx["official_sha"])
    assert type(hp).__name__ == "AttributeDict" and "fake_pl_parsing.AttributeDict" in ns["STUBBED"]
    assert list(sd) == list(fx["sd"]) and meta["epoch"] == 41
    # state_dict как в файле: OrderedDict с _metadata (версии модулей nn.Module.state_dict())
    assert type(sd) is collections.OrderedDict and sd._metadata == fx["sd"]._metadata and sd._metadata
    assert ns["STUBBED"] == {"fake_pl_parsing.AttributeDict"}
    plain = ns["plain_hp"](hp)
    assert type(plain) is dict and plain == pkg.FAKE_HP and list(plain) == list(pkg.FAKE_HP)
    assert type(plain["bins"]) is tuple and type(plain["node_feats"]) is list


def test_allow_unpickler_never_calls_other_globals(tmp_path, capfd):
    """Полезная нагрузка pickle (REDUCE на builtins.print и os.system) не исполняется: вместо глобалов — заглушки;
    разрешённые глобалы (OrderedDict, тензоры, dtype/device/Size, скаляры numpy, set, bytes) — настоящие."""
    import numpy as np

    ns = pkg._ns()
    p = tmp_path / "best.ckpt"
    marker = "GLCKPT-TEST-PAYLOAD"
    sd = collections.OrderedDict(w=torch.ones(2, dtype=torch.float64), n=torch.tensor(3))
    hp = {"a": np.float64(0.5), "b": np.int64(3), "dt": torch.float16, "dev": torch.device("cpu"),
          "sz": torch.Size([2, 3]), "s": {1, 2}, "by": b"xy", "evil": pkg.Payload(marker)}

    class System:
        def __reduce__(self):
            return os.system, (f"echo {marker}",)

    torch.save({"state_dict": sd, "hyper_parameters": hp, "optimizer_states": [System()]}, p)
    got_sd, got_hp, meta = ns["load_official"](str(p), ns["sha256"](str(p)))
    out = capfd.readouterr()
    assert marker not in out.out + out.err
    assert ns["STUBBED"] == {"builtins.print", f"{os.system.__module__}.system"}, ns["STUBBED"]
    assert isinstance(got_hp["evil"], ns["_Stub"]) and got_hp["evil"]._args == [marker]
    assert type(got_hp["a"]) is np.float64 and got_hp["b"] == 3 and got_hp["dt"] is torch.float16
    assert got_hp["dev"] == torch.device("cpu") and got_hp["sz"] == torch.Size([2, 3]) and got_hp["s"] == {1, 2}
    assert got_hp["by"] == b"xy" and type(got_sd) is collections.OrderedDict
    assert all(ns["_bits_equal"](got_sd[k], sd[k]) for k in sd)
    with pytest.raises(ValueError, match="hp/evil: print с состоянием"):
        ns["plain_hp"]({"a": got_hp["a"], "evil": got_hp["evil"]})


def test_payload_in_official_fails_without_running(tmp_path, capfd):
    marker = "GLCKPT-E2E-PAYLOAD"
    fx = pkg.make_fixture(tmp_path / "fx", payload=marker)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    out = capfd.readouterr()
    assert marker not in out.out + out.err and "builtins.print" in res["official"]["stubbed"]
    assert res["verdict"] == "FAIL" and "hp/evil" in res["error"] and "export" not in res
    assert out.out.rstrip("\n").splitlines()[-1] == "GLCKPT VERDICT: FAIL (exception)"
    assert out_files(tmp_path / "r" / "out") == ["glacier_ckpt_export.json"]


def test_archive_budget(tmp_path):
    ns = pkg._ns()
    ns["MAX_FILE_BYTES"], ns["MAX_UNPACKED_BYTES"] = 1 << 20, 3 << 20
    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:      # 2 МБ нулей сжимаются в ~2 КБ
        z.writestr("big.bin", b"\0" * (2 << 20))
    assert bomb.stat().st_size < 64 << 10
    with pytest.raises(ValueError, match="MAX_FILE_BYTES"):
        ns["archive_budget"](str(bomb))
    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(4):
            z.writestr(f"part{i}.bin", b"\0" * (900 << 10))
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.write(inner, "GLACIER_checkpoint.zip")
        z.write(inner, "../escape.zip")                    # unpack его пропускает — бюджет тоже
    with pytest.raises(ValueError, match="MAX_UNPACKED_BYTES"):          # вложенный: 4 × 900 КБ > 3 МБ
        ns["archive_budget"](str(outer))
    ns["MAX_UNPACKED_BYTES"] = 4 << 20
    assert ns["archive_budget"](str(outer)) == inner.stat().st_size + 4 * (900 << 10)
    assert ns["archive_budget"](str(inner)) == 4 * (900 << 10)
    fx = pkg.make_fixture(tmp_path / "fx")
    assert ns["archive_budget"](fx["best"]) == 0                         # чекпойнт torch не распаковывается
    assert 0 < ns["archive_budget"](fx["source"][len("file://"):]) < 1 << 20


def test_size_limits_fail_before_unpack(tmp_path, capsys):
    import resource

    fx = pkg.make_fixture(tmp_path / "fx")
    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    ns = pkg._ns()
    ns["MAX_UNPACKED_BYTES"] = 1000
    res = ns["main"](fx["input"], work=str(tmp_path / "w1"), out=str(tmp_path / "o1"), source=fx["source"],
                     official_sha=fx["official_sha"], ahmed_sha=fx["ahmed_sha"])
    assert res["verdict"] == "FAIL" and "MAX_UNPACKED_BYTES" in res["error"] and "files" not in res["source"]
    assert not (tmp_path / "w1").exists() and out_files(tmp_path / "o1") == ["glacier_ckpt_export.json"]
    ns = pkg._ns()
    ns["MAX_FILE_BYTES"], ns["TRIES"] = 4096, 1          # архив фикстуры ~6.6 КБ: скачивание упирается в RLIMIT_FSIZE
    res = ns["main"](fx["input"], work=str(tmp_path / "w2"), out=str(tmp_path / "o2"), source=fx["source"],
                     official_sha=fx["official_sha"], ahmed_sha=fx["ahmed_sha"])
    assert res["verdict"] == "FAIL" and "не скачалось" in res["error"] and "File too large" in res["error"]
    assert res["source"]["file_size_cap"] == 4096 and not (tmp_path / "w2").exists()
    assert resource.getrlimit(resource.RLIMIT_FSIZE) == before                       # предел снят
    big = tmp_path / "after.bin"
    big.write_bytes(b"\0" * 8192)
    assert big.stat().st_size == 8192


def test_plain_hp_types():
    import collections

    import numpy as np

    ns = pkg._ns()
    conv = []
    got = ns["plain_hp"]({"a": np.float64(0.5), "b": collections.OrderedDict(x=(1, [2.0])), "c": np.int64(3)}, conv)
    assert got == {"a": 0.5, "b": {"x": (1, [2.0])}, "c": 3} and type(got["a"]) is float and type(got["c"]) is int
    assert type(got["b"]) is collections.OrderedDict and len(conv) == 2
    with pytest.raises(ValueError, match="hp/p"):
        ns["plain_hp"]({"p": Path("/x")})
    stub = ns["_STUB_TYPES"].setdefault("m.AD", type("AD", (ns["_Stub"],), {"_orig": "m.AD"}))
    s = stub()
    s["k"] = 1
    s.__setstate__({"extra": 1})
    with pytest.raises(ValueError, match="состоянием"):
        ns["plain_hp"](s)
    d = ns["typed_diff"]
    assert d({"a": 1, "b": [1.0, float("nan")]}, {"b": [1.0, float("nan")], "a": 1}) == []
    assert len(d({"a": 1}, {"a": 1.0})) == 1 and len(d({"a": (1,)}, {"a": [1]})) == 1
    assert len(d({"a": 0.0}, {"a": -0.0})) == 1 and len(d({"a": True}, {"a": 1})) == 1


def test_sd_bitwise():
    ns = pkg._ns()
    cmp = ns["sd_bitwise"]
    a = {"w": torch.tensor([1.0, float("nan")]), "n": torch.tensor(3)}
    assert cmp({k: v.clone() for k, v in a.items()}, a)["ok"]
    r = cmp({"n": a["n"], "w": a["w"]}, a)
    assert not r["ok"] and not r["same_order"] and r["n_bitwise"] == 2
    r = cmp({"w": a["w"].double(), "n": a["n"]}, a)
    assert not r["ok"] and r["mismatched"][0]["reason"] == "dtype"
    r = cmp({"w": torch.tensor([1.0, float("nan")]), "n": torch.tensor(4)}, a)
    assert not r["ok"] and r["mismatched"] == [{"key": "n", "reason": "values", "n_diff": 1}]
    r = cmp({"w": a["w"]}, a)
    assert not r["ok"] and r["missing"] == ["n"]
    assert not cmp({}, {})["ok"]


# ---------------- сквозной прогон ----------------

def test_end_to_end_pass_byte_identical(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx")
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    out = tmp_path / "r" / "out"
    assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
    line = last_line(capsys)
    assert line == (f"GLCKPT VERDICT: PASS export_sha={fx['ahmed_sha']} bytes={res['export']['bytes']} "
                    f"byte_identical=True variant=public_od_meta")
    assert out_files(out) == OUT_FILES and not (tmp_path / "r" / "work").exists() and res["work_removed"]
    assert all(c["ok"] for c in res["checks"].values()), res["checks"]
    assert res["official"]["path"] == "GLACIER_checkpoint/best.ckpt" and res["official"]["stubbed"]
    assert res["hp"]["private_keys"] == ["_instantiator"]
    assert res["official"]["state_dict_attrs"] == ["_metadata"] and res["official"]["n_metadata"] > 1
    tried = {v["name"]: v for v in res["variants"]}
    assert [v["name"] for v in res["variants"]] == [v[0] for v in ns["VARIANTS"]]
    assert res["variant"]["byte_identical_variants"] == ["public_od_meta"] and not tried["full_od"]["byte_identical"]
    assert tried["public_od_meta"]["zip_vs_ahmed"]["n_differ"] == 0 and not any("skipped" in v for v in tried.values())
    assert tried["public_od"]["zip_vs_ahmed"]["differ"] == ["data.pkl", ".data/serialization_id"]   # без _metadata
    assert res["zip_vs_ahmed"]["records_equal"] and res["determinism"]["equal"]
    assert res["checks"]["export_vs_official"]["metadata"] == {"kept": True, "n_diff": 0, "diffs": []}
    assert res["metadata_vs_ahmed"] == {"export": True, "ahmed": True, "diffs": []}
    rep = json.loads((out / "glacier_ckpt_export.json").read_text())
    assert rep["verdict"] == "PASS" and rep["export"]["sha256"] == fx["ahmed_sha"]
    assert rep["source"]["used_url"] == fx["source"] and rep["source"]["archive"] == "dropbox_folder.zip"
    assert "708148c2a8eb0c32120644436fefd2fe90cd2214" in rep["licence"]["ms_pred"]
    assert COPYRIGHT in rep["licence"]["ms_pred"] and "LICENSE-ms-pred" in rep["licence"]["ms_pred"]
    assert "arXiv:2606.29161" in rep["licence"]["model"] and rep["licence"]["training_data"] == "MassSpecGym"
    notice = (out / "NOTICE.md").read_text()
    assert fx["ahmed_sha"] in notice and "MassSpecGym" in notice and "dropped" in notice and COPYRIGHT in notice
    assert "`_metadata` record of the official state_dict (module versions used by `load_state_dict`) is kept" in notice
    assert (out / "LICENSE-ms-pred").read_text() == pkg.MS_PRED_LICENSE_FILE.read_text()
    # контракт раннера: weights_only=True, hp без '_', строгая загрузка в модель с теми же ключами
    obj = torch.load(out / "ckpt" / "glacier.pt", map_location="cpu", weights_only=True)
    assert list(obj) == ["hyper_parameters", "state_dict"] and type(obj["state_dict"]).__name__ == "OrderedDict"
    assert list(obj["state_dict"]) == list(fx["sd"]) and obj["state_dict"]._metadata == fx["sd"]._metadata
    m, hp = pkg.runner_load(out / "ckpt" / "glacier.pt", pkg.tiny_model)
    assert hp == {k: v for k, v in pkg.FAKE_HP.items() if not k.startswith("_")}
    assert all(ns["_bits_equal"](v, fx["sd"][k]) for k, v in m.state_dict().items())


@pytest.mark.parametrize("private,renamed,meta,variant,identical", [
    (True, False, True, "full_od_meta", True),     # ahmed с ключами на '_' — совпадает full_od_meta
    (False, True, True, "full_od_meta", False),    # другая папка в zip у ahmed — совпадений нет, вариант по умолчанию
    (False, False, False, "public_od", True),      # ahmed без _metadata (OrderedDict(ck['state_dict']))
    (True, False, False, "full_od", True),
])
def test_end_to_end_variants(tmp_path, capsys, private, renamed, meta, variant, identical):
    fx = pkg.make_fixture(tmp_path / "fx", ahmed_private=private, ahmed_renamed=renamed, ahmed_meta=meta)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    assert res["verdict"] == "PASS", json.dumps(res["checks"], default=str)[:3000]
    assert res["variant"]["name"] == variant and res["export"]["byte_identical"] is identical
    assert last_line(capsys).endswith(f"byte_identical={identical} variant={variant}")
    export = tmp_path / "r" / "out" / "ckpt" / "glacier.pt"
    obj = torch.load(export, map_location="cpu", weights_only=True)
    assert hasattr(obj["state_dict"], "_metadata") is variant.endswith("_meta")
    assert res["metadata_vs_ahmed"]["ahmed"] is meta
    if variant.startswith("full"):      # '_' сохранены, раннер их отбрасывает
        assert list(obj["hyper_parameters"]) == list(pkg.FAKE_HP)
        with pytest.raises(TypeError):
            pkg.tiny_model(**obj["hyper_parameters"])
    pkg.runner_load(export, pkg.tiny_model)
    if renamed:      # диагностика: у public_od_meta все записи zip равны, отличается только папка (имя файла при save)
        z = next(v for v in res["variants"] if v["name"] == "public_od_meta")["zip_vs_ahmed"]
        assert z["top"] == ["glacier", "renamed"] and z["n_differ"] == 0 and not z["only_export"]
        assert set(res["zip_vs_ahmed"]["differ"]) == {"data.pkl", ".data/serialization_id"}
        assert "OrderedDict с _metadata" in res["variant"]["reason"]


@pytest.mark.parametrize("renamed,variant", [(False, "public_od"), (True, "full_od")])
def test_official_without_metadata(tmp_path, capsys, renamed, variant):
    """В официальном state_dict нет _metadata (OrderedDict без атрибутов): варианты с _metadata пропускаются, по
    умолчанию — full_od."""
    torch.manual_seed(0)
    sd = dict(pkg.tiny_model(**{k: v for k, v in pkg.FAKE_HP.items() if not k.startswith("_")}).state_dict())
    fx = pkg.make_fixture(tmp_path / "fx", state_dict=sd, ahmed_renamed=renamed)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    assert res["verdict"] == "PASS" and res["variant"]["name"] == variant, res.get("variant")
    skipped = [v["name"] for v in res["variants"] if "skipped" in v]
    assert skipped == [v[0] for v in ns["VARIANTS"] if v[2] == "OrderedDict+_metadata"]
    assert res["official"]["n_metadata"] is None and res["checks"]["export_vs_official"]["metadata"]["kept"] is False
    obj = torch.load(tmp_path / "r" / "out" / "ckpt" / "glacier.pt", map_location="cpu", weights_only=True)
    assert not hasattr(obj["state_dict"], "_metadata")
    assert "is not included" in (tmp_path / "r" / "out" / "NOTICE.md").read_text()


def test_mutated_tensor_fails(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx", mutate=True)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    c = res["checks"]
    assert res["verdict"] == "FAIL" and c["ahmed_sha"]["ok"] and c["export_vs_official"]["ok"]
    assert not c["state_dict_vs_ahmed"]["ok"] and c["state_dict_vs_ahmed"]["n_mismatched"] == 1
    assert c["state_dict_vs_ahmed"]["mismatched"][0]["key"] == "enc.weight"
    assert c["state_dict_vs_ahmed"]["mismatched"][0]["reason"] == "values" and c["hp_vs_ahmed"]["ok"]
    assert last_line(capsys).startswith("GLCKPT VERDICT: FAIL export_sha=")
    out = tmp_path / "r" / "out"
    assert out_files(out) == ["glacier_ckpt_export.json"] and not (tmp_path / "r" / "work").exists()


def test_hp_mismatch_fails(tmp_path):
    fx = pkg.make_fixture(tmp_path / "fx")
    a = torch.load(fx["ahmed"], map_location="cpu", weights_only=True)
    a["hyper_parameters"]["hidden_size"] = 8.0                       # то же значение, другой тип
    torch.save(a, fx["ahmed"])
    fx["ahmed_sha"] = hashlib.sha256(Path(fx["ahmed"]).read_bytes()).hexdigest()
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    c = res["checks"]["hp_vs_ahmed"]
    assert res["verdict"] == "FAIL" and not c["ok"]
    assert c["diffs"] == ["hp/hidden_size: тип int (экспорт) ≠ float (ahmed)"]
    assert res["checks"]["state_dict_vs_ahmed"]["ok"]


def test_wrong_official_sha_fails(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx")
    ns, res = pkg.run_fixture(fx, tmp_path / "r", official_sha="0" * 64)
    assert res["verdict"] == "FAIL" and not res["checks"]["official_sha"]["ok"]
    assert res["checks"]["official_sha"]["best_ckpt"] == {"GLACIER_checkpoint/best.ckpt": fx["official_sha"]}
    assert not ns["STUBBED"] and "export" not in res and "ahmed" not in res     # pickle не распаковывался
    assert last_line(capsys) == "GLCKPT VERDICT: FAIL export_sha=- bytes=0 byte_identical=False variant=-"
    assert out_files(tmp_path / "r" / "out") == ["glacier_ckpt_export.json"]
    assert not (tmp_path / "r" / "work").exists()


def test_wrong_ahmed_pin_fails(tmp_path):
    fx = pkg.make_fixture(tmp_path / "fx")
    ns, res = pkg.run_fixture(fx, tmp_path / "r", ahmed_sha="1" * 64)
    assert res["verdict"] == "FAIL" and not res["checks"]["ahmed_sha"]["ok"]
    assert res["checks"]["state_dict_vs_ahmed"]["ok"] and not res["export"]["byte_identical"]


def test_overlapping_dirs_exception(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    ns, res = pkg.run_fixture(fx, tmp_path, work=str(out / "work"), out=str(out))
    assert res["verdict"] == "FAIL" and "пересекаются" in res["error"]
    assert last_line(capsys) == "GLCKPT VERDICT: FAIL (exception)"
    assert (out / "keep.txt").exists()


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("GLCKPT_INPUT", "/i")
    monkeypatch.setenv("GLCKPT_WORK", "/w")
    monkeypatch.setenv("GLCKPT_OUT", "/o")
    monkeypatch.setenv("GLCKPT_SOURCE", "file:///s.zip")
    ns = pkg._ns()
    assert (ns["INPUT"], ns["WORK"], ns["OUT"], ns["SOURCE"]) == ("/i", "/w", "/o", "file:///s.zip")
    monkeypatch.delenv("GLCKPT_SOURCE")
    ns = pkg._ns()
    assert ns["SOURCE"] == "" and ns["SOURCES"]["glacier"].startswith("https://www.dropbox.com/")


# ---------------- настоящий раннер и самопроверки ----------------

def test_export_loads_in_glr_runner(tmp_path, monkeypatch):
    """Экспорт крошечного настоящего GLACIER (вендор ms-pred) грузит casmi.glr.api.load_model: пин sha, weights_only,
    hp без '_', выравнивание one-hot, строгий load_state_dict."""
    from casmi.glft import msp as vendor

    vendor.load()
    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as jm

    from casmi.glr import api

    monkeypatch.setattr(jm, "linsat_layer", jm.linsat_layer)
    tp = gl_ds.TreeProcessor(pe_embed_k=4, root_encode="graphormer", embed_elem_group=False, multi_hop_max_dist=3)
    hp = dict(hidden_size=32, graphormer_layers=1, frag_decoder_layers=1, inten_decoder_layers=1,
              inten_encoder_layers=1, max_breakpoints=8, embed_adduct=True, embed_collision=True,
              embed_instrument=True, encode_forms=True, embed_elem_group=False, pe_embed_k=4, multi_hop_max_dist=3,
              node_feats=tp.get_node_feats(), edge_feats=tp.get_edge_feats(), num_bins=15000, upper_limit=1500,
              max_broken_bonds=6, inten_dropout=0.0, graphormer_dropout=0.0, frag_dropout=0.0)
    torch.manual_seed(0)
    sd = jm.JointModel(**hp).state_dict()
    fx = pkg.make_fixture(tmp_path / "fx", hp=dict(hp, _instantiator="x"), state_dict=sd)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    assert res["verdict"] == "PASS" and res["variant"]["name"] == "public_od_meta", res["checks"]
    export = tmp_path / "r" / "out" / "ckpt" / "glacier.pt"
    lines = []
    pkgdir = tmp_path / "pkg"
    pkgdir.mkdir()
    m = api.load_model(str(pkgdir), "cpu", lines.append, ckpt=str(export), expect_sha=res["export"]["sha256"])
    assert isinstance(m, jm.JointModel) and "_instantiator" not in m.hparams
    got = m.state_dict()
    assert list(got) == list(sd) and all(torch.equal(got[k], sd[k]) for k in sd)


def test_builder_selftest(capsys):
    pkg.selftest()
    assert "SELFTEST OK" in capsys.readouterr().out


def test_mspcheck_selftest(capsys):
    msp.selftest()
    assert "SELFTEST OK" in capsys.readouterr().out


def test_cli_requires_user():
    with pytest.raises(SystemExit):
        pkg.main([])
