"""scripts/prepare_kaggle_iceckpt.py: сборка кернела casmi-iceberg-ckpt и сквозной прогон его кода на крошечных
фальшивых чекпойнтах. «Официальные» gen/best.ckpt и inten_contr/best.ckpt — чекпойнты Lightning с AttributeDict
несуществующего модуля в zip папки msg_all (вложенный zip «папки Dropbox» или сам msg_all.zip, file://), «ahmed» —
{hyper_parameters, state_dict} (самое естественное пересохранение ck['state_dict'], с _metadata) рядом с «обёрточным
кодом», который пишет маркер при запуске. Всё offline, CPU."""
import ast
import builtins
import collections
import json
import os
import symtable
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_kaggle_glckpt as gl  # noqa: E402
import prepare_kaggle_iceckpt as pkg  # noqa: E402
import prepare_kaggle_mspcheck as msp  # noqa: E402

OUT_FILES = ["LICENSE-ms-pred", "NOTICE.md", "ckpt/gen.pt", "ckpt/inten.pt", "iceberg_ckpt_export.json"]
COPYRIGHT = "Copyright (c) 2023 Samuel Goldman"
MODELS = ("gen", "inten")
# экспорт — всегда full_od_meta; варианты, байт в байт равные естественному пересохранению ahmed (без ключей hp на '_'):
# у inten таких ключей нет, full_od_meta = public_od_meta
SAME = {"gen": ["public_od_meta"], "inten": ["full_od_meta", "public_od_meta"]}


def out_files(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def last_line(capsys) -> str:
    return capsys.readouterr().out.rstrip("\n").splitlines()[-1]


def free_globals(src: str) -> set[tuple[str, str]]:
    """Имена, которые код читает как глобальные, но которых нет ни среди определений верхнего уровня, ни в builtins."""
    top = symtable.symtable(src, "run.py", "exec")
    defined = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    bad = {("<module>", s.get_name()) for s in top.get_symbols()
           if s.is_referenced() and s.get_name() not in defined and not hasattr(builtins, s.get_name())}

    def walk(t):
        for s in t.get_symbols():
            if s.is_global() and s.get_name() not in defined and not hasattr(builtins, s.get_name()):
                bad.add((t.get_name(), s.get_name()))
        for ch in t.get_children():
            walk(ch)

    for ch in top.get_children():
        walk(ch)
    return bad


# ---------------- сборка ----------------

def test_build_kernel(tmp_path):
    d = pkg.main(["--user", "someone", "--out", str(tmp_path / "k")])
    assert sorted(p.name for p in d.iterdir()) == ["kernel-metadata.json", "run.py"]
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta == {"id": "someone/casmi-iceberg-ckpt", "title": "casmi-iceberg-ckpt", "code_file": "run.py",
                    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
                    "enable_tpu": False, "enable_internet": True, "dataset_sources": ["ahmedberatozer/casmi26-iceberg"],
                    "competition_sources": [], "kernel_sources": [], "model_sources": [],
                    "docker_image": pkg.GOOD_IMAGE}
    import prepare_kaggle_glr
    assert pkg.GOOD_IMAGE == prepare_kaggle_glr.GOOD_IMAGE
    src = (d / "run.py").read_text()
    tree = ast.parse(src)
    compile(src, "run.py", "exec")
    assert not free_globals(src), free_globals(src)
    # только stdlib + torch
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods - set(sys.stdlib_module_names) == {"torch"}, mods
    # функции casmi-mspcheck и casmi-glacier-ckpt — дословно, по одному определению каждого имени
    for code, names in ((msp.RUN, set(gl.SHARED)), (gl.BODY, pkg.gl_names())):
        for node in ast.parse(code).body:
            if gl._defined(node) & names:
                assert ast.get_source_segment(code, node) in src
    assert "@contextlib.contextmanager\ndef file_size_cap(cap):" in src
    top = [n for node in tree.body for n in gl._defined(node)]
    assert all(top.count(n) == 1 for n in set(gl.SHARED) | (pkg.gl_names() - {"ALLOW_PICKLE"})), top
    # из glckpt — только общие части: константы GLACIER, его загрузчик файла ahmed, run и main — свои
    assert "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11" not in src and "AHMED_SHA" not in src
    assert "casmi26-glacier" not in src and "glacier.pt" not in src
    # неограниченный загрузчик mspcheck в кернел не входит
    assert not {"load_ckpt", "_StubUnpickler", "PICKLE"} & set(top) and "load_ckpt(" not in src
    # pickle без weights_only — только через ALLOW_PICKLE: официальный файл (load_official, после проверки sha) и файл
    # ahmed, который weights_only=True не читает
    assert src.count("weights_only=False") == 2
    assert src.count("weights_only=False, pickle_module=ALLOW_PICKLE)") == 2
    seg = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "sha256(path)" in seg["load_official"] and "pickle_module=ALLOW_PICKLE" in seg["load_official"]
    assert "except pickle.UnpicklingError" in seg["load_ahmed"]
    assert seg["load_ahmed"].index("weights_only=True") < seg["load_ahmed"].index("weights_only=False")
    # лицензия ms-pred — дословно, пины = KNOWN_SHA mspcheck, источник = SOURCES['iceberg'] mspcheck
    assert gl._literal(src, "MS_PRED_LICENSE") == gl.MS_PRED_LICENSE_FILE.read_text()
    assert COPYRIGHT in gl.MS_PRED_LICENSE_FILE.read_text()
    assert gl._literal(src, "OFFICIAL_SHA") == {
        "gen": "77d78adf7b60e2fdf68b45db39346c7bde2a1a2dbf57c5e7fc2b05223d43f16a",
        "inten": "d2785ff38beb52a1a22200832ed07b9817709470aa03d45bf6af75905bdaa7fa"}
    assert gl._literal(src, "SOURCES")["iceberg"] == gl._literal(msp.RUN, "SOURCES")["iceberg"]
    assert gl._literal(src, "ARCHIVE_BYTES_2026_10_15") == 82168276


def test_glacier_run_source_is_free_of_unknown_globals():
    """Тот же анализ на run.py casmi-glacier-ckpt: инструмент не ругается на заведомо рабочий код."""
    assert not free_globals(gl.run_source())


def test_run_source_fails_loudly(monkeypatch):
    with pytest.raises(SystemExit, match="no_such_name"):
        pkg.gl_source(("plain_hp", "no_such_name"))
    for extra in ("\n\ndef unpack(path, dest):\n    return None\n", "\n\nMS_PRED_LICENSE = 'x'\n",
                  "\n\ndef plain_hp(x):\n    return x\n", "\n\nSH = ()\n"):
        monkeypatch.setattr(pkg, "BODY", pkg.BODY + extra)
        with pytest.raises(SystemExit, match="переопределяет"):
            pkg.run_source()
        monkeypatch.undo()
    monkeypatch.setattr(pkg, "BODY", pkg.BODY.replace("77d78adf7b60", "77d78adf7b61", 1))
    with pytest.raises(SystemExit, match="KNOWN_SHA"):
        pkg.run_source()


# ---------------- части кода кернела ----------------

def test_hp_vs_ahmed_modes():
    import numpy as np

    f = pkg._ns()["hp_vs_ahmed"]
    ours = {"a": 1, "b": (0, 1500), "c": "gnn", "d": 0.5, "_x": 1}
    r = f(ours, {"a": 1, "b": (0, 1500), "c": "gnn", "d": 0.5, "_y": 2})            # ключи на '_' не сравниваются
    assert r["ok"] and r["required"] and r["mode"] == "equal"
    r = f(ours, {"a": 1.0, "b": [0, 1500], "c": "gnn", "d": np.float64(0.5)})       # те же значения другими типами
    assert not r["ok"] and not r["required"] and r["mode"] == "legit_diff", r
    assert r["type_only"] == ["a", "b"] and r["ahmed_converted"] == ["hp(ahmed)/d: float64 → float"]
    r = f(ours, {"a": 1, "c": "gnn", "d": 0.5, "e": 3})                              # отброшен b, добавлен e
    assert r["mode"] == "legit_diff" and not r["required"] and r["only_export"] == ["b"] and r["only_ahmed"] == ["e"]
    r = f(ours, {"a": 2, "b": (0, 1500), "c": "gnn", "d": 0.5})                      # конфликт значения
    assert not r["ok"] and r["required"] and r["mode"] == "value_conflict" and r["value_conflicts"] == ["a"]
    r = f(ours, {"a": 1, "b": (0, 1500), "c": "gnn", "d": 0.5, "p": Path("/x")})     # не простые типы
    assert not r["ok"] and r["required"] and r["mode"] == "ahmed_not_plain" and "hp(ahmed)/p" in r["error"]


def test_archive_budget_and_limits(tmp_path):
    """Пределы размеров — те же функции casmi-glacier-ckpt: бомба в архиве не распаковывается, ничего не загружено."""
    import zipfile

    fx = pkg.make_fixture(tmp_path / "fx")
    ns = pkg._ns()
    ns["MAX_UNPACKED_BYTES"] = 1000
    res = ns["main"](fx["input"], work=str(tmp_path / "w"), out=str(tmp_path / "o"), source=fx["source"],
                     official_sha=fx["official_sha"])
    assert res["verdict"] == "FAIL" and "MAX_UNPACKED_BYTES" in res["error"] and "files" not in res["source"]
    assert not ns["STUBBED"] and not (tmp_path / "w").exists() and out_files(tmp_path / "o") == [
        "iceberg_ckpt_export.json"]
    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("gen/best.ckpt", b"\0" * (2 << 20))
    ns = pkg._ns()
    ns["MAX_FILE_BYTES"] = 1 << 20
    with pytest.raises(ValueError, match="MAX_FILE_BYTES"):
        ns["archive_budget"](str(bomb))


def _outer_with_inner(path: Path, member: str, depth: int = 1) -> Path:
    """zip, в котором член member — zip из 5 файлов по 4000 нулевых байт (deflate: в каталоге внешнего — ~0.5 КБ);
    depth 2 — тот же внешний zip ещё раз завёрнут в zip под обычным именем."""
    import io
    import zipfile

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(5):
            z.writestr(f"f{i}.bin", b"\0" * 4000)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo(member), inner.getvalue())
    if depth == 2:
        data = path.read_bytes()
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("folder.zip", data)
    return path


@pytest.mark.parametrize("member,depth", [("inner.zip/.", 1), ("inner.zip\\", 1), ("sub/inner.zip/.", 1),
                                          ("inner.zip\\", 2)])
def test_member_name_cannot_bypass_unpack_budget(tmp_path, capsys, member, depth):
    """unpack решает о вложенном zip по нормализованному имени (_safe_name), archive_budget — по сырому: член
    'inner.zip/.' или 'inner.zip\\' без проверки имён распаковался бы мимо MAX_UNPACKED_BYTES (бюджет видит ~0.5 КБ,
    на диск — 20 000 байт). zip_names_check отвергает такой архив до распаковки, ничего не распаковано."""
    ns = pkg._ns()
    ns["MAX_UNPACKED_BYTES"] = 10000
    arc = _outer_with_inner(tmp_path / "outer.zip", member, depth)
    assert ns["archive_budget"](str(arc)) < 10000   # сырые имена: сумма не видит содержимого вложенного архива
    with pytest.raises(ValueError, match="после нормализации"):
        ns["zip_names_check"](str(arc))
    res = ns["main"](str(tmp_path / "input"), work=str(tmp_path / "w"), out=str(tmp_path / "o"),
                     source="file://" + str(arc), official_sha={"gen": "0" * 64, "inten": "1" * 64})
    assert res["verdict"] == "FAIL" and "после нормализации" in res["error"] and "files" not in res["source"]
    assert last_line(capsys) == "ICECKPT VERDICT: FAIL (exception)"
    assert not ns["STUBBED"] and not (tmp_path / "w").exists()
    assert out_files(tmp_path / "o") == ["iceberg_ckpt_export.json"]


def test_member_name_control_plain_inner_zip(tmp_path):
    """Контроль: тот же вложенный zip под обычным именем 'inner.zip' archive_budget считает сам (> предела —
    ValueError), а при пределе с запасом проверка имён его пропускает и unpack распаковывает вложенные файлы."""
    ns = pkg._ns()
    arc = _outer_with_inner(tmp_path / "outer.zip", "inner.zip", 2)
    ns["MAX_UNPACKED_BYTES"] = 10000
    with pytest.raises(ValueError, match="MAX_UNPACKED_BYTES"):
        ns["archive_budget"](str(arc))
    ns["MAX_UNPACKED_BYTES"] = 1 << 20
    assert ns["archive_budget"](str(arc)) > 20000 and ns["zip_names_check"](str(arc)) is None
    files = ns["unpack"](str(arc), str(tmp_path / "x"))
    assert sorted(os.path.basename(f) for f in files) == [f"f{i}.bin" for i in range(5)]


# ---------------- сквозной прогон ----------------

@pytest.mark.parametrize("layout,prefix", [("nested", "msg_all/"), ("flat", "")])
def test_end_to_end_pass(tmp_path, capsys, layout, prefix):
    fx = pkg.make_fixture(tmp_path / "fx", layout=layout)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    out = tmp_path / "r" / "out"
    assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
    log = capsys.readouterr().out
    line = log.rstrip("\n").splitlines()[-1]
    gen_sha = res["models"]["gen"]["export"]["sha256"]
    assert gen_sha != fx["ahmed_sha"]["gen"]                # ahmed отбросил _instantiator, экспорт его сохраняет
    assert line == (f"ICECKPT VERDICT: PASS gen_sha={gen_sha} inten_sha={fx['ahmed_sha']['inten']} "
                    "byte_identical=gen:False,inten:True")
    # приманка archive/gen/best.ckpt (тот же хвост пути, чужой sha, полезная нагрузка) не распакована, код ahmed
    # не тронут
    assert "ICECKPT-DECOY-PAYLOAD" not in log and not any(os.path.exists(p) for p in fx["markers"])
    assert out_files(out) == OUT_FILES and not (tmp_path / "r" / "work").exists() and res["work_removed"]
    assert {k for k, c in res["checks"].items() if not c["ok"]} == {"archive_bytes_2026_10_15", "gen.byte_identical"}
    assert not res["checks"]["archive_bytes_2026_10_15"]["required"] and not res["checks"]["gen.byte_identical"][
        "required"]
    assert all(not res["checks"][f"{m}.ahmed_matches_variant"]["required"] for m in MODELS)
    files = {f["path"]: f for f in res["source"]["files"]}
    assert set(files) == {prefix + p for p in ("README.txt", "archive/gen/best.ckpt", "gen/best.ckpt",
                                               "gen/hparams.yaml", "inten_contr/best.ckpt", "inten_contr/hparams.yaml")}
    assert files[prefix + "gen/hparams.yaml"]["text"].startswith("hidden_size: 8\n")
    assert files[prefix + "archive/gen/best.ckpt"]["sha256"] == fx["decoy_sha"]
    assert [a["path"] for a in res["source"]["expanded_archives"]] == (["msg_all.zip"] if layout == "nested" else [])
    assert res["checks"]["official_sha"]["found"] == {"gen": prefix + "gen/best.ckpt",
                                                      "inten": prefix + "inten_contr/best.ckpt"}
    for m in MODELS:
        r = res["models"][m]
        o = r["official"]
        assert o["path_as_expected"] and o["stubbed"] == ["fake_pl_parsing.AttributeDict"]
        assert o["meta"]["pytorch-lightning_version"] == "1.6.5" and o["meta"]["epoch"] == 7 + MODELS.index(m)
        assert o["state_dict_attrs"] == ["_metadata"] and o["n_metadata"] > 1
        assert r["variant"]["name"] == "full_od_meta" and r["variant"]["byte_identical_variants"] == SAME[m]
        assert r["variant"]["ahmed_matches_variant"] and res["checks"][f"{m}.ahmed_matches_variant"]["ok"]
        assert r["export"]["byte_identical"] is (m == "inten") and r["determinism"]["equal"]
        assert [v["name"] for v in r["variants"]] == [v[0] for v in ns["VARIANTS"]]
        assert r["ahmed"]["loader"] == "weights_only=True" and r["ahmed"]["extra_top"] == {}
        assert r["zip_vs_ahmed"]["records_equal"] is (m == "inten")
        assert r["metadata_vs_ahmed"] == {"export": True, "ahmed": True, "diffs": []}
        assert res["checks"][f"{m}.export_vs_official"]["metadata"] == {"kept": True, "n_diff": 0, "diffs": []}
        assert res["checks"][f"{m}.hp_vs_ahmed"]["mode"] == "equal"
    assert res["models"]["gen"]["hp"]["private_keys"] == ["_instantiator"]
    rep = json.loads((out / "iceberg_ckpt_export.json").read_text())
    assert rep["verdict"] == "PASS" and rep["source"]["used_url"] == fx["source"]
    lic = rep["licence"]
    assert COPYRIGHT in lic["ms_pred"] and "MIT" in lic["ms_pred"] and "LICENSE-ms-pred" in lic["ms_pred"]
    assert "Goldman et al., Anal. Chem. 2024" in lic["model"] and "10.1101/2025.05.28.656653" in lic["model"]
    assert "Bushuiev et al., NeurIPS 2024" in lic["training_data"]
    notice = (out / "NOTICE.md").read_text()
    assert all(res["models"][m]["export"]["sha256"] in notice and fx["official_sha"][m] in notice for m in MODELS)
    assert COPYRIGHT in notice and "MassSpecGym" in notice and "10.1101/2025.05.28.656653" in notice
    assert (out / "LICENSE-ms-pred").read_text() == gl.MS_PRED_LICENSE_FILE.read_text()
    # контракт будущего раннера: weights_only=True, {hyper_parameters, state_dict}, hp без '_', строгая загрузка
    for m in MODELS:
        obj = torch.load(out / "ckpt" / f"{m}.pt", map_location="cpu", weights_only=True)
        assert list(obj) == ["hyper_parameters", "state_dict"] and type(obj["state_dict"]) is collections.OrderedDict
        assert list(obj["state_dict"]) == list(fx["sd"][m]) and obj["state_dict"]._metadata == fx["sd"][m]._metadata
        assert obj["hyper_parameters"] == pkg.FAKE_HP[m] and list(obj["hyper_parameters"]) == list(pkg.FAKE_HP[m])
        net, hp = gl.runner_load(out / "ckpt" / f"{m}.pt", pkg.tiny_net)
        assert hp == {k: v for k, v in pkg.FAKE_HP[m].items() if not k.startswith("_")}
        assert all(ns["_bits_equal"](v, fx["sd"][m][k]) for k, v in net.state_dict().items())


def test_ahmed_needs_restricted_loader(tmp_path, capsys):
    """hp ahmed — AttributeDict модуля, которого нет: weights_only=True не читает, читает распаковщик с разрешёнными
    глобалами; лишний ключ 'source' (как у casmi26-glacier) — байтового совпадения нет, экспорт full_od_meta."""
    fx = pkg.make_fixture(tmp_path / "fx", ahmed_restricted=True, ahmed_source=True)
    for m in MODELS:
        with pytest.raises(Exception):
            torch.load(fx["ahmed"][m], map_location="cpu", weights_only=True)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    assert res["verdict"] == "PASS", json.dumps(res["checks"], default=str)[:3000]
    assert last_line(capsys).endswith("byte_identical=gen:False,inten:False")
    for m in MODELS:
        a = res["models"][m]["ahmed"]
        assert a["loader"] == "allow-list" and a["stubbed"] == ["fake_pl_parsing.AttributeDict"]
        assert any("fake_pl_parsing.AttributeDict" in s for s in a["weights_only_error"]), a["weights_only_error"]
        assert a["hp_type"] == "glckpt_stub.AttributeDict"
        assert json.loads(a["extra_top"]["source"]).startswith("ms-pred")
        assert res["checks"][f"{m}.hp_vs_ahmed"]["mode"] == "equal" and res["checks"][f"{m}.state_dict_vs_ahmed"]["ok"]
        r = res["models"][m]
        assert r["variant"]["name"] == "full_od_meta" and not r["export"]["byte_identical"]
        obj = torch.load(tmp_path / "r" / "out" / "ckpt" / f"{m}.pt", map_location="cpu", weights_only=True)
        assert list(obj) == ["hyper_parameters", "state_dict"] and list(obj["hyper_parameters"]) == list(
            pkg.FAKE_HP[m])


def test_export_does_not_depend_on_ahmed_format(tmp_path, capsys):
    """ahmed пересохранил state_dict как dict (без _metadata), у gen — без ключей hp на '_': совпадают public_dict /
    full_dict, но экспорт по-прежнему full_od_meta (OrderedDict с _metadata, все ключи hp) и байт в байт равен экспорту
    при естественном пересохранении ahmed — то есть зависит только от официальных best.ckpt."""
    base = pkg.make_fixture(tmp_path / "fx0")
    ns, res0 = pkg.run_fixture(base, tmp_path / "r0")
    fx = pkg.make_fixture(tmp_path / "fx")
    assert fx["official_sha"] == base["official_sha"]
    for m in MODELS:
        o = torch.load(fx["ahmed"][m], map_location="cpu", weights_only=True)
        torch.save({"hyper_parameters": o["hyper_parameters"], "state_dict": dict(o["state_dict"])}, fx["ahmed"][m])
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    assert res0["verdict"] == res["verdict"] == "PASS", json.dumps(res["checks"], default=str)[:3000]
    assert last_line(capsys).endswith("byte_identical=gen:False,inten:False")
    for m, same in (("gen", ["public_dict"]), ("inten", ["full_dict", "public_dict"])):
        r = res["models"][m]
        assert r["variant"]["name"] == "full_od_meta" and r["variant"]["byte_identical_variants"] == same, r["variant"]
        assert r["export"]["sha256"] == res0["models"][m]["export"]["sha256"] and not r["export"]["byte_identical"]
        assert r["metadata_vs_ahmed"]["export"] and not r["metadata_vs_ahmed"]["ahmed"]
        assert res["checks"][f"{m}.export_vs_official"]["metadata"]["kept"]
        obj = torch.load(tmp_path / "r" / "out" / "ckpt" / f"{m}.pt", map_location="cpu", weights_only=True)
        assert type(obj["state_dict"]) is collections.OrderedDict and obj["state_dict"]._metadata == fx["sd"][
            m]._metadata
        assert list(obj["hyper_parameters"]) == list(pkg.FAKE_HP[m])


@pytest.mark.parametrize("change,mode,verdict", [
    ({"ahmed_hp": {"gen": {"hidden_size": 8.0}}}, "legit_diff", "PASS"),     # тот же смысл другим типом
    ({"ahmed_drop": {"inten": ("ppm_tol",)}}, "legit_diff", "PASS"),        # ahmed отбросил ключ
    ({"ahmed_hp": {"gen": {"hidden_size": 16}}}, "value_conflict", "FAIL"),  # другое значение
])
def test_hp_differences_vs_ahmed(tmp_path, change, mode, verdict):
    fx = pkg.make_fixture(tmp_path / "fx", **change)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    m = next(iter(next(iter(change.values()))))
    h = res["checks"][f"{m}.hp_vs_ahmed"]
    assert res["verdict"] == verdict and h["mode"] == mode and not h["ok"], h
    assert h["required"] is (mode == "value_conflict") and h["diffs"]
    assert res["checks"][f"{m}.state_dict_vs_ahmed"]["ok"] and res["checks"][f"{m}.export_hp_vs_official"]["ok"]
    other = next(x for x in MODELS if x != m)
    assert res["checks"][f"{other}.hp_vs_ahmed"]["mode"] == "equal"
    assert ("ckpt/gen.pt" in out_files(tmp_path / "r" / "out")) is (verdict == "PASS")


def test_mutated_tensor_fails(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx", mutate="inten")
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    c = res["checks"]
    assert res["verdict"] == "FAIL" and c["inten.export_vs_official"]["ok"] and c["gen.state_dict_vs_ahmed"]["ok"]
    assert not c["inten.state_dict_vs_ahmed"]["ok"] and c["inten.state_dict_vs_ahmed"]["n_mismatched"] == 1
    assert c["inten.state_dict_vs_ahmed"]["mismatched"][0]["key"] == "enc.weight"
    assert c["inten.state_dict_vs_ahmed"]["mismatched"][0]["reason"] == "values" and c["inten.hp_vs_ahmed"]["ok"]
    assert last_line(capsys).startswith("ICECKPT VERDICT: FAIL gen_sha=")
    assert out_files(tmp_path / "r" / "out") == ["iceberg_ckpt_export.json"] and not (tmp_path / "r" / "work").exists()


@pytest.mark.parametrize("wrong", ["gen", "inten"])
def test_wrong_official_sha_fails_without_unpickling(tmp_path, capsys, wrong):
    fx = pkg.make_fixture(tmp_path / "fx")
    ns, res = pkg.run_fixture(fx, tmp_path / "r", official_sha={**fx["official_sha"], wrong: "0" * 64})
    c = res["checks"]["official_sha"]
    assert res["verdict"] == "FAIL" and not c["ok"] and c["found"][wrong] is None
    assert c["by_name"][wrong][f"msg_all/{pkg.OFFICIAL_DIR[wrong]}/best.ckpt"] == fx["official_sha"][wrong]
    # ни один pickle не распакован: ни официальный файл другой модели, ни файлы ahmed
    assert not ns["STUBBED"] and all("export" not in r and "ahmed" not in r for r in res["models"].values())
    assert all("stubbed" not in r["official"] for r in res["models"].values())
    assert last_line(capsys) == "ICECKPT VERDICT: FAIL gen_sha=- inten_sha=- byte_identical=gen:False,inten:False"
    assert out_files(tmp_path / "r" / "out") == ["iceberg_ckpt_export.json"] and not (tmp_path / "r" / "work").exists()


def test_payload_in_official_not_executed(tmp_path, capfd):
    marker = "ICECKPT-E2E-PAYLOAD"
    fx = pkg.make_fixture(tmp_path / "fx", payload=marker)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    out = capfd.readouterr()
    assert marker not in out.out + out.err and "builtins.print" in res["models"]["gen"]["official"]["stubbed"]
    assert res["verdict"] == "FAIL" and "gen.hp/evil" in res["error"] and "export" not in res["models"]["gen"]
    assert out.out.rstrip("\n").splitlines()[-1] == "ICECKPT VERDICT: FAIL (exception)"
    assert out_files(tmp_path / "r" / "out") == ["iceberg_ckpt_export.json"]


def test_payload_in_ahmed_not_executed(tmp_path, capfd):
    """Файл ahmed с полезной нагрузкой pickle (REDUCE на builtins.print): weights_only=True отказывает, распаковщик с
    разрешёнными глобалами её не вызывает, hp ahmed не сводятся к простым типам — FAIL; inten не задет."""
    marker = "ICECKPT-AHMED-PAYLOAD"
    fx = pkg.make_fixture(tmp_path / "fx", ahmed_payload=marker)
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    out = capfd.readouterr()
    assert marker not in out.out + out.err
    a = res["models"]["gen"]["ahmed"]
    assert a["loader"] == "allow-list" and a["stubbed"] == ["builtins.print"]
    h = res["checks"]["gen.hp_vs_ahmed"]
    assert res["verdict"] == "FAIL" and h["mode"] == "ahmed_not_plain" and h["required"] and "evil" in h["error"]
    assert res["checks"]["gen.state_dict_vs_ahmed"]["ok"] and res["checks"]["inten.hp_vs_ahmed"]["mode"] == "equal"
    assert res["models"]["inten"]["ahmed"]["loader"] == "weights_only=True"
    assert out_files(tmp_path / "r" / "out") == ["iceberg_ckpt_export.json"]


@pytest.mark.parametrize("broken", ["bytes", "format"])
def test_missing_or_broken_ahmed_fails(tmp_path, broken):
    fx = pkg.make_fixture(tmp_path / "fx")
    os.remove(fx["ahmed"]["inten"])
    if broken == "bytes":
        Path(fx["ahmed"]["gen"]).write_bytes(b"\x80\x02K\x01.")      # не чекпойнт torch
    else:
        torch.save({"state_dict": {"w": torch.ones(1)}}, fx["ahmed"]["gen"])     # нет hyper_parameters
    ns, res = pkg.run_fixture(fx, tmp_path / "r")
    c = res["checks"]
    assert res["verdict"] == "FAIL" and "error" not in res
    assert not c["inten.ahmed_loaded"]["ok"] and not c["gen.ahmed_loaded"]["ok"]
    assert ("error" in c["gen.ahmed_loaded"]) is (broken == "bytes")
    assert "не найден" in c["inten.ahmed_loaded"]["note"] and "inten.state_dict_vs_ahmed" not in c
    assert c["gen.export_vs_official"]["ok"] and c["inten.export_vs_official"]["ok"]
    assert res["models"]["inten"]["ahmed"]["hits"] == []                  # other-ds/ckpt/gen.pt не подбирается
    assert res["models"]["gen"]["ahmed"]["hits"] == [fx["ahmed"]["gen"]]
    assert out_files(tmp_path / "r" / "out") == ["iceberg_ckpt_export.json"]


def test_overlapping_dirs_exception(tmp_path, capsys):
    fx = pkg.make_fixture(tmp_path / "fx")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    ns, res = pkg.run_fixture(fx, tmp_path, work=str(out / "work"), out=str(out))
    assert res["verdict"] == "FAIL" and "пересекаются" in res["error"]
    assert last_line(capsys) == "ICECKPT VERDICT: FAIL (exception)"
    assert (out / "keep.txt").exists()


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("ICECKPT_INPUT", "/i")
    monkeypatch.setenv("ICECKPT_WORK", "/w")
    monkeypatch.setenv("ICECKPT_OUT", "/o")
    monkeypatch.setenv("ICECKPT_SOURCE", "file:///s.zip")
    ns = pkg._ns()
    assert (ns["INPUT"], ns["WORK"], ns["OUT"], ns["SOURCE"]) == ("/i", "/w", "/o", "file:///s.zip")
    monkeypatch.delenv("ICECKPT_SOURCE")
    ns = pkg._ns()
    assert ns["SOURCE"] == "" and ns["SOURCES"]["iceberg"].startswith("https://www.dropbox.com/")


# ---------------- самопроверка и CLI ----------------

def test_builder_selftest(capsys):
    pkg.selftest()
    assert "SELFTEST OK" in capsys.readouterr().out


def test_cli_requires_user():
    with pytest.raises(SystemExit):
        pkg.main([])
