"""Этапы BlockGate+ на Kaggle (docs/isomer-combiner-plan.md §5, §7): evalbb / bccore / bcsimtrain / bcsimeval в
scripts/prepare_kaggle_train.py (папки этапов, kernel-metadata, разбор команд, прежние этапы побайтно те же; guard —
данные соревнования не из выходов этапов, перенос продуктов при упавшей команде; проверка наборов весов M1; снятие
train_queries без row_id — bccore без S0b), правила MSG и наборов весов в casmi.kaggle_art и GPU-кернел GLACIER
scripts/prepare_kaggle_bcsim.py (входы из настоящего bc-build на игрушечном мире со сверкой train.parquet, кернел на
заглушках GL отдельным процессом: шарды, кэш ok / none, частичный прогон, упавшие чанки, missing, слияние → bc-train
--kind sim → bc-eval --sim, M2-lite)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import ltr as lcli  # noqa: E402  scripts/ltr.py
import prepare_kaggle_bcsim as pb  # noqa: E402
import prepare_kaggle_train as pt  # noqa: E402
from prepare_kaggle_fusion import GOOD_IMAGE  # noqa: E402
from test_ltr_bc import TRAIN, build, world  # noqa: E402,F401  (world — фикстура игрушечного мира bc-build)

from casmi import blockgate as bg  # noqa: E402
from casmi import kaggle_art  # noqa: E402

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
NEW = ("evalbb", "bccore", "bcsimtrain", "bcsimeval")
# sha256 run.py и kernel-metadata.json уже прогнанных этапов BlockGate+ (--user kratosyan; bcsimtrain_k72 — с шардами
# kartu72, как в прогоне casmi-train-bcsimtrain): этап bcsimeval их не меняет
GOLDEN_BC = {
    "evalbb": ([], ("08e2d5fac12dc119f77f9085a93ccca435f10edf77a0681bf0c2b260ce20387f",
                    "cdcda735f9e7fc31d9deceee44755a765a015ce64b9c8662b11d6ececec462f1")),
    "bccore": ([], ("fa156c3e908117893f04a022c65e8ea73858c2ef54496a899468b2d72179654e",
                    "b35015f9c79b8de53c3fa392939181c3133149b80b2f0e62b782fab6980ebb25")),
    "bcsimtrain": ([], ("245df9f460376b1bfef396a6f4cd35c5c234393ac2888ff5293ccdd31df0165d",
                        "e7b84d0951794914f69810d312e72909bb4ff74e9764364b3a78d749ccd4ad27")),
    "bcsimtrain_k72": (["--bcsim-after", "kartu72/casmi-train-bcsim0", "kartu72/casmi-train-bcsim1"],
                       ("245df9f460376b1bfef396a6f4cd35c5c234393ac2888ff5293ccdd31df0165d",
                        "69eabb9f2c4a942ceb891e166a8f9ee1236b8b840b13d0df827fdf2d3d0e8e64")),
}
# sha256 run.py и kernel-metadata.json прежних этапов (--user kratosyan) до этапов BlockGate+: не должны меняться
GOLDEN = {
    "base": ("f7c2b8b7191d12d800ac88c69804d1b0e449a5ff5e12204cb592a89b30b9a91d",
             "5bf82b94eac1c246ee7b0f65511d0da4f60283ff68d7a9ecc66fb886a27f6789"),
    "feat": ("9a4859a65956a7a3605eea4ac96c6803e8c370dbe8748aefd153b6839985d114",
             "442fc73dbca2e05b68ee5706466924e2f5782b26659e36846c329c2c797ed784"),
    "a4pfeat": ("ecf0beb9a163c3187439995f88dc6ad9c2bf22055c452471ea6d84aab4908afb",
                "a0f2e0c723c7721fdf130a64e65bfd222b6dfb607f9589578c29636847b2d9d9"),
    "a4ptrain": ("f7f21c8a82a51eb193824b866d224ced2f63686674d72a6baa89ce79f0b420b5",
                 "c632f05d6dce90d148e4a2184dd59610327b6409c04f26e58858e741c8724536"),
    "a4g3": ("afd94416f041574ad43f1a6773781205cdb783461dc2593ea24584d98b20d2a6",
             "c62004a33d767a24f42e2f8f866fe4789e2e1baeaaee7e2609eee97e79f14906"),
    "a4g10": ("daca40e219a2fdf555f2ce5e3bdf271a2047309ec4474228c72fb1dc4f3b9e84",
              "1ca58f4626dfb12092dd206891c2caf7320b983eda8488b9d06af77fdc2a8eab"),
    "diag": ("f29c7b65ce531679d53f9742a033789f0b1ae1d53dda6b5ff82db3b6d04a313e",
             "f498627a77d82293aece756d2323cb7d7529a419e3656f2539bca67e24153a1b"),
}


def stage_dir(tmp_path, monkeypatch, stage: str, *extra) -> pathlib.Path:
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path / "a"))
    monkeypatch.setattr(sys, "argv", ["prepare_kaggle_train.py", "--user", "kratosyan", "--stage", stage, *extra])
    pt.main()
    return tmp_path / "a" / "kaggle" / f"train_{stage}"


def run_literals(src: str) -> tuple[list, list]:
    ns = {}
    for line in src.splitlines():
        if line.startswith(("CMDS = ", "PRODUCTS = ")):
            exec(line, ns)
    return ns["CMDS"], ns["PRODUCTS"]


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------- prepare_kaggle_train.py ----------------

@pytest.mark.parametrize("stage", sorted(GOLDEN))
def test_existing_stages_unchanged(tmp_path, monkeypatch, stage):
    d = stage_dir(tmp_path, monkeypatch, stage)
    assert (sha(d / "run.py"), sha(d / "kernel-metadata.json")) == GOLDEN[stage]
    assert "datasets" not in pt.STAGES[stage]
    assert pt.stage_spec(stage) == pt.STAGES[stage]


def test_all_stages_listed():
    assert set(GOLDEN) | set(NEW) == set(pt.STAGES)
    # a4pfeat не трогали: train_queries в products — только TODO (иначе меняется run.py уже прогнанного этапа)
    assert pt.STAGES["a4pfeat"]["products"] == ["ltr/rec2fpFP"]


@pytest.mark.parametrize("stage", NEW)
def test_new_stage_folders(tmp_path, monkeypatch, stage):
    d = stage_dir(tmp_path, monkeypatch, stage)
    st = pt.STAGES[stage]
    src = (d / "run.py").read_text()
    compile(src, "run.py", "exec")
    assert src.startswith(f'"""Этап {stage} обучения LTR на Kaggle')
    assert run_literals(src) == (st["cmds"], st["products"])
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == f"kratosyan/casmi-train-{stage}" and meta["title"] == f"casmi-train-{stage}"
    assert meta["code_file"] == "run.py" and meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["is_private"] and not meta["enable_gpu"] and not meta["enable_internet"] and not meta["enable_tpu"]
    assert meta["docker_image"] == pt.IMAGE
    assert meta["competition_sources"] == ["enveda-CASMI26-molecule-id-mass-spectra"]
    assert meta["kernel_sources"] == [f"kratosyan/casmi-train-{a}" for a in st["after"]]
    extra = ["kratosyan/casmi-msg-keys"] if stage in ("bccore", "bcsimeval") else []
    assert meta["dataset_sources"] == (["kratosyan/casmi-train-code"] + [f"kratosyan/{x}" for x in pt.DATASETS] + extra)
    # guard: данные соревнования не из выходов этапов, продукты переносятся и при упавшей команде
    assert st["guard"] and pt.DATA_GUARD in src and pt.ON_FAIL_EXPORT in src and src.endswith(pt.TAIL_FAIL)
    assert pt.ON_FAIL_ASSERT not in src


def test_stage_graph():
    """Порядок §7: evalbb → bccore (M1 с enveda_bb) → bcsim<k> (GPU) → bcsimtrain; имена наборов сходятся."""
    S = pt.STAGES
    for name in NEW:
        for a in S[name]["after"]:
            assert a in S or a in pt.BCSIM_STAGES, (name, a)
        for c in S[name]["cmds"]:
            assert c[0] == "-c" or (SCRIPTS / c[0]).exists(), c
    assert S["evalbb"]["after"] == ["base"] and S["evalbb"]["products"] == [f"ltr/{pt.BC_BB_TAG}"]
    assert "evalbb" in S["bccore"]["after"] and {"a4pfeat", "a4ptrain", "base"} <= set(S["bccore"]["after"])
    assert "feat" not in S["bccore"]["after"]                   # ltr/rec2 не читается (и его train.parquet не путает)
    bc = S["bccore"]["cmds"]
    # проверка наборов весов M1 — первой (сразу, а не через 3 ч), веса CALIB для bc-eval, снятие train_queries без row_id
    assert bc[:3] == [["-c", pt.WEIGHT_SETS_CHECK], ["-c", pt.CALIB_WEIGHTS], ["-c", pt.QUERIES_UNLINK]]
    assert [c[:2] for c in bc[3:]] == [["ltr.py", "bc-build"], ["ltr.py", "bc-train"], ["ltr.py", "bc-eval"],
                                       ["prepare_kaggle_bcsim.py", "inputs"]]
    assert bc[3][bc[3].index("--bb-tag") + 1] == pt.BC_BB_TAG and f"bc/{pt.BC_TAG}" in S["bccore"]["products"]
    assert "--queries" not in bc[3]                             # популяции воспроизводятся (с row_id)
    assert pt.N_WEIGHT_SETS == lcli.N_WEIGHT_SETS
    assert S["evalbb"]["cmds"][-1][-1] == pt.BC_BB_TAG
    assert S["bcsimtrain"]["after"] == ["bccore", *pt.BCSIM_STAGES]
    sim = S["bcsimtrain"]["cmds"][1]
    assert S["bcsimtrain"]["cmds"][0][:2] == ["prepare_kaggle_bcsim.py", "merge"]
    assert sim[sim.index("--gl") + 1] == "/tmp/art/bc/gl_scores.parquet"
    assert "bc/gl_scores.parquet" in S["bcsimtrain"]["products"]
    # кернелы GL — casmi-train-bcsim<k> (prepare_kaggle_bcsim.py): bcsimtrain подключает их как этапы bcsim<k>
    assert [f"casmi-train-{a}" for a in pt.BCSIM_STAGES] == [f"{pb.SLUG}{k}" for k in range(2)]
    # M2-lite: те же шарды GL (тот же merge) → bc-eval --sim на BCS этапа bcsimtrain и строках валидации bccore;
    # SMILES окон — кадры признаков a4pfeat / evalbb; модели — только новые пути (*_l23: дублей с bccore /
    # bcsimtrain нет — kaggle_art.assemble выбирал бы дубль произвольно)
    ev = S["bcsimeval"]
    assert ev["after"] == ["a4pfeat", "evalbb", "bccore", *pt.BCSIM_STAGES, "bcsimtrain"]
    assert ev["products"] == [*pt.BCM2_MODELS, "results"] and "models" not in ev["products"]
    assert pt.BCM2_MODELS == [f"models/{n}{lcli.L23_SUFFIX}.json" for n in ("BCC", "BCS")]
    assert pt.STAGES["a4pfeat"]["products"] == ["ltr/rec2fpFP"] and bc[3][bc[3].index("--tag") + 1] == "rec2fpFP"
    assert S["evalbb"]["products"] == [f"ltr/{pt.BC_BB_TAG}"]
    made = {p for st in S.values() if st is not ev for p in st["products"]}
    assert not set(pt.BCM2_MODELS) & made
    assert ev["cmds"][0] == ["-c", pt.CALIB_WEIGHTS] and ev["cmds"][1] == S["bcsimtrain"]["cmds"][0]
    e = ev["cmds"][2]
    assert e[:2] == ["ltr.py", "bc-eval"] and e[e.index("--sim") + 1] == sim[sim.index("--name") + 1]
    assert e[e.index("--gl") + 1] == sim[sim.index("--gl") + 1] and e[e.index("--core") + 1] == "BCC"
    assert e[e.index("--bc-tag") + 1] == pt.BC_TAG and ev["datasets"] == ["casmi-msg-keys"]
    assert set(pt.GL_STAGES) == {"bcsimtrain", "bcsimeval"}


def test_stage_commands_parse(monkeypatch, tmp_path):
    """Каждая команда новых этапов разбирается argparse своего скрипта (флаги и choices существуют)."""
    got = []
    for name in [n for n in dir(lcli) if n.startswith("cmd_")]:
        monkeypatch.setattr(lcli, name, lambda a, _n=name: got.append((_n, a)))
    monkeypatch.setattr(pb, "build_inputs", lambda *a, **k: got.append(("inputs", a)))
    monkeypatch.setattr(pb, "merge_scores", lambda *a, **k: got.append(("merge", a)))
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path / "a"))
    for stage in NEW:
        for c in pt.STAGES[stage]["cmds"]:
            if c[0] == "-c":
                compile(c[1], "<-c>", "exec")
                continue
            got.clear()
            if c[0] == "ltr.py":
                lcli.main(c[1:])
            else:
                monkeypatch.setattr(sys, "argv", c)
                pb.main()
            assert len(got) == 1, c
    by = {}
    for stage in NEW:
        for c in pt.STAGES[stage]["cmds"]:
            if c[0] == "ltr.py":
                got.clear()
                lcli.main(c[1:])
                by[(stage, c[1])] = got[0][1]
    ev = by[("evalbb", "build-eval")]
    assert ev.modes == ["bb"] and ev.splits == ["enveda"] and ev.analogs and ev.tag == pt.BC_BB_BASE
    for cmd in ("add-fp", "add-frag"):
        a = by[("evalbb", cmd)]
        assert a.modes == ["bb"] and a.splits == ["enveda"] and a.skip_train
    assert by[("evalbb", "add-frag")].base == "A3"                       # как у a4pfeat
    b = by[("bccore", "bc-build")]
    assert (b.tag, b.base, b.out_tag, b.bb_tag, b.modes) == ("rec2fpFP", "A4R", pt.BC_TAG, pt.BC_BB_TAG, ["a", "c"])
    t = by[("bccore", "bc-train")]
    assert t.kind == "core" and t.name == "BCC" and not t.no_prov and not t.no_clogit
    assert by[("bccore", "bc-eval")].core == "BCC"
    s = by[("bcsimtrain", "bc-train")]
    assert s.kind == "sim" and s.core == "BCC" and s.name == "BCS" and not s.allow_msg_libs and not s.allow_no_msg
    m2 = by[("bcsimeval", "bc-eval")]
    assert (m2.sim, m2.core, m2.bc_tag, m2.gl, m2.gl_col) == ("BCS", "BCC", pt.BC_TAG, "/tmp/art/bc/gl_scores.parquet", "gl")
    assert m2.splits == list(lcli.BC_SPLITS) and m2.modes == list(lcli.BC_EVAL_MODES) and not m2.no_write_ref
    assert (m2.gl_lam, m2.l2_thresholds, m2.block_dropout, m2.member_dropout) == (lcli.M2_GL_LAM, "oof", 0.0, 0.0)
    assert by[("bccore", "bc-eval")].sim is None                                 # M1 — без --sim, как раньше


def test_bcsimtrain_overrides(tmp_path, monkeypatch):
    before = json.dumps(pt.STAGES)
    st = pt.stage_spec("bcsimtrain", ["bcsim0", "bcsim1r"], "--member-dropout 0.12 --allow-msg-libs", min_cov=0.5)
    assert st["after"] == ["bccore", "bcsim0", "bcsim1r"]
    assert st["cmds"][1][-3:] == ["--member-dropout", "0.12", "--allow-msg-libs"]
    assert st["cmds"][0] == pt.STAGES["bcsimtrain"]["cmds"][0] + ["--min-cov", "0.5"]
    assert json.dumps(pt.STAGES) == before                              # STAGES не мутирует
    with pytest.raises(SystemExit):
        pt.stage_spec("bccore", ["bcsim0"])
    with pytest.raises(SystemExit):
        pt.stage_spec("bccore", min_cov=0.5)
    with pytest.raises(SystemExit):
        pt.stage_spec("bcsimtrain", allow_point_weights=True)
    # опечатка в доп. аргументах — ошибка при сборке, а не на Kaggle
    for bad in ("--member-dropuot 0.1", "--member-dropout x", "--allow-msglibs"):
        with pytest.raises(SystemExit, match="не разбирается"):
            pt.stage_spec("bcsimtrain", sim_args=bad)
    d = stage_dir(tmp_path, monkeypatch, "bcsimtrain", "--bcsim-after", "bcsim0", "--sim-args", "--member-dropout 0.2")
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-bccore", "kratosyan/casmi-train-bcsim0"]
    cmds, _ = run_literals((d / "run.py").read_text())
    assert cmds[1][-2:] == ["--member-dropout", "0.2"]
    # один флаг без пробела: и через «=», и отдельным словом (argparse иначе считает его флагом)
    for extra in (["--sim-args=--allow-msg-libs"], ["--sim-args", "--allow-msg-libs"],
                  ["--sim-args", "--allow-msg-libs", "--min-cov", "0.6"]):
        d = stage_dir(tmp_path, monkeypatch, "bcsimtrain", *extra)
        cmds, _ = run_literals((d / "run.py").read_text())
        assert cmds[1][-1] == "--allow-msg-libs" and cmds[1][:4] == ["ltr.py", "bc-train", "--kind", "sim"]
        assert cmds[0][-2:] == (["--min-cov", "0.6"] if "--min-cov" in extra else ["--bc-tag", pt.BC_TAG])
    assert pt.glue_sim_args(["--user", "u", "--sim-args", "--a b"]) == ["--user", "u", "--sim-args=--a b"]


@pytest.mark.parametrize("name", sorted(GOLDEN_BC))
def test_blockgate_stages_unchanged(tmp_path, monkeypatch, name):
    """Уже прогнанные этапы BlockGate+ (и bcsimtrain с шардами kartu72) — побайтно те же после этапа bcsimeval."""
    extra, want = GOLDEN_BC[name]
    d = stage_dir(tmp_path, monkeypatch, name.split("_")[0], *extra)
    assert (sha(d / "run.py"), sha(d / "kernel-metadata.json")) == want


def test_bcsimeval_overrides(tmp_path, monkeypatch):
    """bcsimeval: шарды GL другого аккаунта (--bcsim-after owner/slug) встают на место bcsim<k>, bcsimtrain остаётся;
    --min-cov — порог того же merge; --sim-args — только у bcsimtrain."""
    k72 = ["kartu72/casmi-train-bcsim0", "kartu72/casmi-train-bcsim1"]
    feat = ["a4pfeat", "evalbb"]
    before = json.dumps(pt.STAGES)
    st = pt.stage_spec("bcsimeval", k72, min_cov=0.6)
    assert st["after"] == [*feat, "bccore", *k72, "bcsimtrain"]
    assert st["cmds"][1] == pt.STAGES["bcsimeval"]["cmds"][1] + ["--min-cov", "0.6"]
    assert st["cmds"][::2] == pt.STAGES["bcsimeval"]["cmds"][::2] and json.dumps(pt.STAGES) == before
    assert pt.stage_spec("bcsimtrain", k72)["after"] == ["bccore", *k72]
    assert pt.stage_spec("bcsimeval", ["bcsim0", "bcsim1r"])["after"] == [*feat, "bccore", "bcsim0", "bcsim1r",
                                                                          "bcsimtrain"]
    with pytest.raises(SystemExit, match="--sim-args"):
        pt.stage_spec("bcsimeval", sim_args="--member-dropout 0.1")
    # --m2-args: доп. аргументы bc-eval --sim (только bcsimeval), опечатка — ошибка при сборке
    st = pt.stage_spec("bcsimeval", m2_args="--member-dropout 0.12 --block-dropout 0.15")
    assert st["cmds"][2] == pt.STAGES["bcsimeval"]["cmds"][2] + ["--member-dropout", "0.12", "--block-dropout", "0.15"]
    with pytest.raises(SystemExit, match="--m2-args"):
        pt.stage_spec("bcsimtrain", m2_args="--member-dropout 0.1")
    with pytest.raises(SystemExit, match="не разбирается"):
        pt.stage_spec("bcsimeval", m2_args="--member-dropuot 0.1")
    with pytest.raises(SystemExit, match="bcsimeval"):
        pt.stage_spec("evalbb", k72)
    with pytest.raises(SystemExit):
        pt.stage_spec("bcsimeval", allow_point_weights=True)
    d = stage_dir(tmp_path, monkeypatch, "bcsimeval", "--bcsim-after", *k72)
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == ["kratosyan/casmi-train-a4pfeat", "kratosyan/casmi-train-evalbb",
                                      "kratosyan/casmi-train-bccore", *k72, "kratosyan/casmi-train-bcsimtrain"]
    assert meta["dataset_sources"][-1] == "kratosyan/casmi-msg-keys" and not meta["enable_gpu"]
    cmds, products = run_literals((d / "run.py").read_text())
    assert cmds == pt.STAGES["bcsimeval"]["cmds"] and products == [*pt.BCM2_MODELS, "results"]
    d = stage_dir(tmp_path, monkeypatch, "bcsimeval", "--min-cov", "0.7")
    cmds, _ = run_literals((d / "run.py").read_text())
    assert cmds[1][-2:] == ["--min-cov", "0.7"]
    for extra in (["--m2-args", "--member-dropout 0.12"], ["--m2-args=--member-dropout 0.12"]):
        d = stage_dir(tmp_path, monkeypatch, "bcsimeval", *extra)
        cmds, _ = run_literals((d / "run.py").read_text())
        assert cmds[2][-2:] == ["--member-dropout", "0.12"] and cmds[:2] == pt.STAGES["bcsimeval"]["cmds"][:2]
    assert pt.glue_sim_args(["--m2-args", "--a b"]) == ["--m2-args=--a b"]


def test_bccore_weight_sets_check(tmp_path, monkeypatch):
    """Первая команда bccore: без ≥ 7 наборов весов CALIB (с point) этап падает сразу; --allow-point-weights — без неё."""
    import subprocess
    art = tmp_path / "art"
    env = dict(__import__("os").environ, CASMI_ARTIFACTS=str(art))

    def run():
        return subprocess.run([sys.executable, "-c", pt.WEIGHT_SETS_CHECK], env=env, capture_output=True, text=True)

    r = run()
    assert r.returncode != 0 and "--allow-point-weights" in r.stderr
    (art / "results").mkdir(parents=True)
    sets = {"point": {"npx_a": 0.036}, **{f"loo_v{i}": {"npx_a": 0.03} for i in range(5)}}
    (art / "results" / "lb_calibration_weights_sets.json").write_text(json.dumps(sets))
    assert run().returncode != 0                                         # 6 наборов
    sets["loo_v9"] = {"npx_a": 0.04}
    (art / "results" / "lb_calibration_weights_sets.json").write_text(json.dumps(sets))
    r = run()
    assert r.returncode == 0 and "наборы весов CALIB: 7" in r.stdout
    st = pt.stage_spec("bccore", allow_point_weights=True)
    assert ["-c", pt.WEIGHT_SETS_CHECK] not in st["cmds"] and st["cmds"] == pt.STAGES["bccore"]["cmds"][1:]
    d = stage_dir(tmp_path, monkeypatch, "bccore", "--allow-point-weights")
    cmds, _ = run_literals((d / "run.py").read_text())
    assert cmds == pt.STAGES["bccore"]["cmds"][1:]


def test_bccore_queries_unlink(tmp_path):
    """Ссылки-входы train_queries.parquet без row_id (add-fp) снимаются — bc-build воспроизводит популяции с row_id;
    свои файлы и ссылки на файлы с row_id остаются."""
    import subprocess
    art, ro = tmp_path / "art", tmp_path / "ro"
    ro.mkdir()
    q = pd.DataFrame({"molecule_id": ["m0", "m1"], "metric_key": ["K0", "K1"]})
    q.to_parquet(ro / "noid.parquet")                                    # как в add-fp: без row_id
    q.set_axis(pd.Index([1017, 2034], name="row_id")).to_parquet(ro / "withid.parquet")   # индекс строк train
    for tag, src in (("rec2fp", "noid"), ("rec2fpFP", "noid"), ("x", "withid")):
        (art / "ltr" / tag).mkdir(parents=True)
        (art / "ltr" / tag / "train_queries.parquet").symlink_to(ro / f"{src}.parquet")
    (art / "ltr" / "own").mkdir()
    q.to_parquet(art / "ltr" / "own" / "train_queries.parquet")         # файл этапа, не вход
    env = dict(__import__("os").environ, CASMI_ARTIFACTS=str(art))
    r = subprocess.run([sys.executable, "-c", pt.QUERIES_UNLINK], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    left = sorted(str(p.relative_to(art)) for p in art.glob("ltr/*/train_queries.parquet"))
    assert left == ["ltr/own/train_queries.parquet", "ltr/x/train_queries.parquet"]
    assert (ro / "noid.parquet").exists() and "rec2fp/train_queries.parquet" in r.stdout


def fake_inputs(root: pathlib.Path, nested: bool) -> dict:
    """/kaggle/input: данные соревнования (train/test.parquet), выходы этапов feat/a4pfeat (art/ltr/<tag>/train.parquet),
    код (casmi/kaggle_art.py, casmi_scripts). nested — раскладка competitions/ и notebooks/<owner>/."""
    comp = root / ("competitions" if nested else "") / "enveda-CASMI26-molecule-id-mass-spectra"
    kern = root / ("notebooks/kratosyan" if nested else "")
    comp.mkdir(parents=True)
    for f in ("train.parquet", "test.parquet"):
        (comp / f).write_text("x")
    for slug, tag in (("casmi-train-feat", "rec2"), ("casmi-train-a4pfeat", "rec2fpFP")):
        p = kern / slug / "art" / "ltr" / tag
        p.mkdir(parents=True)
        (p / "train.parquet").write_text("frame")
    code = root / "casmi-train-code"
    code.mkdir(parents=True)
    (code / "casmi").symlink_to(pathlib.Path(kaggle_art.__file__).parent)
    (code / "casmi_scripts").mkdir()
    return {"comp": comp}


@pytest.mark.parametrize("nested", [False, True])
def test_data_guard_selects_competition(tmp_path, nested):
    """CASMI_DATA: кадры признаков из выходов этапов короче пути к данным соревнования — без guard берётся кадр."""
    root = tmp_path / "input"
    want = fake_inputs(root, nested)["comp"]
    head = pt.render("bccore", pt.STAGES["bccore"]).split("assert pkg and scripts and train")[0]
    lines = [x for x in head.splitlines() if x.startswith("train = ")]
    assert len(lines) == 2
    ns = {"glob": __import__("glob"), "os": __import__("os")}
    exec("\n".join(lines[:1]).replace("/kaggle/input", str(root)), ns)
    assert "/art/" in ns["train"][0]                                    # без guard — кадр признаков (короче)
    exec("\n".join(lines).replace("/kaggle/input", str(root)), ns)
    assert [pathlib.Path(t).parent for t in ns["train"]] == [want]


def test_guard_run_exports_products_on_failure(tmp_path):
    """run.py этапа с guard: команда упала — продукты до неё перенесены, дальше не идёт, код возврата ≠ 0; без guard
    (прежний run.py) — ничего не переносится."""
    import subprocess
    root = tmp_path / "input"
    fake_inputs(root, False)
    mk = "import os, pathlib; p = pathlib.Path(os.environ['CASMI_ARTIFACTS']) / 'bc' / 'x.txt'; " \
         "p.parent.mkdir(parents=True, exist_ok=True); p.write_text(os.environ['CASMI_DATA'])"
    cmds = [["-c", mk], ["-c", "raise SystemExit(3)"], ["-c", "open('/nonexistent/never', 'w')"]]
    out = {}
    for guard in (True, False):
        st = dict(cmds=cmds, products=["bc"], guard=guard)
        work = tmp_path / f"g{int(guard)}"
        src = (pt.render("t", st).replace("/kaggle/input", str(root)).replace('"/tmp/art"', repr(str(work / "art")))
               .replace("/tmp/casmi_code", str(work / "code"))
               .replace("kaggle_art.export(ART, PRODUCTS)", f"kaggle_art.export(ART, PRODUCTS, Path({str(work / 'out')!r}))"))
        work.mkdir()
        (work / "run.py").write_text(src)
        r = subprocess.run([sys.executable, str(work / "run.py")], capture_output=True, text=True, cwd=str(work))
        out[guard] = (r, work)
    r, work = out[True]
    assert r.returncode != 0 and "команда упала" in r.stderr and "raise SystemExit(3)" in r.stderr
    got = work / "out" / "bc" / "x.txt"
    assert got.exists() and got.read_text().endswith("enveda-CASMI26-molecule-id-mass-spectra")   # и CASMI_DATA верный
    assert "never" not in r.stdout
    r, work = out[False]
    assert r.returncode != 0 and not (work / "out").exists()


# ---------------- casmi.kaggle_art ----------------

def test_kaggle_art_msg_rule(tmp_path):
    t = kaggle_art._target
    assert t("msg_keys.parquet") == "external/msg_keys.parquet"
    assert t("msg_spec_rows.parquet") == "external/msg_spec_rows.parquet"
    assert t("msg_spectra.parquet") is None and t("result.json") is None
    # прежние правила те же
    assert t("structures.parquet") == "structures.parquet" and t("coconut.parquet") == "external/coconut.parquet"
    assert t("ltr__rec2fp__train_queries.parquet") == "ltr/rec2fp/train_queries.parquet"
    assert t("BCC.json") == "models/BCC.json" and t("splits__npx.parquet") == "splits/npx.parquet"
    # наборы весов CALIB (M1, §6.4) — в results/; точечные веса пишет сам этап (CALIB_WEIGHTS), их правилом не тянем
    assert t("lb_calibration_weights_sets.json") == "results/lb_calibration_weights_sets.json"
    assert t("lb_calibration_weights.json") is None
    inp = tmp_path / "input"
    (inp / "casmi-msg-keys").mkdir(parents=True)
    for f in ("msg_keys.parquet", "msg_spec_rows.parquet", "result.json", "lb_calibration_weights_sets.json"):
        (inp / "casmi-msg-keys" / f).write_text("x")
    (inp / "casmi-msgkeys" / "art" / "external").mkdir(parents=True)          # выход кернела — приоритет
    (inp / "casmi-msgkeys" / "art" / "external" / "msg_keys.parquet").write_text("kernel")
    art = tmp_path / "art"
    kaggle_art.assemble(art, inp)
    assert (art / "external" / "msg_keys.parquet").read_text() == "kernel"
    assert (art / "external" / "msg_spec_rows.parquet").read_text() == "x" and not (art / "result.json").exists()
    assert (art / "results" / "lb_calibration_weights_sets.json").read_text() == "x"


# ---------------- prepare_kaggle_bcsim.py: общие функции ----------------

def test_shard_mask_partition():
    c = pd.DataFrame({"molecule_id": [f"m{i}" for i in range(40)], "set": ["train"] * 20 + ["valid"] * 20,
                      "fold": [i % 4 for i in range(20)] + [-1] * 20})
    for n in (1, 2, 3):
        ms = [pb.shard_mask(c, k, n) for k in range(n)]
        assert (np.sum(ms, axis=0) == 1).all()                          # не пересекаются и покрывают всё
    m0 = pb.shard_mask(c, 0, 2)
    assert set(c.loc[m0 & (c["set"] == "train"), "fold"]) == {0, 2}     # шарды обучения — по фолдам
    with pytest.raises(ValueError):
        pb.shard_mask(c, 2, 2)


def test_query_sig():
    q = pb.fake_queries(["a", "b"])
    a = q[q["molecule_id"] == "a"]
    s = pb.query_sig(a)
    assert pb.query_sig(a.iloc[::-1]) == s                               # порядок строк не важен
    assert pb.query_sig(a[a["adduct"] == "[M+H]+"]) == s                 # только спектры [M+H]+ (вход GL)
    b = a.copy()
    b["ms2_mzs"] = [x + 1e-4 for x in b["ms2_mzs"]]
    assert pb.query_sig(b) != s
    c = a.copy()
    c["collision_energy_ev"] = [np.array([40.0]) if x == "[M+H]+" else v
                                for x, v in zip(c["adduct"], c["collision_energy_ev"])]
    assert pb.query_sig(c) != s
    assert pb.query_sig(pb.fake_queries(["n"], nomh=("n",))) == pb.query_sig(pb.fake_queries(["z"], nomh=("z",)))
    # пропуск в строковой колонке: pandas 2 (object) — None, pandas 3 (str) — NaN, arrow — pd.NA; подпись одна (кернел на
    # GOOD_IMAGE и merge на IMAGE)
    sigs = set()
    for miss in (None, np.nan, pd.NA, float("nan")):
        d = a.copy()
        d["instrument_type"] = d["instrument_type"].astype(object)
        d.loc[d["adduct"] == "[M+H]+", "instrument_type"] = miss
        sigs.add(pb.query_sig(d))
    assert len(sigs) == 1 and s not in sigs
    d = a.astype({"instrument_type": "string"})
    d.loc[d["adduct"] == "[M+H]+", "instrument_type"] = pd.NA
    assert pb.query_sig(d) in sigs


def test_bcsim_kernel_folders(tmp_path):
    ds = pb.build_kernels("kratosyan", 2, out=tmp_path, cache_from=["casmi-train-bcsimtrain", "other/x"])
    assert [d.name for d in ds] == ["train_bcsim0", "train_bcsim1"]
    for k, d in enumerate(ds):
        src = (d / "run.py").read_text()
        compile(src, "run.py", "exec")
        assert "__CONFIG__" not in src and "__SHARED__" not in src and "def query_sig" in src
        ns = {"__name__": "x"}
        exec(compile(src, "run.py", "exec"), ns)
        assert ns["CFG"]["shard"] == k and ns["CFG"]["n_shards"] == 2 and ns["CFG"]["bc_tag"] == "bc1"
        assert ns["CFG"]["preseed"] and ns["CFG"]["device"] is None
        assert ns["CFG"]["wandb"] is None and ns["CFG"]["wandb_name"] == f"casmi-train-bcsim{k}"   # W&B: прогон = слаг
        assert "dir=OUT" in src and 'group="blockgate"' in src
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["id"] == f"kratosyan/casmi-train-bcsim{k}" and meta["enable_gpu"] and not meta["enable_internet"]
        assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["docker_image"] == GOOD_IMAGE
        assert meta["dataset_sources"] == ["ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier",
                                           "kratosyan/rdkit-wheel"]
        assert meta["kernel_sources"] == ["kratosyan/casmi-train-bccore", "kratosyan/casmi-train-bcsimtrain", "other/x"]
        assert meta["competition_sources"] == [] and meta["code_file"] == "run.py"
    (r,) = pb.build_kernels("kratosyan", 2, only=[1], out=tmp_path, suffix="r")
    assert r.name == "train_bcsim1r" and json.loads((r / "kernel-metadata.json").read_text())["id"].endswith("bcsim1r")
    # в кернеле — флаги раннера ноутбука: только [M+H]+, --any-rdkit, колёса ICEBERG, site
    assert "s.get('adduct') == '[M+H]+'" in src and "extra_args=['--any-rdkit']" in src
    assert "wheels=os.path.join(ICE_PKG, 'wheels')" in src and "preseed_site(ICE_PKG, site)" in src


def test_bcsim_cli_smoke_and_push_hint(tmp_path, monkeypatch, capsys):
    """CLI: смоук-шард (--max-chunks, --suffix) и подсказка push с --accelerator NvidiaTeslaT4 (как у прочих GPU-кернелов)."""
    monkeypatch.setenv("CASMI_ARTIFACTS", str(tmp_path / "a"))
    monkeypatch.setattr(sys, "argv", ["prepare_kaggle_bcsim.py", "--user", "kratosyan", "--only", "0", "--suffix", "s",
                                      "--max-chunks", "1", "--chunk-pairs", "300", "--hours", "1", "--retry-none"])
    pb.main()
    out = capsys.readouterr().out
    d = tmp_path / "a" / "kaggle" / "train_bcsim0s"
    assert f"kaggle kernels push -p {d} --accelerator NvidiaTeslaT4" in out
    assert "смоук" in out and "--stage bcsimtrain" not in out                # смоук не ведёт к bcsimtrain
    ns = {"__name__": "x"}
    exec(compile((d / "run.py").read_text(), "run.py", "exec"), ns)
    c = ns["CFG"]
    assert (c["max_chunks"], c["chunk_pairs"], c["hours"], c["retry_none"]) == (1, 300, 1.0, True)
    assert (c["wandb"], c["wandb_name"]) == ("casmi26", "casmi-train-bcsim0s")    # W&B по умолчанию, offline в OUT
    assert "--accelerator NvidiaTeslaT4" in pb.__doc__
    # перезапуск шарда 1 с суффиксом: bcsimtrain подключает bcsim0 и bcsim1r
    monkeypatch.setattr(sys, "argv", ["prepare_kaggle_bcsim.py", "--user", "kratosyan", "--only", "1", "--suffix", "r",
                                      "--cache-from", "casmi-train-bcsim1"])
    pb.main()
    assert "--stage bcsimtrain --bcsim-after bcsim0 bcsim1r" in capsys.readouterr().out
    a = pb.build_parser().parse_args(["merge", "--bc-tag", "bc1", "--min-cov", "0.5"])
    assert (a.cmd, a.bc_tag_sub, a.min_cov) == ("merge", "bc1", 0.5)


# ---------------- входы из настоящего bc-build ----------------

def fake_train_parquet(path: pathlib.Path, queries: list[pd.DataFrame], n: int = 5200) -> None:
    """«train.parquet соревнования»: n строк, у строк запросов — их аддукт и прекурсор (несколько row group), пики —
    от row_id."""
    rid = np.arange(n)
    d = pd.DataFrame({"ms2_mzs": [np.array([50.0 + i % 97, 60.5]) for i in rid],
                      "ms2_normalized_intensities": [np.array([1.0, 0.25])] * n, "base_peak_intensity": 1.0,
                      "adduct": "[M+Na]+", "ionization_mode": "positive", "instrument_type": "Orbitrap",
                      "precursor_mz": rid.astype(float), "collision_energy_orig": "30",
                      "collision_energy_ev": [np.array([30.0])] * n, "collision_energy_orig_units": "eV",
                      "normalized_smiles": "C"})
    for q in queries:
        d.loc[q.index.to_numpy(), "adduct"] = q["adduct"].to_numpy()
        d.loc[q.index.to_numpy(), "precursor_mz"] = q["precursor_mz"].to_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, row_group_size=1000, index=False)


@pytest.fixture
def bc_world(world, tmp_path, monkeypatch):
    """bc-build на игрушечном мире test_ltr_bc с обучающими запросами с row_id; запросы сплита — свои row_id."""
    art = world["art"]
    sp = world["split"]
    sp.queries.index = sp.queries.index + 4000
    sp.save(art / "splits")
    # trN_005 (gnps, с [M+H]+) — IN-SPEC (без S0b — по библиотекам MSG): вес 0 в BC-sim, GL ему не нужен
    pd.DataFrame({"key": ["KN000", "KE000", "V001", "KN005"]}).to_parquet(art / "external" / "msg_keys.parquet")
    world["queries"].rename_axis("row_id").reset_index().to_parquet(art / "ltr" / "t" / "train_queries.parquet")
    bdir = build(world)
    data = tmp_path / "data"
    fake_train_parquet(data / "train.parquet", [world["queries"], sp.queries])
    monkeypatch.setenv("CASMI_DATA", str(data))
    return {**world, "bdir": bdir, "data": data}


def test_bcsim_inputs_from_bc_build(bc_world):
    art, bdir = bc_world["art"], bc_world["bdir"]
    info = pb.build_inputs(art, "b1")
    meta = json.loads((bdir / "meta.json").read_text())
    assert info["build_id"] == meta["train"]["build_id"] and info["tag"] == "t" and info["bb_tag"] == "tbb"
    assert json.loads((bdir / "gl_inputs.json").read_text())["build_id"] == info["build_id"]
    c = pd.read_parquet(bdir / "gl_cands.parquet")
    assert list(c.columns) == pb.CAND_COLS and not c.duplicated(["molecule_id", "cand_smiles"]).any()
    # обучение: все члены BC запросов с [M+H]+ страт OUT ∪ IN-STRUCT (BC-sim), фолд запроса; без nomh (trN_000/001)
    # и IN-SPEC (trN_005)
    rows = pd.read_parquet(bdir / "train_rows.parquet")
    qtab = pd.read_parquet(bdir / "train_qtab.parquet")
    spec = set(qtab.loc[qtab["_msg"] == "IN-SPEC", "molecule_id"])
    assert "trN_005" in spec and info["in_spec_skipped"] == len(spec)
    want = rows[(rows["has_mh"] == 1) & ~rows["molecule_id"].isin(spec)].drop_duplicates(["molecule_id", "cand_smiles"])
    tr = c[c["set"] == "train"]
    assert set(zip(tr["molecule_id"], tr["cand_smiles"])) == set(zip(want["molecule_id"], want["cand_smiles"]))
    assert not tr["molecule_id"].isin({"trN_000", "trN_001", "trN_005"}).any() and tr["molecule_id"].str.startswith(
        "trE").any()
    full = pb.build_inputs(art, "b1", with_in_spec=True)
    c2 = pd.read_parquet(bdir / "gl_cands.parquet")
    assert full["in_spec_skipped"] == 0 and "trN_005" in set(c2["molecule_id"])
    assert len(c2) == len(c) + int(rows.loc[(rows["has_mh"] == 1) & rows["molecule_id"].isin(spec)]
                                   .drop_duplicates(["molecule_id", "cand_smiles"]).shape[0])
    info = pb.build_inputs(art, "b1")
    c = pd.read_parquet(bdir / "gl_cands.parquet")
    fold = rows.groupby("molecule_id")["_fold"].first()
    assert (tr["fold"].to_numpy() == tr["molecule_id"].map(fold).to_numpy()).all()
    # валидация: группы формулы с ≥ 2 членами в окне топ-60 A4R (a, c, bb), без молекул без [M+H]+
    va = c[c["set"] == "valid"]
    exp = set()
    for mode, tag in (("a", "t"), ("c", "t"), ("bb", "tbb")):
        w = pd.read_parquet(bdir / f"eval_sv_{mode}_win.parquet")
        f = pd.read_parquet(art / "ltr" / tag / f"eval_sv_{mode}.parquet")
        w = w[(w["blk_size"] >= 2) & (w["molecule_id"] != "sv_00000")]
        exp |= set(zip(w["molecule_id"], f["cand_smiles"].to_numpy()[w["_row"]]))
    assert set(zip(va["molecule_id"], va["cand_smiles"])) == exp and (va["fold"] == -1).all()
    assert set(va["split"]) == {"sv"} and va["modes"].str.contains("bb").any()
    assert {x["mode"] for x in info["eval_sets"]} == {"a", "c", "bb"}
    # спектры запросов: строки train.parquet по row_id, колонки test.parquet, spectrum_id = r<row_id>
    gq = pd.read_parquet(bdir / "gl_queries.parquet")
    assert set(pb.SPEC_COLS) <= set(gq.columns) and "normalized_smiles" not in gq.columns
    assert (gq["spectrum_id"] == "r" + gq["row_id"].astype(str)).all() and set(gq["molecule_id"]) == set(c["molecule_id"])
    q = bc_world["queries"]
    g = gq[gq["molecule_id"].str.startswith("tr")]
    assert (g["adduct"].to_numpy() == q.loc[g["row_id"], "adduct"].to_numpy()).all()
    assert (g["molecule_id"].to_numpy() == q.loc[g["row_id"], "molecule_id"].to_numpy()).all()
    sq = bc_world["split"].queries
    v = gq[gq["molecule_id"].str.startswith("sv")]
    assert (v["row_id"].to_numpy() >= 5000).all() and (v["molecule_id"].to_numpy() == sq.loc[v["row_id"], "molecule_id"]
                                                         .to_numpy()).all()
    # спектр — из train.parquet (пики там от row_id), прекурсор = у запроса; nm — как te['nm'] ноутбука
    np.testing.assert_allclose([x[0] for x in gq["ms2_mzs"]], 50.0 + gq["row_id"].to_numpy() % 97)
    pmz = pd.concat([q["precursor_mz"], sq["precursor_mz"]])
    np.testing.assert_allclose(gq["precursor_mz"], pmz.loc[gq["row_id"]].to_numpy())
    pol = np.where(gq["adduct"].str.endswith("+"), 1.0, -1.0)
    np.testing.assert_allclose(gq["nm"], gq["precursor_mz"] - pol * 1.00727646688, atol=1e-6)
    assert json.loads((bdir / "gl_inputs.json").read_text())["spec_cols_missing"] == []


def test_bcsim_inputs_checks(bc_world):
    art, bdir = bc_world["art"], bc_world["bdir"]
    # окно не от этого кадра (кадр пересобран после bc-build) — ошибка, а не чужие SMILES
    p = art / "ltr" / "t" / "eval_sv_a.parquet"
    f = pd.read_parquet(p)
    f.iloc[::-1].reset_index(drop=True).to_parquet(p)
    with pytest.raises(ValueError, match="окно"):
        pb.build_inputs(art, "b1")
    f.to_parquet(p)
    # CASMI_DATA → кадр признаков ltr/<tag>/train.parquet (выход этапа короче пути к данным): ошибка сразу, а не
    # gl_queries без спектров и FAIL на GPU
    with pytest.raises(ValueError, match="нет колонок спектра"):
        pb.build_inputs(art, "b1", data_dir=art / "ltr" / "t")
    data = bc_world["data"] / "train.parquet"
    full = pd.read_parquet(data)
    # другой train.parquet: короче (row_id вне файла) или строки не те (прекурсор не совпадает с запросом)
    alt = bc_world["data"].parent / "alt"
    alt.mkdir()
    full.iloc[:3000].to_parquet(alt / "train.parquet", index=False)
    with pytest.raises(ValueError, match="вне 0..2999"):
        pb.build_inputs(art, "b1", data_dir=alt)
    full.assign(precursor_mz=full["precursor_mz"] + 0.01).to_parquet(alt / "train.parquet", index=False)
    with pytest.raises(ValueError, match="прекурсор не совпадают"):
        pb.build_inputs(art, "b1", data_dir=alt)
    # необязательных колонок нет — можно (список в gl_inputs.json)
    full.drop(columns=["base_peak_intensity", "collision_energy_orig_units"]).to_parquet(alt / "train.parquet",
                                                                                        index=False)
    info = pb.build_inputs(art, "b1", data_dir=alt)
    assert info["spec_cols_missing"] == ["base_peak_intensity", "collision_energy_orig_units"]
    # обучающие запросы без row_id (как у add-fp) — ошибка с подсказкой
    q = art / "ltr" / "t" / "train_queries.parquet"
    pd.read_parquet(q).drop(columns="row_id").to_parquet(q)
    with pytest.raises(FileNotFoundError, match="row_id"):
        pb.build_inputs(art, "b1")


def test_bccore_without_s0b_reproduces_queries(bc_world, tmp_path, monkeypatch):
    """Без S0b train_queries от add-fp (ссылка-вход без row_id) bc-build берёт как есть — тогда входы GL падают;
    QUERIES_UNLINK (команда bccore перед bc-build) снимает ссылку — bc-build воспроизводит популяции с row_id."""
    from casmi import validation
    art, bdir, q = bc_world["art"], bc_world["bdir"], bc_world["queries"]
    src = art / "ltr" / "t" / "train_queries.parquet"
    ro = tmp_path / "gen" / "ltr__t__train_queries.parquet"             # casmi-gen-data (только чтение)
    ro.parent.mkdir()
    q.reset_index(drop=True).to_parquet(ro)
    src.unlink()
    src.symlink_to(ro)
    for p in bdir.glob("train_queries.parquet"):
        p.unlink()
    assert not (art / "external" / "msg_spec_rows.parquet").exists()
    build(bc_world)
    assert json.loads((bdir / "meta.json").read_text())["train"]["queries_src"] == str(src)
    with pytest.raises(FileNotFoundError, match="row_id"):               # так bccore падал на последнем шаге
        pb.build_inputs(art, "b1")
    calls_ = []

    def reproduce(cache, keys, path, *a, **k):
        calls_.append(path)
        return {p: validation.Split(f"tr{p}", q[q["molecule_id"].str.startswith(f"tr{p}")], {}) for p in "EN"}

    monkeypatch.setattr(lcli, "load_env", lambda *a, **k: (None, None, None, None, None, None, None, set(), set()))
    monkeypatch.setattr(lcli.ltr, "training_queries", reproduce)
    pd.DataFrame({"metric_key": ["KX"], "inchikey14": ["KX"]}).to_parquet(art / "external" / "coconut.parquet")
    exec(pt.QUERIES_UNLINK, {})
    assert not src.exists() and not src.is_symlink() and ro.exists()
    build(bc_world)
    assert calls_ == [bc_world["data"] / "train.parquet"]                # данные соревнования (CASMI_DATA)
    meta = json.loads((bdir / "meta.json").read_text())
    assert meta["train"]["queries_src"] == "ltr.training_queries"
    assert "row_id" in pd.read_parquet(bdir / "train_queries.parquet").columns
    info = pb.build_inputs(art, "b1")
    assert info["n_pairs"]["train"] > 0 and info["build_id"] == meta["train"]["build_id"]


def kernel_input(root: pathlib.Path, bdir: pathlib.Path, tag: str) -> pathlib.Path:
    """/kaggle/input: выход bccore (art/bc/<tag>) и пакеты-заглушки ICEBERG/GLACIER."""
    inp = root / "input"
    pb.fake_packages(inp)
    shutil.copytree(bdir, inp / pb.BCCORE / "art" / "bc" / tag)
    return inp


def calls(inp: pathlib.Path) -> list[dict]:
    p = inp / "casmi26-glacier" / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_bcsim_end_to_end_into_bc_train_sim(bc_world, tmp_path):
    """inputs → два шарда кернела (заглушки GL) → merge → bc-train --kind sim на этих скорах."""
    art, bdir = bc_world["art"], bc_world["bdir"]
    pb.build_inputs(art, "b1")
    inp = kernel_input(tmp_path / "k", bdir, "b1")
    cands = pd.read_parquet(bdir / "gl_cands.parquet")
    (art / "bc" / "gl").mkdir(parents=True)
    for k in range(2):
        cfg = pb.kernel_config("b1", k, 2, preseed=False, device="cpu", chunk_pairs=40)
        rc, logs, res, d = pb.run_rendered(tmp_path / f"s{k}", cfg, inp)
        assert rc == 0 and res["verdict"] == "OK", logs[-3000:]
        assert len(d) == int(pb.shard_mask(cands, k, 2).sum()) and (d["status"] == "ok").all()
        assert set(d["build"]) == {json.loads((bdir / "meta.json").read_text())["train"]["build_id"]}
        assert len(res["chunks"]) > 1 and res["coverage"] == {s: 1.0 for s in sorted(set(d["set"]))}
        np.testing.assert_allclose(d["gl"], [pb.fake_gl_score(m, s) for m, s in zip(d["molecule_id"], d["cand_smiles"])])
        shutil.copy(tmp_path / f"s{k}" / "out" / "art" / "bc" / "gl" / f"gl_scores_{k}of2.parquet", art / "bc" / "gl")
    cl = calls(inp)
    assert all(c["extra_args"] == ["--any-rdkit"] and c["wheels"].endswith("casmi26-iceberg/wheels") for c in cl)
    assert sum(c["n"] for c in cl) == len(cands)                       # каждая пара — ровно один раз
    s = pb.merge_scores(art, "b1")
    g = pd.read_parquet(art / "bc" / "gl_scores.parquet")
    assert s["n_pairs"] == len(g) == len(cands) and s["coverage"]["train"] == 1.0
    assert not g.duplicated(["molecule_id", "cand_smiles"]).any()
    lcli.main(["bc-train", "--kind", "core", "--bc-tag", "b1", "--name", "BCC", "--no-prov", *TRAIN])
    lcli.main(["bc-train", "--kind", "sim", "--bc-tag", "b1", "--core", "BCC", "--gl",
               str(art / "bc" / "gl_scores.parquet"), "--name", "BCS", "--allow-msg-libs", "--block-dropout", "0", *TRAIN])
    m = bg.BCModel.load(art / "models" / "BCS.json")
    assert m.meta["bc"] == "sim" and m.meta["gl_cov_rows"] == 1.0 and m.meta["gl"].endswith("gl_scores.parquet")
    # этап bcsimeval: M2-lite на тех же слитых скорах — пары валидации шардов (inputs) ровно от окон bc-build и
    # покрывают все строки BC с [M+H]+; исходные модели не меняются, опора предохранителя — в новых *_l23
    before = {n: (art / "models" / f"{n}.json").read_bytes() for n in ("BCC", "BCS")}
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--sim", "BCS", "--gl", str(art / "bc" / "gl_scores.parquet"),
               "--splits", "sv", "--n-boot", "50"])
    res = json.loads((art / "results" / "bc_m2_BCS.json").read_text())
    va = g[g["set"] == "valid"]
    assert res["gl"]["n_valid_pairs"] == int(np.isfinite(va["gl"]).sum()) and res["build_id"] == s["build_id"]
    assert all(r["gl_cov_rows"] == 1.0 == r["gl_cov_win"] and r["n_gl_mol"] == 23 for r in res["scenarios"].values())
    assert all(c["status"] == "ok" and c["n_extra"] == 0 for c in res["gl"]["pairs_check"].values())
    assert set(res["cmp"]) == {"L2-GL", "L3-GL", "L3-L2", "GL-A4R", "L2raw-A4R", "L3raw-A4R"}
    assert res["m2_verdict"] in ("GO", "NO-GO", "INCOMPLETE")
    assert all((art / "models" / f"{n}.json").read_bytes() == b for n, b in before.items())
    m23 = bg.BCModel.load(art / "models" / f"BCS{lcli.L23_SUFFIX}.json")
    assert m23.meta["top1_rate_l23"] == pytest.approx(res["top1_rate_l23"]["L3"])
    assert sorted(f"models/{p.name}" for p in (art / "models").glob(f"*{lcli.L23_SUFFIX}.json")) == pt.BCM2_MODELS


# ---------------- кернел: кэш, частичный прогон, провал ----------------

def test_bcsim_cache_partial_and_resume(tmp_path):
    inp = tmp_path / "input"
    pb.fake_packages(inp)
    bdir = inp / pb.BCCORE / "art" / "bc" / "bc1"
    cands = pb.fake_bc(bdir)
    n0 = int(pb.shard_mask(cands, 0, 1).sum())
    cfg = pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu", chunk_pairs=4, max_chunks=2)
    rc, logs, res, d = pb.run_rendered(tmp_path / "r1", cfg, inp)
    assert rc == 0 and res["verdict"] == "PARTIAL" and res["stopped"].startswith("бюджет"), logs[-2000:]
    assert len(d) == n0 and (d["status"] == "todo").sum() > 0 and set(d["chunk"]) - {-1} == {0, 1}
    assert res["chunks"][0]["status"] and len(calls(inp)) == 2
    # продолжение: прошлый выход подключён (--cache-from) — считаются только недосчитанные пары
    shutil.copytree(tmp_path / "r1" / "out" / "art", inp / "casmi-train-bcsim0" / "art")
    first = calls(inp)
    assert d.set_index(["molecule_id", "cand_smiles"])["status"][("trE_000", "XCC")] == "none"   # первый чанк
    cfg2 = pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu", chunk_pairs=4)
    rc, logs, res, d2 = pb.run_rendered(tmp_path / "r2", cfg2, inp)
    assert rc == 0 and res["verdict"] == "OK", logs[-2000:]
    # заново — только todo и missing; ok и «вечный» None раннера — из кэша
    redo = ~d["status"].isin(["ok", "none"]).to_numpy()
    assert sum(c["n"] for c in calls(inp)[len(first):]) == int(redo.sum())
    assert (d2.loc[~redo, "src"] == "cache").all() and (d2.loc[redo, "src"] == "gl").all()
    assert res["cached_none"] == 1
    st = d2.set_index(["molecule_id", "cand_smiles"])["status"]
    assert st[("trE_000", "XCC")] == "none" and st[("trE_001", "MCC")] == "missing"
    # --retry-none: None из кэша не берётся
    rc, logs, res, d4 = pb.run_rendered(tmp_path / "r4", pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu",
                                                                          chunk_pairs=4, retry_none=True), inp)
    assert rc == 0 and res["cached_none"] == 0
    assert d4.set_index(["molecule_id", "cand_smiles"])["src"][("trE_000", "XCC")] == "gl"
    # спектры молекулы изменились — её кэш недействителен
    shutil.copytree(tmp_path / "r2" / "out" / "art", inp / "casmi-train-bcsimtrain" / "art")
    q = pd.read_parquet(bdir / "gl_queries.parquet")
    q.loc[q["molecule_id"] == "sv_00001", "precursor_mz"] += 0.5
    q.to_parquet(bdir / "gl_queries.parquet", index=False)
    before = calls(inp)
    rc, logs, res, d3 = pb.run_rendered(tmp_path / "r3", cfg2, inp)
    new = calls(inp)[len(before):]
    assert rc == 0 and {m for c in new for m in c["mids"]} >= {"sv_00001"}
    assert (d3.loc[d3["molecule_id"] == "sv_00001", "src"] == "gl").all()
    assert (d3.loc[(d3["molecule_id"] != "sv_00001") & (d3["status"] == "ok"), "src"] == "cache").all()


def test_bcsim_fail_verdict(tmp_path):
    inp = tmp_path / "input"
    pb.fake_packages(inp)
    (inp / "casmi26-glacier" / "gl_fuse.py").write_text("def run_gl(*a, **k):\n    return {}\n")   # раннер упал
    pb.fake_bc(inp / pb.BCCORE / "art" / "bc" / "bc1")
    rc, logs, res, d = pb.run_rendered(tmp_path / "r", pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu"), inp)
    assert rc == 0 and res["verdict"] == "FAIL" and (d["status"] == "missing").all()
    assert "BCSIM VERDICT: FAIL" in logs
    # нет входов bccore — FAIL с ошибкой, кернел не падает
    rc, logs, res, d = pb.run_rendered(tmp_path / "r2", pb.kernel_config("zz", 0, 1, preseed=False), inp)
    assert rc == 0 and res["verdict"] == "FAIL" and "gl_cands" in res["error"]


FLAKY_GL = r'''import json, os, zlib


def run_gl(pkg_dir, items, workdir='/tmp/gl_work', budget_s=0, **kw):
    """Падает на чанках с молекулой из BAD; на остальных — скор, кроме пропущенных (как бюджет внутри чанка)."""
    mids = [it['mid'] for it in items]
    with open(os.path.join(pkg_dir, 'calls.jsonl'), 'a') as f:
        f.write(json.dumps({'mids': mids, 'n': sum(len(it['cands']) for it in items)}) + '\n')
    if set(mids) & set(os.environ.get('BAD', '').split(',')):
        raise RuntimeError('патологическая молекула')
    skip = set(os.environ.get('SKIP', '').split(','))
    return {it['mid']: {s: (zlib.crc32((it['mid'] + '|' + s).encode()) % 1000) / 1000.0 for s in it['cands']}
            for it in items if it['mid'] not in skip}
'''


def test_bcsim_chunk_errors_and_missing(tmp_path, monkeypatch):
    """Упавший чанк не останавливает шард (его пары — todo, PARTIAL); подряд max_fail_chunks — стоп; все упали — FAIL;
    раннер не вернул заметную долю пар (missing > miss_tol) — PARTIAL, а не OK."""
    inp = tmp_path / "input"
    pb.fake_packages(inp)
    (inp / "casmi26-glacier" / "gl_fuse.py").write_text(FLAKY_GL)
    cands = pb.fake_bc(inp / pb.BCCORE / "art" / "bc" / "bc1")
    cfg = pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu", chunk_pairs=4)
    monkeypatch.setenv("BAD", "trE_004")                                 # второй чанк (фолд 0)
    rc, logs, res, d = pb.run_rendered(tmp_path / "r1", cfg, inp)
    assert rc == 0 and res["verdict"] == "PARTIAL", logs[-2000:]
    bad = [c for c in res["chunks"] if "error" in c]
    assert len(bad) == 1 and "патологическая" in bad[0]["error"] and len(res["chunks"]) == 8   # 6 обучения + 2 валидации
    assert (d.loc[d["molecule_id"] == "trE_004", "status"] == "todo").all()
    assert (d.loc[d["molecule_id"] != "trE_004", "status"] == "ok").all()
    # два чанка подряд с ошибкой — стоп; дальше не считается
    monkeypatch.setenv("BAD", "trE_004,trE_001")
    rc, logs, res, d = pb.run_rendered(tmp_path / "r2", pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu",
                                                                         chunk_pairs=4, max_fail_chunks=2), inp)
    assert rc == 0 and res["verdict"] == "PARTIAL" and "подряд" in res["stopped"], logs[-2000:]
    assert len(res["chunks"]) == 3 and (d["status"] == "todo").sum() > 8
    # падают все чанки — FAIL
    monkeypatch.setenv("BAD", ",".join(cands["molecule_id"].unique()))
    rc, logs, res, d = pb.run_rendered(tmp_path / "r3", cfg, inp)
    assert rc == 0 and res["verdict"] == "FAIL" and (d["status"] == "todo").all()
    # раннер пропустил молекулу (бюджет внутри чанка): 3 из 33 пар missing > 5% — PARTIAL; при miss_tol 0.2 — OK
    monkeypatch.setenv("BAD", "")
    monkeypatch.setenv("SKIP", "sv_00001")
    rc, logs, res, d = pb.run_rendered(tmp_path / "r4", cfg, inp)
    assert rc == 0 and res["verdict"] == "PARTIAL" and res["missing_new"] == 3, logs[-2000:]
    rc, logs, res, d = pb.run_rendered(tmp_path / "r5", pb.kernel_config("bc1", 0, 1, preseed=False, device="cpu",
                                                                         chunk_pairs=4, miss_tol=0.2), inp)
    assert rc == 0 and res["verdict"] == "OK" and res["attempted"]["valid"] < 1.0


# ---------------- merge ----------------

@pytest.fixture
def merged(tmp_path):
    """Шарды 0/1 из кернела на заглушках и дерево art с bc/bc1 (meta.train.build_id = b0)."""
    inp = tmp_path / "input"
    pb.fake_packages(inp)
    bsrc = inp / pb.BCCORE / "art" / "bc" / "bc1"
    pb.fake_bc(bsrc)
    art = tmp_path / "art"
    shutil.copytree(bsrc, art / "bc" / "bc1")
    (art / "bc" / "bc1" / "meta.json").write_text(json.dumps({"train": {"build_id": "b0"}}))
    (art / "bc" / "gl").mkdir()
    for k in range(2):
        rc, logs, res, d = pb.run_rendered(tmp_path / f"s{k}", pb.kernel_config("bc1", k, 2, preseed=False,
                                                                                device="cpu"), inp)
        assert rc == 0, logs[-2000:]
        d.to_parquet(art / "bc" / "gl" / f"gl_scores_{k}of2.parquet", index=False)
    return art


def test_merge_ok_and_symlinked_output(merged, tmp_path):
    ro = tmp_path / "ro.parquet"
    ro.write_text("старый выход прошлого этапа")
    (merged / "bc" / "gl_scores.parquet").symlink_to(ro)
    s = pb.merge_scores(merged, "bc1", min_cov=0.5)
    assert not (merged / "bc" / "gl_scores.parquet").is_symlink() and ro.read_text().startswith("старый")
    g = pd.read_parquet(merged / "bc" / "gl_scores.parquet")
    assert s["n_shards"] == 2 and len(g) == s["n_pairs"] and set(pb.OUT_COLS) <= set(g.columns)
    assert json.loads((merged / "bc" / "gl_scores.json").read_text())["coverage"] == s["coverage"]
    # покрытие — пары, обработанные раннером: «вечный» None (XCC) — обработан, missing (MCC) — нет; со скором — отдельно
    assert s["coverage"]["train"] == pytest.approx(23 / 24) and s["scored"]["train"] == pytest.approx(22 / 24)
    pb.merge_scores(merged, "bc1", min_cov=0.95)
    with pytest.raises(SystemExit):                                     # 23/24 < 0.97
        pb.merge_scores(merged, "bc1", min_cov=0.97)


def test_merge_rejects_bad_shards(merged):
    gl = merged / "bc" / "gl"
    s1 = gl / "gl_scores_1of2.parquet"
    d1 = pd.read_parquet(s1)
    s1.rename(gl / "x.parquet")
    with pytest.raises(ValueError, match=r"нет шардов \[1\]"):
        pb.merge_scores(merged, "bc1", 0.5)
    d1.assign(build="other").to_parquet(s1, index=False)
    with pytest.raises(ValueError, match="сборки bc"):
        pb.merge_scores(merged, "bc1", 0.5)
    d1.assign(qsig="0" * 16).to_parquet(s1, index=False)
    with pytest.raises(ValueError, match="спектры"):
        pb.merge_scores(merged, "bc1", 0.5)
    d1.iloc[1:].to_parquet(s1, index=False)
    with pytest.raises(ValueError, match="пары шарда"):
        pb.merge_scores(merged, "bc1", 0.5)
    d1.to_parquet(s1, index=False)
    d1.to_parquet(gl / "gl_scores_0of3.parquet", index=False)
    with pytest.raises(ValueError, match="разной нарезки"):
        pb.merge_scores(merged, "bc1", 0.5)


def test_selftest():
    pb.selftest()
