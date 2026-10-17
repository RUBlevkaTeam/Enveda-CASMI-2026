"""BlockGate+ CLI (scripts/ltr.py bc-build / bc-train / bc-eval, build-eval --modes bb), чистый режим bb
(casmi.validation), второй этап и переходы классов scripts/error_decomp.py — на игрушечных артефактах во временной
папке (данных соревнования локально нет)."""
import json
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import error_decomp as ed  # noqa: E402
import ltr as lcli  # noqa: E402  scripts/ltr.py

from casmi import blockgate as bg  # noqa: E402
from casmi import tracking  # noqa: E402
from casmi import features, fragments, io, validation  # noqa: E402
from casmi import ltr as cltr  # noqa: E402
from casmi.adducts import PROTON, formula_mass  # noqa: E402
from test_validation import build_world  # noqa: E402

FORMS = {0: ["CCCO", "CC(C)O", "CCOC"], 1: ["CCO", "COC"],
         2: ["CCCCO", "CC(C)CO", "CCOCC", "CC(C)(C)O", "CCC(C)O", "CCCOC", "COC(C)C"]}
A4R_FEATS = ["x1"]          # «A4R» не видит фрагментацию — её добавляет BC (признаки d_frag_*, D)


class FixedP(bg.BCModel):
    """Модель-заглушка: p по «молекула/SMILES» кандидата (по умолчанию 0)."""

    def __init__(self, p: dict, delta=0.1, tau=0.3):
        super().__init__("fixed", [], meta={"delta": delta, "tau": tau})
        self.p = p

    def predict(self, rows):
        return (rows["molecule_id"].astype(str) + "/" + rows["cand_smiles"]).map(self.p).fillna(0.0).to_numpy(float)


# ---------------- игрушечный мир ----------------

def spectrum(smiles: str, adduct: str, rng) -> dict:
    pol = -1 if adduct.endswith("-") else 1
    pmz = formula_mass("C4H10O") + pol * PROTON
    fm = fragments.fragment_masses(smiles)[0]
    mz = np.r_[fm[:4] + pol * PROTON, rng.uniform(20, 60, 3)]
    mz = mz[mz < pmz - 1]
    return {io.C_ADDUCT: adduct, io.C_PMZ: pmz, io.C_MZ: mz, io.C_INT: rng.random(len(mz)) + 0.1}


def queries(mols: dict, lib_of, rng, nomh=()) -> pd.DataFrame:
    """Запросы как у validation.Split: молекула → (ключ, SMILES ответа); один спектр на молекулу."""
    out = []
    for i, (m, (key, smi)) in enumerate(mols.items()):
        add = "[M-H]-" if m in nomh else "[M+H]+"
        out.append({io.C_MOL: m, "metric_key": key, io.C_LIB: lib_of(m), io.C_CE: "40", io.C_ION: "x",
                    io.C_INSTR: "timsTOF", **spectrum(smi, add, rng)})
    return pd.DataFrame(out, index=pd.Index(1000 + np.arange(len(out)), name="row_id"))


def cand_frame(mols: dict, modes_of, rng) -> pd.DataFrame:
    """Кадр признаков как после featurize + fp + frag + prior: 12 кандидатов трёх формул, ответ — в блоке C4H10O."""
    rows = []
    for m, (key, ans) in mols.items():
        for md in modes_of(m):
            for fm, smis in FORMS.items():
                for s in smis:
                    lab = int(fm == 2 and s == ans)
                    rows.append({"molecule_id": m, "_mode": md, "_form": fm, "cand_smiles": s,
                                 "cand_key": key if lab else f"S:{s}", "label": lab})
    f = pd.DataFrame(rows)
    n = len(f)
    lab = f["label"].to_numpy()
    for c in bg.DELTA_SRC + bg.FRANK_SRC + ["q_nspec", "q_frac_neg", "q_mass", "q_ncand", "np_likeness"]:
        f[c] = rng.random(n)
    f["x1"] = lab + rng.normal(0, 0.8, n)
    f["fp_cos"] = 0.3 * lab + rng.random(n)
    f["frag_int"] = 1.5 * lab + rng.random(n) * 0.5           # сигнал изомера, которого нет в скоре A4R
    f["frag_w"] = 1.0 * lab + rng.random(n) * 0.5
    f["cos_max"] = rng.random(n) * 0.8
    f.loc[rng.random(n) < 0.2, ["cos_max", "cos_mean", "ent_max", "nl_max"]] = np.nan
    f["cos_max_frank"] = f.groupby(["molecule_id", "_mode", "_form"])["cos_max"].rank(ascending=False, method="min")
    for c in ("has_train", "in_coconut", "is_lit", "pubchem_only"):
        f[c] = (rng.random(n) < 0.5).astype(np.int8)
    f["n_spec"] = rng.integers(0, 5, n)
    f["pmid_log"] = np.where(rng.random(n) < 0.5, 0.0, rng.random(n) * 3)
    f["co_named"] = np.where(rng.random(n) < 0.5, np.nan, (rng.random(n) < 0.5).astype(float))
    return f


@pytest.fixture
def world(tmp_path, monkeypatch):
    """artifacts: ltr/t/train.parquet (+ train_queries), модель A4R (4 бустера, бустер i — valid_fold i % 4), сплит sv
    с eval_sv_{a,c} и eval_sv_bb (ltr/tbb), structures, msg_keys, веса CALIB."""
    art = tmp_path / "art"
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    rng = np.random.default_rng(0)
    smis = FORMS[2]
    tr = {f"tr{p}_{i:03d}": (f"K{p}{i:03d}", smis[int(rng.integers(len(smis)))]) for p in "EN" for i in range(30)}
    q = queries(tr, lambda m: "enveda-180" if m.startswith("trE") else "gnps", rng, nomh={"trN_000", "trN_001"})
    f = cand_frame(tr, lambda m: ("a",) if m.startswith("trE") else ("a", "c"), rng)
    f["_pop"] = np.where(f["molecule_id"].str.startswith("trE"), "E", "N")
    f["_qid"] = f["molecule_id"] + "|" + f["_mode"]
    f["_fold"] = f["molecule_id"].map({m: zlib.crc32(k.encode()) % 4 for m, (k, _) in tr.items()})
    assert set(f["_fold"]) == {0, 1, 2, 3}
    (art / "ltr" / "t").mkdir(parents=True)
    models = cltr.train_ensemble(f, A4R_FEATS, {"min_data_in_leaf": 3, "num_leaves": 4, "num_threads": 1},
                                 seeds=(0,), verbose=False)
    (art / "models").mkdir()
    files = []
    for i, m in enumerate(models):
        m.save_model(str(art / "models" / f"A4R__{i}.txt"))
        files.append(f"A4R__{i}.txt")
    (art / "models" / "A4R.json").write_text(json.dumps({"features": A4R_FEATS, "files": files, "tag": "t"}))
    f.to_parquet(art / "ltr" / "t" / "train.parquet", row_group_size=200)
    q.reset_index(drop=True).to_parquet(art / "ltr" / "t" / "train_queries.parquet")   # как в add-fp: без row_id
    sv = {f"sv_{i:05d}": (f"V{i:03d}", smis[int(rng.integers(len(smis)))]) for i in range(24)}
    qs = queries(sv, lambda m: "gnps", rng, nomh={"sv_00000"})
    sp = validation.Split("sv", qs, {m: s for m, (_, s) in sv.items()})
    sp.save(art / "splits")
    for mode, tag in (("a", "t"), ("c", "t"), ("bb", "tbb")):
        e = cand_frame(sv, lambda m: (mode,), np.random.default_rng(ord(mode[-1]))).drop(columns="_mode")
        (art / "ltr" / tag).mkdir(parents=True, exist_ok=True)
        e.to_parquet(art / "ltr" / tag / f"eval_sv_{mode}.parquet")
    keys = [k for k, _ in tr.values()] + [k for k, _ in sv.values()]
    pd.DataFrame({"metric_key": keys, "inchikey14": keys}).to_parquet(art / "structures.parquet")
    (art / "external").mkdir()
    pd.DataFrame({"key": ["KN000", "KE000", "V001"]}).to_parquet(art / "external" / "msg_keys.parquet")
    (art / "results").mkdir()
    (art / "results" / "lb_calibration_weights.json").write_text(json.dumps({"sv_a": 0.6, "sv_c": 0.4}))
    return {"art": art, "train": f, "queries": q, "split": sp, "models": models}


def build(world, *extra):
    lcli.main(["bc-build", "--tag", "t", "--base", "A4R", "--out-tag", "b1", "--splits", "sv", "--bb-tag", "tbb",
               "--jobs", "1", *extra])
    return world["art"] / "bc" / "b1"


TRAIN = ["--seeds", "0", "1", "--rounds", "30", "--threads", "1",
         "--params", json.dumps({"min_data_in_leaf": 5, "num_leaves": 4, "learning_rate": 0.1})]


# ---------------- bc-build / bc-train / bc-eval ----------------

class RecRun:
    """casmi.tracking.Run-запись (W&B в тестах)."""
    def __init__(self, project, name, config, group=None, tags=None):
        self.project, self.name, self.config, self.group, self.tags = project, name, config, group, tags
        self.summ, self.finished = {}, False

    def summary(self, m):
        self.summ.update(m)

    def finish(self):
        self.finished = True


def test_bc_pipeline_end_to_end(world, capsys, monkeypatch):
    art, f = world["art"], world["train"]
    runs = []   # W&B (casmi.tracking): итоги bc-train / bc-eval в группе blockgate
    monkeypatch.setattr(tracking, "init", lambda *a, **k: runs.append(RecRun(*a, **k)) or runs[-1])
    bdir = build(world)
    meta = json.loads((bdir / "meta.json").read_text())
    assert meta["bg_version"] == bg.BG_VERSION and meta["train"]["queries_src"].endswith("train_queries.parquet")
    assert {(e["split"], e["mode"]) for e in meta["eval_sets"]} == {("sv", "a"), ("sv", "c"), ("sv", "bb")}
    assert meta["train"]["splits"] == {"sv": 24} and meta["train"]["msg_in_spec"] == "libs"    # без S0b
    build_id = meta["train"]["build_id"]
    bbm = pd.read_parquet(bdir / "eval_sv_bb_mol.parquet")
    assert set(bbm["bb_sig_unique"].unique()) <= {0, 1}
    assert next(e for e in meta["eval_sets"] if e["mode"] == "bb")["bb_sig_share"] is not None
    rows = pd.read_parquet(bdir / "train_rows.parquet")
    win = pd.read_parquet(bdir / "train_win.parquet")
    qtab = pd.read_parquet(bdir / "train_qtab.parquet").set_index("_q")
    assert set(bg.CORE_FEATURES + bg.NANBLIND_FEATURES + bg.PROV_ONLY_FEATURES) <= set(rows.columns)
    assert (rows["_bg_version"] == bg.BG_VERSION).all() and len(qtab) == f["_qid"].nunique()
    # s1 — OOF по правилу add-frag: строка фолда k — среднее бустеров i % 4 == k
    ms = world["models"]
    s1 = np.zeros(len(f))
    for k in range(4):
        r = (f["_fold"] == k).to_numpy()
        s1[r] = cltr.predict_ensemble([m for i, m in enumerate(ms) if i % 4 == k], f[r], A4R_FEATS)
    np.testing.assert_allclose(rows["_s"].to_numpy(), s1[rows["_frow"].to_numpy()], atol=1e-12)
    assert (f["label"].to_numpy()[rows["_frow"]] == rows["label"].to_numpy()).all()
    assert (f["_qid"].to_numpy()[rows["_frow"]] == rows["_q"].to_numpy()).all()
    # блоки §2.1: лидер на местах 1–10, члены — топ-12, ≥ 2 члена, cos_max лидера < 0.9
    assert rows["blk_lead_rank"].max() <= bg.LEAD_MAX and rows["r_blk"].max() <= bg.MEMBERS
    assert (rows.groupby("_blk").size() >= 2).all()
    # веса: вес запроса (смесь LB) / число блоков запроса; страты MSG
    nb = rows.groupby("_q")["_blk"].transform("nunique")
    np.testing.assert_allclose(rows["w_mix"] * nb, rows["_q"].map(qtab["qw_mix"]))
    assert qtab.loc["trN_000|a", "_msg"] == "IN-SPEC" and qtab.loc["trE_000|a", "_msg"] == "IN-STRUCT"
    assert qtab.loc["trN_005|c", "_msg"] == "OUT" and qtab.loc["trN_000|a", "w_msg"] == 0
    assert qtab.loc["trE_000|a", "w_msg"] == 0.25
    assert qtab.loc["trN_000|a", "has_mh"] == 0 and qtab.loc["trN_005|a", "has_mh"] == 1
    # валидация: rr0 = ltr.evaluate_scores ансамбля A4R
    e = pd.read_parquet(art / "ltr" / "t" / "eval_sv_a.parquet")
    mol = pd.read_parquet(bdir / "eval_sv_a_mol.parquet").set_index("molecule_id")
    ref = pd.Series(cltr.evaluate_scores(e, cltr.predict_ensemble(ms, e, A4R_FEATS), world["split"].answers))
    np.testing.assert_allclose(mol["rr0"].to_numpy(), ref.reindex(mol.index).to_numpy())
    assert mol.loc["sv_00000", "nomh"] and mol.loc["sv_00001", "msg"] == "IN-SPEC"

    lcli.main(["bc-train", "--kind", "core", "--bc-tag", "b1", "--name", "BCC", *TRAIN])
    m = bg.BCModel.load(art / "models" / "BCC.json")
    assert m.meta["delta"] in bg.DELTA_GRID and m.meta["tau"] in bg.TAU_GRID
    assert m.meta["features_set"] in ("core", "nanblind") and m.meta["rho_e"] in ("mix", "e")
    assert len(m.meta["candidates"]) == 4 and len(m.meta["seed_gains"]) == 2 and m.meta["bc_tag"] == "b1"
    if m.kind == "lgb":
        assert len(m.boosters) == 8 and m.meta["booster_folds"] == [0, 1, 2, 3] * 2
    prov = bg.BCModel.load(art / "models" / "BCC_prov.json")
    assert prov.features == bg.PROV_ONLY_FEATURES and prov.meta["bc"] == "prov"
    oof = pd.read_parquet(bdir / "oof_BCC.parquet")
    assert len(oof) == len(rows) and oof["p"].between(0, 1).all()
    assert m.meta["build_id"] == build_id and set(oof["_build"]) == {build_id}
    assert (oof["_frow"].to_numpy() == rows["_frow"].to_numpy()).all()
    # выбранная точка воспроизводится по сохранённому кросс-фитному OOF (эмуляция L1 с откатом ничьих)
    tab = pd.DataFrame(m.meta["thresholds"])
    p_cf = pd.Series(oof["p_cf"].to_numpy(), index=oof["_row"].to_numpy())
    d, t, _ = lcli.select_thresholds_l1(win, p_cf, qtab["qw_mix"])
    assert (d, t) == (m.meta["delta"], m.meta["tau"]) and len(tab) == len(bg.DELTA_GRID) * len(bg.TAU_GRID)
    assert "tie_rollback" in tab.columns and "tie_rollback" in m.meta["oof"]
    r = runs[-1]   # ключи как у scripts/wandb_backfill.py (bc_specs): oof/<вариант>/<k>, selected — выбранная точка
    assert (r.name, r.group, r.finished, r.config["kind"]) == ("BCC_train", "blockgate", True, "core")
    assert (r.summ["delta"], r.summ["tau"]) == (m.meta["delta"], m.meta["tau"]) and r.summ["model_kind"] == m.kind
    assert r.summ["oof/selected/gain"] == m.meta["oof"]["gain"] and r.summ["oof/prov/gain"] == m.meta["prov"]["gain"]
    assert all(r.summ[f"oof/{c['name']}/gain"] == c["gain"] for c in m.meta["candidates"])
    assert not any(k.startswith(("thresholds", "booster_folds")) for k in r.summ)

    gl = rows.loc[rows["has_mh"] == 1, ["molecule_id", "cand_smiles", "label"]].drop_duplicates(["molecule_id", "cand_smiles"])
    gl = gl.assign(gl=gl["label"] + np.random.default_rng(1).normal(0, 0.5, len(gl))).drop(columns="label")
    gl.to_parquet(art / "gl_scores.parquet")
    sim = ["bc-train", "--kind", "sim", "--bc-tag", "b1", "--core", "BCC", "--gl", str(art / "gl_scores.parquet"),
           "--name", "BCS", *TRAIN]
    with pytest.raises(ValueError, match="S0b"):           # IN-SPEC по библиотекам — только с явным флагом
        lcli.main(sim)
    # OOF BC-core присоединяется по _frow, а не по позиции подкадра: перемешанный OOF с испорченным _row — тот же p
    shuf = oof.sample(frac=1.0, random_state=0).assign(_row=lambda d: d["_row"] + 10_000)
    np.testing.assert_array_equal(lcli.core_oof_map(rows, shuf, "p"), oof["p"].to_numpy())
    with pytest.raises(ValueError, match="_frow"):
        lcli.core_oof_map(rows, oof.drop(columns="_frow"), "p")
    shuf.to_parquet(bdir / "oof_BCC.parquet")
    lcli.main(sim + ["--allow-msg-libs"])
    s = bg.BCModel.load(art / "models" / "BCS.json")
    assert s.features == bg.SIM_FEATURES and s.meta["bc"] == "sim" and s.meta["core"] == "BCC"
    assert s.meta["msg_w"]["IN-SPEC"] == 0 and s.meta["msg_w"]["IN-STRUCT"] == 0.25
    assert s.meta["msg_in_spec"] == "libs" and s.meta["build_id"] == build_id
    oof_s = pd.read_parquet(bdir / "oof_BCS.parquet")
    assert "trN_000|a" not in set(oof_s["_q"]) and set(oof_s["_build"]) == {build_id}   # без [M+H]+ — не в BC-sim
    oof.to_parquet(bdir / "oof_BCC.parquet")

    capsys.readouterr()
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--splits", "sv", "--n-boot", "200"])
    txt = capsys.readouterr().out
    assert "M1: INCOMPLETE" in txt and "Переходы классов" in txt and "нет данных:" in txt
    res = json.loads((art / "results" / "bc_eval_BCC.json").read_text())
    assert set(res["scenarios"]) == {"sv_a", "sv_c", "sv_bb"} and res["n_valid_configs"] == 1
    for k, r in res["scenarios"].items():
        assert r["fix"] == r["transitions"]["fix"] and r["brk"] == r["transitions"]["brk"]
        assert r["transitions"]["fix_all"] == r["fix"] and r["transitions"]["brk_all"] == r["brk"]   # гейт — внутри блока
        assert r["mrr1"] - r["mrr0"] == pytest.approx(r["transitions"]["d_mrr"], abs=1e-12)
        assert r["tie_rollback"] >= 0 and r["top1_gate_rate"] >= r["top1_rate"]
    assert set(res["criteria"]) >= {"calib_delta>=+0.002", "no_annot>=0", "enveda_bb>=-0.002", "flip_precision>=0.67"}
    assert res["strata"]["all_ac"]["n"] == 48 and res["prov_test"]["iso_bb"]["n_blk"] > 0
    assert m.meta["oof"]["gain"] > 0 and res["flip"]["fix"] > 0 and res["calib"]["delta"] > 0   # гейт работает
    assert sum(r["transitions"]["changed"] for r in res["scenarios"].values()) > 0
    # вердикт: сплиты не те, что в §2.3, один набор весов — INCOMPLETE, а не GO
    assert res["m1_go"] is None and res["m1_verdict"] in ("INCOMPLETE", "NO-GO")
    if res["m1_verdict"] == "INCOMPLETE":
        assert {"every_split_mode>=-0.005", "all_weight_sets>=0", "npx_a,pcl_a,mode_a>=-0.003"} <= set(res["missing"])
    assert res["bb"]["key"] == "sv_bb" and res["bb"]["used"] == "clean" and res["prov_test"]["bb_subset"] == "clean"
    assert res["no_annot_n"]["pooled"] == int(pd.concat(
        [pd.read_parquet(bdir / f"eval_sv_{x}_mol.parquet") for x in "ac"]).query("no_annot")["molecule_id"].nunique())
    m2 = bg.BCModel.load(art / "models" / "BCC.json")
    assert m2.meta["top1_rate_valid"] == pytest.approx(res["top1_rate_valid"])
    r = runs[-1]
    assert (r.name, r.group, r.finished) == ("BCC_eval", "blockgate", True) and r.summ["m1_verdict"] == res["m1_verdict"]
    sa = res["scenarios"]["sv_a"]
    assert (r.summ["m1/sv_a/delta"], r.summ["m1/sv_a/ci_lo"], r.summ["m1/sv_a/ci_hi"]) == (sa["delta"], *sa["ci"])
    assert r.summ["calib/delta"] == res["calib"]["delta"] and r.summ["calib/ci_lo"] == res["calib"]["ci"][0]
    assert r.summ["flip/fix"] == res["flip"]["fix"] and r.summ["eval_delta"] == res["delta"]
    assert {f"criteria/{k}" for k, v in res["criteria"].items() if v is not None} <= set(r.summ)
    assert [x.name for x in runs[:2]] == ["BCC_train", "BCS_train"] and runs[1].summ["n_queries"] > 0

    # входы прошлого этапа Kaggle — символические ссылки в read-only /kaggle/input: запись снимает ссылку
    ro = world["art"].parent / "ro"
    ro.mkdir()
    for p in (art / "models" / "BCC.json", art / "results" / lcli.BC_LEDGER, bdir / "meta.json"):
        tgt = ro / p.name
        tgt.write_bytes(p.read_bytes())
        tgt.chmod(0o444)
        p.unlink()
        p.symlink_to(tgt)
    before = (ro / "BCC.json").read_bytes()
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--splits", "sv", "--n-boot", "50"])
    assert json.loads((art / "results" / "bc_eval_BCC.json").read_text())["n_valid_configs"] == 1   # та же модель
    lcli.main(["bc-build", "--tag", "t", "--base", "A4R", "--out-tag", "b1", "--splits", "sv", "--skip-train",
               "--jobs", "1"])
    led = art / "results" / lcli.BC_LEDGER
    assert led.is_symlink()                                     # та же конфигурация — журнал не переписывается
    assert lcli._ledger(art, "BCC_prov", art / "models" / "BCC_prov.json") == 2   # новая — пишется мимо ссылки
    for p in (art / "models" / "BCC.json", led, bdir / "meta.json"):
        assert p.exists() and not p.is_symlink()
    assert (ro / "BCC.json").read_bytes() == before and len(json.loads((ro / lcli.BC_LEDGER).read_text())) == 1
    assert json.loads((bdir / "meta.json").read_text())["train"]["build_id"] == build_id   # обучение не пересобрано

    # подпись сборки: модель от другой сборки строк не принимается
    bad = json.loads((art / "models" / "BCC.json").read_text())
    bad["meta"]["build_id"] = "0" * 16
    (art / "models" / "BCCx.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="переобучить"):
        lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCCx", "--splits", "sv", "--n-boot", "50"])
    (bdir / "oof_BCCx.parquet").write_bytes((bdir / "oof_BCC.parquet").read_bytes())
    with pytest.raises(ValueError, match="переобучить"):
        lcli.main(sim[:6] + ["BCCx"] + sim[7:] + ["--allow-msg-libs"])

    # второй этап error_decomp (путь ноутбука apply_ours на кадре eval) = эмуляция bc-eval (строки bc-build);
    # сдвиг пиков E — по meta модели (auto)
    ed.main(["--name", "A4R", "--tag", "t", "--splits", "sv", "--modes", "a", "c", "--bc", "BCC"])
    dec = json.loads((art / "results" / "error_decomp_A4R.json").read_text())
    assert dec["second_stage"]["e_shift"] is bool(meta["train"]["e_shift"])
    for mode in ("a", "c"):
        t2 = dec["second_stage"]["splits"]["sv"][mode]
        r = res["scenarios"][f"sv_{mode}"]
        assert (t2["fix"], t2["brk"]) == (r["fix"], r["brk"]) and t2["mrr1"] == pytest.approx(r["mrr1"], abs=1e-12)


# ---------------- bc-eval --sim (M2-lite: L2 / L3 на окнах валидации) ----------------

def gl_valid_pairs(art, bdir, modes=(("a", "t"), ("c", "t"), ("bb", "tbb"))) -> pd.DataFrame:
    """Пары GL валидации, как prepare_kaggle_bcsim.build_inputs: строки окна групп формулы ≥ 2 у молекул с [M+H]+,
    SMILES — из кадра признаков, пары общие для режимов (modes — через запятую); label — метка строки."""
    va = []
    for mode, tag in modes:
        w = pd.read_parquet(bdir / f"eval_sv_{mode}_win.parquet")
        mol = pd.read_parquet(bdir / f"eval_sv_{mode}_mol.parquet")
        f = pd.read_parquet(art / "ltr" / tag / f"eval_sv_{mode}.parquet")
        w = w[(w["blk_size"] >= 2) & w["molecule_id"].isin(set(mol.loc[mol["has_mh"] == 1, "molecule_id"]))]
        va.append(pd.DataFrame({"molecule_id": w["molecule_id"].to_numpy(),
                                "cand_smiles": f["cand_smiles"].to_numpy()[w["_row"].to_numpy()],
                                "label": w["label"].to_numpy(), "mode": mode}))
    va = pd.concat(va, ignore_index=True)
    return (va.groupby(["molecule_id", "cand_smiles"], sort=False)
            .agg(label=("label", "first"), modes=("mode", lambda x: ",".join(sorted(set(x))))).reset_index()
            .assign(set="valid", split="sv"))


def fake_gl(art, bdir, noise: float = 0.1, seed: int = 1, build_id: str | None = None):
    """bc/gl_scores.parquet как у prepare_kaggle_bcsim.py merge: пары обучения (члены BC запросов с [M+H]+) и
    валидации (gl_valid_pairs), скор GL = метка + шум."""
    rows = pd.read_parquet(bdir / "train_rows.parquet")
    tr = (rows.loc[rows["has_mh"] == 1, ["molecule_id", "cand_smiles", "label"]]
          .drop_duplicates(["molecule_id", "cand_smiles"]).assign(set="train", split="train", modes=""))
    g = pd.concat([tr, gl_valid_pairs(art, bdir)], ignore_index=True)
    assert not g.duplicated(["molecule_id", "cand_smiles"]).any()
    g["gl"] = g["label"] + np.random.default_rng(seed).normal(0, noise, len(g))
    if build_id is not None:
        g["build"] = build_id
    p = art / "bc" / "gl_scores.parquet"
    g.drop(columns="label").to_parquet(p, index=False)
    return p


class GapSim(bg.BCModel):
    """BC-sim-заглушка: p = 0.5 + отрыв GL от лидера блока (лидер — 0.5, ответ при GL = метке — 1.0)."""

    def __init__(self, delta=0.1, tau=0.3):
        super().__init__("stub", [], meta={"delta": delta, "tau": tau, "bc": "sim"})

    def predict(self, rows):
        return np.clip(0.5 + rows["gl_gap"].fillna(0.0).to_numpy(float), 0.0, 1.0)


def _z(x):
    x = np.asarray(x, float)
    if len(x) < 2 or not np.std(x, ddof=1) > 0:
        return np.zeros(len(x))
    return (x - x.mean()) / np.std(x, ddof=1)


def covered_expect(win, glw, lam=1.0):
    """Независимая перестановка covered-only (§8a): в группе формулы окна с ≥ 2 покрытыми членами скор = z(_s) по всем
    членам группы + lam · z(GL) по покрытым; покрытые — по убыванию между своими слотами, непокрытые на месте.
    → {молекула: порядок окна} (только изменённые), {молекула: метки в новом порядке}."""
    orders, labs = {}, {}
    for q, ix in win.groupby("_q", sort=False).indices.items():
        ix = np.sort(ix)
        s, forms, g = win["_s"].to_numpy()[ix], win["_form"].to_numpy()[ix], glw[ix]
        o = list(range(len(ix)))
        for fm in pd.unique(forms):
            mem = np.flatnonzero(forms == fm)
            cov = [i for i in mem if np.isfinite(g[i])]
            if len(cov) < 2:
                continue
            zs = dict(zip(mem, _z(s[mem])))
            zg = dict(zip(cov, _z(g[cov])))
            ranked = sorted(cov, key=lambda i: (-(zs[i] + lam * zg[i]), i))
            for slot, src in zip(cov, ranked):
                o[slot] = src
        if o != list(range(len(o))):
            orders[str(q)] = o
        labs[q] = win["label"].to_numpy()[ix][o]
    return orders, labs


def _rr(lab, k=25):
    r = np.flatnonzero(np.asarray(lab)[:k] > 0)
    return 1.0 / (r[0] + 1) if len(r) else 0.0


def test_m2_scenario_gate_semantics(world):
    """M2-lite на окне bc-build (путь ноутбука blockgate.predict). GL = метка у строк окна групп ≥ 2 (молекулы с
    [M+H]+): окно GL — независимая перестановка covered-only (ответ первым в своей группе); BC-core-заглушка (p = 0) —
    L2 = окно GL, L2raw = A4R; BC-sim по GL на окне A4R (L3raw) поднимает ответ на слот лидера, если ответ — член BC на
    местах 2–5 блока одной из двух первых формул окна; на окне GL ответ уже лидер — L3 = GL; молекулы без GL — как в
    L2. Окно не от кадра признаков — ошибка."""
    art = world["art"]
    bdir = build(world, "--skip-train")
    rows, win, mol = (pd.read_parquet(bdir / f"eval_sv_c_{x}.parquet") for x in ("rows", "win", "mol"))
    f = pd.read_parquet(art / "ltr" / "t" / "eval_sv_c.parquet")
    smi = lcli.m2_window_smiles(f, win, rows, "sv_c")
    np.testing.assert_array_equal(smi, f["cand_smiles"].to_numpy()[win["_row"]])
    va = gl_valid_pairs(art, bdir, (("c", "t"),))
    glv = {(m, s): float(y) for m, s, y in zip(va["molecule_id"], va["cand_smiles"], va["label"])}
    r = lcli.m2_scenario(rows, win, mol, FixedP({}), GapSim(), glv, smi, ed, n_boot=50)
    rr0 = mol.set_index("molecule_id")["rr0"]
    pd.testing.assert_series_equal(r["rr"]["A4R"], rr0, check_names=False)
    # окно GL: независимая перестановка covered-only
    glw = np.array([glv.get((m, s), np.nan) for m, s in zip(win["molecule_id"], smi)])
    o_gl, labs = covered_expect(win, glw)
    exp_gl = rr0.copy()
    for q, lab in labs.items():
        exp_gl[q] = _rr(lab)
    assert (exp_gl > rr0).sum() >= 3 and (exp_gl < rr0).sum() == 0               # GL = метка: только починки
    pd.testing.assert_series_equal(r["rr"]["GL"], exp_gl, check_names=False)
    assert r["top1"]["GL"] == sum(o[0] != 0 for o in o_gl.values()) and r["diag"]["n_gl_reordered"] == len(o_gl)
    pd.testing.assert_series_equal(r["rr"]["L2"], exp_gl, check_names=False)     # p = 0: гейт ничего не меняет
    pd.testing.assert_series_equal(r["rr"]["L2raw"], rr0, check_names=False)
    exp = rr0.copy()
    for q, g in win.sort_values(["_q", "_wrank"]).groupby("_q"):
        first2 = list(dict.fromkeys(g["_form"]))[:2]
        a = g[g["label"] == 1]
        if q == "sv_00000" or not len(a) or a["_form"].iloc[0] not in first2:
            continue
        a = a.iloc[0]
        if a["_sel"] and 2 <= a["r_blk"] <= 5:
            lead = g[(g["_bk"] == a["_bk"]) & (g["r_blk"] == 1)]["_wrank"].iloc[0]
            exp[q] = 1.0 / lead if lead <= 25 else 0.0
    assert (exp > rr0).sum() >= 3                                       # мир даёт починки
    pd.testing.assert_series_equal(r["rr"]["L3raw"], exp, check_names=False)
    pd.testing.assert_series_equal(r["rr"]["L3"], exp_gl, check_names=False)     # ответ уже лидер своего блока
    has = dict(zip(mol["molecule_id"], r["has_gl"]))
    assert not has["sv_00000"] and sum(has.values()) == len(mol) - 1
    assert r["src"]["L3"]["sv_00001"] == "sim" and r["src"]["L3"]["sv_00000"] == "core"
    assert r["top1"]["L2"] == r["top1"]["L3"] == 0 and r["top1"]["L3raw"] == int(((exp == 1) & (rr0 < 1)).sum())
    assert r["audit"]["L3raw"]["bc_changed"] >= r["top1"]["L3raw"] and r["audit"]["L3raw"]["bc_error"] == 0
    assert (r["msg"] == mol.set_index("molecule_id")["msg"]).all()
    # переходы: место каждой строки окна после гейта воспроизводит rr
    tr = ed.transitions(r["dec"]["A4R"], r["dec"]["L3raw"])
    assert tr["d_mrr"] == pytest.approx((exp - rr0).mean(), abs=1e-12) and tr["brk"] == 0
    tr = ed.transitions(r["dec"]["GL"], r["dec"]["L3"])
    assert tr["changed"] == 0 and tr["d_mrr"] == 0
    assert r["diag"]["n_gl_mol"] == len(mol) - 1 and r["diag"]["gl_cov_rows"] == 1.0 == r["diag"]["gl_cov_win"]
    assert r["diag"]["iso_sim"]["iso_mrr"] == pytest.approx(1.0)        # GL = метка: ответ первый в каждом блоке
    # порог δ выше любого отрыва — L3 = окно GL, L3raw = A4R
    r2 = lcli.m2_scenario(rows, win, mol, FixedP({}), GapSim(delta=0.6), glv, smi, ed, n_boot=50)
    pd.testing.assert_series_equal(r2["rr"]["L3raw"], rr0, check_names=False)
    pd.testing.assert_series_equal(r2["rr"]["L3"], exp_gl, check_names=False)
    # dropout всех членов: GL нет ни у кого — GL = L3 = A4R; покрытие до dropout — полное
    r3 = lcli.m2_scenario(rows, win, mol, FixedP({}), GapSim(), glv, smi, ed, n_boot=50, dropout={"p_member": 1.0})
    for c in ("GL", "L2", "L3", "L3raw"):
        pd.testing.assert_series_equal(r3["rr"][c], rr0, check_names=False)
    assert r3["diag"]["gl_cov_rows"] == 0.0 and r3["diag"]["gl_cov_rows_full"] == 1.0 and not r3["has_gl"].any()
    # окно не от этого кадра (кадр пересобран после bc-build) — ошибка, а не чужие SMILES
    with pytest.raises(ValueError, match="не совпадает"):
        lcli.m2_window_smiles(f.iloc[::-1].reset_index(drop=True), win, rows, "sv_c")
    with pytest.raises(ValueError, match="не совпадает"):
        lcli.m2_window_smiles(f.assign(cand_smiles=f["cand_smiles"] + "C"), win, rows, "sv_c")
    # пары GL — от этих окон: полные, нет набора, часть нет или лишние (окна пересобраны после входов GL)
    mh = set(mol.loc[mol["has_mh"] == 1, "molecule_id"])
    have = set(zip(va["molecule_id"], va["cand_smiles"]))
    assert lcli.m2_gl_pairs_check(win, smi, mh, have, have)["status"] == "ok"
    assert lcli.m2_gl_pairs_check(win, smi, mh, have, None)["status"] == "ok"
    assert lcli.m2_gl_pairs_check(win, smi, mh, set(), set())["status"] == "absent"
    ck = lcli.m2_gl_pairs_check(win, smi, mh, set(list(have)[1:]), None)
    assert ck["status"] == "stale" and ck["n_missing"] == 1
    ck = lcli.m2_gl_pairs_check(win, smi, mh, have | {("sv_00001", "CXC")}, have | {("sv_00001", "CXC")})
    assert ck["status"] == "stale" and ck["n_extra"] == 1


def test_m2_apply_and_ship():
    win = pd.DataFrame({"_q": ["m"] * 4 + ["n"] * 2, "_row": [10, 11, 12, 13, 20, 21], "_form": [1, 1, 2, 1, 3, 3],
                        "label": [0, 1, 0, 0, 0, 0], "_cos_max": 0.1, "_s": [4.0, 3, 2, 1, 2, 1]})
    cache = lcli.l1_cache(win)
    rr, places, top1 = lcli.m2_apply(cache, {"m": [1, 0, 2, 3]}, len(win))
    assert rr.to_dict() == {"m": 1.0, "n": 0.0} and places.tolist() == [2, 1, 3, 4, 1, 2] and top1 == 1
    assert lcli.m2_windows(cache)["m"] == {"ids": ["10", "11", "12", "13"], "forms": [1, 1, 2, 1]}
    # окно GL (перестановка до predict) и порядок predict поверх него: итог — base[o]
    assert lcli.m2_windows(cache, {"m": [0, 2, 1, 3]})["m"] == {"ids": ["10", "12", "11", "13"], "forms": [1, 2, 1, 1]}
    rr, places, top1 = lcli.m2_apply(cache, {"m": [1, 0, 2, 3]}, len(win), base={"m": [0, 2, 1, 3]})
    assert places.tolist()[:4] == [2, 3, 1, 4] and rr["m"] == pytest.approx(1 / 3) and top1 == 1
    rr, places, top1 = lcli.m2_apply(cache, {}, len(win), base={"m": [1, 0, 2, 3]})
    assert rr["m"] == 1.0 and top1 == 0                      # смена топ-1 — относительно окна, поданного в predict
    for bad in ({"orders": {"m": [0, 0, 1, 2]}}, {"orders": {}, "base": {"m": [0, 1, 2]}}):
        with pytest.raises(ValueError, match="перестановка"):
            lcli.m2_apply(cache, bad["orders"], len(win), base=bad.get("base"))
    # §6.4: L3 — если прошёл M2 и «L3 вместо L2»; иначе L2; обе определённо провалены — NO-GO; иначе INCOMPLETE
    assert lcli.m2_ship(True, True, True) == ("L3", True, "GO")
    assert lcli.m2_ship(True, True, False) == ("L2", True, "GO")
    assert lcli.m2_ship(True, None, None) == ("L2", True, "GO")
    assert lcli.m2_ship(False, True, False) == ("none", False, "NO-GO")
    assert lcli.m2_ship(False, False, None) == ("none", False, "NO-GO")
    assert lcli.m2_ship(False, True, None)[0] == "INCOMPLETE" and lcli.m2_ship(None, False, False)[0] == "INCOMPLETE"
    st = {"msg_OUT": {"delta": 0.004, "ci": [0.001, 0.007]}, "npx": {"delta": -0.001, "ci": [-0.01, 0.0]},
          "no_annot": {"delta": 0.0, "ci": [0.0, 0.0]}}
    crit, why, vals = lcli.m2_choice_criteria({"strata_clean": st, "strata": {}})
    assert all(crit.values()) and not why and vals["OUT_delta>=+0.003"] == 0.004
    st["msg_OUT"] = {"delta": None, "ci": [None, None]}
    crit, why, _ = lcli.m2_choice_criteria({"strata_clean": st})
    assert crit["OUT_ci_lo>0"] is None and "msg_OUT" in why["OUT_ci_lo>0"]
    # точность смен ≥ 2/3: ровно 2 : 1 проходит (поломок ≤ 0.5 × починок), 6 поломок на 10 починок — нет
    kc, ki, kf = lcli.K_CAL, lcli.K_CI, lcli.K_FLIP
    c = {"calib": {"delta": 0.003, "ci": [0.0005, 0.006]}, "flip": {"fix": 10, "brk": 5, "precision": 10 / 15}}
    crit, why, vals = lcli.m2_level_criteria(c, [])
    assert all(crit.values()) and vals[kc] == 0.003 and vals[kf] == pytest.approx(2 / 3)
    assert lcli.m2_level_criteria({**c, "flip": {"fix": 10, "brk": 6, "precision": 0.625}}, [])[0][kf] is False
    crit, why, _ = lcli.m2_level_criteria(c, ["npx_a"])
    assert crit[kc] is None and crit[kf] is True and "npx_a" in why[ki]
    assert lcli.m2_level_criteria({**c, "flip": {"fix": 0, "brk": 0, "precision": None}}, [])[0][kf] is None
    crit, why, _ = lcli.m2_level_criteria(c, [], no_msg=True)                # IN-SPEC не отделить — числа с утечкой
    assert set(crit.values()) == {None} and all("MSG" in w for w in why.values())


def _dec(rr: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"cls": np.where(rr.to_numpy() == 1, "R1", "ISO"), "rr": rr.to_numpy()}, index=rr.index)


def test_m2_compare_in_spec_and_cluster_bootstrap():
    """Числа решений — с IN-SPEC на уровне базы: прирост только на IN-SPEC (утечка GL) даёт Δ CALIB решения 0, всех
    молекул > 0 и долю IN-SPEC 1; страты — кластерный бутстреп по молекуле сплита (режимы a и c вместе)."""
    mols = [f"m{i:02d}" for i in range(40)]
    msg = pd.Series(["IN-SPEC" if i < 20 else "OUT" for i in range(40)], index=mols)
    base = pd.Series(0.5, index=mols)
    new = base.copy()
    new.iloc[:20] = 1.0
    scen = {k: {"rr": {"A": base, "B": new}, "dec": {"A": _dec(base), "B": _dec(new)}, "msg": msg}
            for k in ("sx_a", "sx_c")}
    pmol = pd.concat([pd.DataFrame({"molecule_id": mols, "scenario": k, "split": "sx", "mode": k[-1],
                                    "rr_A": base.to_numpy(), "rr_B": new.to_numpy(), "msg": msg.to_numpy(),
                                    "has_gl": True, "no_annot": False, "nomh": False, "lib_max": 0.5})
                      for k in scen], ignore_index=True)
    c = lcli.m2_compare(scen, pmol, "B", "A", ["sx_a", "sx_c"], {"point": {"sx_a": 0.5, "sx_c": 0.5}}, ed, 200, None)
    assert c["calib"]["delta"] == pytest.approx(0.0) and c["calib"]["ci"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert c["calib_all"]["delta"] == pytest.approx(0.25) and c["calib_all"]["ci"][0] > 0
    assert c["calib_no_in_spec"]["delta"] == pytest.approx(0.0)
    assert c["in_spec"]["share"] == pytest.approx(1.0) and c["in_spec"]["n_ac"] == 40
    assert (c["flip"]["fix"], c["flip_all"]["fix"]) == (0, 40)
    assert c["strata"]["msg_IN-SPEC"]["delta"] == pytest.approx(0.5) and c["strata_clean"]["msg_IN-SPEC"]["delta"] == 0
    assert c["strata"]["msg_OUT"]["n"] == 40 and c["strata"]["msg_OUT_a"]["n"] == 20 == c["strata"]["msg_OUT_c"]["n"]
    assert c["scenarios"]["sx_a"]["delta"] == pytest.approx(0.25) and c["scenarios"]["sx_a"]["delta_clean"] == 0
    assert c["scenarios"]["sx_a"]["n_in_spec"] == 20
    # кластерный бутстреп: строки двух режимов одной молекулы одинаковы — ДИ шире, чем при независимом ресэмплинге
    d = np.random.default_rng(0).normal(0, 1, 300)
    dd, cl = np.r_[d, d], np.r_[np.arange(300), np.arange(300)]
    m_cl, lo_cl, hi_cl = lcli._boot_cl(dd, cl, 2000)
    m_nv, lo_nv, hi_nv = lcli._boot(dd, 2000)
    assert m_cl == pytest.approx(m_nv) and (hi_cl - lo_cl) > 1.3 * (hi_nv - lo_nv)
    _, lo1, hi1 = lcli._boot_cl(d, np.arange(300), 4000)                 # одиночные кластеры ≈ обычный бутстреп
    _, lo2, hi2 = lcli._boot(d, 4000)
    assert (hi1 - lo1) == pytest.approx(hi2 - lo2, rel=0.1) and lcli._boot_cl([], [], 10) == (None, None, None)


def test_bc_eval_m2_end_to_end(world, capsys, monkeypatch):
    """bc-build → BC-core → BC-sim на скорах GL → bc-eval --sim: окно GL — база, сравнения L2 / L3 против окна GL и L3
    против L2 (+ диагностика против A4R), IN-SPEC на уровне базы, пороги BC-core под L2/L3 по OOF, критерии §6.4,
    журнал конфигураций, новые модели *_l23 (исходные не меняются), dropout покрытия, W&B; M1 без --sim — прежний."""
    art = world["art"]
    runs = []
    monkeypatch.setattr(tracking, "init", lambda *a, **k: runs.append(RecRun(*a, **k)) or runs[-1])
    bdir = build(world)
    bid = json.loads((bdir / "meta.json").read_text())["train"]["build_id"]
    lcli.main(["bc-train", "--kind", "core", "--bc-tag", "b1", "--name", "BCC", "--no-prov", *TRAIN])
    glp = fake_gl(art, bdir, build_id=bid)
    lcli.main(["bc-train", "--kind", "sim", "--bc-tag", "b1", "--core", "BCC", "--gl", str(glp), "--name", "BCS",
               "--allow-msg-libs", "--block-dropout", "0", *TRAIN])
    before = {n: (art / "models" / f"{n}.json").read_bytes() for n in ("BCC", "BCS")}
    capsys.readouterr()
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--sim", "--splits", "sv", "--n-boot", "200"])
    txt = capsys.readouterr().out
    assert "M2-lite" in txt and "отгружать:" in txt and "Критерии L3 вместо L2" in txt and "окно GL" in txt
    res = json.loads((art / "results" / "bc_m2_BCS.json").read_text())
    assert (res["sim"], res["core"], res["build_id"], res["baseline"]) == ("BCS", "BCC", bid, "GL")
    pairs = {"L2-GL", "L3-GL", "L3-L2", "GL-A4R", "L2raw-A4R", "L3raw-A4R"}
    assert set(res["scenarios"]) == {"sv_a", "sv_c", "sv_bb"} and set(res["cmp"]) == pairs
    assert set(res["criteria"]) == {"L2", "L3", "L3>L2"} and res["m2_verdict"] in ("GO", "NO-GO", "INCOMPLETE")
    assert set(res["criteria"]["L2"]) == {lcli.K_CAL, lcli.K_CI, lcli.K_FLIP} and not res["no_msg"]
    assert res["ship"] in ("L3", "L2", "none", "INCOMPLETE") and res["n_valid_configs"] == 2
    bcs = json.loads(before["BCS"])
    assert (res["sim_delta"], res["sim_tau"]) == (bcs["meta"]["delta"], bcs["meta"]["tau"])
    # пороги BC-core под L2/L3 — по OOF BC-core (правило L2/L3), L1 — из меты
    thr, bcc = res["l2_thresholds"], json.loads(before["BCC"])
    assert thr["src"].startswith("OOF oof_BCC") and thr["delta"] in bg.DELTA_GRID and thr["tau"] in bg.TAU_GRID
    assert (thr["delta_l1"], thr["tau_l1"]) == (bcc["meta"]["delta"], bcc["meta"]["tau"]) == (res["core_delta"],
                                                                                              res["core_tau"])
    rows = pd.read_parquet(bdir / "train_rows.parquet")
    oof = pd.read_parquet(bdir / "oof_BCC.parquet")
    p = pd.Series(lcli.core_oof_map(rows, oof, "p_cf"), index=rows["_row"].to_numpy())
    qw = pd.read_parquet(bdir / "train_qtab.parquet").set_index("_q")["qw_mix"]
    d, t, _ = bg.select_thresholds(pd.read_parquet(bdir / "train_win.parquet"), p, qw, lead_pos_max=None)
    assert (thr["delta"], thr["tau"]) == (d, t)
    l1 = lcli.m2_l2_thresholds(bdir, art / "models" / "BCC.json", bg.BCModel.load(art / "models" / "BCC.json"), "l1")
    assert (l1["delta"], l1["tau"]) == (bcc["meta"]["delta"], bcc["meta"]["tau"])
    assert set(res["criteria"]["L3>L2"]) == {"OUT_delta>=+0.003", "OUT_ci_lo>0", "npx_delta>=-0.002", "no_annot_delta>=0"}
    assert res["criteria"]["L3>L2"]["npx_delta>=-0.002"] is None                        # сплита npx нет — INCOMPLETE
    assert all(v["status"] == "ok" for v in res["gl"]["pairs_check"].values()) and not res["gl"]["cov_warn"]
    for pair, c in res["cmp"].items():
        assert c["strata"]["all_ac"]["n"] == 48 and set(c["strata"]) >= {"msg_OUT", "msg_IN-STRUCT", "msg_IN-SPEC",
                                                                          "no_annot", "gl", "no_gl", "npx", "msg_OUT_a"}
        assert set(c["strata_clean"]) == set(c["strata"]) and c["bb"]["key"] == "sv_bb" and c["bb"]["used"] == "clean"
        for k, r in c["scenarios"].items():
            assert r["mrr1"] - r["mrr0"] == pytest.approx(r["transitions"]["d_mrr"], abs=1e-12)
        # IN-SPEC (sv_00001: V001 в MSG, библиотека gnps) — в числах решений на уровне базы
        assert c["in_spec"]["n_ac"] == 2 and c["strata_clean"]["msg_IN-SPEC"]["delta"] == 0
        assert c["calib_all"]["delta"] - c["calib"]["delta"] == pytest.approx(c["in_spec"]["calib_in_spec"], abs=1e-12)
    assert res["in_spec"]["L3-GL"] == res["cmp"]["L3-GL"]["in_spec"]
    # GL = метка + шум: перестановка GL поднимает ответы; L3 на окне A4R (прежняя верхняя оценка) — тоже;
    # поверх окна GL L3 добавляет меньше
    gl_, raw = res["cmp"]["GL-A4R"], res["cmp"]["L3raw-A4R"]
    assert gl_["calib_all"]["delta"] > 0 and raw["calib_all"]["delta"] > 0
    assert raw["flip_all"]["fix"] > raw["flip_all"]["brk"]
    assert res["cmp"]["L3-GL"]["calib_all"]["delta"] < raw["calib_all"]["delta"]
    assert res["scenarios"]["sv_a"]["n_gl_mol"] == 23 and res["gl"]["n_gl_mol"] == 69
    pm = pd.read_parquet(art / "results" / "bc_m2_BCS_mol.parquet")
    assert len(pm) == 72 and (pm["rr_A4R"] == pm["rr0"]).all() and {f"rr_{c}" for c in lcli.M2_ALL} <= set(pm.columns)
    assert res["no_annot_n"]["pooled"] == pm.loc[pm["mode"].isin(["a", "c"]) & pm["no_annot"], "molecule_id"].nunique()
    nogl = ~pm["has_gl"].to_numpy(bool)
    assert nogl.sum() == 3 and (pm.loc[nogl, "rr_L3"] == pm.loc[nogl, "rr_L2"]).all()   # без GL — p из BC-core
    assert (pm.loc[nogl, "rr_GL"] == pm.loc[nogl, "rr_A4R"]).all()
    assert set(pm.loc[nogl, "src_L3"]) <= {"core", ""} and set(pm.loc[~nogl, "src_L3"]) <= {"sim", ""}
    # модели: исходные BCC.json / BCS.json побайтно те же; новые *_l23 — тело то же, в мете пороги L2/L3 и опора
    # предохранителя predict (blockgate._top1_ref: BC-sim — доля L3, BC-core — доля L2)
    for n in ("BCC", "BCS"):
        assert (art / "models" / f"{n}.json").read_bytes() == before[n]
    new = {n: json.loads((art / "models" / f"{n}{lcli.L23_SUFFIX}.json").read_text()) for n in ("BCC", "BCS")}
    for n in ("BCC", "BCS"):
        old = json.loads(before[n])
        assert {k: v for k, v in new[n].items() if k != "meta"} == {k: v for k, v in old.items() if k != "meta"}
        assert new[n]["meta"]["l23_of"] == n
    assert new["BCS"]["meta"]["top1_rate_l23"] == pytest.approx(res["top1_rate_l23"]["L3"])
    assert new["BCC"]["meta"]["top1_rate_l23"] == pytest.approx(res["top1_rate_l23"]["L2"])
    assert (new["BCC"]["meta"]["delta"], new["BCC"]["meta"]["tau"]) == (thr["delta"], thr["tau"])
    assert new["BCC"]["meta"]["delta_l1"] == bcc["meta"]["delta"]
    assert new["BCS"]["meta"]["delta"] == bcs["meta"]["delta"]
    c23 = bg.BCModel.load(art / "models" / "BCC_l23.json")
    s23 = bg.BCModel.load(art / "models" / "BCS_l23.json")
    assert bg._top1_ref(pd.Series(["sim"]), c23, s23, None) == (pytest.approx(res["top1_rate_l23"]["L3"]), "sim.meta")
    assert bg._top1_ref(pd.Series(["core"]), c23, s23, None) == (pytest.approx(res["top1_rate_l23"]["L2"]), "core.meta")
    r = runs[-1]
    assert (r.name, r.group, r.finished) == ("BCS_eval", "blockgate", True) and "m2" in r.tags
    assert r.summ["m2_verdict"] == res["m2_verdict"]
    assert r.summ["m2/L3-GL/calib/delta"] == res["cmp"]["L3-GL"]["calib"]["delta"]
    assert r.summ["m2/L3-L2/strata_clean/msg_OUT/n"] == res["cmp"]["L3-L2"]["strata_clean"]["msg_OUT"]["n"]
    # dropout покрытия GL: числа решений при неполном покрытии и рядом — полное покрытие (= прогон без dropout)
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--sim", "BCS", "--splits", "sv", "--n-boot", "200",
               "--member-dropout", "0.5", "--no-write-ref"])
    rd = json.loads((art / "results" / "bc_m2_BCS.json").read_text())
    assert rd["gl"]["dropout"] == {"p_block": 0.0, "p_member": 0.5, "seed": 0} and set(rd["full_cov"]) == {
        "L2-GL", "L3-GL", "L3-L2"}
    for p_, v in rd["full_cov"].items():
        assert v["calib"]["delta"] == pytest.approx(res["cmp"][p_]["calib"]["delta"], abs=1e-12)
        assert v["calib"]["ci"] == pytest.approx(res["cmp"][p_]["calib"]["ci"], abs=1e-12)
    assert 0.3 < rd["scenarios"]["sv_a"]["gl_cov_rows"] < 0.7 and rd["scenarios"]["sv_a"]["gl_cov_rows_full"] == 1.0
    assert rd["n_valid_configs"] == 2 and res["full_cov"] is None                  # те же конфигурации
    # повтор — те же конфигурации (журнал §6.3 не растёт); M1 без --sim — прежний отчёт и BCC в журнале
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--sim", "BCS", "--splits", "sv", "--n-boot", "50",
               "--no-write-ref"])
    assert json.loads((art / "results" / "bc_m2_BCS.json").read_text())["n_valid_configs"] == 2
    lcli.main(["bc-eval", "--bc-tag", "b1", "--core", "BCC", "--prov", "none", "--splits", "sv", "--n-boot", "50"])
    m1 = json.loads((art / "results" / "bc_eval_BCC.json").read_text())
    assert m1["n_valid_configs"] == 3 and "m1_verdict" in m1 and "M1:" in capsys.readouterr().out
    # отказы: скоры GL другой сборки, без пар валидации, пары не от этих окон, нет кадра признаков, BC-sim поверх
    # другого ядра, не BC-sim
    ev = ["bc-eval", "--bc-tag", "b1", "--sim", "BCS", "--splits", "sv", "--n-boot", "20", "--no-write-ref"]
    fake_gl(art, bdir, build_id="0" * 16)
    with pytest.raises(ValueError, match="сборки bc"):
        lcli.main(ev)
    g = pd.read_parquet(glp)
    g[g["set"] == "train"].to_parquet(art / "gl_train_only.parquet")
    with pytest.raises(ValueError, match="валидации"):
        lcli.main(ev + ["--gl", str(art / "gl_train_only.parquet")])
    fake_gl(art, bdir, build_id=bid)
    g = pd.read_parquet(glp)
    va = g[(g["set"] == "valid") & g["modes"].str.contains("a")]
    g.drop(index=va.index[:1]).to_parquet(art / "gl_stale.parquet")
    with pytest.raises(ValueError, match="не от этих окон"):
        lcli.main(ev + ["--gl", str(art / "gl_stale.parquet")])
    op = bdir / "oof_BCC.parquet"
    op.rename(op.with_suffix(".bak"))
    with pytest.raises(FileNotFoundError, match="пороги BC-core"):
        lcli.main(ev)
    op.with_suffix(".bak").rename(op)
    fp = art / "ltr" / "t" / "eval_sv_c.parquet"
    fp.rename(fp.with_suffix(".bak"))
    with pytest.raises(FileNotFoundError, match="кадра признаков"):
        lcli.main(ev)
    fp.with_suffix(".bak").rename(fp)
    d = json.loads((art / "models" / "BCS.json").read_text())
    d["meta"]["core"] = "BCX"
    (art / "models" / "BCSx.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="поверх BCX"):
        lcli.main(["bc-eval", "--bc-tag", "b1", "--sim", "BCSx", "--splits", "sv", "--n-boot", "20"])
    with pytest.raises(ValueError, match="не BC-sim"):
        lcli.main(["bc-eval", "--bc-tag", "b1", "--sim", "BCC", "--splits", "sv", "--n-boot", "20"])


def test_bc_build_asserts_folds_and_labels(world):
    art, f = world["art"], world["train"]
    bad = f.copy()
    bad.loc[bad["molecule_id"] == "trN_003", "_fold"] = (bad.loc[bad["molecule_id"] == "trN_003", "_fold"] + 1) % 4
    bad.to_parquet(art / "ltr" / "t" / "train.parquet")
    with pytest.raises(AssertionError, match="фолд"):
        build(world, "--skip-eval")
    bad = f.copy()
    bad.loc[(bad["molecule_id"] == "trE_002") & (bad["label"] == 1), "cand_key"] = "WRONG"
    bad.to_parquet(art / "ltr" / "t" / "train.parquet")
    with pytest.raises(AssertionError, match="популяции не воспроизведены"):
        build(world, "--skip-eval")


def test_bc_build_electron_shift_on(world):
    bdir = build(world, "--e-shift", "on", "--skip-eval")
    meta = json.loads((bdir / "meta.json").read_text())
    assert meta["train"]["e_shift"] is True
    lcli.main(["bc-build", "--tag", "t", "--base", "A4R", "--out-tag", "b1", "--splits", "sv", "--skip-train",
               "--jobs", "1"])
    assert json.loads((bdir / "meta.json").read_text())["eval_e_shift"] is True        # auto — решение обучения
    q = world["split"].queries
    p0, p1 = lcli.bc_peaks(q), lcli.bc_peaks(q.assign(**{io.C_LIB: "enveda-180"}), True)
    from casmi.adducts import ELECTRON
    np.testing.assert_allclose(p1["sv_00001"][0], p0["sv_00001"][0] - ELECTRON)
    np.testing.assert_allclose(p1["sv_00000"][0], p0["sv_00000"][0])                    # отрицательная мода
    with pytest.raises(ValueError, match="двойной"):
        bg.shift_electron(p1, ["sv_00001"])


# ---------------- пороги, гейт, переходы ----------------

def toy(seed=0, n_mol=6):
    rng = np.random.default_rng(seed)
    mols = {f"m{i}": (f"K{i}", FORMS[2][int(rng.integers(len(FORMS[2])))]) for i in range(n_mol)}
    f = cand_frame(mols, lambda m: ("a",), rng).drop(columns="_mode")
    s = f["x1"].to_numpy() + rng.normal(0, 0.3, len(f))
    return f, s, mols


def test_gate_window_equals_simulate_and_transitions_reproduce_fix_brk():
    f, s, mols = toy()
    win = bg.select_blocks(f, s)
    rows = win[win["_sel"]]
    rng = np.random.default_rng(3)
    p = pd.Series(np.clip(win.set_index("_row")["label"].reindex(rows["_row"]).to_numpy() * 0.5
                          + rng.random(len(rows)) * 0.6, 0, 1), index=rows["_row"].to_numpy())
    d, t, tab = bg.select_thresholds(win, p, lead_pos_max=bg.L1_LEAD_POS)
    d1, t1, tab1 = lcli.select_thresholds_l1(win, p)                   # окна без ничьих: то же, что у blockgate
    assert (d1, t1) == (d, t) and (tab1["tie_rollback"] == 0).all()
    pd.testing.assert_frame_equal(tab1[tab.columns], tab)
    ans = {m: "" for m in mols}
    fw = win[["molecule_id", "label", "_form"]]
    for _, row in tab.iterrows():
        new, r = lcli.gate_window(win, p, row["delta"], row["tau"])
        ref = bg.simulate(win, p, row["delta"], row["tau"])
        pd.testing.assert_frame_equal(r[ref.columns], ref, check_dtype=False)
        tr = ed.transitions(ed.decompose(fw, -win["_wrank"].to_numpy(float), ans), ed.decompose(fw, -new.astype(float), ans))
        assert (tr["fix"], tr["brk"]) == (row["fix"], row["brk"])
        assert (tr["fix_all"], tr["brk_all"]) == (tr["fix"], tr["brk"])
        for q, g in win.assign(_new=new).groupby("_q"):                               # перестановка мест окна
            assert sorted(g["_new"]) == list(range(1, len(g) + 1))
    # второй этап error_decomp (apply_ours) на полном кадре воспроизводит починки/поломки эмуляции
    pm = {f"{m}/{c}": v for m, c, v in zip(f["molecule_id"].to_numpy()[p.index], f["cand_smiles"].to_numpy()[p.index], p)}
    model = FixedP(pm, delta=0.05, tau=0.2)
    peaks = {m: (np.array([50.0]), np.array([1.0]), np.array([1], np.int8)) for m in mols}
    s2, aud = ed.second_stage_score(f, s, model, peaks, {m: 1 for m in mols})
    tr = ed.transitions(ed.decompose(f, s, ans), ed.decompose(f, s2, ans))
    row = tab[(tab["delta"] == 0.05) & (tab["tau"] == 0.2)].iloc[0]
    assert (tr["fix"], tr["brk"]) == (row["fix"], row["brk"]) and aud["bc_status"] == "ok"
    assert "table" in tr and sum(sum(v.values()) for v in tr["table"].values()) == len(mols)
    with pytest.raises(RuntimeError):
        ed.second_stage_score(f, s, model, {}, {m: 1 for m in mols})                   # закрыто при неполных входах


def test_l1_tie_rollback_matches_apply_ours():
    # пример ревью: ответ на 2-м месте с тем же скором, что у лидера-изомера — apply_ours откатывает обмен
    f = pd.DataFrame({"molecule_id": ["m"] * 5, "_form": [0, 0, 0, 1, 1], "cand_smiles": list("ABCDE"),
                      "label": [0, 1, 0, 0, 0], "cos_max": [0.1] * 5})
    win = bg.select_blocks(f, np.array([1.0, 1.0, 0.5, 0.4, 0.3]))
    p = pd.Series({0: 0.1, 1: 0.9, 2: 0.1})
    new, r = lcli.gate_window(win, p, 0.1, 0.2)
    assert r[["rr1", "top1", "swaps", "top1_gate", "tie_rollback"]].iloc[0].tolist() == [0.5, 0, 0, 1, 1]
    assert new.tolist() == win["_wrank"].tolist()
    assert lcli.gate_window(win, p, 0.1, 0.2, ties=False)[1]["rr1"].iloc[0] == 1.0      # без отката — «починка»
    assert lcli.l1_rollback([0, 1, 2], [1.0, 1.0, 0.5], [1, 0, 2])
    assert not lcli.l1_rollback([0, 1, 2], [1.0, 0.9, 0.5], [1, 0, 2])

    # на кадре: ничьи «ответ = лидер блока» у части молекул; эмуляция с откатом ≡ apply_ours (второй этап error_decomp)
    f, s, mols = toy(seed=1, n_mol=10)
    s = s.copy()
    win0 = bg.select_blocks(f, s)
    for i, (m, g) in enumerate(win0.groupby("molecule_id")):
        blk = g[g["_form"] == 2]
        ans = blk[blk["label"] == 1]
        if i % 2 == 0 and len(ans) and ans["r_blk"].iloc[0] > 1:
            s[ans["_row"].iloc[0]] = blk["_s"].iloc[0]                    # скор ответа = скору лидера блока
    win = bg.select_blocks(f, s)
    rows = win[win["_sel"]]
    p = pd.Series(np.where(rows["label"].to_numpy() == 1, 0.9, 0.1), index=rows["_row"].to_numpy())
    new, r = lcli.gate_window(win, p, 0.05, 0.2)
    assert r["tie_rollback"].sum() > 0 and (r["swaps"] > 0).sum() > 0                  # и откаты, и обмены
    assert lcli.gate_window(win, p, 0.05, 0.2, ties=False)[1]["rr1"].sum() > r["rr1"].sum()
    model = FixedP({f"{m}/{c}": v for m, c, v in zip(f["molecule_id"], f["cand_smiles"],
                                                      np.where(f["label"].to_numpy() == 1, 0.9, 0.1))}, 0.05, 0.2)
    peaks = {m: (np.array([50.0]), np.array([1.0]), np.array([1], np.int8)) for m in mols}
    s2, aud = ed.second_stage_score(f, s, model, peaks, {m: 1 for m in mols})
    assert aud["bc_error"] == r["tie_rollback"].sum() <= aud["bc_tie_mols"]
    ans = {m: "" for m in mols}
    fw = win[["molecule_id", "label", "_form"]]
    t_emu = ed.transitions(ed.decompose(fw, -win["_wrank"].to_numpy(float), ans), ed.decompose(fw, -new.astype(float), ans))
    t_nb = ed.transitions(ed.decompose(f, s, ans), ed.decompose(f, s2, ans))
    assert (t_emu["fix"], t_emu["brk"]) == (t_nb["fix"], t_nb["brk"])
    assert t_emu["mrr1"] == pytest.approx(t_nb["mrr1"], abs=1e-12)
    d, t, tab = lcli.select_thresholds_l1(win, p)
    assert tab["tie_rollback"].max() > 0 and (tab["top1_gate_rate"] >= tab["top1_rate"]).all()


def test_m1_verdict_and_criteria():
    ok = {"n": 10, "delta": 0.003, "ci": [0.001, 0.005], "fix": 3, "brk": 1, "precision": 0.75}
    table = {f"{s}_{m}": dict(ok) for s in lcli.BC_SPLITS for m in lcli.BC_EVAL_MODES}
    strata = {"mode_a": dict(ok), "no_annot": dict(ok)}
    wsets = {"point": dict(ed.POINT_WEIGHTS), **{f"loo_{i}": dict(ed.POINT_WEIGHTS) for i in range(6)}}
    rob = pd.DataFrame({"delta": [0.002] * 7})
    bb = {"key": "enveda_bb", "used": "clean", "full": dict(ok), "clean": dict(ok)}
    pt = {"overlap": 0.1, "iso_bb": {"n_blk": 5, "in_random_ci": True}}
    ac = list(table)
    args = (table, strata, wsets, rob, 0.003, 0.001, 0.8, bb, pt, ac)
    crit, why = lcli.m1_criteria(*args)
    assert all(v is True for v in crit.values()) and not why and lcli.m1_verdict(crit) == (True, "GO")
    # ревью: bc-build без --bb-tag и bc-train --no-prov давали «M1: GO» — теперь INCOMPLETE
    crit, why = lcli.m1_criteria(table, strata, wsets, rob, 0.003, 0.001, 0.8, None, None, ac)
    assert lcli.m1_verdict(crit) == (None, "INCOMPLETE")
    assert set(why) == {"enveda_bb>=-0.002", "prov_iso_bb_in_random_ci", "no_prov_shortcut"}
    # пустой страт «нет аннотаций», нет смен, нет npx_a / pcl_a, один набор весов — не проходят молча
    empty = lcli._rr_row(pd.DataFrame({"rr0": [], "rr1": []}), 50)
    assert empty["delta"] is None and empty["n"] == 0
    t2 = {k: v for k, v in table.items() if k not in ("npx_a", "pcl_a")}
    crit, why = lcli.m1_criteria(t2, {**strata, "no_annot": empty}, {"point": wsets["point"]}, rob[:1], 0.003, 0.001,
                                 None, bb, pt, list(t2))
    assert {k for k, v in crit.items() if v is None} == {
        "no_annot>=0", "flip_precision>=0.67", "npx_a,pcl_a,mode_a>=-0.003", "every_split_mode>=-0.005",
        "calib_delta>=+0.002", "calib_ci_lo>0", "all_weight_sets>=0", "no_prov_shortcut"}
    assert lcli.m1_verdict(crit)[1] == "INCOMPLETE"
    # провал хоть одного — NO-GO, даже при недостающих
    crit["no_annot>=0"] = False
    assert lcli.m1_verdict(crit) == (False, "NO-GO")
    crit, _ = lcli.m1_criteria(table, {**strata, "no_annot": {**ok, "delta": -0.001}}, wsets, rob, 0.003, 0.001, 0.8,
                               bb, {"overlap": 0.7, "iso_bb": {"n_blk": 5, "in_random_ci": True}}, ac)
    assert crit["no_prov_shortcut"] is False and crit["no_annot>=0"] is False
    assert lcli.m1_verdict(crit)[1] == "NO-GO"


def test_bc_sim_msg_check():
    a = type("A", (), {"allow_no_msg": False, "allow_msg_libs": False})()
    with pytest.raises(ValueError, match="NA"):
        lcli.bc_sim_msg_check(pd.Series(["NA", "NA"]), None, a)
    with pytest.raises(ValueError, match="S0b"):
        lcli.bc_sim_msg_check(pd.Series(["OUT", "IN-SPEC"]), "libs", a)
    lcli.bc_sim_msg_check(pd.Series(["OUT", "IN-SPEC"]), "S0b", a)
    a.allow_no_msg = a.allow_msg_libs = True
    lcli.bc_sim_msg_check(pd.Series(["NA"]), None, a)
    lcli.bc_sim_msg_check(pd.Series(["OUT"]), "libs", a)


def test_bc_build_checks_splits_and_queries(world, monkeypatch):
    art, q = world["art"], world["queries"]
    # S0b есть, а train_queries без row_id (как пишет add-fp) — популяции воспроизводятся (S0b иначе неприменим)
    pd.DataFrame({"row_id": [1000], "in_spec": [True]}).to_parquet(art / "external" / "msg_spec_rows.parquet")
    monkeypatch.setattr(lcli, "load_env", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("воспроизведение")))
    with pytest.raises(RuntimeError, match="воспроизведение"):
        build(world, "--skip-eval")
    args = type("A", (), {"queries": None})()
    src = art / "ltr" / "t"
    qq, where = lcli.bc_train_queries(art, src, src, args)                     # без S0b — файл как есть
    assert where.endswith("train_queries.parquet") and len(qq) == len(q)
    q.to_parquet(src / "train_queries.parquet")                                 # с row_id — годится и для S0b
    qq, _ = lcli.bc_train_queries(art, src, src, args, need_row_id=True)
    assert lcli._has_row_id(qq)
    bdir = build(world, "--skip-eval")
    assert json.loads((bdir / "meta.json").read_text())["train"]["msg_in_spec"] == "S0b"
    tq = pd.read_parquet(bdir / "train_qtab.parquet").set_index("_q")
    assert tq.loc["trE_000|a", "_msg"] == "IN-SPEC" and tq.loc["trE_000|a", "w_msg"] == 0   # строка 1000 — trE_000
    assert tq.loc["trN_000|a", "_msg"] == "IN-STRUCT"                            # по S0b, а не по библиотеке gnps
    # набор сплитов изменился после этапа признаков: структура train стала отложенной — до воспроизведения
    late = q[q[io.C_MOL] == "trE_003"]
    validation.Split("late", late, {"trE_003": "C"}).save(art / "splits")
    with pytest.raises(ValueError, match="сплитов изменился"):
        build(world, "--skip-eval")
    for p in (art / "splits").glob("late*"):
        p.unlink()
    (src / "meta.json").write_text(json.dumps({"splits": ["sv", "zz"]}))
    with pytest.raises(ValueError, match="сплиты сейчас"):
        build(world, "--skip-eval")


def test_transitions_table():
    m0 = pd.DataFrame({"cls": ["ISO", "R1", "R1", "FORM", "ISO"], "rr": [0.5, 1, 1, 0.5, 0.25]}, index=list("abcde"))
    m1 = pd.DataFrame({"cls": ["R1", "ISO", "R1", "FORM", "ISO"], "rr": [1, 0.5, 1, 0.5, 0.5]}, index=list("abcde"))
    tr = ed.transitions(m0, m1)
    assert (tr["fix"], tr["brk"], tr["changed"], tr["precision"]) == (1, 1, 2, 0.5)
    assert tr["table"]["ISO"]["ISO"] == 1 and tr["d_mrr"] == pytest.approx(0.05)
    assert "ISO→R1" in ed.md_transitions({"x": {"a": tr}})


def test_iso_mrr_ties_and_random():
    rows = pd.DataFrame({"_blk": [0, 0, 0, 1, 1, 1, 1, 2, 2], "label": [1, 0, 0, 0, 1, 0, 0, 0, 0]})
    p = np.array([0.9, 0.1, 0.2, 0.5, 0.5, 0.1, 0.0, 0.3, 0.3])
    r = lcli.iso_mrr(rows, p, n_boot=200)
    assert r["n_blk"] == 2                                                           # блок 2 без ответа — мимо
    assert r["iso_mrr"] == pytest.approx((1.0 + 0.75) / 2)                            # ничья на 1–2 месте
    assert r["random"] == pytest.approx(((1 + 1 / 2 + 1 / 3) / 3 + (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4) / 2)
    assert r["random_lo"] <= r["random"] <= r["random_hi"]
    flat = lcli.iso_mrr(pd.DataFrame({"_blk": np.repeat(np.arange(300), 4), "label": np.tile([0, 0, 1, 0], 300)}),
                        np.zeros(1200), n_boot=300)
    assert flat["in_random_ci"] and flat["iso_mrr"] == pytest.approx(flat["random"])   # одинаковые p — случайный


def test_choose_core_and_overlap():
    c = lambda fs, rho, g: {"fs": fs, "rho": rho, "gain": g}   # noqa: E731
    assert lcli.choose_core([c("core", "mix", 0.010), c("nanblind", "mix", 0.0095), c("nanblind", "e", 0.002)]) \
        == c("nanblind", "mix", 0.0095)
    assert lcli.choose_core([c("core", "mix", 0.010), c("core", "e", 0.012), c("nanblind", "mix", 0.008)]) \
        == c("core", "e", 0.012)
    assert lcli.choose_core([c("core", "mix", -0.001), c("nanblind", "mix", 0.0)])["fs"] == "nanblind"
    a = pd.DataFrame({"_q": list("abc"), "rr0": [0.5, 0.5, 1.0], "rr1": [1.0, 1.0, 1.0]})
    o = pd.DataFrame({"_q": list("ab"), "rr0": [0.5, 0.5], "rr1": [1.0, 0.5]})
    assert lcli.overlap_share(a, o) == pytest.approx(0.5)
    assert lcli.overlap_share(a.assign(rr1=a["rr0"]), o) is None


def test_rho_target_gives_e_share():
    d = pd.DataFrame({"_qid": [f"q{i}" for i in range(10)], "_pop": ["E"] * 6 + ["N"] * 4,
                      "_mode": ["a"] * 8 + ["c"] * 2, "label": 1, "pmid_log": [0.0] * 9 + [1.0]})
    for rho in (0.10, 0.3):
        w = cltr.mixture_weights(d, lcli.rho_target(rho))
        assert w[:6].sum() / w.sum() == pytest.approx(rho)
    w0 = cltr.mixture_weights(d)
    assert w0[:6].sum() / w0.sum() < 0.01                                             # TARGET_MIX: E 0.0017


def test_msg_strata_and_load(tmp_path):
    q = pd.DataFrame({io.C_MOL: ["a", "a", "b", "c", "d"], "metric_key": ["KA", "KA", "KB", "KC", "KD"],
                      io.C_LIB: ["gnps", "enveda-180", "enveda-180", "mona", "riken"]},
                     index=pd.Index([10, 11, 12, 13, 14], name="row_id"))
    keys = {"KA", "KB", "KC"}
    s = lcli.msg_strata(q, keys, None)
    assert s.to_dict() == {"a": "IN-SPEC", "b": "IN-STRUCT", "c": "IN-SPEC", "d": "OUT"}
    s = lcli.msg_strata(q, keys, {11})                                                # S0b: по row_id (индекс)
    assert s.to_dict() == {"a": "IN-SPEC", "b": "IN-STRUCT", "c": "IN-STRUCT", "d": "OUT"}
    s = lcli.msg_strata(q.reset_index(), keys, {13})                                   # row_id колонкой
    assert s.to_dict() == {"a": "IN-STRUCT", "b": "IN-STRUCT", "c": "IN-SPEC", "d": "OUT"}
    assert set(lcli.msg_strata(q, None, None)) == {"NA"}
    # зеркала источников MSG (аудит 2026-10-05): без S0b запрос из riken / msdial / spectraverse — тоже IN-SPEC
    assert {"riken", "msdial", "spectraverse"} <= set(lcli.MSG_LIBS)
    s = lcli.msg_strata(q.assign(**{io.C_LIB: ["riken", "msdial", "spectraverse", "riken", "riken"]}), keys, None)
    assert s.to_dict() == {"a": "IN-SPEC", "b": "IN-SPEC", "c": "IN-SPEC", "d": "OUT"}
    assert lcli.load_msg(tmp_path) == (None, None)
    (tmp_path / "external").mkdir()
    pd.DataFrame({"key": ["KA", None]}).to_parquet(tmp_path / "external" / "msg_keys.parquet")
    pd.DataFrame({"row_id": [11, 12], "in_spec": [True, False]}).to_parquet(tmp_path / "external" / "msg_spec_rows.parquet")
    assert lcli.load_msg(tmp_path) == ({"KA"}, {11})


def test_no_annotation_rule():
    r = lcli.no_annotation([0.0, 0.0, 1.2, np.nan, 0.0], [np.nan, 1.0, 0.0, 0.0, 0.0])
    assert r.tolist() == [True, False, False, True, True]


def test_existing_commands_default_modes(monkeypatch):
    got = {}
    for cmd in ("cmd_build_eval", "cmd_add_fp", "cmd_add_frag"):
        monkeypatch.setattr(lcli, cmd, lambda a, c=cmd: got.__setitem__(c, a))
    lcli.main(["build-eval"])
    lcli.main(["add-fp", "--tag", "x", "--out-tag", "y", "--fpnet", "z"])
    lcli.main(["add-frag", "--tag", "x", "--out-tag", "y"])
    assert all(a.modes == list(lcli.EVAL_MODES) for a in got.values()) and len(got) == 3
    assert "bb" not in validation.MODES and lcli.EVAL_MODES == ("a", "b", "c", "c0")
    lcli.main(["build-eval", "--modes", "bb"])
    assert got["cmd_build_eval"].modes == ["bb"]
    for cmd, mode in (("bc-eval", "b"), ("bc-build", "c0"), ("bc-eval", "bb")):   # утекающий b — не в решениях BC
        with pytest.raises(SystemExit):
            lcli.main([cmd, "--modes", mode])


# ---------------- режим bb ----------------

def _world():
    cache, keys, split = build_world()
    cache.rows["metric_key"] = keys
    cache.rows[io.C_CE] = "40"
    cache.rows[io.C_INSTR] = "timsTOF"
    split.queries[io.C_CE] = "40"
    split.queries[io.C_INSTR] = "timsTOF"
    return cache, keys, split


def test_mode_bb_masks():
    cache, keys, split = _world()
    cache.rows.loc[3, io.C_FORMULA] = "[C7H8N4O2]+"          # запись формулы с зарядом — та же каноническая формула
    b, extra_b = validation.mode_masks(cache, keys, split, "b")
    bb, extra_bb = validation.mode_masks(cache, keys, split, "bb")
    assert not bb[:9].any() and bb[9:].all()                 # все изомеры C7H8N4O2 (по ключу целиком), кофеин на месте
    assert (bb <= b).all() and (~b[:3]).all() and b[3:].all()
    assert set(extra_bb["metric_key"]) == set(keys[:9]) and set(extra_b["metric_key"]) == {keys[0]}
    assert extra_bb["mass"].notna().all()
    ext = pd.DataFrame({"metric_key": ["X"], "inchikey14": ["X"], "smiles": ["C"], "formula": ["CH4"], "mass": [16.0]})
    _, e2 = validation.mode_masks(cache, keys, split, "bb", ext)
    assert "X" in set(e2["metric_key"])
    assert validation.isomer_removed(cache.rows, keys, set()).sum() == 0


def test_mode_bb_removes_provenance_signature():
    cache, keys, split = _world()
    meta = features.RowMeta.from_cache(cache)
    out = {}
    for mode in ("b", "bb"):
        mask, extra = validation.mode_masks(cache, keys, split, mode)
        pool = features.build_pool(cache, mask, extra)
        out[mode] = lcli.bb_check(features.featurize(split.queries, pool, cache, meta))
    # b: изомеры ответа со спектрами, ответ — единственный pubchem_only = 1 & is_lit = 0 (утечка enveda_b)
    assert out["b"]["n_iso_with_spectra"] == 1 and out["b"]["answer_unique_signature"] == 1.0
    # bb: у ответа и изомеров одно происхождение
    assert out["bb"]["n_iso_with_spectra"] == 0 and out["bb"]["answer_unique_signature"] == 0.0
    assert out["bb"]["block_med"] == 3
