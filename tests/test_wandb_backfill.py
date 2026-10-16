"""scripts/wandb_backfill.py: разбор логов Kaggle (поток JSON, оборванный поток, текст), источники E1 FPNet / pvfp /
блок-гейт / псевдотест / LB на синтетических кусках и выгрузка через подменённый wandb (без сети)."""
import json
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import wandb_backfill as B  # noqa: E402


def kaggle_stream(chunks, truncate=False):
    """Лог кернела Kaggle: JSON-список {stream_name, time, data}, по записи на строку (как отдаёт `kernels output`)."""
    recs = [json.dumps({"stream_name": s, "time": float(i), "data": d}, ensure_ascii=False) for i, (s, d) in enumerate(chunks)]
    text = "[" + "\n,".join(recs) + "]"
    return text[: text.rfind("\n,") + 30] if truncate else text


# ---------- логи ----------

def test_log_lines_kaggle_stream_glues_chunks_per_stream():
    text = kaggle_stream([("stdout", "a 1\nb "), ("stderr", "warn\n"), ("stdout", "2\nc 3\n"), ("stdout", "tail")])
    assert B.log_lines(text) == ["a 1", "warn", "b 2", "c 3", "tail"]


def test_log_lines_truncated_stream_keeps_complete_records():
    text = kaggle_stream([("stdout", "x 1\n"), ("stdout", "y 2\n"), ("stdout", "z 3\n")], truncate=True)
    with pytest.raises(ValueError):
        json.loads(text)
    lines = B.log_lines(text)
    assert lines[:2] == ["x 1", "y 2"] and "z 3" not in lines


def test_log_lines_plain_text_starting_with_bracket():
    text = "[Data] train spectra 262,144 groups 58,987\n20:16:40 S0 step 50/400 ce 13.8\n"
    assert B.log_lines(text) == ["[Data] train spectra 262,144 groups 58,987", "20:16:40 S0 step 50/400 ce 13.8"]


def test_run_id_deterministic_and_safe():
    assert B.run_id("pvfp", "fp_single_ours") == "bf-pvfp-fp_single_ours"
    rid = B.run_id("pseudo", "имя с пробелами/и слэшем")
    assert rid == B.run_id("pseudo", "имя с пробелами/и слэшем") and len(rid) <= 64
    assert set(rid) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
    assert B.run_id("pseudo", "a/b") != B.run_id("pseudo", "a|b")


# ---------- E1 FPNet ----------

E1_LOG_H = """20:16:03 исключено структур по --exclude-keys: 2639 из 2528 ключей
[Data] train spectra 195,537 groups 43,927 pool 710,701 nbits 10226
20:16:39 H step 50/400 ce 13.8193 mse 1.2451 top1 0.0323 bce 2085.9625 gnorm 6.65 lr 7.23e-06 очередь 6 339 мс/шаг
20:16:54 H: 296 мс/шаг, план 400 шагов ≈ 0.03 ч
20:17:24 H step 200/400 ce 6.4604 mse 0.0712 top1 0.0398 bce 2196.7102 gnorm 6.87 lr 1.54e-05 очередь 6 309 мс/шаг
20:17:25 H eval single 0.1122, f_single 0.2475, wmrr 0.1124, fmrr 0.2477, step 200, minutes 1.4000
20:17:26 H: лучший wmrr 0.1124 на шаге 200 → holdout_H.pt
20:17:27 X step 250/400 ce 1.0 mse 1.0 top1 0.9 bce 1.0 gnorm 1.0 lr 1e-05 очередь 6 300 мс/шаг
"""


def test_parse_e1_train_log():
    train, evals = B.parse_e1_train_log(E1_LOG_H.splitlines(), "H")
    assert sorted(train) == [50, 200]
    assert train[50] == {"ce": 13.8193, "mse": 1.2451, "top1": 0.0323, "bce": 2085.9625, "gnorm": 6.65, "lr": 7.23e-06,
                         "queue": 6, "ms_per_step": 339, "steps_total": 400}
    assert evals == {200: {"single": 0.1122, "f_single": 0.2475, "wmrr": 0.1124, "fmrr": 0.2477, "minutes": 1.4}}
    assert 250 in B.parse_e1_train_log(E1_LOG_H.splitlines())[0]  # без имени — все задания


def _e1_dir(tmp_path):
    d = tmp_path / "e1dev"
    (d / "H").mkdir(parents=True)
    (d / "train_H.log").write_text(E1_LOG_H)
    # S0: лога задания нет, строки только в логе кернела с префиксом «train_S0.log »
    (d / "casmi-e1fpnet-dev.log").write_text(kaggle_stream([
        ("stdout", "[0s] gpu: ['Tesla T4']\n"),
        ("stdout", "train_S0.log 20:16:40 S0 step 50/400 ce 13.8861 mse 1.2489 top1 0.0308 bce 2084.4630 gnorm 6.60 "
                   "lr 7.23e-06 очередь 6 345 мс/шаг\n"),
        ("stdout", "train_S0.log 20:17:28 S0 eval single 0.1403, wmrr 0.1398, step 200, minutes 1.4\n")]))
    (d / "H" / "holdout_H.json").write_text(json.dumps({
        "name": "H", "best_wmrr": 0.11573, "best_step": 200, "step": 400, "select": "wmrr", "cut": False,
        "final": {"wmrr": 0.11573, "step": 400}, "recipe": {"lr": 0.0003, "tau": 25.28},
        "history": [{"single": 0.112222, "wmrr": 0.112371, "step": 200, "minutes": 1.4}]}))
    (d / "e1_run.json").write_text(json.dumps({
        "jobs": [{"name": "H", "args": "--steps 400 --exclude-keys @splits"}, {"name": "S0", "args": "--steps 400"}],
        "rcs": {"H": 0, "S0": 0}, "contract": {"H": {"step": 400, "steps_planned": 400, "cut": False}}}))
    (d / "e1_parity.json").write_text(json.dumps({
        "info": {"n_mol": 140, "truth_in_pool": 123},
        "results": {"H": {"mol_window": 0.39, "mol_formula": 0.71, "n_mol": 140,
                          "mol_window_by_contributor": {"EAWAG": [0.3892, 84], "MLU": [0.5393, 35]}},
                    "S0": {"mol_window": 0.38, "mol_formula": 0.70, "n_mol": 140},
                    "full1": {"mol_window": 0.69, "mol_formula": 0.78, "n_mol": 140}},
        "gate": {"H=full1": {"ok": False, "rows": []}}}))
    return d


def test_e1_specs(tmp_path):
    specs = {s["name"]: s for s in B.e1_specs(_e1_dir(tmp_path), ["x"])}
    assert set(specs) == {"e1fpnet_dev_H", "e1fpnet_dev_S0"}
    h = specs["e1fpnet_dev_H"]
    assert h["group"] == "e1fpnet-dev" and h["tags"] == ["e1fpnet", "backfill", "x"]
    assert list(h["history"]) == [50, 200]
    assert h["history"][200]["train/ce"] == 6.4604 and h["history"][200]["val/wmrr"] == 0.112371  # json точнее лога
    s = h["summary"]
    assert s["best_wmrr"] == 0.11573 and s["final/wmrr"] == 0.11573 and s["parity/mol_window"] == 0.39
    assert s["parity/contrib/EAWAG"] == 0.3892 and s["parity/contrib_n/EAWAG"] == 84
    assert s["ref/full1/mol_window"] == 0.69 and s["vs_full1/mol_window"] == pytest.approx(0.39 - 0.69)
    assert s["parity/gate_ok"] is False and s["contract/steps_planned"] == 400 and s["rc"] == 0
    assert "ref/S0/mol_window" not in s  # другое задание — не эталон
    assert h["config"]["args"] == "--steps 400 --exclude-keys @splits" and h["config"]["lr"] == 0.0003
    assert h["tables"]["parity"][1][2] == ["full1", "ref", 0.69, 0.78, None, None, None, None, 140]
    s0 = specs["e1fpnet_dev_S0"]
    assert s0["history"][50]["train/ce"] == 13.8861 and s0["history"][200]["val/wmrr"] == 0.1398


# ---------- prvsiyan FPNet ----------

PV_LOG = """device cuda
nbits=6930 pool=712199 train=2456860 val=71372
params 36.0M
step 0 bce 0.6971 ctr 4.1625 top1 0.031 lr 0.00e+00 2s 158 spec/s
step 1800 bce 0.3836 ctr 2.5245 top1 0.396 lr 2.70e-04 657s 701 spec/s
  VAL step 1999 bce 0.4091 hardneg-top1 0.293  <- best
step 2000 bce 0.3872 ctr 2.4213 top1 0.421 lr 3.00e-04 734s 698 spec/s
  VAL step 3999 bce 0.4210 hardneg-top1 0.280
time budget reached; keeping best-val checkpoint
done. best hardneg-top1 = 0.293
"""


def test_parse_pvfp_log():
    train, val, meta = B.parse_pvfp_log(PV_LOG.splitlines())
    assert sorted(train) == [0, 1800, 2000]
    assert train[2000] == {"bce": 0.3872, "ctr": 2.4213, "top1": 0.421, "lr": 3e-04, "elapsed_s": 734, "spec_per_s": 698}
    assert val == {2000: {"bce": 0.4091, "hardneg_top1": 0.293, "best": 1}, 4000: {"bce": 0.421, "hardneg_top1": 0.28,
                                                                                  "best": 0}}
    assert meta == {"nbits": 6930, "pool": 712199, "train": 2456860, "val": 71372, "params_m": 36.0,
                    "time_budget_reached": True, "best_hardneg_top1_log": 0.293}


def test_parse_pvfp_final():
    f = B.parse_pvfp_final(["[  6668s] ИТОГ fp_single_ours: hardneg-top1 0.471 (шаг 12000), критерий ≥ 0.43 → PASS; "
                            "файл fp_single_ours.pt", "[  6668s] ИТОГ m2: hardneg-top1 0.40 (шаг 8), критерий ≥ 0.47 → FAIL"])
    assert f == {"fp_single_ours": {"hardneg_top1": 0.471, "step": 12000, "criterion": 0.43, "verdict": "PASS",
                                    "file": "fp_single_ours.pt"},
                 "m2": {"hardneg_top1": 0.4, "step": 8, "criterion": 0.47, "verdict": "FAIL"}}


def test_pvfp_specs_log_file_kernel_prefix_and_summary_fallback(tmp_path):
    d = tmp_path / "pvtrain"
    d.mkdir()
    (d / "fp_a.log").write_text(PV_LOG)
    (d / "casmi-pvfp-train.log").write_text(kaggle_stream([
        ("stdout", "fp_b step 0 bce 0.6963 ctr 4.1599 top1 0.027 lr 0.00e+00 1s 256 spec/s\n"),
        ("stdout", "fp_b   VAL step 1999 bce 0.4122 hardneg-top1 0.374  <- best\n"),
        ("stdout", "[  6668s] ИТОГ fp_a: hardneg-top1 0.293 (шаг 2000), критерий ≥ 0.25 → PASS; файл fp_a.pt\n")]))
    (d / "pvfp_summary.json").write_text(json.dumps({
        "fp_a": {"rc": 0, "args": ["--merge_p", "0.0", "--max_minutes", "110.0"], "criterion": 0.25, "best_step": 2000,
                 "best_hardneg_top1": 0.293, "passed": True, "history": [[2000, 0.293]]},
        "fp_c": {"rc": 1, "args": [], "history": [[2000, 0.1], [4000, 0.2]]}}))
    specs = {s["name"]: s for s in B.pvfp_specs(d)}
    assert set(specs) == {"fp_a", "fp_b", "fp_c"} and all(s["group"] == "pvfp" for s in specs.values())
    a = specs["fp_a"]
    assert a["summary"]["verdict"] == "PASS" and a["summary"]["final/hardneg_top1"] == 0.293
    assert a["summary"]["passed"] is True and a["summary"]["train_steps"] == 2000
    assert a["config"]["merge_p"] == 0.0 and a["config"]["max_minutes"] == 110.0 and a["config"]["nbits"] == 6930
    assert a["history"][2000]["val/hardneg_top1"] == 0.293 and a["history"][2000]["train/top1"] == 0.421
    assert specs["fp_b"]["history"][2000] == {"val/bce": 0.4122, "val/hardneg_top1": 0.374, "val/best": 1}
    c = specs["fp_c"]  # нет лога — кривая валидации из pvfp_summary.json
    assert c["history"] == {2000: {"val/hardneg_top1": 0.1}, 4000: {"val/hardneg_top1": 0.2}}
    assert c["summary"]["best_hardneg_top1"] == 0.2 and c["summary"]["best_step"] == 4000


# ---------- блок-гейт ----------

BC_LOG = [
    "  lgb:core:mix: OOF ΔRR +0.00018 (макс +0.00018) при δ 0.1 τ 0.2, починок 6 / поломок 2, смена топ-1 0.001",
    "  clogit: OOF ΔRR +0.00011; разброс сидов LGB 0.00013 при среднем +0.00010 → clogit",
    "  только провенанс: OOF ΔRR -0.00013; доля прироста BC там, где выигрывает и она: 0.00",
    "BCC: clogit, δ 0.05 τ 0.2, OOF ΔRR +0.00011, смена топ-1 0.002 (471s)",
    "| сплит_режим | n | MRR A4R | MRR +BC | Δ | 95% ДИ | починок | поломок | топ-1 % | откат ничьих | ECE |",
    "| enveda_a | 1500 | 0.9440 | 0.9443 | +0.0003 | [+0.0000, +0.0010] | 1 | 0 | 0.1 | 0 | 0.028 |",
    "| npx_c | 250 | 0.8388 | 0.8368 | -0.0020 | [-0.0060, +0.0000] | 0 | 1 | 0.4 | 0 | 0.020 |",
    "| all_ac | 5056 | +0.0000 | [-0.0004, +0.0004] | 2 | 2 |",
    "| enveda_a | 1 | 0 | 0 | +0.0003 |",
    "M1: NO-GO (M2/M3 — отдельно)",
]


def test_parse_bc_log():
    r = B.parse_bc_log(BC_LOG)
    assert r["oof"]["lgb:core:mix"] == {"gain": 0.00018, "gain_max": 0.00018, "delta": 0.1, "tau": 0.2, "fix": 6, "brk": 2,
                                        "top1_rate": 0.001}
    assert r["oof"]["clogit"] == {"gain": 0.00011} and r["oof"]["prov"] == {"gain": -0.00013}
    assert r["selected"] == {"core": "BCC", "model_kind": "clogit", "delta": 0.05, "tau": 0.2, "gain": 0.00011,
                             "top1_rate": 0.002}
    assert r["m1"] == {"enveda_a": {"n": 1500, "mrr0": 0.944, "mrr1": 0.9443, "delta": 0.0003, "ci_lo": 0.0, "ci_hi": 0.001,
                                    "fix": 1, "brk": 0},
                       "npx_c": {"n": 250, "mrr0": 0.8388, "mrr1": 0.8368, "delta": -0.002, "ci_lo": -0.006, "ci_hi": 0.0,
                                 "fix": 0, "brk": 1}}
    assert r["verdict"] == "NO-GO"


def test_bc_specs_json_and_log_only(tmp_path):
    d = tmp_path / "bccore"
    (d / "art" / "results").mkdir(parents=True)
    (d / "casmi-train-bccore.log").write_text(kaggle_stream([("stdout", ln + "\n") for ln in BC_LOG]))
    only_log = B.bc_specs(d)  # json ещё нет — всё из лога
    assert [s["name"] for s in only_log] == ["BCC"]
    s = only_log[0]["summary"]
    assert s["oof/lgb:core:mix/gain"] == 0.00018 and s["oof/selected/gain"] == 0.00011 and s["m1_verdict"] == "NO-GO"
    assert s["m1/npx_c/delta"] == -0.002
    res = d / "art" / "results"
    (res / "bc_train_BCC.json").write_text(json.dumps({
        "model_kind": "clogit", "bc_tag": "bc1", "base": "A4R", "n_rows": 10,
        "oof": {"gain": 0.000107, "delta": 0.05, "tau": 0.2, "fix": 11, "brk": 6},
        "candidates": [{"name": "lgb:core:e", "gain": 0.00025, "fix": 32, "brk": 9}],
        "clogit": {"gain": 0.000107}, "prov": {"gain": -0.000131, "overlap": 0.0}}))
    (res / "bc_eval_BCC.json").write_text(json.dumps({
        "core": "BCC", "calib": {"delta": 0.0, "ci": [-0.0005, 0.0005], "weights": {"npx_a": 0.036}},
        "scenarios": {"enveda_a": {"n": 1500, "mrr0": 0.944, "mrr1": 0.9443, "delta": 0.0003, "ci": [0.0, 0.001],
                                   "fix": 1, "brk": 0, "precision": 1.0, "ece": 0.028, "transitions": {"table": {}}}},
        "strata": {"all_ac": {"n": 5056, "delta": 0.0, "ci": [-0.0004, 0.0004], "fix": 2, "brk": 2}},
        "criteria": {"calib_delta>=+0.002": False, "every_split_mode>=-0.005": True, "no_prov_shortcut": None},
        "m1_go": False, "m1_verdict": "NO-GO"}))
    sp = B.bc_specs(d)[0]
    s = sp["summary"]
    assert sp["group"] == "blockgate" and "backfill" in sp["tags"]
    assert s["oof/selected/gain"] == 0.000107 and s["oof/lgb:core:e/gain"] == 0.00025 and s["oof/prov/gain"] == -0.000131
    assert s["oof/lgb:core:mix/gain"] == 0.00018  # вариант только из лога
    assert s["m1/enveda_a/ci_hi"] == 0.001 and "m1/npx_c/delta" not in s  # json главнее лога
    assert s["strata/all_ac/ci_lo"] == -0.0004 and s["calib/ci_hi"] == 0.0005
    assert s["criteria/calib_delta>=+0.002"] is False and "criteria/no_prov_shortcut" not in s
    assert s["m1_go"] is False and s["m1_verdict"] == "NO-GO" and sp["config"]["base"] == "A4R"
    cols, rows = sp["tables"]["m1"]
    assert cols[:5] == ["split_mode", "n", "mrr0", "mrr1", "delta"] and rows[0][:2] == ["enveda_a", 1500]
    assert [b[0] for b in sp["bars"]] == ["oof_variants", "m1"]
    assert sp["tables"]["criteria"][1][-1] == ["no_prov_shortcut", None]


# ---------- псевдотест ----------

def _decomp(tmp_path, sub="min0p", name="decomp.json"):
    p = tmp_path / sub / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "mrr_official": 0.66, "mrr_control_official": None, "n": 3,
        "molecules": [{"molecule_id": "a", "cls": "R1"}, {"molecule_id": "b", "cls": "ISO"}, {"molecule_id": "c", "cls": "ISO"}],
        "tables": {
            "classes": [{"класс": "R1", "n": 1, "доля": 0.33, "MRR-вклад": 0.33, "потеря": 0.0},
                        {"класс": "ISO", "n": 2, "доля": 0.67, "MRR-вклад": 0.33, "потеря": 0.33, "ср. RR в классе": 0.5}],
            "oracles": [{"оракул": "изомеры идеально / топ-25", "MRR": 1.0, "Δ к текущему": 0.34}],
            "by_contributor": [{"contributor": "EAWAG", "n": 3, "MRR": 0.66, "потеря всего": 0.34}],
            "pinned": [{"x": "a", "y": [1, 2]}]}}))
    return p


def test_pseudo_spec(tmp_path):
    sp = B.pseudo_spec(_decomp(tmp_path), tags=["t"])
    assert sp["name"] == "min0p" and sp["group"] == "pseudo" and sp["tags"] == ["pseudo", "backfill", "t"]
    s = sp["summary"]
    assert s["mrr_official"] == 0.66 and "mrr_control_official" not in s and s["n"] == 3
    assert s["cls/ISO/n"] == 2 and s["cls/ISO/loss"] == 0.33 and s["cls/ISO/rr_mean"] == 0.5 and s["cls/R1/share"] == 0.33
    assert s["oracle/изомеры идеально | топ-25/mrr"] == 1.0 and s["oracle/изомеры идеально | топ-25/delta"] == 0.34
    assert s["contrib/EAWAG/mrr"] == 0.66 and s["contrib/EAWAG/loss"] == 0.34
    assert sp["tables"]["pinned"] == (["x", "y"], [["a", "[1, 2]"]])
    assert [b[0] for b in sp["bars"]] == ["classes", "oracles"]
    p2 = _decomp(tmp_path, ".", "decomp_pseudo.json")
    assert B.pseudo_spec(p2)["name"] == "decomp_pseudo"
    assert B._pseudo_name(f"e006={p2}") == ("e006", p2) and B._pseudo_name(str(p2)) == (None, p2)
    bad = tmp_path / "bad.json"
    bad.write_text("{не json")
    assert B.pseudo_spec(bad) is None


# ---------- лидерборд ----------

SUBS = [
    {"ref": 3, "date": "2026-10-02T12:00:00.000Z", "description": "c", "publicScore": "0.300", "status": "COMPLETE",
     "submittedBy": "kratosyan", "url": "/code/kratosyan/k3?scriptVersionId=3"},
    {"ref": 1, "date": "2026-10-01T00:00:00Z", "description": "a", "publicScore": "0.250", "status": "COMPLETE",
     "submittedBy": "zoli800", "url": "/code/zoli800/k1?scriptVersionId=1"},
    {"ref": 2, "date": "2026-10-01T12:00:00Z", "description": "b", "publicScore": "", "status": "ERROR",
     "submittedBy": "kratosyan", "url": ""},
    {"ref": 3, "date": "2026-10-02T12:00:00.000Z", "description": "c", "publicScore": "0.300", "status": "COMPLETE",
     "submittedBy": "kratosyan", "url": "/code/kratosyan/k3?scriptVersionId=3"},
    {"ref": 4, "date": "2026-10-03T00:00:00Z", "description": "d", "public_score": 0.28, "status": "COMPLETE",
     "submitted_by": "kartu72", "url": None},
]


def test_lb_rows():
    rows = B.lb_rows(SUBS)
    assert [r["ref"] for r in rows] == [1, 2, 3, 4]  # дубль ref=3 схлопнут, порядок по времени
    assert [r["public_score"] for r in rows] == [0.25, None, 0.3, 0.28]
    assert [r["best_so_far"] for r in rows] == [0.25, None, 0.3, 0.3]
    assert [r["day"] for r in rows] == [0.0, 0.5, 1.5, 2.0]
    assert rows[0]["kernel_url"] == "https://www.kaggle.com/code/zoli800/k1?scriptVersionId=1" and rows[1]["kernel_url"] == ""
    assert rows[0]["date"] == "2026-10-01 00:00" and rows[3]["submitted_by"] == "kartu72" and rows[1]["status"] == "ERROR"


def test_lb_spec_appends_only_new_points():
    rows = B.lb_rows(SUBS)
    sp = B.lb_spec(rows)
    assert sp["id"] == "lb-history" and sp["resume"] == "allow" and sp["group"] == "lb"
    assert [h["lb/public_score"] for h in sp["history"]] == [0.25, 0.3, 0.28]
    s = sp["summary"]
    assert s["lb/n_submissions"] == 4 and s["lb/n_scored"] == 3 and s["lb/best_public"] == 0.3 and s["lb/idx"] == 2
    assert s["lb/best_by"] == "kratosyan" and s["lb/by/kratosyan/n"] == 2 and s["lb/by/zoli800/best"] == 0.25
    name, typ, key, (cols, data), meta = sp["artifacts"][0]
    assert (name, typ, cols) == ("lb_submissions", "dataset", B.LB_COLS) and len(data) == 4 and meta["best_public"] == 0.3
    assert sp["line"] == ([0.0, 1.5, 2.0], [0.25, 0.3, 0.28], [0.25, 0.3, 0.3])
    assert [h["lb/idx"] for h in B.lb_spec(rows, last_idx=1)["history"]] == [2]  # повтор: только новые точки


# ---------- выгрузка (подменённый wandb) ----------

class FakeRun:
    def __init__(self, **kw):
        self.kw, self.logs, self.summary, self.defined, self.artifacts = kw, [], {}, [], []
        self.url = f"https://wandb.ai/e/p/runs/{kw['id']}"
        self.dir = str(pathlib.Path(kw["dir"]) / "wandb" / f"run-{kw['id']}" / "files")
        pathlib.Path(self.dir).mkdir(parents=True)
        self.finished = False

    def log(self, d, step=None):
        self.logs.append((step, dict(d)))

    def define_metric(self, name, step_metric=None):
        self.defined.append((name, step_metric))

    def log_artifact(self, a):
        self.artifacts.append(a)

    def finish(self):
        self.finished = True


@pytest.fixture
def fake_wandb(monkeypatch):
    runs = []
    m = types.ModuleType("wandb")
    m.Settings = lambda **kw: kw
    m.Table = lambda columns, data, allow_mixed_types=False: ("table", tuple(columns), len(data))
    m.plot = types.SimpleNamespace(bar=lambda t, x, y, title="": ("bar", x, y),
                                   line_series=lambda **kw: ("line_series", tuple(kw["keys"])))

    class Artifact:
        def __init__(self, name, type, metadata=None):
            self.name, self.type, self.metadata, self.items = name, type, metadata, {}

        def add(self, obj, key):
            self.items[key] = obj
    m.Artifact = Artifact

    def init(**kw):
        runs.append(FakeRun(**kw))
        return runs[-1]
    m.init = init
    monkeypatch.setitem(sys.modules, "wandb", m)
    return runs


def test_upload_history_tables_summary_and_cleanup(tmp_path, fake_wandb):
    up = B.Uploader("casmi26", "e", "online")
    up.dir = str(tmp_path)
    up.existing = lambda rid: None
    sp = B._spec("BCC", "blockgate", ["blockgate", "backfill", "backfill"], {"a": 1}, {"x": 0.5, "s": "NO-GO", "n": None},
                 {200: {"val/w": 0.2}, 50: {"train/ce": 1.0, "flag": True}}, {"m1": (["split_mode", "delta"], [["a", 0.1]])},
                 [("m1", "split_mode", "delta", "t")])
    url = up.upload(sp)
    run = fake_wandb[0]
    assert url == "https://wandb.ai/e/p/runs/bf-blockgate-BCC" and run.kw["id"] == "bf-blockgate-BCC"
    assert run.kw["resume"] == "never" and run.kw["tags"] == ["blockgate", "backfill"] and run.kw["mode"] == "online"
    assert [s for s, _ in run.logs] == [50, 200]  # шаги по возрастанию, таблицы и графики — на последнем
    assert run.logs[0][1] == {"train/ce": 1.0}
    assert set(run.logs[1][1]) == {"val/w", "tables/m1", "charts/m1_delta"}
    assert run.summary == {"x": 0.5, "s": "NO-GO"} and run.finished
    assert not pathlib.Path(run.dir).parent.exists()  # локальные файлы онлайн-прогона удалены
    assert up.urls == [("blockgate", "BCC", url)]


def test_upload_skips_existing_and_force_makes_new_id(tmp_path, fake_wandb):
    old = types.SimpleNamespace(url="https://wandb.ai/e/p/runs/bf-pvfp-m")
    up = B.Uploader("casmi26", "e", "online")
    up.dir = str(tmp_path)
    up.existing = lambda rid: old
    sp = B._spec("m", "pvfp", ["pvfp"], {}, {"x": 1.0}, {1: {"a": 1.0}})
    assert up.upload(sp) == old.url and fake_wandb == []
    up.force = True
    up.upload(sp)
    assert fake_wandb[0].kw["id"].startswith("bf-pvfp-m-") and fake_wandb[0].kw["id"] != "bf-pvfp-m"


def test_upload_lb_resumes_same_run_with_artifact(tmp_path, fake_wandb):
    up = B.Uploader("casmi26", "e", "online")
    up.dir = str(tmp_path)
    up.existing = lambda rid: pytest.fail("lb-history продолжается без проверки дублей")
    up.upload(B.lb_spec(B.lb_rows(SUBS), last_idx=0))
    run = fake_wandb[0]
    assert run.kw["id"] == "lb-history" and run.kw["resume"] == "allow"
    assert ("lb/public_score", "lb/day") in run.defined
    assert [s for s, _ in run.logs] == [None, None, None]  # 2 новые точки + таблица с графиком, шаги W&B по порядку
    assert [d["lb/idx"] for _, d in run.logs[:2]] == [1, 2]
    assert set(run.logs[2][1]) == {"lb/submissions", "charts/public_score_by_day"}
    art = run.artifacts[0]
    assert art.name == "lb_submissions" and art.items["lb_submissions"][2] == 4 and run.summary["lb/best_public"] == 0.3


def test_dry_run_touches_nothing(fake_wandb, capsys):
    up = B.Uploader("casmi26", "e", "online", dry_run=True)
    assert up.upload(B._spec("m", "g", [], {}, {"x": 1.0}, {1: {"a": 1.0}})) is None
    assert fake_wandb == [] and "[dry-run] g/m" in capsys.readouterr().out
