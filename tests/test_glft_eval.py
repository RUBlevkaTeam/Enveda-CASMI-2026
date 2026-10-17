"""Трек B, оценка GLACIER (casmi.glft.evaluate, scripts/glft_eval.py): iso-MRR в блоке формулы ответа, перестановки K0,
бутстреп, ворота K0 / G5 и сквозной прогон на игрушечных артефактах bc-build (мир test_ltr_bc)."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import glft_eval  # noqa: E402

from casmi.glft import evaluate as ev  # noqa: E402
from test_ltr_bc import build, fake_gl, gl_valid_pairs, world  # noqa: E402,F401  (world — фикстура)


# ---------------- iso-MRR одной молекулы ----------------

def test_iso_molecule_ranks_ties_and_swap():
    # окно: формы 1,1,2,1,1,1; ответ — строка 3 (форма 1); у строки 4 скора нет
    lab = np.array([0, 0, 0, 1, 0, 0])
    forms = np.array([1, 1, 2, 1, 1, 1])
    wr = np.arange(1, 7)
    g = np.array([0.9, 0.5, 0.99, 0.5, np.nan, 0.1])
    r = ev.iso_molecule(lab, forms, wr, g)
    assert r["status"] == "ok" and r["n_block"] == 5 and r["n_cov"] == 4
    # конкуренты 0.9, 0.5, 0.1: выше один (0.9), ничья с 0.5 → места 2 и 3
    assert r["rr_gl"] == pytest.approx((1 / 2 + 1 / 3) / 2)
    # A4R: ответ на месте 4 окна, среди покрытых членов выше строки 0 и 1 → место 3
    assert r["rr_a4r"] == pytest.approx(1 / 3)
    assert r["rr_rand"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    # перестановка K0: ближайший выше — 0.9 (строка 0); после неё ответ первый
    assert (r["swap_a"], r["swap_j"]) == (3, 0)
    assert r["gain"] == pytest.approx(1.0 - r["rr_gl"])
    # ответ без скора, без покрытых конкурентов, без ответа
    assert ev.iso_molecule(lab, forms, wr, np.where(np.arange(6) == 3, np.nan, g))["status"] == "ans_uncovered"
    assert ev.iso_molecule(lab, forms, wr, np.array([np.nan, np.nan, 1, 0.3, np.nan, np.nan]))["status"] == "single"
    assert ev.iso_molecule(np.zeros(6), forms, wr, g)["status"] == "no_answer"
    # ответ уже первый — перестановки нет
    top = ev.iso_molecule(lab, forms, wr, np.array([0.1, 0.2, 0.0, 0.8, np.nan, 0.3]))
    assert top["rr_gl"] == 1.0 and top["swap_a"] == -1 and top["gain"] == 0.0


def test_iso_two_answer_rows_use_best_and_skip_each_other():
    # два ряда ответа (таутомерный дубль ключа): берётся лучший скор, второй ряд ответа не конкурент
    lab = np.array([1, 0, 1, 0])
    forms = np.ones(4, int)
    r = ev.iso_molecule(lab, forms, np.arange(1, 5), np.array([0.2, 0.5, 0.7, 0.1]))
    assert r["status"] == "ok" and r["rr_gl"] == 1.0 and r["rr_a4r"] == 1.0
    assert r["rr_rand"] == pytest.approx(ev.harmonic_rand(3))


def _toy_window(n_mol=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_mol):
        k = int(rng.integers(3, 9))
        ans = int(rng.integers(k))
        for j in range(k):
            rows.append({"molecule_id": f"m{i}", "_q": f"m{i}", "_wrank": j + 1, "_form": 1, "label": int(j == ans),
                         "_row": len(rows)})
    win = pd.DataFrame(rows)
    glw = rng.random(len(win))
    return win, glw


def test_k0_rate_and_improve_scores_hit_target():
    win, glw = _toy_window()
    iso = ev.iso_per_molecule(win, glw)
    assert (iso["status"] == "ok").all()
    base = iso["rr_gl"].mean()
    q = ev.k0_rate(iso, 0.03)
    assert 0 < q < 1
    got = []
    for s in range(40):
        g2 = ev.improve_scores(glw, iso, q, np.random.default_rng(s))
        # набор значений каждой молекулы тот же (масштаб z не меняется)
        assert np.allclose(np.sort(g2), np.sort(glw))
        got.append(ev.iso_per_molecule(win, g2)["rr_gl"].mean() - base)
    assert np.mean(got) == pytest.approx(0.03, abs=0.004)
    # q = 1 — каждая молекула не на первом месте поднимается
    g1 = ev.improve_scores(glw, iso, 1.0, np.random.default_rng(0))
    iso1 = ev.iso_per_molecule(win, g1)
    assert iso1["rr_gl"].mean() - base == pytest.approx(iso["gain"].mean())
    assert ev.k0_rate(iso.assign(gain=0.0), 0.03) == 0.0


def test_boot_and_delta_row():
    d = np.array([1.0, 0.0, 0.5, 0.5])
    m, lo, hi = ev.boot_mean(d, ["a", "a", "b", "c"], n_boot=300)
    assert m == pytest.approx(0.5) and lo <= m <= hi
    assert ev.boot_mean([], None) == (None, None, None)
    r = ev.delta_row([1, 0.5, 0.2, 1], [0.5, 1, 1, 1])
    assert (r["fix"], r["brk"], r["n"]) == (2, 1, 4) and r["delta"] == pytest.approx(0.2)


def test_sumce_molecules():
    q = pd.DataFrame({"molecule_id": ["a", "a", "b", "c", "d"],
                      "adduct": ["[M+H]+", "[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"],
                      "collision_energy_ev": [[20.0], [20.0, 40.0, 60.0], [40.0], [20.0, 40.0, 60.0], None],
                      "collision_energy_orig": ["20", "20,40,60", "40", "20,40,60", "20,40,60"]})
    assert ev.sumce_molecules(q) == {"a", "d"}          # c — не [M+H]+ (вход GL)
    assert ev.is_summed_ce(np.array([20.0, 40.0])) and not ev.is_summed_ce([40.0], "40")


def test_k0_and_final_verdicts():
    assert ev.k0_verdict({"calib": 0.0005, "npx_c": 0.001, "enveda_bb": 0.002})["verdict"] == "KILL"
    assert ev.k0_verdict({"calib": 0.0005, "npx_c": 0.001, "enveda_bb": 0.02})["verdict"] == "PASS"
    assert ev.k0_verdict({"calib": 0.0005, "npx_c": None, "enveda_bb": 0.0})["verdict"] == "INCOMPLETE"
    # NP-OUT: при +0.05 сквозная Δ ≤ 0 — ветка GO-NP закрыта, остаётся GO-T
    k = ev.k0_verdict({"calib": 0.002, "npx_c": 0.0, "enveda_bb": 0.0}, {"0.03": -0.001, "0.05": 0.0})
    assert k["verdict"] == "PASS" and k["go_np_reachable"] is False and k["branches"] == ["GO-T"]
    k = ev.k0_verdict({"calib": 0.002, "npx_c": 0.0, "enveda_bb": 0.0}, {"0.05": 0.004})
    assert k["go_np_reachable"] is True and k["branches"] == ["GO-NP", "GO-T"]
    assert ev.k0_verdict({"calib": 0.002}, {})["go_np_reachable"] is None
    good = {"np_out": (0.02, 0.004), "tims": {"enveda_bb": (0.03, 0.01), "V2-A": (0.025, 0.01)}, "calib": 0.001,
            "npx_c": 0.0, "enveda_bb": 0.01, "mode_a": 0.0, "pseudo": 0.0}
    assert ev.final_verdict(good)["verdict"] == "GO-NP"
    t_only = {**good, "np_out": (0.0, -0.01)}
    assert ev.final_verdict(t_only)["verdict"] == "GO-T"
    assert ev.final_verdict({**t_only, "tims": {"enveda_bb": (0.01, 0.001)}})["verdict"] == "NO-GO"
    assert ev.final_verdict({**good, "pseudo": None})["verdict"] == "INCOMPLETE"
    assert ev.final_verdict({**good, "np_out": (-0.01, -0.03)})["verdict"] == "NO-GO"      # вред на NP
    assert ev.final_verdict({**good, "tims": {}})["verdict"] == "INCOMPLETE"
    # ветка GO-NP закрыта на K0: те же числа — только GO-T; None — не учитывается
    assert ev.final_verdict({**good, "go_np_reachable": False})["verdict"] == "GO-T"
    assert ev.final_verdict({**good, "go_np_reachable": None})["verdict"] == "GO-NP"


# ---------------- сквозной прогон на артефактах bc-build ----------------

def _scores(art, bdir, path, noise, seed, bid):
    g = gl_valid_pairs(art, bdir)
    g["gl"] = g["label"] + np.random.default_rng(seed).normal(0, noise, len(g))
    g["build"] = bid
    g.drop(columns="label").to_parquet(path, index=False)
    return path


def test_glft_eval_end_to_end(world, capsys):
    art = world["art"]
    bdir = build(world)
    bid = json.loads((bdir / "meta.json").read_text())["train"]["build_id"]
    base = _scores(art, bdir, art / "bc" / "gl_base.parquet", 0.8, 1, bid)
    new = _scores(art, bdir, art / "bc" / "gl_new.parquet", 0.2, 2, bid)
    s = glft_eval.main(["eval", "--bc-tag", "b1", "--gl", str(base), "--gl-new", str(new), "--k0", "--k0-targets",
                        "0.03", "--k0-seeds", "3", "--n-boot", "100", "--name", "t", "--pseudo-delta", "0.0"])
    out = capsys.readouterr().out
    assert "GLACIER на окнах A4R" in out and "K0" in out and "Итог G5" in out
    res = json.loads((art / "results" / "glft_t.json").read_text())
    assert set(res["scenarios"]) == {"sv_a", "sv_c", "sv_bb"}
    assert set(res["calib"]) == {"GLb-A4R", "GLn-GLb", "K0_0.03-GLb"} and res["k0"]["verdict"] in ("PASS", "INCOMPLETE")
    assert res["final"]["verdict"] in ("GO-NP", "GO-T", "NO-GO", "INCOMPLETE")
    pm = pd.read_parquet(art / "results" / "glft_t_mol.parquet")
    assert len(pm) == 72 and {"rr_A4R", "rr_GLb", "rr_GLn", "rr_K0_0.03", "b_rr_gl", "n_rr_gl"} <= set(pm.columns)
    # выравнивание меток: строка ответа окна (метка 1) — SMILES ответа сплита
    sp = world["split"]
    _, sets = glft_eval.load_inputs(art, "b1", None, ["a", "c"])
    for key, e, win, mol, smi in sets:
        lab = win["label"].to_numpy() > 0
        got = dict(zip(win["molecule_id"].to_numpy()[lab], np.asarray(smi, dtype=object)[lab]))
        assert got and all(sp.answers[m] == s_ for m, s_ in got.items()), key
    # новый набор (меньше шума) лучше по iso-MRR: сравнение на одних молекулах
    for k, r in res["scenarios"].items():
        c = r["iso"]["new_vs_base"]
        assert c["n"] > 0 and c["delta"] >= 0, k
    # iso-MRR базы считается по скорам GL (а не по меткам): у оценённых молекул rr_gl в (0, 1]
    ok = pm["b_status"] == "ok"
    assert ok.any() and pm.loc[ok, "b_rr_gl"].between(0, 1).all()
    # K0: смоделированный прирост iso-MRR около цели (q ≤ 1), сквозная Δ посчитана
    for k, r in res["scenarios"].items():
        assert r["k0_q"]["0.03"] <= 1.0 and "K0_0.03-GLb" in r["e2e"]
    # итог G5 с бенчем V2: P1 — по V2-B, P2 — ещё V2-A; V1 NP-OUT здесь нет — подтверждение знака не определено
    v2 = {"splits": {"V2-A": {"cmp": {"n": 50, "delta": 0.03, "ci": [0.01, 0.05]}},
                     "V2-B": {"cmp": {"n": 50, "delta": 0.02, "ci": [0.005, 0.04]}}}}
    (art / "results" / "v2.json").write_text(json.dumps(v2))
    s2 = glft_eval.main(["eval", "--bc-tag", "b1", "--gl", str(base), "--gl-new", str(new), "--n-boot", "50",
                         "--name", "t2", "--pseudo-delta", "0.0", "--v2-json", str(art / "results" / "v2.json")])
    f = s2["final"]
    assert f["inputs"]["np_out"] == (0.02, 0.005) and "V2-A" in f["inputs"]["tims"] and f["basis"].startswith("V2")
    assert f["go_np"]["P1 V1 NP-OUT>=0"] is None and f["verdict"] in ("GO-T", "INCOMPLETE", "NO-GO")
    # манифест данных: сплит sv исключался (хэш ключей сверен), отложенная библиотека gnps — страт lho у молекул sv
    # (все запросы [M+H]+ из gnps); итог G0 с закрытой веткой GO-NP
    from casmi.glft import data as gd
    man = {"v1_splits": ["sv"], "keys_sha": {"v1": gd.keys_sha(sp.holdout_keys)}, "v2b_holdout_libs": ["gnps"]}
    (art / "results" / "man.json").write_text(json.dumps(man))
    (art / "results" / "g0.json").write_text(json.dumps({"k0": {"go_np_reachable": False}}))
    s3 = glft_eval.main(["eval", "--bc-tag", "b1", "--gl", str(base), "--gl-new", str(new), "--n-boot", "50",
                         "--name", "t3", "--pseudo-delta", "0.0", "--manifest", str(art / "results" / "man.json"),
                         "--k0-json", str(art / "results" / "g0.json")])
    assert s3["manifest"]["status"] == "keys_sha" and s3["manifest"]["lho"]["sv"] > 0
    assert s3["final"]["go_np"]["K0 GO-NP reachable"] is False and s3["final"]["verdict"] != "GO-NP"
    pm3 = pd.read_parquet(art / "results" / "glft_t3_mol.parquet")
    assert pm3["lho"].any()
    for bad_man, msg in (({**man, "v1_splits": ["zz"]}, "не исключались"),
                         ({**man, "keys_sha": {"v1": "0" * 64}}, "хэш ключей")):
        (art / "results" / "bad.json").write_text(json.dumps(bad_man))
        with pytest.raises(ValueError, match=msg):
            glft_eval.main(["eval", "--bc-tag", "b1", "--gl", str(base), "--gl-new", str(new), "--n-boot", "20",
                            "--name", "x", "--manifest", str(art / "results" / "bad.json")])
    # скоры чужой сборки — ошибка
    bad = pd.read_parquet(base).assign(build="other")
    bad.to_parquet(art / "bc" / "gl_bad.parquet", index=False)
    with pytest.raises(ValueError, match="сборки"):
        glft_eval.main(["eval", "--bc-tag", "b1", "--gl", str(art / "bc" / "gl_bad.parquet"), "--name", "x"])
    assert s["name"] == "t"
