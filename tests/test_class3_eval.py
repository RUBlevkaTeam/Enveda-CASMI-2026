"""Трек A (класс 3): метрики и модель прироста (casmi.gen3.evalc3), этап A0 (casmi.gen3.a0) и сборщик кернелов
scripts/prepare_kaggle_class3.py (все этапы собираются, run.py A0 проходит на поддельном /kaggle/input)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.gen3 import a0, evalc3 as ev

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ ранги и вставка
def test_rr_first_rank_dedup_recall():
    assert ev.rr([1, 2, 0, 26, np.nan, 25]).tolist() == pytest.approx([1, 0.5, 0, 0, 0, 0.04])
    assert ev.first_rank(["A", "A", None, "B", "T"], "T") == 3          # повтор и пустой ключ не считаются
    assert ev.first_rank(["A", "B"], {"X", "B"}) == 2 and ev.first_rank(["A"], "T") == 0
    assert ev.dedup(["A", None, "A", "B", float("nan")]) == ["A", "B"]
    r = ev.recall_at([1, 3, 0, 30], ks=(1, 5))
    assert r["r@1"] == 0.25 and r["r@5"] == 0.5 and r["any"] == 0.75 and r["mrr"] == pytest.approx((1 + 1 / 3) / 4)


def test_insertion_analytic_matches_lists():
    """policy_ranks (аналитика) = вставка в списки insert_keys на случайных списках."""
    rng = np.random.default_rng(0)
    for _ in range(400):
        n_base = int(rng.integers(0, 12))
        base = [f"B{i}" for i in range(n_base)]
        gen = [f"G{i}" for i in range(int(rng.integers(0, 5)))]
        truth = None
        u = rng.random()
        if u < 0.4 and base:
            truth = base[int(rng.integers(n_base))]
        elif u < 0.8 and gen:
            truth = gen[int(rng.integers(len(gen)))]
        ranks = sorted(rng.choice(np.arange(1, 9), size=int(rng.integers(1, 4)), replace=False).tolist())
        lst = ev.insert_keys(base, gen, ranks, k=100)
        want = ev.first_rank(lst, truth) if truth else 0
        t_base = ev.first_rank(base, truth) if truth else 0
        g_truth = ev.first_rank(gen, truth) if truth else 0
        got = int(ev.policy_ranks([t_base], [g_truth], [n_base], [True], ranks, [len(gen)])[0])
        assert got == want, (base, gen, truth, ranks, lst)
        if len(gen) >= len(ranks):
            assert ev.rank_after_insert(t_base, g_truth, n_base, ranks) == want
    pr = ev.policy_ranks([3, 0, 1], [0, 1, 0], [10, 10, 10], [True, True, False], (2,))
    assert pr.tolist() == [4, 2, 1]


def test_insert_keys_skips_pool_duplicates():
    assert ev.insert_keys(["A", "B", "C"], ["B", "X", "Y"], (2, 4)) == ["A", "X", "B", "Y", "C"]


# ------------------------------------------------------------------------------------------------ модель прироста
def test_gain_model_matches_research_tables():
    """Числа исследования (levers/class3/work/gain_model.py: хвост 0.4) и docs/class3-plan.md §4 (хвост 0.15)."""
    assert ev.l12(ev.Q_GATED, (2,)) == pytest.approx(0.036, abs=6e-4)
    assert ev.l12(ev.Q_GATED, (1,)) == pytest.approx(0.26, abs=0.01)
    assert ev.l12(ev.Q_GATED, (3, 5, 7)) == pytest.approx(0.015, abs=1e-3)
    assert ev.gain(0.42, 0.08, 0.8, 0.15, (2,)) == pytest.approx(0.0103, abs=3e-4)
    assert ev.gain(0.42, 0.08, 0.8, 0.15, (2, 4, 6), tail=0.4) == pytest.approx(0.0117, abs=3e-4)
    assert ev.gain(0.42, 0.03, 0.8, 0.15, (1,)) < 0                   # ранг 1 без строгого гейта — минус
    assert ev.gen_probs(0.1, 3, 0.4) == pytest.approx([0.1, 0.02, 0.02])
    assert ev.TAIL_DEFAULT == 0.15 and ev.gen_probs(0.1, 3) == pytest.approx([0.1, 0.0075, 0.0075])
    # хвост по авторам FRIGID: выгода 2/4/6 над рангом 2 почти исчезает (§4)
    assert ev.gain(0.42, 0.08, 0.75, 0.12, (2, 4, 6)) == pytest.approx(0.0102, abs=3e-4)
    assert ev.gain(0.42, 0.08, 0.75, 0.12, (2,)) == pytest.approx(0.0101, abs=3e-4)
    m = ev.gain_mc(5000, seed=1, ranks=(2, 4, 6))
    assert m == ev.gain_mc(5000, seed=1, ranks=(2, 4, 6))
    assert 0.005 < m["mean"] < 0.02 and m["p10"] < m["p50"] < m["p90"] and 0 < m["ev_go"] < m["mean"]
    e = ev.gain_mc(5000, seed=1, ranks=(3, 5, 7), p1=(0.02, 0.04))
    assert e["p_ge_001"] == 0.0                                        # правки R1: +0.01 недостижим
    # центральный сценарий §0/§4: домен U(0.4, 1.0) и дисконт новизны ×1.5
    c = ev.gain_mc(20000, seed=0, ranks=(2,), novelty=1.5)
    assert c["mean"] == pytest.approx(0.0064, abs=5e-4) and 0.12 < c["p_ge_001"] < 0.22
    assert c["ev_go"] == pytest.approx(0.002, abs=7e-4)
    q = ev.q_from_ranks([1, 1, 2, 0, 30])
    assert q == {1: 0.4, 2: 0.2}


# ------------------------------------------------------------------------------------------------ ROC, гейт, бутстреп
def test_auc_roc_tpr_at_fpr():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.4
    s = rng.normal(0, 1, 300) + 1.2 * y
    s[:10] = s[10]                                                     # ничьи
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert ev.auc(s, y) == pytest.approx(brute)
    fpr, tpr, thr = ev.roc_curve(s, y)
    assert fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == pytest.approx(1) and tpr[-1] == pytest.approx(1)
    assert (np.diff(fpr) >= 0).all() and (np.diff(tpr) >= 0).all()
    r = ev.tpr_at_fpr(s, y, 0.1)
    g = s >= r["thr"]
    assert g[~y].mean() <= 0.1 + 1e-12 and g[y].mean() == pytest.approx(r["tpr"])
    rep = ev.gate_report(s, y)
    assert rep["fpr0.05"]["tpr"] <= rep["fpr0.10"]["tpr"] <= rep["fpr0.15"]["tpr"]
    # веса: FPR — доля веса отрицательных под гейтом; единичные веса = без весов
    w = np.where(y, 1.0, np.where(np.arange(300) % 2 == 0, 3.0, 1.0))
    rw = ev.tpr_at_fpr(s, y, 0.1, w)
    gw = s >= rw["thr"]
    assert (w * (gw & ~y)).sum() / (w * ~y).sum() == pytest.approx(rw["fpr"]) and rw["fpr"] <= 0.1 + 1e-12
    assert ev.tpr_at_fpr(s, y, 0.1, np.ones(300)) == r


def test_neg_weights_mix():
    """Классы 1–2 — к смеси теста (w1), популяции поровну; класс 3 — 1/n3."""
    cls = np.array([3, 3, 1, 2, 2, 2, 1, 1, 2])
    pop = np.array(["clean", "clean", "twin", "twin", "twin", "twin", "control", "control", "control"], object)
    w = ev.neg_weights(cls, pop, 0.27)
    assert w[cls == 3] == pytest.approx([0.5, 0.5]) and w[cls != 3].sum() == pytest.approx(1.0)
    assert w[2] == pytest.approx(0.27 / 2) and w[3] == pytest.approx(0.73 / 3 / 2)
    assert w[6] == pytest.approx(0.27 / 2 / 2) and w[8] == pytest.approx(0.73 / 2)
    only2 = ev.neg_weights(np.array([2, 2, 3]), None, 0.27)
    assert only2.tolist() == pytest.approx([0.5, 0.5, 1.0])


def test_selection_optimism():
    """Много равных по сути политик: максимум завышен, поправка положительна; одна явно лучшая — поправка мала."""
    rng = np.random.default_rng(3)
    D3 = rng.choice([0.0, 0.5], size=(12, 200), p=[0.92, 0.08])
    D12 = -rng.choice([0.0, 0.1], size=(12, 150), p=[0.9, 0.1])
    w12 = np.full(150, 1 / 150)
    so = ev.selection_optimism(D3, D12, w12, 0.42, n=300)
    assert so["optimism"] > 0 and so["best_corrected"] < so["best_point"]
    D3b = D3.copy()
    D3b[0] = 0.5                                                       # политика 0 доминирует
    sb = ev.selection_optimism(D3b, D12, w12, 0.42, n=300)
    assert sb["best"] == 0 and sb["share_pick_best"] == 1.0 and abs(sb["optimism"]) < 0.01
    D3n = D3.copy()
    D3n[1, :100] = np.nan                                              # строки вне оценки политики — не считаются
    assert np.isfinite(ev.selection_optimism(D3n, D12, w12, 0.42, n=50)["orig"]).all()


def test_logistic_and_cv():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (400, 3))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 0.5, 400) > 0).astype(float)
    X[5, 2] = np.nan
    m = ev.fit_logistic(X, y)
    assert m["beta"][1] > 0 and m["beta"][2] < 0
    oof = ev.cv_logistic(X, y, ev.stable_fold([f"k{i}" for i in range(400)], 5))
    assert np.isfinite(oof).all() and ev.auc(oof, y) > 0.9
    assert ev.stable_fold(["a", "b"], 7).tolist() == ev.stable_fold(["a", "b"], 7).tolist()


def test_bootstrap_domain_verdict():
    rng = np.random.default_rng(2)
    d3 = rng.choice([0.0, 0.5], 300, p=[0.9, 0.1])
    d1 = -rng.choice([0.0, 0.1], 100, p=[0.9, 0.1])
    d2 = -rng.choice([0.0, 0.1], 200, p=[0.8, 0.2])
    b = ev.bootstrap_delta(d3, d1, d2, 0.42, 0.27, n=300)
    assert b["point"] == pytest.approx(0.42 * d3.mean() + 0.58 * (0.27 * d1.mean() + 0.73 * d2.mean()))
    assert b["lo95"] <= b["lo90"] <= b["med"] <= b["hi90"] <= b["hi95"] and b["loss12"] < 0
    adj = ev.domain_adjust([1, 0, 0, 1, 1, 0] * 5, [0.1, 0.3, 0.6, 0.8, 0.9, 0.2] * 5, [0.8] * 10 + [0.1] * 10)
    # корзины: 0 → hit 0.5 (0.1 и 0.2: 1, 0), 3 → hit 1.0; домен — поровну 0 и 3
    assert adj["p_hit_by_bin"][0] == pytest.approx(0.5) and adj["p_hit_by_bin"][3] == pytest.approx(1.0)
    assert adj["p1_adj"] == pytest.approx(0.75) and adj["share_domain"] == pytest.approx([0.5, 0, 0, 0.5])
    good = dict(dlb_042=0.012, dlb_030=0.006, loss12=-0.001, loss12_lo95=-0.002, lo90_042=0.001, dlb_pess=0.006,
                hours_t4=2.0, assets_ok=True)
    assert ev.verdict(good)["decision"] == "GO"
    assert ev.verdict(dict(good, dlb_042=0.008))["border"]
    v = ev.verdict(dict(good, loss12=-0.004))
    assert not v["go"] and not v["criteria"]["2_risk12"]


# ------------------------------------------------------------------------------------------------ A0
def synthetic_sim(tmp: Path, n_groups: int = 240, seed: int = 0, shuffle_parts: bool = False):
    """Строки/группы/OOF в форматах casmi-e1sim и casmi-e1rank: у класса 3 истинная — только сгенерированная (часть
    групп), у классов 1–2 — в пуле; OOF выше у истинной в среднем; гейт виден по lib_grp_max/top_sim."""
    from casmi.e1.engine import FEATURES

    rng = np.random.default_rng(seed)
    rows, groups = [], []
    for g in range(n_groups):
        cls = int(rng.integers(1, 4))
        n_pool, n_gen = int(rng.integers(5, 30)), int(rng.integers(0, 6)) if cls == 3 else int(rng.integers(0, 3))
        n = n_pool + n_gen
        X = rng.normal(0, 1, (n, len(FEATURES))).astype(np.float32)
        df = pd.DataFrame(X, columns=list(FEATURES))
        df["is_gen"] = [0.0] * n_pool + [1.0] * n_gen
        df["gen_parent_sim"] = np.where(df["is_gen"] > 0, rng.uniform(0.3, 0.9, n), 0)
        lib = rng.uniform(0.5, 1.0) if cls == 1 else rng.uniform(0.0, 0.6)
        df["lib_grp_max"] = lib
        df["top_sim"] = rng.uniform(0.0, 0.5) if cls == 3 else rng.uniform(0.3, 0.9)
        y = np.zeros(n, np.int8)
        if cls < 3:
            y[int(rng.integers(n_pool))] = 1
        elif n_gen and rng.random() < 0.5:
            y[n_pool + int(rng.integers(n_gen))] = 1
        keys = [f"K{g:04d}_{i:03d}" for i in range(n)]
        if n_pool > 3:
            keys[1] = keys[0]                                         # дубль ключа пула
            y[0] = y[1] = max(y[0], y[1])
        oof = rng.normal(0, 1, n) + 1.5 * y
        df.insert(0, "gid", g)
        df.insert(1, "label", y)
        df.insert(2, "pid", np.where(df["is_gen"] > 0, -1, np.arange(n)))
        df.insert(3, "ckey", keys)
        df["_oof"] = oof
        rows.append(df)
        groups.append(dict(gid=g, cls=cls, cls_req=cls, mode="np" if g % 3 else "enveda", is_np=bool(g % 2),
                           key=f"S{g:05d}", key_v14=f"S{g:05d}", done=True, n_pos=int(y.sum()),
                           truth_gen=bool((y[n_pool:] > 0).any()), fzmax=float(rng.normal()), lib_max=lib,
                           top_sim=float(df["top_sim"].iloc[0]), n_gen=n_gen))
    R = pd.concat(rows, ignore_index=True)
    half = len(R) // 2
    cut = R["gid"].searchsorted(R["gid"].iloc[half])
    parts = [R.iloc[:cut], R.iloc[cut:]]
    for i, p in enumerate(parts):
        p.drop(columns="_oof").to_parquet(tmp / f"rows_s0_p{i:03d}.parquet", index=False)
    pd.DataFrame(groups).to_parquet(tmp / "groups_s0.parquet", index=False)
    O = R[["gid", "ckey", "label", "_oof"]].rename(columns={"_oof": "oof"})
    if shuffle_parts:                                                 # другой порядок групп в OOF
        O = O.iloc[np.argsort(-O["gid"].to_numpy(), kind="stable")]
    O.to_parquet(tmp / "e1rank_oof.parquet", index=False)
    return R, pd.DataFrame(groups)


@pytest.mark.parametrize("shuffle", [False, True])
def test_a0_end_to_end(tmp_path, shuffle):
    R, G = synthetic_sim(tmp_path, shuffle_parts=shuffle)
    out = tmp_path / "out"
    a0.main(["--rows", str(tmp_path / "rows_s*_p*.parquet"), "--groups", str(tmp_path / "groups_s*.parquet"),
             "--oof", str(tmp_path / "e1rank_oof.parquet"), "--out", str(out), "--boot", "50", "--folds", "3"])
    s = json.loads((out / "class3_a0.json").read_text())
    T = pd.read_parquet(out / "a0_groups.parquet")
    assert len(T) == len(G) and s["load"]["oof_align"] == ("rows" if not shuffle else s["load"]["oof_align"])
    c3 = T[T["cls"] == 3]
    assert (c3["t_pool"] == 0).all() and ((c3["g_truth"] > 0) == c3["truth_gen"]).all()
    c12 = T[T["cls"] < 3]
    assert (c12["t_pool"] > 0).all() and (c12["g_truth"] == 0).all()
    # ранг в полном списке: дубль ключа схлопнут
    g0 = R[R["gid"] == int(c12["gid"].iloc[0])].copy()
    g0 = g0.sort_values("_oof", ascending=False, kind="mergesort")
    assert int(c12["t_full"].iloc[0]) == ev.first_rank(g0["ckey"], set(g0.loc[g0["label"] > 0, "ckey"]))
    assert s["gate"]["lr_base"]["3v12"]["auc"] > 0.8                  # top_sim разделяет классы
    P = pd.read_csv(out / "a0_policies.csv")
    assert set(P["policy"]) == set(ev.PLACEMENTS) and {"none", "fpr0.10"} <= set(P["gate"])
    r = P[(P["policy"] == "gen1@2") & (P["gate"] == "none") & (P["gate_model"] == "lr_gen")].iloc[0]
    assert r["tpr"] == 1 and r["fpr"] == pytest.approx(1) and r["d_pool_cls3"] > 0 and r["d_pool_cls1"] <= 0
    assert r["l12_model"] == pytest.approx(r["l12_direct"], abs=1e-9)  # модель с эмпирическим q = прямой замер
    assert s["model_check"]["gen1@2"]["direct_l12"] >= 0 and "gen1@2" in s["bootstrap"]
    gm = s["gate_model"]["lr_base"]                                    # модель гейта для A3 (на запросах P)
    assert gm["feats"] == a0.GATE_BASE and len(gm["beta"]) == len(gm["feats"]) + 1
    sc = ev.predict_logistic({k: np.asarray(gm[k]) for k in ("mu", "sd", "beta")}, T[gm["feats"]].to_numpy(np.float64))
    assert ev.auc(sc, (T["cls"] == 3).to_numpy()) > 0.8


# ------------------------------------------------------------------------------------------------ сборщик кернелов
def _builder():
    spec = importlib.util.spec_from_file_location("pk_class3", ROOT / "scripts" / "prepare_kaggle_class3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_builder_all_stages(tmp_path):
    m = _builder()
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "metric_key": ["AAAAAAAAAAAAAA"]}).to_csv(ans, index=False)
    for st in m.STAGES:
        extra = ["--answers", str(ans)] if st == "prep" else []
        dirs = m.main(["--user", "u", "--stage", st, "--root", str(tmp_path / "k"), *extra])
        for d in dirs:
            meta = json.loads((d / "kernel-metadata.json").read_text())
            run = (d / "run.py").read_text()
            compile(run, "run.py", "exec")
            assert meta["id"] == f"u/{d.name}" and meta["docker_image"] == m.GOOD_IMAGE
            assert meta["enable_gpu"] == st.startswith("frigid") and meta["enable_internet"] == (st == "assets")
            assert "GEN3_SHA = {" in run
    assert sorted(p.name for p in (tmp_path / "k").iterdir()) == sorted(
        ["casmi-c3-a0", "casmi-c3-assets", "casmi-c3-prep-s0", "casmi-c3-prep-s1", "casmi-c3-frigid0",
         "casmi-c3-frigid1", "casmi-c3-eval"])
    pm = json.loads((tmp_path / "k" / "casmi-c3-prep-s1" / "kernel-metadata.json").read_text())
    assert "u/casmi-c3-assets" in pm["kernel_sources"] and "u/casmi-e1sim-s5" in pm["kernel_sources"]
    assert pm["competition_sources"]
    with pytest.raises(SystemExit):
        m.main(["--user", "u", "--stage", "a0", "--root", str(tmp_path / "k"), "--a0-args", "--bogus 1"])
    # F0: пины добранных пакетов прошлого запуска (frigid_pins.txt) — в списке, ключевые пины не дублируются
    d = m.main(["--user", "u", "--stage", "assets", "--root", str(tmp_path / "k2"), "--extra-pins",
                "datamol==0.12.5 transformers==4.52.4"])[0]
    run = (d / "run.py").read_text()
    assert "'datamol==0.12.5'" in run and run.count("transformers==4.52.4") == 1 and "'safe-mol'" in run
    assert "frigid_env.tar" in run and "frigid_pins.txt" in run
    with pytest.raises(AssertionError):
        m.main(["--user", "u", "--stage", "assets", "--root", str(tmp_path / "k2"), "--extra-pins", "datamol"])


def test_builder_embeds_current_gen3(tmp_path):
    m = _builder()
    src, sha = m.gen3_sources()
    assert {"evalc3.py", "a0.py", "cond.py", "edits.py", "clean.py", "prep.py", "frigid_run.py", "a3.py"} <= set(src)
    for name, s in src.items():
        assert sha[name] == hashlib.sha256((ROOT / "src" / "casmi" / "gen3" / name).read_bytes()).hexdigest()


def test_a0_kernel_runs_locally(tmp_path):
    """run.py A0 на поддельном /kaggle/input: выходы шарда симуляции и ранкера; пакет casmi — только встроенный gen3."""
    m = _builder()
    inp = tmp_path / "input"
    (inp / "casmi-e1sim-s0").mkdir(parents=True)
    (inp / "casmi-e1rank").mkdir()
    synthetic_sim(inp / "casmi-e1sim-s0", n_groups=90)
    (inp / "casmi-e1sim-s0" / "e1rank_oof.parquet").rename(inp / "casmi-e1rank" / "e1rank_oof.parquet")
    m.main(["--user", "u", "--stage", "a0", "--root", str(tmp_path), "--a0-args", "--boot 20 --folds 3"])
    outd, tmpd = tmp_path / "working", tmp_path / "tmp"
    outd.mkdir()
    tmpd.mkdir()
    env = dict(C3_INPUT=str(inp), C3_OUT=str(outd), C3_TMP=str(tmpd), PATH="/usr/bin:/bin", HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-c3-a0" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads((outd / "class3_a0.json").read_text())
    assert s["by_class"]["all"]["n"] == 90 and (outd / "a0_policies.csv").exists()
