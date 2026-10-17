"""Трек A (класс 3): этап P (casmi.gen3.prep) на крошечном мире симуляции E1 (tests/test_e1_sim.make_world), сэмплер
FRIGID (casmi.gen3.frigid_run) с поддельной моделью, оценка A3 (casmi.gen3.a3) и run.py кернелов prep и eval локально."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from test_e1_sim import FOLD1, PSEUDO, SPLIT_HOLD, VAL_H, make_world  # noqa: E402

from casmi.e1 import fpnet, sim  # noqa: E402
from casmi.gen3 import a3, clean, frigid_run, prep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN_SIDS = (1, 2, 3, 6, 9)
SEEN_SID = 4


@pytest.fixture(scope="module")
def pw(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c3prep")
    w = make_world(tmp)
    w["work"] = tmp / "work"
    sim.main(["prepare", "--train", str(w["train"]), "--pool", str(w["pool_dir"]), "--work", str(w["work"])])
    st = w["st"]
    ex = tmp / "exclude_inchikeys.csv"
    pd.DataFrame({"inchi": [clean.std_ik14(st.loc[s, "smiles"]) for s in CLEAN_SIDS]}).to_csv(ex, index=False)
    seen = tmp / "groups_s0.parquet"
    pd.DataFrame({"key": [st.loc[SEEN_SID, "key"]], "key_v14": [st.loc[SEEN_SID, "v14"]]}).to_parquet(seen, index=False)
    dom = tmp / "npx_keys.txt"
    dom.write_text(st.loc[SPLIT_HOLD, "key"] + "\n")
    out = tmp / "out"
    args = ["run", "--work", str(w["work"]), "--out", str(out), "--train", str(w["train"]), "--bank", str(w["bank"]),
            "--split", str(w["split"]), "--frigid-exclude", str(ex), "--seen-groups", str(seen),
            "--exclude-keys", str(w["excl"]), "--domain", f"npx={dom}", "--n-clean", "4", "--n-ctrl", "4",
            "--n-domain", "2", "--workers", "1", "--r1-parents", "3", "--log-every", "1"]
    prep.main(args)
    w.update(ex=ex, seen=seen, dom=dom, out=out, args=args, tmp=tmp)
    return w


def test_prep_sets_and_exclusions(pw):
    s = json.loads((pw["out"] / "prep_s0.json").read_text())
    Q = pd.read_parquet(pw["out"] / "c3_queries_s0.parquet")
    assert s["done"] == len(Q) == s["planned"] and not s["errors"]
    st = pw["st"]
    sids = set(Q["sid"])
    assert SEEN_SID not in sids and PSEUDO not in sids and VAL_H not in sids and FOLD1 not in sids
    c = Q[Q["set"] == "clean"]
    assert len(c) and set(c["sid"]) <= set(CLEAN_SIDS) and (c["cls"] == 3).all()
    k = Q[Q["set"] == "control"]
    assert len(k) and not (set(k["sid"]) & set(CLEAN_SIDS)) and set(k["cls"]) <= {1, 2}
    # контроли — только режим np (enveda-only структура пропущена); двойники — те же структуры, спектры и режим, что у clean
    assert (k["mode"] == "np").all() and s["skipped"].get("control:no_np_spectra", 0) >= 1
    t = Q[Q["set"] == "twin"]
    assert set(t["cls"]) == {1, 2} and t["pair_gid"].isin(c["gid"]).all() and (c["pair_gid"] == -1).all()
    cp = c.set_index("gid")
    for r in t.itertuples():
        assert r.sid == cp.loc[r.pair_gid, "sid"] and r.mode == cp.loc[r.pair_gid, "mode"]
        assert r.a_t_pool > 0 and r.n_spec == cp.loc[r.pair_gid, "n_spec"]          # истинная в базе, спектры те же
    assert t["b_t_full"].isna().all() and s["planned_set"]["twin"] == len(t)
    d = Q[Q["set"] == "domain"]
    assert d["sid"].tolist() == [SPLIT_HOLD] and d["dom"].tolist() == ["npx"] and d["a_t_full"].isna().all()
    assert Q["ecfp4_same"].all() and (Q["cov"] > 0).all()
    assert s["frigid_exclude"]["shard_members"] >= len(c)
    # класс 3: истинной нет ни в пуле, ни в окне (ни C3a, ни C3b); у контролей класса 2 она в пуле
    assert (c["a_t_pool"] == 0).all() and (c["b_t_pool"] == 0).all() and (c["b_n_drop"] >= c["a_n_drop"]).all()
    assert (k.loc[k["cls"] == 2, "a_t_pool"] > 0).all() and k["b_t_full"].isna().all()
    W = pd.read_parquet(pw["out"] / "c3_window_s0.parquet")
    for r in c.itertuples():
        assert r.key not in set(W.loc[W["gid"] == r.gid, "key"]) and r.v14 not in set(W.loc[W["gid"] == r.gid, "key"])
    z = np.load(pw["out"] / "c3_z_s0.npz")
    assert z["z"].shape == (len(Q), len(pw["bits"])) and z["z"].dtype == np.float16
    C = pd.read_parquet(pw["out"] / "c3_cands_s0.parquet")
    assert set(C["variant"]) <= {"a", "b"} and (C.groupby(["gid", "variant"])["key"].nunique()
                                                == C.groupby(["gid", "variant"]).size()).all()
    assert {"a_n1_pool", "a_n1_parent6", "a_r1_n", "a_r1_hit", "a_r1_rank_fz", "a_formulas", "a_base25"} <= set(Q.columns)
    if 2 in set(c["sid"]):                       # 2-метоксибензойная: родитель на одну правку (салициловая) есть в пуле
        assert int(c.loc[c["sid"] == 2, "a_n1_pool"].iloc[0]) >= 1
    # R1: вставляемые продукты не пересекаются с первыми 25 базового списка — истинная, уже стоящая там, не вставляется
    R1 = pd.read_parquet(pw["out"] / "c3_r1_s0.parquet")
    assert "in_base" in R1 and {"a_r1_n_in_base"} <= set(Q.columns)
    in_base = c["a_r1_hit"].astype(bool) & c["a_t_full"].between(1, 25)
    assert in_base.any() and (c.loc[in_base, "a_r1_rank_fz"] == 0).all()
    assert s["pool_smiles_index"]["n_keys"] > 0
    res = s["results"]
    assert res["coverage_K3"]["n_mol"] == len(Q) and "cond_rule_best_on_controls" in res
    assert {"a", "b"} <= set(res["set=clean"]) and res["set=clean"]["a"]["mrr_pool"] == 0.0


def test_pool_smiles_index_stereo():
    """Строка пула со стереохимией находится и по стандартизованному SMILES без стерео (обратный оракул N1)."""
    idx, info = prep.pool_smiles_index(["C[C@H](N)C(=O)O", "OCC", "F/C=C/F", "CCO"])
    assert info["n_stereo_std"] == 2 and idx["C[C@H](N)C(=O)O"] == 0 and idx["CC(N)C(=O)O"] == 0 and idx["OCC"] == 1
    assert idx["FC=CF"] == 2 and info["plain_checked"] == 2 and info["plain_changed_share"] == 0.5   # OCC → CCO


def test_query_logits_equal_engine_capture(pw):
    """z_avg, собранный query_logits, = логиты, которые видит ветка M Engine.run (захват CaptureBank)."""
    W = sim.World(str(pw["work"]), verbose=False)
    W.set_eligible(10.0, 3)
    E = prep.make_engine(W, prep.CaptureBank(fpnet.ModelBank([str(pw["bank"])], device="cpu")))
    t = sim.make_task(W, 2, 3, np.random.default_rng(0), sim.SimCfg())
    spectra = [sim.spectrum(W, int(r), None) for r in t["rows"]]
    target = float(np.median(W.meta_nm[t["rows"]]))
    E.run(spectra, target, exclude=None, exclude_sid=2)
    zc = 0.5 * (E.bank.calls[-2][0].mean(0) + E.bank.calls[-1][0].mean(0))
    zq = prep.query_logits(E.bank, spectra)
    assert np.allclose(zc, zq, atol=1e-6) and len(E.last_analogs) >= 0


class FakeSampler:
    """Поддельный FRIGID: для формулы истинной возвращает её SMILES (2 раза) и шум; иначе — шум."""

    def __init__(self, Q: pd.DataFrame):
        self.by_formula: dict = {}
        for r in Q.itertuples():                                       # изомеры одной формулы — все
            if r.formula and r.smiles not in self.by_formula.setdefault(r.formula, []):
                self.by_formula[r.formula].append(r.smiles)
        self.calls = 0

    def token_len(self, smiles):
        return len(smiles) // 2 + 2

    def generate(self, formula, fp_dense, n, lengths):
        self.calls += 1
        assert fp_dense.shape == (4096,) and len(lengths) == n
        t = [x for x in self.by_formula.get(formula, []) for _ in range(2)]
        noise = ["CCO", "CCCO", "c1ccccc1O", "not_a_smiles", None]
        return t + [noise[i % len(noise)] for i in range(max(n - len(t), 0))]


def _frigid_args(pw, out, *extra):
    return frigid_run.build_parser().parse_args(
        ["--prep", str(pw["out"] / "c3_*"), "--out", str(out), "--fp-bits", str(pw["pool_dir"] / "fp_bits.npy"),
         "--pool-meta", str(pw["pool_dir"] / "pool_meta.parquet"), "--budget", "8", "--len-fit-n", "50", *extra])


def test_select_queries_nested_twins_paired(pw):
    """Подвыборки вложены при росте n_per_set; двойники — пары выбранных clean; одна структура — один процесс."""
    Q = pd.read_parquet(pw["out"] / "c3_queries_s0.parquet")
    a = frigid_run.select_queries(Q, ["clean", "twin"], 2, 0)
    b = frigid_run.select_queries(Q, ["clean", "twin"], 3, 0)
    ca, cb = set(a.loc[a["set"] == "clean", "gid"]), set(b.loc[b["set"] == "clean", "gid"])
    assert len(ca) == 2 and ca <= cb
    assert set(a.loc[a["set"] == "twin", "pair_gid"]) <= ca and (a["set"] == "twin").sum() == 2
    for k in (0, 1):
        m = frigid_run.part_mask(Q, k, 2)
        tw = Q[m & (Q["set"] == "twin")]
        assert (tw["pair_gid"] % 2 == k).all() and set(tw["pair_gid"]) <= set(Q.loc[m, "gid"])


def test_merge_calls_and_formula_list():
    """ours: ключ из двух вызовов — одна строка (частоты складываются, formula_ok — хотя бы в одном); сэмпл второй
    формулы запроса годен и в вызове первой."""
    S = pd.DataFrame([dict(gid=1, variant="ours", key_v14="K1", smiles="a", pool_key="K1", count=2, formula_ok=False,
                           tan_cond=0.4, fz=1.0, is_truth=True, in_window=False),
                      dict(gid=1, variant="ours", key_v14="K1", smiles="a", pool_key="K1", count=1, formula_ok=True,
                           tan_cond=0.4, fz=1.0, is_truth=True, in_window=False),
                      dict(gid=1, variant="ours", key_v14="K2", smiles="b", pool_key="K2", count=1, formula_ok=True,
                           tan_cond=0.9, fz=2.0, is_truth=False, in_window=False)])
    M = frigid_run.merge_calls(S).set_index("key_v14")
    assert M.loc["K1", "count"] == 3 and bool(M.loc["K1", "formula_ok"]) and len(M) == 2
    R = frigid_run.truth_ranks(S, "tan").iloc[0]
    assert R["rank"] == 2 and frigid_run.truth_ranks(S, "freq").iloc[0]["rank"] == 1   # tan: K2 ближе к условию
    C = pd.DataFrame([dict(gid=1, set="clean", variant="ours"), dict(gid=2, set="clean", variant="ours")])
    assert frigid_run.top1_rate(S, C, "ours") == {"n": 2, "tan": 0.0, "freq": 0.5, "fz": 0.0}
    df = frigid_run.score_samples(["CCO", "CC(=O)O", "CCO"], ["C2H6O", "C2H4O2"], [], None, None, set(), set())
    assert df["formula_ok"].all() and df["count"].tolist() == [2, 1] and (df["pool_key"] == df["key_v14"]).all()
    assert frigid_run.score_samples(["CCO", "CC(=O)O"], "C2H6O", [], None, None, set(), set())["formula_ok"].tolist() \
        == [True, False]


def test_frigid_run_fake_sampler_resume_and_recall(pw, tmp_path):
    Q = pd.read_parquet(pw["out"] / "c3_queries_s0.parquet")
    fake = FakeSampler(Q)
    out = tmp_path / "fr"
    s = frigid_run.run(_frigid_args(pw, out, "--variants", "ours", "ours_truef", "oracle"), sampler=fake)
    C = pd.read_parquet(out / "frigid_calls_g0.parquet")
    n_clean = int((Q["set"] == "clean").sum())
    assert (C[C["variant"] == "oracle"]["hit"]).all() and len(C[(C["variant"] == "oracle") & (C["set"] == "clean")]) == n_clean
    assert s["recall_freq_clean_oracle"]["r@1"] == 1.0                  # истинная — самый частый сэмпл
    S = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("frigid_g0_p*.parquet"))])
    assert not S.duplicated(["gid", "variant", "formula_used", "key_v14"]).any()
    assert S["count"].sum() > 0 and S["fz"].notna().all() and set(S["variant"]) <= {"ours", "ours_truef", "oracle"}
    lm = json.loads((out / "length_model.json").read_text())
    assert lm["info"]["n"] > 10 and len(lm["model"]["coef"]) == 12
    assert np.allclose(C["sec"], C["sec_gen"] + C["sec_score"]) and (C["sec_score"] > 0).all()   # K1 и часы — с оценкой
    assert set(s) >= {"recall_tan_clean_oracle", "recall_freq_clean_oracle", "recall_fz_clean_oracle", "sec_per_query"}
    assert set(C["set"]) == {"clean", "twin", "control"}
    n_calls = fake.calls
    frigid_run.run(_frigid_args(pw, out, "--variants", "ours", "ours_truef", "oracle", "--resume"), sampler=fake)
    assert fake.calls == n_calls                                        # возобновление: всё уже сделано
    out2 = tmp_path / "fr2"
    frigid_run.run(_frigid_args(pw, out2, "--variants", "oracle", "--hours", "1e-9"), sampler=fake)
    assert not list(out2.glob("frigid_g0_p*.parquet"))                  # стоп по времени до первого вызова
    k, n = 0, 2
    s3 = frigid_run.run(_frigid_args(pw, tmp_path / "fr3", "--variants", "oracle", "--part", f"{k}/{n}"), sampler=fake)
    C3 = pd.read_parquet(tmp_path / "fr3" / "frigid_calls_g0.parquet")
    Qk = Q[frigid_run.part_mask(Q, k, n)]
    assert set(C3["gid"]) <= set(Qk["gid"]) and s3["n_calls"] == len(C3)
    # оценка сэмплов в пуле процессов (2) = в основном процессе (0)
    frigid_run.run(_frigid_args(pw, tmp_path / "s0", "--variants", "ours", "--score-workers", "0"), sampler=fake)
    frigid_run.run(_frigid_args(pw, tmp_path / "s2", "--variants", "ours", "--score-workers", "2", "--flush-every", "1"),
                   sampler=fake)
    cols = ["gid", "variant", "formula_used", "key_v14", "count", "formula_ok", "tan_cond", "is_truth", "in_window"]
    rd = lambda d: pd.concat([pd.read_parquet(p) for p in sorted(d.glob("frigid_g0_p*.parquet"))])[cols] \
        .sort_values(cols[:4]).reset_index(drop=True)
    pd.testing.assert_frame_equal(rd(tmp_path / "s0"), rd(tmp_path / "s2"))


def test_length_model_and_conditions():
    m = frigid_run.LengthModel().fit(["C6H6", "C12H22O11", "C2H6O", "C20H30O2", "C9H8O4"], [8, 30, 5, 40, 20])
    assert m.mean("C12H22O11") > m.mean("C2H6O")
    rng = np.random.default_rng(0)
    assert all(m.lo <= x <= m.hi for x in m.sample("C9H8O4", 50, rng))
    m2 = frigid_run.LengthModel.from_json(m.to_json())
    assert m2.mean("C6H6") == pytest.approx(m.mean("C6H6"))
    z4 = np.full(4096, -np.inf, np.float32)
    z4[:100] = np.linspace(3, -3, 100)
    q = dict(a_formulas=["C9H8O4", "C8H8O3", "C7H6O3"], formula="C9H8O4", true_ecfp4=list(range(300)))
    cs = frigid_run.conditions(q, z4, dict(thr=0.0, topn=None), ["ours", "ours_truef", "oracle"], 128)
    assert [(c[0], c[1], c[3]) for c in cs] == [("ours", "C9H8O4", 64), ("ours", "C8H8O3", 64),
                                                ("ours_truef", "C9H8O4", 128), ("oracle", "C9H8O4", 128)]
    assert len(cs[-1][2]) == 256                                        # оракул: предел FRIGID


def test_a3_end_to_end(pw, tmp_path):
    from casmi.gen3 import a0 as a0mod

    Q = pd.read_parquet(pw["out"] / "c3_queries_s0.parquet")
    out = tmp_path / "fr"
    frigid_run.run(_frigid_args(pw, out, "--variants", "ours", "ours_truef", "oracle"), sampler=FakeSampler(Q))
    rule = json.loads((pw["out"] / "prep_s0.json").read_text())["results"]["cond_rule_best_on_controls"]
    rule = rule.replace("tan_thr", "thr=").replace("tan_top", "top=")
    rng = np.random.default_rng(0)                                     # модель гейта A0 (как в class3_a0.json)
    feats = a0mod.GATE_BASE
    a0j = tmp_path / "class3_a0.json"
    a0j.write_text(json.dumps({"gate_model": {"lr_base": dict(feats=feats, mu=[0.0] * len(feats), sd=[1.0] * len(feats),
                                                               beta=rng.normal(0, 1, len(feats) + 1).tolist())}}))

    def run_a3(name, *extra):
        ao = tmp_path / name
        assert a3.main(["--prep", str(pw["out"] / "c3_*"), "--frigid", str(out / "frigid_*"), "--out", str(ao), "--boot",
                        "20", "--sel-boot", "20", "--folds", "2", "--cond-rule", rule, "--variant", "ours_truef",
                        "--a0", str(a0j), *extra]) == 0
        return json.loads((ao / "class3_verdict.json").read_text()), pd.read_csv(ao / "a3_policies.csv")

    v, P = run_a3("a3")
    assert v["n"]["clean"] >= 1 and v["n"]["twin"] >= 1 and "decision" in v["verdict"]
    assert v["hours_t4_estimate"] is not None and v["primary"] == "gen1@2:0.10:a"
    pp = v["primary_policy"]
    assert (pp["arm"], pp["policy"], pp["gate"], pp["fpr_target"]) == ("FRIGID", "gen1@2", "a", 0.10)
    assert {"R0", "R1", "FRIGID"} == set(P["arm"]) and {"a", "a+f", "a0"} == set(P["gate"])
    assert "target" not in a3.GATE_A and set(v["gate"]) == {"a", "a+f", "a0"} and "twin_cls2" in v["gate"]["a"]
    assert {"fpr_twin", "fpr_control", "fpr3v2_twin", "fpr_used", "l12_pop", "hours_t4", "n3", "n12"} <= set(P.columns)
    assert (P["fpr_used"] >= P[["fpr_twin", "fpr_control"]].min(1) - 1e-12).all()
    assert v["coverage"]["clean"]["with_frigid"] == 1.0
    # гейт с признаками FRIGID — FRIGID на всех молекулах теста: часов больше, чем у гейта a
    assert v["hours_by_gate"]["a+f"] >= v["hours_by_gate"]["a"]
    f = P[(P["arm"] == "FRIGID") & (P["gate"] == "a+f")]
    assert np.allclose(f["hours_t4"], f["hours_t4"].iloc[0])
    # дисконт новизны: Δ3 FRIGID делится на него, R0/R1 — нет
    v1, P1 = run_a3("a3n1", "--novelty-discount", "1.0")
    v3, P3 = run_a3("a3n3", "--novelty-discount", "3.0")
    fr1, fr3 = P1[P1["arm"] == "FRIGID"], P3[P3["arm"] == "FRIGID"]
    assert np.allclose(fr1["d3"].to_numpy(), 3 * fr3["d3"].to_numpy())
    assert np.allclose(P1.loc[P1["arm"] == "R0", "d3"], P3.loc[P3["arm"] == "R0", "d3"])
    assert v1["domain"]["factor_frigid"] == pytest.approx(3 * v3["domain"]["factor_frigid"])
    if v["best_exploratory"]:
        assert "dlb_042_corrected" in v["best_exploratory"]


def _builder():
    spec = importlib.util.spec_from_file_location("pk_class3", ROOT / "scripts" / "prepare_kaggle_class3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_prep_and_eval_kernels_run_locally(pw, tmp_path):
    """run.py P (шард 0 из 1) и A3 на поддельном /kaggle/input: код (src/casmi), пул, train.parquet, выход hs0, сплиты,
    группы симуляции, exclude-list ассетов."""
    m = _builder()
    st = pw["st"]
    inp = tmp_path / "input"
    (inp / "code").mkdir(parents=True)
    (inp / "code" / "casmi").symlink_to(ROOT / "src" / "casmi")
    (inp / "pool").symlink_to(pw["pool_dir"])
    (inp / "comp").mkdir()
    (inp / "comp" / "train.parquet").symlink_to(pw["train"])
    (inp / "comp" / "test.parquet").write_bytes(b"")
    (inp / "hs0" / "H").mkdir(parents=True)
    for f in ("holdout_H.pt", "holdout_H.json"):
        (inp / "hs0" / "H" / f).symlink_to(pw["bank"].parent / f)
    (inp / "hs0" / "e1_split.parquet").symlink_to(pw["split"])
    (inp / "e1sim-s0").mkdir()
    (inp / "e1sim-s0" / "groups_s0.parquet").symlink_to(pw["seen"])
    (inp / "assets" / "frigid_exclude").mkdir(parents=True)
    (inp / "assets" / "frigid_exclude" / "exclude_inchikeys.csv").symlink_to(pw["ex"])
    (inp / "gen" / "splits").mkdir(parents=True)
    for i, sp in enumerate(m.SPLITS):
        keys = [st.loc[SPLIT_HOLD, "key"]] if sp == "npx" else [f"NOKEY{i:09d}"]
        pd.DataFrame({"metric_key": keys}).to_parquet(inp / "gen" / "splits" / f"{sp}.parquet", index=False)
    ans = tmp_path / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1"], "metric_key": [st.loc[PSEUDO, "v14"]]}).to_csv(ans, index=False)
    m.main(["--user", "u", "--stage", "prep", "--root", str(tmp_path), "--prep-shards", "1", "--answers", str(ans),
            "--prep-args", "--n-clean 2 --n-ctrl 2 --n-domain 1 --workers 1 --r1-parents 2 --no-c3b"])
    m.main(["--user", "u", "--stage", "eval", "--root", str(tmp_path), "--prep-shards", "1", "--eval-args",
            "--boot 10 --folds 2"])
    outd, tmpd = tmp_path / "working", tmp_path / "tmp"
    outd.mkdir()
    tmpd.mkdir()
    env = dict(C3_INPUT=str(inp), C3_OUT=str(outd), C3_TMP=str(tmpd), PATH="/usr/bin:/bin", HOME=str(tmp_path))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-c3-prep-s0" / "run.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads((outd / "prep_s0.json").read_text())
    assert s["done"] >= 3 and s["domains"]["npx"] == 1 and not list(outd.glob("**/pool_meta.parquet"))
    assert "b_t_full" not in pd.read_parquet(outd / "c3_queries_s0.parquet").columns
    # A3 по выходу P (без сэмплов FRIGID): вердикт пишется, решение — NO-GO
    inp2 = tmp_path / "input2"
    (inp2 / "prep").mkdir(parents=True)
    for p in outd.iterdir():
        (inp2 / "prep" / p.name).symlink_to(p)
    out2 = tmp_path / "working2"
    out2.mkdir()
    env2 = dict(env, C3_INPUT=str(inp2), C3_OUT=str(out2))
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-c3-eval" / "run.py")], env=env2, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    v = json.loads((out2 / "class3_verdict.json").read_text())
    assert v["verdict"]["go"] is False


FAKE_SAMPLER = '''"""Поддельный dlm.sampler FRIGID для локальной проверки кернелов A2 (без весов и GPU)."""


class _Tok:
    def encode(self, s):
        return list(range(len(s) // 2 + 2))


class _Model:
    tokenizer = _Tok()


class Sampler:
    def __init__(self, path, config_overrides=None):
        assert open(path).read() == "fake ckpt"
        self.model = _Model()

    def unified_conditioned_generation(self, formula=None, fingerprint=None, num_samples=1, softmax_temp=0.8,
                                       randomness=0.5, target_lengths=None, min_add_len=40):
        assert fingerprint is not None and len(target_lengths) == num_samples
        base = ["O=C(O)c1ccccc1O", "O=C(O)c1ccccc1O", "COc1ccccc1C(=O)O", "CCO"]
        return (base * num_samples)[:num_samples]
'''


def test_frigid_kernels_run_locally(pw, tmp_path):
    """run.py A2-0 и A2-1 (--force) на поддельных ассетах: оркестровка, пути, окружение, сводки; затем A3."""
    m = _builder()
    inp = tmp_path / "input"
    A = inp / "assets"
    E = tmp_path / "envsrc"                                            # как F0: окружение FRIGID — один tar
    (E / "frigid_site" / "safe").mkdir(parents=True)
    (E / "frigid_site" / "safe" / "__init__.py").write_text(
        "class SAFEConverter:\n    def __init__(self, ignore_stereo=True):\n        pass\n\n"
        "    def encoder(self, smiles, allow_empty=True):\n        return smiles\n")
    (E / "frigid_src" / "src" / "dlm").mkdir(parents=True)
    (E / "frigid_src" / "src" / "dlm" / "__init__.py").write_text("")
    (E / "frigid_src" / "src" / "dlm" / "sampler.py").write_text(FAKE_SAMPLER)
    (E / "frigid_hf").mkdir()
    A.mkdir(parents=True)
    subprocess.run(["tar", "-cf", str(A / "frigid_env.tar"), "-C", str(E), "frigid_site", "frigid_src", "frigid_hf"],
                   check=True)
    (A / "frigid_ckpt").mkdir()
    (A / "frigid_ckpt" / "frigid_base.ckpt").write_text("fake ckpt")
    (A / "manifest.json").write_text(json.dumps({"md5_ok": True, "smoke": {"ok": True},
                                                 "ckpt": [{"file": "/kaggle/working/frigid_ckpt/frigid_base.ckpt"}]}))
    (inp / "code").mkdir()
    (inp / "code" / "casmi").symlink_to(ROOT / "src" / "casmi")
    (inp / "pool").symlink_to(pw["pool_dir"])
    (inp / "prep").mkdir()
    for p in pw["out"].iterdir():
        (inp / "prep" / p.name).symlink_to(p)
    m.main(["--user", "u", "--stage", "frigid0", "--root", str(tmp_path), "--prep-shards", "1", "--n-speed", "3",
            "--n-oracle0", "3"])
    m.main(["--user", "u", "--stage", "frigid1", "--root", str(tmp_path), "--prep-shards", "1", "--force", "--n-k4", "4",
            "--n-clean1", "6", "--n-neg1", "4", "--n-oracle1", "2", "--n-oracle-seen", "2", "--hours", "0.7"])
    tmpd = tmp_path / "tmp"
    tmpd.mkdir()
    base_env = dict(C3_INPUT=str(inp), C3_TMP=str(tmpd), PATH="/usr/bin:/bin", HOME=str(tmp_path))
    out0 = inp / "frigid0"
    out0.mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-c3-frigid0" / "run.py")], env=dict(base_env, C3_OUT=str(out0)),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    chk = json.loads((out0 / "frigid0_check.json").read_text())
    assert chk["K1"]["ok"] and chk["precision"] in ("fp32", "fp16") and chk["cond_rule"].split("=")[0] in ("thr", "top")
    assert "K2" in chk and chk["length_model"]["n"] > 0 and chk["K2"]["order"].startswith("tan")
    assert (tmpd / "frigid_env" / ".ok").exists() and chk["sec_parts"]["fp32"]["sec_score"]["mean"] > 0
    out1 = tmp_path / "w1"
    out1.mkdir()
    r = subprocess.run([sys.executable, str(tmp_path / "casmi-c3-frigid1" / "run.py")], env=dict(base_env, C3_OUT=str(out1)),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out1 / "frigid1_check.json").read_text())
    assert "K4" in res and res["summaries"]["c_0"].get("n_calls", 0) + res["summaries"]["c_1"].get("n_calls", 0) > 0
    assert [x["tag"] for x in res["stages"]] == ["c", "c", "w", "k", "o", "s", "t"]
    assert not any(x.get("skipped") for x in res["stages"])
    C = pd.concat([pd.read_parquet(p) for p in out1.glob("frigid_calls_*.parquet")])
    assert {"ours", "ours_truef", "oracle"} <= set(C["variant"]) and set(C["set"]) == {"clean", "twin", "control"}
    assert set(C.loc[C["variant"] == "oracle", "set"]) == {"clean", "control"}               # оракул seen — запоминание
    assert set(C.loc[C["variant"] == "ours_truef", "set"]) == {"clean"}
    clean_ours = C[(C["variant"] == "ours") & (C["set"] == "clean")]
    assert clean_ours.drop_duplicates(["gid", "formula_used"]).shape[0] == len(clean_ours)    # --resume без повторов
    ao = tmp_path / "a3"
    assert a3.main(["--prep", str(pw["out"] / "c3_*"), "--frigid", str(out1 / "frigid_*"), "--out", str(ao), "--boot", "10",
                    "--folds", "2", "--cond-rule", chk["cond_rule"]]) == 0
