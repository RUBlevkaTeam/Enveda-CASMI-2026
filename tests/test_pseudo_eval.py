"""Офлайн-переигровка слияния E006 (scripts/pseudo_eval.py): гейт PubChem, опорный список, финальная перестановка,
rank2, Replay.verify, контроль масок бенчмарка — на синтетических мини-дампах. Симулятор кернела — ячейки собранного
ноутбука m7 (artifacts/kaggle/clean_m7_kernel; нет файла — пропуск) на настоящих SMILES: ветка PubChem ячейки ICEBERG
(перестановка списка канала по ICE / GLACIER), гейт, слияние двух движков, хвост, оверлей, E006, rank2; дамп
собирается как ячейкой PSEUDO-DUMP, Replay.verify проходит, Replay.final(θ) побайтно равен тому, что ноутбук выдал бы
с константами θ. Реальные дампы m4 / m5b псевдотеста ($CASMI_PSEUDO_DUMPS или scratchpad сессии) — если есть."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import textwrap
import time
import types

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo_eval as pe  # noqa: E402

# модули перестановки дампа (sources.gl_fuse / sources.ice_fuse) — наши casmi.glr.fuse и casmi.icr.fuse (T14): оба
# рассчитаны на исполнение исходного текста в пустом модуле; их равенство поведению модулей Kaggle —
# test_prepare_e006.test_rerank_oracles_match_recorded_vectors
SRC_GL = (ROOT / "src" / "casmi" / "glr" / "fuse.py").read_text(encoding="utf-8")
SRC_ICE = (ROOT / "src" / "casmi" / "icr" / "fuse.py").read_text(encoding="utf-8")
M7_NB = ROOT / "artifacts" / "kaggle" / "clean_m7_kernel" / "casmi26-clean-m7.ipynb"
SCRATCH = pathlib.Path("/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad")
REAL = {n: pathlib.Path(p) for n, p in (
    ("m4p", os.environ.get("CASMI_PSEUDO_M4P") or SCRATCH / "w4out/m4p/pseudo_dump.json"),
    ("m5bp", os.environ.get("CASMI_PSEUDO_M5BP") or SCRATCH / "w5out/m5bp/pseudo_dump.json"))}
ANSWERS = ROOT / "artifacts" / "pseudo" / "answers.csv"


# ---- мини-дампы без RDKit: SMILES-заглушки, ключ / формула / тождество заданы ------------------------------------------
def table(spec: dict) -> dict:
    """{SMILES: (key, formula[, ключ метрики])} → таблица smiles дампа (ident = [ключ метрики, состав])."""
    out = {}
    for s, v in spec.items():
        key, form = v[0], v[1]
        ik = v[2] if len(v) > 2 else key
        out[s] = dict(key=key, formula=form, ident=[ik, [["C", 1]]] if ik else None)
    return out


def mini(lists: dict, smiles: dict, *, ice=None, gl=None, consts=None, **extra) -> dict:
    mids = list(lists["submission_reference.csv"])
    L = {k: {} for k in ("prefusion", "base_tail", "fusion_overflow", "ours", "engine", "pubchem", "submission.csv",
                         "submission_reference.csv", "submission_e004_control.csv")}
    for k, v in lists.items():
        L[k] = v
    c = dict(ALPHA=0.6, KRR=3.0, ICE_LAM=1.0, GL_LAM=1.0, LIB_TAU=0.9, GL_COVERED_ONLY=None, FILL_EMPTY_OURS=None,
             OURS_GAP_BETA=None, REL_TH=600.0, PC_E1=dict(rel_promo=150.0))
    c.update(consts or {})
    return dict(lists=L, smiles=smiles, ice=ice or {m: {} for m in mids}, gl=gl or {m: {} for m in mids},
                lib_max={}, pc_meta={}, consts=c, sources=dict(gl_fuse=SRC_GL, ice_fuse=SRC_ICE), **extra)


def letters(n, form="F", prefix="S"):
    return {f"{prefix}{i}": (f"K{prefix}{i}", form) for i in range(n)}


def test_rank2_modes():
    sm = table({"A": ("KA", "F"), "B": ("KB", "F"), "C": ("KC", "F"), "X": ("KX", "F"), "B2": ("KB2", "F", "KB"),
                "Z": (None, "Z", None), **letters(30)})
    R = pe.Replay(mini({"submission_reference.csv": {"m": ["A"]}}, sm))
    lst = ["A", "B", "C"]
    assert R.rank2(lst, ["X", "A"], "rank2") == (["A", "X", "B", "C"], "guess")
    assert R.rank2(lst, ["CCO", "X"], "rank3") == (["A", "B", "X", "C"], "guess")
    assert R.rank2(lst, ["X"], "swap") == (["X", "A", "B", "C"], "guess")
    assert R.rank2(lst, ["X"], "off") == (lst, "off")
    assert R.rank2(lst, ["A", "X"], "rank2") == (lst, "same_as_r1")
    assert R.rank2(lst, ["", "CCO"], "rank2") == (lst, "x1_missing")
    assert R.rank2(lst, ["Z", "X"], "rank2") == (lst, "x1_invalid")
    assert R.rank2(["A", "C", "B"], ["B"], "rank2")[0] == ["A", "B", "C"]          # дубль по ключу убран
    assert R.rank2(["CCO"], ["X"], "rank2")[0] == ["CCO", "X"]                       # заглушка 1-й — ключа нет
    # стерео-вариант: другой score_key, то же тождество метрики — rank2 оставляет оба, rank2_ident — один
    assert R.rank2(["A", "C", "B"], ["B2"], "rank2")[0] == ["A", "B2", "C", "B"]
    assert R.rank2(["A", "C", "B"], ["B2"], "rank2_ident")[0] == ["A", "B2", "C"]
    assert R.rank2(["A", "B"], ["B2"], "rank2_ident") == (["A", "B2"], "guess")
    long = [f"S{i}" for i in range(25)]
    assert R.rank2(long, ["X"], "rank2")[0] == long[:1] + ["X"] + long[1:24]
    lists = {"m1": lst, "m2": lst, "m3": ["CCO"]}
    R.L["engine"] = {"m1": ["X"], "m2": ["A"], "m3": []}
    R.L["ours"] = {"m3": ["C", "C", "B"]}
    out, st = R.post(lists, "rank2", fill=True)
    assert st == dict(rows=3, x1_missing=1, x1_invalid=0, same_as_r1=1, guess=1, fill_ours_rows=1)
    assert out == {"m1": ["A", "X", "B", "C"], "m2": lst, "m3": ["C", "B"]}


def gate_dump(**over):
    sm = table({**{f"b{i}": (f"kb{i}", "F") for i in range(30)}, **{f"p{i}": (f"kp{i}", "F") for i in range(8)},
                "pdup": ("kb3", "F")})
    base = [f"b{i}" for i in range(30)]
    pc = ["p0", "pdup", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    mids = ["lib", "nometa", "gentle", "agg", "promS", "promRel", "nan", "empty"]
    L = {"submission_reference.csv": {m: ["b0"] for m in mids}, "base_tail": {m: base for m in mids if m != "empty"},
         "pubchem": {m: pc for m in mids if m not in ("nometa", "empty")}}
    meta = dict(fz_top=500.0, best_pool_fz=400.0, S=2.0, top_pop=10.0)                 # rel 100: мягкие слоты
    d = mini(L, sm, **over)
    d["lib_max"] = {m: (0.95 if m == "lib" else 0.5) for m in mids}
    d["pc_meta"] = {"lib": meta, "gentle": meta, "agg": dict(meta, best_pool_fz=-200.0),
                    "promS": dict(meta, S=7.0), "promRel": dict(meta, best_pool_fz=320.0), "nan":
                    dict(meta, best_pool_fz=float("nan"))}
    d["pc_meta"]["promRel"]["fz_top"] = 480.0
    return d, base


def test_gate_row():
    d, base = gate_dump()
    R = pe.Replay(d)
    kw = dict(lib_tau=0.9, rel_th=600.0, rel_promo=150.0, s_tau=6.0, pop_tau=5.0, slots=pe.SLOTS_E006)
    g = {m: R.gate_row(m, **kw) for m in R.mids}
    pcs = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]                   # pdup: ключ уже в базе
    gentle = pe.merge_slots(base[:25], [f"kb{i}" for i in range(25)], pcs, [f"kp{i}" for i in range(8)],
                            pe.SLOTS_E006[1])
    assert g["lib"] == (base[:25], "untouched") and g["nometa"] == (base[:25], "no_pc")
    assert g["gentle"] == (gentle, "gentle") and gentle[3] == "p0" and gentle[:3] == base[:3]
    agg, why = g["agg"]                                                       # rel 700 > 600: слоты 2, 4, …, promo
    assert why == "aggressive+promoted" and agg[:5] == ["p0", "b0", "b1", "p1", "b2"]
    assert g["promS"][1] == "gentle+promoted" and g["promS"][0][0] == "p0"
    assert g["promRel"][1] == "gentle+promoted"                              # rel 160 > 150
    assert g["nan"][1] == "aggressive+promoted"                               # best_pool_fz NaN → rel 1e9
    assert g["empty"] == (["CCO"], "no_pc")
    assert R.gate_row("gentle", **dict(kw, rel_promo=170.0))[0] == gentle
    assert R.gate_row("promRel", **dict(kw, rel_promo=170.0))[1] == "gentle"
    assert R.gate_row("gentle", **dict(kw, s_tau=1.0, pop_tau=11.0))[1] == "gentle"
    assert R.gate_row("gentle", **dict(kw, s_tau=1.0))[1] == "gentle+promoted"
    assert all(len(v[0]) <= 25 for v in g.values())
    _, st = R.gate_lists()
    assert st == dict(untouched=1, gentle=3, aggressive=2, no_pc=2, promoted=4)
    # ключи пула BASE из дампа (base_keys) вместо ключей SMILES: pdup больше не дубль базы
    d2, _ = gate_dump(base_keys={"gentle": [f"pool{i}" for i in range(30)]})
    assert "pdup" in pe.Replay(d2).gate_row("gentle", **kw)[0]


def window_case(seed, n=30, full=False):
    rng = random.Random(seed)
    cands = [f"s{i}" for i in range(n)]
    keys = [f"k{i}" for i in range(n)]
    forms = [rng.choice("ABC") for _ in range(n)]
    scores = sorted((rng.random() for _ in range(n)), reverse=True)
    sims = []
    for _ in range(2):
        sims.append({s: (rng.gauss(0, 1) if full or rng.random() < 0.6 else None) for s in cands})
    return cands, keys, scores, forms, sims


def test_covered_multi():
    R = pe.Replay(mini({"submission_reference.csv": {"m": ["A"]}}, {}))
    moved = 0
    for seed in range(200):
        c, k, sc, f, (ice, gl) = window_case(seed)
        assert R.covered_multi(c, k, sc, f, [{}, gl], [1.0, 0.7]) == R.covered(c, k, sc, f, gl, 0.7)
        o = R.covered_multi(c, k, sc, f, [ice, gl], [0.5, 1.0])
        assert sorted(o) == list(range(len(c)))
        for i, j in enumerate(o):                                           # непокрытые — на своих местах
            if not any(isinstance(s.get(c[j]), float) for s in (ice, gl)):
                assert i == j
        c, k, sc, f, (ice, gl) = window_case(seed, full=True)
        want = R.gl_fuse.rerank_multi(c, k, sc, f, [ice, gl], [0.5, 1.0], top_n=len(c))
        assert R.covered_multi(c, k, sc, f, [ice, gl], [0.5, 1.0]) == want
        moved += want != list(range(len(c)))
    assert moved > 100


def test_finite_falls_back_to_key():
    R = pe.Replay(mini({"submission_reference.csv": {"m": ["A"]}}, table({"A": ("KA", "F")})))
    assert R.finite({"A": None, "KA": 1.0}, ["A"]) == 1                     # как _finite_coverage оверлея
    assert R.finite({"A": None}, ["A"]) == 0 and R.finite({"A": float("nan")}, ["A"]) == 0
    assert R.finite({"KA": "x"}, ["A"]) == 0


def row_dump():
    rng = random.Random(3)
    sm = table({f"s{i}": (f"k{i}", rng.choice("ABCD")) for i in range(60)})
    mids = [f"m{i}" for i in range(12)]
    L = {"submission_reference.csv": {}, "prefusion": {}, "engine": {}, "ours": {}}
    ice, gl = {}, {}
    for i, m in enumerate(mids):
        pool = [f"s{j}" for j in range(60)]
        L["prefusion"][m] = rng.sample(pool, 25)
        L["engine"][m] = rng.sample(pool, 30) if i else []
        L["ours"][m] = rng.sample(pool, 30)
        L["submission_reference.csv"][m] = rng.sample(pool, 25)
        cov = rng.sample(pool, 40)
        ice[m] = {} if i % 4 == 0 else {s: (rng.gauss(0, 1) if i % 4 != 1 else None) for s in cov}
        gl[m] = {s: rng.gauss(0, 1) for s in cov} if i % 3 == 0 else {}
    return mini(L, sm, ice=ice, gl=gl, consts=dict(OURS_GAP_BETA=1.0, GL_COVERED_ONLY="final"))


def test_row_interfaces():
    R = pe.Replay(row_dump())
    for m in R.mids:
        for b in (0.5, 1.0):
            assert R.row(m, ours_beta=b, ours_scope="gap") == R.row(m, beta_gap=b)
            assert R.row(m, ours_beta=b, ours_scope="all") == R.row(m, beta_gl=b, beta_ice=b)
        assert R.row(m) == R.row(m, beta_gap=0.0)
        assert R.row(m, window=80, covered="final", krr=5.0) == R.row(m, window=80, covered="final", krr=5.0,
                                                                     first=R.L["prefusion"][m])
    assert set(R.branches().values()) <= {"no_engine", "glacier", "ice", "gap", "unrescored"}
    assert R.branches()["m0"] == "no_engine"
    th = R.theta0()
    assert set(pe.STAGE_A + pe.STAGE_B) <= set(th) and th["beta_gap"] == 1.0 and th["covered"] == "final"
    with pytest.raises(KeyError):
        R.final({"alpah": 1.0})
    with pytest.raises(ValueError):
        R.final({"rank2_mode": "rank4"})
    d = row_dump()
    d.pop("pc_meta")
    with pytest.raises(ValueError, match="гейт"):                           # без pc_meta гейт не повторяется
        pe.Replay(d).final({"lib_tau": 0.5})
    assert R._theta({"slots": "dense"})["slots"] == pe.SLOT_SCHEDULES["dense"]
    assert R._theta({"covered": "off"})["covered"] is None
    pre = R.pre_rank2({"beta_gap": 0.5, "window": 60, "covered": "gl", "gl_without_ice": True})
    assert pre == {m: R.row(m, beta_gap=0.5, window=60, covered="gl", gl_without_ice=True) for m in R.mids}


def test_offline_dump_needs_keys():
    d = mini({"submission_reference.csv": {"m": ["A"]}}, {}, meta=dict(keys_mode="offline"))
    with pytest.raises(ValueError, match="pseudo_keys"):
        pe.Replay(d)
    d["meta"]["keys_filled"] = dict(rdkit="2026.03.3")
    pe.Replay(d)
    d["meta"] = dict(keys_mode="kernel")
    assert pe.Replay(d).rank2_mode0 == "off"


def test_rr_matches_score():
    d = row_dump()
    R = pe.Replay(d)
    rng = random.Random(5)
    ans = pd.DataFrame({"molecule_id": R.mids, "smiles": [f"ANS{i}" for i in range(len(R.mids))]})
    pe.KEY_CACHE.update({s: v["ident"][0] for s, v in d["smiles"].items()})
    pe.KEY_CACHE.update({f"ANS{i}": f"k{rng.randrange(60)}" for i in range(len(R.mids))})
    lists = R.run()
    assert np.allclose(R.rr(lists, ans), pe.score(lists, ans).values)
    assert R.rr(lists, ans).max() > 0
    with pytest.raises(ValueError, match="нет молекул дампа"):                 # неполный итог — не молчаливый 0
        R.rr({}, ans)
    assert R.rr(lists, ans.assign(molecule_id="вне_дампа")).sum() == 0         # вне дампа — 0, как в метрике
    with pytest.raises(ValueError, match="догадок"):
        R.rr(dict(lists, **{R.mids[0]: [f"s{i}" for i in range(26)]}), ans)
    ans2 = ans.assign(smiles=[f"NEW{i}" for i in range(len(ans))], mk=[f"k{i}" for i in range(len(ans))])
    R.answer_key_col, R.answer_key_spot = "mk", 0                            # готовые ключи: RDKit не нужен
    assert R.rr({m: [f"s{i}"] for i, m in enumerate(R.mids)}, ans2).tolist() == [1.0] * len(ans)


def test_answer_key_col_checked():
    """Готовый ключ ответа сверяется с ключом метрики дампа (SMILES ответа среди кандидатов) и выборочно с RDKit."""
    d = row_dump()
    R = pe.Replay(d)
    R.answer_key_col = "mk"
    ok = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["s1", "s2"], "mk": ["k1", "k2"]})
    assert R.accept(ok) == [{"k1"}, {"k2"}]
    bad = pd.DataFrame({"molecule_id": ["m3"], "smiles": ["s3"], "mk": ["k4"]})          # устаревший ключ колонки
    with pytest.raises(ValueError, match="≠ ключу метрики"):
        R.accept(bad)
    pytest.importorskip("rdkit")
    R2 = pe.Replay(row_dump())
    R2.answer_key_col = "mk"
    want = pe.e006_key("CC(=O)Nc1ccc(O)cc1")
    rd = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CC(=O)Nc1ccc(O)cc1", "OCC(O)CO"],
                       "mk": [want, "XXXXXXXXXXXXXX"]})
    with pytest.raises(ValueError, match="≠ ключу метрики"):                    # вне дампа: RDKit (answer_key_spot)
        R2.accept(rd)
    assert R2._spot_done == 2


def test_consts_defaults_and_rank2_applied(tmp_path):
    """Значения прогона 0 / [] / False — не значения по умолчанию; None — по умолчанию E006; rank2_applied False
    в итоге — θ0 без rank2; итог <имя дампа>_final.json подхватывается сам."""
    d = mini({"submission_reference.csv": {"m": ["A"]}}, table({"A": ("KA", "F")}),
             consts=dict(PC_REL_PROMO=0.0, SLOTS_AGG=[], SLOTS_GENTLE=[], ICE_FALLBACK=None, RANK2_MODE="rank2",
                         S_TAU=None, WINDOW=None))
    R = pe.Replay(d)
    th = R.theta0()
    assert th["rel_promo"] == 0.0 and th["slots"] == [[], []] and R.ice_fallback and th["s_tau"] == 6.0
    assert th["window"] == 40 and th["rank2_mode"] == "rank2" and R._theta(None)["slots"] == ((), ())
    assert pe.Replay(dict(d, consts=dict(d["consts"], ICE_FALLBACK=False))).ice_fallback is False
    assert pe.Replay(d, {"lists": {"final": {}}, "rank2_applied": False}).theta0()["rank2_mode"] == "off"
    assert pe.Replay(d, {"lists": {"final": {}}, "rank2_applied": True}).theta0()["rank2_mode"] == "rank2"
    (tmp_path / "bench_dump.json").write_text(json.dumps(d))
    (tmp_path / "bench_dump_final.json").write_text(json.dumps({"lists": {"final": {"m": ["A"]}}}))
    assert pe.Replay.from_path(tmp_path / "bench_dump.json").final_lists == {"m": ["A"]}
    with pytest.raises(FileNotFoundError):
        pe.Replay.from_path(tmp_path / "bench_dump.json", tmp_path / "нет.json")


def test_no_module_stubs():
    """Replay не подкладывает пустые модули в sys.modules (прежняя заглушка torch ломала torch.nn в том же процессе)."""
    had = sys.modules.get("torch")
    pe.Replay(mini({"submission_reference.csv": {"m": ["A"]}}, {}))
    assert sys.modules.get("torch") is had


def test_mask_check():
    """Контроль масок по ключу метрики: варианты записей (другой score_key, тот же ключ метрики) — утечка; c2b законен
    в PubChem / OURS, v2 — везде, кроме Engine 1, и в производных списках, если пришёл оттуда; сгенерированные Engine 1
    (base_gen по base_tail_keys) — не утечка, без base_gen — unverified."""
    sm = table({"e": ("ke", "F", "M3"), "b": ("kb", "F", "M2"), "g": ("kg", "F", "M3"), "o2": ("ko2", "F", "M2c"),
                "o3": ("ko3", "F", "M3x"), "p2": ("kp2", "F", "M2b"), "x": ("kx", "F", "MX"), "bad": (None, "?", None),
                "v": ("kv", "F", "MV")})
    L = {"submission_reference.csv": {"m1": ["x"], "m2": ["x"]}, "engine": {"m1": ["e", "x", "v"], "m2": ["x"]},
         "base_tail": {"m1": ["b", "g", "x", "v"], "m2": ["x", "bad", "v"]}, "ours": {"m1": ["o2"], "m2": ["o3"]},
         "pubchem": {"m1": ["p2"], "m2": []}, "prefusion": {"m1": ["p2", "b", "x", "v"], "m2": ["x", "v"]},
         "submission.csv": {"m1": ["o2", "x"], "m2": ["x"]}}
    mask = {"c2b": ["M2", "M2b", "M2c"], "c3": ["M3", "M3x"], "v2": ["MV"]}
    d = mini(L, sm)
    final = {"m1": ["g", "o2", "x", "v"], "m2": ["o3"]}
    rep = pe.Replay(d).mask_check(mask, final=final, log=lambda *a: None)
    assert not rep["ok"] and rep["leaks"] == {"engine": 1, "ours": 1} and not rep["base_gen"]
    assert rep["unverified"] == {"base_tail": 4}                     # b, g, v (m1), v (m2): генерация неизвестна
    assert rep["reached"] == {"prefusion": 2, "final": 2}           # b и v у m2 (v2 без Engine 2); g и o3 (c3)
    d["base_gen"], d["base_tail_keys"] = {"m1": ["kg", "kv"], "m2": []}, {"m1": ["kb", "kg", "kx", "kv"],
                                                                           "m2": ["kx", "kbad", "kv"]}
    rep = pe.Replay(d).mask_check(mask, final=final, log=lambda *a: None)
    assert rep["unverified"] == {} and rep["leaks"] == {"engine": 1, "ours": 1, "base_tail": 2}
    assert rep["reached"] == {"prefusion": 2, "final": 1} and rep["examples"]["engine"] == ["m1", "e", "M3"]
    clean = pe.Replay(mini({k: v for k, v in L.items() if k in ("submission_reference.csv", "prefusion")}, sm))
    assert clean.mask_check({"c2b": ["M9"], "c3": []}, final={}, log=lambda *a: None)["ok"]


# ---- симулятор кернела: ячейки слияния ноутбука m7 на настоящих SMILES ------------------------------------------------
POOL = [
    # C7H16O
    "CCCCCCCO", "CCCCCC(C)O", "CCCCC(O)CC", "CCCC(O)CCC", "CC(C)CCCCO", "CC(C)CCC(C)O", "CCC(C)CCCO",
    "CC(C)(C)CCCO", "CC(C)C(C)CCO", "CCC(CC)CCO", "CCOCCCCC", "COCCCCCC", "CCCOCCCC",
    # C6H13NO2 (+ стерео-варианты: другой score_key не обязателен, тождество метрики то же)
    "CC(C)CC(N)C(=O)O", "CC(C)C[C@H](N)C(=O)O", "CC(C)C[C@@H](N)C(=O)O", "CCC(C)C(N)C(=O)O", "CCCCC(N)C(=O)O",
    "NCCCCCC(=O)O", "CC(C)C(N)CC(=O)O", "CN(C)CCCC(=O)O",
    # C8H10O
    "CCc1ccccc1O", "CCc1cccc(O)c1", "CCc1ccc(O)cc1", "Cc1ccc(C)c(O)c1", "Cc1cc(C)cc(O)c1", "COc1ccccc1C",
    "COCc1ccccc1", "OCCc1ccccc1", "CC(O)c1ccccc1", "CCOc1ccccc1",
    # C5H10O2
    "CCCCC(=O)O", "CC(C)CC(=O)O", "CCOC(=O)CC", "COC(=O)CCC", "CC(C)(C)C(=O)O", "CCC(C)C(=O)O",
    # таутомеры: один ключ метрики
    "CC(=O)CC(C)=O", "CC(O)=CC(C)=O", "O=c1cccc[nH]1", "Oc1ccccn1",
    # прочие формулы
    "c1ccccc1", "CCN", "OCC(O)CO", "CC(=O)Nc1ccc(O)cc1", "CN1CCC[C@H]1c1cccnc1", "OC1CCCCC1",
]


def _m7_cells() -> dict:
    nb = json.load(open(M7_NB))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    marks = dict(gate="def merge(base, base_keys, pc, pc_keys, slots, n=25):", fuse2="def fuse2(",
                 ident="def metric_identity(", tail="METRIC_SOURCE_SHA256 =", covered="def _rerank_covered(",
                 overlay="EXPERIMENT = 'metric_identity_fusion'", factorial="def _factorial_entry(scope):",
                 rank2="MODE = 'rank2'", ice="def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=''):")
    out = {}
    for k, mark in marks.items():
        hit = [c for c in cells if mark in c]
        assert len(hit) == 1, (k, len(hit))
        out[k] = hit[0]
    return out


def _sub(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, old
    return src.replace(old, new)


def _ice_pc_src(cell: str) -> str:
    """Ветка PubChem ячейки ICEBERG ноутбука как есть, без запуска симуляторов (скоры ICE / GLACIER даны готовыми):
    pc_form у молекул с lib_max < LIB_TAU (блок ICE_PC; добавка во вход ICE выброшена), gl_of / gl_rerank, срез BASE до
    25 и перестановка PC[m]['pc'] по ICE / GLACIER с fz0 на 1-м месте pc_fz."""
    a, b = cell.index("    if ICE_PC:"), cell.index("    cands = {m: c for m, c in cands.items() if c}")
    drop = ("extra = ice_fuse.ice_candidates(p['pc'], p['pc_form'], 25)",
            "cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))")
    form = [ln for ln in textwrap.dedent(cell[a:b]).splitlines(keepends=True) if ln.strip() not in drop]
    assert len(form) == len(textwrap.dedent(cell[a:b]).splitlines()) - 2
    return "mids = sorted(BASE, key=lambda m: BASE[m][2])\n" + "".join(form) + cell[cell.index("def gl_of(m):"):]


@functools.lru_cache(maxsize=None)
def _score_key(s):
    from casmi.e1 import chem
    return chem.score_key(s)


def sim_inputs(seed: int, n: int = 18) -> dict:
    """Входы ячейки ICEBERG (ветка PubChem) и ячеек слияния: BASE (до среза — smis, keys, lib_max, scs, forms), хвост
    базы, PubChem раннера (до перестановки ICE / GL; fz_top бывает None — тогда гейт берёт pc_fz[0]), Engine 2, OURS,
    ICE / GLACIER."""
    rng = random.Random(seed)

    def uniq(smis):
        out, seen = [], set()
        for s in smis:
            k = _score_key(s)
            if k not in seen:
                seen.add(k); out.append(s)
        return out

    D = dict(mids=[f"m{seed}_{i:02d}" for i in range(n)], BASE={}, TAIL={}, PC={}, ENG={}, OURS={}, ICE={}, GL={})
    for i, m in enumerate(D["mids"]):
        base = uniq(rng.sample(POOL, rng.randint(0, 34))) if i % 9 else []
        D["TAIL"][m] = base
        D["BASE"][m] = (base, [_score_key(s) for s in base], rng.choice([0.2, 0.5, 0.85, 0.92, 0.97]),
                        [1.0 / (j + 1) for j in range(len(base))], [""] * len(base))
        if rng.random() < 0.8 and i % 9:
            pc = uniq(rng.sample(POOL, rng.randint(0, 20)))
            fz = sorted((rng.uniform(-500, 1500) for _ in pc), reverse=True)
            D["PC"][m] = dict(pc=pc, pc_keys=[_score_key(s) for s in pc], pc_fz=fz,
                              fz_top=fz[0] if fz and i % 3 != 1 else None,
                              best_pool_fz=rng.choice([float("nan"), rng.uniform(-500, 1500), 200.0]),
                              S=rng.choice([None, rng.uniform(3, 9)]), top_pop=rng.uniform(0, 10))
        eng = uniq(rng.sample(POOL, rng.randint(5, 30))) if rng.random() < 0.85 and i % 7 != 3 else []
        D["ENG"][m] = {"smiles": eng, "keys": [_score_key(s) for s in eng]}
        D["OURS"][m] = rng.sample(POOL, rng.randint(0, 30)) if rng.random() < 0.85 else []
        cov = rng.sample(POOL, rng.randint(10, 40))
        r = rng.random()
        D["ICE"][m] = ({} if r < 0.2 else {s: None for s in cov} if r < 0.35
                       else {s: (rng.gauss(0, 1) if rng.random() < 0.8 else None) for s in cov})
        D["GL"][m] = {s: rng.gauss(0, 1) for s in rng.sample(cov, len(cov) // 2)} if rng.random() < 0.55 else {}
    return D


K0 = dict(ALPHA=0.6, KRR=3.0, GL_LAM=1.0, ICE_LAM=1.0, LIB_TAU=0.9, REL_TH=600.0, PROMO=150.0, S_TAU=6.0, POP_TAU=5.0,
          SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], GAP=1.0, ALL=None, NOGL=None, window=40,
          ICE_PC=True)


def theta_of(k: dict) -> dict:
    return dict(alpha=k["ALPHA"], krr=k["KRR"], gl_lam_final=k["GL_LAM"], ice_lam_fallback=k["ICE_LAM"],
                beta_gap=k["GAP"] or 0.0, beta_gl=k["ALL"] or 0.0, beta_ice=k["ALL"] or k["NOGL"] or 0.0,
                window=k["window"], lib_tau=k["LIB_TAU"], rel_th=k["REL_TH"], rel_promo=k["PROMO"], s_tau=k["S_TAU"],
                pop_tau=k["POP_TAU"], slots=[k["SLOTS_AGG"], k["SLOTS_GENTLE"]])


def run_kernel(D: dict, wd: pathlib.Path, k: dict) -> tuple[dict, dict]:
    """Ветка PubChem ячейки ICEBERG (24), ячейки 28 (гейт), 30 (fuse2), 32, 33 (хвост), GL-COVERED, 35 (оверлей =
    контроль), 38 (E006), rank2 ноутбука m7 с константами k в папке wd → (дамп как ячейка PSEUDO-DUMP — новый формат
    K3, итоговый дамп после rank2)."""
    import rdkit
    pk = pe._builder()
    C = _m7_cells()
    mids = D["mids"]
    wd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"molecule_id": mids, "smiles": "CCO"}).to_csv(wd / "sample_submission.csv", index=False)
    for st, f in (("ice", "ice_work/ice_out.json.meta.json"), ("glacier", "gl_work/gl_out.json.meta.json")):
        (wd / f).parent.mkdir(exist_ok=True)
        (wd / f).write_text(json.dumps({"status": "ok"}))
    sim_gl, sim_ice = pe.load_module("sim_gl_fuse", SRC_GL), pe.load_module("sim_ice_fuse", SRC_ICE)
    g = dict(pd=pd, np=np, os=os, json=json, time=time, T0=time.time(), print=lambda *a, **kw: None,
             te=pd.DataFrame({"molecule_id": mids, "adduct": "[M+H]+", "nm": 100.0}), BASE=copy.deepcopy(D["BASE"]),
             PC=copy.deepcopy(D["PC"]), LIB_TAU=k["LIB_TAU"], REL_TH=k["REL_TH"], SLOTS_AGG=list(k["SLOTS_AGG"]),
             SLOTS_GENTLE=list(k["SLOTS_GENTLE"]), COMP=str(wd), CLAW_ICE_HEALTH="ok", CLAW_GL_HEALTH="ok", n_err=0,
             PC_E1_INFO={}, E1_OWN_INFO={}, torch=None, dev="cpu", ENG=copy.deepcopy(D["ENG"]),
             ICE_SCORES=copy.deepcopy(D["ICE"]), ice_fuse=sim_ice, gl_fuse=sim_gl, ICE_LAM=k["ICE_LAM"],
             GL_LAM=k["GL_LAM"], chem=types.SimpleNamespace(score_key=_score_key),
             BASE_TAIL_CANDIDATES=copy.deepcopy(D["TAIL"]), rdkit=rdkit, IS_RERUN=False, display=lambda *a: None,
             sha256=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(), OURS=copy.deepcopy(D["OURS"]),
             GL_SCORES=copy.deepcopy(D["GL"]), ICE_PC=k["ICE_PC"], BASE_ICE=False, TOPN=60,
             ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
             gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    gate = _sub(C["gate"], "S_TAU, POP_TAU = 6.0, 5.0", f"S_TAU, POP_TAU = {k['S_TAU']!r}, {k['POP_TAU']!r}")
    gate = _sub(gate, "(rel > 150.0)", f"(rel > {k['PROMO']!r})")
    fuse2 = _sub(C["fuse2"], "ALPHA, KRR = 0.6, 3.0", f"ALPHA, KRR = {k['ALPHA']!r}, {k['KRR']!r}")
    fac = _sub(C["factorial"], "'window': 40", f"'window': {k['window']!r}")
    cwd = os.getcwd()
    os.chdir(wd)
    try:
        exec(pk.GAP_FUSE3.format(beta=k["GAP"], beta_all=k["ALL"], beta_nogl=k["NOGL"]), g)
        for src in (_ice_pc_src(C["ice"]), gate, fuse2, C["ident"], C["tail"], C["covered"], C["overlay"]):
            exec(compile(src, "m7_cell", "exec"), g)
        sha = hashlib.sha256((wd / "submission.csv").read_bytes()).hexdigest()   # _e004_postflight
        (wd / "e004_verification.json").write_text(json.dumps(
            {"experiment": "E004", "hashes": {"submission.csv": sha}, "processed_ids": sorted(mids)}))
        exec(compile(fac, "m7_factorial", "exec"), g)
        # PSEUDO-DUMP (до rank2)
        lists = {n: {str(m): list(v) for m, v in src.items()} for n, src in (
            ("prefusion", g["PREFUSION_LISTS"]), ("base_tail", g["BASE_TAIL_CANDIDATES"]),
            ("fusion_overflow", g["FUSION_OVERFLOW"]), ("ours", g["OURS"]))}
        lists["engine"] = {m: v["smiles"] for m, v in g["ENG"].items()}
        lists["pubchem"] = {m: list(v.get("pc", [])) for m, v in g["PC"].items()}
        for f in ("submission.csv", "submission_reference.csv", "submission_e004_control.csv"):
            lists[f] = {str(r.molecule_id): str(r.smiles).split(";") for r in pd.read_csv(f).itertuples(index=False)}
        allsm = sorted({s for d in lists.values() for v in d.values() for s in v if s})
        dump = dict(
            lists=lists,
            smiles={s: dict(key=g["chem"].score_key(s), formula=g["_form2"](s), ident=g["metric_identity"](s))
                    for s in allsm},
            ice={m: g["ICE_SCORES"].get(m, {}) for m in mids}, gl={m: g["gl_of"](m) for m in mids},
            lib_max={m: float(v[2]) for m, v in g["BASE"].items()},
            pc_meta={m: {kk: v.get(kk) for kk in ("fz_top", "best_pool_fz", "S", "top_pop")} for m, v in g["PC"].items()},
            consts=dict(ALPHA=g["ALPHA"], KRR=g["KRR"], ICE_LAM=g["ICE_LAM"], GL_LAM=g["GL_LAM"], LIB_TAU=g["LIB_TAU"],
                        GL_COVERED_ONLY=g["GL_COVERED_ONLY"], FILL_EMPTY_OURS=None, OURS_GAP_BETA=g["OURS_GAP_BETA"],
                        OURS_ALL_BETA=g["OURS_ALL_BETA"], OURS_NOGL_BETA=g["OURS_NOGL_BETA"],
                        REL_TH=g["REL_TH"], S_TAU=k["S_TAU"], POP_TAU=k["POP_TAU"], SLOTS_AGG=g["SLOTS_AGG"],
                        SLOTS_GENTLE=g["SLOTS_GENTLE"], PC_REL_PROMO=k["PROMO"], CELL19_ICE=g["CELL19_ICE"],
                        RANK2_MODE="rank2", WINDOW=k["window"], ICE_FALLBACK=True, ICE_PC=g["ICE_PC"]),
            sources=dict(gl_fuse=SRC_GL, ice_fuse=SRC_ICE, gl_covered_cell=C["covered"], e2rank2_cell=C["rank2"]),
            eng_keys={m: v["keys"] for m, v in g["ENG"].items()}, base_keys={m: v[1] for m, v in g["BASE"].items()},
            pc_raw={m: list(v["pc"]) for m, v in D["PC"].items()},
            pc_raw_fz={m: list(v["pc_fz"]) for m, v in D["PC"].items()},
            meta=dict(keys_mode="kernel", rdkit=rdkit.__version__, bench=True, holdout_models=False))
        exec(compile(C["rank2"], "m7_rank2", "exec"), g)
        fin = {str(r.molecule_id): str(r.smiles).split(";") for r in pd.read_csv("submission.csv").itertuples(index=False)}
    finally:
        os.chdir(cwd)
    return json.loads(json.dumps(dump)), {"lists": {"final": fin}}


needs_m7 = pytest.mark.skipif(not M7_NB.is_file(), reason="нет собранного ноутбука m7 (prepare_kaggle_e006 --out clean_m7_kernel)")


@pytest.fixture(scope="module", params=[11, 13])
def sim(tmp_path_factory, request):
    pytest.importorskip("rdkit")
    if not M7_NB.is_file():
        pytest.skip("нет собранного ноутбука m7")
    wd = tmp_path_factory.mktemp(f"sim{request.param}")
    D = sim_inputs(request.param)
    dump, final = run_kernel(D, wd / "k0", K0)
    return D, dump, final, wd


@needs_m7
def test_kernel_sim_verify(sim):
    D, dump, final, wd = sim
    R = pe.Replay(dump, final)
    rep = R.verify(workdir=str(wd), log=lambda *a, **k: None)
    assert not rep["skipped"] and R.supports["pc_reorder"] and rep["pubchem"] == len(D["mids"])
    assert rep["lists.final"] == len(D["mids"]) and rep["rank2_stats"]["guess"] > 0
    assert R.final() == final["lists"]["final"]
    br = R.branches()
    assert {"glacier", "ice", "no_engine"} <= set(br.values()), br
    assert rep["merge_stats"]["promoted"] and rep["merge_stats"]["untouched"] and rep["merge_stats"]["no_pc"]
    # ячейка ICEBERG переставила списки PubChem (у части молекул), у части гейт взял f·z из pc_fz[0] (fz_top None)
    assert sum(dump["lists"]["pubchem"][m] != dump["pc_raw"][m] for m in dump["pc_raw"]) > 0
    assert any(v["fz_top"] is None and dump["pc_raw"][m] for m, v in dump["pc_meta"].items())
    # старый формат (без eng_keys / base_keys / meta / pc_raw / новых consts и sources): то же, rank2 — явно; f·z
    # 1-го места — в fz_top (pc_raw_fz нет)
    old = copy.deepcopy(dump)
    for f in ("eng_keys", "base_keys", "meta", "pc_raw", "pc_raw_fz"):
        old.pop(f)
    for f in ("S_TAU", "POP_TAU", "SLOTS_AGG", "SLOTS_GENTLE", "PC_REL_PROMO", "CELL19_ICE", "RANK2_MODE", "WINDOW",
              "ICE_FALLBACK", "ICE_PC", "OURS_ALL_BETA", "OURS_NOGL_BETA"):
        old["consts"].pop(f)
    old["consts"]["PC_E1"] = dict(rel_promo=K0["PROMO"])
    old["sources"] = dict(gl_fuse=SRC_GL, ice_fuse=SRC_ICE)
    assert not pe.Replay(old).supports["gate"]                         # fz_top None и нет pc_raw_fz: гейт не повторить
    for m, v in old["pc_meta"].items():
        if v["fz_top"] is None and dump["pc_raw_fz"][m]:
            v["fz_top"] = dump["pc_raw_fz"][m][0]
    assert pe.Replay(old).theta0()["rank2_mode"] == "off"
    R0 = pe.Replay(old, final, rank2_mode="rank2")
    rep0 = R0.verify(workdir=str(wd), log=lambda *a, **k: None)
    assert rep0["skipped"] == ["pubchem"] and R0.theta0() == R.theta0() and not R0.supports["pc_reorder"]
    assert rep0["prefusion"] == rep0["submission.csv (вся цепочка)"] == len(D["mids"])


@needs_m7
@pytest.mark.parametrize("name,over", [
    ("alpha_krr", dict(ALPHA=0.3, KRR=5.0)),
    ("ours_all", dict(GAP=None, ALL=0.5)),
    ("gap_nogl", dict(GAP=1.0, NOGL=0.7)),
    ("nogl_only", dict(GAP=None, NOGL=1.5)),
    ("window80_lams", dict(window=80, GL_LAM=2.0, ICE_LAM=0.4)),          # λ — и перестановка списка PubChem
    ("pc_lams", dict(GL_LAM=0.2, ICE_LAM=3.0)),
    ("gate", dict(LIB_TAU=0.88, REL_TH=100.0, PROMO=50.0, S_TAU=4.0, POP_TAU=2.0, SLOTS_AGG=[2, 3, 4, 5, 6],
                  SLOTS_GENTLE=[2, 4, 6, 8, 10])),                         # LIB_TAU внутри точного (0.85, 0.92]
    ("all", dict(ALPHA=1.2, KRR=1.5, GAP=0.4, ALL=0.2, window=80, GL_LAM=0.5, ICE_LAM=2.0, PROMO=400.0)),
    ("nopc_lib_tau_down", dict(ICE_PC=False, LIB_TAU=0.8, GL_LAM=1.5)),   # без ICE_PC LIB_TAU — только гейт
    ("nopc_lib_tau_up", dict(ICE_PC=False, LIB_TAU=0.95, PROMO=50.0)),
])
def test_kernel_sim_theta(sim, name, over):
    """Replay базового дампа с θ = константы k ≡ ноутбук, прогнанный с константами k (вся цепочка, после rank2)."""
    D, dump, _, wd = sim
    k = dict(K0, **over)
    if not k["ICE_PC"]:                                                     # базовый прогон того же ноутбука без ICE_PC
        dump, _ = run_kernel(D, wd / f"k0_{name}", dict(K0, ICE_PC=False))
    _, fin_k = run_kernel(D, wd / name, k)
    R = pe.Replay(dump)
    assert R.supports["lib_tau"] == (not k["ICE_PC"])
    got = R.final(theta_of(k))
    bad = [m for m in D["mids"] if got[m] != fin_k["lists"]["final"][m]]
    assert not bad, (name, bad[:3])
    assert got != R.final() or name == "gate"
    if name in ("window80_lams", "pc_lams"):                               # λ переставили и сами списки PubChem
        assert R.pc_lists(theta_of(k)) != R.pc_lists()


@needs_m7
def test_kernel_sim_lib_tau_bounds(sim):
    """С ICE_PC LIB_TAU переигрывается только там, где ни одна молекула со списком PubChem не меняет сторону порога
    (скоров ICE / GLACIER для другой стороны в дампе нет): вне интервала — ValueError, внутри — гейт тот же."""
    D, dump, _, wd = sim
    R = pe.Replay(dump)
    v = [float(dump["lib_max"][m]) for m in D["mids"] if dump["pc_raw"].get(m)]
    lo, hi = R.lib_tau_exact()
    assert (lo, hi) == (max((x for x in v if x < 0.9), default=-math.inf), min((x for x in v if x >= 0.9),
                                                                                 default=math.inf))
    assert math.isfinite(lo) and math.isfinite(hi) and not R.supports["lib_tau"]
    for bad in (lo, hi + 0.01, 0.5):
        with pytest.raises(ValueError, match="LIB_TAU"):
            R.final({"lib_tau": bad})
    assert R.final({"lib_tau": hi}) == R.final({"lib_tau": (lo + 0.9) / 2}) == R.final()


@needs_m7
def test_verify_detects_mismatch(sim):
    D, dump, final, wd = sim
    m = next(m for m in D["mids"] if len(dump["lists"]["submission.csv"][m]) > 2 and dump["lists"]["engine"].get(m))
    for name in ("prefusion", "submission.csv", "submission_reference.csv", "submission_e004_control.csv",
                 "fusion_overflow", "pubchem"):
        bad = copy.deepcopy(dump)
        mm = next(x for x in D["mids"] if len(set(bad["lists"][name].get(x, []))) > 2 and bad["lists"]["engine"].get(x))
        lst = bad["lists"][name][mm]
        lst[0], lst[1] = lst[1], lst[0]
        with pytest.raises(AssertionError, match="не воспроизведён"):
            pe.Replay(bad, final).verify(workdir=str(wd), log=lambda *a, **k: None)
    fbad = copy.deepcopy(final)
    fbad["lists"]["final"][m] = fbad["lists"]["final"][m][::-1]
    with pytest.raises(AssertionError, match="lists.final"):
        pe.Replay(dump, fbad).verify(workdir=str(wd), log=lambda *a, **k: None)
    cbad = copy.deepcopy(dump)                                            # константа прогона записана не та
    cbad["consts"]["KRR"] = 2.0
    with pytest.raises(AssertionError):
        pe.Replay(cbad, final).verify(workdir=str(wd), log=lambda *a, **k: None)
    rbad = copy.deepcopy(dump)                                            # порт rank2 ≠ ячейке (ячейка — rank3)
    rbad["sources"]["e2rank2_cell"] = rbad["sources"]["e2rank2_cell"].replace(
        "toks[:1] + [x1] + toks[1:]", "toks[:2] + [x1] + toks[2:]")
    with pytest.raises(AssertionError, match="песочнице"):
        pe.Replay(rbad).verify(workdir=str(wd), log=lambda *a, **k: None)


@needs_m7
def test_cli_main(sim, tmp_path, monkeypatch, capsys):
    D, dump, final, wd = sim
    rng = random.Random(2)
    (tmp_path / "pseudo_dump.json").write_text(json.dumps(dump))
    (tmp_path / "pseudo_dump_final.json").write_text(json.dumps(final))
    ans = pd.DataFrame({"molecule_id": D["mids"], "smiles": [rng.choice(POOL) for _ in D["mids"]],
                        "source_split": [rng.choice(["npx", "nph"]) for _ in D["mids"]],
                        "cls": [["1", "2", "2b", "3"][i % 4] for i in range(len(D["mids"]))],
                        "weight": [0.0 if i % 5 == 0 else 1.0 for i in range(len(D["mids"]))]})
    ans.to_csv(tmp_path / "answers.csv", index=False)
    (tmp_path / "mask.json").write_text(json.dumps({"c2b": [], "c3": ["NOTAMETRICKEY0"]}))
    monkeypatch.setattr(sys, "argv", ["pseudo_eval.py", "--dump", str(tmp_path / "pseudo_dump.json"), "--answers",
                                      str(tmp_path / "answers.csv"), "--strata", "source_split", "--mask",
                                      str(tmp_path / "mask.json")])
    monkeypatch.setattr(tempfile, "tempdir", str(wd))            # песочница rank2 — во временной папке теста
    pe.main()
    out = capsys.readouterr().out
    assert "lists.final" in out and "mrr_npx" in out and "mrr_rank2" in out and "после" in out
    assert "взвешенный (weight)" in out and "wmrr" in out and "mrr_cls2b" in out and "маски бенчмарка" in out
    R = pe.Replay.from_path(tmp_path / "pseudo_dump.json")                  # итог — рядом, подхватывается сам
    assert R.final_lists == final["lists"]["final"]
    assert np.allclose(R.rr(R.final(), ans), pe.score(final["lists"]["final"], ans).values)
    a = pe.read_answers(tmp_path / "answers.csv")
    assert a["cls"].tolist()[:4] == ["1", "2", "2b", "3"] and pe.wmean(np.ones(len(a)), a["weight"]) == 1.0
    # утечка маски (ключ метрики кандидата Engine 2) и молекулы вне дампа — выход с ошибкой
    m = next(m for m in D["mids"] if dump["lists"]["engine"].get(m))
    leak = dump["smiles"][dump["lists"]["engine"][m][0]]["ident"][0]
    (tmp_path / "mask.json").write_text(json.dumps({"c2b": [leak], "c3": []}))
    with pytest.raises(SystemExit, match="утечки"):
        pe.main(sys.argv[1:] + ["--no-cell-check"])
    ans.assign(molecule_id=ans.molecule_id + "x").to_csv(tmp_path / "other.csv", index=False)
    with pytest.raises(SystemExit, match="нет в дампе"):
        pe.main(["--dump", str(tmp_path / "pseudo_dump.json"), "--answers", str(tmp_path / "other.csv")])


@needs_m7
def test_error_decomp_reproduces_covered_build(sim, tmp_path, capsys):
    """error_decomp_pseudo: окно и контроль — с β по веткам, окном, covered / fill из consts (сборки --gl-covered-only
    final и --ours-all-beta; прежняя проверка ours_beta / ours_scope падала на OURS_ALL_BETA), страты --strata — свои
    уровни, --post-rank2 — разбор отправленного списка (после rank2)."""
    import error_decomp_pseudo as ed
    D, dump, final, wd = sim
    assert dump["consts"]["GL_COVERED_ONLY"] == "final"
    rng = random.Random(4)
    ans = pd.DataFrame({"molecule_id": D["mids"], "smiles": [rng.choice(POOL) for _ in D["mids"]],
                        "source_split": [["npx", "nph"][i % 2] for i in range(len(D["mids"]))]})
    ans.to_csv(tmp_path / "answers.csv", index=False)
    d_all, f_all = run_kernel(D, wd / "ed_all", dict(K0, GAP=None, ALL=0.39, window=80))
    assert d_all["consts"]["OURS_ALL_BETA"] == 0.39 and d_all["consts"]["WINDOW"] == 80
    for name, d, f in (("cov", dump, final), ("all", d_all, f_all)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "pseudo_dump.json").write_text(json.dumps(d))
        (tmp_path / name / "pseudo_dump_final.json").write_text(json.dumps(f))
        for post in ([], ["--post-rank2"]):
            out = tmp_path / name / f"decomp{len(post)}.json"
            ed.main(["--dump", str(tmp_path / name / "pseudo_dump.json"), "--answers", str(tmp_path / "answers.csv"),
                     "--no-official", "--strata", "source_split", "--out", str(out)] + post)
            txt = capsys.readouterr().out
            assert "воспроизводит submission.csv и контроль побайтно" in txt
            assert ("MRR lists.final (после rank2 rank2)" in txt) == bool(post)
            res = json.loads(out.read_text())
            assert {r["contributor"] for r in res["tables"]["by_contributor"]} == {"npx", "nph"}
            assert {r["contributor"] for r in res["molecules"]} == {"npx", "nph"}
        pe_main_out = tmp_path / name / "pe.txt"
        pe.main(["--dump", str(tmp_path / name / "pseudo_dump.json"), "--answers", str(tmp_path / "answers.csv"),
                 "--no-cell-check"])
        pe_main_out.write_text(capsys.readouterr().out)
        assert "воспроизведены побайтно" in pe_main_out.read_text()


# ---- реальные дампы псевдотеста (старый формат) -------------------------------------------------------------------------
@pytest.mark.skipif(not all(p.is_file() for p in REAL.values()) or not ANSWERS.is_file(),
                    reason="нет дампов m4 / m5b псевдотеста")
@pytest.mark.parametrize("name,want", [("m4p", (0.6924, 0.6868, dict(x1_missing=2, x1_invalid=0, same_as_r1=56,
                                                                     guess=83))),
                                       ("m5bp", (0.6925, 0.6863, dict(x1_missing=2, x1_invalid=0, same_as_r1=59,
                                                                      guess=80)))])
def test_real_dump(name, want, tmp_path):
    d = json.load(open(REAL[name]))
    R = pe.Replay(d, rank2_mode="rank2")                                   # дамп до rank2: режим не записан
    rep = R.verify(workdir=str(tmp_path), log=lambda *a, **k: None)
    assert rep["skipped"] == ["pubchem", "lists.final"]                    # без pc_raw: λ — только ячейки 30 / 38
    assert rep["prefusion"] == rep["submission_reference.csv"] == rep["submission.csv (вся цепочка)"] == 141
    assert rep["merge_stats"] == dict(untouched=2, gentle=119, aggressive=13, no_pc=7, promoted=71)
    assert {k: rep["rank2_stats"][k] for k in want[2]} == want[2]          # счётчики rank2 из лога кернела
    assert rep["lib_tau_exact"] == pytest.approx((0.8935, 0.9053), abs=1e-4) and not R.supports["pc_reorder"]
    with pytest.raises(ValueError, match="LIB_TAU"):                       # lib_max 0.8935 меняет сторону порога
        R.final({"lib_tau": 0.85})
    ans = pe.read_answers(ANSWERS, log=lambda *a: None)
    R.answer_key_col = "metric_key"                                        # сверен с дампом и выборочно с RDKit
    pre, post = R.rr(R.L["submission.csv"], ans).mean(), R.rr(R.final(), ans).mean()
    assert (round(pre, 4), round(post, 4)) == want[:2]
    t = time.time()
    for i in range(10):
        R.final(dict(R.theta0(), krr=3.0 + 0.1 * i, rel_promo=140.0 + i))  # вся цепочка с пересчётом гейта
    assert (time.time() - t) / 10 < 1.0
