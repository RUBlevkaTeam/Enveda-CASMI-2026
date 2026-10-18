"""Подбор констант слияния (scripts/fusion_tune.py): цель с долями классов, бутстрап (поправка на выбор), половины,
выбор и сжатие θ*, заморозка коротких веток и слияние вариантов covered, возврат к θ0 параметров без действия, утечки
масок по ключу метрики, пригодность дампа, решение; на синтетическом дампе с заложенным оптимумом — ворота (строгие /
мягкие), подбор находит лучшее θ, детерминизм при том же seed (и при другом числе процессов), этап B только с флагом и
подбор гейта PubChem; дымовой прогон на реальном дампе m4 псевдотеста (старый формат, без колонки cls) — если есть."""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fusion_tune as ft  # noqa: E402
import pseudo_eval as pe  # noqa: E402
from test_pseudo_eval import ANSWERS, REAL, mini, table  # noqa: E402

H = pe._builder().HOLDOUT_FILE
QUIET = dict(log=lambda *a, **k: None)


# ---- цель, бутстрап, половины --------------------------------------------------------------------------------------------
def test_parse_weights():
    assert ft.parse_weights(ft.CLASS_WEIGHTS) == {"1": 0.15, "2": 0.45, "2b": 0.10, "3": 0.30}
    assert ft.parse_weights(" a=1 , b=0 ") == {"a": 1.0, "b": 0.0}
    for bad in ("1", "1=-0.5"):
        with pytest.raises(ValueError):
            ft.parse_weights(bad)
    for s in ft.ALT_CLASS_WEIGHTS.split(";"):
        assert math.isclose(sum(ft.parse_weights(s).values()), 1.0)


def test_objective_weights():
    cls = ["1", "1", "2", "2", "2", "3", "x"]
    mult = [1.0, 3.0, 1.0, 1.0, 0.0, 2.0, 1.0]
    obj = ft.Objective(cls, mult, {"1": 0.2, "2": 0.6, "3": 0.2})
    w = obj.weights()
    assert math.isclose(w.sum(), 1.0) and w[6] == 0 and w[4] == 0              # класс без доли, вес 0
    assert math.isclose(w[:2].sum(), 0.2) and math.isclose(w[1] / w[0], 3.0)    # доля класса, внутри — по weight
    rng = np.random.default_rng(0)
    d = rng.normal(size=len(cls))
    for idx in (None, [0, 2, 3, 5], [2, 3], [0, 0, 1, 2]):
        sel = np.arange(len(cls)) if idx is None else np.asarray(idx)
        want = (obj.weights(sel) @ d) if idx != [0, 0, 1, 2] else None
        got = obj(d, idx)
        if want is not None:
            assert math.isclose(got, want)
        assert math.isclose(obj.many(d, sel[None, :])[0], got)
    # в половине без класса 3 доли перенормируются: 1 и 2 — как 0.25 / 0.75
    assert math.isclose(obj.weights([0, 2])[[0, 2]].sum(), 1.0) and math.isclose(obj.weights([0, 2])[0], 0.25)
    assert math.isnan(obj(d, [6]))                                                 # только класс без доли
    with pytest.raises(ValueError):
        ft.Objective(["1", "2"], [1.0, 1.0], {"3": 1.0})
    with pytest.raises(ValueError):
        ft.Objective(["1"], [-1.0], {"1": 1.0})


def test_boot_and_halves():
    obj = ft.Objective(["a"] * 30 + ["b"] * 30, np.ones(60), {"a": 0.5, "b": 0.5})
    codes = np.array(["a"] * 30 + ["b"] * 30, dtype=object)
    b = ft.boot(np.full(60, 0.1), obj, codes, n_boot=500, seed=1)
    assert math.isclose(b["delta"], 0.1) and math.isclose(b["lo"], 0.1) and math.isclose(b["hi"], 0.1)
    d = np.r_[np.random.default_rng(3).normal(0.05, 0.02, 30), np.zeros(30)]
    b1, b2 = (ft.boot(d, obj, codes, n_boot=2000, seed=5) for _ in range(2))
    assert b1 == b2 and 0 < b1["lo"] < b1["delta"] < b1["hi"] and b1["p_pos"] == 1.0 and b1["lo_sel"] == b1["lo"]
    b8 = ft.boot(d, obj, codes, n_boot=2000, seed=5, n_sel=8)                       # поправка на выбор из 8: ниже
    assert b8["lo"] == b1["lo"] and b8["lo_sel"] < b8["lo"] and b8["n_sel"] == 8
    assert ft.boot(d, obj, codes, n_boot=0)["lo"] is None
    codes = np.array([f"s{i % 5}" for i in range(53)], dtype=object)
    H_ = ft.halves(codes, 4, seed=7)
    assert len(H_) == 4 and all(abs(int(h.sum()) * 2 - 53) <= 1 for h in H_)
    for h in H_:
        for c in set(codes):
            m = codes == c
            assert abs(int(h[m].sum()) * 2 - int(m.sum())) <= 1                   # страты пополам
    assert all((a == b).all() for a, b in zip(H_, ft.halves(codes, 4, seed=7)))
    assert not all((H_[0] == h).all() for h in H_[1:])
    # страты из одной молекулы: половина меняется от повтора к повтору, размеры половин — по-прежнему ±1
    single = np.array([f"one{i}" for i in range(7)] + ["big"] * 20, dtype=object)
    Hs = ft.halves(single, 10, seed=0)
    assert all(abs(int(h.sum()) * 2 - 27) <= 1 for h in Hs)
    assert all(len({int(h[i]) for h in Hs}) == 2 for i in range(7))


def space_of(**over):
    p0 = dict(alpha=0.6, krr=3.0, beta_gl=0.0, window=40, rank2_mode="rank2", covered="none")
    space = [dict(name="alpha", kind="log", lo=0.2, hi=2.0, frozen=None), dict(name="krr", kind="log", lo=1, hi=30,
             frozen="ветка"), dict(name="beta_gl", kind="float", lo=0.0, hi=1.0, frozen=None),
             dict(name="window", kind="ordinal", choices=[25, 40, 60, 80], frozen=None),
             dict(name="rank2_mode", kind="cat", choices=["off", "rank2", "rank3"], frozen=None),
             dict(name="covered", kind="cat", choices=["final", "gl", "none"], frozen=None)]
    p0.update(over)
    return p0, space


def test_select_and_shrink():
    p0, space = space_of()
    tr = [(0, dict(alpha=0.6, beta_gl=0.0, window=40, rank2_mode="rank2", covered="none"), 0.5)]
    tr += [(i, dict(alpha=0.2 * i, beta_gl=0.1 * i, window=[25, 60, 80][i % 3], rank2_mode=["off", "rank3"][i % 2],
                    covered="gl"), v) for i, v in zip(range(1, 9), (0.6, 0.7, 0.7, 0.4, 0.69, 0.68, 0.1, 0.2))]
    best, med = ft.select(tr, space, p0, top_frac=0.5)
    assert best["alpha"] == pytest.approx(0.4) and best["krr"] == 3.0                 # равенство 0.7 — меньший номер
    top = [2, 3, 5, 6, 1]                                                            # 5 лучших из 9
    assert med["alpha"] == pytest.approx(math.exp(np.median(np.log([0.2 * i for i in top]))))
    assert med["beta_gl"] == pytest.approx(0.3) and med["covered"] == "gl"
    assert med["window"] == 60 and med["rank2_mode"] == "rank3"                       # окна 80,25,80,25,60 → медиана 60
    assert ft.select(tr[:1], space, p0)[1] == ft.select(tr[:1], space, p0)[0] == p0
    tie = [(0, dict(rank2_mode="rank2"), 1.0), (1, dict(rank2_mode="off"), 1.0)]
    assert ft.select(tie, [space[4]], p0, top_frac=1.0)[1]["rank2_mode"] == "rank2"  # мода с равенством → θ0
    q = dict(p0, alpha=2.4, krr=30.0, beta_gl=0.8, window=80, rank2_mode="off", covered="gl")
    s1, s25, s5 = (ft.shrink(q, p0, s, space) for s in (1.0, 0.25, 0.5))
    assert s1 == dict(q, krr=3.0)                                                    # замороженный — θ0
    assert s25["alpha"] == pytest.approx(0.6 * 4 ** 0.25) and s25["beta_gl"] == pytest.approx(0.2)
    assert s25["window"] == 50 and s25["rank2_mode"] == "rank2" and s25["covered"] == "none"
    assert s5["rank2_mode"] == "off" and s5["window"] == 60
    assert ft.shrink(p0, p0, 0.25, space) == p0                                     # θ* = θ0 → ровно θ0


def test_ship_notes():
    p0 = dict(alpha=0.6, krr=3.0, gl_lam_final=1.0, ice_lam_fallback=1.0, beta_gap=1.0, beta_ice=0.0, beta_gl=0.0,
              window=40, rank2_mode="rank2", gl_without_ice=False, covered="final", rel_th=600.0)
    assert ft.ship_notes(dict(p0), p0) == []
    n = ft.ship_notes(dict(p0, alpha=0.8, window=80, rank2_mode="off", covered="none", beta_gap=1.5), p0)
    assert len(n) == 5 and "ALPHA, KRR" in n[0] and "только 40 / 80" not in n[1]
    assert "без --e2rank2" in n[2] and "без --gl-covered-only" in n[3] and n[4] == "beta_gap: --ours-gap-beta 1.5"
    n = ft.ship_notes(dict(p0, window=60, rank2_mode="rank2_ident", covered="gl", gl_without_ice=True), p0)
    assert "только 40 / 80" in n[0] and "такого режима нет" in n[1] and "if ice and gl" in n[2] and "лишь" in n[3]
    assert ft.ship_notes(dict(p0, beta_gl=0.5, beta_ice=0.5), p0) == ["beta_gl = beta_ice: --ours-all-beta 0.5"]
    assert ft.ship_notes(dict(p0, beta_ice=0.7), p0) == ["beta_ice без beta_gl: --ours-nogl-beta 0.7"]
    assert "OURS_GL_BETA" in ft.ship_notes(dict(p0, beta_gl=0.3), p0)[0]
    gl = ft.ship_notes(dict(p0, gl_lam_final=2.0), p0)[0]                          # дамп без pc_raw: только fuse2 / оверлей
    assert "GL_LAM_FINAL" in gl and "fuse2" in gl and "оверлее" in gl and "без pc_raw" in gl
    assert "отдельная константа запасного ICE" in ft.ship_notes(dict(p0, ice_lam_fallback=0.5), p0)[0]
    gl = ft.ship_notes(dict(p0, gl_lam_final=2.0), p0, pc_reorder=True)[0]        # с pc_raw: λ — константа ноутбука
    assert "правка `GL_LAM` (2.0)" in gl and "целиком" in gl and "GL_LAM_FINAL" not in gl
    assert "правка `ICE_LAM` (0.5)" in ft.ship_notes(dict(p0, ice_lam_fallback=0.5), p0, pc_reorder=True)[0]
    assert ft.ship_notes(dict(p0, rel_th=100.0), p0) == [ft.STAGE_B_WARNING]
    # значения без округления (цель кусочно постоянна: отправить надо ровно оценённое θ)
    x = 0.92221234567891
    assert ft.ship_notes(dict(p0, beta_gap=x), p0) == [f"beta_gap: --ours-gap-beta {x!r}"]
    assert repr(1.234567891) in ft.ship_notes(dict(p0, alpha=1.234567891), p0)[0]
    # θ0 собран с --ours-all-beta: β только без GLACIER — ещё и убрать --ours-all-beta (он важнее)
    pa = dict(p0, beta_gl=1.0, beta_ice=1.0)
    assert "убрать --ours-all-beta" in ft.ship_notes(dict(pa, beta_gl=0.0, beta_ice=0.4), pa)[0]
    assert "без --ours-all-beta" in ft.ship_notes(dict(pa, beta_gl=0.0, beta_ice=0.0), pa)[0]


def test_params_theta_roundtrip():
    th = dict(covered=None, slots=[[2, 4, 6, 8, 10], [4, 8, 12, 16, 20]], window=40.0, gl_without_ice=0, alpha=0.6)
    p = ft.params_of(th)
    assert p["covered"] == "none" and p["slots"] == "e006" and p["window"] == 40 and p["gl_without_ice"] is False
    back = ft.to_theta(p, th)
    assert back["covered"] is None and back["slots"] == th["slots"]
    odd = dict(th, slots=[[3, 5], [7]])
    assert ft.params_of(odd)["slots"] == "theta0" and ft.to_theta(dict(slots="theta0"), odd)["slots"] == [[3, 5], [7]]
    assert ft.to_theta(dict(slots="dense"), th)["slots"] == [list(s) for s in pe.SLOT_SCHEDULES["dense"]]


def test_merge_covered():
    c = dict(ice=0, glacier=50)
    assert ft.merge_covered(["final", "gl", "none"], "final", c, 30)[0] == ["final", "none"]
    assert ft.merge_covered(["final", "gl", "none"], "none", c, 30)[0] == ["gl", "none"]   # без ICE — как θ0 на ice
    assert ft.merge_covered(["final", "gl", "none"], "final", dict(ice=40, glacier=50), 30) == (["final", "gl", "none"],
                                                                                                None)
    ch, note = ft.merge_covered(["final", "gl", "none"], "none", dict(ice=0, glacier=0), 30)
    assert ch == ["none"] and "ветка ice: 0 < 30" in note and "ветка glacier" in note
    assert ft.merge_covered(["final", "gl", "none"], "gl", dict(ice=40, glacier=5), 30)[0] == ["final", "gl"]


def test_build_space_freezing():
    p0 = ft.params_of(dict(alpha=0.6, krr=3.0, gl_lam_final=5.0, ice_lam_fallback=1.0, beta_gap=1.0, beta_ice=0.0,
                           beta_gl=0.0, window=40, rank2_mode="rank2", gl_without_ice=False, covered=None,
                           slots=[list(s) for s in pe.SLOTS_E006]))
    counts = dict(engine=100, glacier=70, ice=0, gap=29, nogl=29, gl=70, unrescored=0, rescored=70, pubchem=0)
    sup = dict(reference=True, gate=True)
    sp = {s["name"]: s for s in ft.build_space("A", p0, counts, sup)}
    assert {n for n, s in sp.items() if s["frozen"]} == {"ice_lam_fallback", "beta_gap", "beta_ice", "gl_without_ice"}
    assert "ветка gap: 29 < 30" in sp["beta_gap"]["frozen"]
    assert sp["beta_ice"]["branch"] == "ice" and "ветка ice: 0" in sp["beta_ice"]["frozen"]   # OURS в пробелах у θ0
    assert sp["gl_lam_final"]["hi"] == 5.0                                            # θ0 вне диапазона — расширен
    assert sp["covered"]["choices"] == ["gl", "none"] and "gl ≡ final" in sp["covered"]["merged"]
    assert sp["window"]["choices"] == [25, 40, 60, 80]
    sp = {s["name"]: s for s in ft.build_space("A", p0, counts, sup, min_branch=10, only=["alpha", "beta_gap"])}
    assert {n for n, s in sp.items() if not s["frozen"]} == {"alpha", "beta_gap"}
    sp = {s["name"]: s for s in ft.build_space("A", p0, counts, dict(reference=False, gate=True), min_branch=0)}
    assert {n for n, s in sp.items() if s["frozen"]} == set(ft.REF_PARAMS)
    assert sp["covered"]["choices"] == ["final", "gl", "none"]                       # min_branch 0 — без слияния
    # без OURS в пробелах beta_ice действует и на пробелы (ветка nogl); covered без ICE и GLACIER — один вариант
    p1 = dict(p0, beta_gap=0.0)
    sp = {s["name"]: s for s in ft.build_space("A", p1, dict(counts, ice=0, glacier=0, rescored=40), sup)}
    assert sp["beta_ice"]["branch"] == "nogl" and "варианты слиты" in sp["covered"]["frozen"]
    # с pc_raw λ переставляют и списки PubChem: ветка — ещё и эти молекулы, без повтора гейта — заморожены
    supr = dict(sup, pc_reorder=True)
    sp = {s["name"]: s for s in ft.build_space("A", p0, dict(counts, ice_lam=35, gl_lam=80), supr)}
    assert sp["ice_lam_fallback"]["branch"] == "ice_lam" and not sp["ice_lam_fallback"]["frozen"]
    assert sp["gl_lam_final"]["branch"] == "gl_lam" and sp["gl_lam_final"]["n_branch"] == 80
    sp = {s["name"]: s for s in ft.build_space("A", p0, dict(counts, ice_lam=35, gl_lam=80), dict(supr, gate=False))}
    assert {n for n, s in sp.items() if s["frozen"] and "гейт" in s["frozen"]} == {"ice_lam_fallback", "gl_lam_final"}
    pb = dict(p0, lib_tau=0.9, rel_th=600.0, rel_promo=150.0, s_tau=6.0, pop_tau=5.0)
    spb = ft.build_space("B", pb, counts, sup)
    assert all("pubchem" in s["frozen"] for s in spb) and spb[-1]["choices"] == list(pe.SLOT_SCHEDULES)
    spb = {s["name"]: s for s in ft.build_space("B", pb, dict(counts, pubchem=40), dict(sup, lib_tau=False))}
    assert {n for n, s in spb.items() if s["frozen"]} == {"lib_tau"} and "supports['lib_tau']" in spb["lib_tau"]["frozen"]


def test_branches_window():
    """Ветки подбора (Replay.branches) — с окном θ0: конечный ICE только на местах 41–80 — пробел при WINDOW 40, ice
    при 80; λ с pc_raw — ещё и молекулы, чей список PubChem переставляет ICE (lib_max < LIB_TAU)."""
    sm = table({**{f"w{i}": (f"kw{i}", f"F{i}") for i in range(90)}, "e0": ("ke0", "Fe"), "p0": ("kp0", "Fp")})
    first = [f"w{i}" for i in range(90)]
    lists = {"submission_reference.csv": {"m": first[:25], "g": first[:25]}, "prefusion": {"m": first, "g": first},
             "engine": {"m": ["e0"], "g": ["e0"]}, "pubchem": {"m": ["p0"]}}
    kw = dict(ice={"m": {"w60": 0.5}, "g": {}}, gl={"m": {}, "g": {"w0": 1.0}}, pc_raw={"m": ["p0"]},
              pc_raw_fz={"m": [1.0]})
    R40, R80 = (pe.Replay(dict(mini(lists, sm, consts=dict(WINDOW=w), **kw), lib_max={"m": 0.5, "g": 0.95}))
                for w in (40, 80))
    assert R40.branches() == {"m": "gap", "g": "unrescored"} and R80.branches()["m"] == "ice"
    assert ft.pc_reordered(R40) == {"m": {"pc_ice"}}
    a = pd.DataFrame(dict(molecule_id=["m", "g"]))
    c = ft.branch_counts(R40, R40.branches(), a, [True, True])
    assert c["ice"] == 0 and c["ice_lam"] == 1 and c["gl_lam"] == 0 and c["gap"] == 1 and c["unrescored"] == 1


# ---- синтетический дамп с заложенным оптимумом ---------------------------------------------------------------------------
KINDS = dict(P=40, Q=40, G=30, T=10)
# классы по видам (по кругу): ответ в Engine 2 (P, T) — только у классов 1 / 2, в OURS (G) — не у 3, только в PubChem (C)
# — класс 2b; масок ни у кого не нарушено (Q — ответ только в BASE, как сгенерированный)
CLS = dict(P=("1", "2"), T=("2", "1"), Q=("3", "2b", "2", "1"), G=("2", "2b", "1"), C=("2b",))
MANIFEST = {"e2_nofp_ours": {"kernel": "kratosyan/casmi-e2rows-long"}}
RUN = {"bench": {"leaks": {"engine2": 0, "pubchem": 0, "engine1": 0, "ours": 0}}}


def synth(kinds=None, leak=None) -> tuple[dict, pd.DataFrame]:
    """Дамп бенчмарка, самосогласованный с переигровкой (prefusion = гейт, опорный список = ячейки 30 + 33,
    submission.csv = θ0), у каждого кандидата своя формула (перестановки групп формулы ничего не двигают). Ответ A:
    P (GLACIER) — 8-й в списке до слияния и 1-й у Engine 2: первым при ALPHA > 0.636 (KRR 3) или KRR > 3.67;
    Q (GLACIER) — 1-й до слияния, у Engine 2 нет, OURS = [W1, W2, W3]: теряет при ALPHA > 1 и при β OURS у GLACIER;
    G (пробел) — 6-й до слияния, 1-й у OURS: первым только с OURS в пробелах (β > 0.56);
    T (GLACIER) — только 1-й у Engine 2: вторым благодаря rank2, первым только при ALPHA > 1;
    C (GLACIER, PubChem) — только 1-й в списке PubChem (rel 100 при θ0: мягкие слоты, 4-й до слияния; продвижение при
    REL_PROMO < 100 — первым).
    θ0 (ALPHA 0.6, KRR 3, OURS в пробелах 1, rank2): MRR 0.7917; ALPHA 0.8 — 0.9583 (максимум). leak — {вид: класс}:
    молекулам вида — этот класс (утечка, если ответ там, где маска его снимает)."""
    kinds = KINDS if kinds is None else kinds
    spec, L, ice, gl, rows = {}, {k: {} for k in ("base_tail", "engine", "ours", "pubchem")}, {}, {}, []
    pcm = {}

    def tok(m, name):
        s = f"{m}_{name}"
        spec[s] = (f"K{s}", f"F{s}")
        return s

    i = 0
    for kind, n in kinds.items():
        for j in range(n):
            m = f"{kind}{j:03d}"
            A, W, E = tok(m, "A"), [tok(m, f"W{k}") for k in range(1, 13)], [tok(m, f"E{k}") for k in range(1, 6)]
            pre, eng, ours, sc = dict(P=(W[:7] + [A] + W[7:], [A] + E, [], True), Q=([A] + W[:10], E, W[:3], True),
                                      G=(W[:5] + [A] + W[5:10], E, [A], False), T=(W[:10], [A] + E, [], True),
                                      C=(W[:10], E, [], True))[kind]
            L["base_tail"][m], L["engine"][m], L["ours"][m] = pre, eng, ours
            if kind == "C":
                L["pubchem"][m] = [A] + [tok(m, f"X{k}") for k in range(1, 5)]
                pcm[m] = dict(fz_top=500.0, best_pool_fz=400.0, S=2.0, top_pop=10.0)
            ice[m] = {A: 0.1, W[0]: 0.2} if sc else {}
            gl[m] = {A: 0.3, W[0]: 0.1} if sc else {}
            cl = (leak or {}).get(kind) or CLS[kind][j % len(CLS[kind])]
            rows.append(dict(molecule_id=m, smiles=A, metric_key=f"K{A}", kind=kind, cls=cl,
                             source_split=["npx", "nph", "npo"][i % 3], polarity=["pos", "neg"][(i // 3) % 2], weight=1.0))
            i += 1
    mids = [r["molecule_id"] for r in rows]
    pce1 = dict(rel_promo=150.0, models={f"fpnet_{k}.pt": dict(kernel="kratosyan/casmi-e1fpnet-hs0", file=H)
                                         for k in (0, 1)})
    d = mini(dict(L, **{"submission_reference.csv": {m: [] for m in mids}}), table(spec), ice=ice, gl=gl,
             consts=dict(OURS_GAP_BETA=1.0, GL_COVERED_ONLY="final", RANK2_MODE="rank2", WINDOW=40, ICE_FALLBACK=True,
                         PC_E1=pce1), meta=dict(keys_mode="kernel", bench=True, holdout_models=True))
    d["lib_max"] = {m: 0.5 for m in mids}
    d["pc_meta"] = pcm
    d["pc_raw"] = {m: list(v) for m, v in L["pubchem"].items()}                # список раннера до перестановки ICE / GL
    d["pc_raw_fz"] = {m: [500.0 - 50 * k for k in range(len(v))] for m, v in L["pubchem"].items()}
    R = pe.Replay(d)
    Lr = d["lists"]                                             # те же словари, что у R.L
    Lr["prefusion"] = R.gate_lists()[0]
    Lr["submission_reference.csv"], Lr["fusion_overflow"] = R.reference_lists(Lr["prefusion"])
    Lr["submission.csv"] = R.pre_rank2()
    Lr["submission_e004_control.csv"] = R.run(ice_fallback=False, covered="final")
    return json.loads(json.dumps(d)), pd.DataFrame(rows)


def write_synth(path: pathlib.Path, kinds=None, *, leak=None, side=("final", "manifest", "run"),
                edit=None) -> tuple[pathlib.Path, pathlib.Path]:
    """Дамп, ответы и файлы прогона рядом (pseudo_dump_final.json, run_manifest.json, pseudo_dump_run.json); edit —
    правка дампа после сборки (lists.final — до неё)."""
    path.mkdir(parents=True, exist_ok=True)
    d, ans = synth(kinds, leak)
    if "final" in side:
        (path / "pseudo_dump_final.json").write_text(json.dumps({"lists": {"final": pe.Replay(d).final()}}))
    if "manifest" in side:
        (path / "run_manifest.json").write_text(json.dumps(MANIFEST))
    if "run" in side:
        (path / "pseudo_dump_run.json").write_text(json.dumps(RUN))
    if edit:
        edit(d)
    (path / "pseudo_dump.json").write_text(json.dumps(d))
    ans.drop(columns="kind").to_csv(path / "answers.csv", index=False)
    return path / "pseudo_dump.json", path / "answers.csv"


def argv(dump, answers, out, *extra):
    return ["--dump", str(dump), "--answers", str(answers), "--out", str(out), "--answer-key-col", "metric_key",
            "--no-cell-check", "--boot", "1000", "--procs", "1", *extra]


def test_synth_replay_and_planted_theta(tmp_path):
    d, ans = synth()
    R = pe.Replay(d)
    rep = R.verify(cell_check=False, **QUIET)
    assert rep["submission.csv (вся цепочка)"] == 120 and rep["prefusion"] == 120 and rep["pubchem"] == 120
    assert Counter_(R.branches()) == dict(glacier=90, gap=30) and R.supports["pc_reorder"]
    R.answer_key_col = "metric_key"
    mrr = {k: R.rr(R.final(th), ans) for k, th in dict(
        t0=None, planted=dict(alpha=0.8), krr=dict(krr=5.0), high=dict(alpha=1.2), off=dict(rank2_mode="off"),
        all=dict(beta_gl=1.0, beta_ice=1.0), none=dict(beta_gap=0.0)).items()}
    assert mrr["t0"].mean() == pytest.approx(95 / 120) and mrr["planted"].mean() == pytest.approx(115 / 120)
    assert mrr["krr"].mean() == pytest.approx(115 / 120) and mrr["high"].mean() == pytest.approx(100 / 120)
    by = ans.kind.values
    assert (mrr["t0"][by == "P"] == 0.5).all() and (mrr["planted"][by == "P"] == 1.0).all()
    assert (mrr["off"] - mrr["t0"])[by == "T"].tolist() == [-0.25] * 10                # rank2: T вторым → четвёртым
    assert (mrr["all"] - mrr["t0"])[by == "Q"] == pytest.approx(-0.8)                 # OURS у GLACIER: Q с 1-го на 5-е
    assert (mrr["none"] - mrr["t0"])[by == "G"] == pytest.approx(-7 / 8)               # без OURS: G с 1-го на 8-е
    # Tuner из файлов (как исполнитель): поднабор молекул ≡ весь прогон на них, цель = веса @ RR
    dump, answers = write_synth(tmp_path)
    a, _ = ft.load_answers(answers, **QUIET)
    th0 = R.theta0()
    ctx = dict(dump=str(dump), final_dump=None, rank2=None, answer_key_col="metric_key", answer_keys={}, answers=a,
               shares=ft.parse_weights(ft.CLASS_WEIGHTS), space=[], p0=ft.params_of(th0), theta0=th0, n_startup=10,
               top_frac=0.05)
    tu = ft.Tuner(ctx)
    assert tu.R.final_lists is not None                                              # pseudo_dump_final.json рядом
    p = dict(ctx["p0"], alpha=0.8, krr=2.0, window=25, rank2_mode="rank3")
    full = tu.rr(p, np.arange(120))
    idx = np.array(sorted(random.Random(1).sample(range(120), 37)))
    assert (tu.rr(p, idx) == full[idx]).all() and (tu.rr(ctx["p0"], np.arange(120)) == mrr["t0"]).all()
    assert tu.obj(full, idx) == pytest.approx(tu.obj.weights(idx)[idx] @ full[idx])


def Counter_(d: dict) -> dict:
    return {k: list(d.values()).count(k) for k in set(d.values())}


def test_leak_table():
    d, ans = synth(dict(P=4, Q=4, G=3, T=2))
    R = pe.Replay(d)
    R.answer_key_col = "metric_key"
    a = ans
    fin0 = R.final()
    lk = ft.leak_table(R, a, R.accept(a), fin0)
    assert lk["n_hard"] == 0 and not lk["e1_gen"]
    assert set(lk["info"]["3"]) == {"base_tail", "final"} and lk["info"]["3"]["final"] == ["Q000"]   # Q: ответ в BASE
    assert "ours" in lk["info"]["2b"]                                                 # G класса 2b: OURS — литслой
    # класс 3 у T (ответ у Engine 2), 2b у P (тоже Engine 2): жёсткие утечки
    a2 = a.assign(cls=np.where(a.molecule_id.str.startswith("T"), "3", np.where(a.molecule_id == "P000", "2b", a.cls)))
    lk = ft.leak_table(R, a2, R.accept(a2), fin0)
    assert lk["hard"] == {"3": {"engine": ["T000", "T001"]}, "2b": {"engine": ["P000"]}} and lk["n_hard"] == 3
    # e1_gen: BASE без сгенерированных — жёстко (Q001, класс 2b: ответ в BASE не сгенерирован); сгенерированный законен
    R.d["base_gen"] = {"Q000": [R.key("Q000_A")], "G001": [R.key("G001_A")]}
    lk = ft.leak_table(R, a, R.accept(a), fin0)
    assert lk["e1_gen"] and lk["hard"] == {"2b": {"base_tail": ["Q001"]}} and lk["n_hard"] == 1
    assert "base_tail" not in lk["info"].get("3", {})


def test_provenance(tmp_path):
    dump, _ = write_synth(tmp_path / "ok", dict(P=3, Q=3, G=3, T=3))
    R = pe.Replay.from_path(dump)
    rep = R.verify(cell_check=False, **QUIET)
    man, run = dump.with_name("run_manifest.json"), dump.with_name("pseudo_dump_run.json")
    pr = ft.provenance(R, rep, man, run)
    assert all(x["ok"] for x in pr.values()) and pr["pubchem_h"]["note"] == "канала PubChem нет"
    assert not ft.provenance(R, None, man, run)["verified_final"]["ok"]               # --no-verify
    assert not ft.provenance(R, rep, tmp_path / "nope.json", run)["engine2_rows"]["ok"]
    assert not ft.provenance(R, rep, man, tmp_path / "nope.json")["kernel_mask_check"]["ok"]
    (tmp_path / "m.json").write_text(json.dumps({"e2_own_fp": {"k": 1}}))
    assert ft.provenance(R, rep, tmp_path / "m.json", run)["engine2_rows"]["ok"]       # линейка m8 — тоже наши строки
    (tmp_path / "r.json").write_text(json.dumps({"bench": {"leaks": dict(RUN["bench"]["leaks"], ours=2)}}))
    assert not ft.provenance(R, rep, man, tmp_path / "r.json")["kernel_mask_check"]["ok"]
    R.meta = dict(R.meta, holdout_models=False)
    R.L["pubchem"] = {"P000": ["P000_W1"]}
    R.c["PC_E1"] = dict(R.c["PC_E1"], models={"fpnet_0.pt": dict(file=H), "fpnet_1.pt": dict(file="S1/fpnet_S1.pt")})
    pr = ft.provenance(R, rep, man, run)
    assert {k for k, x in pr.items() if not x["ok"]} == {"holdout_models", "pubchem_h"}


def test_decide():
    bo = dict(delta=0.02, lo=0.004, lo_sel=0.001, n_sel=8)
    ok = dict(name="source_split=npx", ok=True, delta=0.01)
    assert ft.decide(bo, ok, 0.005, {"x": False}) == (True, [])
    rule, why = ft.decide(dict(bo, lo_sel=-0.001), ok, 0.005, {})
    assert not rule and "с поправкой на выбор из 8" in why[0]
    rule, why = ft.decide(bo, dict(ok, ok=False, delta=-0.03), 0.005, {})        # страта npx теряет
    assert not rule and why == ["страта source_split=npx теряет вне выборки (-0.0300)"]
    rule, why = ft.decide(dict(bo, delta=0.003), ok, 0.005, {})
    assert not rule and "< +0.0050" in why[0]
    rule, why = ft.decide(bo, ok, 0.005, {"θ со сжатием не лучше θ0": True, "другое": False})
    assert rule and why == ["θ со сжатием не лучше θ0"]                             # блокировка вне правила плана


def test_impact():
    """Параметр, возврат которого к θ0 почти ничего не меняет (ветки ice нет — запасной ICE не работает), — к θ0;
    ALPHA, меняющий списки P, остаётся."""
    d, ans = synth()
    R = pe.Replay(d)
    th0 = R.theta0()
    p0 = ft.params_of(th0)
    sp = [dict(name=n, kind=k, frozen=None) for n, k in (("alpha", "log"), ("ice_lam_fallback", "float"),
                                                         ("covered", "cat"))]
    p = dict(p0, alpha=0.8, ice_lam_fallback=3.0, covered="gl")
    q, imp = ft.impact(R, p, p0, th0, sp, list(ans.molecule_id), 30)
    assert imp["alpha"]["n_changed"] >= 40 and not imp["alpha"]["reset"] and q["alpha"] == 0.8
    assert imp["ice_lam_fallback"] == dict(n_changed=0, reset=True) and imp["covered"] == dict(n_changed=0, reset=True)
    assert q["ice_lam_fallback"] == p0["ice_lam_fallback"] and q["covered"] == "final"
    assert ft.impact(R, p0, p0, th0, sp, list(ans.molecule_id), 30) == (p0, {})


def run_main(tmp, *extra, kinds=None, name="tune", inp=None, **kw):
    dump, answers = write_synth(tmp / (inp or f"in_{name}"), kinds, **kw)
    out = tmp / f"{name}.json"
    code = ft.main(argv(dump, answers, out, *extra))
    res = json.loads(out.read_text()) if out.is_file() else None
    return code, res, out


def test_tuner_finds_planted_theta(tmp_path, capsys):
    code, res, out = run_main(tmp_path, "--trials", "80", "--final-trials", "120", "--repeats", "2",
                              "--n-startup", "25", "--seed", "3")
    assert code == 0
    assert [g["status"] for g in res["gate"]] == ["PASS"] * 5 and res["gate_pass"] and res["leak_pass"]
    g = {x["name"]: x for x in res["gate"]}
    assert [g[n]["kind"] for n in ("g1", "g1b", "g2", "g3", "g4")] == ["hard", "hard", "soft", "soft", "soft"]
    assert g["g1"]["delta"] < 0 and g["g1b"]["delta"] < 0 < g["g2"]["delta"] and g["g3"]["delta"] > 0 > g["g4"]["delta"]
    assert g["g1b"]["worse"] == 40 and g["g1b"]["better"] == 0 and g["g3"]["better"] == 10
    assert g["g1"]["worse"] == 40 and g["g1"]["better"] == 30                        # Q теряют, G выигрывают
    assert res["verify"]["lists.final"] == 120 and "lists.final" not in res["verify"]["skipped"]
    assert res["leak"]["n_hard"] == 0 and "3" in res["leak"]["info"]
    sp = {s["name"]: s for s in res["space"]}
    assert {n for n, s in sp.items() if s["frozen"]} == {"ice_lam_fallback", "gl_without_ice", "beta_ice"}
    assert sp["beta_ice"]["branch"] == "ice" and sp["covered"]["choices"] == ["final", "none"]   # веток ice нет
    assert sp["ice_lam_fallback"]["branch"] == "ice_lam" and sp["gl_lam_final"]["n_branch"] == 90
    _, ans = synth()
    best = ans.assign(rr=np.where(ans.kind == "T", 0.5, 1.0))                        # максимум: всё, кроме T, первым
    obj = ft.Objective(ans.cls, ans.weight, ft.parse_weights(ft.CLASS_WEIGHTS))
    top = obj(best.rr.values)
    assert res["objective0"] == pytest.approx(obj(np.where(ans.kind.isin(["P", "T"]), 0.5, 1.0)))   # θ0: P, T — вторые
    assert res["mrr0"] == pytest.approx(95 / 120)
    assert res["final"]["best_value"] == pytest.approx(top)                          # итоговое исследование нашло максимум
    assert res["final"]["objective"] > res["objective0"] + 0.1                       # и рекомендованное θ (со сжатием)
    assert res["final"]["in_sample"]["delta"] == pytest.approx(res["final"]["objective"] - res["objective0"])
    assert res["final"]["in_sample"]["lo"] > 0 and res["rule_pass"]
    o = res["oos"]
    assert o["lo_sel"] > 0 and o["lo_sel"] <= o["lo"] and o["n_sel"] == 8 and o["delta"] >= 0.005
    assert res["guard"]["ok"] and res["guard"]["n"] > 0
    assert [a["ok"] for a in res["alt_weights"]] == [True, True] and all(x["ok"] for x in res["provenance"].values())
    assert res["recommend"] and res["reasons"] == [] and res["theta_recommended"] == res["final"]["theta_rec"]
    rec = res["theta_recommended"]
    assert 0.636 < rec["alpha"] < 1.0 or rec["krr"] != 3.0                            # P первым, Q не теряет
    assert rec["ice_lam_fallback"] == 1.0 and rec["gl_without_ice"] is False           # замороженные — θ0
    imp = res["final"]["impact"]
    assert "alpha" in imp and not imp["alpha"]["reset"] and all(x["n_changed"] >= 30 or x["reset"] for x in imp.values())
    assert all(rec[n] == res["theta0_params"][n] for n, x in imp.items() if x["reset"])
    assert len(res["folds"]) == 4 and res["selection"]["chosen"] in ft.OPTIONS
    md = out.with_suffix(".md").read_text()
    assert "**Рекомендовать**" in md and "## Ворота" in md and "## По стратам" in md and "заморожен" in md
    assert "## Утечки масок" in md and "Бонферрони" in md and "Другие доли классов" in md and "lists.final" in md
    assert "РЕКОМЕНДОВАТЬ" in capsys.readouterr().out
    rows = {(s["col"], s["level"]): s for s in res["strata"]}
    assert rows[("branch", "glacier")]["n"] == 90 and ("cls", "2b") in rows and ("polarity", "neg") in rows


def test_gate_failure_exit_code(tmp_path):
    kinds = dict(KINDS, Q=0)                                     # без Q OURS у GLACIER не вредит: g1 и g1b не того знака
    code, res, out = run_main(tmp_path, "--trials", "5", "--repeats", "1", kinds=kinds)
    assert code == 3 and not res["gate_pass"] and not res["recommend"] and "space" not in res
    assert [g["status"] for g in res["gate"]] == ["FAIL", "FAIL", "PASS", "PASS", "FAIL"]
    assert res["gate"][1]["delta"] == 0 and res["reasons"] == ["ворота не пройдены"]
    assert "**Ворота не пройдены**" in out.with_suffix(".md").read_text()
    code, res, _ = run_main(tmp_path, "--trials", "10", "--repeats", "1", "--force", kinds=kinds, name="forced")
    assert code == 0 and res["forced"] and not res["recommend"] and "ворота не пройдены (--force)" in res["reasons"]
    assert res["folds"]
    # без T rank2 ничего не меняет: мягкие ворота g3 — WARN (ДИ [0, 0]), подбор идёт
    code, res, out = run_main(tmp_path, "--trials", "5", "--repeats", "1", kinds=dict(KINDS, T=0), name="warn")
    g3 = res["gate"][3]
    assert code == 0 and res["gate_pass"] and g3["status"] == "WARN" and g3["pass"] and g3["delta"] == 0
    assert "WARN: g3" in out.with_suffix(".md").read_text()


def test_leak_exit_code(tmp_path):
    code, res, out = run_main(tmp_path, "--trials", "5", "--repeats", "1", leak=dict(T="3"))
    assert code == 3 and res["gate_pass"] and not res["leak_pass"] and "space" not in res
    assert res["leak"]["hard"] == {"3": {"engine": [f"T{j:03d}" for j in range(10)]}}
    assert "утечка масок" in res["reasons"][0] and "| **утечка** | 3 | engine | 10 |" in out.with_suffix(".md").read_text()
    code, res, _ = run_main(tmp_path, "--trials", "5", "--repeats", "1", "--force", leak=dict(T="3"), name="lf")
    assert code == 0 and not res["recommend"] and any(r.startswith("утечка масок (ответов") for r in res["reasons"])
    # --mask bench_mask.json: ещё и Replay.mask_check по ключам масок — кандидаты T у Engine 2 (c3) — стоп; ответы Q
    # классов 2b / 3 в BASE без e1_gen (Q, G класса 2b) — не отличить от генерации (не стоп)
    _, ans = synth()
    mask = {lv: [f"K{m}_A" for m in ans.molecule_id[ans.cls == c]] for lv, c in (("c2b", "2b"), ("c3", "3"))}
    (tmp_path / "mask.json").write_text(json.dumps(mask))
    code, res, out = run_main(tmp_path, "--trials", "5", "--repeats", "1", "--mask", str(tmp_path / "mask.json"),
                              name="mask")
    mc = res["leak"]["mask_check"]
    assert code == 0 and res["leak_pass"] and res["leak"]["n_mask"] == 0 and mc["unverified"] == {"base_tail": 30}
    assert "Replay.mask_check" in out.with_suffix(".md").read_text()
    mask["c3"].append("KT000_A")
    (tmp_path / "mask.json").write_text(json.dumps(mask))
    code, res, _ = run_main(tmp_path, "--trials", "5", "--repeats", "1", "--mask", str(tmp_path / "mask.json"),
                            name="mask2")
    assert code == 3 and res["leak"]["n_hard"] == 0 and res["leak"]["n_mask"] == 1
    assert "кандидатов с ключом масок (--mask) — 1" in res["reasons"][0]


def test_unfit_dump_blocks_recommendation(tmp_path):
    """Тот же подбор, что находит заложенное θ, но рядом с дампом нет run_manifest.json (строки Engine 2 не проверить)
    и нет pseudo_dump_final.json (lists.final не сверен): правило плана выполнено, рекомендации нет."""
    code, res, _ = run_main(tmp_path, "--trials", "80", "--final-trials", "120", "--repeats", "2", "--n-startup", "25",
                            "--seed", "3", side=("run",))
    assert code == 0 and res["rule_pass"] and not res["recommend"]
    bad = {k for k, x in res["provenance"].items() if not x["ok"]}
    assert bad == {"engine2_rows", "verified_final"} and "lists.final" in res["verify"]["skipped"]
    assert len(res["reasons"]) == 1 and res["reasons"][0].startswith("дамп не годится для рекомендации")


def test_freezing_cli(tmp_path):
    code, res, _ = run_main(tmp_path, "--trials", "8", "--repeats", "1", "--min-branch", "31")
    assert code == 0
    sp = {s["name"]: s for s in res["space"]}
    assert {n for n, s in sp.items() if s["frozen"]} == {"ice_lam_fallback", "gl_without_ice", "beta_gap", "beta_ice"}
    assert sp["beta_gap"]["n_branch"] == 30 and sp["beta_ice"]["n_branch"] == 0 and sp["alpha"]["n_branch"] == 120
    for f in res["folds"]:
        assert "beta_gap" not in f["theta_best"]
    assert res["final"]["theta_rec"]["beta_gap"] == 1.0 and res["final"]["theta_rec"]["beta_ice"] == 0.0
    code, res, _ = run_main(tmp_path, "--trials", "8", "--repeats", "1", "--params", "alpha, rank2_mode", name="only")
    assert code == 0 and {s["name"] for s in res["space"] if not s["frozen"]} == {"alpha", "rank2_mode"}
    assert set(res["folds"][0]["theta_best"]) == {"alpha", "rank2_mode"}
    code, res, _ = run_main(tmp_path, "--trials", "8", "--repeats", "1", "--min-branch", "1000", name="all_frozen")
    assert code == 0 and "folds" not in res and "заморожены" in res["reasons"][0]
    # заранее заданный вариант θ*: выбора нет — граница без поправки
    code, res, _ = run_main(tmp_path, "--trials", "8", "--repeats", "1", "--options", "median@0.5", name="opt")
    assert code == 0 and res["selection"]["chosen"] == "median@0.5" and res["oos"]["n_sel"] == 1
    assert res["oos"]["lo_sel"] == res["oos"]["lo"]
    with pytest.raises(SystemExit):
        run_main(tmp_path, "--options", "median@0.3", name="bad")


def test_determinism(tmp_path):
    common = ("--trials", "25", "--repeats", "2", "--n-startup", "10", "--seed", "11")
    _, r1, o1 = run_main(tmp_path, *common, name="a", inp="in")
    _, r2, o2 = run_main(tmp_path, *common, name="b", inp="in")
    assert o1.read_bytes() == o2.read_bytes() and o1.with_suffix(".md").read_bytes() == o2.with_suffix(".md").read_bytes()
    _, r3, o3 = run_main(tmp_path, *common[:-2], "--seed", "12", name="c", inp="in")
    assert r3["folds"][0]["seed"] != r1["folds"][0]["seed"]
    # процессы-исполнители (spawn) дают то же, что один процесс
    dump, answers = tmp_path / "in" / "pseudo_dump.json", tmp_path / "in" / "answers.csv"
    out = tmp_path / "p2.json"
    assert ft.main(argv(dump, answers, out, *common, "--procs", "2")) == 0
    assert out.read_bytes() == o1.read_bytes()


def test_stage_b(tmp_path, capsys):
    dump, answers = write_synth(tmp_path / "in")
    with pytest.raises(SystemExit) as e:
        ft.main(argv(dump, answers, tmp_path / "b.json", "--stage", "B"))
    assert e.value.code == 2 and "--allow-stage-b" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        ft.main(argv(dump, answers, tmp_path / "b.json", "--params", "lib_tau,alpha"))
    code = ft.main(argv(dump, answers, tmp_path / "b.json", "--stage", "B", "--allow-stage-b", "--trials", "5",
                        "--repeats", "1"))
    out = capsys.readouterr().out
    assert code == 0 and "ВНИМАНИЕ. ЭТАП B" in out and "fz_top" not in out
    res = json.loads((tmp_path / "b.json").read_text())
    assert all(s["frozen"] for s in res["space"]) and res["config"]["stage"] == "B"   # PubChem в синтетике нет
    assert "ЭТАП B" in (tmp_path / "b.md").read_text()


def test_stage_b_tunes_pubchem_gate(tmp_path, capsys):
    """Этап B на дампе с каналом PubChem (вид C): пороги гейта подбираются (переигровка гейта в исследованиях),
    продвижение (REL_PROMO < rel 100) находится; у молекулы без pc_meta.fz_top — предупреждение."""
    def no_top(d):
        d["pc_meta"]["C029"]["fz_top"] = None                     # после lists.final: rel по pc_fz — NaN, мягкие слоты

    kinds = dict(P=10, Q=10, G=10, T=5, C=30)
    code, res, _ = run_main(tmp_path, "--stage", "B", "--allow-stage-b", "--trials", "40", "--final-trials", "60",
                            "--repeats", "1", "--n-startup", "15", "--seed", "1", "--no-verify", "--min-branch", "20",
                            "--options", "best@1.0", kinds=kinds, edit=no_top)               # θ* без сжатия
    out = capsys.readouterr().out
    assert code == 0 and "у 1 молекул со списком PubChem нет pc_meta.fz_top: rel гейта — по pc_raw_fz[0]" in out
    assert res["dump_meta"]["pc_no_fz_top"] == 1 and res["dump_meta"]["pc_no_fz"] == 0
    assert res["branch_counts"]["pubchem"] == 30
    sp = {s["name"]: s for s in res["space"]}
    assert {n for n, s in sp.items() if not s["frozen"]} == set(ft.SPACE["B"]) - {"lib_tau"}
    assert "supports['lib_tau']" in sp["lib_tau"]["frozen"]                         # ICE_PC: порог решает и вход ICE
    assert res["leak"]["n_hard"] == 0 and res["leak"]["info"]["2b"]["pubchem"]      # C — класс 2b: PubChem законен
    f = res["final"]
    assert f["best_value"] > f["value0"] + 0.05 and f["theta_star"]["rel_promo"] < 100   # C — класс 2b (доля 0.10)
    names = {fo["theta_best"]["slots"] for fo in res["folds"]} | {f["theta_star"]["slots"]}
    assert names - {"e006"} and names <= set(pe.SLOT_SCHEDULES)                     # не-θ0 расписание слотов — по имени
    assert f["theta_rec"]["rel_promo"] < 100 and f["impact"]["rel_promo"]["n_changed"] == 30
    assert f["theta_rec"]["slots"] == "e006" or f["impact"]["slots"]["n_changed"] >= 20
    assert ft.STAGE_B_WARNING in f["ship_notes"]
    assert not res["recommend"] and any("verified_final" in r for r in res["reasons"])   # --no-verify

    def no_fz(d):                                                 # ни fz_top, ни pc_raw_fz: rel неизвестен
        no_top(d)
        del d["pc_raw_fz"]["C029"]

    code, res, _ = run_main(tmp_path, "--stage", "B", "--allow-stage-b", "--trials", "5", "--repeats", "1",
                            "--no-verify", "--min-branch", "20", kinds=kinds, edit=no_fz, name="nofz")
    assert code == 0 and "нет ни pc_meta.fz_top, ни pc_raw_fz" in capsys.readouterr().out
    assert all(s["frozen"] for s in res["space"]) and res["dump_meta"]["pc_no_fz"] == 1


# ---- реальный дамп m4 псевдотеста (старый формат) ------------------------------------------------------------------------
@pytest.mark.skipif(not REAL["m4p"].is_file() or not ANSWERS.is_file(), reason="нет дампа m4 псевдотеста")
def test_real_m4p_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))       # песочница ячейки rank2 — во временной папке теста
    base = ["--dump", str(REAL["m4p"]), "--answers", str(ANSWERS), "--rank2", "rank2", "--answer-key-col", "metric_key",
            "--boot", "2000", "--procs", "1", "--trials", "6", "--repeats", "1", "--n-startup", "3",
            "--strata", "contributor,branch,cls"]
    assert ft.main(base + ["--out", str(tmp_path / "g.json")]) == 3                   # псевдотест MassBank: ворота не те
    res = json.loads((tmp_path / "g.json").read_text())
    g = {x["name"]: x for x in res["gate"]}
    assert {n: x["status"] for n, x in g.items()} == dict(g1="FAIL", g1b="FAIL", g2="PASS", g3="WARN", g4="FAIL")
    assert g["g1"]["delta"] == pytest.approx(0.0344, abs=1e-3)                       # OURS везде: +0.034 / LB −0.016
    assert g["g1b"]["delta"] == pytest.approx(0.0138, abs=1e-4)                      # к пробелам: +0.014 / LB −0.023
    assert g["g3"]["delta"] == pytest.approx(-0.0056, abs=1e-4) and g["g3"]["hi"] > 0   # rank2: −0.006 / LB +0.002
    assert g["g4"]["lo"] > 0                                                         # β 0.39: + с ДИ / LB −0.005
    assert res["mrr0"] == pytest.approx(0.6868, abs=1e-4) and res["n_molecules"] == 140
    assert res["missing_columns"] == ["cls", "weight", "source_split", "polarity"] and res["classes"] == {"all": 140}
    assert res["leak"]["n_hard"] == 0 and res["leak_pass"] and "lists.final" in res["verify"]["skipped"]
    assert ft.main(base + ["--out", str(tmp_path / "f.json"), "--force"]) == 0
    res = json.loads((tmp_path / "f.json").read_text())
    assert not res["recommend"] and res["guard"]["n"] == 0 and len(res["folds"]) == 2 and res["alt_weights"] == []
    assert {k for k, x in res["provenance"].items() if not x["ok"]} >= {"bench", "holdout_models", "verified_final"}
    sp = {s["name"]: s for s in res["space"]}
    assert {n for n, s in sp.items() if s["frozen"]} == {"ice_lam_fallback", "gl_without_ice", "beta_ice"}
    assert sp["beta_ice"]["branch"] == "ice" and sp["covered"]["choices"] == ["final", "none"]
    assert {s["col"] for s in res["strata"]} == {"все", "contributor", "branch"}
