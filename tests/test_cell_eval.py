"""scripts/iso/cell_eval.py — the §46 isomer-cell evaluator, restored verbatim (sha256 b3cdfc7c…) from the source of our
private kernel kratosyan/casmi-iso5-n0 (MODS['cell_eval.py']; the scratchpad original and its 15 tests were lost on
31.10). Synthetic rows only; the golden Ш0.5 numbers need iso_dump.py (not restored yet)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "iso"))

import cell_eval as CE  # noqa: E402

NAN = float("nan")


def rows(spec: dict) -> pd.DataFrame:
    """spec: {qid: [(formula, is_ans, {col: value}), ...]} in base order (pos = 1..n)."""
    recs = []
    for q, items in spec.items():
        for i, (f, a, sig) in enumerate(items, 1):
            recs.append(dict(qid=q, pos=i, formula=f, is_ans=bool(a), **sig))
    return pd.DataFrame(recs)


def order(df: pd.DataFrame, q: str, col: str = "row") -> list:
    g = df[df["qid"] == q].sort_values("pos", kind="stable")
    return g[col].tolist()


def test_source_is_the_kernel_copy():
    """Verbatim: the sha256 recorded in the N0 kernel's MODS (casmi-iso5-n0.py, pulled 04.11)."""
    b = (ROOT / "scripts" / "iso" / "cell_eval.py").read_bytes()
    assert hashlib.sha256(b).hexdigest() == "b3cdfc7c7d3f0eff230fe9b32f1c398b30d6ad80996ccd3dd3bae7ba4d01766a"
    assert CE.W_DEFAULT == 1.5 and CE.ROUND_DEC == 9 and CE.K_DEFAULT == 25 and CE.LIB_TAU == 0.9


def test_disagreeing_pair_swaps_at_w15_ties_at_w1():
    # pair of one formula; new prefers the second member: z(-pos) = [1, -1], z(new) = [-1, 1]
    df = rows({"q": [("C6", 0, dict(new=0.1, row=0)), ("C6", 1, dict(new=0.9, row=1))]})
    cell, qs = CE.apply_cell(df, "new", w=1.5)
    assert order(cell, "q") == [1, 0] and qs.loc[0, "changed"] == 1 and qs.loc[0, "active"] == 1
    # w = 1: key = [0, 0] exactly (after rounding), stable sort keeps the base order
    cell, qs = CE.apply_cell(df, "new", w=1.0)
    assert order(cell, "q") == [0, 1] and qs.loc[0, "changed"] == 0


def test_w0_and_constant_signal_keep_base_order():
    spec = {"q": [("C6", 0, dict(new=v, row=i)) for i, v in enumerate([0.3, 0.9, 0.1, 0.5])]}
    df = rows(spec)
    cell, _ = CE.apply_cell(df, "new", w=0.0)
    assert cell["pos"].tolist() == df["pos"].tolist()
    df2 = df.assign(new=0.7)
    cell, qs = CE.apply_cell(df2, "new", w=1.5)
    assert cell["pos"].tolist() == df["pos"].tolist() and qs.loc[0, "changed"] == 0
    assert CE.zblk([2.0, 2.0, 2.0]).tolist() == [0.0, 0.0, 0.0] and CE.zblk([]).size == 0
    r = CE.evaluate(df, cell, qs, n_boot=50)
    assert r["delta"]["mean"] == 0.0 and r["changed"] == 0 and r["fix"] == r["brk"] == 0


def test_negative_zero_rounding():
    k = np.round(np.array([-1e-12, 1e-12]), CE.ROUND_DEC) + 0.0
    assert not np.signbit(k).any() and (k == 0).all()


def test_only_covered_members_inside_top_k_move():
    # formula A: rows 0, 2, 4 (row 2 not covered by new); B: rows 1, 3; row 5 (A) beyond k = 5
    spec = {"q": [("A", 0, dict(new=0.0, row=0)), ("B", 0, dict(new=0.0, row=1)), ("A", 0, dict(new=NAN, row=2)),
                  ("B", 0, dict(new=NAN, row=3)), ("A", 1, dict(new=9.0, row=4)), ("A", 0, dict(new=99.0, row=5))]}
    df = rows(spec)
    cell, qs = CE.apply_cell(df, "new", k=5)
    # A members in top 5 covered: rows 0 (pos 1) and 4 (pos 5) swap their slots; row 2 keeps pos 3; B has |C| = 1
    assert dict(zip(cell["row"], cell["pos"])) == {0: 5, 1: 2, 2: 3, 3: 4, 4: 1, 5: 6}
    assert qs.loc[0, "groups"] == 2 and qs.loc[0, "gated"] == 2 and qs.loc[0, "active"] == 1
    assert bool(qs.loc[0, "active_ans"])


def test_gate_truth_table():
    gg = CE.group_gate
    assert gg("all", None, NAN, tau=0.5)
    assert gg("lib", None, 0.5, tau=0.5) and not gg("lib", None, 0.95, tau=0.5) and not gg("lib", None, NAN, tau=0.5)
    full, part, none_ = np.array([3.0, 1.0, 0.5]), np.array([3.0, NAN, 0.5]), np.array([NAN, NAN])
    assert not gg("g1", full, NAN, tau=0.5) and gg("g1", part, NAN, tau=0.5) and gg("g1", none_, NAN, tau=0.5)
    assert not gg("g1s", part, NAN, tau=0.5) and gg("g1s", np.array([3.0, NAN, NAN]), NAN, tau=0.5)
    # g2 raw: gap 3.0 - 1.0 = 2.0
    assert gg("g2", full, NAN, tau=2.5, g2_metric="raw") and not gg("g2", full, NAN, tau=1.5, g2_metric="raw")
    # g2 z: three covered members, z gap = (3 - 1) / sd
    zs = np.sort(CE.zblk(full))[::-1]
    zgap = float(zs[0] - zs[1])
    assert gg("g2", full, NAN, tau=zgap + 1e-6) and not gg("g2", full, NAN, tau=zgap - 1e-6)
    # documented caveat: a GL pair has z = ±1, gap ≡ 2 — g2 'z' never fires on pairs for tau <= 2
    assert not gg("g2", np.array([5.0, 4.999]), NAN, tau=2.0) and gg("g2", np.array([5.0, 4.999]), NAN, tau=2.01)
    assert gg("g12", part, NAN, tau=0.1) and gg("g12", full, NAN, tau=2.5, g2_metric="raw")
    assert not gg("g12s", part, NAN, tau=0.1, g2_metric="raw") and gg("g12s", part, NAN, tau=2.6, g2_metric="raw")
    assert gg("g4", part, 0.5, tau=0.1) and not gg("g4", part, 0.95, tau=0.1) and not gg("g4", part, NAN, tau=0.1)
    assert not gg("g4s", part, 0.5, tau=0.1, g2_metric="raw") and gg("g4s", none_, 0.5, tau=0.1)
    assert gg("g3", full, NAN, tau=0.5, g3=np.array([0.0, 1.0, 0.0])) and not gg("g3", full, NAN, tau=0.5,
                                                                                  g3=np.array([1.0, 0.0, 0.0]))
    assert not gg("g3", full, NAN, tau=0.5, g3=np.array([NAN, NAN, NAN]))
    with pytest.raises(ValueError):
        gg("g1", None, NAN, tau=0.5)
    with pytest.raises(ValueError):
        gg("g3", full, NAN, tau=0.5)
    with pytest.raises(ValueError):
        gg("nope", full, NAN, tau=0.5)


def test_outside_gate_is_identical():
    spec = {"q1": [("A", 0, dict(new=0.0, gl=1.0, row=0)), ("A", 1, dict(new=1.0, gl=0.5, row=1))],     # GL covered
            "q2": [("A", 0, dict(new=0.0, gl=NAN, row=2)), ("A", 1, dict(new=1.0, gl=0.5, row=3))]}     # GL silent
    df = rows(spec)
    cell, qs = CE.apply_cell(df, "new", gate="g1")
    assert order(cell, "q1") == [0, 1] and order(cell, "q2") == [3, 2]
    r = CE.evaluate(df, cell, qs, n_boot=20)
    assert r["outside_identical"] is True and r["active"] == 1 and r["fix"] == 1 and r["brk"] == 0
    assert r["mrr_base"] == pytest.approx(0.5) and r["mrr_cell"] == pytest.approx(0.75)
    assert r["iso_active"]["n"] == 1 and r["iso_active"]["iso_base"] == 0.5 and r["iso_active"]["iso_cell"] == 1.0
    with pytest.raises(ValueError):
        CE.apply_cell(df.drop(columns="gl"), "new", gate="g1")
    with pytest.raises(KeyError):
        CE.apply_cell(df, "absent")


def test_replace_mode():
    spec = {"q": [("A", 0, dict(new=v, row=i)) for i, v in enumerate([0.1, 0.3, 0.2, 0.9])]}
    cell, _ = CE.apply_cell(rows(spec), "new", mode="replace")
    assert order(cell, "q") == [3, 1, 2, 0]
    cell, _ = CE.apply_cell(rows(spec), "new", mode="mix", w=1.5)
    assert order(cell, "q") != [3, 1, 2, 0] and order(cell, "q")[0] == 3
    with pytest.raises(ValueError):
        CE.apply_cell(rows(spec), "new", mode="other")


def test_fix_brk_precision():
    spec = {"fix": [("A", 0, dict(new=0.0, row=0)), ("A", 1, dict(new=1.0, row=1))],
            "brk": [("A", 1, dict(new=0.0, row=2)), ("A", 0, dict(new=1.0, row=3))],
            "none": [("A", 0, dict(new=NAN, row=4)), ("B", 1, dict(new=1.0, row=5))]}
    df = rows(spec)
    cell, qs = CE.apply_cell(df, "new")
    r = CE.evaluate(df, cell, qs, n_boot=20)
    assert (r["fix"], r["brk"], r["precision"], r["changed"], r["changed_top1"]) == (1, 1, 0.5, 2, 2)
    assert r["n_q"] == 3 and r["delta"]["mean"] == pytest.approx(0.0)


def test_bootstrap_deterministic():
    v = np.array([0.1, -0.2, 0.3, 0.0, 0.5])
    c = np.array(["a", "a", "b", "c", "c"], dtype=object)
    b1, b2 = CE.cluster_boot(v, c, 200, 0), CE.cluster_boot(v, c, 200, 0)
    assert b1 == b2 and b1["mean"] == pytest.approx(v.mean()) and b1["n_clusters"] == 3 and b1["lo"] <= b1["hi"]
    assert CE.cluster_boot(v, c, 200, 1) != b1
    assert CE.cluster_boot(np.array([]), np.array([]))["n"] == 0


def test_extra_rr_and_extra_zero_in_denominator():
    df = rows({"q": [("A", 1, dict(new=0.0, row=0)), ("A", 0, dict(new=1.0, row=1))]})
    cell, qs = CE.apply_cell(df, "new")
    r0 = CE.evaluate(df, cell, qs, n_boot=20)
    assert (r0["mrr_base"], r0["mrr_cell"]) == (1.0, 0.5)
    r1 = CE.evaluate(df, cell, qs, n_boot=20, extra_rr=[1.0, 0.0, 0.0])
    assert r1["n_q"] == 4 and r1["mrr_base"] == pytest.approx(0.5) and r1["mrr_cell"] == pytest.approx(0.375)
    assert r1["delta"]["mean"] == pytest.approx(-0.125)
    r2 = CE.evaluate(df, cell, qs, n_boot=20, n_extra_zero=1)
    assert r2["n_q"] == 2 and r2["mrr_base"] == pytest.approx(0.5) and r2["delta"]["mean"] == pytest.approx(-0.25)


def test_compare_and_its_denominator():
    spec = {f"q{i}": [("A", int(i % 2 == 0), dict(new=0.0, ctl=0.0, row=2 * i)),
                      ("A", int(i % 2 == 1), dict(new=1.0, ctl=NAN, row=2 * i + 1))] for i in range(4)}
    df = rows(spec)
    ra = CE.evaluate(df, *CE.apply_cell(df, "new"), n_boot=50)
    rb = CE.evaluate(df, *CE.apply_cell(df, "ctl"), n_boot=50)
    c = CE.compare(ra, rb, df, n_boot=50)
    assert c["mean"] == pytest.approx(ra["delta"]["mean"] - rb["delta"]["mean"]) and c["n"] == 4
    # review note: compare() pairs only the queries with rows — with extra queries (n_extra_zero / extra_rr) its mean is
    # the row-only difference, i.e. (Δa − Δb) · n_total / n_rows (same sign, larger magnitude)
    ra2 = CE.evaluate(df, *CE.apply_cell(df, "new"), n_boot=50, n_extra_zero=4)
    rb2 = CE.evaluate(df, *CE.apply_cell(df, "ctl"), n_boot=50, n_extra_zero=4)
    c2 = CE.compare(ra2, rb2, df, n_boot=50)
    assert c2["mean"] == pytest.approx(2 * (ra2["delta"]["mean"] - rb2["delta"]["mean"]))


def test_run_specs_chain_and_cli(tmp_path, capsys):
    spec = {f"q{i}": [("A", int(i == 0), dict(new=0.0, a4p=-1.0, gl=NAN, row=3 * i)),
                      ("A", int(i != 0), dict(new=1.0, a4p=-2.0, gl=0.4, row=3 * i + 1)),
                      ("B", 0, dict(new=0.5, a4p=-3.0, gl=0.1, row=3 * i + 2))] for i in range(3)}
    df = rows(spec)
    specs = {"base": "B0", "configs": [dict(name="ctl", new="a4p", gate="all"),
                                       dict(name="new", new="new", gate="g1"),
                                       dict(name="chain", new="new", base="ctl", mode="replace")],
             "compare": [["new", "ctl"]]}
    res = CE.run_specs(df, specs, n_boot=30)
    assert set(res["configs"]) == {"ctl", "new", "chain"} and "new - ctl" in res["compare"]
    assert res["configs"]["ctl"]["changed"] == 0                         # a4p agrees with the base order
    assert res["configs"]["new"]["fix"] == 2 and res["configs"]["new"]["brk"] == 1
    assert res["configs"]["chain"]["spec"]["base"] == "ctl"
    p = tmp_path / "rows.csv"
    df.to_csv(p, index=False)
    sp = tmp_path / "specs.json"
    sp.write_text(json.dumps(specs))
    out = tmp_path / "res.json"
    CE.main([str(p), "--specs", str(sp), "--n-boot", "30", "--out", str(out)])
    capsys.readouterr()
    got = json.loads(out.read_text())
    assert got["configs"]["new"]["fix"] == 2 and got["compare"]["new - ctl"]["n"] == 3
    CE.main([str(p), "--new", "new", "--gate", "g1", "--n-boot", "30"])
    one = json.loads(capsys.readouterr().out)
    assert one["fix"] == 2 and one["n_q"] == 3 and "_d" not in one
    with pytest.raises(SystemExit):
        CE.main([str(p)])


def test_rows_from_window():
    win = pd.DataFrame({"_q": ["m1", "m1", "m1", "m2", "m2"], "_row": [10, 11, 12, 20, 21],
                        "_form": ["A", "A", "B", "C", "C"], "label": [0, 1, 0, 1, 0],
                        "molecule_id": ["m1", "m1", "m1", "m2", "m2"]})
    out, extra = CE.rows_from_window(win, orders={"m1": [1, 2, 0]}, signals={"new": [0.1, 0.2, 0.3, NAN, 0.5]},
                                     mol=pd.DataFrame({"molecule_id": ["m1", "m2", "m3"], "rr0": [0.5, 1.0, 0.25],
                                                       "lib_max": [0.95, 0.5, 0.1]}))
    assert out["pos"].tolist() == [3, 1, 2, 1, 2]           # o[place] = row within the query window
    assert out["is_ans"].tolist() == [False, True, False, True, False] and out["cluster"].tolist() == out["qid"].tolist()
    assert out["lib_max"].tolist() == [0.95, 0.95, 0.95, 0.5, 0.5] and extra.tolist() == [0.25]
    with pytest.raises(ValueError, match="перестановка"):
        CE.rows_from_window(win, orders={"m1": [0, 0, 1]})
    with pytest.raises(ValueError):
        CE.rows_from_window(win, signals={"new": [1.0, 2.0]})


def test_rr_table_iso_position():
    df = rows({"q": [("B", 0, {}), ("A", 0, {}), ("A", 0, {}), ("A", 1, {}), ("A", 0, {})],
               "z": [("A", 0, {}), ("A", 0, {})]})
    t = CE.rr_table(df, k=4)
    assert t.loc["q", "ans_pos"] == 4 and t.loc["q", "iso_pos"] == 3 and t.loc["q", "n_grp"] == 3
    assert t.loc["q", "rr"] == 0.25 and t.loc["z", "rr"] == 0.0 and pd.isna(t.loc["z", "ans_pos"])
    assert math.isnan(CE._gl_gap(np.array([NAN, 1.0]), "raw"))
    with pytest.raises(ValueError):
        CE.cell_query(np.array([1, 1]), np.array(["A", "A"]), np.array([0.0, 1.0]))
