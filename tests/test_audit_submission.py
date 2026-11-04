"""scripts/audit_submission.py (план месяца, неделя 1, п. 3): X7 / G4 / X6 на игрушечных сабмитах, заглушки коммита по
processed_ids, порт rank2 против ячейки E2RANK2 сборщика, арифметика fix / brk, переигровка D1-L1 и правило вердикта.
Только синтетика: ни тестовых SMILES, ни скачанных дампов."""
from __future__ import annotations

import ast
import csv
import json
import os
import pathlib
import random
import sys
from collections import Counter

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_submission as au  # noqa: E402

ACETAMIDE, IMIDIC = "CC(=O)N", "CC(O)=N"                     # один ключ метрики (таутомеры)
ENONE, ENONE_STEREO = "C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"   # пример из _official_metric


def builder_const(name):
    """Строковая константа сборщика без его импорта (ast по тексту файла): тест не зависит от чужих правок модуля."""
    tree = ast.parse((ROOT / "scripts" / "prepare_kaggle_e006.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    pytest.fail(f"нет {name} в prepare_kaggle_e006.py")


def stub_keys(table=None):
    """Keys без RDKit: ключ — table.get(s, s), пустое / None → None; 'BAD' — неразбираемый."""
    table = table or {}

    def k(s):
        return None if (not s or s == "BAD") else table.get(s, s)
    return au.Keys(metric=k, score=k)


def write_csv(path, rows, header=("molecule_id", "smiles")):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return str(path)


# ---- X7 / G4 / X6 ----------------------------------------------------------------------------------------------
def test_placeholders_excluded_by_processed_ids():
    """Строки вне processed_ids (заглушки 'CCO' переключателя smoke) — не G4 и не X6; 'CCO' в обработанной строке — G4."""
    k = stub_keys()
    rows = [("m1", "A;B;C"), ("m2", "CCO"), ("m3", "CCO"), ("m4", "CCO"), ("m5", "B;CCO;D")]
    rep = au.audit_rows(rows, k.metric, processed={"m1", "m4", "m5", "m9"})
    f = rep["format"]
    assert (f["placeholder_rows"], f["placeholder_eq_CCO"], f["active_rows"], f["processed_missing"]) == (2, 2, 3, 1)
    assert rep["G4"]["rows"] == 2 and rep["G4"]["only_cco"] == 1 and rep["G4"]["cco_inside"] == 1
    assert rep["G4"]["ids"] == sorted([au.hid("m4"), au.hid("m5")])
    rep_all = au.audit_rows(rows, k.metric)                  # без processed — все три заглушки — G4
    assert rep_all["G4"]["only_cco"] == 3 and rep_all["X6"]["cco_rank1_rows"] == 3
    assert rep_all["X6"]["groups"] == 0 and rep_all["X6"]["groups_incl_cco"] == 1
    g4 = au.audit_rows([("m", "CCO;A;B")], k.metric)["G4"]
    assert g4["cco_rank1_then_real"] == 1 and g4["fires"]


def test_x7_counts_metric_key_duplicates_and_format():
    k = stub_keys({"A2": "A", "A3": "A"})
    rows = [("m1", "A;B;A2;C;A3"), ("m2", "A;B;;BAD"), ("m3", ";".join(f"x{i}" for i in range(26)))]
    rep = au.audit_rows(rows, k.metric)
    assert rep["X7"]["rows"] == 1 and rep["X7"]["dup_pairs"] == 2 and rep["X7"]["dup_rank_hist"] == {"3": 1, "5": 1}
    f = rep["format"]
    assert (f["empty_tokens"], f["invalid_tokens"], f["len_gt25"], f["len_lt25"]) == (1, 1, 1, 2)
    assert au.dup_pairs(["A", None, "B", "A", None, "B"]) == [(1, 4), (3, 6)]


def test_x7_tautomer_pair_is_duplicate():
    """Амид / иминол — разные строки, один ключ метрики: дубль X7."""
    pytest.importorskip("rdkit")
    k = au.Keys()
    rep = au.audit_rows([("m1", f"{ACETAMIDE};CCO;{IMIDIC}")], k.metric)
    assert rep["X7"]["rows"] == 1 and rep["X7"]["dup_rank_hist"] == {"3": 1}
    assert au.dedup_metric([ACETAMIDE, "CCC", IMIDIC, "CCCC"], k.metric) == [ACETAMIDE, "CCC", "CCCC"]


def test_x6_groups_and_threshold():
    k = stub_keys({"A2": "A"})
    rows = [("m1", "A;B"), ("m2", "A2;C"), ("m3", "D;A"), ("m4", "E"), ("m5", "D;F"), ("m6", "D")] + \
           [(f"z{i}", f"u{i}") for i in range(94)]
    x6 = au.audit_rows(rows, k.metric)["X6"]
    assert x6["groups"] == 2 and x6["molecules"] == 5 and x6["group_sizes"] == [3, 2]
    assert x6["groups_ids"][0] == [au.hid(m) for m in ("m3", "m5", "m6")] and x6["frac"] == 0.05 and x6["fires"]
    one = au.audit_rows([("m1", "A"), ("m2", "A")] + [(f"z{i}", f"u{i}") for i in range(98)], k.metric)["X6"]
    assert one["frac"] == 0.02 and one["fires"]                 # порог плана: >= 2%
    low = au.audit_rows([("m1", "A"), ("m2", "A")] + [(f"z{i}", f"u{i}") for i in range(99)], k.metric)["X6"]
    assert not low["fires"]


# ---- размеченные: fix / brk -------------------------------------------------------------------------------------
def test_fixbrk_arithmetic():
    fb = au.fixbrk([(0.5, 1.0), (1.0, 0.5), (0.0, 0.25), (1 / 3, 1 / 3), (1.0, 0.0)])
    assert (fb["n"], fb["fix"], fb["brk"], fb["net"], fb["top1_fix"], fb["top1_brk"]) == (5, 2, 2, 0, 1, 2)
    assert fb["d_sum_rr"] == round(0.5 - 0.5 + 0.25 - 1.0, 5)
    assert au.fixbrk([]) == dict(n=0, fix=0, brk=0, net=0, top1_fix=0, top1_brk=0, d_sum_rr=0.0)


def test_rr_skips_empty_tokens_and_caps_at_25():
    k = stub_keys()
    assert au.rr(["", "B", "A"], {"A"}, k.metric) == 0.5
    assert au.rr([f"x{i}" for i in range(25)] + ["A"], {"A"}, k.metric) == 0.0


def test_labeled_candidates():
    """x7_dedup не ломает (дубль ниже первого вхождения), g4_fill_ours — OURS[:25] с дедупом, X6 — своп 1↔2."""
    k = stub_keys({"A2": "A"})
    rows = [("m1", "A;B;A2;T"), ("m2", "CCO"), ("m3", "P;Q"), ("m4", "P;R"), ("m5", "B;CCO;S")]
    acc = {"m1": {"T"}, "m2": {"O2"}, "m3": {"Q"}, "m4": {"P"}, "m5": {"S"}}
    rep = au.audit_rows(rows, k.metric)
    dump = {"lists": {"ours": {"m2": ["O1", "O1", "O2"]}}, "lib_max": {"m3": 0.2, "m4": 0.9}}
    lab = au.labeled(rows, acc, k.metric, rep["_groups"], dump)
    assert lab["n"] == 5 and lab["x7_dedup"]["fix"] == 1 and lab["x7_dedup"]["brk"] == 0
    assert lab["g4_fill_ours"]["fix"] == 1 and lab["g4_fill_ours"]["d_sum_rr"] == 0.5      # O1, O2 → ранг 2
    assert lab["g4_drop_cco"]["fix"] == 1                                                   # S: 3 → 2
    assert (lab["x6_lib_max"]["fix"], lab["x6_lib_max"]["brk"]) == (1, 0)                   # m4 (lib 0.9) держит P
    assert (lab["x6_first_id"]["fix"], lab["x6_first_id"]["brk"]) == (0, 1)                 # m3 держит, m4 теряет
    assert (lab["x6_oracle"]["fix"], lab["x6_oracle"]["brk"]) == (1, 0)


def test_read_answers_keeps_unparsable_in_denominator(tmp_path):
    k = stub_keys({"a1": "K1", "a2": "K1"})
    p = write_csv(tmp_path / "ans.csv", [("m1", "a1,a2", "K1"), ("m2", "BAD", ""), ("m3", "x", "y")],
                  header=("molecule_id", "smiles", "metric_key"))
    acc, chk = au.read_answers(p, k)
    assert acc == {"m1": {"K1"}, "m2": set(), "m3": {"x"}}
    assert chk == {"metric_key_col_differs": 1, "unparsable": 1}
    acc2, _ = au.read_answers(p, k, key_col="metric_key")
    assert acc2["m3"] == {"y"}


# ---- rank2 ------------------------------------------------------------------------------------------------------
def test_rank2_port_stereo_enone_score_key_vs_metric_key():
    """Стереозапертый енон: ключ метрики общий, score_key разный. Порт 'rank2' (score_key, как в c19 / c21) вставляет
    x1 вторым — дубль X7; 'rank2_ident' (ключ метрики) — тот же 1-й, список без изменений."""
    pytest.importorskip("rdkit")
    k = au.Keys()
    assert k.metric(ENONE) == k.metric(ENONE_STEREO) and k.score(ENONE) != k.score(ENONE_STEREO)
    pre = f"{ENONE};CCC;CCCC"
    o_sk, st_sk = au.rank2_row(pre, [ENONE_STEREO], au._keyp(k.score))
    o_mk, st_mk = au.rank2_row(pre, [ENONE_STEREO], au._keyp(k.metric))
    assert st_sk == "guess" and o_sk == f"{ENONE};{ENONE_STEREO};CCC;CCCC"
    assert au.dup_pairs([k.metric(t) for t in o_sk.split(";")]) == [(1, 2)]
    assert st_mk == "same_as_r1" and o_mk == pre


def _run_rank2_cell(tmp_path, cell, sub_rows, eng, table):
    from types import SimpleNamespace

    from rdkit import Chem
    write_csv(tmp_path / "submission.csv", sub_rows)
    write_csv(tmp_path / "sample_submission.csv", [(m, "CCO") for m, _ in sub_rows])

    def sk(s):
        return None if Chem.MolFromSmiles(s) is None else table.get(s, s)
    exec(compile(cell, "e2rank2", "exec"), {"pd": pd, "json": json, "os": os, "COMP": str(tmp_path), "ENG": eng,
                                           "chem": SimpleNamespace(score_key=sk)})
    out = pd.read_csv(tmp_path / "submission.csv", dtype=str, keep_default_na=False)
    return dict(zip(out.molecule_id, out.smiles)), json.loads((tmp_path / "probe_applied.txt").read_text()), sk


def test_rank2_port_matches_builder_cell(tmp_path, monkeypatch):
    """Порт rank2 построчно = ячейка E2RANK2 сборщика (MODE 'rank2'), исполненная в песочнице с заглушками ENG и
    chem.score_key (общий ключ у разных строк, 'CCO', неразбираемый x1, пустой ENG); статусы = probe_applied."""
    pytest.importorskip("rdkit")
    monkeypatch.chdir(tmp_path)
    cell = builder_const("E2RANK2_CELL")
    pool = ["CCO", "CCN", "CCC", "CCCC", "CCCN", "OCCO", "NCCN", "C1CC", "c1ccccc1", "CC(C)C"]
    table = {"CCCN": "K-CCN", "CCN": "K-CCN", "OCCO": "K-CC"}            # разные строки — один ключ
    rng = random.Random(7)
    sub_rows, eng = [], {}
    for i in range(60):
        m = f"m{i:02d}"
        sub_rows.append((m, ";".join(rng.sample([p for p in pool if p != "C1CC"], rng.randint(1, 6)))))
        r = rng.random()
        if r < 0.15:
            continue                                                     # нет ENG → x1_missing
        eng[m] = {"smiles": [] if r < 0.2 else rng.sample(pool, rng.randint(1, 3))}
    got, probe, sk = _run_rank2_cell(tmp_path, cell, sub_rows, eng, table)
    st = {}
    for m, s in sub_rows:
        out, status = au.rank2_row(s, au.list_of(eng.get(m)), au._keyp(sk))
        assert out == got[m], m
        st[status] = st.get(status, 0) + 1
    assert {k: v for k, v in probe.items() if k != "rows" and v} == st and probe["rows"] == len(sub_rows)
    assert st.get("guess") and st.get("same_as_r1") and st.get("x1_missing")


def test_rank2_audit_applied_and_simulated():
    k = stub_keys({"X": "A"})
    pre = [("m1", "A;B"), ("m2", "C;D"), ("m3", "E")]
    eng = {"m1": ["X"], "m2": ["F"], "m3": []}
    shipped = [(m, au.rank2_row(s, eng.get(m), au._keyp(k.score))[0]) for m, s in pre]
    rep = au.rank2_audit(shipped, pre, eng, k, acc={"m1": {"B"}, "m2": {"D"}, "m3": {"E"}}, applied=True)
    assert rep["port_eq_submission"] == 3 and rep["status_score_key"] == {"same_as_r1": 1, "guess": 1, "x1_missing": 1}
    assert rep["rank2_ident_vs_rank2"]["n"] == 3 and rep["MRR_pre"] == round((0.5 + 0.5 + 1) / 3, 5)
    with pytest.raises(SystemExit):
        au.rank2_audit(pre, pre, {"m2": ["F"]}, k, applied=True)          # порт ≠ сабмит → ошибка
    sim = au.rank2_audit(pre, pre, eng, k)
    assert sim["mode"] == "simulated" and sim["x7_rows_created_by_rank2"] is None


# ---- D1-L1: переигровка финального слияния ----------------------------------------------------------------------
def toy_dump():
    """Окно: N-метилформамид, аминоацетальдегид и ацетамид в написании иминола (одна формула C2H5NO). В словаре GL
    ацетамид записан амидом (другое написание того же ключа) — 'shipped' считает его непокрытым."""
    first = ["CNC=O", "NCC=O", IMIDIC]
    return {"lists": {"prefusion": {"m1": first, "m2": ["CCO"]}, "engine": {"m1": {"smiles": ["CNC=O"]}, "m2": []},
                      "ours": {}, "submission_reference.csv": {"m1": ["CNC=O", "CCC"], "m2": ["CCO"]}},
            "gl": {"m1": {"CNC=O": 1.0, "NCC=O": 0.0, ACETAMIDE: 5.0}},
            "ice": {"m1": {"CNC=O": 0.1}}, "consts": dict(au.DEFAULT_CONSTS), "smiles": {}}


def test_d1l1_replay_shipped_vs_ident():
    pytest.importorskip("rdkit")
    k = au.Keys()
    d = toy_dump()
    st = Counter()
    a, br = au.d1l1_row("m1", d, k, "shipped", st)
    b, _ = au.d1l1_row("m1", d, k, "ident", None)
    assert br == "glacier" and st["alt_key_hits"] == 0
    assert a[:3] == ["CNC=O", "NCC=O", IMIDIC] and b[:3] == ["CNC=O", IMIDIC, "NCC=O"] and a[3:] == b[3:] == ["CCC"]
    assert au.d1l1_row("m2", d, k, "shipped", None) == (["CCO"], "no_engine")
    acc = {"m1": {k.metric(ACETAMIDE)}, "m2": {k.metric("CCO")}}
    rep = au.d1l1_audit(d, k, ref={"m1": ";".join(a), "m2": "CCO"}, acc=acc)
    assert rep["verified"] and rep["replay_eq_kernel"] == 2 and rep["lists_changed"] == 1 and rep["top1_changed"] == 0
    assert (rep["ident_vs_shipped"]["fix"], rep["ident_vs_shipped"]["brk"]) == (1, 0)
    w = rep["window"]
    assert (w["gl_window_members"], w["gl_scored_by_smiles"], w["gl_spelling_miss"]) == (3, 2, 1)
    assert w.get("gl_alt_key_hits", 0) == 0 and w.get("ice_spelling_miss", 0) == 0 and w["ice_unscored"] == 2
    with pytest.raises(SystemExit):
        au.d1l1_audit(d, k, ref={"m1": ";".join(b), "m2": "CCO"})           # 'shipped' ≠ ядро → ошибка
    with pytest.raises(SystemExit):
        au.d1l1_audit(d, k)                                                  # без сверки — только явно
    assert not au.d1l1_audit(d, k, unverified=True)["verified"]


def test_d1l1_ours_gap_and_ice_fallback_branches():
    k = stub_keys()
    k.fm.update({s: "F" for s in ("A", "B", "C", "O1")})
    base = {"lists": {"prefusion": {"m": ["A", "B"]}, "engine": {"m": ["C"]}, "ours": {"m": ["O1"]},
                      "submission_reference.csv": {"m": ["A"]}}, "consts": dict(au.DEFAULT_CONSTS)}
    gap = dict(base, ice={"m": {"Z": 1.0}}, gl={})
    out, br = au.d1l1_row("m", gap, k, "shipped", None)
    assert br == "ours_gap" and "O1" in out
    fb = dict(base, ice={"m": {"B": 3.0, "A": 0.0}}, gl={"m": {"A": None}})     # GL только None → запасной ICE
    out, br = au.d1l1_row("m", fb, k, "shipped", None)
    assert br == "ice_fallback" and out[:2] == ["B", "A"]


def test_load_kernel_out(tmp_path):
    (tmp_path / "ice_work").mkdir()
    (tmp_path / "gl_work").mkdir()
    (tmp_path / "e004_candidate_inputs.json").write_text(json.dumps(
        {"prefusion": {"m1": ["A"]}, "engine2": {"m1": {"smiles": ["B"], "keys": ["KB"]}}}))
    (tmp_path / "experiment_verification.json").write_text(json.dumps({"processed_ids": ["m1"]}))
    write_csv(tmp_path / "submission_reference.csv", [("m1", "A;B"), ("m2", "CCO")])
    (tmp_path / "ours_lists.json").write_text(json.dumps({"m1": ["O"]}))
    (tmp_path / "ice_work" / "ice_out.json").write_text(json.dumps({"m1": {"A": 1.0}}))
    (tmp_path / "gl_work" / "gl_out.json").write_text(json.dumps({"m1": {"A": 2.0}}))
    d = au.load_kernel_out(str(tmp_path))
    assert d["lists"]["submission_reference.csv"] == {"m1": ["A", "B"]} and d["_has_sim"]
    assert au.list_of(d["lists"]["engine"]["m1"]) == ["B"] and d["gl"] == {"m1": {"A": 2.0}}
    assert d["consts"]["WINDOW"] == 40 and d["lists"]["ours"] == {"m1": ["O"]}


# ---- CLI и вердикт ----------------------------------------------------------------------------------------------
def test_cli_run_counts_only(tmp_path, capsys):
    """Полный прогон на игрушечном наборе: отчёт без SMILES и без исходных molecule_id."""
    rdkit = pytest.importorskip("rdkit")
    if rdkit.__version__ != au.RDKIT_EXPECTED:
        pytest.skip("нужен RDKit 2026.03.3")
    smi = ["CCCCCO", "CCCCCN", "CCCCCCO", IMIDIC, ACETAMIDE, "OCCCCCO"]
    sub = write_csv(tmp_path / "sub.csv", [("mol_alpha", f"{smi[0]};{smi[1]};{smi[0]}"), ("mol_beta", "CCO"),
                                           ("mol_gamma", f"{IMIDIC};{smi[2]}"), ("mol_delta", f"{ACETAMIDE};{smi[5]}")])
    ver = tmp_path / "experiment_verification.json"
    ver.write_text(json.dumps({"processed_ids": ["mol_alpha", "mol_gamma", "mol_delta"]}))
    ans = write_csv(tmp_path / "ans.csv", [("mol_alpha", smi[1]), ("mol_beta", "CCO"), ("mol_gamma", smi[2]),
                                           ("mol_delta", ACETAMIDE)])
    out = tmp_path / "rep.json"
    au.main(["run", sub, "--tag", "toy", "--processed", str(ver), "--answers", ans, "--score-key", "--out", str(out)])
    text = out.read_text()
    assert text.strip() == capsys.readouterr().out.strip()
    rep = json.loads(text)
    assert rep["X7"]["rows"] == 1 and rep["G4"]["rows"] == 0 and rep["format"]["placeholder_rows"] == 1
    assert rep["X6"]["groups"] == 1 and rep["X6"]["fires"] and rep["fires"] == {"X7": True, "G4": False, "X6": True}
    assert rep["labeled"]["x7_dedup"]["n"] == 1 and rep["labeled"]["x6_first_id"]["n"] == 1
    assert rep["inputs"]["submission"]["sha256"] == au.file_sha(sub)
    for s in smi + ["mol_alpha", "mol_beta", "mol_gamma", "mol_delta"]:
        assert s not in text, s


def test_verdict_rule():
    def rep(tag, fires, labeled=None, **sec):
        r = dict(tag=tag, fires=fires, **sec)
        if labeled is not None:
            r["labeled"] = labeled
        return r
    fb = lambda f, b, t1f=0, t1b=0: dict(fix=f, brk=b, top1_fix=t1f, top1_brk=t1b)  # noqa: E731
    reps = [rep("smoke", dict(X7=False, G4=False, X6=False, D1L1=True)),
            rep("pseudo", dict(X7=False, G4=True, X6=True, D1L1=True),
                dict(x7_dedup=fb(0, 0), g4_fill_ours=fb(1, 0), x6_lib_max=fb(3, 3), x6_oracle=fb(3, 0)),
                d1l1=dict(ident_vs_shipped=fb(0, 0))),
            rep("bench", dict(X7=True, G4=False, X6=True, D1L1=True),
                dict(x7_dedup=fb(1, 0), g4_fill_ours=fb(0, 0), x6_lib_max=fb(1, 0), x6_oracle=fb(1, 0)),
                d1l1=dict(ident_vs_shipped=fb(8, 5, 1, 1)), rank2=dict(rank2_ident_vs_rank2=fb(4, 1)))]
    v = au.verdict(reps)
    assert v["X7"]["fires_in"] == ["bench"] and v["X7"]["best_net"] == 3 and v["X7"]["decision"] == "build"
    assert v["G4"]["decision"] == "no build" and v["G4"]["best_net"] == 1
    assert v["X6"]["best_net"] == 1 and v["X6"]["candidates"]["x6_oracle"]["net"] == 4 and v["X6"]["decision"] == "no build"
    d = v["D1L1"]
    assert d["best_net"] == 3 and d["candidates"]["ident_vs_shipped"]["fix_ge_2brk"] is False
    assert d["candidates"]["ident_vs_shipped"]["top1_net"] == 0 and d["decision"] == "no build"
    assert d["candidates"]["ident_vs_shipped"]["per_set"] == {"pseudo": "0/0", "bench": "8/5"}
