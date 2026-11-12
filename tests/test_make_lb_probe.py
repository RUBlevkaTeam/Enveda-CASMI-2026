"""LB probe cell: one guess per molecule, the second place skips a repeat of the first key."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_lb_probe as P


def run_cell(tmp_path, monkeypatch, mode, rows):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("submission.csv", index=False)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("sample_submission.csv", index=False)
    chem = SimpleNamespace(score_key=lambda s: s.lower())
    exec(P.CELL.format(mode=mode), dict(pd=pd, os=os, json=json, chem=chem, COMP="."))
    return pd.read_csv("submission.csv").smiles.tolist(), json.load(open("lb_probe.json"))


ROWS = [("m1", "A;B;C"), ("m2", "D;d;E"), ("m3", "F"), ("m4", "CCO")]


def test_top1(tmp_path, monkeypatch):
    got, st = run_cell(tmp_path, monkeypatch, "top1", ROWS)
    assert got == ["A", "D", "F", "CCO"] and st == dict(mode="top1", rows=4, no_guess=1)


def test_top2_skips_same_key_and_marks_short_lists(tmp_path, monkeypatch):
    got, st = run_cell(tmp_path, monkeypatch, "top2", ROWS[:3])
    assert got == ["B", "E", "CCO"] and st["no_guess"] == 1


def test_top2_empty_list_stops_nothing(tmp_path, monkeypatch):
    got, _ = run_cell(tmp_path, monkeypatch, "top2", ROWS[3:])
    assert got == ["CCO"]


def test_full_list_kept_beside_probe(tmp_path, monkeypatch):
    run_cell(tmp_path, monkeypatch, "top1", ROWS)
    assert pd.read_csv("submission_full.csv").smiles.tolist()[0] == "A;B;C"


def test_cell_has_no_fallback():
    assert "except Exception as" not in P.CELL


def test_channel_cell_takes_first_25_and_marks_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [("m1", "X;Y"), ("m2", "X")]
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("submission.csv", index=False)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("sample_submission.csv", index=False)
    lists = {"m1": [f"c{i}" for i in range(30)] + ["CCO"]}
    exec(P.cell("ours"), dict(pd=pd, os=os, json=json, OURS=lists, COMP="."))
    got = pd.read_csv("submission.csv").smiles.tolist()
    assert got[0].split(";") == lists["m1"][:25] and got[1] == "CCO"
    assert json.load(open("lb_probe.json")) == dict(mode="ours", rows=2, no_list=1, short=0)


def test_channel_sources_compile():
    for m in P.CHANNELS:
        compile(P.cell(m), m, "exec")


def test_electron_shift_only_positive_and_keeps_types():
    ns = dict(pd=pd)
    exec(P.SHIFT, ns)
    t = pd.DataFrame(dict(ionization_mode=["positive", "negative"], ms2_mzs=["[100.0, 200.0]", "[100.0]"], precursor_mz=["300.0", "300.0"]))
    out, n = ns["electron_shift"](t)
    assert n == 1 and json.loads(out.ms2_mzs[0]) == [100.000548, 200.000548] and out.ms2_mzs[1] == "[100.0]"
    assert out.precursor_mz[0] == "300.000548" and out.precursor_mz[1] == "300.0"


def test_disagree_cell_keeps_only_differing_leaders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [("m1", "A;B"), ("m2", "C;D"), ("m3", "E")]
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("submission.csv", index=False)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("sample_submission.csv", index=False)
    chem = SimpleNamespace(score_key=lambda s: s.lower())
    exec(P.cell("dours"), dict(pd=pd, os=os, json=json, chem=chem, OURS={"m1": ["a", "X"], "m2": ["Z", "C"]}, COMP="."))
    assert pd.read_csv("submission.csv").smiles.tolist() == ["CCO", "Z", "CCO"]
    assert json.load(open("lb_probe.json")) == dict(mode="ours", rows=3, no_list=1, same=1, differ=1)


def run_slice(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    rows = [("m1", "A;B;C"), ("m2", "D;E")]
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("submission.csv", index=False)
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv("sample_submission.csv", index=False)
    pd.DataFrame(dict(molecule_id=["m1", "m2"], ionization_mode=["positive", "negative"])).to_parquet("test.parquet")
    exec(P.cell(mode), dict(pd=pd, os=os, json=json, COMP="."))
    return pd.read_csv("submission.csv").smiles.tolist()


def test_reverse_and_polarity_slices(tmp_path, monkeypatch):
    assert run_slice(tmp_path, monkeypatch, "rev") == ["C;B;A", "E;D"]
    assert run_slice(tmp_path, monkeypatch, "pos") == ["A;B;C", "CCO"]
    assert run_slice(tmp_path, monkeypatch, "neg") == ["CCO", "D;E"]


def test_overlay_cosine_and_best_match():
    ns = {}
    exec(P.OVERLAY_CORE.replace("{{", "{").replace("}}", "}"), ns)
    t = pd.DataFrame(dict(mode=[1, 1], prec=[300.0, 300.001], mz=[[10.0 * i for i in range(1, 9)], [11.0 * i for i in range(1, 9)]], it=[[1.0] * 8, [1.0] * 8],
                          key=["A", "B"], smiles=["a", "b"]))
    lib = ns["ov_lib"](t)
    mz, it = ns["ov_prep"]([10.0 * i for i in range(1, 9)], [1.0] * 8)
    assert ns["ov_cos"](mz, it, mz, it)[1] == 8 and abs(ns["ov_cos"](mz, it, mz, it)[0] - 1) < 1e-9
    assert ns["ov_best"](mz, it, 300.0, 1, lib)[2] == "a"
    assert ns["ov_best"](mz, it, 320.0, 1, lib) is None


def test_eall_patch_moves_comp_for_every_stage():
    nb = dict(cells=[dict(source=["COMP = os.path.dirname(find('test.parquet'))\n"]),
                     dict(source=["assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}\n"])])
    P.patch_all(nb)
    assert "COMP = electron_comp(COMP)" in "".join(nb["cells"][0]["source"]) and "ours_comp" in "".join(nb["cells"][1]["source"])


def test_stack_rows_ranks_and_flags():
    import stack_core as C
    L = dict(final=["A", "B"], engine=["B", "C"], ours=[], base_tail=[], pubchem=[], prefusion=[])
    r = {x["key"]: x for x in C.stack_rows(L, lambda s: s.lower(), lambda s: "F" if s in "AB" else "G", {"A": 1.0, "B": 3.0}, {}, 0.5, None, None)}
    assert set(r) == {"a", "b", "c"} and r["a"]["final_is_leader"] == 1 and r["c"]["final_rank"] == 999
    assert r["b"]["inv_engine"] == 1.0 and r["b"]["n_lists"] == 2 and r["c"]["same_formula_leader"] == 0 and r["b"]["ice_z"] == 1.0


def test_stack_cell_compiles():
    compile(P.cell("stk"), "stk", "exec")


def test_stack_freeze_cell_compiles_and_flag():
    assert "STACK_FREEZE = True" in P.cell("stkf") and "STACK_FREEZE = False" in P.cell("stk")
    compile(P.cell("stkf"), "stkf", "exec")


def test_mass_prior_order():
    ns = {}
    exec(P.MASS_CORE, ns)
    order = ns["mp_order"]
    toks = ["A", "B", "C", "D"]
    new, sw = order(toks, {"A": -0.5, "B": 12.0, "C": -1.0, "D": 0.0}, 0.0)
    assert new[0] == "A" and not sw and new.index("B") > 1                       # far candidate sinks, leader stays
    new, sw = order(toks, {"A": 9.0, "B": -0.6, "C": 0.0, "D": 0.0}, 0.0)
    assert sw and new == ["B", "A", "C", "D"]                                      # far leader swaps, old leader takes rank 2
    new, sw = order(toks, {"A": 9.0, "B": 7.0, "C": -0.4, "D": 0.0}, 0.0)
    assert sw and new[:2] == ["C", "A"] and sorted(new) == toks                     # runner-up at rank 3 after the place 2-25 reorder
    new, sw = order(toks, {"A": 9.0, "B": -0.6, "C": 0.0, "D": 0.0}, 0.95)
    assert not sw and new[0] == "A"                                                # library match: leader stays
    assert order(toks, {}, 0.0) == (toks, False)


def test_mass_cell_compiles():
    compile(P.cell("mass"), "mass", "exec")



def test_extlib_cell_cosine_and_build():
    import numpy as np
    from scripts import make_lb_probe as P
    src = P.cell("xl")
    head = src[: src.index("def _xl_one")]
    g = {}
    exec(head, g)
    m = np.array([100.0, 150.0, 200.0, 250.0]); i = np.array([1.0, 0.5, 0.25, 0.1])
    c, n = g["xl_cos"](m, i, m + 0.01, i)
    assert abs(c - 1.0) < 1e-9 and n == 4
    c2, n2 = g["xl_cos"](m, i, m + 0.02, i)
    assert c2 == 0.0 and n2 == 0
    d = P.build("xl")
    meta = __import__("json").loads((d / "kernel-metadata.json").read_text())
    assert "takumuhata/casmi26-extlib" in meta["dataset_sources"]


def test_xlpc_build_has_both_cells():
    import json
    from scripts import make_lb_probe as P
    d = P.build("xlpc")
    nb = json.loads((d / "casmi26-e006-a0xlpc.ipynb").read_text())
    last = ["".join(c["source"]) for c in nb["cells"][-2:]]
    assert last[0].startswith("# EXTLIB") and last[1].lstrip().startswith("# PC-INSERT")
    for src in last:
        compile(src, "cell", "exec")
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert "takumuhata/casmi26-extlib" in meta["dataset_sources"]


def test_xldeep_patches_pubchem_and_adds_cells():
    import json
    from scripts import make_lb_probe as P
    d = P.build("xldeep")
    nb = json.loads((d / "casmi26-e006-a0xldeep.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    pc = [x for x in src if "PC100 = {}" in x]
    assert len(pc) == 1 and "\\nK = 100" in pc[0] and "\\nK = 25" not in pc[0]
    assert src[-2].startswith("# EXTLIB") and src[-1].startswith("# PC-DEEP")
    for x in src[-2:] + pc:
        compile(x, "cell", "exec")


def test_xlms_build_compiles_runner_and_cells():
    import json
    from scripts import make_lb_probe as P
    d = P.build("xlms")
    nb = json.loads((d / "casmi26-e006-a0xlms.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    assert src[-3].startswith("# EXTLIB") and src[-1].startswith("# MSFUSE")
    g = {}
    exec(src[-2], g)
    compile(g["MSF_RUNNER"], "runner", "exec")
    for x in src[-3:]:
        compile(x, "cell", "exec")
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert "kratosyan/casmi-msnet-model" in meta["dataset_sources"]


def test_extlib2_compat_and_build():
    import json
    from scripts import make_lb_probe as P
    src = P.cell("xl2")
    g = {}
    exec(src[: src.index("def _xl_one")], g)
    assert g["xl_compat"]("[M+NH4]+", "[M+H]+") and g["xl_compat"]("[M+HCOO]-", "[M+CH2O2-H]-")
    assert not g["xl_compat"]("[M+Na]+", "[M+H]+")
    assert abs(g["xl_nm"](201.007276, "[M+H]+", 1) - 200.0) < 1e-9
    d = P.build("xl2")
    nb = json.loads((d / "casmi26-e006-a0xl2.ipynb").read_text())
    compile("".join(nb["cells"][-1]["source"]), "c", "exec")
