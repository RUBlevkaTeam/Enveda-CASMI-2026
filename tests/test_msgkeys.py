"""S0a/S0b (scripts/prepare_kaggle_msgkeys.py): ключ метрики, разбор TSV/parquet/MGF MassSpecGym, запасные источники и
сверка sha256, ключи v1 ∪ v1.5, топ-пики и тождество спектров, флаг S0b на крошечном train.parquet, откат пула ключей,
run.py отдельным процессом (casmi из WORK/code, spawn-пул), сборка кернела."""
from __future__ import annotations

import json
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import prepare_kaggle_msgkeys as pm  # noqa: E402
import prepare_kaggle_train  # noqa: E402

from casmi import chem, io, metric  # noqa: E402

KA, KP, KAC, KE = "VFMQMACUYWGDOJ", "UBQKCCHYAOITMY", "DLFVBJFMPXGRIB", "LFQSCWFLJHTTHZ"
TOP_S1 = [125.0233, 246.1125, 155.0577, 185.0961, 91.0542]
SPEC_COLUMNS = ["row_id", "key", "ingest_lib", "in_spec", "full", "int_cos", "int_maxdiff", "best_overlap", "need",
                "nq", "nr", "n_match", "n_full", "msg_id", "d_prec", "instr_row", "instr_family", "instr_msg",
                "adduct_row", "adduct_msg", "ce_row", "ce_ev_row", "ce_msg"]
nan = np.nan


@pytest.fixture
def ns():
    ns = pm.kernel_ns(pm.kernel_config(jobs=1))
    ns["MIN_ROWS"], ns["TRIES"] = 1, 1
    return ns


@pytest.fixture
def keep_path(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))   # main() кернела добавляет папку кода в sys.path


def msg_spectra(ns, tmp_path):
    t1 = ns["read_tsv"](pm.write_tsv(tmp_path / "1.tsv", pm.fake_msg_rows("v1")))
    return ns["build_keys"]({"v1": t1}, chem, 1)[1]


# ---------- ключ метрики ----------

@pytest.mark.parametrize("a, b", [("O=c1cccc[nH]1", "Oc1ccccn1"), ("CC(=O)N", "CC(O)=N"),
                                  ("C[C@H](N)C(=O)O", "CC(N)C(=O)O"),
                                  ("C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"),
                                  (pm.V1_FIRST, pm.A_STEREO), (pm.A_STEREO, pm.A_FLAT),
                                  (pm.A_FLAT, "COC1=CC(=O)OC(C(Cc2ccccc2)NC(C)=O)=C1")])
def test_key_ignores_stereo_and_tautomers(a, b):
    cases = pm.key_cases([a, b])
    assert cases[a] == cases[b] is not None


def test_key_cases_values():
    cases = pm.key_cases()
    assert cases["CCO"] == KE and cases["not_a_smiles"] is None
    assert cases[pm.V1_FIRST] == cases[pm.A_STEREO] == KA          # первая строка v1 и v1.5 = inchikey MSG
    assert cases["O=c1cccc[nH]1"] == KP and cases["CC(=O)N"] == KAC
    assert all(cases[s] == metric.metric_ik14(s) for s in pm.KEY_SMILES)


def test_key_cases_require_solution_rdkit(monkeypatch):
    import rdkit
    monkeypatch.setattr(rdkit, "__version__", "2025.09.1")
    with pytest.raises(RuntimeError, match="2026.03.3"):
        pm.key_cases(["CCO"])


def test_kernel_key_check(ns):
    from casmi import metric as m
    assert ns["check_keys"](m)["ok"]
    ns["KEY_CASES"] = {**ns["KEY_CASES"], "CCO": "WRONGWRONGWRON"}
    bad = ns["check_keys"](m)
    assert not bad["ok"] and bad["bad"] == {"CCO": {"expected": "WRONGWRONGWRON", "got": KE}}


def test_embedded_sources_and_train_columns(ns):
    src = pathlib.Path(pm.config.PROJECT_ROOT) / "src" / "casmi"
    assert ns["METRIC_SRC"] == {n: (src / n).read_text() for n in pm.METRIC_FILES}
    t = ns["TRAIN"]
    assert (t["pmz"], t["mz"], t["it"], t["smiles"], t["lib"]) == (io.C_PMZ, io.C_MZ, io.C_INT, io.C_SMILES, io.C_LIB)
    assert (t["instr"], t["adduct"], t["ce"]) == (io.C_INSTR, io.C_ADDUCT, io.C_CE)
    assert ns["OVERRIDES"] == {} and ns["PRIMARY"] == "v1"


def test_overrides(monkeypatch):
    monkeypatch.setenv("MSGKEYS_OVERRIDES", json.dumps({"MIN_ROWS": 5, "SOURCES": {"v1": [["tsv", "file:///x"]]}}))
    ns = pm.kernel_ns()
    assert ns["MIN_ROWS"] == 5 and ns["SOURCES"] == {"v1": [("tsv", "file:///x")]} and set(ns["OVERRIDES"]) == {
        "MIN_ROWS", "SOURCES"}
    monkeypatch.setenv("MSGKEYS_OVERRIDES", json.dumps({"PREC_TOL": 1.0}))     # пороги S0b не подменяются
    with pytest.raises(ValueError, match="PREC_TOL"):
        pm.kernel_ns()


# ---------- разбор источников ----------

def test_read_tsv(ns, tmp_path):
    rows = pm.fake_msg_rows("v1") + [pm._msg_row("MassSpecGymID0000009", " N ", "QGZKDVFQNNGYKY", 18.0338,
                                                 ([17.0260], [1.0]), "NA")]
    df = ns["read_tsv"](pm.write_tsv(tmp_path / "MassSpecGym.tsv", rows))
    assert list(df.columns) == ns["KEEP"] and len(df) == 7
    assert df["identifier"].iloc[0] == "MassSpecGymID0000001" and df["smiles"].iloc[0] == pm.V1_FIRST
    assert df["precursor_mz"].dtype == float and df["precursor_mz"].iloc[2] == pytest.approx(96.0444)
    assert df["smiles"].iloc[-1] == "N" and df["fold"].iloc[-1] == "NA"       # «NA» — не пропуск
    assert df["mzs"].iloc[0].split(",")[1] == "125.0233"
    assert list(df["collision_energy"].iloc[:2]) == ["30.0", "20.0"]


def test_read_tsv_without_smiles_fails(ns, tmp_path):
    p = tmp_path / "x.tsv"
    pd.DataFrame({"identifier": ["a"], "mzs": ["1"]}).to_csv(p, sep="\t", index=False)
    with pytest.raises(ValueError, match="smiles"):
        ns["read_tsv"](p)


def test_read_parquet_and_mgf_match_tsv(ns, tmp_path):
    rows = pm.fake_msg_rows("v1")
    tsv = ns["read_tsv"](pm.write_tsv(tmp_path / "a.tsv", rows))
    pd.DataFrame(rows, columns=pm.MSG_COLUMNS).to_parquet(tmp_path / "0.parquet", index=False)
    par = ns["read_parquet"](tmp_path / "0.parquet")
    mgf = ns["read_mgf"](pm.write_mgf(tmp_path / "a.mgf", rows))
    for other in (par, mgf):
        assert list(other.columns) == ns["KEEP"]
        for c in ("identifier", "smiles", "inchikey", "adduct", "instrument_type", "collision_energy", "fold"):
            assert list(other[c]) == list(tsv[c]), c
        assert np.allclose(other["precursor_mz"], tsv["precursor_mz"])
    # пики MGF — те же числа (строки могут отличаться записью)
    for a, b in zip(mgf["mzs"], tsv["mzs"]):
        assert np.allclose(np.array(a.split(","), float), np.array(b.split(","), float))


def test_mgf_pepmass_fallback(ns, tmp_path):
    p = tmp_path / "b.mgf"
    p.write_text("BEGIN IONS\nTITLE=t1\nPEPMASS=288.1225 1500\nSMILES=CCO\n91.05 10\n125.02\t100\nEND IONS\n")
    df = ns["read_mgf"](p)
    assert df["identifier"].tolist() == ["t1"] and df["precursor_mz"].iloc[0] == pytest.approx(288.1225)
    assert df["mzs"].iloc[0] == "91.05,125.02" and df["intensities"].iloc[0] == "10,100"
    assert pd.isna(df["collision_energy"].iloc[0])


def test_fetch_source_fallbacks(ns, tmp_path):
    fake = pm.make_fake_inputs(tmp_path)
    df, rec = ns["fetch_source"]("v1", fake["sources"]["v1"], str(tmp_path / "w"))
    assert rec["ok"] and rec["format"] == "tsv" and rec["rows"] == len(df) == 6
    assert [("error" in a) for a in rec["attempts"]] == [True, True, False]
    assert "HTML" in rec["attempts"][1]["error"] and rec["sha256"] == rec["attempts"][2]["sha256"]
    assert not rec["sha_verified"] and not rec["rows_match"]           # file:// — не URL с REV; 6 ≠ 231104
    assert not (tmp_path / "w" / "dl" / "v1").exists()                       # скачанное удалено
    # формат mgf как запасной вариант; все варианты битые — (None, ok=False)
    df, rec = ns["fetch_source"]("v1", [fake["sources"]["v1"][0], ("mgf", fake["mgf"].as_uri())], str(tmp_path / "w"))
    assert rec["ok"] and rec["format"] == "mgf" and len(df) == 6
    df, rec = ns["fetch_source"]("v1", fake["sources"]["v1"][:2], str(tmp_path / "w"))
    assert df is None and not rec["ok"] and len(rec["attempts"]) == 2
    ns["MIN_ROWS"] = 100
    df, rec = ns["fetch_source"]("v1", fake["sources"]["v1"], str(tmp_path / "w"))
    assert df is None and "строк 6 < 100" in rec["attempts"][-1]["error"]


def test_fetch_source_sha256(ns, tmp_path):
    rev, main = tmp_path / "resolve" / ns["REV"], tmp_path / "resolve" / "main"
    rev.mkdir(parents=True)
    main.mkdir(parents=True)
    rows = pm.fake_msg_rows("v1")
    a, b = pm.write_tsv(rev / "MassSpecGym.tsv", rows), pm.write_tsv(main / "MassSpecGym.tsv", rows)
    variants = [("tsv", a.as_uri()), ("tsv", b.as_uri())]
    # хэш при REV — настоящий LFS-хэш MSG: фальшивка с URL при REV отбрасывается, с main — пометка
    df, rec = ns["fetch_source"]("v1", variants, str(tmp_path / "w"))
    assert "sha256" in rec["attempts"][0]["error"] and rec["url"] == b.as_uri()
    assert rec["attempts"][1]["sha_matches_rev"] is False and not rec["sha_verified"]
    # хэш совпал — сверено, и порог MIN_ROWS не применяется (содержимое = файл при REV)
    ns["EXPECTED_SHA256"] = {"MassSpecGym.tsv": rec["sha256"]}
    ns["MIN_ROWS"] = 100
    df, rec = ns["fetch_source"]("v1", variants, str(tmp_path / "w"))
    assert rec["ok"] and rec["url"] == a.as_uri() and rec["sha_verified"] and len(df) == 6
    df, rec = ns["fetch_source"]("v1", variants[1:], str(tmp_path / "w"))
    assert rec["attempts"][0]["sha_matches_rev"] is True and rec["sha_verified"]


# ---------- ключи v1 ∪ v1.5 ----------

def test_build_keys(ns, tmp_path):
    t1 = ns["read_tsv"](pm.write_tsv(tmp_path / "1.tsv", pm.fake_msg_rows("v1")))
    t15 = ns["read_tsv"](pm.write_tsv(tmp_path / "15.tsv", pm.fake_msg_rows("v15")))
    keys, spectra, st = ns["build_keys"]({"v15": t15, "v1": t1}, chem, 1)       # основной — v1 при любом порядке
    k = keys.set_index("key")
    assert list(keys["key"]) == sorted([KA, KP, KAC, KE])
    assert k["n_spectra"].to_dict() == {KA: 2, KP: 2, KAC: 1, KE: 0}
    assert k["n_spectra_v15"].to_dict() == {KA: 1, KP: 1, KAC: 0, KE: 1}
    assert (k.loc[KA, "n_train"], k.loc[KP, "n_val"], k.loc[KP, "n_test"], k.loc[KAC, "n_test"]) == (2, 1, 1, 1)
    assert k.loc[KE, ["n_train", "n_val", "n_test"]].sum() == 0
    assert k["n_smiles"].to_dict() == {KA: 3, KP: 2, KAC: 1, KE: 1}
    assert k.loc[KA, "smiles"] == pm.V1_FIRST and k.loc[KA, "ik14_msg"] == KA
    assert k.loc[KP, "instruments"] == "QTOF" and k.loc[KA, "adducts"] == "[M+H]+"
    assert keys["n_spectra"].dtype == np.int32
    assert st["primary"] == "v1" and st["n_keys"] == 4 and st["n_keys_primary"] == 3 and st["n_smiles_bad"] == 1
    assert st["sources"]["v1"]["rows_bad_smiles"] == 1 and st["sources"]["v1"]["rows_ik14_differs"] == 0
    assert st["key_pool"] == "single"
    # спектры основного источника (без битого SMILES), топ-5 по интенсивности и их доли от максимума
    assert list(spectra["identifier"]) == [f"MassSpecGymID000000{i}" for i in (1, 2, 3, 4, 6)]
    s1 = spectra.iloc[0]
    assert [s1[f"mz{i}"] for i in range(1, 6)] == TOP_S1 and s1["n_peaks"] == 8 and s1["key"] == KA
    assert [s1[f"it{i}"] for i in range(1, 6)] == pytest.approx([1.0, 0.6, 0.36, 0.35, 0.25])
    assert list(spectra["collision_energy"].iloc[:2]) == ["30.0", "20.0"]
    s4 = spectra.iloc[3]
    assert s4["mz1"] == 68.0495 and s4["mz2"] == 78.0338 and np.isnan(s4["mz3"])
    assert s4["it2"] == pytest.approx(0.5) and np.isnan(s4["it3"])
    with pytest.raises(ValueError, match="основного"):
        ns["build_keys"]({"v15": t15}, chem, 1)


def test_build_keys_only_v1(ns, tmp_path):
    t1 = ns["read_tsv"](pm.write_tsv(tmp_path / "1.tsv", pm.fake_msg_rows("v1")))
    keys, _, st = ns["build_keys"]({"v1": t1}, chem, 1)
    assert set(keys["key"]) == {KA, KP, KAC} and "n_spectra_v15" not in keys.columns
    assert st["n_spectra_primary"] == 5


def test_metric_keys_pool_fallback(ns):
    """Воркер пула умер без исключения (как segfault RDKit) — BrokenProcessPool и пересчёт в один процесс."""
    fake = types.SimpleNamespace(_chunk_keys=pm.crash_chunk_keys, metric_keys=chem.metric_keys)
    ns["KEY_CHUNK"] = 1
    info = {}
    assert ns["metric_keys"](fake, ["CCO", "CC(=O)N"], 2, info) == [KE, KAC]
    assert info["pool"].startswith("fallback") and "BrokenProcessPool" in info["pool"]


# ---------- спектры ----------

def test_top_peaks(ns):
    offs, mz, it = ns["parse_peak_strings"](
        ["3,1,2", "", "10,20,30,40,50,60", "5,6", "1,2", "7,x"],
        ["1,3,2", "", "1,1,5,np.nan,4,3", "1", "nan,4", "1,1"])
    assert list(np.diff(offs)) == [3, 0, 0, 0, 2, 0]                         # разная длина и мусор — пусто
    top, rel = ns["top_peaks"](offs, mz, it, 3)
    assert top.shape == rel.shape == (6, 3)
    assert list(top[0]) == [1.0, 2.0, 3.0] and list(rel[0]) == pytest.approx([1.0, 2 / 3, 1 / 3])
    assert np.isnan(top[1]).all() and np.isnan(top[3]).all() and np.isnan(rel[1]).all()
    assert top[4, 0] == 2.0 and rel[4, 0] == 1.0 and np.isnan(top[4, 1:]).all()   # NaN-интенсивность не в топе
    # равные интенсивности — по m/z; нулевой спектр — доли 0
    offs = np.array([0, 4, 6])
    top, rel = ns["top_peaks"](offs, [40.0, 10.0, 30.0, 20.0, 1.0, 2.0], [1.0, 1.0, 2.0, 1.0, 0.0, 0.0], 3)
    assert list(top[0]) == [30.0, 10.0, 20.0] and list(rel[1, :2]) == [0.0, 0.0]
    assert ns["top_peaks"](np.array([0]), np.zeros(0), np.zeros(0), 5)[0].shape == (0, 5)
    # max_mz: ион прекурсора и выше не в топе, доли — от максимума оставшихся; NaN-порог — без отсечения
    offs = np.array([0, 3, 6])
    top, rel = ns["top_peaks"](offs, [50.0, 99.9, 120.0, 50.0, 99.9, 120.0], [0.5, 1.0, 0.9, 0.5, 1.0, 0.9], 3,
                               np.array([99.5, nan]))
    assert list(top[0, :1]) == [50.0] and np.isnan(top[0, 1:]).all() and rel[0, 0] == 1.0
    assert list(top[1]) == [99.9, 120.0, 50.0] and list(rel[1]) == pytest.approx([1.0, 0.9, 0.5])


def test_match_pairs_prefilter(ns):
    r_top = np.array([[100.0, 200.0, 300.0, 400.0, 500.0], [100.0, 200.0, nan, nan, nan], [1.0, 2.0, 3.0, 4.0, 5.0]])
    r_it = np.array([[1.0, 0.8, 0.6, 0.4, 0.2], [1.0, 0.5, nan, nan, nan], [1.0] * 5])
    r_prec = np.array([600.0, 600.004, nan])
    q_top = np.array([[100.005, 200.0, 300.0, 9.0, 8.0],     # 3 из 5 → с 0 (need 3), с 1 (need 2, full)
                      [100.0, 200.0, 7.0, 8.0, 9.0],         # 2 из 5 → только с 1
                      [100.0, 200.0, 300.0, 400.0, 500.0],   # прекурсор мимо
                      [100.0, nan, nan, nan, nan],           # 1 пик: need = 1, full
                      [1.0, 2.0, 3.0, 4.0, 5.0]])            # референс без прекурсора не участвует
    q_it = np.array([[1.0, 0.8, 0.6, 0.1, 0.05], [1.0, 0.5, 0.1, 0.1, 0.1], [1.0] * 5, [1.0, nan, nan, nan, nan],
                     [1.0] * 5])
    q_prec = np.array([600.009, 600.0, 600.02, 600.0, nan])
    for mp in (None, 1, 2):
        m = ns["match_pairs"](q_prec, q_top, q_it, r_prec, r_top, r_it, 0.01, 0.01, 3, max_pairs=mp)
        assert set(m) == set(ns["PAIR_FIELDS"])
        got = sorted(zip(m["qi"].tolist(), m["ri"].tolist(), m["overlap"].tolist(), m["need"].tolist(),
                         m["full"].tolist()))
        assert got == [(0, 0, 3, 3, False), (0, 1, 2, 2, True), (1, 1, 2, 2, True), (3, 0, 1, 1, True),
                       (3, 1, 1, 1, True)], (mp, got)
    i = [k for k, (a, b) in enumerate(zip(m["qi"], m["ri"])) if (a, b) == (0, 1)][0]
    assert m["d_prec"][i] == pytest.approx(600.009 - 600.004)
    # косинус: пики MSG [1, .5] против [1, .8] плюс непокрытые пики запроса .6, .1, .05
    assert m["int_cos"][i] == pytest.approx(1.4 / (np.sqrt(1.25) * np.sqrt(1 + 0.64 + 0.36 + 0.01 + 0.0025)))
    assert m["int_maxdiff"][i] == pytest.approx(0.6) and (m["nq"][i], m["nr"][i]) == (5, 2)
    # допуск пика: 0.012 > 0.01
    one = np.array([[100.012, nan, nan, nan, nan]])
    m = ns["match_pairs"](np.array([600.0]), one, np.array([[1.0, nan, nan, nan, nan]]), r_prec, r_top, r_it,
                          0.01, 0.01, 3)
    assert len(m["qi"]) == 0 and m["full"].dtype == bool and m["qi"].dtype == np.int64


def test_match_pairs_identity(ns):
    """Тождество: та же картина интенсивностей против тех же пиков с другими интенсивностями (та же структура)."""
    r_top, r_it = np.array([[100.0, 200.0, 300.0, 400.0, 500.0]]), np.array([[1.0, 0.8, 0.6, 0.4, 0.2]])
    tiny = [10.0, 20.0, 30.0, 40.0, 50.0]
    q_top = np.array([[100.0, 200.0, 300.0, 400.0, 500.0] + tiny,          # 0 тот же спектр + мелкие пики
                      [100.0, 200.0, 300.0, 400.0, 600.0, 500.0] + tiny[:4],  # 1 5-й и 6-й места переставлены
                      [500.0, 400.0, 300.0, 200.0, 100.0] + [nan] * 5,     # 2 те же пики, другие интенсивности
                      [100.0, 200.0, 300.0, 400.0, 700.0] + tiny])         # 3 нашлись 4 из 5 — не full
    q_it = np.array([[1.0, 0.8, 0.6, 0.4, 0.2] + [0.01] * 5, [1.0, 0.8, 0.6, 0.4, 0.21, 0.2] + [0.01] * 4,
                     [1.0, 0.8, 0.6, 0.4, 0.2] + [nan] * 5, [1.0, 0.8, 0.6, 0.4, 0.2] + [0.01] * 5])
    m = ns["match_pairs"](np.full(4, 600.0), q_top, q_it, np.array([600.0]), r_top, r_it)
    assert m["qi"].tolist() == [0, 1, 2, 3] and m["full"].tolist() == [True, True, True, False]
    assert m["overlap"].tolist() == [5, 5, 5, 4] and m["nq"].tolist() == [10, 10, 5, 10]
    cos, diff = m["int_cos"], m["int_maxdiff"]
    assert cos[0] == pytest.approx(1.0) and diff[0] == pytest.approx(0.0)
    assert cos[1] == pytest.approx(np.sqrt(2.2) / np.sqrt(2.2 + 0.21 ** 2)) and cos[1] >= ns["INT_COS_MIN"]
    assert cos[2] == pytest.approx(1.4 / 2.2) and cos[2] < ns["INT_COS_MIN"] and diff[2] == pytest.approx(0.8)


def test_prec_tolerance_and_instr_family(ns):
    assert list(ns["prec_tolerance"]([96.0, 288.1, 1000.0])) == pytest.approx([0.01, 0.01, 0.02])
    fam = ns["instr_family"]
    cases = {"timsTOF": "timstof", "Orbitrap": "orbitrap", "LC-ESI-QFT": "orbitrap", "LC-ESI-ITFT": "orbitrap",
             "Q Exactive Plus": "orbitrap", "QTOF": "qtof", "LC-ESI-QTOF": "qtof", "ESI-TOF": "qtof",
             "LC-ESI-QQ": "qqq", "QqQ": "qqq", "LC-ESI-IT": "iontrap", "LTQ": "iontrap", "QTRAP": "iontrap",
             None: "unknown", "": "unknown", "Other": "unknown"}
    assert {k: fam(k) for k in cases} == cases


# ---------- S0b ----------

@pytest.mark.parametrize("batch_rows", [3, 4, 100])
def test_scan_train(ns, tmp_path, batch_rows):
    train = pm.write_train(tmp_path / "train.parquet", pm.fake_train_rows(), row_group=4)
    rows, st = ns["scan_train"](train, msg_spectra(ns, tmp_path), chem, 1, batch_rows=batch_rows)
    assert list(rows.columns) == SPEC_COLUMNS
    assert pm.spec_matches(rows) == pm.FAKE_TRAIN_MATCHES
    assert list(rows["row_id"]) == sorted(pm.FAKE_TRAIN_MATCHES) and rows["row_id"].dtype == np.int64
    r = rows.set_index("row_id")
    assert r.loc[1, "key"] == KA and r.loc[5, "key"] == KP and r.loc[9, "key"] == KAC
    assert r.loc[5, "ingest_lib"] == "MassBank" and r.loc[9, "need"] == 2 and r.loc[7, "need"] == 3
    assert r.loc[1, "d_prec"] == pytest.approx(0.0004, abs=1e-5)
    assert r.loc[1, "int_cos"] == pytest.approx(1.0) and r.loc[1, "n_full"] == 1 and r.loc[1, "full"]
    assert r.loc[1, "instr_family"] == "orbitrap" and r.loc[1, "instr_msg"] == "Orbitrap"
    assert (r.loc[1, "ce_row"], r.loc[1, "ce_ev_row"], r.loc[1, "ce_msg"]) == ("30 eV", 30.0, "30.0")
    assert (r.loc[1, "adduct_row"], r.loc[1, "adduct_msg"]) == ("[M+H]+", "[M+H]+")
    assert not r.loc[7, "full"] and r.loc[7, "best_overlap"] == 3            # 3 из 5 — кандидат, не тождество
    assert r.loc[10, "full"] and r.loc[10, "int_cos"] < 0.95                 # те же пики, другие интенсивности
    assert pd.isna(r.loc[9, "instr_row"]) and r.loc[9, "instr_family"] == "unknown" and r.loc[9, "in_spec"]
    assert r.loc[11, "int_cos"] == pytest.approx(1.0) and r.loc[11, "instr_family"] == "timstof"   # вето
    assert r.loc[11, "ce_ev_row"] == pytest.approx(40.0)
    assert r.loc[12, "int_cos"] == pytest.approx(1.0) and r.loc[12, "instr_family"] == "qqq"
    assert r.loc[13, "int_cos"] == pytest.approx(1.0) and r.loc[13, "in_spec"]       # ион прекурсора не мешает
    assert st["rows_scanned"] == 14 and st["pairs_spectral"] == 17 and st["pairs_same_key"] == 13
    assert st["rows_candidates"] == 8 and st["rows_in_spec"] == 4
    assert st["rows_identity_vetoed"] == {"instr": 2, "lib": 1}
    assert st["rows_near_miss_prec"] == 1 and st["abs_d_prec_near_miss"]["max"] == pytest.approx(0.03)
    assert st["by_lib"]["MoNA"] == {"rows": 4, "candidates": 1, "in_spec": 1, "near_miss_prec": 1}
    assert st["by_lib"]["enveda-180"] == {"rows": 2, "candidates": 1, "in_spec": 0, "near_miss_prec": 0}
    assert st["by_lib"]["GNPS"] == {"rows": 5, "candidates": 3, "in_spec": 1, "near_miss_prec": 0}
    assert st["in_spec_by_family"] == {"orbitrap": 1, "qtof": 2, "unknown": 1}
    assert st["params"]["int_cos_min"] == 0.95 and st["params"]["prec_ppm"] == 20.0 and st["params"]["prec_gap"] == 0.5
    assert st["train_optional_columns"] == ["instr", "adduct", "ce", "ce_ev"]


def test_scan_train_without_meta_columns(ns, tmp_path):
    """Нет instrument_type и прочих — прибор неизвестен и не вето; enveda-* отсекается по библиотеке."""
    train = pm.write_train(tmp_path / "train.parquet", pm.fake_train_rows(), meta_columns=False)
    rows, st = ns["scan_train"](train, msg_spectra(ns, tmp_path), chem, 1)
    got = pm.spec_matches(rows)
    assert got == {**pm.FAKE_TRAIN_MATCHES, 12: ("MassSpecGymID0000006", 2, 1, True)}
    assert set(rows["instr_family"]) == {"unknown"} and rows["ce_ev_row"].isna().all()
    assert st["train_optional_columns"] == [] and st["rows_identity_vetoed"] == {"instr": 0, "lib": 1}


def test_scan_train_no_matches(ns, tmp_path):
    rows_in = [r for i, r in enumerate(pm.fake_train_rows()) if i not in pm.FAKE_TRAIN_MATCHES]
    train = pm.write_train(tmp_path / "train.parquet", rows_in)
    rows, st = ns["scan_train"](train, msg_spectra(ns, tmp_path), chem, 1)
    assert len(rows) == 0 and list(rows.columns) == SPEC_COLUMNS
    assert st["rows_candidates"] == 0 and st["rows_in_spec"] == 0 and st["rows_near_miss_prec"] == 1


# ---------- кернел целиком ----------

def test_main_end_to_end(ns, tmp_path, keep_path):
    fake = pm.make_fake_inputs(tmp_path)
    ns["BATCH_ROWS"] = 3
    cfg = pm.kernel_config(spec=True, jobs=1)
    res = ns["main"](fake["input"], fake["work"], fake["out"], fake["sources"], cfg)
    assert res["verdict"] == "OK" and res["stage"] == "done", res
    out = pathlib.Path(fake["out"])
    for name in ("msg_keys.parquet", "msg_spectra.parquet", "msg_spec_rows.parquet"):
        assert (out / name).exists() and (out / "art" / "external" / name).exists()
    saved = json.loads((out / "result.json").read_text())
    assert saved["verdict"] == "OK" and saved["sources"]["v1"]["url"].endswith("MassSpecGym.tsv")
    assert saved["primary"] == "v1" and saved["keys"]["primary"] == "v1" and saved["overrides"] == []
    assert saved["key_check"]["ok"] and saved["spec"]["rows_candidates"] == len(pm.FAKE_TRAIN_MATCHES)
    assert saved["spec"]["rows_in_spec"] == sum(v[3] for v in pm.FAKE_TRAIN_MATCHES.values())
    files = res["code"]["files"]
    assert not files["_official_metric.py"]["same"] and files["metric.py"]["same"] and files["chem.py"]["same"]
    code = pathlib.Path(fake["work"]) / "code" / "casmi"
    assert (code / "io.py").is_symlink() and not (code / "_official_metric.py").is_symlink()
    assert (code / "_official_metric.py").read_text() == ns["METRIC_SRC"]["_official_metric.py"]
    keys = pd.read_parquet(out / "msg_keys.parquet")
    assert set(keys["key"]) == {KA, KP, KAC, KE} and {"key", "n_spectra"} <= set(keys.columns)
    assert {"collision_energy", "it1", "it5"} <= set(pd.read_parquet(out / "msg_spectra.parquet").columns)


def test_main_partial_and_fail(ns, tmp_path, keep_path):
    fake = pm.make_fake_inputs(tmp_path)
    broken = fake["sources"]["v1"][:1]
    res = ns["main"](fake["input"], fake["work"], fake["out"], {"v1": fake["sources"]["v1"], "v15": broken},
                     pm.kernel_config(jobs=1))
    assert res["verdict"] == "PARTIAL" and res["partial"] == ["v15"] and "spec" not in res   # v1.5 не скачался
    assert set(pd.read_parquet(pathlib.Path(fake["out"]) / "msg_keys.parquet")["key"]) == {KA, KP, KAC}
    # S0b без train.parquet — PARTIAL, ключи всё равно записаны
    for p in pathlib.Path(fake["input"]).rglob("train.parquet"):
        p.unlink()
    res = ns["main"](fake["input"], fake["work"], fake["out"], fake["sources"], pm.kernel_config(spec=True, jobs=1))
    assert res["verdict"] == "PARTIAL" and res["partial"] == ["spec"] and "train.parquet" in res["spec_error"]
    # v1 не скачался, v1.5 есть — FAIL, v1.5 даже не качается (n_spectra, фолды и S0b — только по v1)
    res = ns["main"](fake["input"], fake["work"], fake["out"], {"v1": broken, "v15": fake["sources"]["v15"]},
                     pm.kernel_config(jobs=1))
    assert res["verdict"] == "FAIL" and "основной источник v1" in res["error"] and list(res["sources"]) == ["v1"]
    assert res["stage"] == "source v1"
    # ключи не сошлись — FAIL до скачивания
    ns["KEY_CASES"] = {"CCO": "WRONGWRONGWRON"}
    res = ns["main"](fake["input"], fake["work"], fake["out"], fake["sources"], pm.kernel_config(jobs=1))
    assert res["verdict"] == "FAIL" and res["sources"] == {} and not res["key_check"]["ok"]
    assert json.loads((pathlib.Path(fake["out"]) / "result.json").read_text())["verdict"] == "FAIL"


def test_main_without_code_dataset(ns, tmp_path, keep_path):
    fake = pm.make_fake_inputs(tmp_path, with_package=False)
    res = ns["main"](fake["input"], fake["work"], fake["out"], fake["sources"], pm.kernel_config(v15=False, jobs=1))
    assert res["verdict"] == "OK" and res["code"]["package"] is None
    code = pathlib.Path(fake["work"]) / "code" / "casmi"
    assert sorted(p.name for p in code.iterdir()) == sorted(["__init__.py", *pm.METRIC_FILES])


def test_rendered_run_subprocess(tmp_path):
    """run.py как на Kaggle: отдельный `python -I`, casmi только из WORK/code (встроенная метрика поверх устаревшей
    копии casmi-code), ключи в spawn-пуле из 2 процессов, S0b, код выхода 0."""
    proc, res, fake = pm.run_rendered(tmp_path, pm.kernel_config(spec=True, jobs=2))
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert res["verdict"] == "OK" and "MSGKEYS VERDICT: OK" in proc.stdout
    code = str(pathlib.Path(fake["work"]) / "code")
    assert res["code"]["metric_file"].startswith(code) and res["code"]["chem_file"].startswith(code)
    assert not res["code"]["files"]["_official_metric.py"]["same"] and res["key_check"]["ok"]
    assert res["keys"]["key_pool"] == "process x2" and res["spec"]["key_pool"] == "process x2"
    assert set(res["overrides"]) == {"SOURCES", "MIN_ROWS", "TRIES", "BATCH_ROWS", "KEY_CHUNK"}
    assert pm.spec_matches(pd.read_parquet(pathlib.Path(fake["out"]) / "msg_spec_rows.parquet")) == \
        pm.FAKE_TRAIN_MATCHES


def test_rendered_run_fail_exit_code(tmp_path):
    proc, res, _ = pm.run_rendered(tmp_path, pm.kernel_config(jobs=1), cases={"CCO": "WRONGWRONGWRON"})
    assert proc.returncode == 1 and res["verdict"] == "FAIL" and "MSGKEYS VERDICT: FAIL" in proc.stdout


def test_make_fake_inputs_relative_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = pm.make_fake_inputs(pathlib.Path("rel"))
    assert all(u.startswith("file:///") for v in fake["sources"].values() for _, u in v)
    assert pathlib.Path(fake["input"]).is_absolute()


# ---------- сборка кернела ----------

def test_builder_cli(tmp_path, monkeypatch, capsys):
    k, d = tmp_path / "k", tmp_path / "d"
    monkeypatch.setattr(sys, "argv", ["x", "--user", "u", "--out", str(k), "--dataset-out", str(d)])
    pm.main()
    meta = json.loads((k / "kernel-metadata.json").read_text())
    assert meta["id"] == "u/casmi-msgkeys" and meta["code_file"] == "run.py" and meta["kernel_type"] == "script"
    assert meta["enable_internet"] is True and meta["enable_gpu"] is False
    assert meta["docker_image"] == prepare_kaggle_train.IMAGE
    assert meta["dataset_sources"] == ["u/casmi-code", "u/rdkit-wheel"] and meta["competition_sources"] == []
    run = (k / "run.py").read_text()
    ns = {"__name__": "msgkeys_check"}
    exec(compile(run, "run.py", "exec"), ns)
    assert ns["CFG"]["spec"] is False and ns["CFG"]["sources"] == ["v1", "v15"] and ns["CFG"]["jobs"] == 4
    assert ns["KEY_CASES"] == pm.key_cases() and ns["OVERRIDES"] == {}
    assert all(u.startswith("https://huggingface.co/") for v in ns["SOURCES"].values() for _, u in v)
    assert ns["MIN_ROWS"] == 230000 and set(ns["EXPECTED_SHA256"]) == {"MassSpecGym.tsv", "MassSpecGym1.5.tsv",
                                                                         "MassSpecGym.mgf", "MassSpecGym1.5.mgf"}
    assert json.loads((d / "dataset-metadata.json").read_text())["id"] == "u/casmi-msg-keys"
    assert "msgkeys_output" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["x", "--user", "u", "--out", str(k), "--dataset-out", str(d), "--spec",
                                      "--no-v15", "--code-slug", "casmi-train-code", "--jobs", "2"])
    pm.main()
    meta = json.loads((k / "kernel-metadata.json").read_text())
    assert meta["competition_sources"] == [pm.COMPETITION] and meta["dataset_sources"][0] == "u/casmi-train-code"
    ns = {"__name__": "msgkeys_check"}
    exec(compile((k / "run.py").read_text(), "run.py", "exec"), ns)
    assert ns["CFG"] == {**ns["CFG"], "spec": True, "sources": ["v1"], "jobs": 2, "code_slug": "casmi-train-code"}
