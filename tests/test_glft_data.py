"""Трек B, G2 (casmi.glft.data, scripts/glft_prep.py): перевод строк train в элементы дообучения (CE / аддукт / прибор
по правилам раннера GL, таргет ms-pred, сдвиг массы электрона ровно один раз), исключения по ключу и формуле
(таутомерный дубль, предохранитель уровня структур), отбор B, бенч V2 и выравнивание меток — на крошечном
синтетическом train.parquet во временной папке."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import glft_prep  # noqa: E402

from casmi import validation  # noqa: E402
from casmi.adducts import ELECTRON  # noqa: E402
from casmi.glft import data as gd  # noqa: E402


# ---------------- правила строки ----------------

def test_ce_instrument_adduct_rules():
    assert gd.spectrum_ce([20.0], "20", "eV") == 20.0
    assert gd.spectrum_ce([30.0], "30% (nominal)", "NCE") == 30.0
    assert gd.spectrum_ce([1.0], "35, 45 NCE", "NCE") == 40.0            # NCE — числа из orig, не ce_ev
    assert np.isnan(gd.spectrum_ce([], None, "eV")) and np.isnan(gd.spectrum_ce(None, "x", "NCE"))
    assert gd.spectrum_ce(np.array([20.0, 40.0, 60.0]), "20,40,60", "eV") == 40.0
    assert gd.ce_bucket(22.4) == 20.0 and gd.ce_bucket(22.6) == 25.0 and gd.ce_bucket(1.0) == 5.0
    assert np.isnan(gd.ce_bucket(float("nan")))
    assert gd.is_summed([20.0, 40.0, 60.0], "20,40,60") and gd.is_summed([40.0], "20,40,60")
    assert not gd.is_summed([40.0], "40")
    assert gd.instr_token("timsTOF") == "QTOF" and gd.instr_token("Orbitrap Exploris") == "Orbitrap"
    assert gd.instr_token("LC-ESI-QFT") == "Orbitrap" and gd.instr_token(None) == "QTOF"
    assert gd.instr_family("LC-ESI-QTOF") == 2 and gd.instr_family("LC-ESI-ITFT") == 1
    assert gd.instr_family("ion trap") == 3 and gd.instr_family("QqQ") == 4
    assert gd.is_positive("positive") and not gd.is_positive("negative")


def test_target_peaks_msp_rules_and_electron_shift():
    mz = [50.0, 60.0, 70.0, 80.0, 200.5, 300.0]
    it = [100.0, 25.0, 0.0, 1e-8, 4.0, 50.0]
    m, i = gd.target_peaks(mz, it, prec=200.0, top_k=3)
    # m/z ≤ прекурсор + 1 (300 — нет), интенсивность > 0 (70 — нет), корень от доли максимума, топ-3, > 0.001
    assert m.tolist() == [50.0, 60.0, 200.5] and i.dtype == np.float32
    assert np.allclose(i, [1.0, 0.5, 0.2])
    m2, _ = gd.target_peaks(mz, it, prec=200.0, top_k=10)
    assert 80.0 not in m2.tolist()                                     # sqrt(1e-10) < 0.001
    ms, _ = gd.target_peaks(mz, it, prec=200.0, top_k=3, e_shift=True)
    assert np.allclose(ms, np.array([50.0, 60.0, 200.5]) - ELECTRON)
    assert gd.target_peaks([], [], 100.0)[0].shape == (0,)


def test_exclusion_mask_and_valve():
    keys = np.array(["K1", "K2", "K3", "K4", "K5"], object)
    forms = np.array(["C4H10O", "C4H10O", "C2H6O", "C3H8O", "C3H8O"], object)
    m = gd.exclusion_mask(keys, forms, {"K1"}, {"C4H10O"})
    assert m.tolist() == [True, True, False, False, False]
    assert gd.exclusion_mask(keys, forms, {"K1"}, set(), {"K4"}).tolist() == [True, False, False, True, False]
    src = np.array(["A", "A", "A", "B", "B"])
    v1 = {"keys": {"K1"}, "forms": {"C4H10O"}, "cand_keys": {"K2"}}
    mask, rep = gd.apply_exclusions(keys, forms, src, v1, [{"name": "pseudo", "keys": set(), "forms": {"C3H8O"}}],
                                    max_share=0.9)
    assert rep["v1"]["level"] == "formula" and mask.tolist() == [True, True, False, True, True]
    # предохранитель: по формуле снимается 2/3 A > 0.5 → уровень структур (ответы + кандидаты блоков)
    mask, rep = gd.apply_exclusions(keys, forms, src, v1, [], max_share=0.5)
    assert rep["v1"]["level"] == "structure" and mask.tolist() == [True, True, False, False, False]
    with pytest.raises(AssertionError, match="утечка v1"):
        gd.assert_disjoint(["K3", "K1"], ["C2H6O", "C4H10O"], [{"name": "v1", **v1}], "structure")
    with pytest.raises(AssertionError, match="формулы"):
        gd.assert_disjoint(["K3", "K9"], ["C2H6O", "C4H10O"], [{"name": "v1", **v1}], "formula")
    gd.assert_disjoint(["K3"], ["C2H6O"], [{"name": "v1", **v1}], "formula")


def test_select_v2_blocks_and_labels():
    structs = pd.DataFrame({"key": ["A1", "A2", "B1", "X1", "E1", "A3"], "smiles": ["a1", "a2", "b1", "x1", "e1", "a3"],
                            "form": ["F1", "F2", "F4", "F3", "F1", "F1"], "a_ok": [True, True, False, False, True, True],
                            "b_ok": [False, False, True, False, False, False],
                            "coconut": [False, False, True, True, False, False],
                            "msg": ["OUT", "OUT", "OUT", "IN", "OUT", "OUT"],
                            "npx": [False, False, False, True, False, False]})
    pool = pd.DataFrame({"key": ["A1", "A2", "B1", "X1", "E1", "A3", "P1", "P2", "P3", "P4"],
                         "smiles": ["a1", "a2", "b1", "x1", "e1", "a3", "p1", "p2", "p3", "p4"],
                         "form": ["F1", "F2", "F4", "F3", "F1", "F1", "F1", "F3", "F9", "F4"]})
    c, a = gd.select_v2(structs, pool, {"V2-A": 5, "V2-B": 5}, exclude={"E1"}, seed=0, max_iso=2)
    # A2: формула F2 без изомеров в пуле — не берётся; E1 — исключён; X1 — V2-X (npx), изомер P2;
    # A1 и A3 — одна формула F1: в V2 только одна из них
    assert set(a.loc[a["split"] == "V2-X", "key"]) == {"X1"} and set(a.loc[a["split"] == "V2-B", "key"]) == {"B1"}
    va = set(a.loc[a["split"] == "V2-A", "key"])
    assert len(va) == 1 and va <= {"A1", "A3"}
    assert not a[a["split"] != "V2-X"].duplicated("form").any()
    for m, g in c.groupby("molecule_id"):
        ans = a.set_index("molecule_id").loc[m]
        assert (g["label"] == 1).sum() == 1 and g.loc[g["label"] == 1, "cand_key"].item() == ans["key"]
        assert set(pool.set_index("key").loc[g["cand_key"], "form"]) == {ans["form"]}      # блок одной формулы
        assert len(g) <= 3
    assert not c.duplicated(["molecule_id", "cand_smiles"]).any()
    # семья формулы F1 в train — 3 структуры (A1, E1, A3): при max_family 2 ответов V2-A нет
    _, a2 = gd.select_v2(structs, pool, {"V2-A": 5, "V2-B": 5}, exclude={"E1"}, seed=0, max_iso=2, max_family=2)
    assert "V2-A" not in set(a2["split"]) and set(a2.loc[a2["split"] == "V2-B", "key"]) == {"B1"}
    assert gd.total_ok({"removed_share": {"A": 0.3, "B": None}}, 0.35)
    assert not gd.total_ok({"removed_share": {"A": 0.3, "B": 0.4}}, 0.35)
    assert gd.formula_from_smiles("OCCCC") == "C4H10O" and gd.formula_from_smiles("xx") is None


# ---------------- сквозной прогон glft_prep items ----------------

STRUCTS = [  # (normalized_smiles, metric_key, formula, библиотека)
    ("CCCO", "KA1", "C3H8O", "enveda-180"), ("CC(C)O", "KA2", "C3H8O", "enveda-180"),
    ("CCCCO", "KA3", "C4H10O", "enveda-180"), ("CCOCC", "KA4", "C4H10O", "enveda-180"),
    ("CCCCCO", "KA5", "C5H12O", "enveda-180"), ("CCCCCCO", "KA6", "C6H14O", "enveda-180"),
    ("CCCCCCCO", "KA7", "C7H16O", "enveda-180"), ("OCC=O", "KT1", "C2H4O2", "enveda-180"),
    ("OC=CO", "KT1", "C2H4O2", "enveda-180"),                     # таутомерный дубль: другой SMILES, тот же ключ
    ("CCCCCCCCO", "KB1", "C8H18O", "gnps"), ("CCCCCCCCCO", "KB2", "C9H20O", "mona"),
    ("CC(C)CCO", "KB3", "C5H12O", "massbank"), ("CCCCCCCCCCO", "KB4", "C10H22O", "gnps"),
    ("OCCCCO", "KX1", "C4H10O2", "enveda-np-examples"),
]


def make_world(tmp: pathlib.Path, extra: tuple = (), eval_splits: tuple = ("enveda", "npx")):
    data, art = tmp / "data", tmp / "art"
    data.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    structs = list(STRUCTS) + list(extra)
    for smi, key, form, lib, *_ in structs:
        variants = [("[M+H]+", "positive", [20.0], "20", "eV"), ("[M+H]+", "positive", [40.0], "40", "eV"),
                    ("[M+H]+", "positive", [20.0, 40.0, 60.0], "20,40,60", "eV"),
                    ("[M+Na]+", "positive", [60.0], "60", "eV"), ("[M-H]-", "negative", [20.0], "20", "eV")]
        if lib != "enveda-180":
            variants = [("[M+H]+", "positive", [35.0], "35% (nominal)", "NCE")] * 6 + [
                ("[M+H]+", "positive", [10.0], "10", "eV")]
        for add, mode, ev, orig, units in variants:
            instr = "timsTOF" if lib.startswith("enveda") else ("Orbitrap" if lib == "gnps" else "LC-ESI-QTOF")
            mz = np.sort(rng.uniform(40, 150, 8)).tolist()
            rows.append({"ingest_lib": lib, "normalized_smiles": smi, "inchikey14": key, "molecular_formula": form,
                         "ionization_mode": mode, "instrument_type": instr, "adduct": add, "precursor_mz": 160.0,
                         "precursor_error_ppm": 1.0, "ms2_mzs": mz, "ms2_normalized_intensities": rng.random(8).tolist(),
                         "base_peak_intensity": 1.0, "collision_energy_ev": ev, "collision_energy_orig": orig,
                         "collision_energy_orig_units": units})
    tr = pd.DataFrame(rows)
    tr.loc[3, "precursor_error_ppm"] = 50.0                     # битая запись
    tr.to_parquet(data / "train.parquet", row_group_size=16, index=False)
    (art / "splits").mkdir(parents=True)
    st = pd.DataFrame({"normalized_smiles": [s[0] for s in structs], "metric_key": [s[1] for s in structs],
                       "inchikey14": [s[1] for s in structs]})
    st.to_parquet(art / "structures.parquet")
    rid = tr.index.to_numpy()
    for name, key in (("enveda", "KA3"), ("npx", "KX1")):     # ответ enveda — KA3 (C4H10O), npx — KX1
        sel = rid[(tr["metric_key"] if "metric_key" in tr else tr["inchikey14"]).to_numpy() == key]
        q = tr.loc[sel, ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_orig",
                         "ingest_lib", "ionization_mode", "instrument_type"]].assign(molecule_id=f"{name}_00000",
                                                                                     metric_key=key)
        q.index.name = "row_id"
        validation.Split(name, q, {f"{name}_00000": tr.loc[sel[0], "normalized_smiles"]}).save(art / "splits")
    (art / "external").mkdir()
    pd.DataFrame({"key": ["KB2"]}).to_parquet(art / "external" / "msg_keys.parquet")
    pd.DataFrame({"metric_key": ["KC1", "KB1", "KC2"], "smiles": ["CCC(C)CCCCO", "CCCCCCCCO", "OCC(O)CC"],
                  "formula": ["C8H18O", "C8H18O", "C4H10O2"]}).to_parquet(art / "external" / "coconut.parquet")
    (art / "bc" / "bc1").mkdir(parents=True)
    cands = ["CCCCO", "CCOCC"] + [x[4] for x in extra if len(x) > 4]
    pd.DataFrame({"molecule_id": ["enveda_00000"] * len(cands), "cand_smiles": cands, "set": "valid"}).to_parquet(
        art / "bc" / "bc1" / "gl_cands.parquet")
    (art / "bc" / "bc1" / "meta.json").write_text(json.dumps(
        {"eval_sets": [{"split": sp, "mode": "c"} for sp in eval_splits]}))
    pseudo = tmp / "answers.csv"
    pd.DataFrame({"molecule_id": ["p1", "p2"], "smiles": ["CCCCCCO", "x"], "metric_key": ["KA6", None],
                  "formula": ["C6H14O", None]}).to_csv(pseudo, index=False)
    return data, art, pseudo, tr


def test_glft_prep_items_end_to_end(tmp_path, monkeypatch):
    data, art, pseudo, tr = make_world(tmp_path)
    monkeypatch.setenv("CASMI_DATA", str(data))
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    out = tmp_path / "out"
    man = glft_prep.main(["items", "--out", str(out), "--pseudo", str(pseudo), "--v2-a", "2", "--v2-b", "2",
                          "--shards", "2", "--b-per-key", "2", "--max-excl-share", "0.9", "--b-in-msg-share", "0.5",
                          "--max-total-excl", "0.95", "--jobs", "1"])
    items = pd.concat([pd.read_parquet(out / f) for f in man["items"]["files"]], ignore_index=True)
    keys = set(items["key"])
    # исключения: ответ enveda KA3 и его изомер по формуле KA4 (C4H10O), ответ псевдотеста KA6 (C6H14O), npx KX1
    # (библиотека не A/B и ответ), ответы V2 и их формулы; таутомерный дубль KT1 — один ключ на оба SMILES
    assert not keys & {"KA3", "KA4", "KA6", "KX1"}
    v2a = pd.read_parquet(out / "v2_answers.parquet")
    v2forms = set(v2a["form"])
    assert not set(items["form"]) & (v2forms | {"C4H10O", "C6H14O"})
    assert man["exclusions"]["v1"]["level"] == "formula"
    # правила строки: только [M+H]+ / [M+Na]+ положительные, без суммарных и без NaN CE, B — Orbitrap / QTOF;
    # битая запись (ppm 50) отброшена
    assert set(items["adduct"]) <= {"[M+H]+", "[M+Na]+"} and 3 not in set(items["row_id"])
    assert set(items.loc[items["src"] == "A", "ce"]) <= {20.0, 40.0, 60.0}
    assert set(items.loc[items["src"] == "B", "ce"]) <= {35.0, 10.0}
    assert set(items.loc[items["src"] == "A", "instr"]) == {"QTOF"}
    assert set(items.loc[items["lib"] == "gnps", "instr"]) <= {"Orbitrap"}
    assert not items["row_id"].isin(tr.index[tr["collision_energy_orig"] == "20,40,60"]).any()
    # B: ≤ 2 строк на структуру; доля MSG (KB2 — IN) ограничена
    assert items[items["src"] == "B"].groupby("key").size().max() <= 2
    # сдвиг массы электрона ровно один раз у A, у B — нет: сверка с таргетом из исходной строки
    for _, r in items.sample(min(len(items), 10), random_state=0).iterrows():
        src = tr.loc[r["row_id"]]
        m, i = gd.target_peaks(src["ms2_mzs"], src["ms2_normalized_intensities"], src["precursor_mz"],
                               e_shift=r["src"] == "A")
        assert np.allclose(r["mz"], m) and np.allclose(r["it"], i)
        assert bool(r["e_shift"]) == (r["src"] == "A")
        assert r["prec"] == pytest.approx(src["precursor_mz"] - (ELECTRON if r["src"] == "A" else 0.0))
    # val — по ключу (все элементы структуры в одном наборе), шарды — по ключу
    assert (items.groupby("key")["val"].nunique() == 1).all() and (items.groupby("key")["shard"].nunique() == 1).all()
    # V2: пары и ответы согласованы, у каждой молекулы спектры запроса
    v2c = pd.read_parquet(out / "v2_cands.parquet")
    v2q = pd.read_parquet(out / "v2_queries.parquet")
    assert set(v2c["molecule_id"]) == set(v2a["molecule_id"]) == set(v2q["molecule_id"])
    lab = v2c[v2c["label"] == 1].set_index("molecule_id")["cand_key"]
    assert (lab.reindex(v2a["molecule_id"]).to_numpy() == v2a["key"].to_numpy()).all()
    assert set(v2c["set"]) == {"valid"} and set(v2q["adduct"]) == {"[M+H]+"}
    assert "V2-X" in set(v2a["split"])                              # npx KX1 + изомер из COCONUT (KC2)
    m = json.loads((out / "manifest.json").read_text())
    assert m["items"]["n"] == len(items) and m["keys_sha"]["v1"]
    # отложенные библиотеки (семья gnps): строк gnps в обучении нет, V2-B — только из них (KB1, запросы gnps)
    assert m["v2b_holdout_libs"] == sorted(gd.B_HOLDOUT_LIBS) and m["b_rows_holdout"] > 0
    assert "gnps" not in set(items["lib"]) and {"mona", "massbank"} & set(items["lib"])
    vb = v2a[v2a["split"] == "V2-B"]
    assert set(vb["key"]) == {"KB1"}
    assert set(v2q.loc[v2q["molecule_id"].isin(set(vb["molecule_id"])), "ingest_lib"]) == {"gnps"}
    assert m["v1_required"] == ["enveda", "npx"] and m["v1_cand_keys"]["coverage"] == 1.0
    assert not v2a[v2a["split"] != "V2-X"].duplicated("form").any()
    # без отложенных библиотек gnps снова в B; общая доля исключений выше порога — ошибка (V2 не уменьшить ниже
    # --v2-min)
    man2 = glft_prep.main(["items", "--out", str(tmp_path / "o2"), "--v2-a", "0", "--v2-b", "0", "--shards", "1",
                           "--max-excl-share", "0.9", "--v2b-holdout-libs", "none", "--jobs", "1"])
    it2 = pd.read_parquet(tmp_path / "o2" / man2["items"]["files"][0])
    assert "gnps" in set(it2["lib"]) and man2["v2b_holdout_libs"] == []
    with pytest.raises(SystemExit, match="max-total-excl"):
        glft_prep.main(["items", "--out", str(tmp_path / "o3"), "--v2-a", "2", "--v2-b", "2", "--shards", "1",
                        "--max-excl-share", "0.9", "--max-total-excl", "0.01", "--jobs", "1"])
    with pytest.raises(ValueError, match="отложенных библиотек"):
        glft_prep.main(["items", "--out", str(tmp_path / "o4"), "--v2b-holdout-libs", "nosuchlib", "--jobs", "1"])


def test_glft_prep_valve_structure_level(tmp_path, monkeypatch):
    from casmi import metric
    # структура mona с настоящим ключом метрики; в кандидатах блоков V1 она записана другим SMILES (не как в train):
    # ключ кандидата — через RDKit, и на уровне структур она исключается
    real = "CCCCCCCCCCCO"
    extra = (("CCCCCCCCCCCO", metric.metric_ik14(real), "C11H24O", "mona", "OCCCCCCCCCCC"),)
    data, art, pseudo, tr = make_world(tmp_path, extra=extra)
    monkeypatch.setenv("CASMI_DATA", str(data))
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    out = tmp_path / "out"
    man = glft_prep.main(["items", "--out", str(out), "--v2-a", "0", "--v2-b", "0", "--shards", "1",
                          "--max-excl-share", "0.01", "--max-total-excl", "0.95", "--jobs", "1"])
    assert man["exclusions"]["v1"]["level"] == "structure"
    assert man["v1_cand_keys"]["rdkit"] == 1 and man["v1_cand_keys"]["coverage"] == 1.0
    items = pd.read_parquet(out / man["items"]["files"][0])
    # уровень структур: ответ KA3 и кандидат блока KA4 (gl_cands) убраны, прочие C4H10O не было — сверка по ключам
    assert not set(items["key"]) & {"KA3", "KA4", "KX1", extra[0][1]}
    assert "KA1" in set(items["key"])


def test_glft_prep_v1_required_splits(tmp_path, monkeypatch):
    # сплит nph есть в наборах оценки bc (meta.json), но не подключён — исключение было бы неполным: ошибка
    data, art, pseudo, tr = make_world(tmp_path, eval_splits=("enveda", "npx", "nph"))
    monkeypatch.setenv("CASMI_DATA", str(data))
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    with pytest.raises(FileNotFoundError, match="nph"):
        glft_prep.main(["items", "--out", str(tmp_path / "o"), "--v2-a", "0", "--v2-b", "0", "--jobs", "1"])
    assert glft_prep.v1_required(art, "bc1", ["npx"]) == ["npx"]
    (art / "bc" / "bc1" / "meta.json").unlink()
    assert glft_prep.v1_required(art, "bc1", None) == sorted(gd.V1_SPLITS)


def test_glft_prep_v1_formula_from_answer_smiles(tmp_path, monkeypatch):
    # ответ сплита zz без строк train: формула — по SMILES ответа; SMILES не разбирается — ошибка (исключение неполное)
    data, art, pseudo, tr = make_world(tmp_path)
    monkeypatch.setenv("CASMI_DATA", str(data))
    monkeypatch.setenv("CASMI_ARTIFACTS", str(art))
    q = pd.DataFrame({"molecule_id": ["zz_00000"], "metric_key": ["KZ1"], "adduct": ["[M+H]+"]},
                     index=pd.Index([10 ** 6], name="row_id"))
    validation.Split("zz", q, {"zz_00000": "CCCCCCCCCCCCO"}).save(art / "splits")
    man = glft_prep.main(["items", "--out", str(tmp_path / "o"), "--v2-a", "0", "--v2-b", "0", "--shards", "1",
                          "--max-total-excl", "0.95", "--jobs", "1"])
    assert man["v1_forms_from_smiles"] == 1 and "zz" in man["v1_splits"]
    validation.Split("zz", q, {"zz_00000": "not-a-smiles"}).save(art / "splits")
    with pytest.raises(ValueError, match="нет формулы"):
        glft_prep.main(["items", "--out", str(tmp_path / "o2"), "--v2-a", "0", "--v2-b", "0", "--jobs", "1"])
