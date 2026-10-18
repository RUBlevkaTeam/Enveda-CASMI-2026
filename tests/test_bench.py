"""BM1 (scripts/build_bench.py, scripts/prepare_kaggle_bench.py): синтетический мир — классы и очередь отбора, страты
аддуктов, исключение солей и общих id, ключ v14 (стерео-енон: ключ структур ≠ v14), метрическая идентичность (таутомер
в пулах: маски, флаги COCONUT/bio — кето/енол), маска v2, раунды снятия (ids / mask / starved), списки удаления
(варианты ключа метрики, метрическая идентичность — енол в train, ключ Engine 1 — соль, сырой IK14 = K, by_lib,
«голодный» класс 1), маски c2b/c3 (IK14 COCONUT, связь train_sid пула v2, сверка записанной маски с пулами), оценка
и сдвиг на массу электрона (только положительные строки np-examples), копия схемы test.parquet, проверка PubChem
(изомер, заряженная формула, енол), страт enveda, детерминизм, проверки контракта, run.py кернела отдельным
процессом."""
from __future__ import annotations

import json
import os
import pathlib
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import build_bench as bb  # noqa: E402
import prepare_kaggle_bench as pkb  # noqa: E402

from casmi import metric  # noqa: E402
from casmi.adducts import ELECTRON, PROTON, formula_mass  # noqa: E402

NPX, GNPS, MB, MONA, E180 = "enveda-np-examples", "gnps", "massbank", "mona", "enveda-180"
CAF = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"       # кофеин: npx вне MSG и COCONUT, есть в PubChem → 2b
TBR = "Cn1cnc2c1c(=O)[nH]c(=O)n2C"       # теобромин: pcl, есть в PubChem и lit → 2b
PXA = "Cn1cnc2c1c(=O)n(C)c(=O)[nH]2"     # параксантин: pcl, в PubChem только изомер (теобромин) → класс 3
PXA_T = "Cn1cnc2c1c(=O)n(C)c(O)n2"       # таутомер PXA: в coco_meta, пуле v2 (COCONUT) и lit под чужими ключами
THEO = "Cn1c(=O)c2[nH]cnc2n(C)c1=O"      # теофиллин: изомер-приманка в coco_meta (не та структура)
ACAC = "CC(=O)CC(C)=O"                   # ацетилацетон: pcl, есть в PubChem; в bio только енол → класс 2 (маска v2)
ACAC_E = "CC(O)=CC(C)=O"                 # енол: InChIKey14 другой, ключ метрики тот же
ENOS = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"  # енон со стереоцентром: ключ структур (до v14) ≠ v14 → класс 3
ENO = "C=C(C)C1CCC2CCC(=O)C=C2C1"        # тот же енон без стерео — в пуле v2 (COCONUT) под ключом KENOV2
NIC_HCL = "CN1CCC[C@H]1c1cccnc1.Cl"      # соль: ответ из двух фрагментов — не кандидат


def rd():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")                  # SMILES-заглушки мира ('sA1') не разбираются — так и задумано
    return Chem, CalcMolFormula


def ik(smi):
    return rd()[0].MolToInchiKey(rd()[0].MolFromSmiles(smi))[:14]


def form(smi):
    return rd()[1](rd()[0].MolFromSmiles(smi))


def structures_spec():
    """ключ → (источник сплита | None, [(SMILES, IK14)], формула, строки [(библиотека, аддукт, вариант)])."""
    return {
        "KA1": ("npx", [("sA1", "IKA1")], "C10H12O3", [(NPX, "[M+H]+", 0), (NPX, "[M-H]-", 0), (NPX, "[M-H2O+H]+", 0),
                                                       (GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KA2": ("npx", [("sA2", "IKA2")], "C11H14O3", [(NPX, "[M+Na]+", 0), (MB, "[M+H]+", 0)]),
        "KA3": ("npx", [("sA3", "IKA3")], "C12H16O3", [(NPX, "[M-H]-", 0), (MONA, "[M-H]-", 0)]),
        "KA4": ("npx", [("sA4", "IKA4")], "C13H18O3", [(NPX, "[M+H]+", 0)]),
        "KB1": ("npx", [("sB1a", "IKB1A"), ("sB1b", "IKB1B")], "C14H20O3",
                [(NPX, "[M+H]+", 0), (NPX, "[M+H]+", 1), (GNPS, "[M+H]+", 1)]),
        "KCAF": ("npx", [(CAF, ik(CAF))], form(CAF), [(NPX, "[M+H]+", 0), (NPX, "[M-H]-", 0)]),
        "KE1": ("nph", [("sE1", "IKE1")], "C15H22O3", [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0), (MB, "[M+H]+", 0)]),
        "KE2": ("nph", [("sE2", "IKE2")], "C16H24O3", [(GNPS, "[M+H]+", 0)]),
        "KE3": ("nph", [("sE3", "IKE3")], "C17H26O3", [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KO1": ("npo", [("sO1", "IKO1")], "C18H28O3", [(MB, "[M+H]+", 0), (MB, "[M+H]+", 0)]),
        "KO2": ("npo", [("sO2", "IKO2")], "C19H30O3", [(MONA, "[M+H]+", 0), (MONA, "[M+H]+", 0)]),
        "KENO": ("npo", [(ENOS, ik(ENOS))], form(ENOS), [(MB, "[M+H]+", 0), (MB, "[M+H]+", 0)]),
        "KSALT": ("npo", [(NIC_HCL, ik(NIC_HCL))], form(NIC_HCL), [(MB, "[M+H]+", 0), (MB, "[M+H]+", 0)]),
        "KSH1": ("nph", [("sSH1", "IKSH1"), ("sSH1b", "IKSH")], "C24H40O3", [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 1)]),
        "KSH2": ("nph", [("sSH2", "IKSH")], "C25H42O3", [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KTBR": ("pcl", [(TBR, ik(TBR))], form(TBR), [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KPXA": ("pcl", [(PXA, ik(PXA))], form(PXA), [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KQ1": ("pcl", [("sQ1", "IKQ1")], "C20H32O3", [(MB, "[M+H]+", 0), (MB, "[M+H]+", 0)]),
        "KACAC": ("pcl", [(ACAC, ik(ACAC))], form(ACAC), [(GNPS, "[M+H]+", 0), (GNPS, "[M+H]+", 0)]),
        "KV1": ("enveda", [("sV1", "IKV1")], "C26H44O3", [(E180, "[M+H]+", 0), (E180, "[M+H]+", 0)]),
        "KV2": ("enveda", [("sV2", "IKV2")], "C27H46O3", [(E180, "[M+H]+", 0), (E180, "[M-H]-", 0)]),
        "KZ1": (None, [("sZ1", "IKZ1")], "C21H34O3", [(GNPS, "[M+H]+", 0)]),
        "KZ2": (None, [("sZ2", "IKB1B")], "C22H36O3", [(MB, "[M+H]+", 0)]),     # ошибка данных: IK14 как у KB1
        "KTWIN": (None, [("sTWIN", "KE2")], "C16H24O3", [(GNPS, "[M+H]+", 0)]),  # сырой IK14 = ключ KE2
        "KENOSALT": (None, [(ENOS + ".Cl", ik(ENOS + ".Cl"))], form(ENOS + ".Cl"), [(MB, "[M+H]+", 0)]),  # соль KENO
        "KACACE": (None, [(ACAC_E, ik(ACAC_E))], form(ACAC_E), [(MONA, "[M+H]+", 0)]),   # енол KACAC: другой IK14
    }


TEST_ADD = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"}
TEST_SCHEMA = pa.schema([("molecule_id", pa.string()), ("spectrum_id", pa.string()),
                         ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float32())),
                         ("adduct", pa.string()), ("precursor_mz", pa.float64()),
                         ("collision_energy_ev", pa.list_(pa.float64())), ("collision_energy_orig", pa.string()),
                         ("collision_energy_orig_units", pa.string()), ("ionization_mode", pa.string()),
                         ("instrument_type", pa.string()), ("base_peak_intensity", pa.float64()),
                         ("extra_col", pa.string())])
SPLITS = ("npx", "nph", "npo", "pcl")


def _mass(f):
    return formula_mass(f)


def _e1key(smi, key):
    """Ключ Engine 1 структуры train (train_structs.key): v14 крупнейшего фрагмента; SMILES-заглушка — ключ метрики."""
    if rd()[0].MolFromSmiles(smi) is None:
        return key
    return metric.metric_ik14(max(smi.split("."), key=len))


def make_world(root: pathlib.Path, starve: bool = False) -> dict:
    """Входы в раскладке /kaggle/input: competitions/…, datasets/<владелец>/<датасет>/… → пути для build_bench.main."""
    inp = root / "input"
    comp = inp / "competitions" / "enveda-casmi26"
    dirs = {k: inp / "datasets" / k for k in ("kratosyan/casmi-gen-data", "kratosyan/casmi-static",
                                              "kratosyan/casmi-msg-keys", "ahmedberatozer/casmi26-v2-pool",
                                              "ahmedberatozer/casmi26-pubchem-tier",
                                              "prvsiyan/coconut-casmi26-candidates",
                                              "sergiomalv/casmi-chebi-lmsd-structures")}
    for d in [comp, *dirs.values()]:
        d.mkdir(parents=True, exist_ok=True)
    spec = structures_spec()
    e1_over = {ik(ACAC_E): "KACACE"}     # ключ Engine 1 енола «не тот» — его снимает только сверка по идентичности
    if starve:      # строки gnps KA1 с IK14, чей ключ Engine 1 — KE1 (класс 2): all съест их → KA1 не годится в класс 1
        spec["KA1"][1].append(("sA1x", "IKA1S"))
        spec["KA1"][3][3:] = [(GNPS, "[M+H]+", 1), (GNPS, "[M+H]+", 1)]
        e1_over["IKA1S"] = "KE1"
    rows = []
    for key, (src, var, f, rr) in spec.items():
        for lib, add, v in rr:
            smi, ik14 = var[v]
            pos = add.endswith("+")
            pmz = _mass(f) + (1.007276 if pos else -1.007276) + len(rows) * 1e-3
            rows.append(dict(ingest_lib=lib, normalized_smiles=smi, inchikey=ik14 + "-X", inchikey14=ik14,
                             molecular_formula=f, ionization_mode="positive" if pos else "negative",
                             instrument_type="timsTOF" if lib in (NPX, E180) else "Orbitrap", adduct=add,
                             adduct_orig=add, precursor_mz=pmz, precursor_error_ppm=0.5,
                             ms2_mzs=[50.0 + len(rows), 80.25, pmz - 18.0], ms2_normalized_intensities=[0.2, 1.0, 0.5],
                             num_peaks=3, base_peak_intensity=1e4, collision_energy_ev=[20.0, 40.0],
                             collision_energy_orig="20;40", collision_energy_orig_units="eV", _key=key, _src=src))
    tr = pd.DataFrame(rows)
    train = comp / "train.parquet"
    pq.write_table(pa.Table.from_pandas(tr.drop(columns=["_key", "_src"]), preserve_index=False), train,
                   row_group_size=7)
    pq.write_table(TEST_SCHEMA.empty_table(), comp / "test.parquet")
    # сплиты: npx — строки np-examples с тестовыми аддуктами (как make_npx_split), прочие — строки одной (первой)
    # публичной библиотеки структуры (как select_np_queries)
    gd = dirs["kratosyan/casmi-gen-data"]
    first_lib = tr.groupby("_key")["ingest_lib"].first()
    for s in SPLITS + ("enveda",):
        q = tr[(tr["_src"] == s) & tr["adduct"].isin(TEST_ADD) & ((tr["ingest_lib"] == NPX) == (s == "npx"))]
        if s != "npx":
            q = q[q["ingest_lib"].to_numpy() == first_lib.reindex(q["_key"]).to_numpy()]
        mids = {k: f"{s}_{i:05d}" for i, k in enumerate(sorted(q["_key"].unique()))}
        sp = pd.DataFrame({"molecule_id": q["_key"].map(mids), "metric_key": q["_key"], "adduct": q["adduct"],
                           "precursor_mz": q["precursor_mz"], "ingest_lib": q["ingest_lib"]}, index=q.index)
        sp.index.name = "row_id"
        sp.to_parquet(gd / f"splits__{s}.parquet")
        ans = {mids[k]: g["normalized_smiles"].iloc[0] for k, g in q.groupby("_key")}
        (gd / f"splits__{s}.answers.json").write_text(json.dumps(ans))
    st = tr.drop_duplicates("normalized_smiles")[["normalized_smiles", "_key", "inchikey14"]].rename(
        columns={"_key": "metric_key"})
    st = pd.concat([st, pd.DataFrame({"normalized_smiles": ["sE1alt"], "metric_key": ["KE1"],
                                      "inchikey14": ["IKE1ALT"]})], ignore_index=True)
    sd = dirs["kratosyan/casmi-static"]
    st.to_parquet(sd / "structures.parquet")
    co = pd.DataFrame({"metric_key": ["KE1", "KE2", "KE3", "KOTHER", "KV1"],
                       "inchikey14": ["IKE1", "IKE2COCO", "IKE3", "IKZZZ", "IKV1"],
                       "smiles": ["sE1", "sE2c", "sE3", "sOTHER", "sV1"],
                       "formula": ["C15H22O3", "C16H24O3", "C17H26O3", "C30H50O2", "C26H44O3"]})
    co["mass"] = co["formula"].map(_mass)
    co.to_parquet(sd / "coconut.parquet")
    lit = pd.DataFrame({"metric_key": ["PC:" + ik(TBR), "PC:IKPXALIT"], "inchikey14": [ik(TBR), "IKPXALIT"],
                        "smiles": [TBR, PXA_T], "mass": [_mass(form(TBR)), _mass(form(PXA))]})
    lit.to_parquet(sd / "lit.parquet")
    pd.DataFrame({"key": ["KA1", "KA2", "KA3", "KMSGX", "KE3", "KQ1"],
                  "ik14_msg": ["IKA1", "IKA2", "IKA3", "IKA4", "IKE3", "IKQ1"]}).to_parquet(
        dirs["kratosyan/casmi-msg-keys"] / "msg_keys.parquet")
    cd, bd = dirs["prvsiyan/coconut-casmi26-candidates"], dirs["sergiomalv/casmi-chebi-lmsd-structures"]
    coco = dict(keys=["KB1", "KE1", "IKPXATAUT", "THEOPH"], smiles=["sB1a", "sE1", PXA_T, THEO])
    with open(cd / "coco_meta.pkl", "wb") as f:
        pickle.dump(coco, f)
    np.save(cd / "coco_mass.npy", np.array([_mass("C14H20O3"), _mass("C15H22O3"), _mass(form(PXA)), _mass(form(THEO))]))
    with open(bd / "bio_meta.pkl", "wb") as f:
        pickle.dump(dict(keys=["KO2", ik(ACAC_E)], smiles=["sO2", ACAC_E]), f)
    np.save(bd / "bio_mass.npy", np.array([_mass("C19H30O3"), _mass(form(ACAC))]))
    # пул v2: строка train на IK14 (train_sid → train_structs; key — ключ Engine 1), у KPXA ключ пула ≠ ключу метрики;
    # COCONUT — src 1 (KPXAV2 / KENOV2 — таутомер / стереовариант под чужим ключом)
    u = tr.drop_duplicates("inchikey14")
    ts = pd.DataFrame({"inchikey14": u["inchikey14"].to_numpy(), "smiles": u["normalized_smiles"].to_numpy(),
                       "key": [e1_over.get(i, _e1key(s, k)) for i, s, k in zip(u["inchikey14"], u["normalized_smiles"],
                                                                                u["_key"])]})
    ts = ts.sort_values("inchikey14").reset_index(drop=True)
    ts["sid"] = np.arange(len(ts), dtype=np.int64)
    k_of = u.set_index("inchikey14")["_key"]
    f_of = u.set_index("inchikey14")["molecular_formula"]
    pm = pd.DataFrame({"key": [("KPXASTEREO" if k_of[i] == "KPXA" else k_of[i]) for i in ts["inchikey14"]],
                       "smiles": ts["smiles"], "mass": [_mass(f_of[i]) for i in ts["inchikey14"]], "src": 0,
                       "train_sid": ts["sid"]})
    pm = pd.concat([pm, pd.DataFrame({"key": ["KO1", "KE1", "KPXAV2", "KENOV2"], "smiles": ["sO1", "sE1", PXA_T, ENO],
                                      "mass": [_mass("C18H28O3"), _mass("C15H22O3"), _mass(form(PXA)),
                                               _mass(form(ENO))],
                                      "src": 1, "train_sid": -1})], ignore_index=True)
    pm["src"] = pm["src"].astype(np.int8)
    vd = dirs["ahmedberatozer/casmi26-v2-pool"]
    pm.sort_values("mass", kind="stable").to_parquet(vd / "pool_meta.parquet")
    ts.to_parquet(vd / "train_structs.parquet")
    write_tier(dirs["ahmedberatozer/casmi26-pubchem-tier"], [CAF, TBR, "CCO", "c1ccccc1", "CCN", ACAC])
    return dict(input=inp, train=train, test=comp / "test.parquet",
                splits={s: gd / f"splits__{s}.parquet" for s in SPLITS}, enveda=gd / "splits__enveda.parquet",
                structures=sd / "structures.parquet", coconut=sd / "coconut.parquet", lit=sd / "lit.parquet",
                msg_keys=dirs["kratosyan/casmi-msg-keys"] / "msg_keys.parquet", coco_meta=cd / "coco_meta.pkl",
                bio_meta=bd / "bio_meta.pkl", v2_pool=vd, pc_dir=dirs["ahmedberatozer/casmi26-pubchem-tier"],
                train_df=tr, ts=ts)


def write_tier(d: pathlib.Path, smiles: list) -> None:
    m = np.array([formula_mass(form(s)) for s in smiles])
    o = np.argsort(m, kind="stable")
    smis = [smiles[i].encode() for i in o]
    np.save(d / "pc_mass.npy", m[o])
    np.save(d / "pc_off.npy", np.cumsum([0] + [len(s) for s in smis]).astype(np.int64))
    np.save(d / "pc_smiles.npy", np.frombuffer(b"".join(smis), dtype=np.uint8))


TARGETS = ["--n1", "2", "--n2", "5", "--n2b", "2", "--n3", "3"]


def argv(w: dict, out, *extra) -> list:
    a = ["--train", str(w["train"]), "--test", str(w["test"]), "--structures", str(w["structures"]),
         "--msg-keys", str(w["msg_keys"]), "--coconut", str(w["coconut"]), "--coco-meta", str(w["coco_meta"]),
         "--bio-meta", str(w["bio_meta"]), "--v2-pool", str(w["v2_pool"]), "--lit", str(w["lit"]),
         "--pc-dir", str(w["pc_dir"]), "--out", str(out)]
    for s, p in w["splits"].items():
        a += ["--split", f"{s}={p}"]
    # цели мира; страты выключены (f_mh 1, min_nomhna 0) — их проверяют отдельные тесты; 2b — только естественные
    # (маскированный 2b из COCONUT/bio — test_c2b_masked)
    return a + TARGETS + ["--f-mh", "1.0", "--min-nomhna", "0", "--c2b-natural-only", *extra]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def built(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    r = bb.run(argv(world, out))
    a = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str})
    b = r["bench"]
    return dict(out=out, run=r, info=r["info"], ans=a, by_cls={c: set(b.index[b["cls"] == c]) for c in bb.CLASSES},
                drop=json.loads((out / "bench_drop.json").read_text()),
                mask=json.loads((out / "bench_mask.json").read_text()),
                test=pq.read_table(out / "bench_test.parquet").to_pandas())


def keyed(built):
    """Ответы по ключу структур K (metric_key ответов — v14)."""
    return built["ans"].assign(key=built["ans"]["molecule_id"].map(
        {bb.mol_id(k, 0): k for k in built["run"]["bench"]["key"]})).set_index("key")


# ---------- классы и отбор ----------

def test_classes(built):
    c = built["by_cls"]
    assert c["2b"] == {"KCAF", "KTBR"}                      # вне MSG / COCONUT / bio, есть в PubChem
    assert c["2"] == {"KB1", "KE1", "KO1", "KO2", "KACAC"}   # npx вперёд, KE2 (1 спектр) — в хвосте; KACAC — енол в bio
    assert "KA1" in c["1"] and len(c["1"]) == 2 and c["1"] <= {"KA1", "KA2", "KA3"}   # KA4 без других библиотек
    assert c["3"] == {"KPXA", "KE2", "KENO"}                 # вне MSG — вперёд очереди класса 3
    a = keyed(built)
    assert not a.loc["KPXA", "in_pubchem"] and a.loc["KTBR", "in_pubchem"] and a.loc["KCAF", "in_pubchem"]
    assert a.loc["KE1", "in_coconut"] and a.loc["KO1", "in_coconut"] and a.loc["KO2", "in_bio"]
    assert a.loc["KACAC", "in_bio"] and a.loc["KACAC", "in_pubchem"] and not a.loc["KACAC", "in_coconut"]
    assert not a.loc[list(c["2"]), "in_msg"].any() and a.loc["KA1", "in_msg"]
    assert (a["weight"] == 1.0).all() and built["info"]["shortfall"] == {"2b": 0, "2": 0, "1": 0, "3": 0}
    assert a.loc["KB1", "smiles"] == "sB1a" and a.loc["KB1", "ik14"] == "IKB1A"   # ответ — первая строка сплита
    assert a.loc["KA1", "source_split"] == "npx" and a.loc["KE2", "source_split"] == "nph"
    assert a.loc["KCAF", "polarity"] == "mixed" and a.loc["KE1", "polarity"] == "pos"
    assert a.loc["KCAF", "true_instrument"] == "timsTOF" and a.loc["KE1", "true_instrument"] == "Orbitrap"
    assert built["info"]["variants"] == {"bio": 1} and built["info"]["rounds"] == 1 and not built["info"]["excluded"]


def test_candidate_exclusions(built):
    """Соль (ответ из двух фрагментов) и две молекулы с общим IK14 — не кандидаты."""
    st = built["info"]["candidates"]
    assert st["multi_frag"] == 1 and st["shared_ids"] == 2
    assert not ({"KSALT", "KSH1", "KSH2"} & set(built["run"]["mol"].index))


def test_v14_answers(built):
    """Ключ структур KENO (до v14) ≠ ключу метрики v14: в ответах — v14, в маске c3 — оба и IK14."""
    a, v = keyed(built), metric.metric_ik14(ENOS)
    assert v == metric.metric_ik14(ENO) and a.loc["KENO", "metric_key"] == v
    assert a.loc["KCAF", "metric_key"] == metric.metric_ik14(CAF) and a.loc["KE1", "metric_key"] == "KE1"
    assert built["info"]["v14"]["pairs"]["KENO"] == v and built["info"]["v14"]["differ"] >= 1
    assert {"KENO", ik(ENOS), v, "KENOV2"} <= set(built["mask"]["c3"])     # KENOV2 — тот же енон без стерео в пуле v2


def test_npx_queries_all_np_rows(built):
    """npx: запросы — все строки np-examples структуры, включая нетестовый аддукт [M-H2O+H]+."""
    t, a = built["test"], keyed(built)
    q = t[t["molecule_id"] == a.loc["KA1", "molecule_id"]]
    assert sorted(q["adduct"]) == ["[M+H]+", "[M-H2O+H]+", "[M-H]-"] and a.loc["KA1", "n_spectra"] == 3
    e1 = t[t["molecule_id"] == a.loc["KE1", "molecule_id"]]
    assert len(e1) == 2                                       # nph — запросы сплита, строка massbank не запрос


def test_eligible_and_queue():
    m = pd.DataFrame({"source": ["npx", "nph", "nph", "pcl"], "in_msg": [False, False, True, False],
                      "in_coconut": [True, True, True, False], "in_bio": [False, False, False, False],
                      "in_pubchem": [None, None, None, True], "n_other": [1, 0, 0, 0], "n_spec": [1, 1, 3, 2]},
                     index=["a", "b", "c", "d"])
    cfg = bb.BenchCfg()
    assert list(bb.eligible(m, "2", cfg)) == [True, True, False, False]
    assert list(bb.eligible(m, "2b", cfg)) == [False, False, False, True]
    assert list(bb.eligible(m, "1", cfg)) == [True, False, False, False]
    o = bb.queue(m, "2", cfg)
    assert m.index[o[0]] == "a" and set(m.index[o[1:3]]) == {"c", "d"} and m.index[o[3]] == "b"   # npx, ≥ 2, один
    o3 = bb.queue(m, "3", cfg)
    assert m.index[o3[-1]] == "c"                                            # класс 3: MSG — в конец
    m3 = pd.DataFrame({"source": ["nph"] * 4, "in_msg": False, "in_coconut": [True, False, False, False],
                       "in_bio": False, "in_pubchem": [None, True, None, False], "in_lit": [False, False, True, False],
                       "n_spec": 2}, index=["coco", "pc", "lit", "none"])
    assert m3.index[bb.queue(m3, "3", cfg)][0] == "none"                     # класс 3: вне пулов — первым
    assert m3.index[bb.queue(m3, "3", cfg)][-1] == "coco"                    # COCONUT — после PubChem / lit
    sub = m3.drop(index="pc")                                               # снятая молекула порядок не меняет
    assert list(m3.index[bb.queue(m3, "3", cfg)].drop("pc")) == list(sub.index[bb.queue(sub, "3", cfg)])


def strata_frame(n_mh, n_na, n_none):
    k = n_mh + n_na + n_none
    return pd.DataFrame({"has_mh": [True] * n_mh + [False] * (n_na + n_none),
                         "nomhna": [False] * (n_mh + n_na) + [True] * n_none},
                        index=[f"m{i:03d}" for i in range(k)])


def test_pick_strata():
    c = strata_frame(20, 5, 5)
    got = bb.pick(c, 10, 3, 2, np.arange(len(c)))
    g = c.loc[got]
    assert len(got) == 10 and int(g["nomhna"].sum()) == 2 and int((~g["has_mh"]).sum()) == 3
    got = bb.pick(c, 10, 4, 3, np.arange(len(c))[::-1])        # очередь задаёт, кто внутри страты
    assert set(got) >= {"m029", "m028", "m027"} and int((~c.loc[got, "has_mh"]).sum()) == 4
    c2 = strata_frame(2, 1, 8)                                  # [M+H]+ не хватает — добор из остатка очереди
    got = bb.pick(c2, 6, 1, 0, np.arange(len(c2)))
    assert len(got) == 6 and int(c2.loc[got, "has_mh"].sum()) == 2
    c3 = strata_frame(10, 3, 0)                                 # без [M+H]+/[M+Na]+ нет — квота уходит в B
    got = bb.pick(c3, 6, 2, 2, np.arange(len(c3)))
    assert int((~c3.loc[got, "has_mh"]).sum()) == 2


def test_select_carries_nomhna_quota():
    """Класс без молекул без [M+H]+/[M+Na]+ отдаёт недобор квоты следующему."""
    a = strata_frame(30, 0, 0).assign(source="nph", in_msg=False, in_coconut=True, in_bio=False, in_pubchem=None,
                                      n_other=0, n_spec=2)
    b = strata_frame(30, 0, 10).assign(source="nph", in_msg=True, in_coconut=True, in_bio=False, in_pubchem=None,
                                       n_other=0, n_spec=2)
    b.index = [f"x{i:03d}" for i in range(len(b))]
    m = pd.concat([a, b])
    cfg = bb.BenchCfg(targets={"1": 0, "2": 10, "2b": 0, "3": 10}, f_mh=0.8, min_nomhna=4)
    cls, st = bb.select(m, cfg)
    assert st["2"]["got_nomhna"] == 0 and st["3"]["q_nomhna"] == 4 and st["3"]["got_nomhna"] == 4
    assert (cls == "2").sum() == 10 and (cls == "3").sum() == 10


def test_cap_rows():
    rows = np.arange(30, dtype=np.int64)
    ad = np.array(["[M+H]+"] * 20 + ["[M-H]-"] * 8 + ["[M+Na]+"] * 2, dtype=object)
    got = bb.cap_rows(rows, ad, 16, np.random.default_rng(0))
    assert len(got) == 16 and set(ad[got]) == {"[M+H]+", "[M-H]-", "[M+Na]+"} and list(got) == sorted(got)
    assert list(bb.cap_rows(rows[:5], ad[:5], 16, np.random.default_rng(0))) == list(range(5))


def mini_bench(rows):
    """Отобранные молекулы для модульных тестов раундов: (ключ, класс, IK14, v14, in_coconut)."""
    return pd.DataFrame([dict(key=k, cls=c, ik14s=list(i), v14s=list(v), in_coconut=co, source="nph")
                         for k, c, i, v, co in rows]).set_index("key", drop=False)


def test_id_conflicts():
    """Общий v14 у молекул классов 2 и 3 — снимается поздняя по порядку классов (2b, 2, 1, 3)."""
    b = mini_bench([("K2", "2", ["I2"], ["V"], True), ("K3", "3", ["I3"], ["V"], False),
                    ("K1", "1", ["I1"], ["K1"], False)])
    assert bb.id_conflicts(b, bb.BenchCfg()) == {"K3": "ids"}


def test_mask_conflicts():
    """Маска c3 задевает IK14 молекулы класса 2 — снимается маскируемая; маска v2 — только у 2 вне COCONUT."""
    b = mini_bench([("K2", "2", ["I2"], [], True), ("K3", "3", ["I3"], [], False), ("KB", "2", ["IB"], [], False)])
    P = dict(ts_sid={}, v2_by_sid={})
    cfg = bb.BenchCfg()
    assert list(bb.mask_levels(b, cfg)) == [None, "c3", "v2"]
    assert bb.mask_conflicts(b, {"K3": {"K3", "I3", "I2"}, "KB": {"KB", "IB"}}, P, cfg) == {"K3": "mask"}
    assert bb.mask_conflicts(b, {"K3": {"K3", "I3"}, "KB": {"KB", "IB", "K2"}}, P, cfg) == {"KB": "mask"}
    P = dict(ts_sid={"I2": 7}, v2_by_sid={7: {"POOL2"}})          # ключ пула v2 молекулы 2 через train_sid
    assert bb.mask_conflicts(b, {"K3": {"K3", "I3", "POOL2"}}, P, cfg) == {"K3": "mask"}
    assert list(bb.mask_levels(b, bb.BenchCfg(v2_mask=False))) == [None, "c3", None]


# ---------- удаление ----------

def test_drop_lists(built, world):
    d, c = built["drop"], built["by_cls"]
    assert {"IKB1A", "IKB1B"} <= set(d["all"])                  # оба варианта ключа метрики KB1
    assert "IKE1ALT" in d["all"]                                # IK14 только из structures.parquet
    assert {ik(CAF), ik(TBR), ik(PXA), ik(ENOS), "IKE2", "IKO1", "IKO2", ik(ACAC)} <= set(d["all"])
    assert ik(ENOS + ".Cl") in d["all"]                         # соль KENO: тот же ключ Engine 1
    assert {"KE2", metric.metric_ik14(ENOS)} <= set(d["all"])   # сами ключи: строка KTWIN с сырым IK14 = KE2
    assert ik(ACAC_E) in d["all"]                               # енол KACAC в train: та же метрическая идентичность
    assert not ({"IKA1", "IKA2", "IKA3", "IKA4", "IKQ1", "IKZ1"} & set(d["all"]))
    assert set(d["by_lib"]) == {NPX} and set(d["by_lib"][NPX]) == {f"I{k}" for k in c["1"]}
    tr = world["train_df"]
    gone = tr["inchikey14"].isin(d["all"]) | ((tr["ingest_lib"] == NPX) & tr["inchikey14"].isin(d["by_lib"][NPX]))
    left = tr[~gone]
    assert not left["_key"].isin(c["2"] | c["2b"] | c["3"] | {"KTWIN", "KENOSALT", "KACACE"}).any()
    assert not ((left["ingest_lib"] == NPX) & left["_key"].isin(c["1"])).any()
    assert all((left["_key"] == k).sum() >= 1 for k in c["1"])  # у класса 1 остались спектры других библиотек
    st = built["info"]["drop"]
    assert st["collateral"] == 4 and st["removed"] == int(gone.sum())     # KZ2 (IK14 KB1), KTWIN, KENOSALT, KACACE
    assert st["all_ident"] == 2 and st["all_e1"] == 0 and st["all_twins"] >= 2 and st["c1_other_rows_lost"] == 0
    assert st["e1_keys"] and st["ident_scan"]


def test_check_drop_detects(built, world):
    r = built["run"]
    bad = {"all": [x for x in r["drop"]["all"] if x != ik(ENOS + ".Cl")], "by_lib": r["drop"]["by_lib"]}
    with pytest.raises(AssertionError, match="'e1': 1"):
        bb.check_drop(r["meta"], r["bench"], bad, r["cfg"], r["P"]["v2_ts"], r["stk"])
    bad = {"all": [x for x in r["drop"]["all"] if x != "KE2"], "by_lib": r["drop"]["by_lib"]}
    with pytest.raises(AssertionError, match="'twins': 1"):
        bb.check_drop(r["meta"], r["bench"], bad, r["cfg"], r["P"]["v2_ts"], r["stk"])
    same = bb.train_identity(r["bench"], bb.train_index(r["meta"]), r["ident"])
    assert same["KACAC"] == {ik(ACAC), ik(ACAC_E)} and same["KE1"] == set()
    assert same["KENO"] == {ik(ENOS), ik(ENOS + ".Cl")}                  # соль — по крупнейшему фрагменту
    bad = {"all": [x for x in r["drop"]["all"] if x != ik(ACAC_E)], "by_lib": r["drop"]["by_lib"]}
    bb.check_drop(r["meta"], r["bench"], bad, r["cfg"], r["P"]["v2_ts"], r["stk"])      # без сверки — не видно
    with pytest.raises(AssertionError, match="'ident': 1"):
        bb.check_drop(r["meta"], r["bench"], bad, r["cfg"], r["P"]["v2_ts"], r["stk"], same)


def test_c1_starved(tmp_path):
    """Строки других библиотек KA1 — с ключом Engine 1 молекулы класса 2 → после удаления у KA1 их нет → снята из
    класса 1 и отбор повторён."""
    w = make_world(tmp_path / "w", starve=True)
    out = tmp_path / "o"
    info = bb.main(argv(w, out, "--n1", "3", "--min-frac", "0.5"))
    a = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str})
    assert "KA1" not in set(a["metric_key"]) and info["excluded"] == {"KA1": dict(reason="starved", cls="1",
                                                                                     source="npx")}
    assert info["shortfall"]["1"] == 1 and set(a.loc[a["cls"] == "1", "metric_key"]) == {"KA2", "KA3"}
    assert info["selection"]["1"]["excluded"] == {"starved": 1} and info["rounds"] == 2
    assert info["selection"]["1"]["by_source"] == {"npx": 2} and info["drop"]["c1_other_rows_lost"] == 0


def test_kept_rows_rule():
    m = pd.DataFrame({"inchikey14": ["A", "B", "C", "C"], "ingest_lib": [GNPS, NPX, NPX, GNPS],
                      "key": ["KA", "KB", "KC", "KC"]}).astype("category")
    keep = bb.kept_rows(m, {"all": ["A"], "by_lib": {NPX: ["C"]}})
    assert list(keep) == [False, True, False, True]


# ---------- маски ----------

def test_masks(built):
    m2b, m3, mv2 = set(built["mask"]["c2b"]), set(built["mask"]["c3"]), set(built["mask"]["v2"])
    assert m2b == {"KCAF", ik(CAF), "KTBR", ik(TBR)}           # lit (TBR) — не c2b
    # ключ пула v2 по train_sid и сверкой, IK14 COCONUT, таутомер PXA в coco_meta / пуле v2 / lit; теофиллин — нет
    assert {"KPXA", ik(PXA), "KPXASTEREO", "IKPXATAUT", "KPXAV2", "IKPXALIT", "KE2", "IKE2", "IKE2COCO"} <= m3
    assert "THEOPH" not in m3 and "KTWIN" in m3                 # строка пула v2 с сырым IK14 = KE2 (train_sid)
    assert {"KO2", "IKO2", "KACAC", ik(ACAC), "KACACE"} <= mv2  # класс 2 вне COCONUT (KACAC — енол в bio); KACACE —
    # строка пула v2 (часть train) енола: та же метрическая идентичность
    assert not (mv2 & {"KB1", "KE1", "KO1", "IKE1", "IKO1"}) and ik(ACAC_E) not in mv2   # bio не в маске v2
    keep = set().union(*(built["by_cls"][c] for c in ("1", "2")))
    assert not (keep & (m2b | m3))
    st = built["info"]["mask"]
    assert st["c3"]["coconut_ik14"] == 1 and st["c3"]["scan_coco_e2"] == 1 and st["c3"]["scan_lit"] == 1
    assert st["v2"]["molecules"] == 2 and built["info"]["pools"]["2"]["v2_mask"] == 2
    chk = built["info"]["mask_check"]
    assert chk["c3"]["same_identity"]["coco_e2"] == 1 and chk["c3"]["same_identity"]["lit"] == 1


def test_check_masks_fails_on_incomplete(built):
    r = built["run"]
    mask = {k: list(v) for k, v in built["mask"].items()}
    bb.check_masks(r["bench"], mask, r["P"], r["ident"], r["cfg"])
    for drop, table in (("KPXAV2", "v2"), ("IKPXATAUT", "coco_e2"), ("IKPXALIT", "lit"), ("KENOV2", "v2")):
        bad = dict(mask, c3=[x for x in mask["c3"] if x != drop])
        with pytest.raises(AssertionError, match=f"вне маски.*{table}"):
            bb.check_masks(r["bench"], bad, r["P"], r["ident"], r["cfg"])
    with pytest.raises(AssertionError, match="ids молекул"):
        bb.check_masks(r["bench"], dict(mask, c2b=[x for x in mask["c2b"] if x != "KCAF"]), r["P"], r["ident"],
                       r["cfg"])
    pool_a1 = sorted(bb.v2_linked(r["P"], {"IKA1"}))             # ключ строки пула v2 класса 1 (через train_sid)
    assert pool_a1 == ["KA1"]
    for lev, keys in (("c2b", ["KE1"]), ("c3", ["KCAF"]), ("v2", ["KB1"]), ("c3", pool_a1)):
        bad = dict(mask, **{lev: mask[lev] + keys})
        with pytest.raises(AssertionError, match=f"{lev}: маска задевает"):
            bb.check_masks(r["bench"], bad, r["P"], r["ident"], r["cfg"])


def test_no_v2_mask(world, tmp_path):
    info = bb.main(argv(world, tmp_path / "o", "--no-v2-mask"))
    assert set(json.loads((tmp_path / "o" / "bench_mask.json").read_text())) == {"c2b", "c3"}
    assert "v2" not in info["mask"] and info["pools"]["2"]["v2_mask"] == 0


# ---------- тест: схема, сдвиг, id ----------

def test_schema_copy(built, world):
    sch = pq.read_schema(built["out"] / "bench_test.parquet").remove_metadata()
    assert sch.equals(TEST_SCHEMA)
    t = built["test"]
    assert t["extra_col"].isna().all() and (t["instrument_type"] == "timsTOF").all()
    assert t["spectrum_id"].is_unique and t["molecule_id"].str.fullmatch(r"b_[0-9a-f]{8}").all()
    assert list(t["molecule_id"]) == sorted(t["molecule_id"])
    assert bb.verify_outputs(built["out"], world["test"])["molecules"] == 12


def test_electron_shift(built, world):
    """Сдвиг −ELECTRON — только у положительных строк enveda-np-examples (прекурсор и все m/z)."""
    tr = world["train_df"]
    t, a = built["test"], keyed(built)

    def pair(key, lib, add):
        r = tr[(tr["_key"] == key) & (tr["ingest_lib"] == lib) & (tr["adduct"] == add)].iloc[0]
        q = t[(t["molecule_id"] == a.loc[key, "molecule_id"]) & (t["adduct"] == add)].iloc[0]
        return r, q

    r, q = pair("KCAF", NPX, "[M+H]+")
    assert q["precursor_mz"] == pytest.approx(r["precursor_mz"] - ELECTRON, abs=1e-12)
    assert np.allclose(q["ms2_mzs"], np.asarray(r["ms2_mzs"]) - ELECTRON, atol=1e-12, rtol=0)
    r, q = pair("KA1", NPX, "[M-H2O+H]+")                      # нетестовый аддукт — тоже положительная строка npx
    assert q["precursor_mz"] == pytest.approx(r["precursor_mz"] - ELECTRON, abs=1e-12)
    r, q = pair("KCAF", NPX, "[M-H]-")
    assert q["precursor_mz"] == r["precursor_mz"] and np.array_equal(q["ms2_mzs"], r["ms2_mzs"])
    r, q = pair("KE1", GNPS, "[M+H]+")
    assert q["precursor_mz"] == r["precursor_mz"] and np.array_equal(q["ms2_mzs"], r["ms2_mzs"])
    n_pos_npx = sum(int(((tr["_key"] == k) & (tr["ingest_lib"] == NPX) & (tr["ionization_mode"] == "positive")).sum())
                    for k in a.index[a["source_split"] == "npx"])
    st = built["info"]["test"]
    assert st["shifted"] == n_pos_npx and st["shift_check"]["applied"] and st["shift_check"]["uncorrected"] is None


def test_electron_check():
    """Оценка смещения: b ≈ +ELECTRON (не исправлены) против b ≈ 0 (исправлены) при наклоне +2 ppm и шуме 1 ppm."""
    rng = np.random.default_rng(0)
    f = rng.choice(["C10H12O3", "C15H22O3", "C20H32O3", "C30H50O5", "C40H60O10", "C8H10N4O2"], 300)
    M = np.array([formula_mass(x) for x in f])
    for e, want in ((ELECTRON, True), (0.0, False)):
        pmz = M + PROTON + e + 2e-6 * M + rng.normal(0, 1e-6, len(M)) * M
        df = pd.DataFrame({"adduct": "[M+H]+", "molecular_formula": f, "precursor_mz": pmz})
        df.loc[:9, "precursor_mz"] += 0.05                       # выбросы > 20 ppm — мимо
        r = bb.electron_check(df, 30)
        assert r["uncorrected"] is want and r["slope_ppm"] == pytest.approx(2.0, abs=0.5)
        assert r["intercept_da"] == pytest.approx(e, abs=2e-4) and r["rows"] <= 290
    df = pd.DataFrame({"adduct": ["[M+H]+", "[M-H]-"], "molecular_formula": ["C10H12O3", "C10H12O3"],
                       "precursor_mz": [formula_mass("C10H12O3") + PROTON + ELECTRON] * 2})
    assert bb.electron_check(df, 30)["uncorrected"] is None     # мало строк — решает --shift (auto: сдвиг)


def test_shift_modes(world, tmp_path):
    info = bb.main(argv(world, tmp_path / "off", "--shift", "off"))
    assert info["test"]["shifted"] == 0 and not info["test"]["shift_check"]["applied"]
    t = pq.read_table(tmp_path / "off" / "bench_test.parquet").to_pandas()
    tr = world["train_df"]
    assert set(t["precursor_mz"]) <= set(tr["precursor_mz"])


def test_outputs_and_sample(built):
    o = built["out"]
    s = pd.read_csv(o / "bench_sample_submission.csv")
    assert list(s.columns) == ["molecule_id", "smiles"] and (s["smiles"] == "CCO").all()
    assert list(built["ans"].columns) == bb.ANSWER_COLS
    info = built["info"]
    assert info["counts"]["cls"] == {"1": 2, "2": 5, "2b": 2, "3": 3} and info["seed"] == 0
    assert info["pools"]["2b"]["in_pubchem"] == 2 and info["pubchem"]["checked"] >= 3
    assert {"train", "test", "structures", "split_npx", "pc_pc_smiles.npy", "v2_pool_meta.parquet",
            "coco_mass"} <= set(info["inputs"])
    assert info["versions"]["rdkit"] and len(info["build_bench_sha256"]) == 64
    assert len(info["versions"]["official_metric_sha256"]) == 64 and not info["pool_tables"]["missing"]


def test_determinism(world, built, tmp_path):
    out = tmp_path / "again"
    bb.main(argv(world, out))
    for f in ("bench_test.parquet", "bench_answers.csv", "bench_drop.json", "bench_mask.json",
              "bench_sample_submission.csv"):
        assert (out / f).read_bytes() == (built["out"] / f).read_bytes(), f
    bb.main(argv(world, tmp_path / "s1", "--seed", "1"))
    a1 = pd.read_csv(tmp_path / "s1" / "bench_answers.csv")
    assert not (set(a1["molecule_id"]) & set(built["ans"]["molecule_id"]))
    assert a1.set_index("metric_key").loc["KE1", "molecule_id"] == bb.mol_id("KE1", 1)


def test_enveda_stratum(world, tmp_path):
    """--n-enveda: свободные молекулы сплита enveda вне целей, вес 0; класс 2 (COCONUT) / 3; строки enveda-180 не
    сдвигаются."""
    out = tmp_path / "e"
    info = bb.main(argv(world, out, "--split", f"enveda={world['enveda']}", "--n-enveda", "2", "--w-enveda", "0"))
    a = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str}).set_index("metric_key")
    assert info["enveda"] == {"2": 1, "3": 1} and len(a) == 14
    assert a.loc["KV1", "cls"] == "2" and a.loc["KV2", "cls"] == "3" and (a.loc[["KV1", "KV2"], "weight"] == 0).all()
    assert (a.drop(index=["KV1", "KV2"])["weight"] == 1).all()
    assert info["shortfall"] == {"2b": 0, "2": 0, "1": 0, "3": 0}
    assert "KV2" in json.loads((out / "bench_mask.json").read_text())["c3"]
    t = pq.read_table(out / "bench_test.parquet").to_pandas()
    tr = world["train_df"]
    q = t[t["molecule_id"] == a.loc["KV1", "molecule_id"]]
    assert set(q["precursor_mz"]) <= set(tr.loc[tr["_key"] == "KV1", "precursor_mz"])
    bb.verify_outputs(out, world["test"])


# ---------- проверки контракта ----------

def test_shortfall(world, tmp_path):
    info = bb.main(argv(world, tmp_path / "a", "--n2b", "4"))                # 2 из 4 = min_frac
    assert info["shortfall"]["2b"] == 2 and info["selection"]["2b"]["eligible"] == 2
    with pytest.raises(AssertionError, match="класс 2b"):
        bb.main(argv(world, tmp_path / "b", "--n2b", "5"))


def test_split_mismatch(world, tmp_path):
    p = world["splits"]["nph"]
    bad = tmp_path / "splits__nph.parquet"
    q = pd.read_parquet(p)
    q.iloc[0, q.columns.get_loc("metric_key")] = "KZ1"
    q.to_parquet(bad)
    a = argv(world, tmp_path / "o")
    a[a.index(f"nph={p}")] = f"nph={bad}"
    with pytest.raises(AssertionError, match="сплиты не сходятся"):
        bb.main(a)


def test_verify_outputs_detects(built, tmp_path):
    o = tmp_path / "v"
    shutil.copytree(built["out"], o)
    s = pd.read_csv(o / "bench_sample_submission.csv")
    s.iloc[0, 0] = "b_00000000"
    s.to_csv(o / "bench_sample_submission.csv", index=False)
    with pytest.raises(AssertionError, match="не сходятся"):
        bb.verify_outputs(o)
    shutil.copy(built["out"] / "bench_sample_submission.csv", o / "bench_sample_submission.csv")
    m = json.loads((o / "bench_mask.json").read_text())
    (o / "bench_mask.json").write_text(json.dumps(dict(m, c3=m["c3"] + ["KE1"])))
    with pytest.raises(AssertionError, match="маске"):
        bb.verify_outputs(o)
    (o / "bench_mask.json").write_text(json.dumps(dict(m, extra=[])))
    with pytest.raises(AssertionError):
        bb.verify_outputs(o)


# ---------- PubChem ----------

def test_pc_lookup(tmp_path):
    write_tier(tmp_path, [TBR, "CCN", "CCO", ACAC_E])
    tier = bb.PCTier(tmp_path)
    r = bb.pc_lookup(tier, {ik(TBR)}, form(TBR), 10.0)
    assert r["hit"] and r["n_gate"] == 1
    r = bb.pc_lookup(tier, {ik(PXA), "KPXA"}, form(PXA), 10.0)              # изомер в окне — не та структура
    assert not r["hit"] and r["n_window"] == 1 and r["n_gate"] == 1
    I = bb.MetricId()
    r = bb.pc_lookup(tier, {ik(PXA), "KPXA"}, form(PXA), 10.0, I, [PXA], {"KPXA", ik(PXA)})
    assert not r["hit"] and r["n_gate"] == 0                                 # граф изомера другой
    assert bb.pc_lookup(tier, {ik("CC[NH3+]")}, "C2H8N+", 10.0)["hit"]       # заряженная: нейтральная форма m − H
    assert not bb.pc_lookup(tier, {"X"}, "C30H50O2", 10.0)["hit"]
    assert not bb.pc_lookup(tier, {ik(ACAC)}, form(ACAC), 10.0)["hit"]       # енол: InChIKey14 другой
    calls = []
    r = bb.pc_lookup(tier, {ik(ACAC)}, form(ACAC), 10.0, I, [ACAC],
                     lambda: calls.append(1) or {metric.metric_ik14(ACAC)})  # … ключ метрики тот же
    assert r["hit"] and calls == [1]
    assert bb._charge("C12H30N2+2") == 2 and bb._charge("[C22H26N6O2S2]2+") == 2 and bb._charge("C5H5N5O-") == -1
    assert bb._charge("C10H12O3") == 0


def test_metric_identity():
    I = bb.MetricId()
    for a, b in ((ACAC, ACAC_E), (PXA, PXA_T), (ENO, ENOS), ("CC[NH3+]", "CCN"), ("NCC(=O)O", "[NH3+]CC(=O)[O-]")):
        assert I.graph(a) == I.graph(b) and I.key(a) == I.key(b)
    assert I.graph(PXA) != I.graph(THEO) and I.graph(PXA) != I.graph(TBR) and I.graph("xx") is None
    assert I.key(ENOS) == metric.metric_ik14(ENOS) and I.stats()["v14_computed"] >= 10


# ---------- кернел ----------

def test_kernel_build(tmp_path):
    d = pkb.main(["--user", "u", "--root", str(tmp_path), "--seed", "3", "--extra", "--f-mh 0.8"])
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta["id"] == "u/casmi-bench" and meta["kernel_type"] == "script" and meta["code_file"] == "run.py"
    assert not meta["enable_gpu"] and not meta["enable_internet"] and meta["docker_image"] == pkb.GOOD_IMAGE
    assert set(meta["dataset_sources"]) == {"u/casmi-gen-data", "u/casmi-static", "u/casmi-msg-keys", "u/rdkit-wheel",
                                            *pkb.EXT_DATASETS}
    assert meta["kernel_sources"] == [] and meta["competition_sources"] == [pkb.COMPETITION]
    run = (d / "run.py").read_text()
    compile(run, "run.py", "exec")
    ns = {}
    exec(run.split("\ndef log")[0], ns)                   # литералы шапки: SRC, SHA, ARGS, SPLITS
    src, sha = pkb.embedded()
    assert ns["SRC"] == src and ns["SHA"] == sha and ns["SPLITS"] == ["npx", "nph", "npo", "pcl"]
    assert ns["ARGS"][:2] == ["--seed", "3"] and ns["ARGS"][-2:] == ["--f-mh", "0.8"]
    assert ns["SRC"]["build_bench.py"] == pathlib.Path(bb.__file__).read_text()
    assert ns["SRC"]["casmi/_official_metric.py"] == pathlib.Path(bb.official.__file__).read_text()
    d2 = pkb.main(["--user", "u", "--root", str(tmp_path), "--slug", "b2", "--n-enveda", "5"])
    meta2 = json.loads((d2 / "kernel-metadata.json").read_text())
    assert meta2["kernel_sources"] == ["u/casmi-train-base"] and "'enveda'" in (d2 / "run.py").read_text()
    with pytest.raises(SystemExit, match="не разбираются"):
        pkb.main(["--user", "u", "--root", str(tmp_path), "--extra=--no-such-flag"])
    d3 = pkb.main(["--user", "u", "--root", str(tmp_path), "--slug", "b3", "--extra", "--no-pc-all"])
    ns3 = {}
    exec((d3 / "run.py").read_text().split("\ndef log")[0], ns3)       # один флаг через пробел
    assert ns3["ARGS"][-1] == "--no-pc-all"


def test_kernel_run_subprocess(world, tmp_path):
    """Отрендеренный run.py отдельным процессом на мире в раскладке /kaggle/input (BENCH_INPUT / OUT / TMP)."""
    d = pkb.main(["--user", "u", "--root", str(tmp_path / "k"), *TARGETS,
                  "--extra", "--f-mh 1.0 --min-nomhna 0"])
    out, tmp = tmp_path / "working", tmp_path / "tmp"
    out.mkdir()
    tmp.mkdir()
    env = dict(os.environ, BENCH_INPUT=str(world["input"]), BENCH_OUT=str(out), BENCH_TMP=str(tmp),
               PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(d / "run.py")], env=env, capture_output=True, text=True, timeout=600,
                       cwd=str(tmp))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "контракт K1" in r.stdout and "готово" in r.stdout and "сверка:" in r.stdout
    assert sorted(os.listdir(out)) == sorted(bb.OUT_FILES)
    a = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str})
    assert set(a.loc[a["cls"] == "2b", "metric_key"]) == {metric.metric_ik14(CAF), metric.metric_ik14(TBR)}
    assert len(a) == 12
    info = json.loads((out / "bench_info.json").read_text())
    assert info["build_bench_sha256"] == pkb.embedded()[1]["build_bench.py"]
    run = (d / "run.py").read_text()                          # испорченный встроенный код — отказ до чтения входов
    old = 'LIB_NPX = "enveda-np-examples"'
    assert run.count(old) == 1
    (d / "run.py").write_text(run.replace(old, 'LIB_NPX = "enveda-np-exampleZ"'))
    r = subprocess.run([sys.executable, str(d / "run.py")], env=env, capture_output=True, text=True, timeout=600,
                       cwd=str(tmp))
    assert r.returncode != 0 and "build_bench.py повреждён" in r.stderr


def test_c2b_masked(world, tmp_path):
    """По умолчанию 2b берётся и из молекул COCONUT/bio (в наших NP-сплитах естественных 2b нет): ACAC (в PubChem, в bio
    только енол) — 2b после естественных CAF и TBR, его запись bio (енол, чужой IK14) — в маске c2b; без маскированных
    (--c2b-natural-only) ACAC — класс 2."""
    out = tmp_path / "m"
    a = [x for x in argv(world, out, "--n2b", "3") if x != "--c2b-natural-only"]
    info = bb.main(a)
    ans = pd.read_csv(out / "bench_answers.csv", dtype={"cls": str}).set_index("metric_key")
    kac = metric.metric_ik14(ACAC)
    assert ans.loc[kac, "cls"] == "2b" and bool(ans.loc[kac, "in_bio"])
    assert info["shortfall"]["2b"] == 0 and info["selection"]["2b"]["got"] == 3
    m2b = set(json.loads((out / "bench_mask.json").read_text())["c2b"])
    assert ik(ACAC_E) in m2b and ik(ACAC) in m2b
    bb.verify_outputs(out, world["test"])
    info2 = bb.main(argv(world, tmp_path / "n", "--n2b", "3", "--min-frac", "0.5"))
    ans2 = pd.read_csv(tmp_path / "n" / "bench_answers.csv", dtype={"cls": str}).set_index("metric_key")
    assert ans2.loc[kac, "cls"] == "2" and info2["shortfall"]["2b"] == 1
