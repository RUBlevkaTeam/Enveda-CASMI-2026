"""E2-BANKS: свои банки кандидатов Engine 2 (scripts/build_e2_banks.py) и их Kaggle-кернел (scripts/prepare_kaggle_banks.py)
на синтетике без сети: рецепт фингерпринта = build_pv_fpdata / движок E006, правило битов E2B-BITS-1, нормализация
COCONUT (порт cubres build_coconut.norm) и ChEBI / LMSD, контракт потребителей (движок E006, build_pv_fpdata.build_pool),
проверка verify_banks, прогон run.py кернела как на Kaggle. Источники — tests/helpers.write_bank_sources."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_e2_banks as EB  # noqa: E402
import prepare_kaggle_banks as KB  # noqa: E402
from helpers import (BANK_COCO, BANK_IBU, BANK_OLEIC, BANK_PALMITIC, BANK_QUERCETIN, bank_chebi,  # noqa: E402
                     bank_lmsd, bank_train_picks, write_bank_sources)

from casmi import config  # noqa: E402

E006_NAME = "casmi26-e006-window-40-ice-fallback-true.ipynb"
BAD_SMI = "C1CC(("
# строки train: (inchikey14 — None / свой / из SMILES, normalized_smiles); дубль ключа, пустой ключ / SMILES, плохой SMILES
TRAIN = [("auto", "OC(=O)c1ccccc1O"), ("auto", "O=C(O)c1ccccc1O"), ("auto", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
         (None, "CCCC"), ("NULLSMILESKEY1", None), ("auto", "CC(=O)Nc1ccc(O)cc1"), ("BADBADBADBADBA", BAD_SMI),
         ("auto", "Oc1ccccc1")]


def ik14(smi: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def write_train(d: pathlib.Path) -> pathlib.Path:
    """train.parquet (2 row group) + test.parquet рядом (раскладка каталога соревнования)."""
    d.mkdir(parents=True, exist_ok=True)
    keys = [ik14(s) if k == "auto" else k for k, s in TRAIN]
    pq.write_table(pa.table({"inchikey14": keys, "normalized_smiles": [s for _, s in TRAIN],
                             "ingest_lib": ["gnps"] * len(TRAIN)}), d / "train.parquet", row_group_size=4)
    pq.write_table(pa.table({"molecule_id": ["m0"]}), d / "test.parquet")
    return d / "train.parquet"


def train_smiles() -> list[str]:
    return [s for _, s in TRAIN if s]


VALID_TRAIN = {ik14("OC(=O)c1ccccc1O"), ik14("Cn1cnc2c1c(=O)n(C)c(=O)n2C"), ik14("CC(=O)Nc1ccc(O)cc1"), ik14("Oc1ccccc1")}


def _main(train, src, out, *extra):
    return EB.main(["--train", str(train), "--coconut", str(src["coconut"]), "--chebi", str(src["chebi"]),
                    "--lmsd", str(src["lmsd"]), "--out", str(out), *extra])


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2banks")
    train = write_train(d / "comp")
    src = write_bank_sources(d / "src", train_smiles())
    man = _main(train, src, d / "out", "--jobs", "1")
    return dict(dir=d, train=train, src=src, out=d / "out", man=man)


def _load(out, p):
    with open(out / f"{p}_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    return np.load(out / f"{p}_fp.npy"), np.load(out / f"{p}_mass.npy"), meta


# ------------------------------------------------------------------------------------------------ рецепты
def test_fp_matches_pvfp_recipe(tmp_path):
    pytest.importorskip("torch")                       # build_pv_fpdata импортирует casmi.pv_fpmodel (torch)
    import inspect

    import build_pv_fpdata as B
    assert inspect.getsource(EB.fp_and_mass) == inspect.getsource(B.fp_and_mass)   # текст функции — тот же
    bits = np.sort(np.random.default_rng(0).choice(EB.RAW_BITS, EB.NBITS, replace=False)).astype(np.int64)
    np.save(tmp_path / "fp_bits.npy", bits)
    EB._init(str(tmp_path / "fp_bits.npy"))
    B._fp_init(str(tmp_path / "fp_bits.npy"))
    for s in ("OC(=O)c1ccccc1O", BANK_QUERCETIN, BANK_IBU[1], "Cn1cnc2c1c(=O)n(C)c(=O)n2C", BANK_OLEIC, "c1ccncc1"):
        a, b = EB.fp_and_mass(s), B.fp_and_mass(s)
        assert a[0].tobytes() == b[0].tobytes() and a[1] == b[1] and a[0].shape == ((EB.NBITS + 7) // 8,)
        full = EB.full_fp(Chem.MolFromSmiles(s))
        assert full.shape == (EB.RAW_BITS,) and full.dtype == np.uint8
        assert np.array_equal(np.packbits(full[bits]), a[0])
    assert EB.fp_and_mass(BAD_SMI) is None and EB.fp_and_mass(None) is None


def test_select_bits_rule():
    n = 1000
    rng = np.random.default_rng(1)
    # (a) ровно 6930 бит в [0.005, 0.995], включая частоты ровно 0.005 и 0.995 → правило как есть
    sums = np.zeros(EB.RAW_BITS, np.int64)
    inside = np.sort(rng.choice(EB.RAW_BITS, EB.NBITS, replace=False))
    sums[inside] = rng.integers(6, 995, EB.NBITS)
    sums[inside[:2]] = [5, 995]                          # 0.005 и 0.995 — включительно
    out = np.setdiff1d(np.arange(EB.RAW_BITS), inside)
    sums[out] = rng.choice([0, 4, 996, 1000], len(out))
    bits, info = EB.select_bits(sums, n)
    f = sums / n
    assert np.array_equal(bits, np.where((f >= .005) & (f <= .995))[0]) and bits.dtype == np.int64
    assert info["rule_used"] == "legacy" and info["legacy_count"] == EB.NBITS and info["nbits"] == EB.NBITS
    # (b) по правилу не 6930 → 6930 бит с наибольшим min(f, 1 − f), при равенстве — меньший индекс; по возрастанию
    sums2 = rng.integers(0, n + 1, EB.RAW_BITS)
    sums2[:50] = 500                                     # равные лучшие
    bits2, info2 = EB.select_bits(sums2, n)
    f2 = sums2 / n
    s = np.minimum(f2, 1 - f2)
    want = np.sort(sorted(range(EB.RAW_BITS), key=lambda i: (-s[i], i))[:EB.NBITS])
    assert np.array_equal(bits2, want) and len(np.unique(bits2)) == EB.NBITS and np.all(np.diff(bits2) > 0)
    assert bits2.dtype == np.int64 and info2["rule_used"] == "top_score"
    assert info2["legacy_count"] == int(((f2 >= .005) & (f2 <= .995)).sum()) != EB.NBITS
    small, info3 = EB.select_bits(sums2, n, nbits=10)
    assert len(small) == 10 and info3["nbits"] == 10


def test_norm_coconut_reasons():
    EB._init(None)
    for ident, smi, npl, want in BANK_COCO:
        r = EB.norm_coconut((smi, npl, ident))
        if want == "keep":
            m = Chem.MolFromSmiles(smi.split(".")[0])
            assert isinstance(r, tuple) and r[0] == Chem.MolToInchiKey(m)[:14] and r[2] == ident, r
            assert r[3] == npl or (np.isnan(npl) and np.isnan(r[3]))       # NaN → 0 — при чтении CSV
            assert r[1] == Chem.MolToSmiles(m)
        else:
            assert r == want, (smi, r)
    salt = EB.norm_coconut(("CC(=O)Oc1ccccc1C(=O)O.Cl", 0.1, "x"))
    assert salt[1] == "CC(=O)Oc1ccccc1C(=O)O"               # крупнейший фрагмент
    assert EB.norm_coconut((float("nan"), 0.0, "y")) == "parse"
    assert EB.norm_coconut(("[13CH3]c1ccccc1O", 0.0, "z"))[1] == "[13CH3]c1ccccc1O"   # изотопы остаются (паритет)


def test_sdf_records_and_norm_bio(tmp_path):
    src = write_bank_sources(tmp_path, train_smiles())
    recs = list(EB.iter_records(EB.open_sdf(src["chebi"])))
    chebi = bank_chebi(train_smiles())
    assert len(recs) == len(chebi)
    mb, props = EB.parse_record(recs[0])
    assert mb.rstrip("\n").endswith("M  END") and props["ChEBI ID"] == "CHEBI:3" and props["STAR"] == "2"
    assert props["SMILES"] == "*OC(C)CC(*)=O" and props["ChEBI NAME"] == "name of CHEBI:3"
    EB._init(None)
    for rec, (sid, smi, star, want, _) in zip(recs, chebi):
        r = EB.norm_bio(("chebi", rec))
        if want.startswith("keep:"):
            assert r == (ik14(want[5:]), want[5:], sid, star), (sid, r)
        elif want in ("star_lt2", "dup", "in_coco", "in_train"):     # отсеиваются позже (build_bio)
            assert isinstance(r, tuple) and r[2] == sid and r[3] == star, (sid, r)
        else:
            assert r == want, (sid, r)
    garbage = next(rec for rec, c in zip(recs, chebi) if c[0] == "CHEBI:8")
    assert Chem.MolFromMolBlock(EB.parse_record(garbage)[0]) is None      # молблок не читается → поле SMILES
    lm = list(EB.iter_records(EB.open_sdf(src["lmsd"])))
    assert [EB.norm_bio(("lmsd", r)) for r in lm] == [(ik14(s), s, lid, -1) for lid, s, _ in bank_lmsd()]
    assert EB.norm_bio(("lmsd", "\n\nno block\n\n> <LM_ID>\nLMX\n")) == "parse"
    # без «M  END»: молблок — до первого поля; несколько $$$$ подряд и хвост без $$$$
    assert list(EB.iter_records(["a", "$$$$", "$$$$", "", "b", "> <X>", "1"])) == ["a", "\nb\n> <X>\n1"]
    assert EB.parse_record("t\n> <X>\nv1\nv2\n\n> <Y>\n\n")[1] == {"X": "v1\nv2", "Y": ""}
    bad = tmp_path / "two.zip"
    import zipfile
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("a.sdf", "x")
        zf.writestr("b.SDF", "y")
    with pytest.raises(SystemExit, match="a.sdf"):
        list(EB.open_sdf(bad))


# ------------------------------------------------------------------------------------------------ сборка целиком
def test_build_end_to_end(bank):
    out, man = bank["out"], bank["man"]
    ver = EB.verify_banks(out)
    assert set(ver) == {"coco", "bio"} and sorted(os.listdir(out)) == sorted(EB.BANK_FILES + (EB.MANIFEST,))
    bits = np.load(out / "fp_bits.npy")
    assert bits.dtype == np.int64 and bits.shape == (6930,) and np.all(np.diff(bits) > 0) and bits[-1] < 10407
    EB._init(None)
    banks = {}
    for p in ("coco", "bio"):
        fp, mass, meta = _load(out, p)
        n = len(fp)
        assert fp.dtype == np.uint8 and fp.shape == (n, 867) and fp.flags.c_contiguous and mass.dtype == np.float64
        assert np.all(np.diff(mass) >= 0) and len(set(meta["keys"])) == n == len(meta["smiles"])
        for i, s in enumerate(meta["smiles"]):                         # контракт §1.4: строка и масса — по SMILES
            m = Chem.MolFromSmiles(s)
            assert np.array_equal(fp[i], np.packbits(EB.full_fp(m)[bits])) and mass[i] == ExactMolWt(m)
            assert meta["keys"][i] == ik14(s)
        for k, v in meta.items():                                      # только примитивы Python
            assert type(v) is int if k == "nbits" else (type(v) is list and all(type(x) in (str, int, float) for x in v))
        assert not set(meta["keys"]) & VALID_TRAIN
        banks[p] = meta
    co, bi = banks["coco"], banks["bio"]
    assert not set(co["keys"]) & set(bi["keys"]) and set(co) == {"keys", "smiles", "nbits", "src_id", "np_likeness"}
    assert set(bi) == {"keys", "smiles", "nbits", "source", "src_id", "star"}
    # COCONUT: кто остался и победители дублей
    kept = {ik14(s.split(".")[0]) for _, s, _, w in BANK_COCO if w == "keep"}
    assert set(co["keys"]) == kept and len(co["keys"]) == 4
    j = co["keys"].index(ik14(BANK_IBU[0]))
    assert co["src_id"][j] == "CNP0000009.1" and co["smiles"][j] == BANK_IBU[1] and co["np_likeness"][j] == 0.9
    assert co["np_likeness"][co["keys"].index(ik14("COc1cc(C=O)ccc1O"))] == 0.0
    # bio: ChEBI 3 звезды раньше 2, ChEBI раньше LMSD, без COCONUT и train
    rows = {k: (src, sid, st) for k, src, sid, st in zip(bi["keys"], bi["source"], bi["src_id"], bi["star"])}
    assert rows == {ik14("CC(=O)O"): ("chebi", "CHEBI:6", 3), ik14("Nc1ccccc1"): ("chebi", "CHEBI:200", 3),
                    ik14("OC(=O)CCC(=O)O"): ("chebi", "CHEBI:8", 2), ik14(BANK_PALMITIC): ("chebi", "CHEBI:15756", 3),
                    ik14(BANK_OLEIC): ("lmsd", "LMFA01030002", -1)}
    # манифест
    assert man["format"] == EB.FORMAT and man["nbits"] == 6930 and man["raw_bits"] == 10407
    fb = man["fp_bits"]
    assert fb["rule_used"] == "top_score" and fb["train_structures_valid"] == 4 and fb["train_structures_failed"] == 1
    assert fb["sha256"] == hashlib.sha256((out / "fp_bits.npy").read_bytes()).hexdigest() and not fb["legacy_sha256_match"]
    # 6 различных непустых ключей (и NULLSMILESKEY1 без SMILES), 5 из них с SMILES, 4 разобраны RDKit
    assert man["train"] == {"file": "train.parquet (competition data)", "rows": len(TRAIN), "unique_inchikey14": 6,
                            "structures_with_smiles": 5, "valid_structures": 4}
    assert man["coco"]["stats"] == dict(csv_rows=11, parse=1, sanitize=0, heavy=2, charged=1, mass=1, inchikey=0,
                                        normalized=6, unique_ik14=5, in_train=1, fp_fail=0, isotopic_kept=0)
    assert man["coco"]["rows"] == 4 and man["coco"]["legacy_rows"] == 436389 and not man["coco"]["legacy_mass_sha256_match"]
    assert man["coco"]["key_recheck"] == {"checked": 4, "matched": 4} and man["bio"]["key_recheck"]["checked"] == 5
    b = man["bio"]
    assert b["rows"] == 5 and b["by_source"] == {"chebi": 4, "lmsd": 1} and b["chebi_stars"] == {"2": 1, "3": 3}
    assert b["records"] == {"chebi": 11, "lmsd": 2} and (b["in_coco"], b["in_train"], b["fp_fail"]) == (1, 1, 0)
    assert {k: v for k, v in b["drops"].items() if v} == {"dummy": 1, "isotope": 1, "no_carbon": 1, "star_lt2": 1, "dup": 2}
    for f in EB.BANK_FILES:
        assert man["files"][f]["sha256"] == hashlib.sha256((out / f).read_bytes()).hexdigest()
        assert man["files"][f]["bytes"] == (out / f).stat().st_size
    assert man["files"]["coco_fp.npy"]["shape"] == [4, 867] and man["files"]["coco_fp.npy"]["dtype"] == "|u1"
    assert man["sources"]["coconut"]["member"] == "coconut_csv-09-2026.csv" and set(man["sources"]) == {"coconut", "chebi",
                                                                                                       "lmsd"}
    assert man["licences"] == EB.LICENCES and man["builder"]["script"] == "build_e2_banks.py"
    assert man["builder"]["sha256"] == hashlib.sha256((ROOT / "scripts" / "build_e2_banks.py").read_bytes()).hexdigest()
    assert set(man["versions"]) == {"python", "numpy", "pandas", "pyarrow", "rdkit"}


def test_jobs_deterministic(bank, tmp_path):
    _main(bank["train"], bank["src"], tmp_path / "j2", "--jobs", "2")
    for f in EB.BANK_FILES:
        assert (tmp_path / "j2" / f).read_bytes() == (bank["out"] / f).read_bytes(), f


def test_coconut_pins(bank, tmp_path):
    """Закрепы CSV-члена COCONUT из --sources-json: совпали — сборка идёт, нет — SystemExit до разбора."""
    import zipfile
    with zipfile.ZipFile(bank["src"]["coconut"]) as zf:
        data = zf.read("coconut_csv-09-2026.csv")
    good = {"coconut": {"member_bytes": len(data), "member_sha256": hashlib.sha256(data).hexdigest(), "url": "u"}}
    (tmp_path / "good.json").write_text(json.dumps(good))
    man = _main(bank["train"], bank["src"], tmp_path / "ok", "--jobs", "1", "--sources-json", str(tmp_path / "good.json"))
    assert man["sources"]["coconut"]["url"] == "u" and man["sources"]["coconut"]["member_sha256_read"] == \
        good["coconut"]["member_sha256"]
    bad = {"coconut": dict(good["coconut"], member_sha256="0" * 64)}
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="member_sha256"):
        _main(bank["train"], bank["src"], tmp_path / "bad", "--jobs", "1", "--sources-json", str(tmp_path / "bad.json"))


def test_manifest_only_after_verify(bank, tmp_path, monkeypatch):
    """Манифест появляется только после verify_banks: проверка идёт по .tmp, провал оставляет out без
    e2banks_manifest.json (старый из прошлого прогона тоже удалён) — банк не примет ни один потребитель."""
    out = tmp_path / "o"
    out.mkdir()
    (out / EB.MANIFEST).write_text('{"stale": true}')
    seen, verify = {}, EB.verify_banks

    def fail(o, nbits=EB.NBITS, recheck=200, manifest=None):
        seen.update(final=(pathlib.Path(o) / EB.MANIFEST).exists(), tmp=pathlib.Path(manifest).name)
        verify(o, nbits, recheck, manifest=manifest)                   # настоящая проверка по .tmp проходит
        raise AssertionError("контракт банков нарушен (тест)")

    monkeypatch.setattr(EB, "verify_banks", fail)
    with pytest.raises(AssertionError, match="тест"):
        _main(bank["train"], bank["src"], out, "--jobs", "1")
    assert seen == {"final": False, "tmp": EB.MANIFEST + ".tmp"}
    assert not (out / EB.MANIFEST).exists() and (out / (EB.MANIFEST + ".tmp")).is_file()
    assert all((out / f).is_file() for f in EB.BANK_FILES)
    monkeypatch.undo()
    _main(bank["train"], bank["src"], out, "--jobs", "1")                   # повтор в тот же out — чисто
    assert sorted(os.listdir(out)) == sorted(EB.BANK_FILES + (EB.MANIFEST,))
    assert (out / EB.MANIFEST).read_bytes() != b'{"stale": true}'


def _remanifest(out):
    m = json.loads((out / EB.MANIFEST).read_text())
    m["files"] = {f: EB.file_record(out / f) for f in EB.BANK_FILES}
    (out / EB.MANIFEST).write_text(json.dumps(m))


def _dump(out, p, meta, protocol=4):
    with open(out / f"{p}_meta.pkl", "wb") as f:
        pickle.dump(meta, f, protocol=protocol)


@pytest.mark.parametrize("case,match", [("dup_key", "повторяются"), ("coco_in_bio", "и в coco, и в bio"),
                                        ("fp_row", "fp_and_mass"), ("padding", "выравнивания"),
                                        ("mass_order", "не по возрастанию"), ("edited", "sha256")])
def test_verify_rejects(bank, tmp_path, case, match):
    out = tmp_path / "b"
    shutil.copytree(bank["out"], out)
    EB.verify_banks(out)
    fp, mass, co = _load(out, "coco")
    if case == "dup_key":
        co["keys"][1] = co["keys"][0]
        _dump(out, "coco", co)
    elif case == "coco_in_bio":
        bi = _load(out, "bio")[2]
        bi["keys"][0] = co["keys"][0]
        _dump(out, "bio", bi)
    elif case == "fp_row":
        fp[0, 0] ^= 0x80
        np.save(out / "coco_fp.npy", fp)
    elif case == "padding":
        fp[0, -1] |= 1
        np.save(out / "coco_fp.npy", fp)
    elif case == "mass_order":
        mass[[0, -1]] = mass[[-1, 0]]
        np.save(out / "coco_mass.npy", mass)
    elif case == "edited":
        _dump(out, "coco", co, protocol=2)               # то же содержимое, другие байты; манифест прежний
    if case != "edited":
        _remanifest(out)
    with pytest.raises(AssertionError, match=match):
        EB.verify_banks(out)


# ------------------------------------------------------------------------------------------------ потребители
def test_consumers_accept_banks(bank):
    pytest.importorskip("torch")
    import build_pv_fpdata as B
    t = pq.read_table(bank["train"]).to_pandas()
    ik = np.asarray(t["inchikey14"].tolist(), dtype=object)
    smi = np.asarray(t["normalized_smiles"].tolist(), dtype=object)
    P = B.build_pool(ik, smi, coco=bank["out"], bio=bank["out"], jobs=1)
    man = bank["man"]
    assert P["nbits"] == 6930 and P["fp"].shape[1] == 867
    assert P["n_coco"] == man["coco"]["rows"] and P["n_bio"] == man["bio"]["rows"]
    assert P["n_train_fp"] == man["train"]["valid_structures"] and P["n_train_fail"] == 1
    assert len(P["keys"]) == man["coco"]["rows"] + man["bio"]["rows"] + man["train"]["valid_structures"]
    assert set(P["keys"]) >= VALID_TRAIN and np.all(np.diff(P["mass"]) >= 0)


def _e006_src() -> pathlib.Path | None:
    for p in (os.environ.get("CASMI_E006_SRC"), config.artifacts_dir() / "kaggle" / "e006_src" / E006_NAME):
        if p and pathlib.Path(p).is_file():
            return pathlib.Path(p)
    return None


ENGINE_SCRIPT = r'''
import json, sys
import numpy as np
from casmi import e2rows as R
import build_e2_banks as EB


def main():
    src, eng_dir, inp, train, out = sys.argv[1:6]
    R.write_engine(eng_dir, R.engine_sources(src))
    E = R.import_engine(eng_dir)
    E.ROOTS = [inp]
    E._g.clear()
    import pyarrow.parquet as pq
    t = pq.read_table(train).to_pandas()
    smis = [s for s in t["normalized_smiles"].tolist() if isinstance(s, str)]
    EB._init(E.find("fp_bits.npy"))
    same = []
    for s in smis + ["CCCCCCCCCCCCCCCC(=O)O"]:
        a, b = E.fp_and_mass(s), EB.fp_and_mass(s)
        same.append(a is None and b is None or (a is not None and b is not None and a[0].tobytes() == b[0].tobytes()
                                                and a[1] == b[1]))
    P = E.build_pool({"ik": np.asarray(t["inchikey14"].tolist(), dtype=object),
                      "smi": np.asarray(t["normalized_smiles"].tolist(), dtype=object)}, 1)
    E.POOL = P
    json.dump(dict(same=same, n=int(len(P["keys"])), width=int(E.pool_fps([0]).shape[1]), find=E.find("coco_fp.npy"),
                   sorted=bool(np.all(np.diff(P["mass"]) >= 0))), open(out, "w"))


if __name__ == "__main__":
    main()
'''


def test_engine_reads_banks(bank, tmp_path):
    """Движок E006 (ENG_FILES без изменений) на наших банках: fp_and_mass ≡ наш рецепт, build_pool = coco + bio + новые
    структуры train, ширина pool_fps 6930. Отдельным процессом (модуль casmi_engine импортируется один раз на процесс)."""
    src = _e006_src()
    if src is None:
        pytest.skip("нет скачанного E006 ($CASMI_E006_SRC)")
    bdir = tmp_path / "input" / "notebooks" / "u" / "casmi-e2banks"
    shutil.copytree(bank["out"], bdir)
    (tmp_path / "eng_check.py").write_text(ENGINE_SCRIPT)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "scripts"), str(ROOT / "src")]))
    r = subprocess.run([sys.executable, str(tmp_path / "eng_check.py"), str(src), str(tmp_path / "eng"),
                        str(tmp_path / "input"), str(bank["train"]), str(tmp_path / "res.json")],
                       env=env, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((tmp_path / "res.json").read_text())
    man = bank["man"]
    assert all(res["same"]) and res["width"] == 6930 and res["sorted"] and res["find"] == str(bdir / "coco_fp.npy")
    assert res["n"] == man["coco"]["rows"] + man["bio"]["rows"] + man["train"]["valid_structures"]


# ------------------------------------------------------------------------------------------------ кернел
def _consts(run_py: str) -> dict:
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(run_py).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("BUILD_ARGV", "SOURCES", "CFG")}


def test_kernel_builder(tmp_path):
    d = KB.main(["--user", "u", "--root", str(tmp_path)])
    assert d == tmp_path / "casmi-e2banks"
    meta = json.loads((d / "kernel-metadata.json").read_text())
    assert meta == {"id": "u/casmi-e2banks", "title": "casmi-e2banks", "code_file": "run.py", "language": "python",
                    "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                    "enable_internet": True, "dataset_sources": ["u/rdkit-wheel", "metric/rdkit-2026-3-3-wheel"],
                    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "kernel_sources": [],
                    "model_sources": [], "docker_image": KB.GOOD_IMAGE}
    assert not set(meta["dataset_sources"]) & set(EB.THIRD_PARTY)
    run = (d / "run.py").read_text()
    compile(run, "run.py", "exec")
    c = _consts(run)
    assert c["SOURCES"] == {"build_e2_banks.py": (ROOT / "scripts" / "build_e2_banks.py").read_text()}
    assert c["BUILD_ARGV"] == ["--user", "u"] and c["CFG"]["outputs"] == sorted(EB.BANK_FILES + (EB.MANIFEST,))
    s = c["CFG"]["sources"]
    assert c["CFG"]["nbits"] == 6930 and c["CFG"]["manifest"] == "e2banks_manifest.json"
    assert s["coconut"]["bytes"] == 247982286 and s["coconut"]["member_bytes"] == 699943510
    assert s["coconut"]["member_sha256"].startswith("1360a7f3") and s["chebi"]["bytes"] == 145814280
    assert "/rel255/" in s["chebi"]["url"] and "bytes" not in s["lmsd"] and s["lmsd"]["file"] == "LMSD.sdf.zip"
    KB.main(["--user", "u", "--root", str(tmp_path / "np"), "--no-pins", "--public", "--nbits", "96", "--lmsd-url", "x"])
    run2 = (tmp_path / "np" / "casmi-e2banks" / "run.py").read_text()
    c2 = _consts(run2)
    assert not any(k in v for v in c2["CFG"]["sources"].values() for k in KB.PINS) and c2["CFG"]["nbits"] == 96
    assert c2["CFG"]["sources"]["lmsd"]["url"] == "x" and "--root" not in c2["BUILD_ARGV"]
    assert json.loads((tmp_path / "np" / "casmi-e2banks" / "kernel-metadata.json").read_text())["is_private"] is False


def _run_kernel(kdir, comp, src, work):
    env = dict(os.environ, BANKS_INPUT=str(comp.parent), BANKS_OUT=str(work / "out"), BANKS_TMP=str(work / "tmp"),
               BANKS_SRC=str(src))
    return subprocess.run([sys.executable, str(kdir / "run.py")], env=env, capture_output=True, text=True, cwd=work)


def test_kernel_runs_locally(bank, tmp_path):
    kd = KB.main(["--user", "u", "--root", str(tmp_path / "k"), "--no-pins"])
    comp = tmp_path / "input" / "competition"
    shutil.copytree(bank["dir"] / "comp", comp)
    srcdir = bank["src"]["coconut"].parent
    r = _run_kernel(kd, comp, srcdir, tmp_path)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "E2BANKS VERDICT OK" in r.stdout and "coco 4 (prvsiyan 436389" in r.stdout
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == sorted(EB.BANK_FILES + (EB.MANIFEST,))       # исходники и train — не в выходе
    man = json.loads((out / EB.MANIFEST).read_text())
    for name, p in bank["src"].items():
        rec = man["sources"][name]
        assert rec["offline"] is True and rec["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert rec["bytes"] == p.stat().st_size and rec["file"] == p.name
    for f in EB.BANK_FILES:                                # тот же результат, что сборщик напрямую
        assert (out / f).read_bytes() == (bank["out"] / f).read_bytes(), f
    # закрепы по умолчанию: синтетический COCONUT — не тот выпуск → громкий отказ до сборки
    kd2 = KB.main(["--user", "u", "--root", str(tmp_path / "k2")])
    w2 = tmp_path / "w2"
    w2.mkdir()
    r2 = _run_kernel(kd2, comp, srcdir, w2)
    assert r2.returncode != 0 and "закреплённым" in r2.stderr and "coconut" in r2.stderr
    assert not (w2 / "out" / "coco_fp.npy").exists()


def test_banks_folder_fresh(tmp_path):
    """Папка artifacts/kaggle/casmi-e2banks совпадает со свежей сборкой по её BUILD_ARGV (код в run.py — текущий)."""
    d = config.artifacts_dir() / "kaggle" / KB.SLUG
    if not (d / "run.py").is_file():
        pytest.skip("папки casmi-e2banks нет")
    argv = _consts((d / "run.py").read_text())["BUILD_ARGV"]
    fresh = KB.main([*argv, "--root", str(tmp_path)])
    for f in ("run.py", "kernel-metadata.json"):
        assert (fresh / f).read_bytes() == (d / f).read_bytes(), f"{d.name}/{f} устарел: пересобери"
