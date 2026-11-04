"""Офлайн-ключи дампа PSEUDO / BENCH (scripts/pseudo_keys.py): ячейки ноутбука (metric_identity, _form2) из .ipynb,
дозаполнение пустых key / ident / formula (бесплатный key = ident[0] без стереометок, пул spawn), постоянный кэш,
проверки версии RDKit и sha chem.py, склейка шардов, CLI. Синтетический ноутбук — те же определения, что в E006;
реальный E006 и дамп m4 псевдотеста — если есть."""
from __future__ import annotations

import copy
import json
import os
import pathlib
import random
import sys

import pytest

pytest.importorskip("rdkit")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo_keys as pk  # noqa: E402

from casmi.e1 import chem  # noqa: E402

IDENT_CELL = '''from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()
def canonicalize_smiles_to_ik14(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_tautomer_canonicalizer.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None
def heavy_atom_composition(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'H':
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return tuple(sorted(counts.items()))
@lru_cache(maxsize=150000)
def metric_identity(smiles):
    key = canonicalize_smiles_to_ik14(smiles)
    return (key, heavy_atom_composition(smiles)) if key else None
'''
FUSE_CELL = '''ALPHA, KRR = 0.6, 3.0
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF2
from rdkit import Chem as _Ch2
def _form2(s):
    try:
        return _CMF2(_Ch2.MolFromSmiles(s))
    except Exception:
        return s
def fuse2(v_smis, e_smis, e_keys, n=40):
    return v_smis
PREFUSION_LISTS = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv('submission.csv').itertuples()}
'''
E006 = pk.E006_NB
M4P = pathlib.Path(os.environ.get("CASMI_PSEUDO_M4P") or "/tmp/claude-1002/-home-ashot-Documents-casmi/"
                   "1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/w4out/m4p/pseudo_dump.json")


def write_nb(path, cells):
    nb = {"cells": [{"cell_type": "code", "source": c.splitlines(keepends=True), "metadata": {}, "outputs": [],
                     "execution_count": None} for c in cells] + [{"cell_type": "markdown", "source": ["# x"],
                                                                 "metadata": {}}]}
    path.write_text(json.dumps(nb))
    return path


@pytest.fixture
def nb(tmp_path):
    return write_nb(tmp_path / "nb.ipynb", ["import os\n", FUSE_CELL, IDENT_CELL])


_G: dict = {}
exec(IDENT_CELL, _G)


def truth(s):
    """(score_key, ident как в json дампа) — эталон тех же функций."""
    ident = _G["metric_identity"](s)
    return chem.score_key(s), (json.loads(json.dumps(ident)) if ident else None)


def mk_dump():
    """Таблица smiles как у offline-дампа: часть полей посчитал кернел, остальное — пусто."""
    ik = lambda s: truth(s)[1]                                                 # noqa: E731
    S = {
        "CCO": dict(key=None, formula="C2H6O", ident=None),                    # ничего не посчитано
        "C[C@H](N)C(=O)O": dict(key=None, formula="C3H7NO2", ident=ik("C[C@H](N)C(=O)O")),   # стерео: score_key
        "CC(=O)O": dict(key=None, formula="C2H4O2", ident=ik("CC(=O)O")),      # без стереометок: key = ident[0]
        "Oc1ccccc1": dict(key=chem.score_key("Oc1ccccc1"), formula="C6H6O", ident=None),
        "not_a_smiles": dict(key=None, formula=None, ident=None),              # не разбирается
        "CCN": dict(key=chem.score_key("CCN"), formula="C2H7N", ident=ik("CCN")),            # полный
        "O=c1cccc[nH]1": dict(key=None, formula=None, ident=None),
    }
    return dict(lists={"submission.csv": {"m1": list(S)}}, smiles=S, consts={"ALPHA": 0.6},
                meta=dict(keys_mode="offline", chem_sha256=pk.sha256(pk.CHEM_PY), rdkit="2026.03.3"))


def test_notebook_sources(nb, tmp_path):
    ident_src, form_src = pk.notebook_sources(nb)
    assert ident_src == IDENT_CELL
    assert "def _form2" in form_src and "pd.read_csv" not in form_src and "def fuse2" not in form_src
    g, f = {}, {}
    exec(ident_src, g)
    exec(form_src, f)
    assert f["_form2"]("CCO") == "C2H6O" and f["_form2"]("not_a_smiles") == "not_a_smiles"
    assert g["metric_identity"]("OCC") == ("LFQSCWFLJHTTHZ", (("C", 2), ("O", 1)))
    with pytest.raises(ValueError, match="по одной"):
        pk.notebook_sources(write_nb(tmp_path / "two.ipynb", [FUSE_CELL, IDENT_CELL, IDENT_CELL]))
    # сборка --pseudo / --bench: обёртка PSEUDO-IDENT после ячейки метрики (прежняя — вторым def без lru_cache) —
    # берётся ячейка метрики
    import prepare_kaggle_e006 as builder
    assert pk.IDENT_AT == builder.PSEUDO_IDENT_AT and pk.IDENT_AT in IDENT_CELL
    old_wrap = ("PSEUDO_IDENT = {}\n_pseudo_metric_identity = metric_identity\ndef metric_identity(smiles):\n"
                "    out = _pseudo_metric_identity(smiles)\n    PSEUDO_IDENT[smiles] = out\n    return out\n")
    for wrap in (builder.PSEUDO_IDENT_CELL, old_wrap):
        bench = write_nb(tmp_path / "bench.ipynb", [FUSE_CELL, IDENT_CELL, wrap])
        assert pk.notebook_sources(bench)[0] == IDENT_CELL


@pytest.mark.skipif(not E006.is_file(), reason="нет скачанного E006")
def test_notebook_sources_e006():
    ident_src, form_src = pk.notebook_sources(E006)
    g, f = {}, {}
    exec(ident_src, g)
    exec(form_src, f)
    assert g["metric_identity"]("CC(O)=CC(C)=O") == g["metric_identity"]("CC(=O)CC(C)=O")   # таутомеры
    assert f["_form2"]("CC(=O)Nc1ccc(O)cc1") == "C8H9NO2"


def test_fill_and_cache(nb, tmp_path):
    d = mk_dump()
    cache = tmp_path / "kc.parquet"
    st = pk.fill(d, jobs=1, cache_path=cache, nb_path=nb, log=lambda *a, **k: None)
    assert (st["complete"], st["free"], st["cache"], st["computed"]) == (1, 1, 0, 5)
    S = d["smiles"]
    for s in ("CCO", "C[C@H](N)C(=O)O", "CC(=O)O", "Oc1ccccc1", "O=c1cccc[nH]1"):
        k, i = truth(s)
        assert (S[s]["key"], S[s]["ident"]) == (k, i), s
        assert S[s]["formula"] is not None
    assert S["not_a_smiles"] == dict(key=None, formula="not_a_smiles", ident=None)
    assert S["O=c1cccc[nH]1"]["ident"][0] == truth("Oc1ccccn1")[1][0]             # ключ метрики таутомера
    assert d["meta"]["keys_filled"]["computed"] == 5 and d["meta"]["keys_mode"] == "offline"
    import pseudo_eval as pe                                                      # отметка снимает запрет Replay
    with pytest.raises(ValueError, match="pseudo_keys"):
        pe.Replay(dict(mk_dump(), sources={}))
    # второй дамп с теми же SMILES — всё из кэша, RDKit не нужен
    d2 = mk_dump()
    st2 = pk.fill(d2, jobs=1, cache_path=cache, nb_path=nb, log=lambda *a, **k: None)
    assert (st2["cache"], st2["computed"], st2["free"]) == (6, 0, 0) and d2["smiles"] == S
    # кэш другого chem.py — ошибка
    # --strict: score_key считается и без стереометок, кэш не читается
    d3 = mk_dump()
    st3 = pk.fill(d3, jobs=1, cache_path=cache, nb_path=nb, strict=True, log=lambda *a, **k: None)
    assert (st3["free"], st3["cache"], st3["computed"]) == (0, 0, 6) and d3["smiles"] == S
    # кэш другого chem.py / других ячеек ноутбука — ошибка
    prov = {k: v for k, v in d["meta"]["keys_filled"].items() if k.endswith("sha256") or k == "rdkit"}
    for k in prov:
        pk.save_cache(cache, {"C": ("K", None, "CH4")}, dict(prov, **{k: "0" * 64}))
        with pytest.raises(RuntimeError, match=k):
            pk.fill(mk_dump(), jobs=1, cache_path=cache, nb_path=nb, log=lambda *a, **k: None)


def test_cache_provenance(nb, tmp_path):
    """В кэш — посчитанное здесь; ключи кернела — только той же версии RDKit (meta.rdkit) и без расхождений --check."""
    cache = tmp_path / "kc.parquet"
    d = mk_dump()
    d["meta"]["rdkit"] = "2025.09.1"                                          # кернел другой версии RDKit
    st = pk.fill(d, jobs=1, cache_path=cache, nb_path=nb, log=lambda *a, **k: None)
    assert st["cached_new"] == 3                                              # CCO, not_a_smiles, O=c1cccc[nH]1
    assert set(pk.load_cache(cache, {})) == {"CCO", "not_a_smiles", "O=c1cccc[nH]1"}
    d = mk_dump()
    d["smiles"]["CCN"]["key"] = "XXXXXXXXXXXXXX"                              # кернел ошибся: --check находит
    st = pk.fill(d, jobs=1, cache_path=tmp_path / "kc2.parquet", nb_path=nb, check=5, log=lambda *a, **k: None)
    assert st["check_bad"] == 1 and st["cached_new"] == 0 and not (tmp_path / "kc2.parquet").exists()


def test_fill_guards(nb, monkeypatch):
    d = mk_dump()
    d["meta"]["chem_sha256"] = "f" * 64
    with pytest.raises(RuntimeError, match="chem.py"):
        pk.fill(d, jobs=1, nb_path=nb, log=lambda *a, **k: None)
    d = mk_dump()                                                                # старый дамп: sha из PC_E1
    d.pop("meta")
    d["consts"]["PC_E1"] = {"code_sha256": {"chem.py": "e" * 64}}
    with pytest.raises(RuntimeError, match="chem.py"):
        pk.fill(d, jobs=1, nb_path=nb, log=lambda *a, **k: None)
    import rdkit
    monkeypatch.setattr(rdkit, "__version__", "2025.09.1")
    with pytest.raises(RuntimeError, match="2026.3.3"):
        pk.fill(mk_dump(), jobs=1, nb_path=nb, log=lambda *a, **k: None)


def test_fill_accepts_upstream_chem(nb):
    """Кернел без --e1-own: chem.py — файл ahmed (пин ahmed_sha.json); порт — тот же код с шапкой в 3 строки."""
    pins = json.load(open(ROOT / "scripts" / "ahmed_sha.json"))["datasets"]
    d = mk_dump()
    d["meta"]["chem_sha256"] = pins["ahmedberatozer/casmi26-v4b-models"]["files"]["code/casmi/chem.py"]["sha256"]
    pk.fill(d, jobs=1, nb_path=nb, log=lambda *a, **k: None)
    assert d["meta"]["keys_filled"] and d["smiles"]["O=c1cccc[nH]1"]["ident"]


def test_fill_pool_spawn(nb):
    """Пул spawn (initializer грузит chem.py и ячейки) — то же, что в одном процессе; --check сверяет полные."""
    d1, d2 = mk_dump(), mk_dump()
    pk.fill(d1, jobs=1, nb_path=nb, log=lambda *a, **k: None)
    st = pk.fill(d2, jobs=2, nb_path=nb, check=5, log=lambda *a, **k: None)
    assert d1["smiles"] == d2["smiles"] and st["check"] == 1 and st["check_bad"] == 0


def test_concat_dumps():
    a, b = mk_dump(), mk_dump()
    b["lists"] = {"submission.csv": {"m2": ["CCO"]}, "engine": {"m2": ["CCN"]}}
    a["smiles"]["CCO"]["key"] = "LFQSCWFLJHTTHZ"                                 # в одном шарде посчитано
    b["smiles"]["Oc1ccccc1"]["ident"] = ["ISWSIDIOOBJBQZ", [["C", 6], ["O", 1]]]
    a["ice"], b["ice"] = {"m1": {"CCO": 1.0}}, {"m2": {}}
    b["eng_keys"] = {"m2": ["k"]}
    a["meta"]["keys_filled"] = {"computed": 3}
    m = pk.concat_dumps([a, b])
    assert m["lists"]["submission.csv"] == {"m1": list(a["smiles"]), "m2": ["CCO"]}
    assert m["lists"]["engine"] == {"m2": ["CCN"]} and m["ice"] == {"m1": {"CCO": 1.0}, "m2": {}}
    assert m["eng_keys"] == {"m2": ["k"]} and "keys_filled" not in m["meta"]
    assert m["smiles"]["CCO"]["key"] == "LFQSCWFLJHTTHZ" and m["smiles"]["Oc1ccccc1"]["ident"][0] == "ISWSIDIOOBJBQZ"
    for broken in ("consts", "lists", "smiles", "meta"):
        x, y = mk_dump(), copy.deepcopy(b)
        if broken == "consts":
            y["consts"]["ALPHA"] = 0.5
        elif broken == "lists":
            y["lists"]["submission.csv"]["m1"] = ["CCO"]
        elif broken == "smiles":
            x["smiles"]["CCO"]["key"], y["smiles"]["CCO"]["key"] = "A", "B"
        else:
            y["meta"]["bench"] = True
        with pytest.raises(ValueError, match="шарды расходятся"):
            pk.concat_dumps([x, y])
    y = copy.deepcopy(b)
    y.pop("consts")
    with pytest.raises(ValueError, match="не во всех"):
        pk.concat_dumps([mk_dump(), y])


def test_cli(nb, tmp_path, capsys):
    a, b = mk_dump(), mk_dump()
    b["lists"] = {"submission.csv": {"m2": ["CCO"]}}
    for n, d in (("a", a), ("b", b)):
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
        (tmp_path / f"{n}_final.json").write_text(json.dumps({"lists": {"final": {f"m{1 + (n == 'b')}": ["CCO"]}}}))
    common = ["--jobs", "1", "--nb", str(nb), "--cache", str(tmp_path / "kc.parquet")]
    with pytest.raises(SystemExit):
        pk.main(["--dump", str(tmp_path / "a.json"), str(tmp_path / "b.json")] + common)   # нет --out
    pk.main(["--dump", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "m.json"),
             "--final", str(tmp_path / "a_final.json"), str(tmp_path / "b_final.json"), "--final-out",
             str(tmp_path / "m_final.json")] + common)
    m = json.load(open(tmp_path / "m.json"))
    assert set(m["lists"]["submission.csv"]) == {"m1", "m2"} and m["meta"]["keys_filled"]["computed"] == 5
    assert json.load(open(tmp_path / "m_final.json")) == {"lists": {"final": {"m1": ["CCO"], "m2": ["CCO"]}}}
    assert (tmp_path / "kc.parquet").is_file() and not list(tmp_path.glob("*.tmp"))
    # на месте; --dry-run ничего не пишет; --check с расхождением — ошибка
    pk.main(["--dump", str(tmp_path / "a.json")] + common)
    a2 = json.load(open(tmp_path / "a.json"))
    assert a2["smiles"] == m["smiles"] and a2["meta"]["keys_filled"]["cache"] == 6
    before = (tmp_path / "m.json").read_bytes()
    pk.main(["--dump", str(tmp_path / "m.json"), "--dry-run", "--check", "10"] + common)
    assert (tmp_path / "m.json").read_bytes() == before
    bad = json.loads(before)
    bad["smiles"]["CCN"]["key"] = "XXXXXXXXXXXXXX"
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="расхождений"):
        pk.main(["--dump", str(tmp_path / "bad.json"), "--dry-run", "--check", "10"] + common)
    assert "pseudo_keys" in capsys.readouterr().out
    # rank2_applied итогов шардов переносится; разный — ошибка (один режим rank2 на склейку)
    for n, ok in (("a", False), ("b", False)):
        f = json.loads((tmp_path / f"{n}_final.json").read_text())
        (tmp_path / f"{n}_final.json").write_text(json.dumps(dict(f, rank2_applied=ok)))
    args = ["--dump", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out", str(tmp_path / "m.json"),
            "--final", str(tmp_path / "a_final.json"), str(tmp_path / "b_final.json"), "--final-out",
            str(tmp_path / "m_final.json")] + common
    pk.main(args)
    assert json.load(open(tmp_path / "m_final.json"))["rank2_applied"] is False
    (tmp_path / "b_final.json").write_text(json.dumps({"lists": {"final": {"m2": ["CCO"]}}, "rank2_applied": True}))
    with pytest.raises(SystemExit, match="rank2_applied"):
        pk.main(args)


@pytest.mark.skipif(not (M4P.is_file() and E006.is_file()), reason="нет дампа m4 псевдотеста или E006")
def test_real_dump_parity(tmp_path):
    """Офлайн-ключи = ключи кернела m4 (RDKit 2026.3.3, тот же chem.py): поля обнулены у случайных коротких SMILES."""
    d = json.load(open(M4P))
    orig = copy.deepcopy(d["smiles"])
    rng = random.Random(3)
    sample = rng.sample(sorted(s for s in d["smiles"] if len(s) < 45), 30)
    for j, s in enumerate(sample):
        d["smiles"][s]["key"] = None
        if j % 2:
            d["smiles"][s]["ident"] = None
    d["meta"] = dict(keys_mode="offline")
    st = pk.fill(d, jobs=1, nb_path=E006, log=lambda *a, **k: None)
    assert st["computed"] + st["free"] >= 30
    assert [s for s in sample if d["smiles"][s] != orig[s]] == []
