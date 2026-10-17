"""Трек A (класс 3): правила правок R1 (casmi.gen3.edits) — валидность, сдвиг формулы, замкнутость, дедуп, перебор."""
from __future__ import annotations

import pytest

pytest.importorskip("rdkit")

from casmi.e1 import chem, derive  # noqa: E402
from casmi.gen3 import edits  # noqa: E402


def key(s):
    return chem.score_key(chem.standardize_smiles(s))


def test_r1_rules_fire_with_declared_formula_delta():
    res = edits.check_rules(edits.R1)
    assert all(v == "ok" for v in res.values()), {k: v for k, v in res.items() if v != "ok"}
    assert len(edits.R1) >= 85


def test_r0_audit_findings():
    """Находки аудита R0, ради которых R1 их переопределяет."""
    res = edits.check_rules(edits.R0)
    assert "сдвиг" in res["carboxyl_CH3"]                    # CH3 → COOH объявлен +O2 вместо +O2 −H2
    assert "сдвиг" in res["demalonyl"] and "сдвиг" in res["desulfate"]   # шаблон совпадает «задом наперёд»
    hexoside = "OCC1OC(Oc2ccccc2)C(O)C(O)C1O"
    from rdkit import Chem
    m = Chem.MolFromSmiles(hexoside)
    assert derive.apply_transform(m, "depentose")             # R0: «пентоза» снимается с гексозида
    assert not edits.apply_rule(m, "depentose", edits.R1)     # R1: шаблон со счётчиками H


def test_every_rule_has_inverse_and_closure_on_probe():
    assert all(n in edits.INVERSE for n in edits.R1)
    assert all(inv in edits.R1 for v in edits.INVERSE.values() for inv in v)
    bad = []
    for name, probe in edits.PROBES.items():
        if name not in edits.R1:
            continue
        c = edits.closure_check(probe, edits.R1)
        if not c.get(name, False):
            bad.append(name)
    assert not bad, bad


def test_derive_r_products_valid_unique_formula_consistent():
    parent = "O=C(O)c1ccccc1O"                                 # салициловая кислота
    target = "COc1ccccc1C(=O)O"                                # 2-метоксибензойная: O-метил (C8H8O3)
    pm = chem.mol_props(chem.standardize_smiles(parent))[1]
    tm = chem.mol_props(chem.standardize_smiles(target))[1]
    prods = edits.derive_r(parent, tm - pm, tol=0.003)
    keys = [p["key"] for p in prods]
    assert len(keys) == len(set(keys)) and key(parent) not in keys
    assert key(target) in keys and key("COC(=O)c1ccccc1O") in keys      # метиловый эфир — изомер той же формулы
    for p in prods:
        assert chem.score_key(p["smiles"]) == p["key"] and abs(p["mass"] - tm) <= 0.003
        assert chem.mol_props(p["smiles"])[0] == p["formula"]
    ex = edits.derive_r(parent, tm - pm, tol=0.003, exclude_keys={key(target)})
    assert key(target) not in {p["key"] for p in ex}
    assert edits.derive_r("not smiles", 14.0) == []


def test_r1_closes_r0_gaps():
    """Родственник в базе — кофеоиловый эфир (хлорогеновая кислота), истинная — хинная кислота: R0 не снимает кофеоил."""
    parent = "O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O"
    truth = "O=C(O)C1(O)CC(O)C(O)C(O)C1"
    d = chem.mol_props(truth)[1] - chem.mol_props(parent)[1]
    r0 = {key(s) for s in derive.derive(parent, d, tol=0.004, max_steps=2, max_per_analog=300)}
    r1 = {p["key"] for p in edits.derive_r(parent, d, tol=0.004)}
    assert key(truth) not in r0 and key(truth) in r1


def test_matching_singles_first_and_ordered_pairs():
    d = edits.delta_mass(dict(C=1, H=2)) + edits.delta_mass(dict(O=1))       # +CH2 +O
    m = edits.matching(d, 0.002, 2)
    assert all(len(c) == 1 for c in m[:sum(len(c) == 1 for c in m)])
    assert ("hydroxyl_arom", "methyl_O") in m and ("methyl_O", "hydroxyl_arom") in m
    assert ("methoxy_arom",) in m


def test_neighbors_one_step():
    nb = edits.neighbors("COc1ccccc1O")
    assert key("Oc1ccccc1O") in nb and nb[key("Oc1ccccc1O")][1] in ("demethyl_O", "demethoxy")
    assert key("COc1ccccc1O") not in nb
