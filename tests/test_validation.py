import numpy as np
import pandas as pd
import pytest

from casmi import io, metric, validation
from casmi.adducts import PROTON, formula_mass
from helpers import make_cache

# Изомеры C7H8N4O2 (одна масса) + кофеин
WORLD = {
    "theobromine": ("Cn1cnc2c1c(=O)[nH]c(=O)n2C", "C7H8N4O2"),
    "paraxanthine": ("Cn1cnc2c1c(=O)n(C)c(=O)[nH]2", "C7H8N4O2"),
    "theophylline": ("Cn1c(=O)c2[nH]cnc2n(C)c1=O", "C7H8N4O2"),
    "caffeine": ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "C8H10N4O2"),
}


def build_world():
    rows, peaks = [], []
    for j, (name, (smi, formula)) in enumerate(WORLD.items()):
        key = metric.metric_ik14(smi)
        pmz = formula_mass(formula) + PROTON
        frag = [60.0 + 10 * j, 70.5 + 10 * j, 83.25 + 10 * j]  # у каждой структуры свои фрагменты
        for r in range(3):
            raw = "TAUTOMERVARIANT" if (name == "theobromine" and r == 2) else key  # тот же ключ метрики
            rows.append({io.C_IK14: raw, io.C_SMILES: smi, io.C_ADDUCT: "[M+H]+", io.C_PMZ: pmz,
                         io.C_FORMULA: formula, io.C_LIB: "enveda-180"})
            peaks.append((frag, [1.0, 0.5, 0.25]))
    rows = pd.DataFrame(rows)
    cache = make_cache(rows, peaks)
    keys = np.array([metric.metric_ik14(s) for s in rows[io.C_SMILES]], dtype=object)
    # запрос — строка 0 теобромина
    q = rows.iloc[[0]].copy()
    q.index = pd.Index([0], name="row_id")
    q[io.C_MOL] = "t_0"
    q["metric_key"] = keys[0]
    q[io.C_MZ] = [peaks[0][0]]
    q[io.C_INT] = [peaks[0][1]]
    split = validation.Split("t", q, {"t_0": WORLD["theobromine"][0]})
    return cache, keys, split


def test_mode_masks():
    cache, keys, split = build_world()
    a, extra_a = validation.mode_masks(cache, keys, split, "a")
    assert not a[0] and a[1:].all() and extra_a is None
    b, extra_b = validation.mode_masks(cache, keys, split, "b")
    assert not b[:3].any() and b[3:].all()  # включая строку с другим inchikey14, но тем же ключом метрики
    assert set(extra_b[io.C_IK14]) == {keys[0], "TAUTOMERVARIANT"}
    assert set(extra_b["metric_key"]) == {keys[0]}
    c, extra_c = validation.mode_masks(cache, keys, split, "c")
    assert np.array_equal(b, c) and extra_c is None


def test_modes_end_to_end():
    cache, keys, split = build_world()
    res = validation.evaluate(split, cache, keys, validation.baseline_predictor(cache, n_jobs=1), verbose=False)
    assert res["a"]["mrr"] == 1.0          # остальные спектры структуры в библиотеке
    assert res["b"]["in_top25"] == 1.0     # спектров нет, но структура в пуле
    assert res["c"]["mrr"] == 0.0          # структуры нет в пуле


def test_leak_is_detected():
    cache, keys, split = build_world()
    cheat = lambda lib_mask, extra, queries: {"t_0": [WORLD["theobromine"][0]]}
    with pytest.raises(AssertionError, match="УТЕЧКА"):
        validation.evaluate(split, cache, keys, cheat, modes=("c",), verbose=False)


def test_enveda_query_selection_invariants():
    rng = np.random.default_rng(0)
    n = 3000
    from casmi.adducts import parse_adduct
    rows = pd.DataFrame({
        io.C_LIB: rng.choice(["enveda-180", "gnps"], n, p=[0.8, 0.2]),
        io.C_ADDUCT: rng.choice(["[M+H]+", "[M-H]-", "[2M+Na]+", "[M+Na]+"], n),
        io.C_FORMULA: "C8H10N4O2",
    })
    fm = formula_mass("C8H10N4O2")
    rows[io.C_PMZ] = [fm * parse_adduct(a)[0] + parse_adduct(a)[1] for a in rows[io.C_ADDUCT]]  # согласованы с формулой
    rows.loc[:9, io.C_PMZ] += 1.0  # 10 битых прекурсоров — не должны стать запросами
    keys = np.array([f"K{i}" for i in rng.integers(0, 400, n)], dtype=object)
    picked = validation.select_enveda_queries(rows, keys, n_structures=150, query_frac=0.65, seed=1)
    assert len(picked) == 150
    assert not (set(np.concatenate(list(picked.values()))) & set(range(10)))
    for k, rids in picked.items():
        assert len(rids) >= 1
        assert (keys[rids] == k).all()
        assert (rows[io.C_LIB].to_numpy()[rids] == "enveda-180").all()
        assert np.isin(rows[io.C_ADDUCT].to_numpy()[rids], validation.TEST_ADDUCTS).all()
        assert (keys == k).sum() > len(rids)  # хотя бы одна строка структуры осталась в train


def external_pool(keys):
    """Внешний пул: теобромин (отложенная структура) + посторонний изомер."""
    smi = WORLD["theobromine"][0]
    return pd.DataFrame({"ext_id": ["X1", "X2"], "smiles": [smi, "CN1C(=O)N(C)c2nc[nH]c2C1=O"],
                         io.C_IK14: ["EXT1", "EXT2"],
                         "metric_key": [keys[0], metric.metric_ik14("CN1C(=O)N(C)c2nc[nH]c2C1=O")],
                         "mass": [formula_mass("C7H8N4O2")] * 2})


def test_mode_masks_with_external():
    cache, keys, split = build_world()
    ext = external_pool(keys)
    _, extra_c = validation.mode_masks(cache, keys, split, "c", ext)
    assert keys[0] in set(extra_c["metric_key"])          # (c): внешний пул не трогаем
    _, extra_c0 = validation.mode_masks(cache, keys, split, "c0", ext)
    assert keys[0] not in set(extra_c0["metric_key"])     # (c0): убрано отовсюду
    _, extra_b = validation.mode_masks(cache, keys, split, "b", ext)
    assert len(extra_b) == 3 + len(ext)


def test_modes_with_external_end_to_end():
    import dataclasses
    from casmi.config import BaselineParams
    cache, keys, split = build_world()
    cache.rows["metric_key"] = keys
    params = dataclasses.replace(BaselineParams(), pool_key="metric_key", pool_mass="formula", tie_order="hash")
    res = validation.evaluate(split, cache, keys, validation.baseline_predictor(cache, params, n_jobs=1),
                              external=external_pool(keys), verbose=False)
    assert res["external_coverage"] == 1.0
    assert res["c"]["in_top25"] == 1.0   # новая для train структура находится во внешнем пуле
    assert res["c0"]["mrr"] == 0.0


def test_leak_in_c0_is_detected_with_external():
    cache, keys, split = build_world()
    cheat = lambda lib_mask, extra, queries: {"t_0": [WORLD["theobromine"][0]]}
    with pytest.raises(AssertionError, match="УТЕЧКА"):
        validation.evaluate(split, cache, keys, cheat, modes=("c0",), external=external_pool(keys), verbose=False)
    # в (c) с внешним пулом найти ответ законно
    validation.evaluate(split, cache, keys, cheat, modes=("c",), external=external_pool(keys), verbose=False)


def test_c0_removes_external_copies_by_inchikey14():
    """Копия отложенной структуры во внешнем пуле под другим ключом (как PubChem «PC:<ik14>») тоже убирается в c0."""
    cache, keys, split = build_world()
    ext = external_pool(keys)
    ext.loc[0, "metric_key"] = "PC:SOMEKEY"
    ext.loc[0, io.C_IK14] = cache.rows.loc[0, io.C_IK14]
    ext = ext.rename(columns={io.C_IK14: "inchikey14"})
    _, extra_c0 = validation.mode_masks(cache, keys, split, "c0", ext)
    assert "PC:SOMEKEY" not in set(extra_c0["metric_key"])
