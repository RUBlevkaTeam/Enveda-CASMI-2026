"""D1-L1 (известный дефект, аудит недели 1, docs/c12r-records/audit_wk1): запасной поиск скора симулятора по alt_keys
в финальном слиянии c19 / c21 никогда не срабатывает.

Финальное слияние (GL_COVERED_CELL._gc_sim, тот же образец — _finite_coverage оверлея и casmi.glr.fuse._value в
N1-JOINT) ищет скор ICEBERG / GLACIER сначала по SMILES кандидата, при промахе — по alt_keys = score_key(s) or s.
Словари раннеров ключуются только SMILES ({mid: {smiles: скор | None}}, casmi.glr.fuse.run_gl), поэтому ключ InChIKey-14
там не встречается: член окна, у которого скор есть только под другим написанием той же структуры (таутомер,
стереометки), считается непокрытым и в covered-only стоит на месте. Измерено (audit_wk1): bench-m7h — 894 из 8645 членов
окна GL, 158 из 246 строк; смоук c19 — 12 из 440; поиск по ключу метрики дал бы fix / brk 8 / 5 (bench, топ-1 1 / 1),
0 / 0 (pseudo), 0 смен топ-1 на смоуке — решение: не строим, дефект записан этим тестом.

Тест фиксирует поведение отправленной ячейки, а не желаемое. Сборщик не импортируется: GL_COVERED_CELL берётся из текста
scripts/prepare_kaggle_e006.py через ast (литерал), так что чужие правки сборщика тест не задевают; если ячейку когда-
нибудь исправят по умолчанию, тест упадёт — тогда переписать его вместе с записью в EXPERIMENTS.md."""
from __future__ import annotations

import ast
import pathlib
import random
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ACETAMIDE, IMIDIC = "CC(=O)N", "CC(O)=N"           # один ключ метрики, разные строки (и разные «словарные» ключи)
IK14 = re.compile(r"^[A-Z]{14}$")


def builder_const(name):
    tree = ast.parse((ROOT / "scripts" / "prepare_kaggle_e006.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    pytest.fail(f"нет {name} в prepare_kaggle_e006.py")


@pytest.fixture()
def cell(capsys):
    g = {}
    exec(compile(builder_const("GL_COVERED_CELL"), "gl_covered", "exec"), g)
    capsys.readouterr()
    return g


@pytest.fixture()
def keys():
    pytest.importorskip("rdkit")
    from casmi.e1.chem import score_key
    from casmi.metric import metric_ik14
    return metric_ik14, score_key


def test_cell_still_has_alt_key_fallback():
    """Отправленная ячейка: при None по SMILES — sim.get(alt_keys[at]) (код, который дефект и описывает)."""
    src = builder_const("GL_COVERED_CELL")
    assert "got = sim.get(cands[at])" in src and "got = sim.get(alt_keys[at])" in src


def test_gc_sim_misses_other_spelling(cell, keys):
    """Скор ацетамида записан под амидом, в окне — иминол: ключ метрики общий, но _gc_sim с alt_keys = score_key даёт
    None. Найти скор мог бы только словарь, ключённый InChIKey-14, — такого раннеры не пишут."""
    metric, score = keys
    cands = [IMIDIC, "CNC=O"]
    alt = [score(s) or s for s in cands]
    sim = {ACETAMIDE: 5.0, "CNC=O": 1.0}
    assert metric(IMIDIC) == metric(ACETAMIDE) and IMIDIC not in sim and IK14.match(alt[0])
    assert not any(IK14.match(k) for k in sim)                       # словарь раннера: только SMILES
    assert cell["_gc_sim"](sim, 0, cands, alt) is None               # D1-L1: запасной поиск не срабатывает
    assert cell["_gc_sim"](sim, 1, cands, alt) == 1.0
    assert cell["_gc_sim"]({alt[0]: 5.0}, 0, cands, alt) == 5.0      # сработал бы только на словаре по ключам


def test_rerank_covered_leaves_other_spelling_in_place(cell, keys):
    """Группа одной формулы из трёх: член с чужим написанием считается непокрытым (partial_groups / uncovered_kept) и
    стоит на месте, хотя скор той же структуры лучший; при поиске по ключу метрики группа покрыта целиком."""
    metric, score = keys
    cands = ["CNC=O", "NCC=O", IMIDIC]                                # C2H5NO; базовые скоры по убыванию
    base = [0.4, 0.2, 1 / 6]
    alt = [score(s) or s for s in cands]
    sim = {"CNC=O": 1.0, "NCC=O": 0.0, ACETAMIDE: 5.0}
    order = cell["_rerank_covered"](cands, alt, base, ["C2H5NO"] * 3, sim, 1.0, tag="t")
    assert order == [0, 1, 2]
    assert cell["GL_COVERED_STATS"]["t"] == {"calls": 1, "groups": 1, "partial_groups": 1, "uncovered_kept": 1}
    by_id = {metric(s): v for s, v in sim.items()}                    # вариант «по ключу метрики» (не отправлен)
    fixed = {s: by_id[metric(s)] for s in cands}
    order = cell["_rerank_covered"](cands, alt, base, ["C2H5NO"] * 3, fixed, 1.0, tag="u")
    assert order == [0, 2, 1]
    assert cell["GL_COVERED_STATS"]["u"]["partial_groups"] == 0


def test_glr_fuse_value_same_pattern(keys):
    """N1-JOINT (gl_fuse.rerank_multi = casmi.glr.fuse): _value — тот же образец SMILES → keys[i]."""
    from casmi.glr import fuse
    metric, score = keys
    smis = [IMIDIC]
    assert fuse._value({ACETAMIDE: 2.0}, 0, smis, [score(IMIDIC)]) is None
    assert fuse._value({ACETAMIDE: 2.0}, 0, smis, [metric(IMIDIC)]) is None      # и ключ метрики не помог бы
    assert fuse._value({score(IMIDIC): 2.0}, 0, smis, [score(IMIDIC)]) == 2.0


def test_audit_replay_lookup_matches_cell(cell):
    """Переигровка аудита (scripts/audit_submission.SimLookup, режим 'shipped') = _gc_sim ячейки на случайных словарях:
    числа D1-L1 посчитаны той же логикой, что работала в ядре."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_submission as au
    table = {f"s{i}": f"K{i % 7}" for i in range(30)}
    k = au.Keys(metric=lambda s: table.get(s), score=lambda s: table.get(s))
    rng = random.Random(11)
    vals = [None, float("nan"), float("inf"), "x", 0.5, -1.0, 3, 2.25]
    for _ in range(300):
        sim = {}
        for s in rng.sample(sorted(table) + ["K1", "K2"], rng.randint(0, 12)):
            sim[s] = rng.choice(vals)
        cands = rng.sample(sorted(table), 6)
        alt = [k.score(s) or s for s in cands]
        look = au.SimLookup(sim, k, "shipped")
        for at, s in enumerate(cands):
            assert look(s) == cell["_gc_sim"](sim, at, cands, alt)
        ident = au.SimLookup(sim, k, "ident")
        for at, s in enumerate(cands):
            v = cell["_gc_sim"](sim, at, cands, alt)
            if v is not None:
                assert ident(s) == v
