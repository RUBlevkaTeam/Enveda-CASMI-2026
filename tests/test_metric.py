import doctest

import numpy as np
import pytest

from casmi import _official_metric as official
from casmi import metric


def test_official_doctests_pass():
    res = doctest.testmod(official)
    assert res.attempted >= 5 and res.failed == 0


def test_rdkit_version_matches_solution_pin():
    import rdkit
    assert rdkit.__version__ == official.EXPECTED_RDKIT_VERSION


def test_rank_positions():
    answers = {"m1": "CCO", "m2": "c1ccccc1", "m3": "CC(=O)O"}
    preds = {"m1": ["CCO"], "m2": ["CCO", "CC", "c1ccccc1"], "m3": ["CCO"]}
    assert metric.mrr(preds, answers) == pytest.approx((1 + 1 / 3 + 0) / 3)


@pytest.mark.parametrize("answer, guess", [
    ("O=c1cccc[nH]1", "Oc1ccccn1"),           # 2-пиридон / 2-гидроксипиридин
    ("CC(=O)N", "CC(O)=N"),                   # амид / имидная кислота
    ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),  # стереохимия игнорируется
    ("C[C@H](N)C(=O)O", "CC(N)C(=O)O"),
    # стереоцентр закрепляет двойную связь енона: до версии метрики от 2026-10 (снятие стереохимии до канонизации
    # таутомера) эти записи давали разные ключи UMCVTKGFWFSNGJ / PUSIBJUZNMNGHT
    ("C=C(C)C1CCC2CCC(=O)C=C2C1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"),
])
def test_equivalent_structures_match(answer, guess):
    assert metric.metric_ik14(answer) == metric.metric_ik14(guess)
    assert metric.mrr({"m": ["CCCC", guess]}, {"m": answer}) == 0.5


def test_different_structures_do_not_match():
    assert metric.mrr({"m": ["CCCO"]}, {"m": "CCOC"}) == 0.0  # изомеры с одной формулой


def test_missing_and_empty_predictions_score_zero():
    answers = {"m1": "CCO", "m2": "CCO"}
    assert metric.mrr({"m1": ["CCO"]}, answers) == 0.5
    assert metric.mrr({"m1": ["CCO"], "m2": []}, answers) == 0.5
    assert metric.mrr({}, answers) == 0.0


def test_invalid_guess_is_a_non_match():
    assert metric.mrr({"m": ["not_a_smiles", "C1CC", "CCO"]}, {"m": "CCO"}) == pytest.approx(1 / 3)


def test_duplicates_count_once():
    assert metric.mrr({"m": ["CC", "CC", "CCO"]}, {"m": "CCO"}) == pytest.approx(1 / 3)


def test_more_than_max_rank_is_rejected():
    with pytest.raises(official.ParticipantVisibleError):
        metric.mrr({"m": ["CC"] * 26}, {"m": "CCO"})
    with pytest.raises(ValueError):
        metric.reciprocal_ranks({"m": ["CC"] * 26}, {"m": "CCO"})


def test_several_accepted_answers():
    assert metric.mrr({"m": ["CCN", "CCO"]}, {"m": "CCO,CCN"}) == 1.0


def test_reciprocal_ranks_equals_official_score():
    rng = np.random.default_rng(0)
    pool = ["CCO", "OCC", "CC(=O)N", "CC(O)=N", "O=c1cccc[nH]1", "Oc1ccccn1", "c1ccccc1", "CCCO",
            "CCOC", "C[C@H](N)C(=O)O", "CC(N)C(=O)O", "not_a_smiles", "CC(=O)O", "CCN"]
    answers = {f"m{i}": pool[rng.integers(len(pool) - 3)] for i in range(60)}
    answers = {m: a for m, a in answers.items() if a != "not_a_smiles"}
    preds = {m: list(rng.choice(pool, size=rng.integers(0, 26))) for m in answers}
    rr = metric.reciprocal_ranks(preds, answers)
    assert metric.mean_rr(rr) == pytest.approx(metric.mrr(preds, answers), abs=1e-15)
    key_cache = {s: metric.metric_ik14(s) for s in pool}
    assert metric.reciprocal_ranks(preds, answers, key_cache=key_cache) == rr
