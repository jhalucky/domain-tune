
from domaintune.evaluation.metrics import (
    exact_match,
    numerical_accuracy,
    token_f1,
)


def test_exact_match():
    assert exact_match("30%", "30%") == 1.0
    assert exact_match("30%", "25%") == 0.0


def test_exact_match_ignores_case_and_commas():
    assert exact_match("1,000 USD", "1000 usd") == 1.0


def test_numerical_accuracy():
    assert numerical_accuracy("30", "30.00001") == 1.0
    assert numerical_accuracy("30", "25") == 0.0


def test_numerical_accuracy_rejects_non_numeric():
    assert numerical_accuracy("unknown", "30") == 0.0


def test_token_f1():
    assert token_f1("revenue increased 30%", "revenue increased 30%") == 1.0
    assert token_f1("revenue increased", "revenue decreased") > 0.0


def test_token_f1_no_overlap():
    assert token_f1("profit increased", "revenue decreased") == 0.0
