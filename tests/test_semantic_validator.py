
import pytest

from domaintune.inference.semantic_validator import (
    recognize_financial_metric,
    validate_semantic_structure,
)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is the operating profit?", "operating_profit"),
        ("Calculate operating income.", "operating_profit"),
        (
            "What is the operating profit margin?",
            "operating_profit_margin",
        ),
        ("Calculate operating margin.", "operating_profit_margin"),
        ("What was the revenue growth?", "revenue_growth"),
        ("What is the growth in revenue?", "revenue_growth"),
        ("What is the company's net profit?", None),
    ],
)
def test_metric_recognition(question, expected):
    assert recognize_financial_metric(question) == expected


def test_empty_question_rejected():
    with pytest.raises(ValueError):
        recognize_financial_metric(" ")


def test_valid_operating_profit():
    errors = validate_semantic_structure(
        "What is the operating profit?",
        "subtract(3000, 2100)",
    )

    assert errors == []


def test_invalid_operating_profit():
    errors = validate_semantic_structure(
        "What is the operating profit?",
        "divide(2100, 3000)",
    )

    assert errors


def test_valid_operating_profit_margin():
    errors = validate_semantic_structure(
        "What is the operating profit margin?",
        "subtract(3000, 2100), divide(#0, 3000)",
    )

    assert errors == []


def test_invalid_operating_profit_margin():
    errors = validate_semantic_structure(
        "What is the operating profit margin?",
        "divide(2100, 3000)",
    )

    assert errors


def test_margin_requires_profit_as_dividend():
    errors = validate_semantic_structure(
        "What is the operating profit margin?",
        "subtract(3000, 2100), divide(2100, #0)",
    )

    assert errors


def test_valid_revenue_growth():
    errors = validate_semantic_structure(
        "What was the revenue growth?",
        "subtract(4000, 3000), divide(#0, 3000)",
    )

    assert errors == []


def test_invalid_revenue_growth():
    errors = validate_semantic_structure(
        "What was the revenue growth?",
        "subtract(4000, 3000)",
    )

    assert errors


def test_unknown_metric_is_not_rejected():
    errors = validate_semantic_structure(
        "What was the company's net profit?",
        "subtract(3000, 2100)",
    )

    assert errors == []

def test_valid_revenue_growth_percentage():
    errors = validate_semantic_structure(
        "What was the revenue growth percentage?",
        "subtract(4000, 3000), "
        "divide(#0, 3000), "
        "multiply(#1, const_100)",
    )

    assert errors == []