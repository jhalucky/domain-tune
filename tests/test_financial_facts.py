
import pytest

from domaintune.inference.financial_facts import (
    extract_financial_facts,
    facts_to_dict,
)


def test_extract_basic_financial_facts():
    context = (
        "Revenue was 3000 and operating expenses were 2100. "
        "Net income was 600."
    )

    facts = extract_financial_facts(context)
    result = facts_to_dict(facts)

    assert result == {
        "revenue": [3000.0],
        "operating_expenses": [2100.0],
        "net_income": [600.0],
    }


def test_extract_financial_values_with_currency():
    context = (
        "Revenue was $3,000 and operating expenses were $2,100."
    )

    result = facts_to_dict(extract_financial_facts(context))

    assert result["revenue"] == [3000.0]
    assert result["operating_expenses"] == [2100.0]


def test_extract_negative_accounting_value():
    context = "Operating expenses were (2,100)."

    result = facts_to_dict(extract_financial_facts(context))

    assert result["operating_expenses"] == [-2100.0]


def test_extract_percentage():
    context = "Gross profit was 25%."

    result = facts_to_dict(extract_financial_facts(context))

    assert result["gross_profit"] == [0.25]


def test_extract_metric_aliases():
    context = (
        "Net sales were 4000. "
        "EBIT was 900. "
        "Cost of sales was 1800."
    )

    result = facts_to_dict(extract_financial_facts(context))

    assert result["revenue"] == [4000.0]
    assert result["operating_profit"] == [900.0]
    assert result["cost_of_goods_sold"] == [1800.0]


def test_multiple_values_for_same_metric():
    context = (
        "Revenue was 3000. "
        "Revenue was 4000."
    )

    result = facts_to_dict(extract_financial_facts(context))

    assert result["revenue"] == [3000.0, 4000.0]


def test_unlabelled_numbers_are_not_extracted():
    context = "The company reported 3000 and 2100."

    assert extract_financial_facts(context) == []


def test_empty_context_rejected():
    with pytest.raises(ValueError):
        extract_financial_facts(" ")
