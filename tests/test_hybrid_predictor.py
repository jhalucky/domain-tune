
import pytest

from domaintune.inference.hybrid_predictor import (
    _validate_extracted_numbers,
)


def test_valid_operands_are_found_in_context():
    context = """
    Revenue was $3,000 million.
    Operating expenses were $2,100 million.
    """

    extraction = {
        "metric": "operating_profit_margin",
        "revenue": 3000,
        "operating_expenses": 2100,
    }

    _validate_extracted_numbers(extraction, context)


def test_unknown_operand_is_rejected():
    context = "Revenue was $3,000 million."

    extraction = {
        "metric": "operating_profit",
        "revenue": 3000,
        "operating_expenses": 2100,
    }

    with pytest.raises(ValueError, match="not found in context"):
        _validate_extracted_numbers(extraction, context)


def test_boolean_operand_is_rejected():
    context = "Revenue was $3,000 million."

    extraction = {
        "metric": "operating_profit",
        "revenue": True,
    }

    with pytest.raises(ValueError, match="Invalid numeric operand"):
        _validate_extracted_numbers(extraction, context)


def test_string_operand_is_rejected():
    context = "Revenue was $3,000 million."

    extraction = {
        "metric": "operating_profit",
        "revenue": "3000",
    }

    with pytest.raises(ValueError, match="Invalid numeric operand"):
        _validate_extracted_numbers(extraction, context)
