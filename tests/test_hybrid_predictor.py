
import pytest
from unittest.mock import MagicMock, patch

from domaintune.inference.hybrid_predictor import (
    generate_hybrid_answer,
)


def test_hybrid_answer_executes_generated_program():
    model = MagicMock()
    tokenizer = MagicMock()

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value="subtract(3000, 2100)",
    ):
        result = generate_hybrid_answer(
            model=model,
            tokenizer=tokenizer,
            context="Revenue was 3000 and expenses were 2100.",
            question="What was operating profit?",
        )

    assert result == "Answer: 900"
    model.eval.assert_called_once()


def test_hybrid_answer_executes_percentage_calculation():
    model = MagicMock()
    tokenizer = MagicMock()

    program = "subtract(3000, 2100), divide(#0, 3000)"

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value=program,
    ):
        result = generate_hybrid_answer(
            model=model,
            tokenizer=tokenizer,
            context="Revenue was 3000 and expenses were 2100.",
            question="What was the operating profit margin?",
        )

    assert result == "Answer: 0.3"


def test_hybrid_answer_executes_table_operation():
    model = MagicMock()
    tokenizer = MagicMock()

    table = [
        ["Revenue", "100", "200", "300"],
        ["Expenses", "50", "100", "150"],
    ]

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value="table_average(Revenue, none)",
    ):
        result = generate_hybrid_answer(
            model=model,
            tokenizer=tokenizer,
            context="Revenue and expenses are provided in the table.",
            question="What is the average revenue?",
            table=table,
        )

    assert result == "Answer: 200"


def test_unsupported_program_returns_insufficient_information():
    model = MagicMock()
    tokenizer = MagicMock()

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value="unsupported",
    ):
        result = generate_hybrid_answer(
            model=model,
            tokenizer=tokenizer,
            context="No relevant financial data.",
            question="What is the company's future revenue?",
        )

    assert result == "Insufficient information."


def test_empty_context_is_rejected():
    with pytest.raises(ValueError, match="context cannot be empty"):
        generate_hybrid_answer(
            model=MagicMock(),
            tokenizer=MagicMock(),
            context="",
            question="Calculate profit.",
        )


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_hybrid_answer(
            model=MagicMock(),
            tokenizer=MagicMock(),
            context="Revenue is 3000.",
            question="",
        )


def test_invalid_table_is_rejected():
    with pytest.raises(ValueError, match="Table must be a non-empty list"):
        generate_hybrid_answer(
            model=MagicMock(),
            tokenizer=MagicMock(),
            context="Revenue is 3000.",
            question="Calculate revenue.",
            table=[],
        )


def test_invalid_generated_program_is_rejected():
    model = MagicMock()
    tokenizer = MagicMock()

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value="execute_python(__import__('os'))",
    ):
        with pytest.raises(ValueError):
            generate_hybrid_answer(
                model=model,
                tokenizer=tokenizer,
                context="Financial data.",
                question="Calculate something.",
            )


def test_hybrid_rejects_semantically_incorrect_margin():
    model = MagicMock()
    tokenizer = MagicMock()

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value="divide(2100, 3000)",
    ):
        with pytest.raises(
            ValueError,
            match="semantic validation",
        ):
            generate_hybrid_answer(
                model=model,
                tokenizer=tokenizer,
                context="Revenue was 3000 and expenses were 2100.",
                question="What is the operating profit margin?",
            )


def test_hybrid_accepts_valid_revenue_growth_percentage():
    model = MagicMock()
    tokenizer = MagicMock()

    with patch(
        "domaintune.inference.hybrid_predictor._generate_program",
        return_value=(
            "subtract(4000, 3000), "
            "divide(#0, 3000), "
            "multiply(#1, const_100)"
        ),
    ):
        result = generate_hybrid_answer(
            model=model,
            tokenizer=tokenizer,
            context="Revenue increased from 3000 to 4000.",
            question="What was the revenue growth percentage?",
        )

    assert result == "Answer: 33.3333"
