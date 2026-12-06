
import pytest

from domaintune.inference.predictor import generate_answer


def test_empty_context_is_rejected():
    with pytest.raises(ValueError, match="context cannot be empty"):
        generate_answer(None, None, "", "What was the revenue?")


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question cannot be empty."):
        generate_answer(None, None, "Revenue was $500 million.", "")


def test_invalid_max_new_tokens_is_rejected():
    with pytest.raises(ValueError, match="max_new_tokens must be positive"):
        generate_answer(
            None,
            None,
            "Revenue was $500 million.",
            "What was the revenue?",
            max_new_tokens=0,
        )
