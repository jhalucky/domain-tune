
import pytest

from domaintune.data.formatter import format_training_example
from domaintune.data.loader import load_finqa_split
from domaintune.data.preprocess import preprocess_record


def test_format_training_example():
    example = {
        "context": "Revenue increased from $100 to $150.",
        "question": "What is the increase in revenue?",
        "answer": "50",
    }

    result = format_training_example(example)

    assert len(result["messages"]) == 3
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][1]["role"] == "user"
    assert result["messages"][2]["role"] == "assistant"
    assert result["messages"][2]["content"] == "50"


def test_formatter_rejects_missing_fields():
    with pytest.raises(ValueError):
        format_training_example({"context": "Revenue data"})


def test_formatter_rejects_empty_values():
    example = {
        "context": "",
        "question": "What is revenue?",
        "answer": "100",
    }

    with pytest.raises(ValueError):
        format_training_example(example)


def test_real_finqa_record_formatting():
    record = load_finqa_split("train")[0]
    processed = preprocess_record(record)
    result = format_training_example(processed)

    assert result["messages"][2]["content"] == record["qa"]["answer"]
