
from domaintune.data.validation import (
    validate_dataset,
    validate_example,
)


def valid_example():
    return {
        "id": "sample-1",
        "messages": [
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "What is the revenue?"},
            {"role": "assistant", "content": "$500"},
        ],
    }


def test_valid_example():
    assert validate_example(valid_example()) == []


def test_empty_answer():
    example = valid_example()
    example["messages"][2]["content"] = ""

    errors = validate_example(example)

    assert "assistant content is empty" in errors


def test_invalid_conversation_structure():
    example = valid_example()
    example["messages"].pop()

    errors = validate_example(example)

    assert "invalid conversation structure" in errors


def test_dataset_validation():
    examples = [
        valid_example(),
        valid_example(),
    ]

    report = validate_dataset(examples)

    assert report["total"] == 2
    assert report["valid"] == 2
    assert report["invalid"] == 0
    assert "sample-1" in report["duplicate_ids"]
