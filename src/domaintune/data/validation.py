
from collections import Counter
from typing import Any


REQUIRED_MESSAGES = {"system", "user", "assistant"}


def validate_example(
    example: dict[str, Any],
) -> list[str]:
    """Validate a formatted financial training example."""

    errors = []

    messages = example.get("messages")

    if not isinstance(messages, list):
        return ["messages must be a list"]

    roles = [message.get("role") for message in messages]

    if roles != ["system", "user", "assistant"]:
        errors.append("invalid conversation structure")
        return errors

    for message in messages:
        content = message.get("content")

        if not isinstance(content, str):
            errors.append(
                f"{message['role']} content must be a string"
            )
        elif not content.strip():
            errors.append(
                f"{message['role']} content is empty"
            )

    return errors


def validate_dataset(
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate a complete dataset and summarize quality issues."""

    error_counts = Counter()
    duplicate_ids = set()
    seen_ids = set()

    valid_count = 0

    for example in examples:
        errors = validate_example(example)

        if errors:
            error_counts.update(errors)
        else:
            valid_count += 1

        example_id = example.get("id")

        if example_id is not None:
            if example_id in seen_ids:
                duplicate_ids.add(example_id)
            seen_ids.add(example_id)

    return {
        "total": len(examples),
        "valid": valid_count,
        "invalid": len(examples) - valid_count,
        "duplicate_ids": sorted(duplicate_ids),
        "errors": dict(error_counts),
    }
