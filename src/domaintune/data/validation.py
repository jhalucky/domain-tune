from collections import Counter
from typing import Any

REQUIRED_MESSAGES = {"system", "user", "assistant"}

def validate_example(
        example: dict[str, Any]
) -> list[str]:

    errors = []

    messages = example.get("messages")

    if not isinstance(messages, list):
        return ["messages must be a list"]

    roles = [message.get("role") for message in messages]

    if roles!= list(REQUIRED_MESSAGES):
        errors.append("invalid conversaion structure")
        return errors

    for message in messages:
        content = message.get("content")

        if not isinstance(content, str):
            errors.append(f"{message['role']} content must be a string")

        elif not content.strip():
            errors.append(f"{message['role']} content is empty")

    return errors
