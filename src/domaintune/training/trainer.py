
from typing import Any

from transformers import PreTrainedTokenizerBase


IGNORE_INDEX = -100


def tokenize_training_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize a conversation and mask non-assistant tokens."""

    messages = example.get("messages")

    if not messages:
        raise ValueError("Example must contain messages.")

    if messages[-1].get("role") != "assistant":
        raise ValueError("The final message must be from the assistant.")

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")

    # Render prompt and complete conversation as text.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Prompt text is not a prefix of the full conversation."
        )

    # Tokenize both rendered strings without adding special tokens.
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
    )["input_ids"]

    # Find the longest common token prefix.
    common_prefix_length = 0

    for prompt_token, full_token in zip(prompt_ids, full_ids):
        if prompt_token != full_token:
            break

        common_prefix_length += 1

    if common_prefix_length >= len(full_ids):
        raise ValueError("No assistant target tokens found.")

    # Reserve room for assistant tokens.
    if common_prefix_length >= len(full_ids):
        raise ValueError("No assistant target tokens found.")

    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"Conversation exceeds maximum sequence length: "
            f"{len(full_ids)} > {max_seq_length}."
        )

    input_ids = full_ids

    labels = (
        [IGNORE_INDEX] * common_prefix_length
        + full_ids[common_prefix_length:]
    )

    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError("No assistant target tokens found.")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }
