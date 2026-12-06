
from typing import Any

from transformers import PreTrainedTokenizerBase


IGNORE_INDEX = -100


def tokenize_training_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize a conversation and mask all non-assistant tokens."""

    messages = example.get("messages")

    if not messages:
        raise ValueError("Example must contain messages.")

    if messages[-1].get("role") != "assistant":
        raise ValueError("The final message must be from the assistant.")

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
    )

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    prompt_length = len(prompt_ids)

    if full_ids[:prompt_length] != prompt_ids:
        raise ValueError(
            "Prompt tokens are not a prefix of full conversation tokens."
        )

    if prompt_length >= max_seq_length:
        raise ValueError("Prompt exceeds the maximum sequence length.")

    input_ids = full_ids[:max_seq_length]

    labels = (
        [IGNORE_INDEX] * prompt_length
        + full_ids[prompt_length:max_seq_length]
    )

    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError("No assistant target tokens remain after truncation.")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }
