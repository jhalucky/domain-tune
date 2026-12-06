
from typing import Any

from transformers import PreTrainedTokenizerBase


IGNORE_INDEX = -100


def tokenize_training_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize a chat example and calculate assistant-only labels."""

    messages = example.get("messages")

    if not messages:
        raise ValueError("Example must contain messages.")

    if messages[-1].get("role") != "assistant":
        raise ValueError("The final message must be from the assistant.")

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")

    prompt_messages = messages[:-1]

    # Render the conversation up to the assistant response.
    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )

    # Render the complete conversation.
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # Identify the assistant response boundary.
    prompt_length = len(prompt_ids)

    # Reject examples where the prompt itself exceeds the limit.
    if prompt_length >= max_seq_length:
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }

    # Truncate the complete sequence.
    input_ids = full_ids[:max_seq_length]

    labels = (
        [IGNORE_INDEX] * prompt_length
        + full_ids[prompt_length:max_seq_length]
    )

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
