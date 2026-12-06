
from dataclasses import dataclass
from typing import Any

from domaintune.training.trainer import IGNORE_INDEX


@dataclass
class CausalLMCollator:
    """Dynamically pad causal language modeling batches."""

    tokenizer: Any
    pad_to_multiple_of: int | None = 8

    def __post_init__(self) -> None:
        if self.tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad_token_id.")

        if (
            self.pad_to_multiple_of is not None
            and self.pad_to_multiple_of <= 0
        ):
            raise ValueError("pad_to_multiple_of must be positive.")

    def __call__(
        self,
        features: list[dict[str, list[int]]],
    ) -> dict[str, Any]:

        if not features:
            raise ValueError("Batch cannot be empty.")

        for feature in features:
            required = {"input_ids", "attention_mask", "labels"}

            if not required.issubset(feature):
                raise ValueError("Feature is missing required fields.")

            lengths = {
                len(feature["input_ids"]),
                len(feature["attention_mask"]),
                len(feature["labels"]),
            }

            if len(lengths) != 1:
                raise ValueError(
                    "Feature fields must have matching lengths."
                )

            if not feature["input_ids"]:
                raise ValueError("Features cannot be empty.")

        max_length = max(
            len(feature["input_ids"]) for feature in features
        )

        if self.pad_to_multiple_of is not None:
            multiple = self.pad_to_multiple_of
            max_length = (
                (max_length + multiple - 1) // multiple
            ) * multiple

        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            padding_length = max_length - len(feature["input_ids"])

            input_ids.append(
                feature["input_ids"]
                + [self.tokenizer.pad_token_id] * padding_length
            )

            attention_masks.append(
                feature["attention_mask"]
                + [0] * padding_length
            )

            labels.append(
                feature["labels"]
                + [IGNORE_INDEX] * padding_length
            )

        # Import only after validation and padding.
        import torch

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks, dtype=torch.long
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
