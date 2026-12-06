from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from domaintune.training.trainer import IGNORE_INDEX

@dataclass
class CasualLMCollator:

    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: int | None = 8

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("Batch cannot be empty.")

        max_length = max(len(feature["input_ids"]) for feature in features)

        if self.pad_to_multiple_of:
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
                feature["input_ids"] + [self.tokenizer.pad_token_id] * padding_length
            )

            attention_masks.append(
                feature["attention_mask"] + [0] * padding_length
            )

            labels.append(
                feature["labels"] + [IGNORE_INDEX] * padding_length
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }