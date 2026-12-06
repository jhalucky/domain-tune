
import pytest

from domaintune.training.collator import CausalLMCollator
from domaintune.training.trainer import IGNORE_INDEX


class FakeTokenizer:
    pad_token_id = 0


def test_dynamic_padding():
    torch = pytest.importorskip("torch")

    collator = CausalLMCollator(
        tokenizer=FakeTokenizer(),
        pad_to_multiple_of=4,
    )

    features = [
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [IGNORE_INDEX, 2, 3],
        },
        {
            "input_ids": [4, 5, 6, 7, 8],
            "attention_mask": [1, 1, 1, 1, 1],
            "labels": [IGNORE_INDEX, 5, 6, 7, 8],
        },
    ]

    batch = collator(features)

    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"].shape == (2, 8)
    assert batch["labels"].shape == (2, 8)

    assert batch["input_ids"][0, 3:].tolist() == [0] * 5
    assert batch["attention_mask"][0, 3:].tolist() == [0] * 5
    assert batch["labels"][0, 3:].tolist() == [IGNORE_INDEX] * 5

    assert batch["labels"][0, 0].item() == IGNORE_INDEX


def test_padding_without_multiple():
    pytest.importorskip("torch")

    collator = CausalLMCollator(
        tokenizer=FakeTokenizer(),
        pad_to_multiple_of=None,
    )

    features = [
        {
            "input_ids": [1, 2],
            "attention_mask": [1, 1],
            "labels": [IGNORE_INDEX, 2],
        },
        {
            "input_ids": [3, 4, 5],
            "attention_mask": [1, 1, 1],
            "labels": [IGNORE_INDEX, 4, 5],
        },
    ]

    batch = collator(features)

    assert batch["input_ids"].shape == (2, 3)


def test_empty_batch_raises_error():
    collator = CausalLMCollator(tokenizer=FakeTokenizer())

    with pytest.raises(ValueError, match="Batch cannot be empty"):
        collator([])


def test_invalid_feature_lengths_raise_error():
    collator = CausalLMCollator(tokenizer=FakeTokenizer())

    feature = {
        "input_ids": [1, 2, 3],
        "attention_mask": [1, 1],
        "labels": [IGNORE_INDEX, 2, 3],
    }

    with pytest.raises(ValueError):
        collator([feature])
