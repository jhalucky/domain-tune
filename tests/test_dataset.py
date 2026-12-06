
import json

import pytest

from domaintune.training.dataset import load_tokenized_split


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
    ):
        if not tokenize:
            return (
                "PROMPT"
                if add_generation_prompt
                else "PROMPTANSWER"
            )

        raise NotImplementedError

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}


def make_example(example_id):
    return {
        "id": example_id,
        "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ],
    }


def test_load_tokenized_train_split(tmp_path):
    examples = [
        make_example("train-1"),
        make_example("train-2"),
    ]

    file_path = tmp_path / "train.jsonl"

    file_path.write_text(
        "\n".join(json.dumps(example) for example in examples),
        encoding="utf-8",
    )

    tokenized, rejected = load_tokenized_split(
        "train",
        FakeTokenizer(),
        max_seq_length=32,
        processed_dir=tmp_path,
    )

    assert len(tokenized) == 2
    assert rejected == []
    assert all("input_ids" in item for item in tokenized)


def test_rejected_examples_are_reported(tmp_path):
    examples = [
        make_example("train-1"),
        {"id": "invalid", "messages": []},
    ]

    file_path = tmp_path / "train.jsonl"

    file_path.write_text(
        "\n".join(json.dumps(example) for example in examples),
        encoding="utf-8",
    )

    tokenized, rejected = load_tokenized_split(
        "train",
        FakeTokenizer(),
        max_seq_length=32,
        processed_dir=tmp_path,
    )

    assert len(tokenized) == 1
    assert len(rejected) == 1
    assert rejected[0]["id"] == "invalid"


def test_test_split_is_not_allowed(tmp_path):
    with pytest.raises(ValueError, match="Invalid training split"):
        load_tokenized_split(
            "test",
            FakeTokenizer(),
            max_seq_length=32,
            processed_dir=tmp_path,
        )


def test_missing_dataset_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tokenized_split(
            "train",
            FakeTokenizer(),
            max_seq_length=32,
            processed_dir=tmp_path,
        )
