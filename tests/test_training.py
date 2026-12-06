
from domaintune.training.trainer import (
    IGNORE_INDEX,
    tokenize_training_example,
)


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
        return {
            "input_ids": [ord(char) for char in text]
        }



def test_masks_prompt_tokens():
    example = {
        "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    }

    result = tokenize_training_example(
        example,
        FakeTokenizer(),
        max_seq_length=20,
    )

    assert result["input_ids"] == [
        ord(char) for char in "PROMPTANSWER"
    ]

    assert result["labels"] == (
        [IGNORE_INDEX] * len("PROMPT")
        + [ord(char) for char in "ANSWER"]
    )


def test_rejects_missing_messages():
    try:
        tokenize_training_example({}, FakeTokenizer(), 10)
    except ValueError as exc:
        assert "messages" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_rejects_invalid_max_length():
    example = {
        "messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    }

    try:
        tokenize_training_example(example, FakeTokenizer(), 0)
    except ValueError as exc:
        assert "max_seq_length" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
