
import json
from pathlib import Path
from typing import Any

from domaintune.training.trainer import tokenize_training_example


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

ALLOWED_SPLITS = {"train", "dev"}


def load_tokenized_split(
    split: str,
    tokenizer: Any,
    max_seq_length: int,
    processed_dir: Path | None = None,
) -> tuple[list[dict[str, list[int]]], list[dict[str, Any]]]:
    """Load and tokenize a prepared FinQA training or dev split.

    Returns:
        A tuple containing successfully tokenized examples and
        rejected examples with their IDs and error messages.
    """

    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Invalid training split: {split}. "
            f"Allowed splits: {sorted(ALLOWED_SPLITS)}"
        )

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")

    data_dir = processed_dir or PROCESSED_DATA_DIR
    file_path = data_dir / f"{split}.jsonl"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found: {file_path}"
        )

    tokenized_examples = []
    rejected_examples = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                example = json.loads(line)

                if not isinstance(example, dict):
                    raise ValueError("Example must be a dictionary.")

                example_id = example.get("id", f"line-{line_number}")

                tokenized = tokenize_training_example(
                    example,
                    tokenizer,
                    max_seq_length,
                )

                tokenized_examples.append(tokenized)

            except (json.JSONDecodeError, ValueError, TypeError) as error:
                rejected_examples.append({
                    "id": example_id if "example_id" in locals() else f"line-{line_number}",
                    "line": line_number,
                    "error": str(error),
                })

            finally:
                example_id = None

    return tokenized_examples, rejected_examples
