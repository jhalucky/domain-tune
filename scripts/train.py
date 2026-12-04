
import json
from pathlib import Path

from domaintune.data.loader import load_finqa_split
from domaintune.data.preprocess import preprocess_record
from domaintune.data.formatter import format_training_example


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

SPLITS = ("train", "dev", "test")


def prepare_split(split: str) -> dict[str, int]:
    """Prepare one FinQA split and save it as JSONL."""

    records = load_finqa_split(split)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{split}.jsonl"
    rejected_path = OUTPUT_DIR / f"{split}_rejected.jsonl"

    processed_count = 0
    rejected_count = 0

    with (
        output_path.open("w", encoding="utf-8") as output_file,
        rejected_path.open("w", encoding="utf-8") as rejected_file,
    ):
        for record in records:
            try:
                processed = preprocess_record(record)
                formatted = format_training_example(processed)

                output_file.write(
                    json.dumps(formatted, ensure_ascii=False) + "\n"
                )
                processed_count += 1

            except (KeyError, TypeError, ValueError) as error:
                rejected_file.write(
                    json.dumps(
                        {
                            "id": record.get("id"),
                            "error": str(error),
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )
                rejected_count += 1

    return {
        "total": len(records),
        "processed": processed_count,
        "rejected": rejected_count,
    }


def main() -> None:
    for split in SPLITS:
        result = prepare_split(split)

        print(f"\n{split.upper()}")
        print(f"Total:     {result['total']}")
        print(f"Processed: {result['processed']}")
        print(f"Rejected:  {result['rejected']}")


if __name__ == "__main__":
    main()
