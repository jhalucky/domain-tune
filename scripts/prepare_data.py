
import json
from pathlib import Path

from domaintune.data.loader import load_finqa_split
from domaintune.data.preprocess import preprocess_record
from domaintune.data.formatter import format_training_example
from domaintune.data.validation import validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

SPLITS = ("train", "dev", "test")


def prepare_split(split: str) -> dict:
    records = load_finqa_split(split)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    examples = []
    rejected = []

    for record in records:
        try:
            processed = preprocess_record(record)
            formatted = format_training_example(processed)

            formatted["id"] = record["id"]
            examples.append(formatted)

        except (KeyError, TypeError, ValueError) as error:
            rejected.append({
                "id": record.get("id"),
                "error": str(error),
            })

    report = validate_dataset(examples)

    output_path = OUTPUT_DIR / f"{split}.jsonl"
    rejected_path = OUTPUT_DIR / f"{split}_rejected.jsonl"
    report_path = OUTPUT_DIR / f"{split}_quality.json"

    with output_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    with rejected_path.open("w", encoding="utf-8") as file:
        for record in rejected:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return {
        "source_records": len(records),
        "prepared": len(examples),
        "rejected": len(rejected),
        "quality_report": report,
    }


def main() -> None:
    for split in SPLITS:
        result = prepare_split(split)

        print(f"\n{'=' * 40}")
        print(f"{split.upper()} DATASET")
        print(f"Source records: {result['source_records']}")
        print(f"Prepared: {result['prepared']}")
        print(f"Rejected: {result['rejected']}")
        print(f"Validation errors: {result['quality_report']['errors']}")
        print(f"Duplicate IDs: {len(result['quality_report']['duplicate_ids'])}")


if __name__ == "__main__":
    main()
