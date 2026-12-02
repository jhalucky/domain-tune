import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data"/ "raw"

REQUIRED_TOP_LEVEL = {"id", "pre_text", "post_text", "table", "qa"}
REQUIRED_QA_FIELDS = {"question", "answer", "program", "exe_ans"}

def load_finqa_split(split: str) -> list[dict[str, Any]]:
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"Invalid split name: {split}")

    file_path = RAW_DATA_DIR / f"{split}.json"

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"{split}.json must contain a JSON list")

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a dictionary")

        missing = REQUIRED_TOP_LEVEL - record.keys()

        if missing:
            raise ValueError(f"Record {index} is missing fields: {missing}")

        qa = record["qa"]

        if not isinstance(qa, dict):
            raise ValueError(f"Record {index} 'qa' field must be a dictionary")

        missing_qa = REQUIRED_QA_FIELDS - qa.keys()
        if missing_qa:
            raise ValueError(f"Record {index} 'qa' field is missing fields: {sorted(missing_qa)}")


        return records
