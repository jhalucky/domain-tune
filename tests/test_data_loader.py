
import json

import pytest

from domaintune.data.loader import load_finqa_split


def test_loader_validates_every_record(tmp_path, monkeypatch):
    import domaintune.data.loader as loader

    monkeypatch.setattr(loader, "RAW_DATA_DIR", tmp_path)

    valid_record = {
        "id": "example-1",
        "pre_text": [],
        "post_text": [],
        "table": [],
        "qa": {
            "question": "What is the answer?",
            "answer": "42",
            "program": "42",
            "exe_ans": 42,
        },
    }

    invalid_record = {
        "id": "example-2",
        "pre_text": [],
        "post_text": [],
        "table": [],
        "qa": {},
    }

    (tmp_path / "train.json").write_text(
        json.dumps([valid_record, invalid_record]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing fields"):
        load_finqa_split("train")
