
import pytest

from domaintune.data.loader import load_finqa_split


def test_load_train_split():
    records = load_finqa_split("train")

    assert len(records) == 6251


def test_load_dev_split():
    records = load_finqa_split("dev")

    assert len(records) == 883


def test_load_test_split():
    records = load_finqa_split("test")

    assert len(records) == 1147


def test_invalid_split_raises_error():
    with pytest.raises(ValueError):
        load_finqa_split("validation")


def test_loaded_record_contains_required_fields():
    record = load_finqa_split("train")[0]

    assert "id" in record
    assert "pre_text" in record
    assert "table" in record
    assert "question" in record["qa"]
    assert "answer" in record["qa"]
