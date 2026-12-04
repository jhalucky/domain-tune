
from scripts.prepare_data import prepare_split


def test_prepare_train_split():
    result = prepare_split("train")

    assert result["source_records"] == 6251
    assert result["prepared"] + result["rejected"] == 6251
    assert result["quality_report"]["invalid"] == 0
