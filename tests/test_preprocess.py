
from domaintune.data.loader import load_finqa_split
from domaintune.data.preprocess import format_table, preprocess_record


def test_format_table():
    table = [
        ["Year", "Revenue"],
        ["2024", "$500"],
    ]

    result = format_table(table)

    assert "Year | Revenue" in result
    assert "2024 | $500" in result


def test_format_empty_table():
    assert format_table([]) == ""


def test_preprocess_record_structure():
    record = load_finqa_split("train")[0]
    result = preprocess_record(record)

    assert result["id"] == record["id"]
    assert result["question"] == record["qa"]["question"]
    assert result["answer"] == record["qa"]["answer"]
    assert result["reasoning_program"] == record["qa"]["program"]
    assert isinstance(result["context"], str)


def test_preprocess_includes_financial_context():
    record = load_finqa_split("train")[0]
    result = preprocess_record(record)

    assert result["context"]
    assert result["question"]
    assert result["answer"]
