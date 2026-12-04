
from typing import Any


def format_table(table: list[list[Any]]) -> str:
    """Convert a FinQA table into readable text."""

    if not table:
        return ""

    return "\n".join(
        " | ".join(str(cell).strip() for cell in row)
        for row in table
    )


def clean_text(text: str) -> str:
    """Normalize whitespace without removing numerical information."""

    return " ".join(text.split())


def preprocess_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw FinQA record into a structured example."""

    qa = record["qa"]

    context_parts = []

    pre_text = [
        clean_text(text)
        for text in record.get("pre_text", [])
        if clean_text(text)
    ]

    post_text = [
        clean_text(text)
        for text in record.get("post_text", [])
        if clean_text(text)
    ]

    if pre_text:
        context_parts.append("\n".join(pre_text))

    table_text = format_table(record.get("table", []))

    if table_text:
        context_parts.append("Financial Table:\n" + table_text)

    if post_text:
        context_parts.append("\n".join(post_text))

    return {
        "id": record["id"],
        "context": "\n\n".join(context_parts),
        "question": clean_text(qa["question"]),
        "answer": qa["answer"].strip(),
        "reasoning_program": qa["program"],
        "numerical_answer": qa["exe_ans"],
    }
