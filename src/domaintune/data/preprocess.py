from typing import Any

def format_table(table: list[list[Any]]) -> str:

    if not table:
        return ""

    rows = []

    for row in table:
        rows.append(" | ".join(str(cell) for cell in row))

    return "\n".join(rows)

def preprocess_record(record: dict[str, Any]) -> dict[str, Any]:

    qa = record["qa"]

    context_parts = []

    pre_part = record.get("pre_text", [])
    post_text = record.get("post_text", [])

    if pre_part:
        context_parts.append("".join(pre_part))

    table_text = format_table(record.get("table", []))

    if table_text:
        context_parts.append("Financial Table:\n" + table_text)

    if post_text:
        context_parts.append("".join(post_text))

    return {
        "id": record["id"],
        "context": "\n\n".join(context_parts),
        "question": qa["question"],
        "answer": qa["answer"],
        "reasoning_program": qa["program"],
        "numerical_answer": qa["exe_ans"],
        }