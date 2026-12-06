
from typing import Any


SYSTEM_PROMPT = (
    "You are a financial analysis assistant. "
    "Answer questions using only the provided financial context. "
    "Use numerical information carefully and do not invent figures. "
    "Perform calculations accurately when required. "
    "Return only the final answer, without explanations, "
    "reasoning steps, formulas, or introductory phrases. "
    "Include appropriate units or percentage symbols when needed. "
    "If the context does not contain enough information, "
    "respond with 'Insufficient information.'"
)



def format_training_example(
    example: dict[str, Any],
) -> dict[str, Any]:
    """Format a processed FinQA example as a chat conversation."""

    required_fields = {"context", "question", "answer"}
    missing = required_fields - example.keys()

    if missing:
        raise ValueError(
            f"Example is missing required fields: {sorted(missing)}"
        )

    context = example["context"].strip()
    question = example["question"].strip()
    answer = example["answer"].strip()

    if not context or not question or not answer:
        raise ValueError("Context, question, and answer cannot be empty.")

    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Financial Context:\n{context}\n\n"
                    f"Question:\n{question}"
                ),
            },
            {
                "role": "assistant",
                "content": answer,
            },
        ]
    }
