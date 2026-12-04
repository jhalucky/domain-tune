from typing import Any

SYSTEM_PROMPT = (
    "You are a financial analyst assistant. "
    "Answer questions using the provided financial context. "
    "Use the available numerical information carefully. "
    "Do not invent figures or assumptions. "
    "If the context does not contain enough information, say so. "
    "Keep the answer concise and include appropriate units. "
)

def format_training_example(
        example: dict[str, Any]
) -> dict[str, Any]:

    required_fields = {"context", "question", "answer"}
    missing = required_fields - example.keys()

    if missing:
        raise ValueError(f"Example is missing required fields: {sorted(missing)}")

    context = example["context"].strip()
    question = example["question"].strip()
    answer = example["answer"].strip()

    if not context or not question or not answer:
        raise ValueError("Context, question, and answer cannot be empty.")

    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": {
                    f"Financial Context:\n{context}\n\n"
                    f"Question:\n{question}"
                }
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]
    }