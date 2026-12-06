
import json
import time

from contextlib import nullcontext
from pathlib import Path
from typing import Any

from domaintune.evaluation.metrics import (
    exact_match,
    numerical_accuracy,
    token_f1,
)
from domaintune.inference.predictor import generate_answer


def extract_example(example: dict[str, Any]) -> dict[str, str]:
    """Extract context, question, and reference answer."""

    messages = example.get("messages", [])

    if len(messages) != 3:
        raise ValueError("Example must contain exactly three messages.")

    user_message = messages[1].get("content", "")
    reference = messages[2].get("content", "").strip()

    separator = "\n\nQuestion:\n"

    if separator not in user_message:
        raise ValueError("Question separator not found.")

    context, question = user_message.split(separator, 1)

    context = context.strip()

    if context.startswith("Financial Context:\n"):
        context = context[len("Financial Context:\n"):]

    if not context or not question.strip() or not reference:
        raise ValueError("Context, question, and answer cannot be empty.")

    return {
        "id": str(example.get("id", "")),
        "context": context,
        "question": question.strip(),
        "reference": reference,
    }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    output_path: str | Path | None = None,
    max_examples: int | None = None,
    disable_adapters: bool = False,
) -> dict[str, Any]:
    """Evaluate a model on financial question-answer examples."""

    if not examples:
        raise ValueError("Evaluation dataset cannot be empty.")

    if max_examples is not None and max_examples <= 0:
        raise ValueError("max_examples must be positive.")

    selected_examples = (
        examples[:max_examples]
        if max_examples is not None
        else examples
    )

    predictions = []
    latencies = []

    adapter_context = (
        model.disable_adapter()
        if disable_adapters and hasattr(model, "disable_adapter")
        else nullcontext()
    )

    model.eval()

    with adapter_context:
        for index, raw_example in enumerate(selected_examples):
            example = extract_example(raw_example)

            start_time = time.perf_counter()

            prediction = generate_answer(
                model=model,
                tokenizer=tokenizer,
                context=example["context"],
                question=example["question"],
            )

            latency = time.perf_counter() - start_time
            latencies.append(latency)

            predictions.append({
                "id": example["id"],
                "question": example["question"],
                "prediction": prediction,
                "reference": example["reference"],
                "exact_match": exact_match(
                    prediction, example["reference"]
                ),
                "numerical_accuracy": numerical_accuracy(
                    prediction, example["reference"]
                ),
                "token_f1": token_f1(
                    prediction, example["reference"]
                ),
                "latency_seconds": latency,
            })

            if (index + 1) % 25 == 0:
                print(
                    f"Evaluated {index + 1}/"
                    f"{len(selected_examples)} examples"
                )

    count = len(predictions)

    results = {
        "num_examples": count,
        "exact_match": sum(
            item["exact_match"] for item in predictions
        ) / count,
        "numerical_accuracy": sum(
            item["numerical_accuracy"] for item in predictions
        ) / count,
        "token_f1": sum(
            item["token_f1"] for item in predictions
        ) / count,
        "average_latency_seconds": sum(latencies) / count,
        "predictions": predictions,
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

    return results
