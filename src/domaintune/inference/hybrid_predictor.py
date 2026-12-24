
"""Hybrid financial inference using an LLM and Python calculations."""

import json
import re
from typing import Any

import torch

from domaintune.tools.financial_calculator import (
    operating_profit,
    operating_profit_margin,
    percentage_change,
)


EXTRACTION_PROMPT = """
You are a financial information extraction component.

Read the financial context and question.

Identify which supported calculation is requested:
- operating_profit
- operating_profit_margin
- percentage_change

Return ONLY valid JSON.

For operating_profit and operating_profit_margin:
{
    "metric": "operating_profit",
    "revenue": 3000,
    "operating_expenses": 2100
}

For percentage_change:
{
    "metric": "percentage_change",
    "old_value": 1500,
    "new_value": 1800
}

Rules:
- Extract numbers from the supplied context only.
- Do not calculate the answer.
- Do not invent or assume values.
- If the requested calculation or its operands cannot
  be identified, return {"metric": "unsupported"}.
- Do not include Markdown or explanations.
"""


def _generate_extraction(
    model: Any,
    tokenizer: Any,
    context: str,
    question: str,
) -> dict:
    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": (
                f"Financial Context:\n{context}\n\n"
                f"Question:\n{question}"
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0, inputs["input_ids"].shape[1]:]

    raw = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    # Accept JSON even if the model adds surrounding text.
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)

    if not match:
        raise ValueError("Model did not return valid JSON.")

    result = json.loads(match.group())

    if not isinstance(result, dict):
        raise ValueError("Extraction must be a JSON object.")

    return result


def _validate_extracted_numbers(
    extraction: dict,
    context: str,
) -> None:
    """Ensure extracted numeric operands occur in the context."""

    context_numbers = {
        float(value.replace(",", ""))
        for value in re.findall(
            r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?",
            context,
        )
    }

    for key, value in extraction.items():
        if key == "metric":
            continue

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise ValueError(f"Invalid numeric operand: {key}")

        if not float(value) in context_numbers:
            raise ValueError(
                f"Extracted value for {key} was not found in context."
            )


def generate_hybrid_answer(
    model: Any,
    tokenizer: Any,
    context: str,
    question: str,
) -> str:
    """Generate an answer using LLM extraction and Python arithmetic."""

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Financial context cannot be empty.")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    model.eval()

    extraction = _generate_extraction(
        model,
        tokenizer,
        context,
        question,
    )

    metric = extraction.get("metric")

    if metric == "unsupported":
        return "Unsupported calculation."

    _validate_extracted_numbers(extraction, context)

    if metric == "operating_profit":
        result = operating_profit(
            extraction["revenue"],
            extraction["operating_expenses"],
        )
        return f"Operating profit: {result:g}"

    if metric == "operating_profit_margin":
        result = operating_profit_margin(
            extraction["revenue"],
            extraction["operating_expenses"],
        )
        return f"Operating profit margin: {result:.2f}%"

    if metric == "percentage_change":
        result = percentage_change(
            extraction["old_value"],
            extraction["new_value"],
        )
        return f"Percentage change: {result:.2f}%"

    return "Unsupported calculation."
