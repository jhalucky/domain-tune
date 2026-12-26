
"""Hybrid financial inference using an LLM and the FinQA interpreter."""

import json
import re
from typing import Any

import torch

from domaintune.tools.finqa_interpreter import execute_program
from domaintune.inference.reasoning_validator import validate_program
from domaintune.inference.semantic_validator import (
    validate_semantic_structure,
)




PROGRAM_EXTRACTION_PROMPT = """
You are a financial reasoning program generator.

Your task is to translate a financial question into a FinQA program.

Supported operations:
- add(a, b)
- subtract(a, b)
- multiply(a, b)
- divide(a, b)
- greater(a, b)
- exp(a, b)
- table_sum(row_label, none)
- table_average(row_label, none)
- table_max(row_label, none)
- table_min(row_label, none)

Rules:
1. Use only information available in the supplied financial context.
2. Use exact numerical operands from the context or supplied table.
3. Use table operations when the question asks for a sum,
   average, minimum, or maximum across a table row.
4. Use #0, #1, etc. to reference previous operation results.
5. Use const_100 for multiplication by 100.
6. Use const_m1 for negative one.
7. Do not calculate the final answer yourself.
8. Do not invent values or table row labels.
9. Return one valid sequential FinQA program.
10. If the question cannot be answered from the supplied information,
    return {"program": "unsupported"}.

Return ONLY valid JSON in this format:

{"program": "subtract(3000, 2100)"}
"""


def _generate_program(
    model: Any,
    tokenizer: Any,
    context: str,
    question: str,
    table: list[list] | None = None,
) -> str:
    """Ask the fine-tuned model to generate a FinQA program."""

    table_text = ""

    if table is not None:
        table_text = (
            "\n\nStructured Financial Table:\n"
            + json.dumps(table, ensure_ascii=False)
        )

    messages = [
        {
            "role": "system",
            "content": PROGRAM_EXTRACTION_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Financial Context:\n{context}"
                f"{table_text}\n\n"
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

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=192,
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

    match = re.search(
        r"\{.*\}",
        raw,
        flags=re.DOTALL,
    )

    if not match:
        raise ValueError("Model did not return valid JSON.")

    try:
        result = json.loads(match.group())
    except json.JSONDecodeError as exc:
        raise ValueError("Model returned malformed JSON.") from exc

    if not isinstance(result, dict):
        raise ValueError("Model response must be a JSON object.")

    if set(result) != {"program"}:
        raise ValueError("Model response must contain only 'program'.")

    program = result["program"]

    if not isinstance(program, str) or not program.strip():
        raise ValueError("Generated program must be a non-empty string.")

    return program.strip()



def generate_hybrid_answer(
    model: Any,
    tokenizer: Any,
    context: str,
    question: str,
    table: list[list] | None = None,
) -> str:
    """
    Generate a FinQA program, validate it, and execute it safely.
    """

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Financial context cannot be empty.")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if table is not None and (
        not isinstance(table, list)
        or not table
    ):
        raise ValueError("Table must be a non-empty list.")

    model.eval()

    program = _generate_program(
        model=model,
        tokenizer=tokenizer,
        context=context,
        question=question,
        table=table,
    )

    if program.lower() == "unsupported":
        return "Insufficient information."

    validation_errors = validate_program(
        program=program,
        context=context,
        table=table,
    )

    if validation_errors:
        raise ValueError(
            "Generated program failed validation: "
            + "; ".join(validation_errors)
        )

    semantic_errors = validate_semantic_structure(
    question=question,
    program=program,
)

    if semantic_errors:
        raise ValueError(
            "Generated program failed semantic validation: "
            + "; ".join(semantic_errors)
        )

    result = execute_program(
        program,
        table=table,
    )

    return f"Answer: {result:g}"
