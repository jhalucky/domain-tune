
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from domaintune.data.formatter import SYSTEM_PROMPT


def generate_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    question: str,
    max_new_tokens: int = 128,
) -> str:
    """Generate a concise answer to a financial question."""

    if not context.strip():
        raise ValueError("Financial context cannot be empty.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    messages = [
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

    model.eval()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return answer.strip()
