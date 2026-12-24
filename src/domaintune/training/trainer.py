
from pathlib import Path
from typing import Any

import math

from transformers import PreTrainedTokenizerBase

from domaintune.training.config import TrainingConfig

IGNORE_INDEX = -100


def tokenize_training_example(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize a conversation and mask non-assistant tokens."""

    messages = example.get("messages")

    if not messages:
        raise ValueError("Example must contain messages.")

    if messages[-1].get("role") != "assistant":
        raise ValueError("The final message must be from the assistant.")

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")

    # Render prompt and complete conversation as text.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Prompt text is not a prefix of the full conversation."
        )

    # Tokenize both rendered strings without adding special tokens.
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
    )["input_ids"]

    # Find the longest common token prefix.
    common_prefix_length = 0

    for prompt_token, full_token in zip(prompt_ids, full_ids):
        if prompt_token != full_token:
            break

        common_prefix_length += 1

    if common_prefix_length >= len(full_ids):
        raise ValueError("No assistant target tokens found.")


    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"Conversation exceeds maximum sequence length: "
            f"{len(full_ids)} > {max_seq_length}."
        )

    input_ids = full_ids

    labels = (
        [IGNORE_INDEX] * common_prefix_length
        + full_ids[common_prefix_length:]
    )

    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError("No assistant target tokens found.")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def train_model(
    model: Any,
    tokenizer: Any,
    train_dataset: list[dict[str, list[int]]],
    eval_dataset: list[dict[str, list[int]]],
    config: TrainingConfig,
    output_dir: str | Path = "experiments/qlora",
) -> dict[str, Any]:
    """Train a QLoRA model using Hugging Face Trainer."""

    if not train_dataset:
        raise ValueError("Training dataset cannot be empty.")

    if not eval_dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    if not getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("Model must be loaded in 4-bit for QLoRA.")

    trainable_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters.")

    if not all("lora_" in name for name in trainable_parameters):
        raise ValueError(
            "Expected only LoRA adapter parameters to be trainable."
        )

    # Heavy dependencies are imported only when training starts.
    from transformers import (
        Trainer as HFTrainer,
        TrainingArguments as HFTrainingArguments,
    )

    from domaintune.training.collator import CausalLMCollator

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = math.ceil(
        len(train_dataset)
        / (
            config.per_device_train_batch_size
            * config.gradient_accumulation_steps
        )
    )

    total_training_steps = steps_per_epoch * config.num_epochs

    warmup_steps = math.ceil(
        total_training_steps * config.warmup_ratio
    )

    print(f"Total training steps: {total_training_steps}")
    print(f"Warmup steps: {warmup_steps}")

    training_args = HFTrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=config.num_epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=config.fp16,
        bf16=config.bf16,
        logging_steps=config.logging_steps,
        eval_strategy=config.evaluation_strategy,
        eval_steps=config.eval_steps,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        warmup_steps=warmup_steps,
        weight_decay=config.weight_decay,
        lr_scheduler_type=config.lr_scheduler_type,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
    )

    data_collator = CausalLMCollator(tokenizer=tokenizer)

    trainer = HFTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    train_result = trainer.train(
        resume_from_checkpoint=True
        if config.resume_from_checkpoint
        else None
    )

    trainer.save_model(str(output_path / "final_adapter"))
    tokenizer.save_pretrained(str(output_path / "final_adapter"))

    eval_metrics = trainer.evaluate()

    return {
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "output_dir": str(output_path / "final_adapter"),
        "global_step": trainer.state.global_step,
    }
