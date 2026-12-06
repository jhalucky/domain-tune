
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)


def create_lora_config(
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    """Create a LoRA configuration for fine-tuning."""

    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")

    if not isinstance(alpha, int) or isinstance(alpha, bool) or alpha <= 0:
        raise ValueError("LoRA alpha must be a positive integer.")

    if not 0.0 <= dropout < 1.0:
        raise ValueError("LoRA dropout must be in [0.0, 1.0).")

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank, 
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    )


def attach_lora_adapters(model, config=None):
    """Attach LoRA adapters to a prepared base model."""

    if config is None:
        config = create_lora_config()

    model = get_peft_model(model, config)

    model.print_trainable_parameters()

    return model
