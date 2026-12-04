from peft import LoraConfig, TaskType

def create_lora_config(
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    """Create a LoRA configuration for fine-tuning."""

    if rank <= 0:
        raise ValueError("LoRA rank must be positive integer.")

    if alpha <= 0:
        raise ValueError("LoRA alpha must be positive integer.")

    if not (0.0 <= dropout <= 1.0):
        raise ValueError("LoRA dropout must be between 0.0 and 1.0")

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=["q_proj", "v_proj"],
    )



