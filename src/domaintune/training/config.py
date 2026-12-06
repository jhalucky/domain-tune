
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    method: str
    num_epochs: int
    learning_rate: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    gradient_checkpointing: bool
    fp16: bool
    bf16: bool
    logging_steps: int
    evaluation_strategy: str
    eval_steps: int
    save_strategy: str
    save_steps: int
    save_total_limit: int
    warmup_ratio: float
    weight_decay: float
    lr_scheduler_type: str
    load_best_model_at_end: bool
    metric_for_best_model: str
    greater_is_better: bool
    resume_from_checkpoint: bool

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "TrainingConfig":
        training = config.get("training")

        if not isinstance(training, dict):
            raise ValueError( # noqa: TRY004
                "Missing or invalid training configuration."
                )

        required_fields = {
            "method",
            "num_epochs",
            "learning_rate",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "max_seq_length",
            "gradient_checkpointing",
            "fp16",
            "bf16",
            "logging_steps",
            "evaluation_strategy",
            "eval_steps",
            "save_strategy",
            "save_steps",
            "save_total_limit",
            "warmup_ratio",
            "weight_decay",
            "lr_scheduler_type",
        }

        missing = required_fields - training.keys()

        if missing:
            raise ValueError(
                f"Missing training configuration fields: {sorted(missing)}"
            )

        instance = cls(**training)

        if instance.method != "qlora":
            raise ValueError("Only QLoRA training is currently supported.")

        if instance.num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")

        if instance.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if instance.per_device_train_batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if instance.gradient_accumulation_steps <= 0:
            raise ValueError("Gradient accumulation must be positive.")

        if instance.max_seq_length <= 0:
            raise ValueError("max_seq_length must be positive.")

        if instance.fp16 and instance.bf16:
            raise ValueError("FP16 and BF16 cannot both be enabled.")

        if not 0.0 <= instance.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1).")

        if instance.logging_steps <= 0 or instance.eval_steps <= 0:
            raise ValueError("Logging and evaluation steps must be positive.")

        if instance.save_steps <= 0 or instance.save_total_limit <= 0:
            raise ValueError("Checkpoint settings must be positive.")

        return instance
