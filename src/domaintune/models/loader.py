import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME):
    """Load the tokenizer for the specified model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


def create_quantization_config():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    major, _ = torch.cuda.get_device_capability()

    compute_dtype = (
        torch.bfloat16 if major >= 8 else torch.float16
    )

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )



def load_base_model(
    model_name: str = DEFAULT_MODEL_NAME,
):
    """Load the base model using 4-bit quantization."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for 4-bit model loading."
        )

    quantization_config = create_quantization_config()

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=False,
    )

    model.config.use_cache = False

    return model


def prepare_model_for_qlora(model):
    """Prepare a quantized model for LoRA fine-tuning."""

    from peft import prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    model.config.use_cache = False

    return model
