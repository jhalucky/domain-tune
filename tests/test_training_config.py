
import pytest

from domaintune.config import load_config
from domaintune.training.config import TrainingConfig


def test_load_training_config():
    raw_config = load_config("training")
    config = TrainingConfig.from_dict(raw_config)

    assert config.method == "qlora"
    assert config.num_epochs == 2
    assert config.max_seq_length == 3072
    assert config.fp16 is True
    assert config.bf16 is False


def test_rejects_missing_training_section():
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({})


def test_rejects_invalid_training_method():
    config = load_config("training")
    config["training"]["method"] = "full"

    with pytest.raises(ValueError):
        TrainingConfig.from_dict(config)


def test_rejects_both_fp16_and_bf16():
    config = load_config("training")
    config["training"]["bf16"] = True

    with pytest.raises(ValueError):
        TrainingConfig.from_dict(config)
