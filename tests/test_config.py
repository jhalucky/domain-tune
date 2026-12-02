
import pytest

from domaintune.config import load_config


def test_load_model_config():
    config = load_config("model")

    assert config["model"]["name"] == "Qwen/Qwen2.5-3B-Instruct"
    assert config["model"]["architecture"] == "causal_lm"


def test_load_config_returns_dictionary():
    config = load_config("model")

    assert isinstance(config, dict)


def test_missing_config_raises_error():
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent")


def test_invalid_config_name_raises_error():
    with pytest.raises(ValueError):
        load_config("../secrets")
