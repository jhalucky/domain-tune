
from unittest.mock import Mock

import pytest

from domaintune.config import load_config
from domaintune.training.config import TrainingConfig
from domaintune.training.trainer import train_model


@pytest.fixture
def config():
    return TrainingConfig.from_dict(load_config("training"))


@pytest.fixture
def valid_model():
    model = Mock()
    model.is_loaded_in_4bit = True
    model.named_parameters.return_value = [
        ("base_model.model.layers.0.q_proj.lora_A.default.weight",
         Mock(requires_grad=True)),
        ("base_model.model.layers.0.q_proj.lora_B.default.weight",
         Mock(requires_grad=True)),
    ]
    return model


@pytest.fixture
def dataset():
    return [
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [-100, 2, 3],
        }
    ]


def test_rejects_empty_training_dataset(
    valid_model, config, dataset, tmp_path
):
    with pytest.raises(ValueError, match="Training dataset"):
        train_model(
            valid_model,
            Mock(),
            [],
            dataset,
            config,
            tmp_path,
        )


def test_rejects_empty_eval_dataset(
    valid_model, config, dataset, tmp_path
):
    with pytest.raises(ValueError, match="Evaluation dataset"):
        train_model(
            valid_model,
            Mock(),
            dataset,
            [],
            config,
            tmp_path,
        )


def test_rejects_non_quantized_model(config, dataset, tmp_path):
    model = Mock()
    model.is_loaded_in_4bit = False

    with pytest.raises(ValueError, match="4-bit"):
        train_model(
            model,
            Mock(),
            dataset,
            dataset,
            config,
            tmp_path,
        )


def test_rejects_non_lora_trainable_parameters(
    config, dataset, tmp_path
):
    model = Mock()
    model.is_loaded_in_4bit = True
    model.named_parameters.return_value = [
        ("base_model.model.layers.0.q_proj.weight",
         Mock(requires_grad=True))
    ]

    with pytest.raises(ValueError, match="LoRA"):
        train_model(
            model,
            Mock(),
            dataset,
            dataset,
            config,
            tmp_path,
        )



from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def test_train_model_runs_and_saves_adapter(
    valid_model, config, dataset, tmp_path
):
    tokenizer = MagicMock()
    tokenizer.save_pretrained = MagicMock()

    train_result = SimpleNamespace(
        metrics={"train_loss": 0.85}
    )

    trainer_instance = MagicMock()
    trainer_instance.train.return_value = train_result
    trainer_instance.evaluate.return_value = {
        "eval_loss": 0.72
    }
    trainer_instance.state.global_step = 10

    with (
        patch(
            "transformers.Trainer",
            return_value=trainer_instance,
        ) as trainer_class,
        patch("transformers.TrainingArguments") as args_class,
    ):
        from domaintune.training.trainer import train_model

        result = train_model(
            model=valid_model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            eval_dataset=dataset,
            config=config,
            output_dir=tmp_path,
        )

    assert result["train_metrics"]["train_loss"] == 0.85
    assert result["eval_metrics"]["eval_loss"] == 0.72
    assert result["global_step"] == 10

    expected_adapter_path = str(tmp_path / "final_adapter")

    trainer_instance.save_model.assert_called_once_with(
        expected_adapter_path
    )
    tokenizer.save_pretrained.assert_called_once_with(
        expected_adapter_path
    )

    trainer_class.assert_called_once()
    args_class.assert_called_once()

