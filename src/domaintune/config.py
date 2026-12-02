
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"


def load_config(name: str) -> dict[str, Any]:
    """Load a YAML configuration file by name."""

    if not name or Path(name).name != name:
        raise ValueError("Configuration name must be a valid filename.")

    config_path = CONFIG_DIR / f"{name}.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration '{name}' must contain a YAML mapping."
        )

    return config
