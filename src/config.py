
from pathlib import Path

import yaml


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration file path
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """
    Load project configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing project configuration.
    """
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")

    return config


# Load configuration when this module is imported
CONFIG = load_config()
