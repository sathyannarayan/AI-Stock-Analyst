"""
Configuration loader and validator for the AI Stock Trader.
Loads config.yaml and exposes a typed config object; no hardcoded parameters.
"""

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and return configuration from config.yaml.

    Args:
        config_path: Path to config file. Defaults to config.yaml in project root.

    Returns:
        Dictionary of configuration key-value pairs.

    Raises:
        FileNotFoundError: If config file does not exist.
        yaml.YAMLError: If config is invalid YAML.
    """
    if config_path is None:
        # Assume project root is parent of src/
        project_root = Path(__file__).resolve().parent.parent
        config_path = project_root / "config.yaml"

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    if not raw:
        raise ValueError("Config file is empty")

    return validate_config(raw)


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Validate required keys and types. Returns validated config (with defaults if needed).

    Args:
        raw: Parsed YAML dictionary.

    Returns:
        Validated config dict with expected types.
    """
    required = {
        "MAX_BUDGET": (int, float),
        "MAX_ALLOCATION_PER_TRADE": (int, float),
        "CONFIDENCE_THRESHOLD": (int, float),
        "STOP_LOSS_PCT": (int, float),
        "TAKE_PROFIT_PCT": (int, float),
        "SCRAPE_INTERVAL_MINS": (int,),
        "NEWS_URL": (str,),
        "REQUEST_TIMEOUT_SECS": (int,),
        "SCRAPER_RETRIES": (int,),
        "ZERODHA_API_KEY": (str,),
        "ZERODHA_ACCESS_TOKEN": (str,),
        "ZERODHA_API_SECRET": (str,),
        "TRADING_SYMBOL": (str,),
        "TRADING_EXCHANGE": (str,),
        "BACKTEST_SLIPPAGE_PCT": (int, float),
        "BACKTEST_BROKERAGE_PER_ORDER": (int, float),
        "BACKTEST_START_DATE": (str,),
        "BACKTEST_END_DATE": (str,),
        "FINETUNED_MODEL_PATH": (str,),
        "TRAIN_PNL_POSITIVE_THRESHOLD": (int, float),
        "TRAIN_PNL_NEGATIVE_THRESHOLD": (int, float),
        "TRAIN_EPOCHS": (int,),
        "TRAIN_BATCH_SIZE": (int,),
        "TRAIN_LEARNING_RATE": (int, float),
        "TRAIN_VAL_RATIO": (int, float),
        "LOG_LEVEL": (str,),
        "LOG_DIR": (str,),
    }

    out: dict[str, Any] = {}
    for key, allowed_types in required.items():
        if key not in raw:
            raise KeyError(f"Missing required config key: {key}")
        val = raw[key]
        if not isinstance(val, allowed_types):
            raise TypeError(
                f"Config key '{key}' must be one of {allowed_types}, got {type(val).__name__}"
            )
        out[key] = val

    # Sanity checks
    if out["MAX_BUDGET"] <= 0:
        raise ValueError("MAX_BUDGET must be positive")
    if not (0 < out["MAX_ALLOCATION_PER_TRADE"] <= 100):
        raise ValueError("MAX_ALLOCATION_PER_TRADE must be in (0, 100]")
    if not (0 <= out["CONFIDENCE_THRESHOLD"] <= 1):
        raise ValueError("CONFIDENCE_THRESHOLD must be in [0, 1]")
    if out["STOP_LOSS_PCT"] <= 0 or out["TAKE_PROFIT_PCT"] <= 0:
        raise ValueError("STOP_LOSS_PCT and TAKE_PROFIT_PCT must be positive")
    if out["SCRAPE_INTERVAL_MINS"] < 1:
        raise ValueError("SCRAPE_INTERVAL_MINS must be >= 1")

    return out


def get_config_path() -> Path:
    """Return default config file path (project root / config.yaml)."""
    return Path(__file__).resolve().parent.parent / "config.yaml"
