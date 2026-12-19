"""Configuration loader for AI Customer Support Agent."""

from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration and environment variables from .env."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
