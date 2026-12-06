"""Configuration loading and deterministic seeding utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    path = env_path if env_path is not None else (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and ensure required output directories exist."""
    _load_dotenv()
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg


def resolve_path(rel_or_abs: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path relative to project root (or given base_dir)."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    return root / p


def ensure_dirs(cfg: dict[str, Any], base_dir: str | Path | None = None) -> None:
    """Create configured artifact directories if absent."""
    for key in ("raw_dir", "processed_dir", "tables_dir", "figures_dir"):
        if key in cfg.get("paths", {}):
            resolve_path(cfg["paths"][key], base_dir).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int, torch_num_threads: int | None = None) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch_num_threads is not None:
        torch.set_num_threads(int(torch_num_threads))
