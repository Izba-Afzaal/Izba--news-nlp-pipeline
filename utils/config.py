"""Configuration loader, validator, and snapshot manager.

Guarantees single-source-of-truth: every parameter used in code comes from
configs/config.yaml, and each pipeline step saves an exact snapshot of the
active configuration alongside its outputs/reports.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_SECTIONS = [
    "project",
    "paths",
    "scraper",
    "preprocessing",
    "feature_engineering",
    "clustering",
    "split",
    "model",
    "training",
    "thresholding",
    "evaluation",
    "prediction",
]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the YAML configuration file."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must define a YAML mapping: {path}")

    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate required sections and critical project constraints."""
    missing = [sec for sec in REQUIRED_TOP_LEVEL_SECTIONS if sec not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    if "random_state" not in config["project"]:
        raise ValueError("config.project.random_state must be set for reproducibility.")

    if config["project"].get("use_augmentation", False):
        raise ValueError(
            "config.project.use_augmentation must remain False per project rules."
        )

    if not config["split"].get("stratify", False):
        raise ValueError(
            "config.split.stratify must be True so train/val/test share the same labels."
        )


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 fingerprint of the active config."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def ensure_project_dirs(config: dict[str, Any], root_dir: str | Path | None = None) -> None:
    """Create all project directories declared under config['paths']."""
    base = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parents[2]
    for rel_path in config["paths"].values():
        (base / rel_path).mkdir(parents=True, exist_ok=True)


def save_config_snapshot(
    config: dict[str, Any],
    step_name: str,
    snapshot_dir: str | Path | None = None,
) -> Path:
    """Persist an exact YAML snapshot of the active config for a pipeline step."""
    root = Path(__file__).resolve().parents[2]
    out_dir = Path(snapshot_dir) if snapshot_dir else root / config["paths"]["reports_dir"] / "config_snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    cfg_hash = compute_config_hash(config)
    out_path = out_dir / f"{step_name}_{timestamp}_{cfg_hash}.yaml"

    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False, allow_unicode=True)

    return out_path
