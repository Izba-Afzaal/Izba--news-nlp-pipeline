"""Scraping/feeds.py — RSS feed registry loader and liveness verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

FEEDS_YAML_PATH = Path(__file__).resolve().parents[1] / "configs" / "rss_feeds.yaml"


def load_feeds(path: Path = FEEDS_YAML_PATH) -> dict[str, list[dict[str, Any]]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data.get("categories", {})
