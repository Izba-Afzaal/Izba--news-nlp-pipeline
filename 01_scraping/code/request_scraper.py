"""Scraping/request_scraper.py — Request-based article fetcher and extractor."""

from __future__ import annotations

from src.scraper.extractor import (
    HEADERS,
    fetch_and_extract_article,
    normalize_url,
    validate_article,
)

__all__ = [
    "HEADERS",
    "fetch_and_extract_article",
    "normalize_url",
    "validate_article",
]
