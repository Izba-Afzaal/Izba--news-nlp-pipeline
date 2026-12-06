"""Scraping/utils.py — Shared helpers for Scraping stage & PRD Scraper_Data export."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SCRAPING_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_scraping_config(path: Path = SCRAPING_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _single_line(series: pd.Series) -> pd.Series:
    """Replace embedded newlines/tabs with single spaces so every CSV row is 1 clean line."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.replace(r" {2,}", " ", regex=True)
        .str.strip()
    )


def _extract_meta_fields(meta_series: pd.Series) -> tuple[list[str], list[int], list[str], list[str]]:
    domains, word_counts, languages, tags_list = [], [], [], []
    for raw in meta_series.fillna("{}"):
        try:
            m = json.loads(raw) if isinstance(raw, str) else {}
        except Exception:
            m = {}
        domains.append(str(m.get("domain", "")))
        word_counts.append(int(m.get("content_words", 0)))
        languages.append(str(m.get("language", "en")))
        tags = m.get("tags", [])
        tags_list.append(", ".join(str(t) for t in tags[:10]) if isinstance(tags, list) else "")
    return domains, word_counts, languages, tags_list


def export_to_scraper_data(
    source_csv: Path,
    output_csv: Path,
    summary_json: Path,
) -> dict[str, Any]:
    """Convert raw checkpoint CSV into clean, Excel-friendly PRD Scraper_Data/scrapped_data.csv & summary.json."""
    df = pd.read_csv(source_csv, encoding="utf-8")

    domains, word_counts, languages, tags_list = _extract_meta_fields(df["metadata"])
    clean_url = _single_line(df["url"])

    prd_df = pd.DataFrame(
        {
            "Article_ID": df["id"].astype(int),
            "Title": _single_line(df["title"]),
            "Source": _single_line(df["source_name"]),
            "URL": clean_url,
            "Origin": clean_url,
            "Author": _single_line(df["author"]),
            "Time": _single_line(df["published_time"]),
            "Timezone": "UTC",
            "Category": _single_line(df["category"]),
            "Description": _single_line(df["description"]),
            "Content": _single_line(df["full_content"]),
            "Domain": domains,
            "Word_Count": word_counts,
            "Language": "en",
            "Tags": tags_list,
        }
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = output_csv.with_suffix(".csv.tmp")
    # utf-8-sig adds UTF-8 BOM so Microsoft Excel displays all quotes & punctuation cleanly
    prd_df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    tmp_csv.replace(output_csv)

    required_cols = ["Article_ID", "Title", "Source", "URL", "Origin", "Author", "Time", "Timezone", "Category", "Description", "Content"]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_articles": int(len(prd_df)),
        "columns": list(prd_df.columns),
        "category_distribution": {str(k): int(v) for k, v in prd_df["Category"].value_counts().to_dict().items()},
        "unique_sources": int(prd_df["Source"].nunique()),
        "sources_breakdown": {str(k): int(v) for k, v in prd_df["Source"].value_counts().to_dict().items()},
        "missing_fields": {col: int((prd_df[col].isna() | (prd_df[col].astype(str).str.strip() == "")).sum()) for col in required_cols},
        "duplicate_urls": int(prd_df["URL"].duplicated().sum()),
        "duplicate_titles": int(prd_df["Title"].astype(str).str.strip().str.lower().duplicated().sum()),
        "avg_title_chars": round(float(prd_df["Title"].astype(str).str.len().mean()), 2) if len(prd_df) else 0.0,
        "avg_description_chars": round(float(prd_df["Description"].astype(str).str.len().mean()), 2) if len(prd_df) else 0.0,
        "avg_content_words": round(float(prd_df["Word_Count"].mean()), 2) if len(prd_df) else 0.0,
        "output_csv": str(output_csv),
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
