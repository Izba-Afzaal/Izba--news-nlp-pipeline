"""Data_Clean/main.py — Step 2: Data Cleaning & Validation Pipeline.

Reads:  Scraper_Data/scrapped_data.csv (untouched!)
Writes:
  - Clean_Data/clean_data.csv        (UTF-8 BOM, Excel-friendly, all valid clean records)
  - Clean_Data/summary.json          (full PRD stats + removed_reasons + source diversity check)
  - Clean_Data/cleaning_stats.csv    (compact summary table for Excel / report / slides)
  - reports/step_02_cleaning_report.md
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Data_Clean.utils import (
    check_and_dedup_description,
    clean_author_field,
    clean_text,
    fingerprint_text,
    is_corrupted_text,
    is_english_text,
    load_clean_config,
    normalize_url_for_dedup,
    parse_and_validate_date,
)
from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed


def write_step_02_report(report_path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Step 2 Report: Data Cleaning & Validation",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Input Dataset:** `{summary['input_csv']}` (`{summary['records_received']:,}` rows)",
        f"- **Output Dataset:** `{summary['output_csv']}` (`{summary['records_remaining']:,}` rows)",
        f"- **Total Removed:** `{summary['records_removed']:,}` (`{summary['removal_rate_pct']}%`)",
        f"- **Elapsed Time:** `{summary['elapsed_sec']}s` | **Random State:** `{summary['random_state']}`",
        "",
        "## 1. Removal Breakdown by Reason",
        "",
        "| Removal Reason | Count | % of Raw Input |",
        "| --- | ---: | ---: |",
    ]
    total_in = max(summary["records_received"], 1)
    for reason, cnt in summary["removed_reasons"].items():
        pct = cnt / total_in * 100.0
        lines.append(f"| `{reason}` | {cnt:,} | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "## 2. Field-Level Cleaning Operations Performed",
            "",
            f"- **URLs Normalized (query/fragment stripped before dedup):** `{summary['operations_stats']['urls_normalized']:,}`",
            f"- **Generic Authors Cleaned to NaN (`Staff Reporter`, `Editorial`, `AP`, etc.):** `{summary['operations_stats']['authors_cleaned_to_nan']:,}`",
            f"- **Content-to-Description Redundant Overlaps Deduplicated:** `{summary['operations_stats']['description_overlaps_deduped']:,}`",
            f"- **Boilerplate Phrases Stripped (articles modified):** `{summary['operations_stats']['boilerplate_modified_articles']:,}`",
            "",
            "## 3. Clean Category Distribution (No Artificial Trimming)",
            "",
            "| Category | Clean Articles | Share |",
            "| --- | ---: | ---: |",
        ]
    )
    total_out = max(summary["records_remaining"], 1)
    for cat, cnt in summary["category_distribution"].items():
        lines.append(f"| `{cat}` | {cnt:,} | {cnt / total_out * 100.0:.2f}% |")

    lines.extend(
        [
            "",
            "## 4. Source Diversity Check (Bias Indicator)",
            "",
            f"- **Unique Sources Remaining:** `{summary['source_diversity_check']['unique_sources']}`",
            f"- **Dominance Threshold (Global):** `{summary['source_diversity_check']['global_threshold_pct']}%`",
            f"- **Global Dominance Warnings:** `{len(summary['source_diversity_check']['global_warnings'])}`",
            f"- **Per-Category Dominance Warnings (≥{summary['source_diversity_check']['per_category_threshold_pct']}%):** `{len(summary['source_diversity_check']['per_category_warnings'])}`",
            "",
        ]
    )
    if summary["source_diversity_check"]["global_warnings"]:
        lines.append("### Global Warnings:")
        for w in summary["source_diversity_check"]["global_warnings"]:
            lines.append(f"- **WARNING:** `{w['source']}` contributes `{w['count']:,}` articles (`{w['share_pct']}%`)")
        lines.append("")
    if summary["source_diversity_check"]["per_category_warnings"]:
        lines.append("### Per-Category Concentration Notes:")
        for w in summary["source_diversity_check"]["per_category_warnings"]:
            lines.append(
                f"- **NOTE:** In `{w['category']}`, `{w['source']}` contributes `{w['count']:,}` articles (`{w['share_pct']}%`)"
            )
        lines.append("")

    lines.extend(
        [
            "## 5. Clean Dataset Quality Metrics",
            "",
            f"- **Duplicate Normalized URLs Remaining:** `{summary['post_clean_verification']['duplicate_urls']}`",
            f"- **Duplicate Titles Remaining:** `{summary['post_clean_verification']['duplicate_titles']}`",
            f"- **Avg Title Length:** `{summary['post_clean_verification']['avg_title_chars']}` chars",
            f"- **Avg Content Length:** `{summary['post_clean_verification']['avg_content_words']}` words",
            f"- **Valid Author Present:** `{summary['post_clean_verification']['non_null_authors']:,}` / `{summary['records_remaining']:,}`",
            f"- **Non-Redundant Description Present:** `{summary['post_clean_verification']['non_empty_descriptions']:,}` / `{summary['records_remaining']:,}`",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_data_cleaning() -> dict[str, Any]:
    start_ts = time.monotonic()
    cfg = load_clean_config()
    set_global_seed(int(cfg["random_state"]))
    logger = get_logger("data_clean", log_dir=ROOT_DIR / "logs")

    input_csv = ROOT_DIR / cfg["input_csv"]
    output_csv = ROOT_DIR / cfg["output_csv"]
    summary_json = ROOT_DIR / cfg["summary_json"]
    stats_csv = ROOT_DIR / cfg["stats_csv"]
    report_md = ROOT_DIR / cfg["report_md"]

    logger.info("Loading raw dataset from %s", input_csv)
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    records_received = len(df)
    logger.info("Loaded %d raw records.", records_received)

    val_cfg = cfg["validation"]
    dedup_cfg = cfg["deduplication"]
    txt_cfg = cfg["text_cleaning"]
    auth_cfg = cfg["author_cleaning"]
    div_cfg = cfg["source_diversity"]

    generic_authors = {p.lower().strip() for p in auth_cfg["generic_patterns"]}
    prefix_len = int(dedup_cfg["check_near_duplicate_prefix_chars"])

    removed_reasons: Counter[str] = Counter(
        {
            "missing_title": 0,
            "missing_content": 0,
            "invalid_url": 0,
            "invalid_date": 0,
            "future_date": 0,
            "too_old_date": 0,
            "exact_duplicate_url": 0,
            "exact_duplicate_title": 0,
            "exact_duplicate_content": 0,
            "near_duplicate": 0,
            "invalid_title_length": 0,
            "too_short_content": 0,
            "corrupted_text": 0,
            "non_english": 0,
            "boilerplate_only": 0,
        }
    )

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    seen_contents: set[str] = set()
    seen_prefixes: set[str] = set()

    urls_normalized = 0
    authors_cleaned_to_nan = 0
    description_overlaps_deduped = 0
    boilerplate_modified_articles = 0

    clean_rows: list[dict[str, Any]] = []

    for row in df.itertuples(index=False):
        raw_id = getattr(row, "Article_ID", None)
        raw_url = getattr(row, "URL", "") or getattr(row, "Origin", "")
        raw_title = getattr(row, "Title", "")
        raw_content = getattr(row, "Content", "")
        raw_desc = getattr(row, "Description", "")
        raw_time = getattr(row, "Time", "")
        raw_tz = getattr(row, "Timezone", "UTC")
        raw_author = getattr(row, "Author", "")
        raw_source = getattr(row, "Source", "")
        raw_category = getattr(row, "Category", "")
        raw_domain = getattr(row, "Domain", "")
        raw_lang = getattr(row, "Language", "en")
        raw_tags = getattr(row, "Tags", "")

        # 1. URL validation & query-param stripping (source-level dedup)
        url_ok, norm_url = normalize_url_for_dedup(raw_url)
        if not url_ok:
            removed_reasons["invalid_url"] += 1
            continue
        if norm_url != str(raw_url).strip():
            urls_normalized += 1

        if dedup_cfg["check_exact_url"] and norm_url in seen_urls:
            removed_reasons["exact_duplicate_url"] += 1
            continue

        # 2. Text & Unicode normalization + HTML/boilerplate cleaning
        title_clean = clean_text(
            raw_title,
            unicode_norm=txt_cfg["unicode_normalization"],
            decode_entities=txt_cfg["decode_html_entities"],
            strip_html=txt_cfg["strip_html_tags"],
            remove_boilerplate=False,
        )
        if not title_clean:
            removed_reasons["missing_title"] += 1
            continue

        content_no_bp = clean_text(
            raw_content,
            unicode_norm=txt_cfg["unicode_normalization"],
            decode_entities=txt_cfg["decode_html_entities"],
            strip_html=txt_cfg["strip_html_tags"],
            remove_boilerplate=False,
        )
        if not content_no_bp:
            removed_reasons["missing_content"] += 1
            continue

        content_clean = clean_text(
            content_no_bp,
            unicode_norm=txt_cfg["unicode_normalization"],
            decode_entities=False,
            strip_html=False,
            remove_boilerplate=txt_cfg["remove_boilerplate_phrases"],
        )
        if content_clean != content_no_bp:
            boilerplate_modified_articles += 1
        if not content_clean:
            removed_reasons["boilerplate_only"] += 1
            continue

        # 3. Date range validation (min_year onwards + no future dates)
        iso_time, date_status = parse_and_validate_date(
            raw_time,
            min_year=int(val_cfg["min_year"]),
            allow_future_days=int(val_cfg["allow_future_days_tolerance"]),
        )
        if date_status != "ok":
            removed_reasons[date_status] += 1
            continue

        # 4. Length, corruption & English checks
        if not (val_cfg["min_title_chars"] <= len(title_clean) <= val_cfg["max_title_chars"]) or len(title_clean.split()) < val_cfg["min_title_words"]:
            removed_reasons["invalid_title_length"] += 1
            continue

        words_count = len(content_clean.split())
        if len(content_clean) < val_cfg["min_content_chars"] or words_count < val_cfg["min_content_words"]:
            removed_reasons["too_short_content"] += 1
            continue

        if is_corrupted_text(
            content_clean,
            max_non_ascii_ratio=float(val_cfg["max_non_ascii_ratio"]),
            min_alpha_ratio=float(val_cfg["min_alpha_ratio"]),
        ):
            removed_reasons["corrupted_text"] += 1
            continue

        if val_cfg.get("language_filter") == "en" and not is_english_text(content_clean):
            removed_reasons["non_english"] += 1
            continue

        # 5. Exact Title, Exact Content, and Near-Duplicate checks
        title_fp = fingerprint_text(title_clean)
        if dedup_cfg["check_exact_title"] and title_fp in seen_titles:
            removed_reasons["exact_duplicate_title"] += 1
            continue

        content_fp = fingerprint_text(content_clean)
        if dedup_cfg["check_exact_content"] and content_fp in seen_contents:
            removed_reasons["exact_duplicate_content"] += 1
            continue

        prefix_fp = fingerprint_text(content_clean[:prefix_len])
        if prefix_len > 0 and prefix_fp in seen_prefixes:
            removed_reasons["near_duplicate"] += 1
            continue

        # 6. Author cleaning (generic bylines -> NaN)
        cleaned_author, author_was_generic = clean_author_field(raw_author, generic_authors)
        if author_was_generic:
            authors_cleaned_to_nan += 1

        # 7. Description cleaning + Content-to-Description overlap deduplication
        desc_clean = clean_text(
            raw_desc,
            unicode_norm=txt_cfg["unicode_normalization"],
            decode_entities=txt_cfg["decode_html_entities"],
            strip_html=txt_cfg["strip_html_tags"],
            remove_boilerplate=txt_cfg["remove_boilerplate_phrases"],
        )
        desc_overlapped = False
        if txt_cfg["deduplicate_description_against_content"] and desc_clean:
            desc_clean, desc_overlapped = check_and_dedup_description(
                desc_clean,
                content_clean,
                overlap_threshold=float(txt_cfg["description_overlap_threshold"]),
            )
            if desc_overlapped:
                description_overlaps_deduped += 1

        # Record hashes as seen
        seen_urls.add(norm_url)
        seen_titles.add(title_fp)
        seen_contents.add(content_fp)
        seen_prefixes.add(prefix_fp)

        clean_rows.append(
            {
                "Article_ID": int(raw_id) if pd.notna(raw_id) else len(clean_rows) + 1,
                "Title": title_clean,
                "Source": clean_text(raw_source),
                "URL": norm_url,
                "Origin": norm_url,
                "Author": cleaned_author,  # None becomes clean NaN in DataFrame/CSV
                "Time": iso_time,
                "Timezone": clean_text(raw_tz) or "UTC",
                "Category": clean_text(raw_category).lower(),
                "Description": desc_clean if desc_clean else None,
                "Content": content_clean,
                "Domain": clean_text(raw_domain).lower(),
                "Word_Count": words_count,
                "Char_Count": len(content_clean),
                "Language": "en",
                "Tags": clean_text(raw_tags) if pd.notna(raw_tags) else "",
            }
        )

    clean_df = pd.DataFrame(clean_rows)
    records_remaining = len(clean_df)
    records_removed = records_received - records_remaining

    # Save Clean_Data/clean_data.csv (UTF-8 BOM for clean Excel viewing)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = output_csv.with_suffix(".csv.tmp")
    clean_df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    tmp_csv.replace(output_csv)

    # Source Diversity Check (Global >= 30%, Per-Category >= 50%)
    global_thresh = float(div_cfg["dominance_warning_threshold_pct"])
    cat_thresh = float(div_cfg["per_category_warning_threshold_pct"])

    source_counts = clean_df["Source"].value_counts()
    global_warnings = []
    for src, cnt in source_counts.items():
        pct = round(cnt / max(records_remaining, 1) * 100.0, 2)
        if pct >= global_thresh:
            logger.warning("SOURCE DIVERSITY WARNING: '%s' accounts for %.2f%% (%d) of clean dataset!", src, pct, cnt)
            global_warnings.append({"source": str(src), "count": int(cnt), "share_pct": pct})

    per_cat_warnings = []
    for cat, grp in clean_df.groupby("Category"):
        cat_total = len(grp)
        for src, cnt in grp["Source"].value_counts().items():
            pct = round(cnt / max(cat_total, 1) * 100.0, 2)
            if pct >= cat_thresh:
                logger.warning("PER-CATEGORY CONCENTRATION NOTE: In '%s', '%s' = %.2f%% (%d)", cat, src, pct, cnt)
                per_cat_warnings.append({"category": str(cat), "source": str(src), "count": int(cnt), "share_pct": pct})

    elapsed = round(time.monotonic() - start_ts, 2)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": int(cfg["random_state"]),
        "input_csv": cfg["input_csv"],
        "output_csv": cfg["output_csv"],
        "records_received": int(records_received),
        "records_removed": int(records_removed),
        "records_remaining": int(records_remaining),
        "removal_rate_pct": round(records_removed / max(records_received, 1) * 100.0, 2),
        "elapsed_sec": elapsed,
        "removed_reasons": {k: int(v) for k, v in removed_reasons.items()},
        "operations_stats": {
            "urls_normalized": int(urls_normalized),
            "authors_cleaned_to_nan": int(authors_cleaned_to_nan),
            "description_overlaps_deduped": int(description_overlaps_deduped),
            "boilerplate_modified_articles": int(boilerplate_modified_articles),
        },
        "cleaning_operations_performed": [
            "URL validation & query-parameter/fragment stripping before deduplication",
            "Unicode NFKC normalization, HTML entity decoding, HTML tag removal, smart-quote standardization",
            "Publisher boilerplate phrase removal (newsletter/promo/copyright/read-more)",
            "Exact deduplication on normalized URL, normalized Title, and normalized Content SHA-256",
            f"Near-duplicate detection on first {prefix_len} normalized content characters",
            f"Date range validation ({val_cfg['min_year']}-01-01 to present UTC; future & pre-{val_cfg['min_year']} dates removed)",
            "Generic author byline cleaning ('Staff Reporter', 'Editorial', 'AP', 'Reuters', etc. -> NaN)",
            "Content-to-Description overlap detection & deduplication (>=80% overlap removed from Description)",
            "Length, corruption (non-ASCII/alpha ratio), and English language validation",
            "Source diversity & concentration audit (global >=30% warning, per-category >=50% note)",
        ],
        "category_distribution": {str(k): int(v) for k, v in clean_df["Category"].value_counts().to_dict().items()},
        "source_diversity_check": {
            "unique_sources": int(clean_df["Source"].nunique()),
            "global_threshold_pct": global_thresh,
            "per_category_threshold_pct": cat_thresh,
            "global_warnings": global_warnings,
            "per_category_warnings": per_cat_warnings,
            "top_10_sources": [
                {"source": str(s), "count": int(c), "share_pct": round(c / max(records_remaining, 1) * 100.0, 2)}
                for s, c in source_counts.head(10).items()
            ],
        },
        "post_clean_verification": {
            "duplicate_urls": int(clean_df["URL"].duplicated().sum()),
            "duplicate_titles": int(clean_df["Title"].str.lower().duplicated().sum()),
            "missing_required_core": {
                col: int(clean_df[col].isna().sum()) for col in ["Title", "Source", "URL", "Time", "Content", "Category"]
            },
            "non_null_authors": int(clean_df["Author"].notna().sum()),
            "nan_authors": int(clean_df["Author"].isna().sum()),
            "non_empty_descriptions": int(clean_df["Description"].notna().sum()),
            "avg_title_chars": round(float(clean_df["Title"].str.len().mean()), 2) if records_remaining else 0.0,
            "avg_content_words": round(float(clean_df["Word_Count"].mean()), 2) if records_remaining else 0.0,
        },
    }

    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write compact human-readable CSV report (Clean_Data/cleaning_stats.csv)
    stats_rows = [
        {"Metric_Group": "Overview", "Metric": "Records Received (Raw)", "Count": records_received, "Pct_of_Raw": 100.0},
        {"Metric_Group": "Overview", "Metric": "Records Removed (Total)", "Count": records_removed, "Pct_of_Raw": summary["removal_rate_pct"]},
        {"Metric_Group": "Overview", "Metric": "Records Remaining (Clean)", "Count": records_remaining, "Pct_of_Raw": round(records_remaining / max(records_received, 1) * 100.0, 2)},
    ]
    for reason, cnt in removed_reasons.items():
        stats_rows.append(
            {
                "Metric_Group": "Removed_Reason",
                "Metric": reason,
                "Count": int(cnt),
                "Pct_of_Raw": round(cnt / max(records_received, 1) * 100.0, 2),
            }
        )
    for op_name, cnt in summary["operations_stats"].items():
        stats_rows.append(
            {
                "Metric_Group": "Field_Cleaning",
                "Metric": op_name,
                "Count": int(cnt),
                "Pct_of_Raw": round(cnt / max(records_received, 1) * 100.0, 2),
            }
        )
    for cat, cnt in summary["category_distribution"].items():
        stats_rows.append(
            {
                "Metric_Group": "Clean_Category",
                "Metric": cat,
                "Count": int(cnt),
                "Pct_of_Raw": round(cnt / max(records_remaining, 1) * 100.0, 2),
            }
        )
    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False, encoding="utf-8-sig")

    # Write detailed Step 2 Markdown Report
    write_step_02_report(report_md, summary)

    logger.info(
        "Step 2 Cleaning COMPLETE in %.2fs | Received=%d | Removed=%d | Remaining=%d",
        elapsed,
        records_received,
        records_removed,
        records_remaining,
    )
    return summary


if __name__ == "__main__":
    run_data_cleaning()
