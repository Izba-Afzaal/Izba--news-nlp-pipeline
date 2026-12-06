"""Scraping/main.py — Entry point for Step 1 (Data Scraping) & PRD export.

Supports:
  python Scraping/main.py                 # Run/resume balanced 60K RSS scraping
  python Scraping/main.py --export-only   # Export current CSV to Scraper_Data/scrapped_data.csv & summary.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Scraping.utils import export_to_scraper_data, load_scraping_config
from src.scraper.rss_scraper import run_scraper
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Balanced 60K RSS Scraper")
    parser.add_argument("--export-only", action="store_true", help="Export collected CSV to Scraper_Data/scrapped_data.csv and summary.json.")
    parser.add_argument("--limit-per-category", type=int, default=None, help="Optional cap per category.")
    args = parser.parse_args()

    scrape_cfg = load_scraping_config()
    if not args.export_only:
        master_cfg = load_config(ROOT_DIR / "configs" / "config.yaml")
        run_scraper(config=master_cfg, root_dir=ROOT_DIR, limit_per_category=args.limit_per_category)

    summary = export_to_scraper_data(
        source_csv=ROOT_DIR / "data" / "raw" / "articles_raw.csv",
        output_csv=ROOT_DIR / scrape_cfg["output_csv"],
        summary_json=ROOT_DIR / scrape_cfg["summary_json"],
    )
    print(f"Exported {summary['total_articles']:,} articles -> {scrape_cfg['output_csv']} & {scrape_cfg['summary_json']}")


if __name__ == "__main__":
    main()
