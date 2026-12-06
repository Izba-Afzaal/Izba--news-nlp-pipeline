# Stage 01 — Balanced RSS News Scraping

- **Goal:** Collect `70,000` balanced English articles (`7` RSS categories × `10,000` each) with exact URLs, full content, author/date metadata, and crash-safe CSV checkpointing (`0` duplicate URLs/titles).
- **Contents:**
  - `code/`: `main.py`, `feeds.py`, `request_scraper.py`, `selenium_scraper.py`, `utils.py`, `config.json`, `scraper/`
  - `sample_data/`: `scrapped_data_sample_80.csv` (`80` balanced rows across `7` categories), `summary.json`
  - `reports/`: `step_00_workflow_and_setup_report.md`, `step_01_scraping_report.md`
- **Run Commands:**
```bash
python Scraping/main.py
python Scraping/main.py --limit-per-category 50    # Quick test
python Scraping/main.py --export-only              # Export checkpoints to CSV
```
