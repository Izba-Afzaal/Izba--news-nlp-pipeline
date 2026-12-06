# Stage 02 — Data Cleaning & Validation

- **Goal:** Deduplicate URLs/titles/content, normalize Unicode (`NFKC`), strip HTML & boilerplate (`5,132` articles), remove generic authors (`1,227`), filter non-English rows, and validate dates (`70,000 -> 69,976` clean articles; only `24` removed).
- **Contents:**
  - `code/`: `main.py`, `utils.py`, `config.json`
  - `sample_data/`: `clean_data_sample_80.csv` (`80` rows), `cleaning_stats.csv`, `summary.json`
  - `reports/`: `step_02_cleaning_report.md`
- **Run Command:**
```bash
python Data_Clean/main.py
```
