# Step 2 Report: Data Cleaning & Validation

- **Generated (UTC):** `2026-11-28T09:02:07.077580+00:00`
- **Input Dataset:** `Scraper_Data/scrapped_data.csv` (`70,000` rows)
- **Output Dataset:** `Clean_Data/clean_data.csv` (`69,976` rows)
- **Total Removed:** `24` (`0.03%`)
- **Elapsed Time:** `366.68s` | **Random State:** `42`

## 1. Removal Breakdown by Reason

| Removal Reason | Count | % of Raw Input |
| --- | ---: | ---: |
| `missing_title` | 0 | 0.00% |
| `missing_content` | 0 | 0.00% |
| `invalid_url` | 1 | 0.00% |
| `invalid_date` | 0 | 0.00% |
| `future_date` | 0 | 0.00% |
| `too_old_date` | 0 | 0.00% |
| `exact_duplicate_url` | 0 | 0.00% |
| `exact_duplicate_title` | 11 | 0.02% |
| `exact_duplicate_content` | 0 | 0.00% |
| `near_duplicate` | 11 | 0.02% |
| `invalid_title_length` | 0 | 0.00% |
| `too_short_content` | 0 | 0.00% |
| `corrupted_text` | 0 | 0.00% |
| `non_english` | 1 | 0.00% |
| `boilerplate_only` | 0 | 0.00% |

## 2. Field-Level Cleaning Operations Performed

- **URLs Normalized (query/fragment stripped before dedup):** `0`
- **Generic Authors Cleaned to NaN (`Staff Reporter`, `Editorial`, `AP`, etc.):** `1,227`
- **Content-to-Description Redundant Overlaps Deduplicated:** `22,420`
- **Boilerplate Phrases Stripped (articles modified):** `5,132`

## 3. Clean Category Distribution (No Artificial Trimming)

| Category | Clean Articles | Share |
| --- | ---: | ---: |
| `sports` | 10,000 | 14.29% |
| `business` | 9,999 | 14.29% |
| `technology` | 9,998 | 14.29% |
| `health` | 9,997 | 14.29% |
| `politics` | 9,996 | 14.28% |
| `energy` | 9,995 | 14.28% |
| `stock` | 9,991 | 14.28% |

## 4. Source Diversity Check (Bias Indicator)

- **Unique Sources Remaining:** `87`
- **Dominance Threshold (Global):** `30.0%`
- **Global Dominance Warnings:** `0`
- **Per-Category Dominance Warnings (≥50.0%):** `2`

### Per-Category Concentration Notes:
- **NOTE:** In `sports`, `ClutchPoints` contributes `6,280` articles (`62.8%`)
- **NOTE:** In `stock`, `24/7 Wall St` contributes `5,143` articles (`51.48%`)

## 5. Clean Dataset Quality Metrics

- **Duplicate Normalized URLs Remaining:** `0`
- **Duplicate Titles Remaining:** `0`
- **Avg Title Length:** `72.63` chars
- **Avg Content Length:** `951.87` words
- **Valid Author Present:** `68,749` / `69,976`
- **Non-Redundant Description Present:** `47,556` / `69,976`
