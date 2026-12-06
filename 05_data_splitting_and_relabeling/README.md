# Stage 05 — Stratified Splitting & Borderline Mislabel Fixing (`0` Rows Removed)

- **Goal:**
  - **Step 7b (`split.py`):** Create a strict zero-leakage stratified `70/15/15` split (`48,981` Train / `10,497` Val / `10,497` Test, `random_state=42`, `use_augmentation=false`, `0` overlapping `Article_ID`/URL/title across splits).
  - **Step 7c (Exp-4 Borderline Relabeling — Zero Deletion):** Retain `100%` of `69,975` rows and fix `336` (`0.48%`) verified mislabeled borderline articles (`Cosine_Dist_To_Centroid > 0.60`, `conf >= 0.93`), including `30` `Politics -> Consumer Tech` and `31` `Consumer Tech -> Politics`.
- **Contents:**
  - `code/`: `split.py`
  - `sample_data/original_split/`: `train_sample_80.csv`, `val_sample_80.csv`, `test_sample_80.csv`, `summary.json`
  - `sample_data/relabeled_full_exp4/`: `train_sample_80.csv`, `val_sample_80.csv`, `test_sample_80.csv`, `relabeling_audit_log_full_69k_sample_80.csv`
  - `reports/`: `step_07b_data_split_report.md`
- **Run Command:**
```bash
python Preprocessing/main.py --stage split
```
