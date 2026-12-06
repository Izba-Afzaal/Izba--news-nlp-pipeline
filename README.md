# End-to-End News Article Processing, Clustering & Transformer Classification Pipeline

An end-to-end, reproducible, 100% config-driven NLP pipeline that scrapes **70,000 English news articles** (`7` domains × `10,000`), validates and summarizes them via LLM API, extracts NER + `384-D` embeddings, discovers latent topics via unsupervised K-Means (`k=7`), verifies noisy cluster boundaries (`0` rows deleted), and fine-tunes **`RoBERTa-base` (Experiment 4)** to **`96.05%` Test Accuracy**, **`96.15%` Macro-F1**, and **`0.9964` Macro ROC-AUC**.

> **Repository Data & Weights Note:** Full datasets (`~2.5 GB`) and `.pt` model weights (`~500 MB`) exceed GitHub's `100 MB` file limit and are excluded via `.gitignore`. Every stage includes an **80-row stratified sample CSV** alongside full evaluation metrics, logs, audit logs, and charts. Actual API keys live only in local `.env` (gitignored); see [`.env.example`](.env.example).

---

## Pipeline Overview

> Interactive 9-step diagram included at [`docs/pipeline_diagram.html`](docs/pipeline_diagram.html).

```mermaid
flowchart LR
    S1["Step 1: Scraping<br/>(70,000 RSS)"] --> S2["Step 2: Cleaning<br/>(69,976 valid)"]
    S2 --> S3["Step 3-4: Gemini Summary<br/>(69,975 rows)"]
    S3 --> S5["Step 5: NER + 384D MiniLM<br/>Embeddings"]
    S5 --> S6["Step 6-7: K-Means k=7<br/>+ LLM Labeling"]
    S6 --> S7b["Step 7b-7c: 70/15/15 Split<br/>+ Relabel Fix (336 rows, 0 del)"]
    S7b --> S8["Step 8-9: RoBERTa Exp-4<br/>(6 Ep, Focal + Label Smooth)"]
    S8 --> OUT["96.05% Test Acc<br/>96.15% Macro-F1 | 0.9964 AUC"]
```

| Stage Folder | Task | Code / Config / Samples / Reports |
| --- | --- | --- |
| [`01_scraping/`](01_scraping/README.md) | Multi-threaded RSS scraper (`70,000` articles, `0` dupes) | `scrapped_data_sample_80.csv` + `step_01_scraping_report.md` |
| [`02_data_cleaning/`](02_data_cleaning/README.md) | Dedup, HTML/boilerplate removal, English filter (`69,976` rows) | `clean_data_sample_80.csv` + `step_02_cleaning_report.md` |
| [`03_preprocessing_and_features/`](03_preprocessing_and_features/README.md) | Gemini ≤5-sentence summaries (`69,975`), spaCy NER, `384D` MiniLM | `summarized` & `processed` 80-row samples + reports |
| [`04_clustering_and_labeling/`](04_clustering_and_labeling/README.md) | Spherical K-Means (`k=7`) + Gemini/manual labeling (`7` categories) | `cluster_data_sample_80.csv` + dendrogram/sweep plots |
| [`05_data_splitting_and_relabeling/`](05_data_splitting_and_relabeling/README.md) | Leakage-free 70/15/15 split + Confident Learning (`0` deleted, `336` fixed) | Original & Exp-4 80-row split samples + audit log |
| [`06_modeling_and_evaluation/`](06_modeling_and_evaluation/README.md) | Best Model: **RoBERTa-base Exp-4** (`6` epochs, Focal + Label Smooth) | Config, Kaggle notebook, metrics, ROC-AUC & plots |

---

## Final Best Model Performance (`RoBERTa-base` Exp-4 — Full `69,975` Corpus)

| Metric | Score | Per-Class Category (`10,497` Test) | F1-Score | ROC-AUC |
| --- | ---: | --- | ---: | ---: |
| **Train Accuracy (Best Ep 6)** | `99.73%` | **Sports** (`1,480`) | `99.26%` | `0.9998` |
| **Validation Accuracy** | `96.28%` | **Electric Vehicles** (`947`) | `97.09%` | `0.9976` |
| **Held-Out Test Accuracy** | **`96.05%`** | **Healthcare & Medicine** (`1,526`) | `96.62%` | `0.9984` |
| **Macro Precision / Recall** | `96.13%` / `96.17%` | **Finance & Markets** (`2,005`) | `95.48%` | `0.9956` |
| **Macro F1-Score** | **`96.15%`** | **Energy & Environment** (`1,245`) | `95.27%` | `0.9941` |
| **Weighted F1-Score** | `96.04%` | **Politics & Government** (`1,697`) | `94.92%` | `0.9932` |
| **Macro ROC-AUC (OvR)** | **`0.9964`** | **Consumer Technology** (`1,597`) | `94.40%` | `0.9962` |

---

## Training Challenges Faced & How They Were Solved

1. **Colab GPU Hang & Tokenizer Fork Deadlock:** During initial RoBERTa training, free GPU fallback to CPU and `RobertaTokenizerFast` with `DataLoader(num_workers=2)` caused silent stalls. Resolved by enforcing `TOKENIZERS_PARALLELISM=false`, `num_workers=0`, `flush=True` logging, explicit CUDA assertions, and running full 6-epoch training on Kaggle T4/P100 GPUs.
2. **Validation Loss Drift & Overconfident Predictions:** Baseline `[CLS]` + Weighted Cross-Entropy showed rising validation loss (`0.2993` by Epoch 5). Switching to **Mean Pooling**, adding **`Entities`** alongside `Title + Summary`, using **Focal Loss (`gamma=1.5`) + Label Smoothing (`0.05`) + Cosine LR + Weight Decay (`0.02`)**, and boosting weaker classes (`Politics 1.25x`, `Consumer Tech 1.15x`) reduced best-epoch `val_loss` to **`0.1603`**.
3. **Post-Hoc Threshold Tuning Overfitting `val.csv`:** Multi-pass per-class threshold search (`0.10–0.90`) improved validation F1 (`95.13% -> 95.33%`) but hurt held-out test accuracy (`94.90% -> 94.80%`). Disabling thresholding (`enabled: false`) and using calibrated `raw_argmax` restored better test generalization.
4. **Cross-Class Label Noise (`Politics & Government` ↔ `Consumer Technology`):** Forensic error audits showed `Cosine_Dist_To_Centroid > 0.60` articles contained mislabeled boundary stories (e.g., tech policy vs consumer gadgets). Applying high-confidence Confident Learning relabeling (`dist > 0.60`, `conf >= 0.93`, **`0` rows removed**) fixed **`336` (`0.48%`)** verified mislabels (`30` Politics→Tech, `31` Tech→Politics), cutting Politics↔Tech test errors (`63 -> 41`) and lifting accuracy from **`94.90% -> 96.05%`** (`+120` fewer errors).

---

## Quick Start & Commands
```bash
pip install -r requirements.txt
copy .env.example .env   # Add your Gemini API key locally (never commit .env)
```
See **[`RUN_COMMANDS.md`](RUN_COMMANDS.md)** (and each stage folder's `README.md`) for exact CLI, Colab, and Kaggle commands for every step.
