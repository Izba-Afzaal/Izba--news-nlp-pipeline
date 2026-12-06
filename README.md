# End-to-End News Article Processing, Unsupervised Clustering & Transformer Classification Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20FP16-orange.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.05%25-brightgreen.svg)]()
[![Macro F1](https://img.shields.io/badge/Macro%20F1-96.15%25-brightgreen.svg)]()
[![Macro ROC-AUC](https://img.shields.io/badge/Macro%20ROC--AUC-99.64%25-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

A modular, reproducible, **100% JSON config-driven** Natural Language Processing (NLP) pipeline that scrapes **70,000 English news articles** (`7` categories × `10,000`), cleans and deduplicates them to **69,976 articles**, summarizes **69,975 articles** via **Google Gemini API**, extracts **spaCy NER entities + 384-dimensional Sentence-BERT embeddings** (`all-MiniLM-L6-v2`), discovers semantic news topics via **Spherical K-Means (`k=7`)**, validates labels via **Gemini API + manual review**, refines borderline label noise without deleting any records (`0` rows removed), and fine-tunes **`roberta-base` (Experiment 4, 6 Epochs)** to **`96.05%` Test Accuracy**, **`96.15%` Macro-F1**, and **`99.64%` Macro ROC-AUC**.

> **Note for GitHub Visitors:** To keep this repository lightweight and GitHub-compliant (`<100 MB` limit), full datasets (`~2.5 GB`) and `.pt` model weights (`499.87 MB`) are excluded via `.gitignore`. Every dataset stage includes an **80-row stratified sample CSV** preserving the exact schema, while all `summary.json`, config files, logs, audit logs, evaluation reports, and plots reflect the **full 70,000 → 69,975 production corpus**. Real API keys stay in local `.env` only; see [`.env.example`](.env.example).

---

## 1. End-to-End Pipeline Architecture

> Interactive 9-step HTML flowchart included at [`docs/pipeline_diagram.html`](docs/pipeline_diagram.html).

```mermaid
flowchart LR
    S1["Step 1: Scraping<br/>70,000 RSS articles"] --> S2["Step 2: Data Cleaning<br/>69,976 valid rows"]
    S2 --> S3["Step 3-4: Gemini Summary<br/>69,975 rows (<=5 sent.)"]
    S3 --> S5["Step 5: spaCy NER<br/>+ 384D MiniLM Embeddings"]
    S5 --> S6["Step 6-7: K-Means k=7<br/>+ LLM & Manual Labeling"]
    S6 --> S7b["Step 7b: 70/15/15 Split<br/>48,981 / 10,497 / 10,497"]
    S7b --> S7c["Step 7c: Borderline Audit<br/>336 fixed (0 deleted)"]
    S7c --> S8["Step 8-9: RoBERTa Exp-4<br/>6 Epochs, Focal + LS"]
    S8 --> OUT["96.05% Test Acc<br/>96.15% F1 | 0.9964 AUC"]
```

---

## 2. Training Challenges Faced & How They Were Solved

Instead of stopping at the first baseline, we followed a systematic **diagnose → hypothesize → fix → verify** loop:

1. **Colab GPU Hang & Tokenizer Fork Deadlock:**
   - *Problem:* Initial `roberta-base` training stalled silently due to Colab free GPU fallback to CPU and `RobertaTokenizerFast` deadlocking with `DataLoader(num_workers=2)`.
   - *Solution:* Enforced `TOKENIZERS_PARALLELISM=false`, `num_workers=0`, `flush=True` progress logging, explicit CUDA assertions, and executed full 6-epoch training on Kaggle T4/P100 GPUs.
2. **Validation Loss Drift & Overconfident Baseline Predictions (`Val Loss = 0.2993`):**
   - *Problem:* Standard `[CLS]` pooling + Weighted Cross-Entropy on `Title + Summary` became overconfident by Epochs 4–5 (`Val Loss` climbed to `0.2993`).
   - *Solution:* Added **`Entities`** alongside `Title + Summary`, switched to **Mean Pooling** + a **`384`-dim custom head**, replaced Cross-Entropy with **Focal Loss (`gamma=1.5`) + Label Smoothing (`0.05`) + Cosine LR + Weight Decay (`0.02`)**, and boosted weaker classes (`Politics: 1.25x`, `Consumer Tech: 1.15x`) — dropping validation loss to **`0.1603`**.
3. **Post-Hoc Threshold Tuning Overfitting the Validation Set:**
   - *Problem:* Wide per-class threshold grid search (`0.10–0.90`) inflated validation F1 (`95.13% → 95.33%`) but reduced held-out test accuracy (`94.90% → 94.80%`).
   - *Solution:* Disabled post-hoc thresholding (`thresholding.enabled = false`) and used calibrated `raw_argmax`, restoring stronger generalization.
4. **Cross-Class Label Noise (`Politics & Government` ↔ `Consumer Technology`):**
   - *Problem:* Error analysis revealed identical `Politics ↔ Consumer Tech` confusion across multiple models caused by noisy unsupervised K-Means assignments on borderline stories (`Cosine_Dist_To_Centroid > 0.60`).
   - *Solution:* Applied high-confidence Confident Learning relabeling (`dist > 0.60`, `conf >= 0.93`) while keeping **100% of all `69,975` articles (`0` rows deleted)** — fixing **`336` (`0.48%`)** verified mislabels (`30` Politics→Tech, `31` Tech→Politics), cutting Politics↔Tech test errors (`63 → 41`), and lifting Test Accuracy from **`94.90% → 96.05%`** (`+120` fewer errors) over **6 epochs**.

---

## 3. Final Best Model Performance (`RoBERTa-base` Exp-4, 6 Epochs)

| Overall Metric | Score | Per-Class Category (`10,497` Test) | Precision | Recall | F1-Score | ROC-AUC | Wrong / Support |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Train Accuracy (Ep 6)** | `99.73%` | **Sports** | `99.26%` | `99.26%` | **`99.26%`** | `0.9998` | `11 / 1,480` |
| **Validation Accuracy** | `96.28%` | **Electric Vehicles** | `97.15%` | `97.04%` | **`97.09%`** | `0.9976` | `28 / 947` |
| **Held-Out Test Accuracy** | **`96.05%`** | **Healthcare & Medicine** | `95.81%` | `97.44%` | **`96.62%`** | `0.9984` | `39 / 1,526` |
| **Macro Precision** | `96.13%` | **Finance & Markets** | `95.55%` | `95.41%` | **`95.48%`** | `0.9956` | `92 / 2,005` |
| **Macro Recall** | `96.17%` | **Energy & Environment** | `95.12%` | `95.42%` | **`95.27%`** | `0.9941` | `57 / 1,245` |
| **Macro F1-Score** | **`96.15%`** | **Politics & Government** | `95.69%` | `94.17%` | **`94.92%`** | `0.9932` | `99 / 1,697` |
| **Macro ROC-AUC (OvR)** | **`0.9964`** | **Consumer Technology** | `94.37%` | `94.43%` | **`94.40%`** | `0.9962` | `89 / 1,597` |

### Confusion Matrix (`10,497` Held-Out Test Articles)
![Confusion Matrix](06_modeling_and_evaluation/reports/step_09_roberta_exp4_confusion_matrix.png)

### Multi-Class OvR ROC-AUC Curves (`Macro AUC = 0.9964`)
![ROC-AUC Curves](06_modeling_and_evaluation/reports/step_09_roberta_exp4_roc_auc.png)

### 6-Epoch Training & Validation Curves
![Training Curves](06_modeling_and_evaluation/reports/step_08_roberta_exp4_training_curves.png)

---

## 4. Project Folder Structure

```text
Izba--news-nlp-pipeline/
├── README.md                              # Overall summary, results & training challenges
├── RUN_COMMANDS.md                        # Exact CLI, Colab & Kaggle commands for every step
├── .env.example                           # Safe API key template (actual .env excluded)
├── .gitignore                             # Excludes .env, *.pt weights, full CSVs & caches
├── requirements.txt                       # Python dependencies
├── pipeline.py                            # Top-level pipeline runner
├── configs/                               # Master YAML configs (config.yaml, rss_feeds.yaml, label_map.json)
├── docs/                                  # Interactive 9-step HTML pipeline diagram
├── utils/                                 # Shared config, logger & reproducibility seed utilities
│
├── 01_scraping/                           # Step 1: code/, sample_data/ (80 rows), reports/, README.md
├── 02_data_cleaning/                      # Step 2: code/, sample_data/ (80 rows), reports/, README.md
├── 03_preprocessing_and_features/         # Steps 3-5: code/, notebooks/, sample_data/ (80 rows), reports/, README.md
├── 04_clustering_and_labeling/            # Steps 6-7: code/, notebooks/, sample_data/ (80 rows), reports/, README.md
├── 05_data_splitting_and_relabeling/      # Steps 7b-7c: code/, sample_data/ (80 rows + audit), reports/, README.md
└── 06_modeling_and_evaluation/            # Steps 8-9: RoBERTa Exp-4 code/, configs/, notebooks/, results/, reports/
```

---

## 5. Step-by-Step Setup & Execution Guide

```bash
# 1. Clone & enter repository
git clone https://github.com/Izba-Afzaal/Izba--news-nlp-pipeline.git
cd Izba--news-nlp-pipeline

# 2. Install dependencies & configure local .env
pip install -r requirements.txt
copy .env.example .env    # Add your Google AI Studio GEMINI_API_KEY locally

# 3. Run pipeline stages (see RUN_COMMANDS.md for full options)
python Scraping/main.py
python Data_Clean/main.py
python Preprocessing/main.py --stage summarize
python Preprocessing/main.py --stage features
python Clustering/main.py
python Preprocessing/main.py --stage split
python Model/main.py --stage all --config Model/config_roberta_exp4_full_relabeled.json
```

> Full stage-by-stage commands (including Colab/Kaggle notebooks and single-article live prediction) are documented in **[`RUN_COMMANDS.md`](RUN_COMMANDS.md)** and inside each stage folder's `README.md`.

---

## 6. Key Hyperparameters (`config_roberta_exp4_full_relabeled.json`)

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| **Backbone** | `roberta-base` (`124.9M`) | 12-layer Encoder Transformer for news NLU |
| **Input Columns** | `Title + Summary + Entities` (`max_length=256`) | Combines headline, Gemini summary, and spaCy NER entities |
| **Pooling & Head** | `Mean Pooling` + `384`-dim `GELU` + `LayerNorm` | Aggregates token signals across full article context |
| **Loss Function** | `Focal Loss (gamma=1.5)` + `Label Smoothing (0.05)` | Focuses on hard boundary articles with calibrated probabilities |
| **Class Boost** | `Politics: 1.25x`, `Consumer Tech: 1.15x` | Targets the two weakest overlapping categories |
| **Optimizer & LR** | `AdamW` (`lr=2e-5`, `wd=0.02`), `Cosine` (`warmup=0.1`) | Smooth convergence with strong regularization |
| **Epochs & Seed** | `6` Epochs (`Best Ep 6`), `random_state=42` | Reproducible full-corpus convergence (`0` rows removed) |
