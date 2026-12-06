# Step 0 Report: Project Workflow, Pipeline Architecture & PRD Structure Setup

## 1. Objective
Establish a 100% reproducible, leakage-free, **PRD-compliant** end-to-end News Article Processing, Clustering, and Classification Pipeline combining both the **Project Requirement Document (PRD)** and all project rules:
- Fixed `random_state: 42` across every stage
- Synchronized per-stage `config.json` + master `configs/config.yaml`
- Dedicated report per step (`reports/step_XX_*.md`) + stage `summary.json`
- Zero data leakage & no data augmentation (`use_augmentation: false`)
- API keys stored strictly in `.env` (never in submitted config files)

---

## 2. End-to-End 9-Step Pipeline Workflow (PRD-Aligned)

```mermaid
flowchart TD
    S1["Step 1: Data Scraping (Scraping/)\n60K Balanced RSS Articles (5 x 12,000)\nTitle, Source, Origin, Content, Time, Author, Description"]
    S1 --> D1["Scraper_Data/scrapped_data.csv\nScraper_Data/summary.json"]
    D1 --> S2["Step 2: Data Cleaning (Data_Clean/)\nDedup, HTML/Boilerplate Removal, URL & Time Validation"]
    S2 --> D2["Clean_Data/clean_data.csv\nClean_Data/summary.json"]
    D2 --> S3["Step 3 & 4: Article Summarization (Preprocessing/summarizer.py)\nOpen-Source LLM API (<= 5 sentences, checkpointed)"]
    S3 --> S5["Step 5: Feature Engineering (Preprocessing/features.py)\nSemantic Embeddings on Title + Summary + UMAP"]
    S5 --> D3["Processed_Data/processed_data.csv\nProcessed_Data/summary.json"]
    D3 --> S6["Step 6: Unsupervised Clustering (Clustering/cluster.py & eval_cluster.py)\nCompare KMeans / DBSCAN / HDBSCAN | Silhouette & Davies-Bouldin | Balanced Clusters"]
    S6 --> S7["Step 7: Cluster Labeling (Clustering/label_cluster.py)\nRepresentative Sampling + Open-Source LLM API + Manual Review"]
    S7 --> D4["Cluster_Data/cluster_data.csv\nCluster_Data/summary.json"]
    D4 --> SPLIT["Stratified Train / Val / Test Split (Preprocessing/split.py)\nSame Labels Across Splits | Zero Leakage | No Augmentation"]
    SPLIT --> D5["Train-Test_Data/train.csv, val.csv, test.csv\nTrain-Test_Data/summary.json"]
    D5 --> S8["Step 8: Supervised Encoder Transformer (Model/)\nInput: Title + Summary | Custom Layers, Optimizer, Loss, Val Thresholding"]
    S8 --> D6["Model_Result/checkpoint/ckpkt_001.pt...\nModel_Result/best_model.pt & train.log"]
    D6 --> S9["Step 9: Evaluation, Error Analysis & Prediction (Model/test.py)\nAccuracy, Overall & Class-wise Precision, Recall, F1, Confusion Matrix"]
    S9 --> D7["Model_Result/test.log\nModel_Result/test_report.txt"]
```

---

## 3. Exact PRD Folder Structure (Section 7.1 Compliance)

```text
news_nlp_pipeline project/
├── Scraper_Data/
│   ├── scrapped_data.csv
│   └── summary.json
├── Clean_Data/
│   ├── clean_data.csv
│   └── summary.json
├── Processed_Data/
│   ├── processed_data.csv
│   └── summary.json
├── Cluster_Data/
│   ├── cluster_data.csv
│   └── summary.json
├── Train-Test_Data/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── summary.json
├── Model_Result/
│   ├── train.log
│   ├── test.log
│   ├── test_report.txt
│   ├── checkpoint/
│   │   └── ckpkt_001.pt ...
│   └── best_model.pt
├── Scraping/
│   ├── main.py, utils.py, feeds.py, request_scraper.py, selenium_scraper.py, config.json
├── Data_Clean/
│   ├── main.py, utils.py, config.json
├── Preprocessing/
│   ├── main.py, summarizer.py, features.py, split.py, config.json
├── Clustering/
│   ├── main.py, cluster.py, eval_cluster.py, label_cluster.py, utils.py, config.json
├── Model/
│   ├── main.py, model.py, dataset.py, eval.py, train.py, test.py, config.json
├── reports/                     # Step-by-step detailed markdown reports
├── .env.example                 # Safe API key template (real .env excluded from ZIP)
├── requirements.txt
└── README.md
```

---

## 4. Core Engineering Safeguards
- **Reproducibility:** `random_state: 42` fixed across all 5 `config.json` files and `configs/config.yaml`.
- **Zero Data Leakage:** Deduplication before split; stratified Train/Val/Test split; class weights & per-class thresholds tuned strictly on Train/Val, never on Test.
- **No Augmentation:** Explicitly disabled (`use_augmentation: false`).
- **Balanced Dataset:** 60,000 scraped articles across 5 balanced categories (`12,000` each) + cluster balance verification in Step 6.
- **Secret Safety:** Open-source LLM API keys loaded via `LLM_API_KEY` environment variable only.
