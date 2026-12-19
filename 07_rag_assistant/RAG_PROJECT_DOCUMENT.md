# End-to-End News Article Processing, Unsupervised Clustering & Transformer Classification Pipeline — Complete Project Knowledge Base (RAG-Ready)

## Project Overview & Goal
This project is a modular, reproducible, 100% JSON config-driven Natural Language Processing (NLP) and Deep Learning pipeline built by Izba Afzaal (GitHub repository: `Izba-Afzaal/Izba--news-nlp-pipeline`). The pipeline scrapes 70,000 English news articles across 7 RSS categories (10,000 articles per category), cleans and deduplicates them down to 69,976 valid articles, summarizes 69,975 articles using the Google Gemini API, extracts Named Entity Recognition (NER) features using spaCy and 384-dimensional Sentence-BERT embeddings (`all-MiniLM-L6-v2`), discovers 7 semantic news topics via Spherical K-Means clustering (`k=7`), validates cluster labels using Gemini API and manual review, refines 336 borderline label-noise cases without deleting any rows (0 rows removed), and fine-tunes a `roberta-base` Transformer classifier (Experiment 4, 6 epochs) achieving **96.05% Test Accuracy**, **96.15% Macro-F1**, and **0.9964 Macro ROC-AUC** on 10,497 held-out test articles.

---

## Stage 1: Balanced RSS News Scraping (`01_scraping`)
In Stage 1 (`01_scraping`), the pipeline collects 70,000 balanced English news articles (7 RSS categories × 10,000 articles each) with exact source URLs, full article content, and author/date metadata. It uses `Scraping/main.py` along with `feeds.py`, `request_scraper.py`, `selenium_scraper.py`, `utils.py`, and `config.json`. Crash-safe CSV checkpointing is used throughout scraping, resulting in 0 duplicate URLs or titles in the scraped output. Sample data is stored in `01_scraping/sample_data/scrapped_data_sample_80.csv` (80 balanced rows across 7 categories) alongside `summary.json`, and reports are saved in `step_00_workflow_and_setup_report.md` and `step_01_scraping_report.md`. To run Stage 1 via CLI, execute `python Scraping/main.py` (or `python Scraping/main.py --limit-per-category 50` for a quick test, or `python Scraping/main.py --export-only` to export checkpoints to CSV).

---

## Stage 2: Data Cleaning & Validation (`02_data_cleaning`)
In Stage 2 (`02_data_cleaning`), `Data_Clean/main.py` cleans and validates the 70,000 scraped articles. The cleaning pipeline deduplicates URLs, titles, and content, applies Unicode normalization (`NFKC`), strips HTML tags and boilerplate text from 5,132 articles, removes generic author strings from 1,227 articles, filters out non-English rows, and validates publication dates. Out of 70,000 scraped articles, only 24 rows were removed, leaving **69,976 clean articles**. Stage 2 sample outputs are stored in `02_data_cleaning/sample_data/clean_data_sample_80.csv`, `cleaning_stats.csv`, and `summary.json`, with documentation in `step_02_cleaning_report.md`. To run Stage 2, execute `python Data_Clean/main.py`.

---

## Stage 3: LLM Summarization, spaCy NER & 384-D Embeddings (`03_preprocessing_and_features`)
In Stage 3 (`03_preprocessing_and_features`), `Preprocessing/main.py` performs two major sub-steps: LLM summarization (`summarizer.py`) and feature extraction (`features.py`).
First, in Steps 3–4 (`summarizer.py`), concise summaries of at most 5 sentences (`<=5` sentences) are generated via the Google AI Studio Gemini API (`gemini-3.5-flash-lite`) using 40-article batching. Out of 69,976 clean articles, **69,975 articles** were successfully summarized, with an average summary length of **3.46 sentences** and **66.07 words**.
Second, in Step 5 (`features.py`), the pipeline extracts Named Entity Recognition (NER) entities using `spaCy (en_core_web_sm)`, yielding an average of **5.03 entities per article**. It then constructs the formatted input string `{Title}. {Summary} Key Entities: {Entities}` and encodes it into L2-normalized **384-dimensional embeddings** using `sentence-transformers/all-MiniLM-L6-v2`. Original RSS `Category` and `Tags` columns are strictly excluded during embedding generation to prevent data leakage. Stage 3 can be executed via `python Preprocessing/main.py --stage summarize` (requires `GEMINI_API_KEY` in `.env`) and `python Preprocessing/main.py --stage features`, or via `notebooks/step_05_06_entities_embeddings_clustering_colab.ipynb`.

---

## Stage 4: Unsupervised Clustering & LLM Cluster Labeling (`04_clustering_and_labeling`)
In Stage 4 (`04_clustering_and_labeling`), `Clustering/main.py` compares three clustering algorithms—**K-Means**, **DBSCAN**, and **Agglomerative Clustering**—on the full 384-dimensional entity-enriched embeddings. Spherical **K-Means (`k=7`, `n_init=20`, `random_state=42`)** was selected as the best clustering method, achieving a **Cosine Silhouette Score of 0.0984** and a healthy cluster **Imbalance Ratio of 2.11x**.
Why is a Cosine Silhouette Score around 0.0984 expected and acceptable here? In high-dimensional 384-D sentence embedding spaces across 69,975 real-world news articles, topics naturally overlap at boundaries (for example, Tech Regulation overlaps Politics and Consumer Technology), so Silhouette scores in 384-D text clustering are typically modest even when clusters are semantically coherent.
The 7 discovered clusters were labeled using hybrid sampling (25 articles per cluster), Google Gemini API (`notebooks/step_07_cluster_labeling_colab.ipynb`), and manual human review into **7 target categories**:
1. `Politics & Government`
2. `Sports`
3. `Electric Vehicles`
4. `Consumer Technology`
5. `Healthcare & Medicine`
6. `Finance & Markets`
7. `Energy & Environment`
Why did K-Means produce categories like `Electric Vehicles` and `Finance & Markets` instead of the original 7 RSS feed names? Because unsupervised clustering groups articles by actual semantic content rather than publisher RSS section names. Stage 4 reports and plots include `step_06_clustering_report.md`, `step_07_cluster_labeling_report.md`, `step_06_dendrogram.png`, and `step_06_kmeans_sweep.png`.

---

## Stage 5: Stratified Splitting & Zero-Deletion Borderline Relabeling (`05_data_splitting_and_relabeling`)
In Stage 5 (`05_data_splitting_and_relabeling`), `Preprocessing/main.py --stage split` (`split.py`) performs two critical steps:
First, in Step 7b, it creates a strict zero-leakage stratified **70% / 15% / 15%** dataset split across all 69,975 articles using `random_state=42` and `use_augmentation=false`:
- **Train split (`train.csv`):** 48,981 articles (70%)
- **Validation split (`val.csv`):** 10,497 articles (15%)
- **Held-out Test split (`test.csv`):** 10,497 articles (15%)
There are **0 overlapping** `Article_ID`, URL, or title records across Train, Val, and Test.
Second, in Step 7c (Experiment 4 Borderline Relabeling), instead of deleting noisy/outlier articles (which was tested in Experiment 3), the pipeline retains **100% of all 69,975 articles (0 rows removed)** and applies high-confidence Confident Learning relabeling only on borderline stories where `Cosine_Dist_To_Centroid > 0.60` and model confidence `conf >= 0.93`. This fixed **336 verified mislabeled articles (0.48% of the corpus)**, including **30 Politics → Consumer Tech** and **31 Consumer Tech → Politics** corrections. Audit logs are saved in `05_data_splitting_and_relabeling/sample_data/relabeled_full_exp4/relabeling_audit_log_full_69k_sample_80.csv`.

---

## Stage 6: Model Architecture, Hyperparameters & Training Setup (`06_modeling_and_evaluation`)
In Stage 6 (`06_modeling_and_evaluation`), the chosen production model is **RoBERTa-base Experiment 4 (`config_roberta_exp4_full_relabeled.json`)**, trained for **6 epochs** on Kaggle T4/P100 GPUs (`notebooks/step_08_09_roberta_exp4_full_relabeled_kaggle.ipynb`) using PyTorch with CUDA FP16 mixed precision. The model is 100% JSON config-driven and has **124.9M parameters**.
- **Input Representation:** `["Title", "Summary", "Entities"]` tokenized with `max_length=256`.
- **Pooling & Classification Head:** **Mean Pooling** across token embeddings (instead of `[CLS]` token pooling) followed by a **384-dimensional custom head**: `LayerNorm -> Dropout(0.3) -> Linear(768->384) -> LayerNorm -> GELU -> Dropout(0.3) -> Linear(384->7)`.
- **Loss Function & Regularization:** **Focal Loss (`gamma=1.5`)** combined with **Label Smoothing (`0.05`)** to focus on hard boundary examples while keeping output probabilities calibrated.
- **Targeted Class Weights:** `Politics & Government: 1.25x` and `Consumer Technology: 1.15x` during training to address weak-class lag.
- **Decision Rule:** Calibrated `raw_argmax` with post-hoc thresholding disabled (`thresholding.enabled = false`).
- **Optimizer & Schedule:** `AdamW` with learning rate `lr=2e-5`, weight decay `0.02`, batch size `16`, Cosine LR schedule with `warmup=0.1`, and `random_state=42`.
- **CLI Commands:** `python Model/main.py --stage all --config Model/config_roberta_exp4_full_relabeled.json`, or `--stage train`, `--stage test`, and `--stage predict --title "Headline" --summary "Summary"`. Note that `best_model.pt` (`499.87 MB`) exceeds GitHub's `100 MB` file limit and is excluded via `.gitignore`.

---

## Training Challenges Faced & How They Were Solved
During model development, three major engineering and ML challenges were diagnosed and solved systematically:

1. **Validation Loss Drift & Overconfident Baseline Predictions (`Val Loss = 0.2993 → 0.1603`):**
   - *Problem:* The baseline model using `[CLS]` pooling and Weighted Cross-Entropy on `Title + Summary` became overconfident by Epochs 4–5, causing Validation Loss to climb to `0.2993`.
   - *Solution:* Added `Entities` alongside `Title + Summary`, switched to **Mean Pooling** + a **384-dim custom head**, and replaced Cross-Entropy with **Focal Loss (`gamma=1.5`) + Label Smoothing (`0.05`) + Cosine LR + Weight Decay (`0.02`)**. This cut best-epoch validation loss down to **`0.1603`**.

2. **Weakest Class Bias & Post-Hoc Threshold Overfitting (`Politics` & `Consumer Technology`):**
   - *Problem:* `Politics & Government` (`92.61%` F1) and `Consumer Technology` (`92.82%` F1) lagged behind the other 5 classes. Wide per-class post-hoc threshold tuning (`0.10–0.90`) overfit `val.csv` (`95.33%`) and actually hurt held-out test accuracy (`94.90% → 94.80%`).
   - *Solution:* Applied targeted class-weight boosts during training (`Politics: 1.25x`, `Consumer Tech: 1.15x`), disabled post-hoc thresholding (`thresholding.enabled = false`), and relied on calibrated `raw_argmax`.

3. **Cross-Class Label Noise (`Politics & Government` ↔ `Consumer Technology`):**
   - *Problem:* Error analysis revealed identical confusion between `Politics & Government` and `Consumer Technology` across multiple models due to noisy unsupervised K-Means cluster assignments on borderline stories (`Cosine_Dist_To_Centroid > 0.60`).
   - *Solution:* Applied high-confidence Confident Learning relabeling (`dist > 0.60`, `conf >= 0.93`) while retaining 100% of all 69,975 articles (0 rows deleted). This fixed 336 (0.48%) verified mislabels (30 Politics→Tech, 31 Tech→Politics), reduced Politics↔Tech test errors from `63` down to `41`, and lifted Test Accuracy from **`94.90%` to `96.05%`** (**+120 fewer errors**) over 6 epochs.

---

## Final Experiment 4 Performance Metrics (`10,497` Held-Out Test Articles, Best Epoch 6)
Overall metrics for `RoBERTa-base` Experiment 4 (Full 69,975 corpus, 0 outliers removed, Best Epoch 6):
- **Train Accuracy (Epoch 6):** `99.73%`
- **Validation Accuracy:** `96.28%`
- **Held-Out Test Accuracy:** **`96.05%`** (`415` wrong out of `10,497`)
- **Macro Precision:** `96.13%`
- **Macro Recall:** `96.17%`
- **Macro F1-Score:** **`96.15%`**
- **Weighted F1-Score:** `96.04%`
- **Macro ROC-AUC (One-vs-Rest):** **`0.9964`** (`99.64%`)

Per-class test breakdown on the `10,497` held-out test articles:
- **Sports:** Precision `99.26%`, Recall `99.26%`, F1-Score `99.26%`, ROC-AUC `0.9998`, Wrong `11 / 1,480`.
- **Electric Vehicles:** Precision `97.15%`, Recall `97.04%`, F1-Score `97.09%`, ROC-AUC `0.9976`, Wrong `28 / 947`.
- **Healthcare & Medicine:** Precision `95.81%`, Recall `97.44%`, F1-Score `96.62%`, ROC-AUC `0.9984`, Wrong `39 / 1,526`.
- **Finance & Markets:** Precision `95.55%`, Recall `95.41%`, F1-Score `95.48%`, ROC-AUC `0.9956`, Wrong `92 / 2,005`.
- **Energy & Environment:** Precision `95.12%`, Recall `95.42%`, F1-Score `95.27%`, ROC-AUC `0.9941`, Wrong `57 / 1,245`.
- **Politics & Government:** Precision `95.69%`, Recall `94.17%`, F1-Score `94.92%`, ROC-AUC `0.9932`, Wrong `99 / 1,697`.
- **Consumer Technology:** Precision `94.37%`, Recall `94.43%`, F1-Score `94.40%`, ROC-AUC `0.9962`, Wrong `89 / 1,597`.

---

## Why Experiment 4 Was Chosen Over Experiment 3
In Experiment 3, outlier/distant rows were removed, which yielded `96.29%` accuracy on a smaller, cleaner subset. In Experiment 4, **0 rows were deleted** (`100%` of all 69,975 articles were retained, and only 336 verified mislabeled borderline rows were relabeled), achieving **`96.05%` Test Accuracy** and **`96.15%` Macro-F1** on the **full 10,497 test set**. Experiment 4 was selected as the final production model because it evaluates fairly on the complete real-world distribution—including hard borderline articles—rather than inflating accuracy by discarding difficult samples.

---

## Repository Structure & Reproducibility
The repository (`Izba--news-nlp-pipeline`) is organized into 6 stage directories (`01_scraping`, `02_data_cleaning`, `03_preprocessing_and_features`, `04_clustering_and_labeling`, `05_data_splitting_and_relabeling`, `06_modeling_and_evaluation`) plus `configs/`, `docs/` (including `docs/pipeline_diagram.html`), `utils/`, `pipeline.py`, `requirements.txt`, `RUN_COMMANDS.md`, `.env.example`, and `.gitignore`. Full datasets (`~2.5 GB`) and `.pt` weights (`499.87 MB`) are excluded from GitHub via `.gitignore`, while every stage contains an 80-row stratified sample CSV (`*_sample_80.csv`), `summary.json`, reports, and plots. Real API keys are stored only in local `.env` and never committed.
