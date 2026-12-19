# Exact Run Commands Cheatsheet (Every Pipeline Stage & Script)

> **Note:** Scripts referencing full CSVs/checkpoints (e.g. `Scraper_Data/scrapped_data.csv`, `Train-Test_Data_Relabeled_Full/`, `.pt` weights) expect the full generated artifacts from running prior stages locally or on Colab/Kaggle. This GitHub repository ships lightweight **80-row sample CSVs** in each stage's `sample_data/` folder.

## 0. Environment Setup & Pipeline Status Check
```bash
pip install -r requirements.txt
copy .env.example .env          # Windows CMD
# cp .env.example .env          # Linux / macOS / Colab

python pipeline.py --step status --config configs/config.yaml
```

## 1. Step 1 — Balanced RSS News Scraping (`01_scraping/`)
```bash
# Run full 70,000-article scraping (7 categories x 10,000)
python Scraping/main.py

# Quick smoke test with category cap
python pipeline.py --step scrape --config configs/config.yaml --limit-per-category 50

# Export existing raw checkpoint CSV to Scraper_Data/scrapped_data.csv & summary.json
python Scraping/main.py --export-only
```

## 2. Step 2 — Data Cleaning & Validation (`02_data_cleaning/`)
```bash
python Data_Clean/main.py
```

## 3. Steps 3, 4 & 5 — Summarization, NER & Embeddings (`03_preprocessing_and_features/`)
```bash
# Step 3 & 4: LLM summarization via Google AI Studio (requires GEMINI_API_KEY in .env)
python Preprocessing/main.py --stage summarize

# Step 5: spaCy NER entity extraction + 384D all-MiniLM-L6-v2 embeddings
python Preprocessing/main.py --stage features

# Run all preprocessing sub-stages + split sequentially
python Preprocessing/main.py --stage all
```
- **Colab GPU Option (Steps 5 & 6):** Open `03_preprocessing_and_features/notebooks/step_05_06_entities_embeddings_clustering_colab.ipynb` on Colab T4 GPU and run all cells.

## 4. Steps 6 & 7 — Unsupervised Clustering & LLM Cluster Labeling (`04_clustering_and_labeling/`)
- Clustering (`K-Means k=7`, `DBSCAN`, `Agglomerative` sweep) & hybrid LLM cluster labeling (`Gemini 3.5 Flash Lite` + manual review) run in:
  1. `03_preprocessing_and_features/notebooks/step_05_06_entities_embeddings_clustering_colab.ipynb`
  2. `04_clustering_and_labeling/notebooks/step_07_cluster_labeling_colab.ipynb`
```bash
python Clustering/main.py
```

## 5. Steps 7b & 7c — Stratified Split & Confident-Learning Relabeling (`05_data_splitting_and_relabeling/`)
```bash
# Leakage-free stratified 70/15/15 split -> Train-Test_Data/
python Preprocessing/main.py --stage split
```
- **Exp-4 Full-Corpus Borderline Relabeling (`0` rows removed, `336` verified mislabels fixed):**
  - Executed via Cell 2 of `06_modeling_and_evaluation/notebooks/step_08_09_roberta_exp4_full_relabeled_kaggle.ipynb` -> saves `Train-Test_Data_Relabeled_Full/` + `relabeling_audit_log_full_69k.csv`.

## 6. Steps 8 & 9 — Model Training, Evaluation & Live Prediction (`06_modeling_and_evaluation/`)

### A. Kaggle GPU End-to-End Run (Recommended for Full 6 Epochs)
1. Upload `train.csv`, `val.csv`, `test.csv`, `config_roberta_exp2.json`, and baseline `best_model.pt` as a private Kaggle Dataset.
2. Import `06_modeling_and_evaluation/notebooks/step_08_09_roberta_exp4_full_relabeled_kaggle.ipynb`.
3. Enable **Accelerator -> GPU T4 x2 / P100** and **Internet -> ON**, attach the dataset, and **Run All**.

### B. Local / CLI Config-Driven Execution (100% JSON Driven)
```bash
# Full 6-epoch training + held-out test evaluation (RoBERTa Exp-4)
python Model/main.py --stage all --config Model/config_roberta_exp4_full_relabeled.json

# Train only
python Model/main.py --stage train --config Model/config_roberta_exp4_full_relabeled.json

# Evaluate saved checkpoint on test.csv only
python Model/main.py --stage test --config Model/config_roberta_exp4_full_relabeled.json

# Quick CPU smoke test (limit rows)
python Model/main.py --stage all --config Model/config_roberta_exp4_full_relabeled.json --smoke-test-samples 64

# Live single-article prediction using saved best_model.pt
python Model/main.py --stage predict --config Model/config_roberta_exp4_full_relabeled.json \
  --title "Federal Reserve holds interest rates steady as tech stocks rally" \
  --summary "Wall Street indexes gained after Chair Jerome Powell emphasized inflation monitoring."
```

## 7. Stage 07 — Project RAG Assistant (`07_rag_assistant/`)
- Open `07_rag_assistant/rag_pinecone_colab.ipynb` in Google Colab, provide `PINECONE_API_KEY` + `GEMINI_API_KEY`, upload `07_rag_assistant/RAG_PROJECT_DOCUMENT.md`, and run all cells to launch the Gradio RAG chat interface.

## 8. Stage 08 — LlamaIndex Multi-Tool + MCP AI Agent (`08_llamaindex_mcp_agent/`)
```bash
cd 08_llamaindex_mcp_agent
pip install -r requirements.txt
copy .env.example .env            # Add GEMINI_API_KEY & optional FIRECRAWL_API_KEY
# Add your Google OAuth Desktop credentials.json for Google Drive/Docs MCP
python setup_db.py
python -m streamlit run app.py --server.port 8501
```

## 9. Stage 09 — LangGraph Essay Generator (`09_langgraph_essay_workflow/`)
```bash
cd 09_langgraph_essay_workflow
pip install -r requirements.txt
copy .env.example .env            # Add GEMINI_API_KEY
python -m streamlit run app.py --server.port 8502
```
