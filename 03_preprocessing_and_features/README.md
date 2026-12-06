# Stage 03 — LLM Summarization, NER & 384-D Embeddings

- **Goal:**
  - **Steps 3–4 (`summarizer.py`):** Generate <=5-sentence concise summaries via Google AI Studio (`gemini-3.5-flash-lite`) with `40`-article batching (`69,975 / 69,976` completed; avg `3.46` sentences / `66.07` words).
  - **Step 5 (`features.py`):** Extract `spaCy (en_core_web_sm)` NER entities (`5.03` entities/article avg) and encode `{Title}. {Summary} Key Entities: {Entities}` into L2-normalized `384-D` embeddings using `sentence-transformers/all-MiniLM-L6-v2` (strictly excluding `Category`/`Tags` to prevent leakage).
- **Contents:**
  - `code/`: `main.py`, `summarizer.py`, `features.py`, `config.json`
  - `notebooks/`: `step_05_06_entities_embeddings_clustering_colab.ipynb`
  - `sample_data/`: `summarized_data_sample_80.csv` (`80` rows), `processed_data_sample_80.csv` (`80` rows), `fe_comparison_experiment.json`, `summary.json`
  - `reports/`: `step_03_summarization_report.md`, `step_05_feature_engineering_report.md`
- **Run Commands:**
```bash
python Preprocessing/main.py --stage summarize   # Requires GEMINI_API_KEY in .env
python Preprocessing/main.py --stage features    # NER + 384D embeddings
```
