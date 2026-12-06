# Step 5 Report: Feature Engineering (NER Entities + Full 384D Semantic Embeddings — No Reduction)

- **Generated (UTC):** `2026-11-30T16:15:36.228870+00:00`
- **Device:** `cuda` (`batch_size=512`, `random_state=42`)
- **Articles:** `69,975` (Zero `Category`/`Tags` leakage verified)
- **NER Extraction:** `spaCy (en_core_web_sm)` — Avg `5.03` unique entities/article
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (`384D`, `L2-normalized`, `float32`, **No Dimensionality Reduction**)

## 5,000-Sample Representation Comparison (`k=7`, Cosine Metric)

| Representation | Dim | Sparsity | Cosine Silhouette (↑) | DBI (↓) | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TF-IDF (10,000D, 1-2 n-grams, L2-norm)` | 10,000 | 99.54% | **0.0147** | 10.7546 | 3.81 |
| `all-MiniLM-L6-v2 Plain (384D, Title+Summary)` | 384 | 0.00% | **0.0953** | 3.8683 | 9.94 |
| `all-MiniLM-L6-v2 + NER Entities (384D, No Reduction)` | 384 | 0.00% | **0.0987** | 3.7902 | 1.55 |
