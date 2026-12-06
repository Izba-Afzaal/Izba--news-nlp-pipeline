# Stage 04 — Unsupervised Clustering & LLM Cluster Labeling

- **Goal:** Compare `K-Means`, `DBSCAN`, and `Agglomerative` on full `384-D` entity-enriched embeddings -> select spherical `K-Means (k=7, n_init=20, random_state=42)` (Cosine Silhouette `0.0984`, Imbalance Ratio `2.11x`). Label clusters via hybrid sampling (`25`/cluster) + Gemini + manual review into `7` categories (`Politics & Government`, `Sports`, `Electric Vehicles`, `Consumer Technology`, `Healthcare & Medicine`, `Finance & Markets`, `Energy & Environment`).
- **Contents:**
  - `code/`: `main.py`, `cluster.py`, `eval_cluster.py`, `label_cluster.py`, `utils.py`, `config.json`
  - `notebooks/`: `step_07_cluster_labeling_colab.ipynb`
  - `sample_data/`: `cluster_data_sample_80.csv` (`80` stratified rows), `proposed_labels.json`, `summary.json`
  - `reports/`: `step_06_clustering_report.md`, `step_07_cluster_labeling_report.md`, `step_06_dendrogram.png`, `step_06_kmeans_sweep.png`
- **Run Commands:**
```bash
# Execute clustering in step_05_06_entities_embeddings_clustering_colab.ipynb, then cluster labeling:
# notebooks/step_07_cluster_labeling_colab.ipynb
python Clustering/main.py
```
