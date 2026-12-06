# Stage 06 — Chosen Best Model: RoBERTa-base Exp-4 (Full `69,975` Corpus, `6` Epochs)

- **Architecture (`100% JSON Config-Driven`):** `roberta-base` (`124.9M` params) + Mean Pooling + Custom Head (`LayerNorm -> Dropout(0.3) -> Linear(768->384) -> LayerNorm -> GELU -> Dropout(0.3) -> Linear(384->7)`) using `["Title", "Summary", "Entities"]` (`max_length=256`).
- **Training Setup:** `6` epochs, `batch_size=16`, `AdamW (lr=2e-5, wd=0.02)`, `Cosine` LR (`warmup=0.1`), `Focal Loss (gamma=1.5)` + `Label Smoothing (0.05)` + weak-class boosts (`Politics 1.25x`, `Consumer Tech 1.15x`), calibrated `raw_argmax` (`thresholding.enabled=false`).
- **Final Held-Out Test Metrics (`10,497` Articles, Best Epoch `6`):**
  - **Train Acc:** `99.73%` | **Val Acc:** `96.28%` | **Test Acc:** **`96.05%`** (`415` wrong)
  - **Macro Precision / Recall / F1:** `96.13%` / `96.17%` / **`96.15%`** | **Weighted F1:** `96.04%` | **Macro ROC-AUC:** **`0.9964`**
- **Note on `.pt` Weights:** `best_model.pt` (`499.87 MB`) exceeds GitHub's `100 MB` limit and is kept out of standard Git commits via `.gitignore`. To host weights directly in GitHub, install Git LFS and track `*.pt` before pushing.
- **Run Commands:**
```bash
# Kaggle T4/P100 GPU Notebook (end-to-end):
# notebooks/step_08_09_roberta_exp4_full_relabeled_kaggle.ipynb

# Local / CLI execution:
python Model/main.py --stage all   --config Model/config_roberta_exp4_full_relabeled.json
python Model/main.py --stage train --config Model/config_roberta_exp4_full_relabeled.json
python Model/main.py --stage test  --config Model/config_roberta_exp4_full_relabeled.json
python Model/main.py --stage predict --config Model/config_roberta_exp4_full_relabeled.json --title "Headline" --summary "Summary"
```
