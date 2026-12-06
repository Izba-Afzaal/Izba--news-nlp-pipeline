# Stratified Train / Validation / Test Data Split Report

- **Generated (UTC):** `2026-11-30T19:32:10.468893+00:00`
- **Status:** `COMPLETE`
- **Random State:** `42`
- **Data Augmentation:** `Disabled (use_augmentation=False)`
- **Stratification Target:** `Cluster_Label` (`7` approved categories)
- **Source Dataset:** `Cluster_Data/cluster_data.csv` (`69,975` articles)

## 1. Split Sizes & Proportions

| Split | Output File | Articles | Proportion (%) | Purpose |
| --- | --- | ---: | ---: | --- |
| **Train** | `Train-Test_Data/train.csv` | `48,981` | `70.00%` | Fine-tuning Encoder-Based Transformer (`distilbert-base-uncased`) |
| **Validation** | `Train-Test_Data/val.csv` | `10,497` | `15.00%` | Early stopping, checkpoint selection (`best_model.pt`), & per-class threshold tuning |
| **Test (Held-Out)** | `Train-Test_Data/test.csv` | `10,497` | `15.00%` | Final unbiased evaluation (Step 9) — strictly isolated during training & threshold tuning |
| **Total** | — | **`69,975`** | **`100.00%`** | Complete clustered dataset |

## 2. Stratified Class Distribution Across Splits

| Cluster_ID | Cluster_Label | Total | Train (70%) | Val (15%) | Test (15%) | Train % | Val % | Test % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **Politics & Government** | 11,484 | 8,038 | 1,723 | 1,723 | 16.41% | 16.41% | 16.41% |
| `1` | **Sports** | 9,843 | 6,889 | 1,477 | 1,477 | 14.06% | 14.07% | 14.07% |
| `2` | **Electric Vehicles** | 6,281 | 4,397 | 942 | 942 | 8.98% | 8.97% | 8.97% |
| `3` | **Consumer Technology** | 10,727 | 7,509 | 1,609 | 1,609 | 15.33% | 15.33% | 15.33% |
| `4` | **Healthcare & Medicine** | 10,115 | 7,081 | 1,517 | 1,517 | 14.46% | 14.45% | 14.45% |
| `5` | **Finance & Markets** | 13,284 | 9,298 | 1,993 | 1,993 | 18.98% | 18.99% | 18.99% |
| `6` | **Energy & Environment** | 8,241 | 5,769 | 1,236 | 1,236 | 11.78% | 11.77% | 11.77% |

## 3. Zero Data Leakage Verification

- **Article_ID Overlap (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`):** `0`, `0`, `0`
- **Exact URL Overlap (`Train ∩ Test`, `Val ∩ Test`):** `0`, `0`
- **Exact Lowercased Title Overlap (`Train ∩ Test`):** `0`
- **Exact Row Conservation (`Train + Val + Test == Total`):** `True`
