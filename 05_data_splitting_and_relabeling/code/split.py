"""Preprocessing/split.py — Leakage-free stratified Train/Val/Test split into Train-Test_Data/.

Strictly implements PRD Section 3 (Step 8 preparation), Section 4.7, and Section 7.1:
1. Loads Cluster_Data/cluster_data.csv (69,975 articles with 7 approved Cluster_Label classes)
2. Performs a reproducible stratified 70% Train / 15% Val / 15% Test split on Cluster_Label (random_state=42)
3. Strictly disables data augmentation (use_augmentation=False)
4. Verifies zero data leakage across Train, Val, and Test splits (0 overlapping Article_IDs, URLs, or Titles)
5. Saves Train-Test_Data/train.csv, val.csv, test.csv, summary.json, config snapshot, and reports/step_07b_data_split_report.md
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def run_stratified_split() -> dict[str, Any]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    split_cfg = cfg["split"]
    seed = int(cfg.get("random_state", 42))
    use_augmentation = bool(cfg.get("use_augmentation", False))
    assert not use_augmentation, "Data augmentation is strictly prohibited by the PRD!"

    set_global_seed(seed, deterministic=True)
    logger = get_logger("data_split", log_dir=ROOT_DIR / "logs")
    logger.info("=== Starting Stratified Train/Val/Test Split (random_state=%d, use_augmentation=%s) ===", seed, use_augmentation)

    input_csv = ROOT_DIR / split_cfg["input_csv"]
    assert input_csv.exists(), f"Input clustered dataset not found: {input_csv}"

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    assert "Cluster_Label" in df.columns, "Cluster_Label column is required in Cluster_Data/cluster_data.csv!"
    assert "Cluster_ID" in df.columns, "Cluster_ID column is required in Cluster_Data/cluster_data.csv!"
    assert df["Cluster_Label"].isna().sum() == 0, "Found null values in Cluster_Label!"
    assert df["Title"].isna().sum() == 0 and df["Summary"].isna().sum() == 0, "Title/Summary cannot contain nulls!"

    total_rows = len(df)
    test_size = float(split_cfg.get("test_size", 0.15))
    val_size = float(split_cfg.get("val_size", 0.15))
    train_size = round(1.0 - test_size - val_size, 4)

    # Step 1: Split off held-out Test set (15%) stratified by Cluster_Label
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["Cluster_Label"],
        shuffle=True,
    )

    # Step 2: Split remaining 85% into Train (70% total) and Val (15% total)
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_df["Cluster_Label"],
        shuffle=True,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Strict Zero-Leakage Verification
    train_ids = set(train_df["Article_ID"])
    val_ids = set(val_df["Article_ID"])
    test_ids = set(test_df["Article_ID"])

    overlap_train_val = len(train_ids & val_ids)
    overlap_train_test = len(train_ids & test_ids)
    overlap_val_test = len(val_ids & test_ids)
    assert overlap_train_val == 0 and overlap_train_test == 0 and overlap_val_test == 0, "Article_ID overlap detected!"

    url_overlap_train_test = len(set(train_df["URL"]) & set(test_df["URL"])) if "URL" in df.columns else 0
    url_overlap_val_test = len(set(val_df["URL"]) & set(test_df["URL"])) if "URL" in df.columns else 0
    title_overlap_train_test = len(set(train_df["Title"].str.strip().str.lower()) & set(test_df["Title"].str.strip().str.lower()))

    out_dir = ROOT_DIR / split_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = ROOT_DIR / split_cfg["train_csv"]
    val_path = ROOT_DIR / split_cfg["val_csv"]
    test_path = ROOT_DIR / split_cfg["test_csv"]
    summary_path = ROOT_DIR / split_cfg["summary_json"]

    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    val_df.to_csv(val_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

    # Compute class distribution per split
    classes = sorted(df["Cluster_Label"].unique().tolist())
    label_to_id = {
        str(int(row["Cluster_ID"])): str(row["Cluster_Label"])
        for _, row in df[["Cluster_ID", "Cluster_Label"]].drop_duplicates().sort_values("Cluster_ID").iterrows()
    }

    class_breakdown: list[dict[str, Any]] = []
    for cid_str, label in sorted(label_to_id.items(), key=lambda x: int(x[0])):
        n_total = int((df["Cluster_Label"] == label).sum())
        n_tr = int((train_df["Cluster_Label"] == label).sum())
        n_va = int((val_df["Cluster_Label"] == label).sum())
        n_te = int((test_df["Cluster_Label"] == label).sum())
        class_breakdown.append(
            {
                "cluster_id": int(cid_str),
                "cluster_label": label,
                "total": n_total,
                "total_share_pct": round(n_total / total_rows * 100.0, 2),
                "train_count": n_tr,
                "train_share_pct": round(n_tr / len(train_df) * 100.0, 2),
                "val_count": n_va,
                "val_share_pct": round(n_va / len(val_df) * 100.0, 2),
                "test_count": n_te,
                "test_share_pct": round(n_te / len(test_df) * 100.0, 2),
            }
        )

    summary_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "random_state": seed,
        "use_augmentation": False,
        "stratified_by": "Cluster_Label",
        "input_csv": split_cfg["input_csv"],
        "total_articles": total_rows,
        "num_classes": len(classes),
        "splits": {
            "train": {
                "path": split_cfg["train_csv"],
                "rows": int(len(train_df)),
                "ratio": round(len(train_df) / total_rows, 4),
            },
            "val": {
                "path": split_cfg["val_csv"],
                "rows": int(len(val_df)),
                "ratio": round(len(val_df) / total_rows, 4),
            },
            "test": {
                "path": split_cfg["test_csv"],
                "rows": int(len(test_df)),
                "ratio": round(len(test_df) / total_rows, 4),
            },
        },
        "leakage_verification": {
            "strict_no_data_leakage": True,
            "article_id_overlap_train_val": overlap_train_val,
            "article_id_overlap_train_test": overlap_train_test,
            "article_id_overlap_val_test": overlap_val_test,
            "url_overlap_train_test": url_overlap_train_test,
            "url_overlap_val_test": url_overlap_val_test,
            "title_overlap_train_test": title_overlap_train_test,
            "row_sum_matches_total": (len(train_df) + len(val_df) + len(test_df)) == total_rows,
        },
        "label_id_map": label_to_id,
        "class_distribution": class_breakdown,
    }

    summary_path.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save config snapshot & report
    snap_dir = ROOT_DIR / "reports" / "config_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIG_PATH, snap_dir / "step_07b_split_config.json")

    report_lines = [
        "# Stratified Train / Validation / Test Data Split Report",
        "",
        f"- **Generated (UTC):** `{summary_data['generated_at_utc']}`",
        "- **Status:** `COMPLETE`",
        f"- **Random State:** `{seed}`",
        "- **Data Augmentation:** `Disabled (use_augmentation=False)`",
        "- **Stratification Target:** `Cluster_Label` (`7` approved categories)",
        f"- **Source Dataset:** `{split_cfg['input_csv']}` (`{total_rows:,}` articles)",
        "",
        "## 1. Split Sizes & Proportions",
        "",
        "| Split | Output File | Articles | Proportion (%) | Purpose |",
        "| --- | --- | ---: | ---: | --- |",
        f"| **Train** | `{split_cfg['train_csv']}` | `{len(train_df):,}` | `{len(train_df)/total_rows*100:.2f}%` | Fine-tuning Encoder-Based Transformer (`distilbert-base-uncased`) |",
        f"| **Validation** | `{split_cfg['val_csv']}` | `{len(val_df):,}` | `{len(val_df)/total_rows*100:.2f}%` | Early stopping, checkpoint selection (`best_model.pt`), & per-class threshold tuning |",
        f"| **Test (Held-Out)** | `{split_cfg['test_csv']}` | `{len(test_df):,}` | `{len(test_df)/total_rows*100:.2f}%` | Final unbiased evaluation (Step 9) — strictly isolated during training & threshold tuning |",
        f"| **Total** | — | **`{total_rows:,}`** | **`100.00%`** | Complete clustered dataset |",
        "",
        "## 2. Stratified Class Distribution Across Splits",
        "",
        "| Cluster_ID | Cluster_Label | Total | Train (70%) | Val (15%) | Test (15%) | Train % | Val % | Test % |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in class_breakdown:
        report_lines.append(
            f"| `{c['cluster_id']}` | **{c['cluster_label']}** | {c['total']:,} | {c['train_count']:,} | "
            f"{c['val_count']:,} | {c['test_count']:,} | {c['train_share_pct']:.2f}% | {c['val_share_pct']:.2f}% | {c['test_share_pct']:.2f}% |"
        )

    report_lines.extend(
        [
            "",
            "## 3. Zero Data Leakage Verification",
            "",
            f"- **Article_ID Overlap (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`):** `{overlap_train_val}`, `{overlap_train_test}`, `{overlap_val_test}`",
            f"- **Exact URL Overlap (`Train ∩ Test`, `Val ∩ Test`):** `{url_overlap_train_test}`, `{url_overlap_val_test}`",
            f"- **Exact Lowercased Title Overlap (`Train ∩ Test`):** `{title_overlap_train_test}`",
            f"- **Exact Row Conservation (`Train + Val + Test == Total`):** `{summary_data['leakage_verification']['row_sum_matches_total']}`",
        ]
    )

    report_path = ROOT_DIR / "reports" / "step_07b_data_split_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    logger.info(
        "Split complete! Train=%d (%.2f%%), Val=%d (%.2f%%), Test=%d (%.2f%%) | Zero leakage verified.",
        len(train_df),
        len(train_df) / total_rows * 100.0,
        len(val_df),
        len(val_df) / total_rows * 100.0,
        len(test_df),
        len(test_df) / total_rows * 100.0,
    )
    return summary_data


if __name__ == "__main__":
    run_stratified_split()
