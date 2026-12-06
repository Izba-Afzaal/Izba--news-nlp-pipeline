"""Model/test.py — Step 9: 100% JSON Config-Driven Held-Out Test Evaluation, Error Analysis & Prediction.

Reads all paths, input columns, label column, batch size, thresholding settings, and output
destinations dynamically from Model/config.json (or any custom --config JSON file).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Model.dataset import NewsArticleDataset, combine_text_fields
from Model.eval import compute_classification_metrics, evaluate_dataloader, predict_with_thresholds
from Model.model import build_model_from_config
from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT_DIR / p)


def plot_confusion_matrix(cm: list[list[int]], class_names: list[str], out_path: Path) -> None:
    arr = np.array(cm, dtype=np.int64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1)
    norm_arr = arr / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(9.5, 7.8), dpi=150)
    im = ax.imshow(norm_arr, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall (%)")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Category", fontsize=11, fontweight="bold")
    ax.set_title("Step 9: Held-Out Test Set Confusion Matrix (Counts & % Recall)", fontsize=12, fontweight="bold")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            pct = norm_arr[i, j]
            color = "white" if pct > 50 else "black"
            ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=7.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def predict_single_article(
    title: str,
    summary: str,
    model: nn.Module,
    tokenizer: Any,
    id_to_label: dict[int, str],
    device: torch.device,
    max_length: int = 256,
    thresholds: dict[str, float] | None = None,
    text_separator: str = ". ",
    extra_values: list[Any] | None = None,
) -> dict[str, Any]:
    """Predict category and confidence score for a single news article."""
    model.eval()
    parts = [title, summary] + (extra_values or [])
    text = combine_text_fields(parts, separator=text_separator)
    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]

    if thresholds:
        pred_id = int(predict_with_thresholds(probs[None, :], thresholds)[0])
    else:
        pred_id = int(np.argmax(probs))

    confidence = float(probs[pred_id])
    ranked = sorted(enumerate(probs.tolist()), key=lambda x: x[1], reverse=True)
    top_3 = [
        {"class_id": int(cid), "category": id_to_label[int(cid)], "probability": round(float(p), 4)}
        for cid, p in ranked[:3]
    ]
    return {
        "title": title,
        "summary": summary,
        "predicted_class_id": pred_id,
        "predicted_category": id_to_label[pred_id],
        "confidence": round(confidence, 4),
        "top_3_predictions": top_3,
    }


def run_test_evaluation(
    config_path: Path = CONFIG_PATH,
    max_samples_for_smoke_test: int | None = None,
) -> dict[str, Any]:
    cfg_file = Path(config_path).resolve()
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    seed = int(cfg.get("random_state", 42))
    set_global_seed(seed, deterministic=bool(cfg.get("deterministic", True)))

    out_cfg = cfg["outputs"]
    result_dir = _resolve_path(out_cfg["result_dir"])
    test_log_path = _resolve_path(out_cfg.get("test_log", str(result_dir / "test.log")))
    result_dir.mkdir(parents=True, exist_ok=True)
    test_log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = get_logger("model_test", log_dir=test_log_path.parent, log_filename=test_log_path.name)
    logger.info("=== Starting Step 9: Config-Driven Held-Out Test Evaluation (config=%s) ===", cfg_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model_path = _resolve_path(out_cfg["best_model_path"])
    assert best_model_path.exists(), f"Trained model checkpoint not found at {best_model_path}!"

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    ckpt_cfg = checkpoint.get("config", cfg)
    label_to_id: dict[str, int] = {str(k): int(v) for k, v in checkpoint["label_to_id"].items()}
    id_to_label: dict[int, str] = {int(k): str(v) for k, v in checkpoint["id_to_label"].items()}
    num_classes = len(id_to_label)

    # Use checkpoint's model architecture config so state_dict always matches cleanly
    model_arch_cfg = ckpt_cfg if "model" in ckpt_cfg else cfg
    backbone = str(model_arch_cfg["model"].get("backbone", "distilbert-base-uncased"))
    max_length = int(model_arch_cfg["model"].get("max_length", 256))
    tokenizer = AutoTokenizer.from_pretrained(backbone)

    model = build_model_from_config(model_arch_cfg, num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data_cfg = cfg["data"]
    input_columns = list(data_cfg.get("input_columns", ["Title", "Summary"]))
    text_separator = str(data_cfg.get("text_separator", ". "))
    label_column = str(data_cfg.get("label_column", "Cluster_Label"))
    id_column = str(data_cfg.get("id_column", "Article_ID"))

    test_csv = _resolve_path(data_cfg["test_csv"])
    test_df = pd.read_csv(test_csv, encoding="utf-8-sig")
    if max_samples_for_smoke_test is not None:
        test_df = test_df.head(max_samples_for_smoke_test).reset_index(drop=True)

    test_dataset = NewsArticleDataset(
        test_df,
        tokenizer,
        label_to_id,
        max_length=max_length,
        input_columns=input_columns,
        label_column=label_column,
        id_column=id_column,
        text_separator=text_separator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(cfg["training"].get("eval_batch_size", 32)),
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
    )

    criterion = nn.CrossEntropyLoss()
    use_amp = bool(cfg["training"].get("mixed_precision", True) and device.type == "cuda")
    eval_out = evaluate_dataloader(model, test_loader, criterion, device, use_amp=use_amp)
    probs = eval_out["probs"]
    y_true = eval_out["labels"]
    raw_preds = eval_out["preds"]

    thresholds_path = _resolve_path(out_cfg.get("thresholds_path", str(result_dir / "class_thresholds.json")))
    thresholds = None
    if bool(cfg.get("thresholding", {}).get("enabled", True)) and thresholds_path.exists():
        th_obj = json.loads(thresholds_path.read_text(encoding="utf-8"))
        if th_obj.get("enabled", True):
            thresholds = th_obj.get("thresholds")

    y_pred = predict_with_thresholds(probs, thresholds) if thresholds else raw_preds

    raw_metrics = compute_classification_metrics(y_true, raw_preds, id_to_label=id_to_label)
    final_metrics = compute_classification_metrics(y_true, y_pred, id_to_label=id_to_label)
    final_metrics["test_loss"] = eval_out["loss"]

    class_names = [id_to_label[i] for i in range(num_classes)]
    cm_fig_path = _resolve_path(out_cfg.get("confusion_matrix_png", "reports/figures/step_09_confusion_matrix.png"))
    plot_confusion_matrix(final_metrics["confusion_matrix"], class_names, cm_fig_path)

    cm_arr = np.array(final_metrics["confusion_matrix"], dtype=np.int64)
    confused_pairs: list[dict[str, Any]] = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm_arr[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_class": id_to_label[i],
                        "predicted_class": id_to_label[j],
                        "count": int(cm_arr[i, j]),
                        "pct_of_true_class": round(float(cm_arr[i, j]) / max(int(cm_arr[i].sum()), 1) * 100.0, 2),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    mis_idx = np.where(y_true != y_pred)[0]
    sample_errors: list[dict[str, Any]] = []
    for idx in mis_idx[:10]:
        row = test_df.iloc[int(idx)]
        t_id = int(y_true[idx])
        p_id = int(y_pred[idx])
        sample_errors.append(
            {
                "Article_ID": int(row[id_column]) if id_column in test_df.columns else int(idx),
                "Title": str(row.get("Title", row[input_columns[0]]))[:140],
                "True_Category": id_to_label[t_id],
                "Predicted_Category": id_to_label[p_id],
                "Predicted_Confidence": round(float(probs[idx, p_id]), 4),
                "True_Class_Probability": round(float(probs[idx, t_id]), 4),
            }
        )

    demo_predictions: list[dict[str, Any]] = []
    for cid in range(num_classes):
        lbl = id_to_label[cid]
        sub = test_df[test_df[label_column] == lbl]
        if len(sub) > 0:
            r = sub.iloc[0]
            pred_info = predict_single_article(
                title=str(r.get("Title", r[input_columns[0]])),
                summary=str(r.get("Summary", "")),
                model=model,
                tokenizer=tokenizer,
                id_to_label=id_to_label,
                device=device,
                max_length=max_length,
                thresholds=thresholds,
                text_separator=text_separator,
            )
            pred_info["true_category"] = lbl
            pred_info["correct"] = pred_info["predicted_category"] == lbl
            demo_predictions.append(pred_info)

    txt_lines = [
        "================================================================================",
        "STEP 9: HELD-OUT TEST SET EVALUATION & ERROR ANALYSIS REPORT",
        "================================================================================",
        f"Generated (UTC)       : {datetime.now(timezone.utc).isoformat()}",
        f"Config File           : {cfg_file}",
        f"Model Checkpoint      : {out_cfg['best_model_path']} (Epoch {checkpoint.get('epoch', 'N/A')})",
        f"Backbone Architecture : {backbone} + Custom Classification Head",
        f"Held-Out Test Rows    : {len(test_df):,}",
        f"Test Loss             : {final_metrics['test_loss']:.4f}",
        f"Overall Test Accuracy : {final_metrics['accuracy']*100:.2f}% ({final_metrics['accuracy']:.4f})",
        f"Macro Precision       : {final_metrics['macro_precision']*100:.2f}% ({final_metrics['macro_precision']:.4f})",
        f"Macro Recall          : {final_metrics['macro_recall']*100:.2f}% ({final_metrics['macro_recall']:.4f})",
        f"Macro F1-Score        : {final_metrics['macro_f1']*100:.2f}% ({final_metrics['macro_f1']:.4f})",
        f"Weighted Precision    : {final_metrics['weighted_precision']*100:.2f}% ({final_metrics['weighted_precision']:.4f})",
        f"Weighted Recall       : {final_metrics['weighted_recall']*100:.2f}% ({final_metrics['weighted_recall']:.4f})",
        f"Weighted F1-Score     : {final_metrics['weighted_f1']*100:.2f}% ({final_metrics['weighted_f1']:.4f})",
        f"Raw Argmax Macro-F1   : {raw_metrics['macro_f1']*100:.2f}% ({raw_metrics['macro_f1']:.4f})",
        "",
        "--------------------------------------------------------------------------------",
        "1. CLASS-WISE PERFORMANCE METRICS (PRECISION, RECALL, F1-SCORE, SUPPORT)",
        "--------------------------------------------------------------------------------",
        final_metrics["classification_report_text"],
        "--------------------------------------------------------------------------------",
        "2. CONFUSION MATRIX (ROWS = TRUE CATEGORY, COLS = PREDICTED CATEGORY)",
        "--------------------------------------------------------------------------------",
        "Class Order: " + ", ".join(f"[{i}] {id_to_label[i]}" for i in range(num_classes)),
    ]
    for i, row_vals in enumerate(final_metrics["confusion_matrix"]):
        txt_lines.append(f"  [{i}] {id_to_label[i]:<24}: " + " ".join(f"{v:5d}" for v in row_vals))

    txt_lines.extend(
        [
            "",
            "--------------------------------------------------------------------------------",
            "3. ERROR ANALYSIS: TOP CONFUSED CATEGORY PAIRS",
            "--------------------------------------------------------------------------------",
        ]
    )
    for pair in confused_pairs[:10]:
        txt_lines.append(
            f"  - True '{pair['true_class']}' -> Predicted '{pair['predicted_class']}': "
            f"{pair['count']} articles ({pair['pct_of_true_class']:.2f}% of class)"
        )

    txt_lines.extend(
        [
            "",
            "--------------------------------------------------------------------------------",
            "4. SAMPLE MISCLASSIFIED ARTICLES (ERROR INSPECTION)",
            "--------------------------------------------------------------------------------",
        ]
    )
    for err in sample_errors:
        txt_lines.append(
            f"  - Article_ID {err['Article_ID']} | True: {err['True_Category']} (p={err['True_Class_Probability']:.3f}) "
            f"| Pred: {err['Predicted_Category']} (conf={err['Predicted_Confidence']:.3f})\n"
            f"    Title: {err['Title']}"
        )

    txt_lines.extend(
        [
            "",
            "--------------------------------------------------------------------------------",
            "5. SINGLE-ARTICLE PREDICTION DEMO (TITLE + SUMMARY -> CATEGORY & CONFIDENCE)",
            "--------------------------------------------------------------------------------",
        ]
    )
    for d in demo_predictions:
        txt_lines.append(
            f"  - Title: {d['title'][:110]}\n"
            f"    True Category: {d['true_category']} | Predicted: {d['predicted_category']} "
            f"(ID={d['predicted_class_id']}, Confidence={d['confidence']*100:.2f}%)"
        )

    report_txt_path = _resolve_path(out_cfg["test_report"])
    report_txt_path.parent.mkdir(parents=True, exist_ok=True)
    report_txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    test_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "config_file": str(cfg_file),
        "best_model_epoch": checkpoint.get("epoch"),
        "test_rows": len(test_df),
        "test_loss": final_metrics["test_loss"],
        "overall_metrics": {
            "accuracy": final_metrics["accuracy"],
            "macro_precision": final_metrics["macro_precision"],
            "macro_recall": final_metrics["macro_recall"],
            "macro_f1": final_metrics["macro_f1"],
            "weighted_precision": final_metrics["weighted_precision"],
            "weighted_recall": final_metrics["weighted_recall"],
            "weighted_f1": final_metrics["weighted_f1"],
            "raw_argmax_macro_f1": raw_metrics["macro_f1"],
        },
        "class_wise_metrics": final_metrics["class_wise"],
        "confusion_matrix": final_metrics["confusion_matrix"],
        "top_confused_pairs": confused_pairs[:10],
        "sample_misclassified_articles": sample_errors,
        "single_article_prediction_demo": demo_predictions,
    }
    test_metrics_path = _resolve_path(out_cfg.get("test_metrics_path", str(result_dir / "test_metrics.json")))
    test_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    test_metrics_path.write_text(json.dumps(test_summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Step 9 Report: Held-Out Test Set Evaluation, Error Analysis & Prediction",
        "",
        f"- **Generated (UTC):** `{test_summary['generated_at_utc']}`",
        "- **Status:** `COMPLETE`",
        f"- **Evaluated Checkpoint:** `{out_cfg['best_model_path']}` (Epoch `{checkpoint.get('epoch')}`)",
        f"- **Held-Out Test Dataset:** `{data_cfg['test_csv']}` (`{len(test_df):,}` articles — zero leakage)",
        "",
        "## 1. Overall Held-Out Test Performance",
        "",
        "| Metric | Macro Average | Weighted Average | Overall |",
        "| --- | ---: | ---: | ---: |",
        f"| **Accuracy** | — | — | **{final_metrics['accuracy']*100:.2f}%** (`{final_metrics['accuracy']:.4f}`) |",
        f"| **Precision** | **{final_metrics['macro_precision']*100:.2f}%** (`{final_metrics['macro_precision']:.4f}`) | **{final_metrics['weighted_precision']*100:.2f}%** (`{final_metrics['weighted_precision']:.4f}`) | — |",
        f"| **Recall** | **{final_metrics['macro_recall']*100:.2f}%** (`{final_metrics['macro_recall']:.4f}`) | **{final_metrics['weighted_recall']*100:.2f}%** (`{final_metrics['weighted_recall']:.4f}`) | — |",
        f"| **F1-Score** | **{final_metrics['macro_f1']*100:.2f}%** (`{final_metrics['macro_f1']:.4f}`) | **{final_metrics['weighted_f1']*100:.2f}%** (`{final_metrics['weighted_f1']:.4f}`) | — |",
        "",
        "## 2. Class-Wise Precision, Recall & F1-Score",
        "",
        "| Class ID | Category Name | Precision | Recall | F1-Score | Support |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for cw in final_metrics["class_wise"]:
        md_lines.append(
            f"| `{cw['class_id']}` | **{cw['class_name']}** | {cw['precision']*100:.2f}% | "
            f"{cw['recall']*100:.2f}% | **{cw['f1_score']*100:.2f}%** | {cw['support']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Error Analysis: Most Confused Category Pairs",
            "",
            "| True Category | Predicted Category | Misclassified Articles | Share of True Class (%) |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for pair in confused_pairs[:8]:
        md_lines.append(
            f"| **{pair['true_class']}** | `{pair['predicted_class']}` | {pair['count']} | {pair['pct_of_true_class']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Single-Article Prediction Demo (`Title + Summary` -> Category & Confidence)",
            "",
            "| True Category | Predicted Category | Confidence | Status | Headline Preview |",
            "| --- | --- | ---: | --- | --- |",
        ]
    )
    for d in demo_predictions:
        st = "Correct" if d["correct"] else "Mismatch"
        md_lines.append(
            f"| `{d['true_category']}` | **{d['predicted_category']}** | `{d['confidence']*100:.2f}%` | {st} | {d['title'][:85]} |"
        )

    step9_md = _resolve_path(out_cfg.get("step_09_report_md", "reports/step_09_evaluation_report.md"))
    step9_md.parent.mkdir(parents=True, exist_ok=True)
    step9_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.info(
        "=== Step 9 Complete! Test Accuracy=%.4f | Macro-F1=%.4f | Weighted-F1=%.4f | Report saved to %s ===",
        final_metrics["accuracy"],
        final_metrics["macro_f1"],
        final_metrics["weighted_f1"],
        report_txt_path,
    )
    return test_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 9: Config-Driven Held-Out Test Evaluation")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Path to JSON config file.")
    parser.add_argument("--smoke-test-samples", type=int, default=None, help="Optional row cap for quick test.")
    args = parser.parse_args()
    run_test_evaluation(config_path=args.config, max_samples_for_smoke_test=args.smoke_test_samples)
