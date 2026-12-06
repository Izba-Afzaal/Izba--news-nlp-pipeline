"""Model/eval.py — Validation evaluation & per-class threshold tuning (zero test leakage).

Strictly implements PRD Section 4.7 & 4.8:
- Evaluates model on validation/test DataLoader returning loss, probabilities, predictions, and metrics
- Tunes per-class probability multipliers/thresholds STRICTLY on validation set (val.csv) to maximize Macro-F1
- Applies tuned thresholds during inference without ever touching test.csv during tuning
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_dataloader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run forward pass on a DataLoader and collect probabilities, labels, and loss."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_article_ids: list[np.ndarray] = []

    amp_enabled = bool(use_amp and device.type == "cuda")
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        bs = input_ids.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())
        all_article_ids.append(batch["article_id"].numpy())

    probs_arr = np.vstack(all_probs)
    labels_arr = np.concatenate(all_labels)
    ids_arr = np.concatenate(all_article_ids)
    preds_arr = np.argmax(probs_arr, axis=1)

    metrics = compute_classification_metrics(labels_arr, preds_arr)
    metrics["loss"] = round(total_loss / max(total_samples, 1), 6)
    return {
        "loss": metrics["loss"],
        "metrics": metrics,
        "probs": probs_arr,
        "labels": labels_arr,
        "preds": preds_arr,
        "article_ids": ids_arr,
    }


def predict_with_thresholds(probs: np.ndarray, thresholds: dict[int, float] | list[float]) -> np.ndarray:
    """Predict class using tuned per-class probability thresholds (scaled score = prob / threshold)."""
    num_classes = probs.shape[1]
    if isinstance(thresholds, dict):
        t_vec = np.array([float(thresholds.get(i, thresholds.get(str(i), 0.5))) for i in range(num_classes)], dtype=np.float32)
    else:
        t_vec = np.array(thresholds, dtype=np.float32)
    t_vec = np.maximum(t_vec, 1e-4)
    adjusted_scores = probs / t_vec[None, :]
    return np.argmax(adjusted_scores, axis=1)


def tune_thresholds_on_val(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    grid_min: float = 0.10,
    grid_max: float = 0.90,
    grid_step: float = 0.02,
    default_threshold: float = 0.50,
    passes: int = 2,
) -> dict[str, Any]:
    """Coordinate-ascent per-class threshold tuning strictly on validation set to maximize Macro-F1."""
    num_classes = val_probs.shape[1]
    thresholds = np.full(num_classes, float(default_threshold), dtype=np.float32)
    grid = np.round(np.arange(grid_min, grid_max + 1e-6, grid_step), 4)

    base_preds = np.argmax(val_probs, axis=1)
    base_macro_f1 = float(f1_score(val_labels, base_preds, average="macro"))
    best_macro_f1 = base_macro_f1

    for _ in range(max(int(passes), 1)):  # coordinate descent passes over classes
        for c in range(num_classes):
            best_t = thresholds[c]
            for cand_t in grid:
                trial_t = thresholds.copy()
                trial_t[c] = cand_t
                preds = predict_with_thresholds(val_probs, trial_t.tolist())
                score = float(f1_score(val_labels, preds, average="macro"))
                if score > best_macro_f1 + 1e-6:
                    best_macro_f1 = score
                    best_t = cand_t
            thresholds[c] = best_t

    tuned_preds = predict_with_thresholds(val_probs, thresholds.tolist())
    tuned_metrics = compute_classification_metrics(val_labels, tuned_preds)
    return {
        "tuned_on_split": "val",
        "baseline_val_macro_f1": round(base_macro_f1, 6),
        "tuned_val_macro_f1": round(best_macro_f1, 6),
        "improvement_macro_f1": round(best_macro_f1 - base_macro_f1, 6),
        "thresholds": {str(i): round(float(thresholds[i]), 4) for i in range(num_classes)},
        "tuned_val_metrics": tuned_metrics,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute overall Accuracy, Macro/Weighted Precision, Recall, F1, class-wise metrics & Confusion Matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    classes = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )

    cm_np = confusion_matrix(y_true, y_pred, labels=classes)
    cm = cm_np.tolist()
    total_n = max(int(cm_np.sum()), 1)

    class_wise: list[dict[str, Any]] = []
    for idx, c in enumerate(classes):
        lbl_name = id_to_label.get(int(c), f"Class_{c}") if id_to_label else f"Class_{c}"
        tp = int(cm_np[idx, idx])
        row_sum = int(cm_np[idx, :].sum())
        col_sum = int(cm_np[:, idx].sum())
        fn = row_sum - tp
        fp = col_sum - tp
        tn = total_n - tp - fp - fn
        cls_acc = tp / max(row_sum, 1)
        ovr_acc = (tp + tn) / total_n
        class_wise.append(
            {
                "class_id": int(c),
                "class_name": lbl_name,
                "class_accuracy": round(float(cls_acc), 4),
                "ovr_accuracy": round(float(ovr_acc), 4),
                "precision": round(float(p_cls[idx]), 4),
                "recall": round(float(r_cls[idx]), 4),
                "f1_score": round(float(f1_cls[idx]), 4),
                "correct": tp,
                "support": int(sup_cls[idx]),
            }
        )

    target_names = [id_to_label.get(int(c), f"Class_{c}") if id_to_label else f"Class_{c}" for c in classes]
    sk_report = classification_report(y_true, y_pred, labels=classes, target_names=target_names, digits=4, zero_division=0)

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "class_wise": class_wise,
        "confusion_matrix": cm,
        "classification_report_text": sk_report,
    }
