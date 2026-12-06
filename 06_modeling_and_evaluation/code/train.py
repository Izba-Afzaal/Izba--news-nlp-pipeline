"""Model/train.py — Step 8: 100% JSON Config-Driven Encoder-Based Transformer Training.

Every hyperparameter, path, input column, backbone, custom head setting, optimizer,
scheduler, loss function, early stopping, checkpointing, and thresholding rule is
read dynamically from Model/config.json (or any custom --config JSON file).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Model.dataset import NewsArticleDataset, build_label_mappings
from Model.eval import evaluate_dataloader, tune_thresholds_on_val
from Model.model import (
    build_loss_from_config,
    build_model_from_config,
    build_optimizer_from_config,
    build_scheduler_from_config,
)
from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT_DIR / p)


def plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [int(h["epoch"]) for h in history]
    tr_loss = [float(h["train_loss"]) for h in history]
    va_loss = [float(h["val_loss"]) for h in history]
    va_acc = [float(h["val_accuracy"]) * 100.0 for h in history]
    va_f1 = [float(h["val_macro_f1"]) * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    axes[0].plot(epochs, tr_loss, marker="o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, va_loss, marker="s", linewidth=2, label="Val Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, va_acc, marker="o", linewidth=2, label="Val Accuracy (%)")
    axes[1].plot(epochs, va_f1, marker="s", linewidth=2, label="Val Macro-F1 (%)")
    axes[1].set_title("Validation Accuracy & Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_training(
    config_path: Path = CONFIG_PATH,
    max_samples_for_smoke_test: int | None = None,
) -> dict[str, Any]:
    cfg_file = Path(config_path).resolve()
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    seed = int(cfg.get("random_state", 42))
    assert not bool(cfg.get("use_augmentation", False)), "Data augmentation is disabled per PRD!"
    set_global_seed(seed, deterministic=bool(cfg.get("deterministic", True)))

    out_cfg = cfg["outputs"]
    result_dir = _resolve_path(out_cfg["result_dir"])
    ckpt_dir = _resolve_path(out_cfg["checkpoint_dir"])
    train_log_path = _resolve_path(out_cfg.get("train_log", str(Path(out_cfg["result_dir"]) / "train.log")))
    result_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = get_logger("model_train", log_dir=train_log_path.parent, log_filename=train_log_path.name)
    logger.info("=== Starting Step 8: Config-Driven Model Training (config=%s, seed=%d) ===", cfg_file, seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Compute Device: %s", device)

    data_cfg = cfg["data"]
    train_csv = _resolve_path(data_cfg["train_csv"])
    val_csv = _resolve_path(data_cfg["val_csv"])
    assert train_csv.exists() and val_csv.exists(), "Run Preprocessing/split.py first to create Train-Test_Data!"

    train_df = pd.read_csv(train_csv, encoding="utf-8-sig")
    val_df = pd.read_csv(val_csv, encoding="utf-8-sig")

    if max_samples_for_smoke_test is not None:
        train_df = train_df.head(max_samples_for_smoke_test).reset_index(drop=True)
        val_df = val_df.head(max(16, max_samples_for_smoke_test // 2)).reset_index(drop=True)
        logger.info("SMOKE TEST MODE: train=%d, val=%d", len(train_df), len(val_df))

    input_columns = list(data_cfg.get("input_columns", ["Title", "Summary"]))
    text_separator = str(data_cfg.get("text_separator", ". "))
    label_column = str(data_cfg.get("label_column", "Cluster_Label"))
    id_column = str(data_cfg.get("id_column", "Article_ID"))
    cluster_id_column = str(data_cfg.get("cluster_id_column", "Cluster_ID"))

    label_to_id, id_to_label = build_label_mappings(
        train_df,
        label_column=label_column,
        cluster_id_column=cluster_id_column,
    )
    num_classes = len(label_to_id)
    logger.info(
        "Loaded Train=%d, Val=%d | Inputs=%s | Label='%s' (%d classes)",
        len(train_df),
        len(val_df),
        input_columns,
        label_column,
        num_classes,
    )

    m_cfg = cfg["model"]
    backbone = str(m_cfg.get("backbone", "distilbert-base-uncased"))
    max_length = int(m_cfg.get("max_length", 256))
    tokenizer = AutoTokenizer.from_pretrained(backbone)

    train_dataset = NewsArticleDataset(
        train_df,
        tokenizer,
        label_to_id,
        max_length=max_length,
        input_columns=input_columns,
        label_column=label_column,
        id_column=id_column,
        text_separator=text_separator,
    )
    val_dataset = NewsArticleDataset(
        val_df,
        tokenizer,
        label_to_id,
        max_length=max_length,
        input_columns=input_columns,
        label_column=label_column,
        id_column=id_column,
        text_separator=text_separator,
    )

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg.get("batch_size", 16))
    eval_batch_size = int(tr_cfg.get("eval_batch_size", 32))
    num_workers = int(tr_cfg.get("num_workers", 0))
    epochs = int(tr_cfg.get("epochs", 5))
    log_every_steps = max(int(tr_cfg.get("log_every_steps", 500)), 1)
    save_epoch_ckpts = bool(tr_cfg.get("save_epoch_checkpoints", True))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model_from_config(cfg, num_classes=num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model: %s (pooling=%s, freeze=%d, head=%s) | Total params: %s | Trainable: %s",
        backbone,
        m_cfg.get("pooling", "cls"),
        int(m_cfg.get("freeze_encoder_layers", 0)),
        m_cfg.get("custom_head", {}),
        f"{total_params:,}",
        f"{trainable_params:,}",
    )

    criterion, class_weights = build_loss_from_config(cfg, train_dataset.labels, num_classes, device)
    optimizer = build_optimizer_from_config(cfg, model)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = build_scheduler_from_config(cfg, optimizer, total_steps)

    logger.info(
        "Training Config | Optimizer=%s | Scheduler=%s | Loss=%s | Epochs=%d | BS=%d",
        tr_cfg.get("optimizer", {}),
        tr_cfg.get("scheduler", {}),
        tr_cfg.get("loss_function", {}),
        epochs,
        batch_size,
    )

    use_amp = bool(tr_cfg.get("mixed_precision", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(tr_cfg.get("gradient_clip_norm", 1.0))
    patience = int(tr_cfg.get("early_stopping_patience", 2))

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    best_model_path = _resolve_path(out_cfg["best_model_path"])
    best_val_probs: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None

    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for step_idx, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            bs = input_ids.size(0)
            running_loss += float(loss.item()) * bs
            preds = torch.argmax(logits.detach(), dim=-1)
            running_correct += int((preds == labels).sum().item())
            running_total += bs

            if step_idx % log_every_steps == 0 or step_idx == len(train_loader):
                logger.info(
                    "  Epoch %d/%d | Step %d/%d | Train Loss: %.4f | Train Acc: %.4f",
                    epoch,
                    epochs,
                    step_idx,
                    len(train_loader),
                    running_loss / max(running_total, 1),
                    running_correct / max(running_total, 1),
                )

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_out = evaluate_dataloader(model, val_loader, criterion, device, use_amp=use_amp)
        val_metrics = val_out["metrics"]
        val_macro_f1 = float(val_metrics["macro_f1"])
        ep_sec = time.perf_counter() - ep_t0

        ep_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 4),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(ep_record)

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "config": cfg,
            "label_to_id": label_to_id,
            "id_to_label": {str(k): v for k, v in id_to_label.items()},
            "val_metrics": val_metrics,
            "train_loss": round(train_loss, 6),
        }

        if save_epoch_ckpts:
            ckpt_path = ckpt_dir / f"ckpkt_{epoch:03d}.pt"
            torch.save(ckpt_payload, ckpt_path)
            ckpt_label = ckpt_path.name
        else:
            ckpt_label = "disabled"

        logger.info(
            "Epoch %d/%d Complete (%.1fs) | Train Loss=%.4f Acc=%.4f | Val Loss=%.4f Acc=%.4f Macro-F1=%.4f Weighted-F1=%.4f | Ckpt=%s",
            epoch,
            epochs,
            ep_sec,
            train_loss,
            train_acc,
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            val_metrics["weighted_f1"],
            ckpt_label,
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_probs = val_out["probs"]
            best_val_labels = val_out["labels"]
            best_model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt_payload, best_model_path)
            logger.info("  >>> New Best Model (Epoch %d, Val Macro-F1=%.4f) saved to %s", epoch, best_val_macro_f1, best_model_path)
        else:
            epochs_no_improve += 1
            logger.info("  No improvement in Val Macro-F1 for %d epoch(s) (patience=%d).", epochs_no_improve, patience)
            if patience > 0 and epochs_no_improve >= patience:
                logger.info("Early stopping triggered after epoch %d!", epoch)
                break

    total_train_sec = time.perf_counter() - t_train_start

    # Optional Per-Class Threshold Tuning strictly on Validation set (controlled by JSON thresholding.enabled)
    th_cfg = cfg.get("thresholding", {})
    thresholds_path = _resolve_path(out_cfg.get("thresholds_path", str(result_dir / "class_thresholds.json")))
    assert best_val_probs is not None and best_val_labels is not None

    if bool(th_cfg.get("enabled", True)):
        th_result = tune_thresholds_on_val(
            val_probs=best_val_probs,
            val_labels=best_val_labels,
            grid_min=float(th_cfg.get("grid_min", 0.10)),
            grid_max=float(th_cfg.get("grid_max", 0.90)),
            grid_step=float(th_cfg.get("grid_step", 0.02)),
            default_threshold=float(th_cfg.get("default_threshold", 0.50)),
            passes=int(th_cfg.get("passes", 2)),
        )
        thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        thresholds_path.write_text(json.dumps(th_result, indent=2), encoding="utf-8")
        logger.info(
            "Per-class threshold tuning on Val complete: Baseline Macro-F1=%.4f -> Tuned Macro-F1=%.4f",
            th_result["baseline_val_macro_f1"],
            th_result["tuned_val_macro_f1"],
        )
    else:
        default_t = float(th_cfg.get("default_threshold", 0.50))
        th_result = {
            "enabled": False,
            "tuned_on_split": "disabled",
            "baseline_val_macro_f1": round(best_val_macro_f1, 6),
            "tuned_val_macro_f1": round(best_val_macro_f1, 6),
            "improvement_macro_f1": 0.0,
            "thresholds": {str(i): default_t for i in range(num_classes)},
        }
        thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        thresholds_path.write_text(json.dumps(th_result, indent=2), encoding="utf-8")
        logger.info("Threshold tuning disabled in config JSON; saved default thresholds (%.2f).", default_t)

    fig_path = _resolve_path(out_cfg.get("training_curves_png", "reports/figures/step_08_training_curves.png"))
    plot_training_curves(history, fig_path)

    snap_dir = ROOT_DIR / "reports" / "config_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    if cfg_file.resolve() == CONFIG_PATH.resolve():
        shutil.copy2(cfg_file, snap_dir / "step_08_model_config.json")

    training_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "config_file": str(cfg_file),
        "random_state": seed,
        "device": str(device),
        "backbone": backbone,
        "max_length": max_length,
        "input_columns": input_columns,
        "label_column": label_column,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "epochs_configured": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 4),
        "total_training_time_sec": round(total_train_sec, 2),
        "class_weights": [round(float(x), 4) for x in class_weights.cpu().tolist()] if class_weights is not None else None,
        "label_to_id": label_to_id,
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
        "threshold_tuning": th_result,
        "epoch_history": history,
    }
    history_path = _resolve_path(out_cfg.get("history_path", str(result_dir / "training_history.json")))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")

    head_cfg = m_cfg.get("custom_head", {})
    rep_lines = [
        "# Step 8 Report: Supervised Model Training (Encoder-Based Transformer)",
        "",
        f"- **Generated (UTC):** `{training_summary['generated_at_utc']}`",
        "- **Status:** `COMPLETE`",
        f"- **Architecture / Backbone:** `EncoderNewsClassifier` (`{backbone}` | pooling=`{m_cfg.get('pooling', 'cls')}` | head=`{head_cfg.get('hidden_dims', [256])}`, `{head_cfg.get('activation', 'gelu')}`, dropout=`{head_cfg.get('dropout', 0.3)}`)",
        f"- **Input Representation:** `{' + '.join(input_columns)}` (`max_length={max_length}`)",
        f"- **Target Label:** `{label_column}` (`{num_classes}` classes)",
        f"- **Optimizer / Scheduler / Loss:** `{tr_cfg.get('optimizer', {}).get('name', 'adamw')}` (`lr={tr_cfg.get('optimizer', {}).get('learning_rate', 2e-5)}`) / `{tr_cfg.get('scheduler', {}).get('name', 'linear_warmup')}` / `{tr_cfg.get('loss_function', {}).get('name', 'weighted_cross_entropy')}`",
        f"- **Device / Mixed Precision:** `{device}` (`fp16={use_amp}`)",
        f"- **Parameters:** `{total_params:,}` total (`{trainable_params:,}` trainable)",
        f"- **Best Checkpoint:** `Epoch {best_epoch}` (`Val Macro-F1 = {best_val_macro_f1:.4f}`) -> `{out_cfg['best_model_path']}`",
        f"- **Tuned Val Macro-F1 (Post-Thresholding):** `{th_result['tuned_val_macro_f1']:.4f}` (`+{th_result['improvement_macro_f1']:.4f}`)",
        "",
        "## 1. Epoch-by-Epoch Training Progression",
        "",
        "| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro-P | Val Macro-R | Val Macro-F1 | Val Weighted-F1 | Time (s) | Checkpoint |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for h in history:
        ep = h["epoch"]
        star = " **(Best)**" if ep == best_epoch else ""
        ck = f"`ckpkt_{ep:03d}.pt`" if save_epoch_ckpts else "`disabled`"
        rep_lines.append(
            f"| `{ep}`{star} | {h['train_loss']:.4f} | {h['train_accuracy']*100:.2f}% | {h['val_loss']:.4f} | "
            f"{h['val_accuracy']*100:.2f}% | {h['val_macro_precision']*100:.2f}% | {h['val_macro_recall']*100:.2f}% | "
            f"**{h['val_macro_f1']*100:.2f}%** | {h['val_weighted_f1']*100:.2f}% | {h['epoch_time_sec']:.1f}s | {ck} |"
        )

    rep_lines.extend(
        [
            "",
            "## 2. Per-Class Threshold Tuning on Validation Set (`val.csv`)",
            "",
            "| Class ID | Category Name | Tuned Probability Threshold | Class Weight in Loss |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    cw_list = training_summary["class_weights"] or [1.0] * num_classes
    for cid in range(num_classes):
        rep_lines.append(
            f"| `{cid}` | **{id_to_label[cid]}** | `{th_result['thresholds'][str(cid)]:.2f}` | `{cw_list[cid]:.4f}` |"
        )

    step8_md = _resolve_path(out_cfg.get("step_08_report_md", "reports/step_08_model_training_report.md"))
    step8_md.parent.mkdir(parents=True, exist_ok=True)
    step8_md.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
    logger.info("=== Step 8 Model Training COMPLETE! ===")
    return training_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 8: Config-Driven Model Training")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Path to JSON config file.")
    parser.add_argument("--smoke-test-samples", type=int, default=None, help="Optional row cap for quick test.")
    args = parser.parse_args()
    run_training(config_path=args.config, max_samples_for_smoke_test=args.smoke_test_samples)
