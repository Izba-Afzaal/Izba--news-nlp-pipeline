"""Model/model.py — 100% JSON Config-Driven Encoder-Based Transformer, Loss, Optimizer & Scheduler Factories.

Dynamically builds all components from Model/config.json with zero hardcoding:
- Encoder backbone (distilbert-base-uncased, bert-base-uncased, roberta-base, albert-base-v2, etc.)
- Pooling strategy ('cls' or 'mean')
- Layer freezing (freeze_encoder_layers)
- Custom classification head (hidden_dims, dropout, activation: gelu/relu/tanh/silu/leaky_relu, use_layer_norm)
- Loss function (weighted_cross_entropy, cross_entropy, focal_loss)
- Optimizer (adamw, adam, sgd)
- Learning-rate scheduler (linear_warmup, cosine, none)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, Adam, AdamW
from transformers import (
    AutoConfig,
    AutoModel,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)


def _get_activation(name: str) -> nn.Module:
    key = str(name).strip().lower()
    mapping: dict[str, type[nn.Module]] = {
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "leaky_relu": nn.LeakyReLU,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported activation '{name}'. Supported: {sorted(mapping.keys())}")
    return mapping[key]()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal.mean()


class EncoderNewsClassifier(nn.Module):
    """Encoder-Based Transformer with a configurable custom multi-layer classification head."""

    def __init__(
        self,
        backbone_name: str = "distilbert-base-uncased",
        num_classes: int = 7,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.3,
        activation: str = "gelu",
        use_layer_norm: bool = True,
        freeze_encoder_layers: int = 0,
        pooling: str = "cls",
        load_pretrained_weights: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [256]
        self.dropout_rate = float(dropout)
        self.activation_name = str(activation).lower()
        self.use_layer_norm = bool(use_layer_norm)
        self.freeze_encoder_layers = int(freeze_encoder_layers)
        self.pooling = str(pooling).strip().lower()
        if self.pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling '{pooling}'. Choose 'cls' or 'mean'.")

        self.encoder_config = AutoConfig.from_pretrained(backbone_name)
        if load_pretrained_weights:
            self.encoder = AutoModel.from_pretrained(backbone_name, config=self.encoder_config)
        else:
            self.encoder = AutoModel.from_config(self.encoder_config)

        if self.freeze_encoder_layers > 0:
            self._freeze_layers(self.freeze_encoder_layers)

        in_dim = int(self.encoder_config.hidden_size)
        layers: list[nn.Module] = []
        if self.use_layer_norm:
            layers.append(nn.LayerNorm(in_dim))
        if self.dropout_rate > 0:
            layers.append(nn.Dropout(self.dropout_rate))

        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_dim, int(h_dim)))
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(int(h_dim)))
            layers.append(_get_activation(self.activation_name))
            if self.dropout_rate > 0:
                layers.append(nn.Dropout(self.dropout_rate))
            in_dim = int(h_dim)

        layers.append(nn.Linear(in_dim, self.num_classes))
        self.classifier = nn.Sequential(*layers)

    def _freeze_layers(self, num_layers: int) -> None:
        """Freeze the first N transformer encoder blocks (supports DistilBERT, BERT, RoBERTa, ALBERT, DeBERTa)."""
        transformer_layers = None
        if hasattr(self.encoder, "transformer") and hasattr(self.encoder.transformer, "layer"):
            transformer_layers = self.encoder.transformer.layer
        elif hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            transformer_layers = self.encoder.encoder.layer

        if transformer_layers is not None:
            for layer in transformer_layers[:num_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = outputs.last_hidden_state  # (B, L, D)
        if self.pooling == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
            sum_embeddings = torch.sum(hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = hidden_state[:, 0, :]  # [CLS] representation (B, D)
        return self.classifier(pooled)


def build_model_from_config(
    cfg: dict[str, Any],
    num_classes: int,
    load_pretrained_weights: bool = True,
) -> EncoderNewsClassifier:
    m_cfg = cfg["model"]
    head_cfg = m_cfg.get("custom_head", {})
    return EncoderNewsClassifier(
        backbone_name=str(m_cfg.get("backbone", "distilbert-base-uncased")),
        num_classes=num_classes,
        hidden_dims=list(head_cfg.get("hidden_dims", [256])),
        dropout=float(head_cfg.get("dropout", 0.3)),
        activation=str(head_cfg.get("activation", "gelu")),
        use_layer_norm=bool(head_cfg.get("use_layer_norm", True)),
        freeze_encoder_layers=int(m_cfg.get("freeze_encoder_layers", 0)),
        pooling=str(m_cfg.get("pooling", "cls")),
        load_pretrained_weights=load_pretrained_weights,
    )


def compute_balanced_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights: N / (K * count_c)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(len(labels))
    weights = total / (float(num_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_loss_from_config(
    cfg: dict[str, Any],
    train_labels: list[int] | None,
    num_classes: int,
    device: torch.device,
) -> tuple[nn.Module, torch.Tensor | None]:
    """Build loss function dynamically from training.loss_function in JSON config."""
    loss_cfg = cfg.get("training", {}).get("loss_function", {})
    loss_name = str(loss_cfg.get("name", "weighted_cross_entropy")).strip().lower()
    use_weights = bool(loss_cfg.get("use_class_weights", loss_name == "weighted_cross_entropy"))
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    class_weights: torch.Tensor | None = None
    if use_weights and train_labels is not None and loss_name != "cross_entropy":
        class_weights = compute_balanced_class_weights(train_labels, num_classes).to(device)
        boost_map = loss_cfg.get("class_weight_boost") or {}
        if boost_map:
            for k, mult in boost_map.items():
                cid = int(k)
                if 0 <= cid < num_classes:
                    class_weights[cid] = class_weights[cid] * float(mult)

    if loss_name in ("weighted_cross_entropy", "cross_entropy"):
        criterion: nn.Module = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    elif loss_name == "focal_loss":
        gamma = float(loss_cfg.get("focal_gamma", 2.0))
        criterion = FocalLoss(weight=class_weights, gamma=gamma, label_smoothing=label_smoothing).to(device)
    else:
        raise ValueError(
            f"Unsupported loss_function.name '{loss_name}'. "
            "Supported: 'weighted_cross_entropy', 'cross_entropy', 'focal_loss'."
        )
    return criterion, class_weights


def build_optimizer_from_config(cfg: dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """Build optimizer dynamically from training.optimizer in JSON config."""
    opt_cfg = cfg.get("training", {}).get("optimizer", {})
    name = str(opt_cfg.get("name", "adamw")).strip().lower()
    lr = float(opt_cfg.get("learning_rate", 2e-5))
    weight_decay = float(opt_cfg.get("weight_decay", 0.01))
    betas = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.999]))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer.name '{name}'. Supported: 'adamw', 'adam', 'sgd'.")


def build_scheduler_from_config(
    cfg: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    total_steps: int,
) -> Any:
    """Build LR scheduler dynamically from training.scheduler in JSON config."""
    sch_cfg = cfg.get("training", {}).get("scheduler", {})
    name = str(sch_cfg.get("name", "linear_warmup")).strip().lower()
    warmup_ratio = float(sch_cfg.get("warmup_ratio", 0.1))
    warmup_steps = int(total_steps * warmup_ratio)

    if name in ("linear_warmup", "linear"):
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    if name in ("cosine", "cosine_warmup"):
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    if name in ("none", "constant", "disabled"):
        return None
    raise ValueError(f"Unsupported scheduler.name '{name}'. Supported: 'linear_warmup', 'cosine', 'none'.")
