"""Model/dataset.py — 100% JSON Config-Driven PyTorch Dataset & tokenizer.

Reads input_columns, text_separator, label_column, id_column, cluster_id_column,
and max_length dynamically from Model/config.json (zero hardcoded column names).
"""

from __future__ import annotations

import html
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_input_text(text: Any) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = CONTROL_CHAR_RE.sub(" ", s)
    return WHITESPACE_RE.sub(" ", s).strip()


def combine_text_fields(values: list[Any], separator: str = ". ") -> str:
    """Combine any list of configured text columns cleanly into a single string."""
    parts = [clean_input_text(v) for v in values]
    parts = [p for p in parts if p]
    if not parts:
        return "news article"
    combined = parts[0]
    for p in parts[1:]:
        if separator == ". " and combined[-1] in ".!?":
            combined = f"{combined} {p}"
        else:
            combined = f"{combined}{separator}{p}"
    return combined


def format_title_summary(title: Any, summary: Any, separator: str = ". ") -> str:
    """Convenience wrapper for single-article Title + Summary formatting."""
    return combine_text_fields([title, summary], separator=separator)


def build_label_mappings(
    df: pd.DataFrame,
    label_column: str = "Cluster_Label",
    cluster_id_column: str = "Cluster_ID",
) -> tuple[dict[str, int], dict[int, str]]:
    """Build deterministic label_to_id and id_to_label from configured columns."""
    assert label_column in df.columns, f"Label column '{label_column}' not found in dataset!"
    if cluster_id_column and cluster_id_column in df.columns:
        pairs = (
            df[[cluster_id_column, label_column]]
            .drop_duplicates()
            .sort_values(cluster_id_column)
        )
        # Ensure contiguous 0..K-1 integer IDs even if custom dataset has non-contiguous IDs
        raw_ids = [int(r[cluster_id_column]) for _, r in pairs.iterrows()]
        if raw_ids == list(range(len(raw_ids))):
            id_to_label = {int(r[cluster_id_column]): str(r[label_column]) for _, r in pairs.iterrows()}
        else:
            id_to_label = {idx: str(r[label_column]) for idx, (_, r) in enumerate(pairs.iterrows())}
        label_to_id = {v: k for k, v in id_to_label.items()}
        return label_to_id, id_to_label

    labels = sorted(df[label_column].astype(str).unique().tolist())
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    id_to_label = {idx: lbl for lbl, idx in label_to_id.items()}
    return label_to_id, id_to_label


class NewsArticleDataset(Dataset):
    """Config-driven PyTorch Dataset encoding configured input_columns for classification."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        label_to_id: dict[str, int],
        max_length: int = 256,
        input_columns: list[str] | None = None,
        label_column: str = "Cluster_Label",
        id_column: str = "Article_ID",
        text_separator: str = ". ",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_length = int(max_length)
        self.input_columns = input_columns if input_columns else ["Title", "Summary"]
        self.label_column = label_column
        self.text_separator = text_separator

        for col in self.input_columns:
            assert col in self.df.columns, f"Configured input column '{col}' not found in DataFrame!"
        assert self.label_column in self.df.columns, f"Configured label column '{self.label_column}' not found!"

        col_lists = [self.df[col].tolist() for col in self.input_columns]
        self.texts: list[str] = [
            combine_text_fields(list(row_vals), separator=self.text_separator)
            for row_vals in zip(*col_lists)
        ]
        self.labels: list[int] = [
            int(self.label_to_id[str(lbl)]) for lbl in self.df[self.label_column].tolist()
        ]
        self.article_ids: list[int] = (
            [int(x) for x in self.df[id_column].tolist()]
            if id_column and id_column in self.df.columns
            else list(range(len(self.df)))
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "article_id": torch.tensor(self.article_ids[idx], dtype=torch.long),
        }
