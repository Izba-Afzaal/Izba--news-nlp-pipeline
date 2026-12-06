"""Preprocessing/main.py — Steps 3, 4, 5 & Stratified Split: Summarization, Feature Engineering & Splitting."""

from __future__ import annotations

import argparse

from Preprocessing.features import run_feature_engineering
from Preprocessing.split import run_stratified_split
from Preprocessing.summarizer import run_summarization


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocessing Stage Runner (Steps 3, 4, 5 & Split)")
    parser.add_argument(
        "--stage",
        choices=["all", "summarize", "features", "split"],
        default="split",
        help="Sub-stage to execute (default: split).",
    )
    args = parser.parse_args()

    if args.stage in ("all", "summarize"):
        run_summarization()
    if args.stage in ("all", "features"):
        run_feature_engineering()
    if args.stage in ("all", "split"):
        run_stratified_split()


if __name__ == "__main__":
    main()
