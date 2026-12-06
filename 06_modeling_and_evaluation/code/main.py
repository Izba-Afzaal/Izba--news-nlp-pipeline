"""Model/main.py — Steps 8 & 9: 100% JSON Config-Driven Training, Evaluation & Single-Article Prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Model.model import build_model_from_config
from Model.test import CONFIG_PATH, _resolve_path, predict_single_article, run_test_evaluation
from Model.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 8 & 9: Config-Driven Transformer Training, Evaluation & Prediction")
    parser.add_argument(
        "--stage",
        choices=["all", "train", "test", "predict"],
        default="all",
        help="Stage to run (default: all -> train + test).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to JSON config file (default: Model/config.json).",
    )
    parser.add_argument("--title", type=str, default=None, help="Article title for --stage predict.")
    parser.add_argument("--summary", type=str, default="", help="Optional article summary for --stage predict.")
    parser.add_argument(
        "--smoke-test-samples",
        type=int,
        default=None,
        help="Optional row limit for quick CPU smoke testing.",
    )
    args = parser.parse_args()

    if args.stage in ("all", "train"):
        run_training(config_path=args.config, max_samples_for_smoke_test=args.smoke_test_samples)

    if args.stage in ("all", "test"):
        run_test_evaluation(config_path=args.config, max_samples_for_smoke_test=args.smoke_test_samples)

    if args.stage == "predict":
        assert args.title, "Please provide --title for --stage predict!"
        cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_model_path = _resolve_path(cfg["outputs"]["best_model_path"])
        ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
        model_arch_cfg = ckpt.get("config", cfg)
        id_to_label = {int(k): str(v) for k, v in ckpt["id_to_label"].items()}
        tokenizer = AutoTokenizer.from_pretrained(model_arch_cfg["model"]["backbone"])
        model = build_model_from_config(model_arch_cfg, num_classes=len(id_to_label)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        thresholds = None
        th_path = _resolve_path(cfg["outputs"].get("thresholds_path", str(Path(cfg["outputs"]["result_dir"]) / "class_thresholds.json")))
        if bool(cfg.get("thresholding", {}).get("enabled", True)) and th_path.exists():
            th_obj = json.loads(th_path.read_text(encoding="utf-8"))
            if th_obj.get("enabled", True):
                thresholds = th_obj.get("thresholds")

        res = predict_single_article(
            title=args.title,
            summary=args.summary,
            model=model,
            tokenizer=tokenizer,
            id_to_label=id_to_label,
            device=device,
            max_length=int(model_arch_cfg["model"].get("max_length", 256)),
            thresholds=thresholds,
            text_separator=str(cfg.get("data", {}).get("text_separator", ". ")),
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
