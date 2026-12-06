"""Top-level pipeline orchestrator for the RSS News NLP Pipeline.

Enforces:
1. Loading & validating configs/config.yaml before any stage runs
2. Fixing global random_state for reproducibility
3. Saving a config snapshot for every executed step
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    compute_config_hash,
    ensure_project_dirs,
    load_config,
    save_config_snapshot,
)
from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed

PIPELINE_STEPS = [
    "status",
    "scrape",
    "preprocess",
    "cluster",
    "train",
    "evaluate",
    "predict",
]


def run_step(
    step: str,
    config_path: Path,
    limit_per_category: int | None = None,
) -> None:
    config = load_config(config_path)
    root_dir = Path(__file__).resolve().parent
    ensure_project_dirs(config, root_dir=root_dir)

    logger = get_logger("pipeline", log_dir=root_dir / config["paths"]["logs_dir"])
    seed_info = set_global_seed(
        seed=int(config["project"]["random_state"]),
        deterministic=bool(config["project"].get("deterministic", True)),
    )
    cfg_hash = compute_config_hash(config)

    logger.info("Project: %s v%s", config["project"]["name"], config["project"]["version"])
    logger.info("Config path: %s (hash=%s)", config_path, cfg_hash)
    logger.info("Reproducibility state: %s", seed_info)

    if step == "status":
        snapshot = save_config_snapshot(config, step_name="step_00_status")
        logger.info("Pipeline status: READY. Config snapshot saved to %s", snapshot)
        return

    if step == "scrape":
        from src.scraper.rss_scraper import run_scraper

        run_scraper(
            config=config,
            root_dir=root_dir,
            limit_per_category=limit_per_category,
        )
        return

    raise NotImplementedError(
        f"Step '{step}' is not implemented yet. We are building each stage step-by-step."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RSS News NLP Pipeline Runner")
    parser.add_argument(
        "--step",
        choices=PIPELINE_STEPS,
        default="status",
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--limit-per-category",
        type=int,
        default=None,
        help="Optional cap per category (for quick smoke tests; defaults to config.scraper.per_category_target).",
    )
    args = parser.parse_args()
    run_step(
        step=args.step,
        config_path=args.config,
        limit_per_category=args.limit_per_category,
    )


if __name__ == "__main__":
    main()
