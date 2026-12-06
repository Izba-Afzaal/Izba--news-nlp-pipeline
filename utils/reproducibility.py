"""Reproducibility utilities: fix random_state across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int, deterministic: bool = True) -> dict[str, object]:
    """Fix all relevant random seeds and deterministic flags.

    Returns a summary dict that can be logged into step reports.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    status: dict[str, object] = {
        "random_state": seed,
        "deterministic": deterministic,
        "python_random": True,
        "numpy": False,
        "torch": False,
        "cuda_available": False,
    }

    try:
        import numpy as np

        np.random.seed(seed)
        status["numpy"] = True
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        status["torch"] = True
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            status["cuda_available"] = True
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return status
