"""Utility functions for the CogVideoX SAT finetuning workflow."""

import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Get the best available device for training."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        logger.warning("CUDA not available, falling back to CPU (training will be very slow)")
        return torch.device("cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters.

    Args:
        model: PyTorch model.
        trainable_only: If True, count only parameters requiring gradients.

    Returns:
        Total parameter count.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def validate_checkpoint_path(path: str) -> Path:
    """Validate that a checkpoint path exists.

    Args:
        path: Path to the checkpoint file or directory.

    Returns:
        Resolved Path object.

    Raises:
        FileNotFoundError: If the path does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return p.resolve()


def validate_data_dir(data_dir: str) -> Path:
    """Validate that a data directory exists and contains videos.

    Args:
        data_dir: Path to the training data directory.

    Returns:
        Resolved Path object.

    Raises:
        FileNotFoundError: If the directory does not exist.
        ValueError: If no video files are found.
    """
    p = Path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not p.is_dir():
        raise ValueError(f"Path is not a directory: {data_dir}")

    video_files = list(p.rglob("*.mp4"))
    if not video_files:
        logger.warning(f"No .mp4 files found in {data_dir}")

    return p.resolve()
