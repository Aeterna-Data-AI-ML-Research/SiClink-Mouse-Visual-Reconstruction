"""Share checkpoint paths and device selection across the example scripts."""

from pathlib import Path

import torch


def checkpoint_path(root, mouse, session):
    """Use a per-mouse checkpoint when session is None."""
    return Path(root) / mouse / f"{session or 'across_sessions'}.pt"


def select_device(requested=None):
    """Use CUDA when available, or run the example on the CPU."""
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in ("cuda", "cpu"):
        raise ValueError("This example supports CUDA and CPU devices.")
    return device
