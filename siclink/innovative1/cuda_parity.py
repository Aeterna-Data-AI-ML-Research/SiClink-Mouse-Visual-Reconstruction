"""Check the official CPU and CUDA OCF implementations on 64 fixed pairs."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from src.ocf.score import score


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) not in ((8, 6), (8, 9)):
        raise RuntimeError(f"Unexpected GPU capability {props.major}.{props.minor}")
    images = np.load("data/official_dataset/train/pictures.npz", allow_pickle=False)["images"]
    rng = np.random.default_rng(1030)
    chosen = rng.choice(len(images), size=128, replace=False)
    pred = images[chosen[:64]].copy()
    targets = images[chosen[64:]].copy()
    # Include exact, blank, integer translations, and different character pairs.
    pred[:8] = (targets[:8] >= 128) * 255
    pred[8:16] = 0
    pred[16:32] = np.roll((targets[16:32] >= 128) * 255, 1, axis=2)
    cpu = score(pred.astype(np.float32) / 255, targets >= 128, device="cpu")
    cuda = score(pred.astype(np.float32) / 255, targets >= 128, device="cuda")
    difference = float(np.max(np.abs(cpu - cuda)))
    result = {"n": 64, "gpu": props.name, "cuda": torch.version.cuda,
              "max_abs_delta": difference, "passed": bool(difference < 1e-4)}
    path = Path(sys.argv[1])
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)
    print(result, flush=True)
    if not np.isfinite(difference) or difference >= 1e-4:
        raise RuntimeError("Official CUDA OCF parity failed")


if __name__ == "__main__":
    main()
