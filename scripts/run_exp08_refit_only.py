#!/usr/bin/env python3
"""Resume exp08 after CV gate: full 87,936 refit + dual 18/18 zips.

Reads runs/exp08_fwd_fuse/cv_gate_checkpoint.json (or embeds gate-pass defaults).
ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol

assert ALLOW_KAGGLE_SUBMIT is False

def _load_complete():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_exp08_complete", ROOT / "scripts/run_exp08_complete.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = _load_complete()
    OUT, DEVICE, HYBRID = mod.OUT, mod.DEVICE, mod.HYBRID
    ckpt_path = OUT / "cv_gate_checkpoint.json"
    if ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text())
    else:
        # Gate numbers from the successful CV run in complete.log
        ckpt = {
            "gate": {
                "em_ind_calibrated": 24.24746878941854,
                "champ_em": 20.50325,
                "delta": 3.7442187894185395,
                "z": 5.181067633729206,
                "pass": True,
            },
            "calibrated": {
                "mice1": {"em_2fold": 25.086},
                "mice2": {"em_2fold": 23.409},
            },
        }
    assert ckpt["gate"]["pass"], ckpt["gate"]
    print(f"device={DEVICE} gate={ckpt['gate']} ALLOW={ALLOW_KAGGLE_SUBMIT}", flush=True)

    data = resolve_official_root(cache_tmp=True)
    S = np.load(HYBRID)["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(fold0["pictures"])
    refit = mod.full_bank_refit_and_pack(data, S, ckpt.get("calibrated", {}), bin_pics, DEVICE)
    out = {"allow_kaggle_submit": False, "gate": ckpt["gate"], "refit": refit}
    (OUT / "refit_only_summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "allow_kaggle_submit": False,
                "gate": ckpt["gate"],
                "refit_elapsed": refit.get("elapsed_sec"),
                "packages": {
                    k: {"verify_rc": v.get("verify", {}).get("verify_rc"), "dest": v.get("dest")}
                    for k, v in refit.get("packages", {}).items()
                },
            },
            indent=2,
            default=str,
        ),
        flush=True,
    )
    print("STOP for user review — ALLOW_KAGGLE_SUBMIT=False", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
