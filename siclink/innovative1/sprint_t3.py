"""Verify mandatory exp70 cached inputs before authorizing any Task 3 sweep."""

from pathlib import Path

import numpy as np

from siclink.innovative1.arm_a import OUT, atomic_json


def main():
    required = {
        "inner": {"L_base", "L_other", "P_rescore", "truth", "hold_repeat", "mouse", "session"},
        "outer": {"L_base", "L_other", "P_rescore", "truth", "mouse", "session"},
    }
    expected = Path(".cache_tmp/exp70_permutation_inputs")
    missing = {}
    for fold in (0, 1):
        for phase, keys in required.items():
            file = expected / f"fold{fold}_{phase}.npz"
            if not file.exists():
                missing[str(file)] = sorted(keys)
                continue
            with np.load(file, allow_pickle=False) as archive:
                if keys-set(archive.files):
                    missing[str(file)] = sorted(keys-set(archive.files))
    atomic_json(OUT / "INN1_A_t3_checkpoint.json", {
        "stage": "t3", "tag": "TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT": False,
        "status": "blocked_required_exp70_caches" if missing else "cache_schema_verified_pending_retained_reranker",
        "missing": missing,
        "available_evidence": "The archived exp70 outputs contain final identities and exact OCF, not the three permutation input matrices. Exp92b stores the inner base posterior only.",
        "folds": {},
    })


if __name__ == "__main__":
    main()
