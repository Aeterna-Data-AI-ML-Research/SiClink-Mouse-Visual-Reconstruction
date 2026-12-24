"""Clean-room guard for FAB-03: any attempt to open a banned asset raises immediately.

Import this module first (also inside spawn workers). It adds an audit hook, so the ban covers
`open`, `np.load`, `Path.read_text` and every library that goes through the built-in open.
"""
from __future__ import annotations

import os
import sys

BANNED = (
    "own_pixels",                      # archived team predictions
    "predictions_index",
    "59728728",
    "external_assets/ids.txt",         # cjkvi-ids, GPLv2
    "cjkvi",
    "exp227_cleanroom_t1",             # its pool and scans derive from ids.txt
    "hybrid_exact_ocf", "S_hybrid",    # repo-wide ban for gates and packaging
)
OPENED: set[str] = set()

for _k, _v in dict(NO_SUBMIT="True", ALLOW_KAGGLE_SUBMIT="False").items():
    assert os.environ.get(_k) == _v, f"run with {_k}={_v}"


def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        for token in BANNED:
            if token in path:
                raise PermissionError(f"clean-room violation: attempted to open {path!r} (banned: {token})")
        if "/site-packages/" not in path and not path.endswith((".py", ".pyc", ".so", ".dylib")):
            OPENED.add(path)


sys.addaudithook(_hook)


def verified() -> bool:
    """True when no banned path was opened by this process (a banned open would have raised)."""
    return not any(token in path for path in OPENED for token in BANNED)
