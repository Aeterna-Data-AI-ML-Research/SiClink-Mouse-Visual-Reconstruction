"""Exp28: KRR encoding + one-to-one Hungarian assignment (TRANSDUCTIVE).

Faithful port of public notebook
``mufasasimon/siclink-identify-don-t-generate-lb-35-717`` (Public LB 35.71766).

External assets (documented):
- Embedded Task-1 bitmaps rendered from Noto Sans CJK SC Regular (SIL OFL)
- Character table subset from table-of-general-standard-chinese-characters (MIT)
"""

from .baseline import BaselineConfig, predict_all, load_dataset_blocks

__all__ = [
    "BaselineConfig",
    "predict_all",
    "load_dataset_blocks",
]
