# 04 — Repo Architecture & Submission Contract

- **AUTHORITY:** `PRIMARY CANON`
- **ROLE:** Engineering / verification spec
- **AS_OF_UTC:** `2026-11-21`
- **SUPERSEDES:** All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)
- **COMPILER:** `scripts/build_gm_notebook_pack.py`
- **REPO_ROOT:** SiClink BCI Challenge local workspace
- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.
- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock (does **not** mean zero historical Kaggle uploads).

---

## Canonical paths (`configs/paths.yaml` / `AGENTS.md`)

| Role | Path |
|---|---|
| Full data | `data/official_dataset/` (must contain `catalog.json`) |
| Demo data | `data/demo_dataset/` |
| Official loader/OCF | `sources/participant_package_en/` |
| Kaggle adapter | `sources/kaggle_submission_adapter/convert_to_kaggle.py` |
| Repo modeling | `siclink/`, `scripts/`, `notebooks/`, `runs/<exp>/` |
| Submissions | `submissions/<name>/` |

## Crown architecture: `exp03` 3-view whitened residual + Soft-IoU MBR

Entry: `scripts/run_exp03.py` — docstring: *aligned MBR + 3-view ensemble + full-2748 refit package*.

Model module (`siclink/exp03_model.py`):

```text
# file: siclink/exp03_model.py:1-40
   1| """exp03 3-view inductive models (rankgauss residual + clipped-z residual + LDA)."""
   2| 
   3| from __future__ import annotations
   4| 
   5| import numpy as np
   6| import torch
   7| import torch.nn as nn
   8| import torch.nn.functional as F
   9| from torch.utils.data import DataLoader, TensorDataset
  10| 
  11| from .paths import ALLOW_KAGGLE_SUBMIT
  12| 
  13| assert ALLOW_KAGGLE_SUBMIT is False
  14| 
  15| 
  16| class ResidualAdapter(nn.Module):
  17|     def __init__(self, in_dim: int, d_emb: int = 384, hidden: int = 512, dropout: float = 0.2):
  18|         super().__init__()
  19|         self.proj = nn.Linear(in_dim, d_emb, bias=False)
  20|         self.b1 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_emb))
  21|         self.g1 = nn.Linear(d_emb, d_emb)
  22|         self.b2 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_emb))
  23|         self.g2 = nn.Linear(d_emb, d_emb)
  24|         self.log_scale = nn.Parameter(torch.tensor(2.3))
  25| 
  26|     def forward(self, x, prototypes=None):
  27|         h0 = self.proj(x)
  28|         h = h0 + torch.sigmoid(self.g1(h0)) * self.b1(h0)
  29|         h = h + torch.sigmoid(self.g2(h)) * self.b2(h)
  30|         z = F.normalize(h, dim=-1)
  31|         out = {"z": z}
  32|         if prototypes is not None:
  33|             scale = self.log_scale.exp().clamp(1, 50)
  34|             out["logits"] = scale * (z @ prototypes.t())
  35|         return out
  36| 
  37| 
  38| def soft_clip_np(x: np.ndarray, c: float = 5.0) -> np.ndarray:
  39|     return (c * np.tanh(x / c)).astype(np.float32)
  40| 
```
Feature stack (from code/docs):
- RankGauss 5 ms cubes + clipped-z residual adapters + LDA view
- Fusion weights logged under `runs/exp03_inductive/metrics.json` → `folds.*.fusion` (anti-collapse override `w=[0.45,0.35,0.2]`, `tau=0.75`)
- Closed-set: Top-M bank retrieval + Soft-IoU / hybrid MBR (`siclink/ocf_approx.py`); logged Soft-IoU↔OCF pair corr on exp03 run: `S_pair_corr_r = 0.536718` (exp02 hybrid audit logged `r = 0.618188`)
- Open-set: bank glyph selection under Soft-IoU expectation (no live OCF loops over full N×C)
- Full refit: 2,748 classes × 16 repeats / mouse (`n_fit=43968` in metrics `refit.bank`)

## Caching

- Volume-safe cache root: `siclink/paths.py` → `.cache_tmp/siclink_data_cache` (never system `/tmp`).
- Run artifacts: `runs/exp03_inductive/`, `runs/exp05_inductive/`.

```text
# file: siclink/paths.py:26-39
  26| def _volume_cache_root() -> Path:
  27|     """Always use the data volume — never system ``/tmp`` (disk sleep / full root)."""
  28|     alt = find_repo_root() / ".cache_tmp" / "siclink_data_cache"
  29|     alt.mkdir(parents=True, exist_ok=True)
  30|     return alt
  31| 
  32| 
  33| def tmp_cache_root() -> Path:
  34|     return _volume_cache_root()
  35| 
  36| 
  37| # Compatibility aliases
  38| TMP_CACHE_ROOT = _volume_cache_root()
  39| TMP_OFFICIAL_CACHE = TMP_CACHE_ROOT / "official_dataset"
```
## Submission contract

1. Build PNG `submission.zip` with root `task1/` `task2/` `task3/` and exact IDs `test_task{k}_pic{i}.png` (64×64 mode L).
2. Convert with `sources/kaggle_submission_adapter/convert_to_kaggle.py` → `kaggle_submission.zip` (`sample_id`,`prediction` base64).
3. Verify with `scripts/verify_kaggle_package.py --dir submissions/<name>` (asserts `ALLOW_KAGGLE_SUBMIT is False`).
4. Upload **only** `kaggle_submission.zip` when user unlocks.

### 14-point verifier (notebook + script)

Latest notebook verify: **14/14 PASS**, SHA256 `2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b`.

Checks (names from `reports/notebook_14pt_verify.json`):

- `PASS` `01_kaggle_zip_exists`
- `PASS` `02_single_submission_csv_member`
- `PASS` `03_exact_csv_header`
- `PASS` `04_exact_row_count`
- `PASS` `05_unique_nonempty_ids`
- `PASS` `06_matches_sample_submission_ids`
- `PASS` `07_valid_base64_png_stream`
- `PASS` `08_mode_L_grayscale`
- `PASS` `09_exact_64x64_shape`
- `PASS` `10_zero_all_black_or_white`
- `PASS` `11_healthy_ink_density`
- `PASS` `12_png_zip_clean_no_appledouble`
- `PASS` `13_png_zip_task_counts_match`
- `PASS` `14_lossless_png_to_csv_parity`

### Stale text warning

`reports/exp05_submission_zip_report.md` still contains historical **Policy: do NOT submit** language written before unlock. Treat that as outdated narrative; the live fact is ref `58677524` COMPLETE `22.63617`. Repo code gate stays False.

## Key CLI map

```bash
# smoke
PYTHONPATH=sources/participant_package_en python -c 'from src.dataloader import load_dataset'

# crown CV + package
PYTHONPATH=. python scripts/run_exp03.py --official --epochs 12
python scripts/verify_kaggle_package.py --dir submissions/exp03_inductive

# exp05 CV / Pareto (CUDA); packages exp03 when no task wins
PYTHONPATH=. python scripts/run_exp05_cuda.py --official --s1-epochs 40 --skip-forensic
python scripts/verify_kaggle_package.py --dir submissions/exp05_inductive
```

