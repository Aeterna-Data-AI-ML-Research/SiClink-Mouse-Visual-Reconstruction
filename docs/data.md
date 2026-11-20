# Data guide

## Where data lives

| Path | Purpose |
|---|---|
| `data/official_dataset/` | Full competition data (`catalog.json`, `train/`, `test/`) |
| `data/demo_dataset/` | Tiny subset for smoke tests |
| `data/raw/` | Downloaded Kaggle zip + `kaggle_files_manifest.json` |
| `sources/participant_package_en/data/` | Upstream demo copy (prefer `data/demo_dataset/`) |

Official NPZs and the zip are **gitignored**. Re-download:

```bash
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
python -m kaggle competitions download \
  -c siclink-mouse-visual-reconstruction-bci-challenge \
  -p data/raw
```

Extract `siclink_chinese_character_decoding_dataset/` contents into `data/official_dataset/` so `catalog.json` is at that root.

## Subjects

| Mouse | Units | Train / task1 / task3 | Task2 |
|---|---:|---|---|
| `mice1` | 134 | session1–4 | session5 |
| `mice2` | 78 | session1–4 | session5 |

Unit indices are consistent across sessions **within** a mouse.

## Splits (sample counts)

- Train: **87,936** (4 of 5 repeats of 2,748 seen chars × 2 mice × 4 sessions)
- Task1: **2,720** · Task2: **5,496** · Task3: **21,984** → test total **30,200**

Shared glyph bank: `train/pictures.npz` → `images` shape `(2748, 64, 64) uint8`.

## NPZ schema (session files)

| Key | Role |
|---|---|
| `sample_ids` | string IDs |
| `group_ptr` | sample → trial range |
| `trial_ptr` | trial → spike-event range |
| `spike_samples` | time sample offsets within 250 ms @ 30 kHz |
| `unit_index` | unit id per spike event |
| `target` | index into `pictures.npz` (**train only**) |

`catalog.json`: `window_ms=250`, `sample_rate_hz=30000`, `image_size=[64,64]`, plus one block per NPZ.

## Loading (preferred)

```python
import sys
sys.path.insert(0, "sources/participant_package_en")
from src.dataloader import load_dataset

train = load_dataset("data/official_dataset", split="train", bin_ms=1)
# sample["trials"] -> (n_trials, n_units, n_time_bins) uint8 binary
# sample["image"]  -> (64, 64) uint8 on train only

t1 = load_dataset("data/official_dataset", split="test", task="task1", bin_ms=1)
```

Default `bin_ms=1` → 250 time bins. Do not hand-parse NPZs unless debugging the loader.

## Sample ID conventions

Examples: `train_pic0`, `test_task1_pic0`, …  
Prediction filename must be `<sample_id>.png`.
