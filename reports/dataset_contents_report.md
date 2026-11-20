# Dataset contents & improvement report

**Source:** local inventory of `data/` on 2026-11-20  
**Machine JSON:** `reports/dataset_inventory.json`

## Datasets in this repo

| Dataset | Path | On disk | Role |
|---|---|---|---|
| **Official full** | `data/official_dataset/` | ~245 MB, 30 files | Competition train + test |
| **Demo smoke** | `data/demo_dataset/` | ~0.1 MB, 11 files | Pipeline / notebook tests |
| **Raw Kaggle zip** | `data/raw/*.zip` | ~245 MB | Download archive (not for training) |
| Package mirrors | `sources/participant_package_*/data/` | tiny | Upstream demo copies (prefer `data/demo_dataset`) |

Shared recording metadata (both demo + official catalogs):

- Window / stimulus: **250 ms**
- Sample rate: **30,000 Hz**
- Image size: **64×64** uint8
- Time rule: `rising_interval_halves_cap250_round_end`

---

## What each split contains

### Official (`data/official_dataset`)

| Split | Samples | Blocks | Trials / sample | Labels? |
|---|---:|---:|---:|---|
| Train | **87,936** | 8 (2 mice × 4 sessions) | 1 | Yes (`target` → `pictures.npz`) |
| Test task1 (unseen chars) | **2,720** | 8 | **20** | No |
| Test task2 (cross-day) | **5,496** | 2 (session5 only) | **4** | No |
| Test task3 (single trial) | **21,984** | 8 | **1** | No |
| **Test total** | **30,200** | — | — | No |

Subjects:

| Mouse | Units | Sessions in train / T1 / T3 | Task2 |
|---|---:|---|---|
| `mice1` | 134 | session1–4 | session5 |
| `mice2` | 78 | session1–4 | session5 |

Glyph bank: `train/pictures.npz` → `(2748, 64, 64) uint8`  
Foreground (pixels ≥128) ≈ **19.5%** of pixels; values span 0–255.

NPZ payload (train): `sample_ids`, `group_ptr`, `trial_ptr`, `spike_samples`, `unit_index`, `target`  
NPZ payload (test): same without `target`.

Probed spike density (session1 train): ~408–420 spike events / sample on average; spike sample indices in ~0…7499 (30 kHz × 250 ms).

### Demo (`data/demo_dataset`)

| Split | Samples | Notes |
|---|---:|---|
| Train | 8 | 4 per mouse, session1 only |
| Task1 / 2 / 3 | 2 each | 1 sample per mouse; trial counts still 20 / 4 / 1 |
| Pictures | 8 glyphs | Same 64×64 protocol |

Same schema and metadata as official — suitable for loader/OCF smoke tests, **not** for leaderboard models.

---

## How the data can be improved (modeling / MLOps — not host data edits)

Competition files are fixed. “Improvement” means **how we use and augment them** under the rules.

### High impact

1. **Equal-task validation protocol**  
   Hold out a train session (or character subset) and score Task1-/2-/3-like conditions separately. Do not optimize only Task3 volume.

2. **Trial pooling for Task1/2**  
   Average / attention-pool the 20 and 4 repeats before decoding; keep single-trial path for Task3.

3. **Cross-mouse / unit padding**  
   Explicit mask or dual towers for 134 vs 78 units; avoid silent zero-pad without a mask.

4. **Session / day normalization (Task2)**  
   Per-session rate whitening, adversarial session invariance, or light fine-tune on session-adjacent holdouts to fight session5 shift.

5. **Stroke-aware targets**  
   Train with edge/Dice/OCF-proxy losses; glyphs are sparse (~20% foreground) so plain MSE washes out strokes.

### Medium impact

6. **Binning study** — compare `bin_ms` in {1, 5, 10, 25}; trade temporal resolution vs SNR.  
7. **Spike count vs binary presence** — official demo uses binary bins; count features may help.  
8. **Character structure priors** — radical/stroke embeddings from public fonts (must be equally accessible; document license).  
9. **Curriculum** — pretrain on multi-trial averages, then fine-tune single-trial Task3.  
10. **Demo fidelity** — optionally enlarge demo to ≥1 full session snippet so CI catches OOM / sampler bugs earlier (still keep official gitignored).

### Repo / hygiene improvements

11. Keep `catalog.json` checksum / file-size table in `reports/` after each re-download.  
12. Add a tiny `scripts/verify_dataset.py` that asserts split counts (87936 / 2720 / 5496 / 21984).  
13. Do **not** commit official NPZs; document rehydrate in `data/official_dataset/README.md` (already present).

### Out of scope / disallowed

- Relabeling or inventing test targets  
- Mixing private neural datasets that other teams cannot access  
- Publishing competition NPZs outside the team

---

## Quick recommendation

Use **demo** for notebook/CI; train on **official**; always report **S1, S2, S3, equal-mean**. Biggest modeling levers: trial pooling, cross-day robustness, and stroke-aware losses — not more Task3 overfitting.
