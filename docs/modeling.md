# Modeling guide

## Start here

1. Run `notebooks/01_eda_baseline.ipynb` on `data/demo_dataset`
2. Reproduce official conditional DDPM on demo (1 epoch), then official data
3. Only then invent custom architectures

Official baseline: `sources/participant_package_en/example/`  
Deps: `torch`, `diffusers==0.35.2` (see `example/requirements.txt` / root `requirements.txt`)

## Design constraints

| Constraint | Implication |
|---|---|
| 134 vs 78 units | Pad/mask or mouse-specific towers |
| Task1 unseen glyphs | Cannot memorize train IDs; need compositional stroke decode |
| Task2 session5 | Cross-day shift — normalize / adapt sessions |
| Task3 single trial | High noise — generative / denoising models help |
| Equal task weights | Monitor S1, S2, S3 separately; do not chase Task3 volume alone |
| OCF ≠ MSE | Prefer edge/stroke-aware losses; check OCF locally |

## Validation protocol (recommended)

Hold out **one train session per mouse** (or a character subset) and approximate:

- Multi-trial averaging → Task1/2-like conditions
- Single-trial → Task3-like condition

Always report:

```text
S1_local, S2_local, S3_local, S_final = mean(S1,S2,S3)
```

Use `from src.ocf.score import score, score_png` with float preds in `[0,1]` and refs `>= 128`.

## Trial pooling

- Task1: up to 20 trials — mean / median / learned attention over trials
- Task2: up to 4 trials
- Task3 / train: 1 trial

Still emit **one** image per sample.

## Where to put new code

| Put here | Avoid |
|---|---|
| `notebooks/` for EDA & prototypes | Editing OCF under `sources/.../ocf/` |
| New package dir e.g. `src/siclink_models/` for reusable trainers | Duplicating datasets under random folders |
| `runs/<experiment_id>/` for logs, configs, metrics | Committing `.pt` / large preds |

Record for every run: seed, `bin_ms`, trial pooling, epochs, data root, git commit if available.

## Known floor baselines

- Spike-rate nearest neighbor (notebook) — weak on Task1 by construction
- Conditional DDPM (official example) — starting generative baseline
