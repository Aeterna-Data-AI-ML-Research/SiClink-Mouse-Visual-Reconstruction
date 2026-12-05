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
| Repo-owned `siclink/` package for reusable trainers | Duplicating datasets under random folders |
| `runs/<experiment_id>/` for logs, configs, metrics | Committing `.pt` / large preds |

Record for every run: seed, `bin_ms`, trial pooling, epochs, data root, git commit if available.

## Known floor baselines

- Spike-rate nearest neighbor (notebook) — weak on Task1 by construction
- Conditional DDPM (official example) — starting generative baseline

## Live research stack (LB ≈ 47.89)

Authoritative scoreboard, engine lock refs, and kill table: **[`research_status_lb4789.md`](research_status_lb4789.md)**.

| Task | Do use | Do not casually replace with |
|---|---|---|
| T1 | exp85 / exp100_safe L79+util (+ refine) | Open-bank / bio-sync arms that lost to refine (exp120 KILL) |
| T2 | T2_1 `L_base` @ 0.17 ± EXP122B γ1/γ2 LDA fusion | Standalone Y9 Σ⁻¹ / twin GenCE as the shipped logit |
| T3 | exp69 contrastive + exp70 union rerank (Exact ≈22.52) | Standalone neural metrics landing ~19–21 (exp121/123/132 KILL) |

### Recurring failure modes (post-121)

- **Cross-day gallery smear is load-bearing on T3** (`0.5*day + 0.5*shared` in exp69). Clean within-session bijection metrics have not beaten exp70 yet.
- **Sinkhorn lift needs column hubs + soft margins** on T2_1-scale logits (`med_row_std` ≫ 1); row-z alone does not explain the +16pp post-Top1 gap vs EXP112-scale L.
- **`hybrid_S` is Dead End #15** — ban for gates and packaging; use exp40/exp43 `utility_f*` (+ correction on T3).
- **Representation walls**: matched-Y9 HGRM / ConvNeXt / Spike2Vis / cross-unit align failed to clear SCALE or oracle ceilings — prefer evidence additive to T2_1 / exp70, not full stack replacement, until a dual-fold Exact PNG gate clears.

### Experiment code layout (124+)

- Runners: `scripts/run_exp12*.py`, `scripts/run_exp13*.py`, `scripts/run_audit_*.py`
- Packages: `siclink/exp126_*` … `siclink/exp132_*`
- Artifacts: `runs/<exp>/REPORT*.json`, caches under `.cache_tmp/<exp>/` (not for git)
