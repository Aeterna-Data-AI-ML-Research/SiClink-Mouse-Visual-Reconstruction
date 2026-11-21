# exp04 RunPod bootstrap — HARD STOP (2026-11-21)

## Live reads (this session)

| Fact | Value |
|---|---|
| Prepaid balance | **`$2.7248991253`** |
| Existing pod | `363jat229iyz7p` (`gm-v33-2x4090-canary`) |
| Existing pod status | **RUNNING** |
| Existing GPU | 2× RTX 4090 |
| Existing hourly cost | **`$1.78 / hr`** |
| Requested GPU | RTX 3090 (`NVIDIA GeForce RTX 3090`) |
| 3090 Community price | **`$0.22 / hr`** (stock LOW; CUDA **12.4** only) |
| 3090 Secure price | **`$0.50 / hr`** (stock LOW @ EUR-IS-2; CUDA 13.2) |
| Planned image | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (template `runpod-torch-v240`) for Community 3090 |

## Why create was refused (by this agent)

1. The running 2×4090 alone burns the entire prepaid balance in **~1.5 hours**.
2. Creating a second billable RTX 3090 while that pod runs would stack burn rate to **≥ $2.00 / hr** and risk mid-job kill during DDPM / exp04 / full OCF scoring.
3. This journey did **not** create pod `363jat229iyz7p` and will **not** stop/terminate it without an explicit user order naming that pod id.
4. No Kaggle submit was attempted. `ALLOW_KAGGLE_SUBMIT` remains `False` in repo code.

## Unblock options (pick one)

1. **Top up** RunPod prepaid credits enough for ≥ 8–12 h of Community 3090 (`$0.22/hr` → ~`$2–3` floor after leaving headroom) **and** stop or tolerate the 2×4090 burn.
2. Explicitly authorize: `stop pod 363jat229iyz7p` (keeps volume disk; GPU billing ends), then proceed with Community RTX 3090 @ `$0.22/hr`.
3. Explicitly authorize: use the **existing 2×4090** for this SiClink job instead of a new 3090 (still needs balance headroom; currently ~1.5 h left).

## After unblock — planned create shape (not executed)

- Name: `siclink-exp04-3090`
- Cloud: `COMMUNITY`
- GPU: `NVIDIA GeForce RTX 3090` × 1 @ **`$0.22/hr`**
- Image / template: `runpod-torch-v240` (CUDA 12.4 matches Community 3090 stock)
- Ports: `22/tcp` only; `startSsh: true`
- Disk: persistent `/workspace` ≥ 80 GB (official data ~237 MB + caches/checkpoints)
- Sync: `rsync` code + `data/demo_dataset` + `data/official_dataset` → `/workspace/siclink/`
- Submit gate unchanged: Mac-only, and only if Fold-0 `Equal_Mean ≥ 26.0` + 14/14 audit

## Official example/ audit notes (local, no GPU yet)

- `example/train.py`: 50 ms spike bins → log1p-conditioned DDPM; per `(mouse, session)` for task1/3 and pooled-across-sessions for task2; EMA 0.999; default 10 epochs.
- `example/predict.py`: K=1 DDPM sample per test item; averages trials in count space before sampling.
- Gap vs leaderboard 35+: needs K-medoid sampling, better conditioning, and closed-set crisp-glyph MBR — exactly what exp04 targets once CUDA is available.
