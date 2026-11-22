# Autoresearch forensic audit — Cycles 2–9

Generated: 2026-11-22 06:45 IST (read-only; in-flight H4 Rung-3 protected)

## Disk & dispatch

| Path | Size |
|---|---|
| `/Volumes/pics` | 1.8Ti total, **335Gi free** (83% used) |
| `.cache_tmp` | **10G** |
| `runs` | 157M |
| `submissions` | 144M |

**Dispatch model**

- **Daemon PID 48919** (caffeinate-wrapped): long-lived parent. Imports only `champion`, `heartbeat`, `paths`. Does **not** cache hypothesis code.
- **Each job**: fresh `python -u scripts/autoresearch_worker.py …` subprocess with per-job timeout (default 1500s). Child loads `closed_set_cv`, `h1_refit`, `gates` into **its own** `sys.modules`.
- Disk edits to worker/gates apply on the **next** spawn only. Do not rewrite files the live child is writing (`champion_latest/*`, scratch PNGs) mid-Rung-3.

**In-flight at audit time:** worker PID 61466 — `H4_Residual_dPCA_NoiseWhiten` cfg `noise_pcs=4,beta=0.25,tau=1.0,S3` — **HARD** promote S3 mean **19.274** z **3.42** — phase **refit**.

---

## Hard vs soft (exact code)

```python
# scripts/autoresearch_worker.py::promote_task
ok = (delta >= 0.08 and z >= 2.2 and f0 >= ff0 - 0.15 and f1 >= ff1 - 0.15)  # HARD
soft = (not ok) and (mean >= FLOORS[t] + 0.08) and (f0 >= ff0 - 0.15) and (f1 >= ff1 - 0.15) and (delta >= 0.08)
return bool(ok or soft), info
```

| Label | Meaning |
|---|---|
| **HARD** | Clears Δ, paired-z, and both fold floors |
| **SOFT** | Clears Δ vs champion/floor + fold floors, but **z < 2.2** (or similar statistical miss) |

**Soft is statistical, not grayscale.** All promote paths go through `h1_refit` crisp `((img>=128)*255)` and Gate17 `{0,255}`. Soft ~19.3 (H4 06:16, z=1.85) and hard 18.52 (H9 06:29, z=14.3) are both crisp binary glyph pipelines.

---

## Cycles 2–9 ledger (task-level)

`m1`/`m2` = two-fold mean OCF per mouse from latest matching `cv_*.json` (`*` = cfg mismatch / approx). `top1_acc` is **not logged** in autoresearch CV (only OCF). Gate verdict = Rung-2 hard/soft/fail. Wall ≈ CV `elapsed_sec`.

| cyc | hyp | tgt | mice1 | mice2 | task_2fold | paired_z | hard/soft | wall_s | failure_reason |
|---:|---|---|---:|---:|---:|---:|---|---:|---|
| 2 | H2_S3_InSession_Shrinkage | S3 | ~80.5* | ~76.5* | 72.966 | 132.4 | HARD | ~424 | **INVALID CV — label leak** (see below); Rung3 historically BadZipFile |
| 2 | H9 mutator | S1 | — | — | 19.472 | −1.61 | FAIL | ~212 | rung2_gate_fail |
| 3 | H2_S3… | S3 | ~80.5* | ~76.5* | 55.189 | 30.2 | HARD | ~424 | same H2 leak; BadZipFile on pack |
| 3 | H9 mutator | S3 | ~19.8* | ~17.3* | 17.959 | 0.27 | FAIL | ~212 | rung2_gate_fail |
| 4 | H2_S3… α=0.5 | S3 | 80.51 | 76.55 | 78.528 | 144.6 | HARD | 424 | H2 leak; BadZipFile |
| 4 | H9 mutator | S3 | ~19.8* | ~17.3* | 18.677 | 0.77 | SOFT | ~212 | Rung3 BadZipFile |
| 5 | H3 CSLS | S1 | — | — | 19.159 | −1.49 | FAIL | ~304 | below floor |
| 5 | H3 CSLS | S2 | — | — | 25.347 | 0.27 | SOFT | ~304 | Rung3 BadZipFile |
| 5 | H3 CSLS | S3 | ~20.0* | ~17.9* | 19.071 | 1.41 | SOFT | ~304 | Rung3 BadZipFile |
| 5 | H9 mutator | S2 | — | — | 23.550 | −0.23 | FAIL | ~212 | rung2_gate_fail |
| 6 | H3 CSLS | S2 | — | — | 24.343 | 0.04 | SOFT | ~304 | Rung3 BadZipFile |
| 6 | H3 CSLS | S3 | ~20.0* | ~17.9* | 18.950 | 2.28 | HARD | ~304 | Rung3 BadZipFile |
| 6 | H9 mutator | S1 | — | — | 18.702 | −1.84 | FAIL | ~212 | rung2_gate_fail |
| 7 | H3 CSLS β=0.75 | S3 | 20.00 | 17.90 | 18.948 | 5.02 | HARD | 304 | Rung3 BadZipFile |
| 7 | H9 mutator | S3 | ~19.8* | ~17.3* | 18.248 | 1.55 | SOFT | ~212 | Rung3 BadZipFile |
| 8 | H4 dPCA pcs=2 | S2 | — | — | 25.618 | 0.36 | SOFT | ~267 | Rung3 BadZipFile |
| 8 | H4 dPCA pcs=2 | S3 | ~20.9* | ~17.7* | 19.296 | 1.85 | SOFT | ~267 | **= “soft ~19.3”** — crisp; z miss |
| 8 | H9 mutator α=0.55 | S3 | 19.78 | 17.26 | **18.521** | **14.26** | HARD | 212 | **= “hard 18.52”**; killed rc=−15 mid-refit (zip restore) |
| 9 | H4 dPCA pcs=4 | S3 | 20.87 | 17.67 | **19.274** | **3.42** | HARD | 267 | **in-flight Rung3** (protected) |

Daemon logged **~15 BadZipFile** stack traces on corrupt `champion_latest/submission.zip` (~1.7MB). Restored from m001 (30,200 entries) at 06:38; splice now falls back to valid zip.

---

## Per-(task, mouse) slot clears (Δ≥0.08 & z≥2.2 vs task champion)

From cfg-matched CV JSONs (mice1=134u, mice2=78u disjoint):

| hyp | slot | 2-fold | Δ | z | notes |
|---|---|---:|---:|---:|---|
| H2_S3… | S3/mice1 | 80.51 | +62.6 | 165 | **DISCARD — query-label leak** |
| H2_S3… | S3/mice2 | 76.55 | +58.6 | 48 | **DISCARD — query-label leak** |
| H3 CSLS | S3/mice1 | 20.00 | +2.08 | 4.89 | salvage candidate |
| H4 dPCA | S3/mice1 | 20.87 | +2.96 | 3.01 | **in-flight / top salvage** |
| H7 proxy | S3/mice1 | 19.66 | +1.74 | 2.52 | task-level was soft only |
| H9 mutator | S3/mice1 | 19.78 | +1.86 | 3.72 | stranded by rc=−15 |

mice2 often sits near floor (~17.3–17.9) while mice1 carries task-level clears → need **per-mouse splice**, not whole-task only.

---

## H2 label-leak root cause (critical)

```231:238:siclink/autoresearch/closed_set_cv.py
                Lsh = session_shrink_logits(
                    np.concatenate([Zw, Zq], 0),
                    np.concatenate([y, yt], 0),  # ← TRUE query labels in prototype fit
                    sess + q_sess,
                    ...
                )[len(Zw) :]
```

Query glyphs `yt` participate in session prototypes → OCF 55–78 is **not real**. Exclude all H2 HARD “wins” from salvage until fixed (train-only prototypes).

---

## H6 / H7 / H8 post-mortem

In `run_fold_head`, **only H2 has a special branch**. H6/H7/H8 names are closed-set residual-adapter + CSLS **proxies** — no STA RF init, no TCN, no retinotopic half-canvas, no DDPM.

| Head | What actually ran | 2-fold | Why stalled |
|---|---|---|---|
| **H6** Forward V1 | Generic CSLS proxy | S1 18.88 / S2 22.50 / S3 17.61 | Overnight real Forward-V1 **falsify failed** (mice2/S2 top1=0.0); autoresearch never called STA/Mahalanobis twin |
| **H7** TCN | Same proxy | S2 23.61 / S3 18.44 (soft S3) | No temporal conv; soft S3 then BadZipFile |
| **H8** Retinotopic S1 | Same proxy on S1 only | S1 19.18 | No L/R·T/B radical splice / DDPM; below S1 champion 20.15 |

Not Rung-1 timeout (walls 239–456s ≪ 1500). Not BadZipFile on these (no promote). Root cause: **missing high-ceiling implementations**.

---

## Transductive Sinkhorn (reference only — never packaged)

From `runs/exp06_overnight/stage1_metrics.json` / MORNING_BRIEF:

| Task | fold0 | fold1 | two_fold |
|---|---:|---:|---:|
| S2 | 27.66 | 21.14 | **24.40** |
| S3 | 18.45 | 17.75 | **18.10** |

Inductive diagnostic (`exp06_inductive`): mice2/S2 top1 Sinkhorn 0.005 vs inductive 0.0 — tag **transductive_audit_only**.

---

## Gate 15 miscalibration

`gate15_anchor_evolution(..., min_mean_ocf=22.0)` compares new vs exp03 anchor via OCF. exp03 S3 ≈ 17.92 → two valid T=1 models can agree at 15–20 OCF and **fail hardcoded 22**. Needs slot-calibrated bound: `max(13.0, 0.72 * exp03_slot_floor)` + closed-set Top-1 agreement ≥8% on S2/S3.

---

## Salvage priority (after in-flight H4)

1. Let current H4 HARD 19.27 finish Rung-3 (zip restored).
2. Re-queue stranded crisp winners: H9 18.52 HARD, H3 18.95 HARD, H4 soft 19.30 — **exclude H2 leak**.
3. Prefer **mice1-only S3 splice** when mice2 does not clear.
4. Then H6_v2 / H8_v2 high-ceiling levers.
