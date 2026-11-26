# Grandmaster Breakthrough Strategy — Target 40+ OCF

**Date:** 2026-11-26  
**Live LB (us):** **24.32489** · rank **41 / 83** · team `Moran Zavdi`  
**Held packages (do not overwrite):** `exp16_rc5_sk_s2_LOCKED` (`a01c8923…`), `exp16_rc5_sk_s2t3` (`36a9978f…`)  
**Submit gate:** `ALLOW_KAGGLE_SUBMIT=False`  
**Note:** Requested model `GPT-6.2 Astra xhigh` is **not** in the available subagent list; this report is produced from live Kaggle API + repo evidence.

---

## Phase 1 — Competitive intelligence (confirmed)

### Verified public leaderboard (Kaggle API, 2026-11-26)

| Rank | Team | Score |
|---:|---|---:|
| 1 | Mevlana Yalçın | **56.78417** |
| 2 | Bowen1314 | **54.05689** |
| 3 | Frozen Kiwi | **52.91478** |
| 4 | Oleg Kurilov | 51.54707 |
| 5 | Hanzi Solo | 49.75144 |
| 10 | Mehmet Özer | 45.28571 |
| 15 | MARFEI234312 | 41.02280 |
| 16–19 | … | 38–40 band |
| **41** | **Moran Zavdi** | **24.32489** |

- **15 teams ≥ 40.** “Leaders at 40+” is true but understated: **#1 is ~56.8**.
- Gap to #1: **+32.46** OCF. Gap to 40: **+15.68**. Incremental `exp16` CV (~+0.67 LB) → ~**24.99** — still ~**15** below the 40 line and ~**32** below #1.
- Discussion page: no public writeup disclosing the 50+ methods (UI loaded empty topic bodies without login depth). Treat competitor **methods as unknown**.
- Public notebooks seen: audit/verifier and a “spatio-temporal” reconstruction notebook — **no confirmed 50+ recipe**.

### SOPHON (SiClink neural-to-image retrieval) — confirmed vs applicable

**Confirmed (public SOPHON description):**
1. Anatomical **unit tokens** = spike activity + **CCF coordinates** + **visual-area** embedding (+ unit ID).
2. Region-wise attention (VISp/VISl/VISrl) → global unit attention → masked pool → CLIP-aligned retrieval.
3. Reported near-perfect Top-1 on their multi-session natural-image benchmark when CCF+region present.

**Competition data reality (`docs/data.md`):**
- NPZ has spikes + `unit_index` only. **No CCF, no area labels, no probe maps.**
- Units **are** consistent across sessions **within** a mouse (134 / 78).
- Stimuli are **64×64 binary Chinese glyphs**, not natural photos — off-the-shelf CLIP image towers are a weak prior (Engine2 Spike-CLIP already **KILL**).

**Verdict:** Full SOPHON **cannot be ported**. Recoverable SOPHON ideas: **unit-token transformers** with learned/session embeddings; **contrastive spike↔glyph** alignment to a **glyph/contour encoder** (not ImageNet CLIP); multi-trial attention pooling.

### Confirmed vs hypothesis

| Claim | Status |
|---|---|
| Leaders ≥40, top ≈57 | **Confirmed** (Kaggle LB CSV) |
| Our LB 24.32, rank 41 | **Confirmed** |
| Competitors use SOPHON/CCF | **Hypothesis only** — not disclosed |
| Incremental rc5∘SK ≈ +0.67 LB | **Local CV KEEP**; LB unconfirmed |
| Current family can reach 40 by more Sinkhorn/MBR tuning | **Rejected** by oracle + kill list |

---

## Phase 2 — Gap diagnosis

### Task proxies (Fold-0 champ PNG-parity means from oracle)

| Task | Champ ≈ | Oracle top-20 | Oracle top-100 | GT in top-20 | Bottleneck class |
|---|---:|---:|---:|---:|---|
| **T1** | ~20.1 | ~33.7 | ~37.3 | n/a (open-set; support_max≈40) | **Open-set / wrong bank support** |
| **T2** | ~24.6 | ~60.7 | ~82.5 | ~42% | **Ranking / representation** (MBR secondary) |
| **T3** | ~18.7 | ~42.5 | ~61.5 | ~18% | **Single-trial representation** |

Equal-mean arithmetic for 40+:

| Profile | T1 | T2 | T3 | EM |
|---|---:|---:|---:|---:|
| Us now (proxy) | 20 | 25 | 19 | ~21–24 LB |
| CV candidate | 20 | 26 | 19.5 | ~25 |
| **Minimum 40 (closed-heavy)** | 25 | 50 | 45 | **40** |
| Top-like 56 | 35 | 70 | 65 | **56.7** |
| If only S2 hit top-20 oracle | 20 | 61 | 19 | **33** — still <40 |

**Implication:** Beating 40 requires **large lifts on ≥2 tasks**, especially **T1 open-set** and **closed-set ranking** (T2/T3). Perfecting MBR on today’s logits cannot deliver 40+.

### Error taxonomy

1. **Neural decoding / representation** — dominant. GT often outside top-20/100 (T3 worst).
2. **Retrieval / assignment** — Sinkhorn helps T2 (~+5 task OCF historically) but saturates vs `sinkhorn_only` ablations.
3. **Glyph reconstruction** — we mostly **retrieve bank glyphs**; pixel generators (Engine1) **KILL**. Leaders at 56 almost certainly get **correct IDs** often (retrieval) plus better open-set T1, not blurry generators.
4. **Metric (OCF)** — Exact-OCF MBR / adaptive MBR **KILL or near-miss**; metric alignment is not the 32-point gap.

### Capacity verdict

The **whitened multiscale → residual adapter → CSLS → soft/Exact MBR (+ Sinkhorn T2)** family is a strong ~22–25 LB system. It does **not** have demonstrated capacity for 40+. Oracle ceilings show the headroom is in **putting GT in the top-k**, not in polishing posteriors.

---

## Phase 3 — Breakthrough research matrix

### Already attempted → reject without new evidence

| Approach | Outcome |
|---|---|
| Engine1 flow matching (S1) | KILL ~16 OCF |
| Engine2 Spike-CLIP | KILL |
| Adaptive Exact-OCF MBR | KILL |
| Sinkhorn τ/iters / Hungarian extras | KILL vs sinkhorn_only |
| CORAL / Sinkhorn-EM Procrustes | KILL |
| H2/H4 S3 | KILL |
| Ridge / Gabor-RRR Neuro-OCF (T1) | KILL |
| MT→ST distill (T3) | KILL |
| Shrinkage Gaussian encoding LL (R3) | KILL |
| NMF stroke dict (T1) | KILL |
| Temporal rc5 fuse | **KEEP** (incremental; packaged) |

### High-EV untested (or weakly tested) for 40+

| ID | Hypothesis | Why it could move multi-points | Blockers / cost |
|---|---|---|---|
| **B1** | **Spatial forward model** \(p(s\mid g)\) + Bayes fuse (war-room #1) | Uses all ~44k labeled responses; attacks T2/T3 ranking; distinct from diag-Gaussian R3 | Med CPU/MPS; need leak-free folds |
| **B2** | **Unit-token Transformer** (SOPHON-minus-CCF): per-unit temporal tokens + learned unit embed + attention pool | Addresses population coding leaders likely use; units stable within mouse | Med; ≥300k params → MPS gate before cloud |
| **B3** | **Contrastive spike↔glyph-contour** (not CLIP-RGB) | Engine2 failed on CLIP; contour/OCF-aligned image tower untested | Low–med |
| **B4** | **Open-set T1**: glyph VQ / stroke AE manifold + likelihood search | T1 support_max≈40 ceiling under closed train classes; need generative open-set | Med; prior stroke NMF failed — need better prior |
| **B5** | **Multi-trial attention** (T1/T2) replace mean/Huber pool | Leaders may exploit trial structure; we under-use 20/4 trials | Low–med |
| **B6** | **OCF-aware training** (surrogate contour loss into encoder, not metric fork) | Aligns representation to host; soft-CE had twin-gate issues before | Low–med |
| **B7** | Pretrained neural decoders / external Chinese OCR | Eligibility: must be public + documented; OCR on reconstructions is circular for open-set | Compliance risk |

---

## Phase 4 — Ranked execution plan (preserve locks)

**Do not overwrite** `exp16_rc5_sk_s2_LOCKED` or `exp16_rc5_sk_s2t3`.  
**No cloud GPU** until Mac MPS solo gate clears.  
**Submit** only on unlock.

| Priority | Experiment | Feasibility test (CPU first) | Promote rule |
|---:|---|---|---|
| 1 | **B1 forward LL fuse** on Val-S2 Fold-0 both mice | Fit low-rank / ridge-from-Gabor spatial forward on train glyphs; score bank LL; fuse with base Zi; full n=2408 | Δ≥+0.30 both mice, then Fold-1 + z≥2.5 vs **sinkhorn_only** if T2 |
| 2 | **B3 contour-contrastive** bi-encoder | InfoNCE spike embed ↔ contour-PCA glyph embed; Val-S2/S1 retrieval OCF | Same KEEP; reject if ≤ Spike-CLIP |
| 3 | **B2 unit-token attn** (small) | Assert ≥300k params; mice1 Fold-0 S2 full; loss↓ | Then MPS gate; never proxy with linear |
| 4 | **B5 trial attention** | Replace Huber with learned attn over trials on T2 | Conditional gain only |
| 5 | **B4 open-set T1** | Only after closed-set representation improves; VQ-VAE on bank ≥128 | Need T1 Δ≥+0.50 both mice |

**Stop list (unchanged):** revive CORAL/EM-Procrustes/H2/H4/Engine1/2/CLIP-RGB; fork official OCF; LB spam; cloud before MPS proof.

### Success notification criterion

Notify only when a **new** arm clears 2-fold KEEP **and** implies multi-point EM (not another +0.5 LB tweak), ideally Val equal-mean **≥30** local before any package/submit discussion toward 40+.

---

## Bottom line

1. **Confirmed:** leaders are **~50–57**, not “barely 40”; we are **~32 OCF behind #1**.
2. **Incremental candidate ~25 does not close the race.**
3. **Largest recoverable bottleneck:** closed-set **ranking representation** (T2/T3) + **open-set T1** — not Sinkhorn/MBR polish.
4. **SOPHON inspiration without CCF:** unit-token transformers + contour-aligned contrastive + spatial forward Bayes.
5. **Next concrete step:** CPU Fold-0 **B1 forward LL** feasibility (distinct from killed diag-Gaussian R3).
