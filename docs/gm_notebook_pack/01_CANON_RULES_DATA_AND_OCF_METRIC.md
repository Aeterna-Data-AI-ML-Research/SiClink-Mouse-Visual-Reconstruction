# 01 — Canon: Rules, Data & OCF Metric

- **AUTHORITY:** `PRIMARY CANON`
- **ROLE:** Immutable ground truth
- **AS_OF_UTC:** `2026-11-21`
- **SUPERSEDES:** All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)
- **COMPILER:** `scripts/build_gm_notebook_pack.py`
- **REPO_ROOT:** SiClink BCI Challenge local workspace
- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.
- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock (does **not** mean zero historical Kaggle uploads).

---

## Competition identity

- URL: `https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge`
- Goal: reconstruct **64×64** mode-`L` white-on-black Chinese-character PNGs from mouse V1 spikes (250 ms @ 30 kHz).
- Metric: **OCF** on 0–100; final = equal mean of Task1/2/3 (not N-weighted).
- Deadline (from `AGENTS.md`): **2027-01-20 10:00 UTC**; **1 submit / team / day (UTC)**; max team size **5**.
- All **30,200** samples are **public LB**; **no private holdout** (`docs/evaluation.md`).

## Task / split structure (verbatim from `docs/data.md` + `docs/evaluation.md`)

| Split | N | Structure |
|---|---:|---|
| Train | **87,936** | 2 mice × 4 sessions × 2,748 glyphs × 4 repeats (4 of 5 repeats of seen chars; shared bank `train/pictures.npz` shape `(2748,64,64)`) |
| Task1 | **2,720** | Open-set unseen chars; up to **20** trials; sessions **1–4** |
| Task2 | **5,496** | Closed-set seen chars; up to **4** trials; held-out **session5** (cross-day) |
| Task3 | **21,984** | Closed-set seen chars; **1** trial; sessions **1–4** |
| Test total | **30,200** | Public LB only |

Subjects (`docs/data.md`): `mice1` **134** units; `mice2` **78** units; unit indices consistent across sessions within a mouse.

## Biological asymmetry (from `reports/gm_ml_audit_and_baseline_report.md`)

- PSTH peaks: **mice1 ~105–111 ms**; **mice2 ~39–40 ms** (onset ~31 ms).
- Mean unit rate ≈ **13.5 Hz (mice1)** vs **21.3 Hz (mice2)**.
- Cross-day drift: mean corr(session5, sessions1–4) **mice1 ≈ 0.963**; **mice2 ≈ 0.769** (mice2 **session4** is an outlier vs others ~0.24–0.32).
- Implication: per-mouse towers + mouse-specific temporal windows; Task2 needs within-mouse session alignment.

## OCF preprocessing & aggregation (host canon)

### From `docs/evaluation.md`

#### How scoring works (OCF)

Each reconstructed **64×64** single-channel grayscale PNG (`<sample_id>.png`, white character on black) is paired with its hidden ground-truth character and scored with **OCF (Oriented Contour Fidelity)** on a **0–100** scale (higher is better).

1. **Preprocessing:** Submitted PNG (`uint8`, 0–255) → normalize to `[0, 1]` by `/255`. Ground truth → binarize at threshold **128** (1 = stroke, 0 = background).
2. **Small-shift & deformation alignment:** Align reference to prediction with minor rigid moves (**rotations ±10°**, **translations ±2 px**) plus smooth local displacement (**up to 2 px**). Judges structural legibility, not sub-pixel registration.
3. **Multi-scale directional contours:** Scales **σ ∈ {1, 2, 4}** px; orientations **0°, 45°, 90°, 135°**. Compare directional contour energy; overlap energy \(h_\sigma(x)\) between prediction \(a_\sigma(x)\) and aligned reference \(b_\sigma(x)\).
4. **Per-image score:** Ratio of total overlapping contour energy to total union contour energy across scales and pixels (0–100). Exact match to binarized ref → **100**; blank prediction vs a character → **0**.

Official local implementations (do **not** fork behavior):

- CPU: `sources/participant_package_en/src/ocf/ocf_native.py`
- GPU: `sources/participant_package_en/src/ocf/ocf_cuda.py`
- API: `from src.ocf.score import score, score_png`

Local validation **must** pass predictions through the same uint8 PNG path before calling `score` (see `siclink.metrics.eval_ocf_uint8`).

#### Task & final aggregation

| Task \(j\) | \(N_j\) | Task score |
|---|---:|---|
| 1 | **2,720** | \(S_1 = \frac{1}{N_1}\sum_i s_{1,i}\) |
| 2 | **5,496** | \(S_2 = \frac{1}{N_2}\sum_i s_{2,i}\) |
| 3 | **21,984** | \(S_3 = \frac{1}{N_3}\sum_i s_{3,i}\) |

\[
S_{\mathrm{final}} = \frac{S_1 + S_2 + S_3}{3}
\]

Equal task weights — **not** sample-count weighted. Task3 has ~8× more images than Task1 but only 1/3 of the final score.

All **30,200** samples are on the **public** leaderboard; **no private holdout**. Prize eligibility still subject to rules review/verification.

### From official `sources/participant_package_en/SCORING.md` (formula core)

## Official Scoring

The organizers match each submitted `<sample_id>.png` with the corresponding reference image using the test sample ID. Both images are evaluated on the same **64×64** pixel grid.

| Image | Input format | Preprocessing |
|---|---|---|
| Generated image | 64×64 single-channel grayscale PNG, white character on a black background | Divide pixel values by 255 to retain grayscale values in the range [0, 1]. |
| Reference image | Single-channel `uint8` image of the same size | Set pixel values of 128 or higher to 1 (foreground) and all other values to 0 (background). |

Each test sample corresponds to one submitted image and one score. In Tasks 1 and 2, participants may choose how to combine repeated trials within each group. For task $j$ with $N_j$ test images, let $s_{j,i}$ be the score for image $i$. The task score is $S_j=\frac{1}{N_j}\sum_{i=1}^{N_j}s_{j,i}$.

The final competition score is the arithmetic mean of the three task scores. Each task has a weight of one third.

$$
S_{\mathrm{final}} = \frac{S_1+S_2+S_3}{3}.
$$

## Calculation

Let $P$ be the normalized generated image, $T$ the binary reference image, and $x$ a pixel location. Let $\mathcal{G}_\sigma[f]=G_\sigma*f$ denote zero-padded Gaussian filtering, where $\sigma$ is measured in pixels.

### 1. Constrained Registration

Pad each image with 8 pixels of zeros on all sides. Define $A(I)=\mathcal{G}_2[I]/\max(\sum_x\mathcal{G}_2[I](x),10^{-12})$, which smooths the image and then normalizes its sum. Find the rotation $R_\theta$ and translation $\tau_t$ of the reference image that minimize the registration error.

$$
(\theta^\ast,t^\ast)=\underset{\theta,t}{\arg\min}\ \sum_x
\left|A(P)(x)-\tau_t A(R_\theta T)(x)\right|.
$$

Search angles $\theta$ from −10° to +10° in 2° steps. Search each component of $t$ from −2 to +2 pixels in 1-pixel steps. Fit a smooth displacement field $u$ from each of two starting alignments, the best rotation-plus-translation alignment and the best translation-only alignment. For each initial alignment $M$, select the field that minimizes the following objective among the initial state and the 60 optimization steps.

$$
\sum_x \left[A(P)(x)-A(M)(x+u(x))\right]^2,
\qquad \max_{x,k}|u_k(x)|\le 2,\quad
\max_x\|\nabla u(x)\|_F\le 0.45.
$$

Apply the displacement field to $M$ by nearest-neighbor sampling. Select the final reference image $T^\ast$ by the squared error after smoothing and normalization. Add another 24 pixels of zero padding to each side of $P$ and $T^\ast$ before computing their contours.

### 2. Directional Features and Local Energy

Let $J_\sigma=\mathcal{G}_\sigma[I]$. Compute the signed second derivative in each direction $\phi$. Sum the squared responses across directions and pool them with a Gaussian kernel of $\sigma=2$ to obtain the local energy.

$$
D_{\sigma,\phi}^{I}
=\cos^2\phi\,\partial_{xx}J_\sigma
+2\sin\phi\cos\phi\,\partial_{xy}J_\sigma
+\sin^2\phi\,\partial_{yy}J_\sigma,
\qquad
E_\sigma^{I}=\mathcal{G}_2\!\left[\sum_\phi (D_{\sigma,\phi}^{I})^2\right].
$$

The directions $\phi$ are 0°, 45°, 90°, and 135°. The contour scales $\sigma$ are 1, 2, and 4, with kernel sizes of 9×9, 17×17, and 33×33, respectively.

### 3. Directional Agreement and Overlap Energy

Let $a_\sigma=E_\sigma^{P}$ and $b_\sigma=E_\sigma^{T^\ast}$. Shift the reference directional features by each offset $\delta\in\{-1,0,1\}^2$ and take the highest agreement among the nine candidates.

$$
\begin{aligned}
C_{\sigma,\delta}(x)
&=\mathcal{G}_2\!\left[
  \sum_\phi D_{\sigma,\phi}^{P}(\cdot)\,D_{\sigma,\phi}^{T^\ast}(\cdot-\delta)
\right](x),\\
q_\sigma(x)
&=\max_{\delta\in\{-1,0,1\}^2}
\min\!\left(1,\frac{\max(C_{\sigma,\delta}(x),0)^2}
{a_\sigma(x)\,b_\sigma(x-\delta)}\right),\\
h_\sigma(x)
&=\min\!\left(a_\sigma(x),b_\sigma(x)\right)\,q_\sigma(x).
\end{aligned}
$$

An offset contributes zero agreement if its denominator is zero. The offsets determine directional agreement. The overlap energy $h_\sigma(x)$ uses the smaller of the two energy values at the original location $x$.

### 4. Per-Image Score

Sum the overlap and union energies over all pixels and the three scales, then divide the total overlap by the total union.

$$
\mathrm{OCF}(P,T)=100\,
\frac{\sum_{\sigma,x} h_\sigma(x)}
{\sum_{\sigma,x}\bigl(a_\sigma(x)+b_\sigma(x)-h_\sigma(x)\bigr)}.
$$

Identical images score 100, including a pair of all-zero images. A pair with exactly one all-zero image scores 0. In all other cases, a total union energy of zero yields a score of 100.

### Verbatim official `score.py` API contract

```text
# file: sources/participant_package_en/src/ocf/score.py:22-60
  22| def score(predictions, targets, *, device="cpu", batch_size=4):
  23|     """Return one OCF score per grayscale prediction and binary reference."""
  24|     predictions = _image_batch(predictions)
  25|     targets = _image_batch(targets)
  26|     if predictions.shape != targets.shape:
  27|         raise ValueError("Predictions and targets must have the same number of images.")
  28|     if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
  29|         raise ValueError("batch_size must be a positive integer.")
  30|     if device != "cpu":
  31|         if device != "cuda" and not device.startswith("cuda:"):
  32|             raise ValueError("Use device='cpu', 'cuda', or 'cuda:<index>'.")
  33|         from src.ocf.ocf_cuda import score_batch
  34| 
  35|     scores = np.empty(len(predictions), dtype=np.float64)
  36|     for start in range(0, len(scores), batch_size):
  37|         stop = start + batch_size
  38|         p = predictions[start:stop]
  39|         t = targets[start:stop]
  40|         if not np.all((p >= 0) & (p <= 1)):
  41|             raise ValueError("Predictions must be finite grayscale values in [0, 1].")
  42|         if not np.all((t == 0) | (t == 1)):
  43|             raise ValueError("Targets must be binary masks containing only 0 and 1.")
  44|         if device == "cpu":
  45|             scores[start:stop] = [score_image(prediction, target) for prediction, target in zip(p, t)]
  46|         else:
  47|             scores[start:stop] = score_batch(p, t, device)
  48|     return scores
  49| 
  50| 
  51| def score_png(path, reference, *, device="cpu"):
  52|     """Score a submission-format PNG against its matched uint8 reference glyph."""
  53|     reference = np.asarray(reference)
  54|     if reference.shape != IMAGE_SIZE or reference.dtype != np.uint8:
  55|         raise ValueError("Expected a 64-by-64 uint8 reference glyph.")
  56|     with Image.open(path) as image:
  57|         if image.format != "PNG" or image.mode != "L" or image.size != IMAGE_SIZE:
  58|             raise ValueError(f"Expected a 64-by-64 single-channel grayscale PNG: {path}")
  59|         prediction = np.asarray(image, dtype=np.float32) / 255
  60|     return float(score(prediction, reference >= 128, device=device)[0])
```
**PNG-parity rule (host + local):** predictions continuous `uint8/255 ∈ [0,1]`; GT binary via `reference >= 128`. Do not fork `src.ocf.*`.

## Anti-aliased self-score trap (repo-measured floor)

From `reports/gm_ml_audit_and_baseline_report.md` §(6):

- Self (anti-aliased glyph vs binarized ref) ≈ **70.8** OCF
- Random pair ≈ **11.3** OCF
- Black vs character = **0**; identical crisp `{0,255}` pair = **100**

Submitting blurry / anti-aliased grayscale burns contour energy into false-positive `a_σ(x)` and collapses OCF even when shape is roughly correct.

## Loader API (preferred)

```text
# file: sources/participant_package_en/src/dataloader.py:62-80
  62| def load_catalog(root):
  63|     """Read the index of data blocks and the shared recording settings."""
  64|     return json.loads((Path(root) / "catalog.json").read_text(encoding="utf-8"))
  65| 
  66| 
  67| def load_image_size(root):
  68|     """Return the native glyph size declared for this competition dataset."""
  69|     size = load_catalog(root).get("image_size", list(GLYPH_SIZE))
  70|     if size != list(GLYPH_SIZE) or any(type(side) is not int for side in size):
  71|         raise ValueError("This competition expects image_size [64, 64] in catalog.json.")
  72|     return GLYPH_SIZE
  73| 
  74| 
  75| def load_blocks(root, split, task=None):
  76|     """Read the shared training blocks or the test blocks for a task."""
  77|     if split not in ("train", "test"):
  78|         raise ValueError("split must be 'train' or 'test'")
  79|     if task not in (None, "task1", "task2", "task3"):
  80|         raise ValueError("task must be 'task1', 'task2', or 'task3'")
```
Use `load_dataset` / `SpikeBlock` from the official package. Do not invent alternate dataset roots (`configs/paths.yaml`).

## Compliance & reproducibility (from `docs/compliance.md` + `AGENTS.md`)

- Competition + non-commercial/academic use only; **no redistribution** of competition data.
- **No private** sharing of competition code/data outside the team; public forum OK if available to all (Foundational Rule 6 / collaboration section).
- External data/models must be publicly equally accessible; document licenses in run notes.
- Prize winners: reproducible archive typically **≤10 business days** on request.
- Upload **`kaggle_submission.zip` only** (adapter `sources/kaggle_submission_adapter/convert_to_kaggle.py`); never the PNG zip; never hand-edit CSV pixels after convert.
- Repo gate: `siclink/paths.py` keeps `ALLOW_KAGGLE_SUBMIT = False` with hard assert until user unlock.

```text
# file: siclink/paths.py:14-15
  14| ALLOW_KAGGLE_SUBMIT = False
  15| assert ALLOW_KAGGLE_SUBMIT is False
```
