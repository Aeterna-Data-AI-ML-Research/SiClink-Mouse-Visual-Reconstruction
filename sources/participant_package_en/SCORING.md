# OCF Scoring

The competition uses **OCF** to compare the contours of generated and reference Chinese character images at multiple scales on a 64×64 pixel grid. The metric allows small shifts and smooth deformations. Scores range from **0 to 100**. Higher scores indicate closer agreement in stroke orientation and contour energy.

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

## Local Scoring

Run the following command from the participant package directory. A CPU is sufficient for scoring.

```bash
python -m pip install numpy scipy Pillow
```

`score(predictions, targets)` accepts arrays of shape `(64, 64)`, `(N, 64, 64)`, or `(N, 1, 64, 64)`. Pass the predictions and corresponding references in the same order. Use grayscale values in the range [0, 1] for predictions and binary masks with values 0 or 1 for references. The function returns an array of `N` per-image scores.

```python
import numpy as np

from src.ocf.score import score

with np.load("data/train/pictures.npz", allow_pickle=False) as pictures:
    target = pictures["images"][0] >= 128

prediction = target.astype(np.float32)
print(score(prediction, target)[0])  # An identical pair scores 100.
```

Use `score_png()` to score an existing validation PNG using the official image preprocessing. In the example below, `reference_image` is the corresponding 64×64 `uint8` image. You can obtain it by creating a validation split from the public training data.

```python
from src.ocf.score import score_png

value = score_png("validation_prediction.png", reference_image)
print(value)
```

With a CUDA-enabled PyTorch installation, pass `device="cuda:0"` to either function. CPU and CUDA scoring use the same parameters on the 64×64 grid. The `batch_size` argument to `score()` controls how many image pairs are processed at a time. The organizers keep the reference image mapping for the official test sets.

- [Scoring API](src/ocf/score.py)
- [CPU implementation](src/ocf/ocf_native.py)
- [CUDA implementation](src/ocf/ocf_cuda.py)
